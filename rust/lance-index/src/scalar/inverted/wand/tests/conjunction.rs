// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cell::Cell;
use std::ops::ControlFlow;

use arrow::array::{Array, LargeBinaryArray};
use arrow::buffer::NullBuffer;
use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

use super::*;
use crate::scalar::inverted::FtsSearchMemory;
use crate::scalar::inverted::impact::ImpactSkipData;
use crate::scalar::inverted::wand::conjunction::member_split_may_shorten;

#[rstest]
fn reqopt_skips_optional_misses_after_the_floor_rises(#[values(1, 2, 3)] sources: u32) {
    let docs = CostOnlyDocuments {
        total_docs: 8,
        visible_cost_upper_bound: 8,
    };
    let scorer = MemBM25Scorer::new(8, 8, Default::default());
    let posting = |id: u32, ids| {
        PostingIterator::new(
            format!("t{id}"),
            id,
            id,
            generate_posting_list(ids, 1.0, None, true),
            8,
        )
    };
    let mut required = posting(0, (0..8).collect());
    let mut layout = reqopt::Layout::new(1);
    let mut optional = (1..=sources)
        .map(|id| {
            layout.push_new();
            posting(id, vec![0, 2 * id])
        })
        .collect_vec();

    // The first hit raises the floor after MUST has already produced the batch.
    // Every source has a private hit. No odd document should reach the collector.
    let floor = Cell::new(0.0);
    let mut collected = Vec::new();
    let result = reqopt::score::<false, _>(
        layout,
        &docs,
        (&mut required, &scorer),
        optional.iter_mut().map(|p| (p, &scorer)),
        &NoOpMetricsCollector,
        || floor.get(),
        |doc, _| {
            collected.push(doc);
            floor.set(1.5);
            Ok(ControlFlow::Continue(()))
        },
    )
    .unwrap();
    assert!(result.is_continue());
    assert_eq!(
        collected,
        (0..=u64::from(sources)).map(|i| 2 * i).collect_vec()
    );
}

struct CandidateOnlyBm25ShapeScorer {
    norm_calls: Arc<AtomicUsize>,
    unsupported_norm: Option<f32>,
}

impl Scorer for CandidateOnlyBm25ShapeScorer {
    fn query_weight(&self, _token: &str) -> f32 {
        1.0
    }

    fn doc_weight(&self, freq: u32, _doc_tokens: u32) -> f32 {
        bm25_doc_weight_with_norm(freq, 0.4)
    }

    fn doc_weight_upper_bound(&self) -> Option<f32> {
        Some(BM25_DOC_WEIGHT_UPPER_BOUND)
    }

    fn doc_norm(&self, doc_tokens: u32) -> Option<f32> {
        self.norm_calls.fetch_add(1, Ordering::Relaxed);
        if doc_tokens == 1 {
            Some(0.4)
        } else {
            self.unsupported_norm
        }
    }
}

struct NonFiniteBoundBm25ShapeScorer;

impl Scorer for NonFiniteBoundBm25ShapeScorer {
    fn query_weight(&self, _token: &str) -> f32 {
        1.0
    }

    fn doc_weight(&self, _freq: u32, _doc_tokens: u32) -> f32 {
        f32::INFINITY
    }

    fn doc_norm(&self, _doc_tokens: u32) -> Option<f32> {
        Some(1.0)
    }
}

#[cfg_attr(coverage, coverage(off))]
fn unit_length_docs(num_docs: usize) -> DocSet {
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(doc_id as u64, 1);
    }
    docs
}

#[cfg_attr(coverage, coverage(off))]
fn unit_length_impact_posting(
    term: u32,
    doc_ids: Vec<u32>,
    frequencies: Vec<u32>,
    num_docs: usize,
) -> PostingIterator {
    let doc_lengths = vec![1; doc_ids.len()];
    PostingIterator::with_query_weight(
        format!("t{term}"),
        term,
        term,
        1.0,
        generate_impact_posting_list_with_freqs_and_block_size(
            doc_ids,
            frequencies,
            doc_lengths,
            MAX_POSTING_BLOCK_SIZE,
        ),
        num_docs,
    )
}

#[test]
fn test_and_search_terminates_for_disjoint_postings() {
    let mut docs = DocSet::default();
    for i in 0..6 {
        docs.append(i, 1);
    }

    let postings = vec![
        PostingIterator::with_query_weight(
            String::from("a"),
            0,
            0,
            1.0,
            generate_posting_list(vec![0, 2, 4], 1.0, None, false),
            docs.len(),
        ),
        PostingIterator::with_query_weight(
            String::from("b"),
            1,
            1,
            1.0,
            generate_posting_list(vec![1, 3, 5], 1.0, None, false),
            docs.len(),
        ),
    ];

    let mut wand = Wand::new(Operator::And, postings.into_iter(), &docs, UnitScorer);
    assert!(wand.next().unwrap().is_none());
}

#[test]
fn test_and_search_prunes_with_threshold_and_keeps_candidate() {
    let mut docs = DocSet::default();
    for i in 0..(2 * BLOCK_SIZE as u64) {
        let doc_tokens = if i < BLOCK_SIZE as u64 { 100 } else { 1 };
        docs.append(i, doc_tokens);
    }
    let all_docs = (0..2 * BLOCK_SIZE as u32).collect::<Vec<_>>();

    let postings = vec![
        PostingIterator::with_query_weight(
            String::from("a"),
            0,
            0,
            1.0,
            generate_posting_list(all_docs.clone(), 1.0, Some(vec![0.02, 1.0]), true),
            docs.len(),
        ),
        PostingIterator::with_query_weight(
            String::from("b"),
            1,
            1,
            1.0,
            generate_posting_list(all_docs, 1.0, Some(vec![0.02, 1.0]), true),
            docs.len(),
        ),
    ];

    let mut wand = Wand::new(
        Operator::And,
        postings.into_iter(),
        &docs,
        InverseDocLengthScorer,
    );
    wand.threshold = 0.5;

    let candidate = wand.next().unwrap().unwrap();
    assert_eq!(candidate.0.doc_id(), BLOCK_SIZE as u64);
}

#[test]
fn test_and_advance_falls_back_to_narrow_when_range_max_loosens_bound() {
    let total = 4 * BLOCK_SIZE as u32;
    let mut docs = DocSet::default();
    for i in 0..total {
        docs.append(i as u64, 1);
    }

    let lead_docs = (0..total).step_by(2).collect::<Vec<_>>();
    let follower_docs = (0..total).collect::<Vec<_>>();
    let postings = vec![
        PostingIterator::with_query_weight(
            String::from("lead"),
            0,
            0,
            1.0,
            generate_posting_list(lead_docs, 1.0, Some(vec![1.0, 1.0]), true),
            docs.len(),
        ),
        PostingIterator::with_query_weight(
            String::from("follower"),
            1,
            1,
            1.0,
            generate_posting_list(follower_docs, 10.0, Some(vec![0.1, 10.0, 0.1, 0.1]), true),
            docs.len(),
        ),
    ];

    let mut wand = Wand::new(Operator::And, postings.into_iter(), &docs, UnitScorer);
    wand.threshold = 5.0;

    let target = wand.and_advance_target(0);

    assert_eq!(target, BLOCK_SIZE as u64);
    assert_eq!(wand.up_to, Some((2 * BLOCK_SIZE - 1) as u64));
    assert!(
        (wand.and_max_score - 11.0).abs() < 1e-6,
        "expected the second narrow window to include the high follower block, got {}",
        wand.and_max_score
    );
    assert_eq!(wand.and_window_stats.windows_wide, 0);
    assert_eq!(wand.and_window_stats.windows_narrow, 2);
    assert_eq!(wand.and_window_stats.windows_skipped, 1);
}

#[test]
fn test_and_advance_uses_narrow_window_for_candidate_ranges() {
    let total = 4 * BLOCK_SIZE as u32;
    let mut docs = DocSet::default();
    for i in 0..total {
        docs.append(i as u64, 1);
    }

    let lead_docs = (0..total).step_by(2).collect::<Vec<_>>();
    let follower_docs = (0..total).collect::<Vec<_>>();
    let postings = vec![
        PostingIterator::with_query_weight(
            String::from("lead"),
            0,
            0,
            1.0,
            generate_posting_list(lead_docs, 1.0, Some(vec![1.0, 1.0]), true),
            docs.len(),
        ),
        PostingIterator::with_query_weight(
            String::from("follower"),
            1,
            1,
            1.0,
            generate_posting_list(follower_docs, 1.0, Some(vec![1.0, 1.0, 1.0, 1.0]), true),
            docs.len(),
        ),
    ];

    let mut wand = Wand::new(Operator::And, postings.into_iter(), &docs, UnitScorer);
    wand.threshold = 1.5;

    let target = wand.and_advance_target(0);

    assert_eq!(target, 0);
    assert_eq!(wand.up_to, Some((BLOCK_SIZE - 1) as u64));
    assert!((wand.and_max_score - 2.0).abs() < 1e-6);
    assert_eq!(wand.and_window_stats.windows_wide, 0);
    assert_eq!(wand.and_window_stats.windows_narrow, 1);
    assert_eq!(wand.and_window_stats.range_blocks_scanned, 0);
}

#[test]
fn test_and_wide_window_only_skips_and_does_not_return_candidates() {
    let total = 4 * BLOCK_SIZE as u32;
    let mut docs = DocSet::default();
    for i in 0..total {
        docs.append(i as u64, 1);
    }

    let lead_docs = (0..total).step_by(2).collect::<Vec<_>>();
    let follower_docs = (0..total).collect::<Vec<_>>();
    let postings = vec![
        PostingIterator::with_query_weight(
            String::from("lead"),
            0,
            0,
            1.0,
            generate_posting_list(lead_docs, 3.0, Some(vec![1.0, 3.0]), true),
            docs.len(),
        ),
        PostingIterator::with_query_weight(
            String::from("follower"),
            1,
            1,
            1.0,
            generate_posting_list(follower_docs, 3.0, Some(vec![0.1, 0.1, 3.0, 3.0]), true),
            docs.len(),
        ),
    ];

    let mut wand = Wand::new(Operator::And, postings.into_iter(), &docs, UnitScorer);
    wand.threshold = 2.0;

    let candidate = wand.next().unwrap().unwrap();

    assert_eq!(candidate.0.doc_id(), (2 * BLOCK_SIZE) as u64);
    assert_eq!(wand.up_to, Some((3 * BLOCK_SIZE - 1) as u64));
    assert_eq!(wand.and_window_stats.windows_wide, 1);
    assert_eq!(wand.and_window_stats.windows_skipped, 1);
    assert_eq!(wand.and_window_stats.windows_narrow, 1);
    assert_eq!(wand.and_window_stats.candidates_returned, 1);
}

#[test]
fn test_and_range_max_preserves_exact_top_k() {
    let total = 4 * BLOCK_SIZE as u32;
    let hot = BLOCK_SIZE as u32..BLOCK_SIZE as u32 + 16;
    let mut docs = DocSet::default();
    for doc_id in 0..total {
        let doc_tokens = if hot.contains(&doc_id) { 1 } else { 1000 };
        docs.append(doc_id as u64, doc_tokens);
    }

    let params = FtsSearchParams::new().with_limit(Some(8));
    let run = |is_compressed: bool| {
        let lead_docs = (0..total).step_by(2).collect::<Vec<_>>();
        let follower_docs = (0..total).collect::<Vec<_>>();
        let lead_scores = is_compressed.then_some(vec![1.0, 0.001]);
        let follower_scores = is_compressed.then_some(vec![0.001, 1.0, 0.001, 0.001]);
        let postings = vec![
            PostingIterator::with_query_weight(
                String::from("lead"),
                0,
                0,
                1.0,
                generate_posting_list(lead_docs, 1.0, lead_scores, is_compressed),
                docs.len(),
            ),
            PostingIterator::with_query_weight(
                String::from("follower"),
                1,
                1,
                1.0,
                generate_posting_list(follower_docs, 1.0, follower_scores, is_compressed),
                docs.len(),
            ),
        ];
        let mut wand = Wand::new(
            Operator::And,
            postings.into_iter(),
            &docs,
            InverseDocLengthScorer,
        );
        sorted_candidate_row_ids(wand.search(&params, &NoOpMetricsCollector).unwrap())
    };

    let compressed = run(true);
    let plain = run(false);
    let expected = hot.step_by(2).map(u64::from).collect::<Vec<_>>();
    assert_eq!(compressed, expected);
    assert_eq!(compressed, plain);
}

#[test]
fn test_and_candidate_prune_scores_first_term_before_full_score() {
    let total_docs = 2 * BLOCK_SIZE as u32 + 1;
    let mut docs = DocSet::default();
    for doc_id in 0..total_docs {
        let doc_tokens = if doc_id == 0 { 1 } else { 1000 };
        docs.append(doc_id as u64, doc_tokens);
    }

    let first_docs = (0..2 * BLOCK_SIZE as u32).collect::<Vec<_>>();
    let second_docs = (0..total_docs).collect::<Vec<_>>();
    let postings = vec![
        PostingIterator::with_query_weight(
            String::from("a"),
            0,
            0,
            1.0,
            generate_posting_list(first_docs, 1.0, Some(vec![1.0, 0.001]), true),
            docs.len(),
        ),
        PostingIterator::with_query_weight(
            String::from("b"),
            1,
            1,
            1.0,
            generate_posting_list(second_docs, 1.0, Some(vec![1.0, 0.001, 0.001]), true),
            docs.len(),
        ),
    ];

    let scored = Arc::new(AtomicUsize::new(0));
    let mut wand = Wand::new(
        Operator::And,
        postings.into_iter(),
        &docs,
        CountingScorer {
            scored: scored.clone(),
        },
    );

    let result = wand
        .search(
            &FtsSearchParams::new().with_limit(Some(1)),
            &NoOpMetricsCollector,
        )
        .unwrap();

    let addrs = result
        .into_iter()
        .map(|doc| doc.document)
        .collect::<Vec<_>>();
    assert_eq!(addrs, vec![0]);
    let scored = scored.load(Ordering::Relaxed);
    // The bulk path evaluates 63 doc weights up front to fill its
    // frequency-bound prune LUT; those are bound computations, not
    // per-candidate scoring.
    assert!(
        scored <= BLOCK_SIZE + 1 + 63,
        "expected candidate pruning to avoid full scoring in the first block, scored {scored}"
    );
}

#[test]
fn test_and_candidate_prune_keeps_top_candidate() {
    let total_docs = 2 * BLOCK_SIZE as u32 + 1;
    let mut docs = DocSet::default();
    for doc_id in 0..total_docs {
        let doc_tokens = if doc_id == 0 { 1 } else { 1000 };
        docs.append(doc_id as u64, doc_tokens);
    }

    let first_docs = (0..2 * BLOCK_SIZE as u32).collect::<Vec<_>>();
    let second_docs = (0..total_docs).collect::<Vec<_>>();
    let postings = vec![
        PostingIterator::with_query_weight(
            String::from("a"),
            0,
            0,
            1.0,
            generate_posting_list(first_docs, 1.0, Some(vec![1.0, 0.001]), true),
            docs.len(),
        ),
        PostingIterator::with_query_weight(
            String::from("b"),
            1,
            1,
            1.0,
            generate_posting_list(second_docs, 1.0, Some(vec![1.0, 0.001, 0.001]), true),
            docs.len(),
        ),
    ];

    let mut wand = Wand::new(
        Operator::And,
        postings.into_iter(),
        &docs,
        InverseDocLengthScorer,
    );
    let metrics = LocalMetricsCollector::default();
    let result = wand
        .search(&FtsSearchParams::new().with_limit(Some(1)), &metrics)
        .unwrap();

    let addrs = result
        .into_iter()
        .map(|doc| doc.document)
        .collect::<Vec<_>>();
    assert_eq!(addrs, vec![0]);

    assert_eq!(metrics.comparisons.load(Ordering::Relaxed), 1);
}

#[test]
fn test_and_candidate_prune_keeps_later_high_score_candidate() {
    let mut docs = DocSet::default();
    for doc_id in 0..3 {
        docs.append(doc_id, 1);
    }

    let postings = vec![
        PostingIterator::with_query_weight(
            String::from("a"),
            0,
            0,
            1.0,
            generate_posting_list_with_freqs(vec![0, 1], vec![10, 1], 10.0, Some(vec![10.0]), true),
            docs.len(),
        ),
        PostingIterator::with_query_weight(
            String::from("b"),
            1,
            1,
            1.0,
            generate_posting_list_with_freqs(
                vec![0, 1, 2],
                vec![1, 20, 1],
                20.0,
                Some(vec![20.0]),
                true,
            ),
            docs.len(),
        ),
    ];

    let mut wand = Wand::new(Operator::And, postings.into_iter(), &docs, UnitScorer);
    let result = wand
        .search(
            &FtsSearchParams::new().with_limit(Some(1)),
            &NoOpMetricsCollector,
        )
        .unwrap();

    let addrs = result
        .into_iter()
        .map(|doc| doc.document)
        .collect::<Vec<_>>();
    assert_eq!(addrs, vec![1]);
}

#[test]
fn score_first_and_checks_first_follower_before_decoding_lead_frequency() {
    let postings = [
        vec![0],
        vec![100, 101],
        vec![100, 101, 102],
        vec![100, 101, 102, 103],
    ]
    .into_iter()
    .enumerate()
    .map(|(term, doc_ids)| {
        unit_length_impact_posting(term as u32, doc_ids.clone(), vec![1; doc_ids.len()], 104)
    });
    let docs = CostOnlyDocuments {
        total_docs: 104,
        visible_cost_upper_bound: 104,
    };
    let mut wand = Wand::new(Operator::And, postings, &docs, VariedBm25ShapeScorer)
        .with_bulk_and_mode(BulkAndMode::Off);
    assert!(wand.score_first_and_enabled);
    wand.threshold = f32::from_bits(1);

    assert!(wand.next().unwrap().is_none());
    assert!(wand.score_first_and_dense_range.is_none());
    assert!(wand.score_first_and_norm_k.get().is_none());
    assert!(
        wand.lead
            .iter()
            .all(|posting| posting.frequency_blocks_decoded() == 0),
        "the first follower miss must leapfrog before any frequency decode"
    );
}

#[test]
fn score_first_and_checks_all_followers_before_decoding_frequencies() {
    let postings = [
        vec![0],
        vec![0, 200],
        vec![100, 101, 102],
        vec![100, 101, 102, 103],
    ]
    .into_iter()
    .enumerate()
    .map(|(term, doc_ids)| {
        unit_length_impact_posting(term as u32, doc_ids.clone(), vec![1; doc_ids.len()], 201)
    });
    let docs = CostOnlyDocuments {
        total_docs: 201,
        visible_cost_upper_bound: 201,
    };
    let mut wand = Wand::new(Operator::And, postings, &docs, VariedBm25ShapeScorer)
        .with_bulk_and_mode(BulkAndMode::Off);
    assert!(wand.score_first_and_enabled);
    wand.threshold = f32::from_bits(1);

    assert!(wand.next().unwrap().is_none());
    assert!(wand.score_first_and_dense_range.is_none());
    assert!(wand.score_first_and_norm_k.get().is_none());
    let decoded_by_term = wand
        .lead
        .iter()
        .map(|posting| (posting.token_id, posting.frequency_blocks_decoded()))
        .sorted_unstable()
        .collect::<Vec<_>>();
    assert_eq!(decoded_by_term, vec![(0, 0), (1, 0), (2, 0), (3, 0)]);
}

#[rstest]
#[case::dense(false, true, true, Some((0, MAX_POSTING_BLOCK_SIZE as u64 - 1)))]
#[case::hole(true, true, true, None)]
#[case::dead_window(false, false, true, None)]
#[case::initial_dead_window(false, false, false, None)]
fn score_first_and_certifies_only_dense_blocks(
    #[case] has_hole: bool,
    #[case] is_live_window: bool,
    #[case] has_prior_live_window: bool,
    #[case] expected: Option<(u64, u64)>,
) {
    let postings = (0..4)
        .map(|term| {
            let doc_ids: Vec<u32> = if term == 1 && has_hole {
                (0..128).chain(129..=256).chain([300]).collect()
            } else {
                (0..MAX_POSTING_BLOCK_SIZE as u32 + term).collect()
            };
            unit_length_impact_posting(term, doc_ids.clone(), vec![1; doc_ids.len()], 301)
        })
        .collect::<Vec<_>>();
    let docs = CostOnlyDocuments {
        total_docs: 301,
        visible_cost_upper_bound: 301,
    };
    let mut wand = Wand::new(
        Operator::And,
        postings.into_iter(),
        &docs,
        VariedBm25ShapeScorer,
    )
    .with_bulk_and_mode(BulkAndMode::Off);
    wand.threshold = f32::from_bits(1);

    if has_prior_live_window {
        assert_eq!(wand.and_advance_target(0), 0);
    } else {
        wand.threshold = f32::MAX;
        wand.and_move_to_next_block(0);
    }
    // Empty decoded buffers make any payload access during preparation observable.
    let decoded_doc_ids = wand
        .lead
        .iter_mut()
        .map(|posting| {
            let compressed = posting.compressed.as_mut().unwrap().get_mut();
            (
                compressed.block_idx,
                std::mem::take(&mut compressed.doc_ids),
            )
        })
        .collect::<Vec<_>>();
    if !is_live_window {
        wand.threshold = f32::MAX;
    }
    wand.prepare_score_first_and_window();
    assert_eq!(wand.score_first_and_dense_range, expected);
    assert!(wand.score_first_and_norm_k.get().is_none());
    if expected.is_some() {
        assert_eq!(wand.score_first_and_bounds_up_to, wand.up_to);
        assert_eq!(
            wand.score_first_and_suffix_bounds.len(),
            wand.lead.len() + 1
        );
    } else {
        assert!(wand.score_first_and_suffix_bounds.is_empty());
        assert!(wand.score_first_and_bounds_up_to.is_none());
    }
    for (posting, (block_idx, doc_ids)) in wand.lead.iter_mut().zip(decoded_doc_ids) {
        let compressed = posting.compressed.as_mut().unwrap().get_mut();
        assert_eq!(compressed.block_idx, block_idx);
        assert!(compressed.doc_ids.is_empty());
        compressed.doc_ids = doc_ids;
    }
    assert!(
        wand.lead
            .iter()
            .all(|posting| posting.frequency_blocks_decoded() == 0),
        "metadata certification must not decode frequencies"
    );
    if !has_hole && is_live_window {
        wand.seek(100);
        assert!(wand.score_first_and_dense_range.is_none());
        assert_eq!(wand.and_advance_target(100), 100);
        assert_eq!(wand.score_first_and_dense_range, Some((100, 255)));
    }
}

#[test]
fn score_first_and_certifies_short_tail_without_decoding_it() {
    let postings = (0..4)
        .map(|term| {
            let doc_ids = (0..MAX_POSTING_BLOCK_SIZE as u32 + 1 + term).collect::<Vec<_>>();
            unit_length_impact_posting(
                term,
                doc_ids.clone(),
                vec![1; doc_ids.len()],
                MAX_POSTING_BLOCK_SIZE + 4,
            )
        })
        .collect::<Vec<_>>();
    let docs = CostOnlyDocuments {
        total_docs: MAX_POSTING_BLOCK_SIZE + 4,
        visible_cost_upper_bound: MAX_POSTING_BLOCK_SIZE + 4,
    };
    let mut wand = Wand::new(
        Operator::And,
        postings.into_iter(),
        &docs,
        VariedBm25ShapeScorer,
    )
    .with_bulk_and_mode(BulkAndMode::Off);
    for posting in &mut wand.lead {
        posting.next_doc_id(MAX_POSTING_BLOCK_SIZE as u64, true);
    }
    wand.threshold = f32::from_bits(1);

    assert_eq!(
        wand.and_advance_target(MAX_POSTING_BLOCK_SIZE as u64),
        MAX_POSTING_BLOCK_SIZE as u64
    );
    assert_eq!(
        wand.score_first_and_dense_range,
        Some((MAX_POSTING_BLOCK_SIZE as u64, MAX_POSTING_BLOCK_SIZE as u64))
    );
    assert!(
        wand.lead
            .iter()
            .all(|posting| posting.frequency_blocks_decoded() == 0)
    );
}

#[test]
fn score_first_and_intersects_differently_aligned_dense_blocks() {
    let starts = [0, 100, 50, 80];
    let postings = starts.into_iter().enumerate().map(|(term, start)| {
        let doc_ids =
            (start..start + MAX_POSTING_BLOCK_SIZE as u32 + term as u32).collect::<Vec<_>>();
        unit_length_impact_posting(term as u32, doc_ids.clone(), vec![1; doc_ids.len()], 400)
    });
    let docs = CostOnlyDocuments {
        total_docs: 400,
        visible_cost_upper_bound: 400,
    };
    let mut wand = Wand::new(Operator::And, postings, &docs, VariedBm25ShapeScorer)
        .with_bulk_and_mode(BulkAndMode::Off);
    wand.threshold = f32::from_bits(1);

    assert_eq!(wand.and_advance_target(0), 0);
    assert_eq!(wand.score_first_and_dense_range, Some((100, 255)));
    assert_eq!(wand.next().unwrap().unwrap().0.doc_id(), 100);
}

#[test]
fn score_first_and_certifies_first_live_window_after_impact_skip() {
    let total_docs = 2 * MAX_POSTING_BLOCK_SIZE as u32;
    let postings = (0..4).map(|term| {
        let doc_ids = (0..total_docs + term).collect::<Vec<_>>();
        let freqs = doc_ids
            .iter()
            .map(|doc_id| {
                if *doc_id < MAX_POSTING_BLOCK_SIZE as u32 {
                    1
                } else {
                    20
                }
            })
            .collect::<Vec<_>>();
        unit_length_impact_posting(term, doc_ids, freqs, total_docs as usize + 4)
    });
    let docs = CostOnlyDocuments {
        total_docs: total_docs as usize + 4,
        visible_cost_upper_bound: total_docs as usize + 4,
    };
    let mut wand = Wand::new(Operator::And, postings, &docs, VariedBm25ShapeScorer)
        .with_bulk_and_mode(BulkAndMode::Off);
    wand.threshold = 7.0;

    assert_eq!(wand.and_advance_target(0), MAX_POSTING_BLOCK_SIZE as u64);
    assert!(wand.and_window_stats.windows_skipped > 0);
    assert_eq!(
        wand.score_first_and_dense_range,
        Some((
            MAX_POSTING_BLOCK_SIZE as u64,
            2 * MAX_POSTING_BLOCK_SIZE as u64 - 1
        ))
    );
}

#[test]
fn score_first_and_rejects_malformed_block_count_certificate() {
    let postings = (0..4).map(|term| {
        let doc_ids = (0..MAX_POSTING_BLOCK_SIZE as u32 + term).collect::<Vec<_>>();
        let mut list = generate_impact_posting_list_with_freqs_and_block_size(
            doc_ids.clone(),
            vec![1; doc_ids.len()],
            vec![1; doc_ids.len()],
            MAX_POSTING_BLOCK_SIZE,
        );
        if term == 3 {
            let PostingList::Compressed(list) = &mut list else {
                unreachable!();
            };
            list.length += MAX_POSTING_BLOCK_SIZE as u32;
        }
        PostingIterator::with_query_weight(
            format!("t{term}"),
            term,
            term,
            1.0,
            list,
            2 * MAX_POSTING_BLOCK_SIZE,
        )
    });
    let docs = CostOnlyDocuments {
        total_docs: 2 * MAX_POSTING_BLOCK_SIZE,
        visible_cost_upper_bound: 2 * MAX_POSTING_BLOCK_SIZE,
    };
    let mut wand = Wand::new(Operator::And, postings, &docs, VariedBm25ShapeScorer)
        .with_bulk_and_mode(BulkAndMode::Off);
    wand.threshold = f32::from_bits(1);

    assert_eq!(wand.and_advance_target(0), 0);
    assert!(wand.score_first_and_dense_range.is_none());
}

#[test]
fn dense_certificate_does_not_replace_membership_checks() {
    let postings = [
        vec![1],
        vec![0, 0, 2],
        vec![0, 1, 2, 3],
        vec![0, 1, 2, 3, 4],
    ]
    .into_iter()
    .enumerate()
    .map(|(term, doc_ids)| {
        unit_length_impact_posting(term as u32, doc_ids.clone(), vec![1; doc_ids.len()], 5)
    });
    let docs = CostOnlyDocuments {
        total_docs: 5,
        visible_cost_upper_bound: 5,
    };
    let mut wand = Wand::new(Operator::And, postings, &docs, VariedBm25ShapeScorer)
        .with_bulk_and_mode(BulkAndMode::Off);
    wand.threshold = f32::from_bits(1);

    assert_eq!(wand.and_advance_target(1), 1);
    assert_eq!(wand.score_first_and_dense_range, Some((1, 1)));
    assert!(wand.next().unwrap().is_none());
}

#[rstest]
#[case::unsupported(None, 6)]
#[case::negative(Some(-1.0), 261)]
#[case::non_finite(Some(f32::INFINITY), 261)]
fn score_first_and_norm_cache_matches_uncached_score_bits(
    #[case] unsupported_norm: Option<f32>,
    #[case] expected_norm_calls: usize,
) {
    fn run<S: Scorer>(scorer: S, docs: &DocSet) -> (Vec<(u64, u32)>, Option<bool>) {
        let postings = (0..4).map(|term| {
            let doc_ids = (0..4 + term).collect::<Vec<_>>();
            let freqs = doc_ids
                .iter()
                .map(|doc_id| (doc_id + term) % 4 + 1)
                .collect::<Vec<_>>();
            PostingIterator::with_query_weight(
                format!("t{term}"),
                term,
                term,
                0.001_882_293 + term as f32 * 0.000_173_205,
                generate_impact_posting_list_with_freqs_and_block_size(
                    doc_ids.clone(),
                    freqs,
                    vec![1; doc_ids.len()],
                    MAX_POSTING_BLOCK_SIZE,
                ),
                docs.len(),
            )
        });
        let mut wand =
            Wand::new(Operator::And, postings, docs, scorer).with_bulk_and_mode(BulkAndMode::Off);
        assert!(wand.score_first_and_enabled);
        assert!(wand.score_first_and_norm_k.get().is_none());
        wand.threshold = f32::from_bits(1);

        let mut scored = Vec::new();
        while let Some((doc, score)) = wand.next().unwrap() {
            scored.push((doc.doc_id(), score.to_bits()));
            if doc.doc_id() == 0 {
                let norm_cache_ptr = wand
                    .score_first_and_norm_k
                    .get()
                    .unwrap()
                    .as_ref()
                    .map(|(_, cache)| cache.as_ptr());
                wand.seek(1);
                assert!(wand.score_first_and_suffix_bounds.is_empty());
                assert!(wand.score_first_and_bounds_up_to.is_none());
                assert!(wand.score_first_and_dense_range.is_none());
                assert_eq!(
                    wand.score_first_and_norm_k
                        .get()
                        .unwrap()
                        .as_ref()
                        .map(|(_, cache)| cache.as_ptr()),
                    norm_cache_ptr
                );
            }
        }
        let cache_state = wand
            .score_first_and_norm_k
            .get()
            .map(|cache| cache.is_some());
        (scored, cache_state)
    }

    let mut docs = unit_length_docs(7);
    docs.set_quantized_scoring(true);

    let (cached, cached_state) = run(VariedBm25ShapeScorer, &docs);
    let norm_calls = Arc::new(AtomicUsize::new(0));
    let (uncached, uncached_state) = run(
        CandidateOnlyBm25ShapeScorer {
            norm_calls: norm_calls.clone(),
            unsupported_norm,
        },
        &docs,
    );

    assert_eq!(cached_state, Some(true));
    assert_eq!(uncached_state, Some(false));
    assert_eq!(cached, uncached);
    assert_eq!(cached.len(), 4);
    assert_eq!(
        norm_calls.load(Ordering::Relaxed),
        expected_norm_calls,
        "unsupported norm tables must be attempted once, then use the per-candidate fallback"
    );
}

#[rstest]
fn score_first_and_clears_certified_window_before_phrase_search(#[values(4, 5)] num_terms: u32) {
    let mut docs = unit_length_docs(2);
    docs.set_quantized_scoring(true);
    let postings = (0..num_terms).map(|term| {
        let mut list = generate_impact_posting_list_with_freqs_and_block_size(
            vec![0, 1],
            vec![1, 1],
            vec![1, 1],
            MAX_POSTING_BLOCK_SIZE,
        );
        let PostingList::Compressed(compressed) = &mut list else {
            unreachable!();
        };
        let codec = PositionStreamCodec::PackedDelta;
        let mut encoded = Vec::new();
        encode_position_stream_block_into(&[term, term], &[1, 1], codec, &mut encoded).unwrap();
        compressed.positions = Some(CompressedPositionStorage::SharedStream(
            SharedPositionStream::new(codec, vec![0], bytes::Bytes::from(encoded)),
        ));
        PostingIterator::with_query_weight(format!("t{term}"), term, term, 1.0, list, docs.len())
    });
    let mut wand = Wand::new(Operator::And, postings, &docs, VariedBm25ShapeScorer)
        .with_bulk_and_mode(BulkAndMode::Off);
    wand.threshold = f32::from_bits(1);
    assert_eq!(wand.next().unwrap().unwrap().0.doc_id(), 0);
    assert!(wand.score_first_and_enabled);
    assert_eq!(wand.score_first_and_dense_range, Some((0, 1)));
    assert!(wand.score_first_and_bounds_up_to.is_some());
    assert!(!wand.score_first_and_suffix_bounds.is_empty());
    assert!(wand.and_candidate_score.is_some());
    assert!(wand.score_first_and_norm_k.get().unwrap().is_some());

    let mut params = FtsSearchParams::new().with_limit(Some(10));
    params.phrase_slop = Some(0);
    let results = wand.search(&params, &NoOpMetricsCollector).unwrap();

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].document, 1);
    assert!(!wand.score_first_and_enabled);
    assert!(wand.score_first_and_suffix_bounds.is_empty());
    assert!(wand.score_first_and_bounds_up_to.is_none());
    assert!(wand.score_first_and_dense_range.is_none());
    assert!(wand.and_candidate_score.is_none());
    assert!(wand.score_first_and_norm_k.get().unwrap().is_some());
}

#[test]
fn score_first_and_prunes_before_decoding_final_follower() {
    let total_docs = 2 * MAX_POSTING_BLOCK_SIZE as u32;
    let doc_ids = (0..total_docs).collect::<Vec<_>>();
    let docs = unit_length_docs(doc_ids.len());

    let run = |is_score_first_enabled| {
        let postings = (0..4)
            .map(|term| {
                // Every term contains the frequent-hit range [4, 512),
                // while staggered starts fix a deterministic cost order.
                let term_doc_ids = (4 - term as u32..total_docs).collect::<Vec<_>>();
                let mut freqs = vec![1; term_doc_ids.len()];
                freqs[term] = 2;
                // Each follower has a high-frequency non-winner in the
                // first block, so the lead-only bound cannot reject it.
                if term > 0 {
                    freqs[MAX_POSTING_BLOCK_SIZE - 4] = 3;
                    freqs[term_doc_ids.len() - 4 + term] = 3;
                }
                unit_length_impact_posting(term as u32, term_doc_ids, freqs, docs.len())
            })
            .collect::<Vec<_>>();
        let scored = Arc::new(AtomicUsize::new(0));
        let mut wand = Wand::new(
            Operator::And,
            postings.into_iter(),
            &docs,
            CountingBm25ShapeScorer { scored },
        )
        .with_bulk_and_mode(BulkAndMode::Off)
        .with_score_first_and(is_score_first_enabled);
        let result = wand
            .search(
                &FtsSearchParams::new().with_limit(Some(1)),
                &NoOpMetricsCollector,
            )
            .unwrap();
        (
            sorted_candidate_row_ids(result),
            wand.lead
                .iter()
                .map(|posting| posting.frequency_blocks_decoded())
                .sum::<usize>(),
            wand.and_window_stats.score_first_rejections,
        )
    };

    let (classic_docs, classic_decodes, classic_rejections) = run(false);
    let (score_first_docs, score_first_decodes, score_first_rejections) = run(true);
    assert_eq!(classic_docs, vec![4]);
    assert_eq!(score_first_docs, classic_docs);
    assert_eq!(classic_rejections, 0);
    assert!(score_first_rejections > MAX_POSTING_BLOCK_SIZE);
    assert!(
        score_first_decodes < classic_decodes,
        "partial exact scoring should avoid decoding the final follower block: score-first={score_first_decodes}, classic={classic_decodes}"
    );
}

#[rstest]
#[case::four_k1(4, 1)]
#[case::four_k10(4, 10)]
#[case::four_underfilled(4, 1024)]
#[case::five_k1(5, 1)]
#[case::five_k10(5, 10)]
#[case::five_underfilled(5, 1024)]
fn score_first_and_matches_classic_exact_scores(
    #[case] num_terms: usize,
    #[case] limit: usize,
    #[values(false, true)] is_quantized_scoring: bool,
) {
    let run = |is_score_first_enabled| {
        let total_docs = 3 * MAX_POSTING_BLOCK_SIZE as u32;
        let mut docs = DocSet::default();
        for doc_id in 0..total_docs {
            docs.append(u64::from(doc_id), doc_id % 17 + 1);
        }
        docs.set_quantized_scoring(is_quantized_scoring);
        let postings = (0..num_terms)
            .map(|term| {
                let doc_ids = (term as u32 * 3..total_docs).collect::<Vec<_>>();
                let freqs = doc_ids
                    .iter()
                    .map(|doc_id| {
                        if *doc_id + 1 == total_docs {
                            20 + term as u32
                        } else {
                            (*doc_id + term as u32) % 5 + 1
                        }
                    })
                    .collect::<Vec<_>>();
                let doc_lengths = doc_ids
                    .iter()
                    .map(|doc_id| *doc_id % 17 + 1)
                    .collect::<Vec<_>>();
                // Later terms have shorter postings, so cost order is the
                // reverse of this canonical query order.
                let position = term as u32;
                PostingIterator::with_query_weight(
                    format!("t{term}"),
                    term as u32,
                    position,
                    0.001_882_293 + position as f32 * 0.000_173_205,
                    generate_impact_posting_list_with_freqs_and_block_size(
                        doc_ids,
                        freqs,
                        doc_lengths,
                        MAX_POSTING_BLOCK_SIZE,
                    ),
                    docs.len(),
                )
            })
            .collect::<Vec<_>>();
        let mut wand = Wand::new(
            Operator::And,
            postings.into_iter(),
            &docs,
            VariedBm25ShapeScorer,
        )
        .with_bulk_and_mode(BulkAndMode::Off)
        .with_score_first_and(is_score_first_enabled);
        let mut top = Vec::<(u64, f32)>::with_capacity(limit.min(total_docs as usize));
        while let Some((doc, cached_score)) = wand.next().unwrap() {
            let score = if wand.and_candidate_score.is_some() {
                cached_score
            } else {
                wand.score_in_query_order(wand.documents.doc_length(&doc))
            };
            top.push((doc.doc_id(), score));
            top.sort_unstable_by(|left, right| {
                right
                    .1
                    .total_cmp(&left.1)
                    .then_with(|| left.0.cmp(&right.0))
            });
            top.truncate(limit);
            if top.len() == limit {
                wand.update_threshold(top[limit - 1].1, 1.0);
            }
        }
        (
            top.into_iter()
                .map(|(doc, score)| (doc, score.to_bits()))
                .collect::<Vec<_>>(),
            wand.and_window_stats.score_first_rejections,
        )
    };

    let (classic, classic_rejections) = run(false);
    let (score_first, score_first_rejections) = run(true);
    assert_eq!(score_first, classic);
    assert_eq!(classic_rejections, 0);
    if limit == 1 {
        assert_eq!(score_first[0].0, 3 * MAX_POSTING_BLOCK_SIZE as u64 - 1);
    }
    if limit > 3 * MAX_POSTING_BLOCK_SIZE {
        assert_eq!(score_first_rejections, 0);
    } else {
        assert!(score_first_rejections > 0);
    }
}

#[rstest]
fn score_first_and_matches_doc_first_across_dense_and_sparse_windows(
    #[values(4, 5)] num_terms: u32,
) {
    let total_docs = 3 * MAX_POSTING_BLOCK_SIZE as u32 + 1;
    let missing_doc = MAX_POSTING_BLOCK_SIZE as u32 + 128;
    let mut docs = unit_length_docs(total_docs as usize);
    docs.set_quantized_scoring(true);
    let run = |is_score_first_enabled| {
        let postings = (0..num_terms).map(|term| {
            let doc_ids = (0..total_docs)
                .filter(|doc_id| *doc_id != missing_doc)
                .collect::<Vec<_>>();
            let freqs = doc_ids
                .iter()
                .map(|doc_id| (doc_id + term) % 4 + 1)
                .collect::<Vec<_>>();
            PostingIterator::with_query_weight(
                format!("t{term}"),
                term,
                num_terms - term - 1,
                0.001_882_293 + term as f32 * 0.000_173_205,
                generate_impact_posting_list_with_freqs_and_block_size(
                    doc_ids.clone(),
                    freqs,
                    vec![1; doc_ids.len()],
                    MAX_POSTING_BLOCK_SIZE,
                ),
                docs.len(),
            )
        });
        let mut wand = Wand::new(Operator::And, postings, &docs, VariedBm25ShapeScorer)
            .with_bulk_and_mode(BulkAndMode::Off)
            .with_score_first_and(is_score_first_enabled);
        let mut scored = Vec::new();
        while let Some((doc, cached_score)) = wand.next().unwrap() {
            let doc_id = doc.doc_id();
            let is_dense = doc_id < MAX_POSTING_BLOCK_SIZE as u64
                || doc_id > 2 * MAX_POSTING_BLOCK_SIZE as u64;
            assert_eq!(
                wand.and_candidate_score.is_some(),
                is_score_first_enabled && doc_id > 0 && is_dense
            );
            let score = if wand.and_candidate_score.is_some() {
                cached_score
            } else {
                wand.score_in_query_order(1)
            };
            scored.push((doc_id, score.to_bits()));
            if doc_id == 0 {
                assert!(wand.score_first_and_norm_k.get().is_none());
                wand.update_threshold(f32::from_bits(1), 1.0);
            }
        }
        scored
    };

    let classic = run(false);
    let score_first = run(true);
    assert_eq!(score_first, classic);
    assert_eq!(score_first.len(), total_docs as usize - 1);
}

#[test]
fn score_first_and_restores_shallow_probe_and_keeps_later_window() {
    let total_docs = 3 * MAX_POSTING_BLOCK_SIZE as u32;
    let mut docs = DocSet::default();
    for doc_id in 0..total_docs {
        docs.append(u64::from(doc_id), doc_id % 11 + 1);
    }
    let postings = (0..4)
        .map(|term| {
            let doc_ids = (0..total_docs).collect::<Vec<_>>();
            let freqs = doc_ids
                .iter()
                .map(|doc_id| {
                    if *doc_id + 1 == total_docs {
                        32
                    } else {
                        (*doc_id + term) % 4 + 1
                    }
                })
                .collect::<Vec<_>>();
            let doc_lengths = doc_ids
                .iter()
                .map(|doc_id| *doc_id % 11 + 1)
                .collect::<Vec<_>>();
            PostingIterator::with_query_weight(
                format!("t{term}"),
                term,
                term,
                0.002 + term as f32 * 0.000_31,
                generate_impact_posting_list_with_freqs_and_block_size(
                    doc_ids,
                    freqs,
                    doc_lengths,
                    MAX_POSTING_BLOCK_SIZE,
                ),
                docs.len(),
            )
        })
        .collect::<Vec<_>>();
    let mut wand = Wand::new(
        Operator::And,
        postings.into_iter(),
        &docs,
        VariedBm25ShapeScorer,
    )
    .with_score_first_and(true)
    .with_floor_mode(CompetitiveFloorMode::Inclusive);
    wand.threshold = f32::from_bits(1);

    assert_eq!(wand.and_advance_target(0), 0);
    assert!(wand.score_first_and_bounds_up_to.is_some());
    let internal_up_to = wand.up_to;
    let internal_suffix_bounds = wand.score_first_and_suffix_bounds.clone();
    let internal_dense_range = wand.score_first_and_dense_range;
    let (shallow_up_to, _) = wand.compound_shallow_bound(300);
    assert!(shallow_up_to >= 300);
    assert_eq!(wand.up_to, internal_up_to);
    assert_eq!(wand.score_first_and_suffix_bounds, internal_suffix_bounds);
    assert_eq!(wand.score_first_and_dense_range, internal_dense_range);

    wand.seek(300);
    assert!(wand.up_to.is_none());
    assert!(wand.score_first_and_suffix_bounds.is_empty());
    assert!(wand.score_first_and_dense_range.is_none());
    let mut best_score = 0.0_f32;
    let mut saw_late_winner = false;
    while let Some((doc, score)) = wand.next().unwrap() {
        let expected = wand.score_in_query_order(wand.documents.doc_length(&doc));
        assert_eq!(score.to_bits(), expected.to_bits());
        if score > best_score {
            best_score = score;
            wand.threshold = score;
        }
        if doc.doc_id() + 1 == u64::from(total_docs) {
            saw_late_winner = true;
        }
    }
    assert!(saw_late_winner);
    assert!(wand.and_window_stats.score_first_rejections > 0);
}

#[test]
fn score_first_and_reanchors_after_future_shallow_probe() {
    let run = |is_score_first_enabled| {
        let total_docs = 3 * MAX_POSTING_BLOCK_SIZE as u32;
        let postings = (0..4)
            .map(|term| {
                let doc_ids = (0..total_docs).collect::<Vec<_>>();
                let mut freqs = vec![1; doc_ids.len()];
                freqs[0] = 20;
                unit_length_impact_posting(term, doc_ids, freqs, total_docs as usize)
            })
            .collect::<Vec<_>>();
        let docs = unit_length_docs(total_docs as usize);
        let mut wand = Wand::new(
            Operator::And,
            postings.into_iter(),
            &docs,
            VariedBm25ShapeScorer,
        )
        .with_score_first_and(is_score_first_enabled);
        wand.threshold = 7.0;

        let _ = wand.compound_shallow_bound(600);
        let _ = wand.compound_shallow_bound(512);
        let (doc, cached_score) = wand.next().unwrap().unwrap();
        let score = if wand.and_candidate_score.is_some() {
            cached_score
        } else {
            wand.score_in_query_order(wand.documents.doc_length(&doc))
        };
        (doc.doc_id(), score.to_bits())
    };

    let classic = run(false);
    let score_first = run(true);
    assert_eq!(score_first, classic);
    assert_eq!(score_first.0, 0);
}

#[rstest]
fn score_first_and_inclusive_tie_uses_query_order(
    #[values(4_usize, 5_usize)] num_terms: usize,
    #[values(false, true)] is_quantized_scoring: bool,
) {
    let mut contributions = SmallVec::<[ScoreContribution; 8]>::new();
    let postings = (0..num_terms)
        .map(|term| {
            let position = (num_terms - term - 1) as u32;
            let doc_ids = (100 - term as u32..=100).collect::<Vec<_>>();
            let mut freqs = vec![1; doc_ids.len()];
            freqs[term] = term as u32 + 1;
            let query_weight = 0.001_882_293 + position as f32 * 0.000_173_205;
            contributions.push((
                (position, term as u32),
                query_weight * bm25_doc_weight_with_norm(term as u32 + 1, 0.4),
            ));
            PostingIterator::with_query_weight(
                format!("t{term}"),
                term as u32,
                position,
                query_weight,
                generate_impact_posting_list_with_freqs_and_block_size(
                    doc_ids.clone(),
                    freqs,
                    vec![1; doc_ids.len()],
                    MAX_POSTING_BLOCK_SIZE,
                ),
                101,
            )
        })
        .collect::<Vec<_>>();
    let expected_score = score_contributions_in_query_order(contributions);
    let mut docs = unit_length_docs(101);
    docs.set_quantized_scoring(is_quantized_scoring);
    let mut wand = Wand::new(
        Operator::And,
        postings.into_iter(),
        &docs,
        VariedBm25ShapeScorer,
    )
    .with_floor_mode(CompetitiveFloorMode::Inclusive);
    assert!(wand.score_first_and_enabled);
    wand.threshold = expected_score;

    let (doc, score) = wand.next().unwrap().unwrap();
    assert_eq!(doc.doc_id(), 100);
    assert_eq!(score.to_bits(), expected_score.to_bits());
}

#[rstest]
fn score_first_and_handles_u32_max_doc_id(#[values(0.0, 0.1)] floor: f32) {
    let postings = (0..4)
        .map(|term| unit_length_impact_posting(term, vec![u32::MAX], vec![1], 1))
        .collect::<Vec<_>>();
    let docs = CostOnlyDocuments {
        total_docs: 1,
        visible_cost_upper_bound: 1,
    };
    let mut wand = Wand::new(
        Operator::And,
        postings.into_iter(),
        &docs,
        VariedBm25ShapeScorer,
    )
    .with_score_first_and(true);
    wand.threshold = floor;

    assert_eq!(
        wand.next().unwrap().unwrap().0.doc_id(),
        u64::from(u32::MAX)
    );
    assert!(wand.score_first_and_dense_range.is_none());
    if floor == 0.0 {
        assert_eq!(wand.up_to, Some(TERMINATED_DOC_ID));
    }
    assert!(wand.next().unwrap().is_none());
}

#[rstest]
#[case::local_heap("local")]
#[case::shared_floor("shared")]
#[case::compound_floor("compound")]
fn score_first_and_replaces_zero_floor_window_after_floor_update(
    #[case] floor_source: &str,
    #[values(4, 5)] num_terms: u32,
) {
    let total_docs = MAX_POSTING_BLOCK_SIZE as u32 + 3;
    let docs = unit_length_docs(total_docs as usize);
    let postings = (0..num_terms)
        .map(|term| {
            let doc_ids = (0..total_docs).collect::<Vec<_>>();
            unit_length_impact_posting(term, doc_ids, vec![1; total_docs as usize], docs.len())
        })
        .collect();
    let params = FtsSearchParams::default();
    let metrics = NoOpMetricsCollector;
    let mut cursor = WandCursor::new(
        Operator::And,
        postings,
        &docs,
        Arc::new(MemBM25Scorer::new(
            total_docs as u64,
            total_docs as usize,
            std::collections::HashMap::new(),
        )),
        &params,
        &metrics,
    );
    assert!(cursor.wand.score_first_and_enabled);
    assert_eq!(cursor.next().unwrap(), Some(0));
    assert_eq!(cursor.wand.up_to, Some(TERMINATED_DOC_ID));
    assert_eq!(cursor.next().unwrap(), Some(1));
    assert_eq!(cursor.wand.up_to, Some(TERMINATED_DOC_ID));
    assert_eq!(cursor.advance(10).unwrap(), Some(10));
    assert_eq!(cursor.wand.up_to, Some(TERMINATED_DOC_ID));
    let current_score = cursor.current_score().unwrap();
    let shallow_up_to = cursor
        .advance_shallow(MAX_POSTING_BLOCK_SIZE as u64)
        .unwrap();
    let shallow_bound = cursor.score_upper_bound(shallow_up_to).unwrap();
    assert_eq!(cursor.wand.up_to, Some(TERMINATED_DOC_ID));
    assert!(cursor.wand.score_first_and_suffix_bounds.is_empty());
    assert!(cursor.wand.score_first_and_norm_k.get().is_none());

    let floor = f32::from_bits(1);
    match floor_source {
        "local" => cursor.wand.update_threshold(floor, 1.0),
        "shared" => {
            cursor.wand.shared_threshold = Some(Arc::new(AtomicU32::new(floor.to_bits())));
            cursor.wand.raise_to_shared_floor(1.0);
        }
        "compound" => cursor.set_min_competitive_score(floor).unwrap(),
        _ => unreachable!(),
    }
    assert!(cursor.wand.up_to.is_none());
    assert_eq!(cursor.doc(), Some(10));
    assert_eq!(
        cursor.current_score().unwrap().to_bits(),
        current_score.to_bits()
    );
    assert_eq!(
        cursor.score_upper_bound(shallow_up_to).unwrap(),
        shallow_bound
    );
    assert_eq!(cursor.next().unwrap(), Some(11));
    assert_eq!(cursor.wand.up_to, Some(MAX_POSTING_BLOCK_SIZE as u64 - 1));
    assert!(cursor.wand.score_first_and_dense_range.is_some());
    assert!(cursor.wand.and_candidate_score.is_some());
    assert_eq!(
        cursor.current_score().unwrap().to_bits(),
        current_score.to_bits()
    );
}

#[rstest]
fn score_first_and_underfilled_window_stays_unbounded(
    #[values(4, 5)] num_terms: u32,
    #[values(0, 5)] num_matches: u32,
) {
    let sparse_end = 5 * MAX_POSTING_BLOCK_SIZE as u32;
    let total_docs = sparse_end + num_matches;
    let docs = unit_length_docs(total_docs as usize);
    let make_postings = || {
        (0..num_terms)
            .map(|term| {
                let doc_ids = (term..sparse_end)
                    .step_by(num_terms as usize)
                    .chain(sparse_end..total_docs)
                    .collect::<Vec<_>>();
                unit_length_impact_posting(
                    term,
                    doc_ids.clone(),
                    vec![1; doc_ids.len()],
                    docs.len(),
                )
            })
            .collect::<Vec<_>>()
    };
    let run = |is_eligible| {
        let mut wand = Wand::new(
            Operator::And,
            make_postings().into_iter(),
            &docs,
            VariedBm25ShapeScorer,
        )
        .with_bulk_and_mode(BulkAndMode::Off);
        wand.score_first_and_enabled = is_eligible;
        let mut scored = Vec::new();
        while let Some((doc, _)) = wand.next().unwrap() {
            scored.push((doc.doc_id(), wand.score_in_query_order(1).to_bits()));
            if is_eligible {
                assert_eq!(wand.up_to, Some(TERMINATED_DOC_ID));
            }
        }
        if is_eligible {
            assert_eq!(wand.up_to, Some(TERMINATED_DOC_ID));
        }
        assert!(wand.score_first_and_suffix_bounds.is_empty());
        assert!(wand.score_first_and_dense_range.is_none());
        assert!(wand.score_first_and_norm_k.get().is_none());
        assert!(
            wand.lead
                .iter()
                .all(|posting| posting.impact_bound_computations() == 0)
        );
        scored
    };
    let expected = run(false);
    assert_eq!(run(true), expected);
    assert_eq!(expected.len(), num_matches as usize);

    let mut wand = Wand::new(
        Operator::And,
        make_postings().into_iter(),
        &docs,
        VariedBm25ShapeScorer,
    )
    .with_bulk_and_mode(BulkAndMode::Off);
    let results = wand
        .search(
            &FtsSearchParams::new().with_limit(Some(10)),
            &NoOpMetricsCollector,
        )
        .unwrap();
    assert_eq!(results.len(), num_matches as usize);
    assert_eq!(wand.threshold, 0.0);
    assert_eq!(wand.up_to, Some(TERMINATED_DOC_ID));
    let mut actual_docs = results
        .into_iter()
        .map(|candidate| candidate.document)
        .collect::<Vec<_>>();
    actual_docs.sort_unstable();
    assert_eq!(
        actual_docs,
        expected.into_iter().map(|(doc, _)| doc).collect::<Vec<_>>()
    );
}

#[test]
fn score_first_and_requires_bm25_shape_and_positive_floor() {
    let doc_ids = vec![0, 1];
    let make_postings = || {
        (0..4)
            .map(|term| {
                unit_length_impact_posting(term, doc_ids.clone(), vec![1, 1], doc_ids.len())
            })
            .collect::<Vec<_>>()
    };
    let docs = unit_length_docs(2);
    let mut wand = Wand::new(
        Operator::And,
        make_postings().into_iter(),
        &docs,
        UnitScorer,
    );

    assert!(!wand.score_first_and_enabled);
    assert_eq!(wand.next().unwrap().unwrap().0.doc_id(), 0);
    assert_eq!(wand.and_window_stats.score_first_rejections, 0);

    let scored = Arc::new(AtomicUsize::new(0));
    let mut underfilled = Wand::new(
        Operator::And,
        make_postings().into_iter(),
        &docs,
        CountingBm25ShapeScorer { scored },
    );
    assert!(underfilled.score_first_and_enabled);
    let results = underfilled
        .search(
            &FtsSearchParams::new().with_limit(Some(3)),
            &NoOpMetricsCollector,
        )
        .unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(underfilled.threshold, 0.0);
    assert_eq!(underfilled.and_window_stats.score_first_rejections, 0);
    assert!(underfilled.score_first_and_dense_range.is_none());
    assert!(underfilled.score_first_and_norm_k.get().is_none());

    let mut non_finite = Wand::new(
        Operator::And,
        make_postings().into_iter(),
        &docs,
        NonFiniteBoundBm25ShapeScorer,
    );
    assert!(non_finite.score_first_and_enabled);
    non_finite.threshold = 1.0;
    assert_eq!(non_finite.next().unwrap().unwrap().0.doc_id(), 0);
    assert!(non_finite.score_first_and_suffix_bounds.is_empty());
    assert!(non_finite.score_first_and_bounds_up_to.is_none());
    assert!(non_finite.score_first_and_dense_range.is_none());
    assert!(non_finite.and_candidate_score.is_none());
    assert_eq!(non_finite.and_window_stats.score_first_rejections, 0);
}

#[test]
fn score_first_and_selection_stays_within_modern_four_or_five_clause_path() {
    let docs = unit_length_docs(2);
    let modern = |num_terms, block_size| {
        (0..num_terms)
            .map(|term| {
                PostingIterator::with_query_weight(
                    format!("t{term}"),
                    term,
                    term,
                    1.0,
                    generate_impact_posting_list_with_freqs_and_block_size(
                        vec![0, 1],
                        vec![1, 1],
                        vec![1, 1],
                        block_size,
                    ),
                    docs.len(),
                )
            })
            .collect::<Vec<_>>()
    };

    for num_terms in [2, 3] {
        let wand = Wand::new(
            Operator::And,
            modern(num_terms, MAX_POSTING_BLOCK_SIZE).into_iter(),
            &docs,
            VariedBm25ShapeScorer,
        );
        assert!(!wand.score_first_and_enabled);
    }

    let plain = (0..4).map(|term| {
        PostingIterator::with_query_weight(
            format!("t{term}"),
            term,
            term,
            1.0,
            generate_posting_list(vec![0, 1], 1.0, None, false),
            docs.len(),
        )
    });
    assert!(!Wand::new(Operator::And, plain, &docs, VariedBm25ShapeScorer).score_first_and_enabled);

    let no_impact_non_256 = (0..4).map(|term| {
        PostingIterator::with_query_weight(
            format!("t{term}"),
            term,
            term,
            1.0,
            generate_posting_list(vec![0, 1], 1.0, None, true),
            docs.len(),
        )
    });
    assert!(
        !Wand::new(
            Operator::And,
            no_impact_non_256,
            &docs,
            VariedBm25ShapeScorer,
        )
        .score_first_and_enabled
    );

    assert!(
        !Wand::new(
            Operator::And,
            modern(4, crate::scalar::inverted::LEGACY_BLOCK_SIZE).into_iter(),
            &docs,
            VariedBm25ShapeScorer,
        )
        .score_first_and_enabled
    );
}

// The member split of a same-position group (`wand/posting/member_split.rs`).

/// Documents and, for term `t{i}`, its documents and frequencies, in posting
/// lists of `block_size`.
pub(super) struct SplitCorpus {
    docs: DocSet,
    lengths: Vec<u32>,
    terms: Vec<(Vec<u32>, Vec<u32>)>,
    block_size: usize,
    /// A term whose impact entries are all null, so each of its block bounds
    /// is infinite, as for a malformed entry.
    pub(super) unbounded_term: Option<usize>,
    /// Positions for phrases: on document `d` a clause at query position `q`
    /// is at `4 + d % 4 + q` where this holds for `(d, term)`, and its other
    /// occurrences are from 12 on.
    pub(super) holds_phrase_position: Option<fn(u32, usize) -> bool>,
}

impl SplitCorpus {
    pub(super) fn new(
        lengths: Vec<u32>,
        terms: Vec<(Vec<u32>, Vec<u32>)>,
        block_size: usize,
    ) -> Self {
        let mut docs = DocSet::default();
        for (doc, length) in lengths.iter().enumerate() {
            docs.append(doc as u64, *length);
        }
        Self {
            docs,
            lengths,
            terms,
            block_size,
            unbounded_term: None,
            holds_phrase_position: None,
        }
    }
}

#[cfg_attr(coverage, coverage(off))]
fn with_null_impact_entries(list: PostingList) -> PostingList {
    let PostingList::Compressed(mut list) = list else {
        unreachable!("only compressed lists hold impact entries");
    };
    let impacts = list.impacts.take().unwrap();
    let entries = impacts.entries();
    let entries = LargeBinaryArray::new(
        entries.offsets().clone(),
        entries.values().clone(),
        Some(NullBuffer::new_null(entries.len())),
    );
    list.impacts = Some(ImpactSkipData::new(entries, impacts.level0_len()).unwrap());
    PostingList::Compressed(list)
}

/// `(modulus, is_rare, max_frequency)`: a term on the documents whose draw is
/// a multiple of `modulus` (if rare, else on the others). `t0` and `t1` are a
/// strong rare and a weak common alternative, `t4` and `t5` another such pair.
const SPLIT_TERMS: [(u64, bool, u32); 6] = [
    (25, true, 4),
    (10, false, 2),
    (20, false, 3),
    (2, true, 3),
    (30, true, 4),
    (8, false, 2),
];

#[cfg_attr(coverage, coverage(off))]
fn split_corpus(seed: u64) -> SplitCorpus {
    let mut state = seed; // SplitMix64
    let mut draw = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mixed = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    };
    let num_docs = 6 * BLOCK_SIZE as u32;
    let lengths: Vec<u32> = (0..num_docs).map(|_| 1 + (draw() % 24) as u32).collect();
    let terms = (SPLIT_TERMS.iter())
        .map(|&(modulus, is_rare, max_frequency)| {
            (0..num_docs)
                .filter_map(|doc| {
                    let d = draw();
                    let frequency = 1 + (d >> 8) as u32 % max_frequency;
                    ((d % modulus == 0) == is_rare).then_some((doc, frequency))
                })
                .unzip()
        })
        .collect();
    SplitCorpus::new(lengths, terms, crate::scalar::inverted::LEGACY_BLOCK_SIZE)
}

/// The AND of `clauses` (terms of `corpus`; two or more form a same-position
/// group), each group with or without its member split.
#[cfg_attr(coverage, coverage(off))]
pub(super) fn split_conjunction<'a>(
    corpus: &'a SplitCorpus,
    clauses: &[&[usize]],
    is_split_enabled: bool,
) -> Wand<'a, MemBM25Scorer, DocSet> {
    let num_docs = corpus.lengths.len();
    let total_length = corpus.lengths.iter().map(|length| u64::from(*length)).sum();
    let token_docs = corpus.terms.iter().enumerate();
    let token_docs = token_docs.map(|(id, (docs, _))| (format!("t{id}"), docs.len()));
    let scorer = MemBM25Scorer::new(total_length, num_docs, token_docs.collect());
    // A member records its frequency under a term index past every position.
    let all_lengths = &corpus.lengths;
    let posting = |id: usize, term_index: usize, query_position: u32| {
        let (docs, frequencies) = &corpus.terms[id];
        let lengths = docs.iter().map(|doc| all_lengths[*doc as usize]).collect();
        let mut list = generate_impact_posting_list_with_freqs_and_block_size(
            docs.clone(),
            frequencies.clone(),
            lengths,
            corpus.block_size,
        );
        if corpus.unbounded_term == Some(id) {
            list = with_null_impact_entries(list);
        }
        if let (Some(holds), PostingList::Compressed(list)) =
            (corpus.holds_phrase_position, &mut list)
        {
            let (codec, mut block_offsets, mut bytes) =
                (PositionStreamCodec::PackedDelta, vec![], vec![]);
            let blocks =
                (docs.chunks(corpus.block_size)).zip(frequencies.chunks(corpus.block_size));
            for (docs, frequencies) in blocks {
                let positions = docs.iter().zip(frequencies).flat_map(|(&doc, &frequency)| {
                    let phrase = holds(doc, id).then_some(4 + doc % 4 + query_position);
                    let others = frequency - u32::from(phrase.is_some());
                    let others = (0..others).map(move |k| 12 + 3 * k + (doc ^ id as u32) % 3);
                    phrase.into_iter().chain(others)
                });
                block_offsets.push(bytes.len() as u32);
                let positions = positions.collect::<Vec<_>>();
                encode_position_stream_block_into(&positions, frequencies, codec, &mut bytes)
                    .unwrap();
            }
            let stream = SharedPositionStream::new(codec, block_offsets, bytes::Bytes::from(bytes));
            list.positions = Some(CompressedPositionStorage::SharedStream(stream));
        }
        let (token, weight) = (format!("t{id}"), scorer.query_weight(&format!("t{id}")));
        let term_index = term_index as u32;
        PostingIterator::with_query_weight(token, id as u32, term_index, weight, list, num_docs)
    };
    let postings = (clauses.iter().enumerate())
        .map(|(position, terms)| {
            let (id, position) = (terms[0], position as u32);
            if terms.len() == 1 {
                return posting(id, position as usize, position);
            }
            let members = terms
                .iter()
                .map(|id| posting(*id, clauses.len() + id, position));
            let token = format!("t{id}");
            let members = members.collect();
            let group = PostingIterator::same_position_union(token, id as u32, position, members);
            let group = group.unwrap();
            if is_split_enabled {
                group
            } else {
                group.without_member_split()
            }
        })
        .collect::<Vec<_>>();
    Wand::new(Operator::And, postings.into_iter(), &corpus.docs, scorer)
}

/// Each candidate's document, `(term_index, frequency)` pairs and length, the
/// number of candidates scored, the floor left shared with siblings and the
/// number of phrase position checks.
pub(super) type SplitSearch = (Vec<(u64, Vec<(u32, u32)>, u32)>, usize, Option<u32>, usize);

/// Search `clauses` at `limit` in `mode`, sharing a floor with sibling
/// partitions from `shared_floor` when one is given; also returns the window
/// stats and the number of clause bound slots.
#[cfg_attr(coverage, coverage(off))]
pub(super) fn split_search(
    corpus: &SplitCorpus,
    clauses: &[&[usize]],
    limit: Option<usize>,
    phrase_slop: Option<u32>,
    is_split_enabled: bool,
    shared_floor: Option<f32>,
    mode: BulkAndMode,
) -> (SplitSearch, AndWindowStats, usize) {
    let mut wand = split_conjunction(corpus, clauses, is_split_enabled).with_bulk_and_mode(mode);
    let shared = shared_floor.map(|floor| Arc::new(AtomicU32::new(floor.to_bits())));
    if let Some(shared) = &shared {
        wand = wand.with_shared_threshold(shared.clone());
    }
    let metrics = LocalMetricsCollector::default();
    let mut params = FtsSearchParams::new().with_limit(limit);
    params.phrase_slop = phrase_slop;
    let hits = wand.search(&params, &metrics);
    let hits = hits
        .unwrap()
        .into_iter()
        .map(|hit| (hit.document, hit.freqs, hit.doc_length));
    let comparisons = metrics.comparisons.load(Ordering::Relaxed);
    let floor_bits = shared.map(|shared| shared.load(Ordering::Relaxed));
    let stats = std::mem::take(&mut wand.and_window_stats);
    let num_bounds = wand.and_clause_bounds.len();
    let num_checks = wand.phrase_position_checks.get();
    let hits = (hits.collect(), comparisons, floor_bits, num_checks);
    (hits, stats, num_bounds)
}

/// The floor a search of `clauses` at limit 10 publishes to its siblings.
#[cfg_attr(coverage, coverage(off))]
pub(super) fn published_floor(
    corpus: &SplitCorpus,
    clauses: &[&[usize]],
    phrase_slop: Option<u32>,
) -> f32 {
    let ((_, _, floor_bits, _), _, _) = split_search(
        corpus,
        clauses,
        Some(10),
        phrase_slop,
        false,
        Some(f32::NEG_INFINITY),
        BulkAndMode::Off,
    );
    f32::from_bits(floor_bits.unwrap())
}

/// The split returns what the unsplit group returns: candidates, order, pairs,
/// lengths and the number scored, alone and under a sibling's floor (a
/// matching document's score, tied while inclusive, then taken over by the
/// search's own k-th).
#[rstest]
#[case::group_follows_a_plain_clause(&[&[0, 1][..], &[3]], true)]
#[case::group_leads_a_dense_clause(&[&[0, 3][..], &[2]], true)]
#[case::two_groups_and_a_plain_clause(&[&[0, 1][..], &[4, 5], &[3]], true)]
#[case::group_of_four_and_two_plain_clauses(&[&[0, 1, 4, 5][..], &[2], &[3]], true)]
// `t0` is longer than `t4`: no split can shorten the conjunction.
#[case::ruled_out(&[&[0, 1][..], &[4]], false)]
fn test_member_split_matches_unsplit_group(
    #[case] clauses: &[&[usize]],
    #[case] is_split_expected: bool,
) {
    let corpus = split_corpus(0);
    let sibling_floor = published_floor(&corpus, clauses, None);
    for shared_floor in [None, Some(sibling_floor)] {
        for limit in [None, Some(100), Some(10), Some(3), Some(1)] {
            let search = |is_split| {
                split_search(
                    &corpus,
                    clauses,
                    limit,
                    None,
                    is_split,
                    shared_floor,
                    BulkAndMode::Off,
                )
            };
            let ((split, stats, num_bounds), (unsplit, unsplit_stats, _)) =
                (search(true), search(false));
            assert_eq!(split, unsplit, "{limit:?} {shared_floor:?}");
            assert_eq!(unsplit_stats.windows_with_non_essential_members, 0);
            assert_eq!(num_bounds > 0, is_split_expected);
            if limit != Some(10) || shared_floor.is_some() {
                continue;
            }
            if is_split_expected {
                // In use, and stepping over documents instead of rejecting them.
                assert!(stats.windows_with_non_essential_members > 0 && stats.member_catch_ups > 0);
                assert!(stats.per_document_rejections < unsplit_stats.per_document_rejections);
            } else {
                assert_eq!(stats.groups_read_for_a_split, 0);
            }
        }
    }
}

/// Split a group of members `(documents, block bounds)` for a window ending at
/// `up_to`; returns it, whether it split and how often the rule was asked.
#[cfg_attr(coverage, coverage(off))]
fn split_in_window(
    members: &[(Vec<u32>, Vec<f32>)],
    up_to: u64,
    cannot_compete: impl Fn(f32) -> bool,
) -> (PostingIterator, bool, usize) {
    let members = (members.iter().zip(0..))
        .map(|((docs, bounds), id)| {
            let max = bounds.iter().copied().fold(0.0, f32::max);
            let frequencies = vec![1; docs.len()];
            let bounds = Some(bounds.clone());
            let list =
                generate_posting_list_with_freqs(docs.clone(), frequencies, max, bounds, true);
            PostingIterator::with_query_weight(format!("t{id}"), id, 1 + id, 1.0, list, 10_000)
        })
        .collect();
    let mut group = PostingIterator::same_position_union("t0".to_owned(), 0, 0, members).unwrap();
    group.shallow_next(0);
    let num_asked = Cell::new(0);
    let is_split = group.split_members(&UnitScorer, up_to, |bound| {
        num_asked.set(num_asked.get() + 1);
        cannot_compete(bound)
    });
    (group, is_split, num_asked.get())
}

/// A member's bound holds only to its block's end, so a window ending past the
/// block of a would-be non-essential member keeps the group whole.
#[test]
fn test_member_split_needs_the_window_within_the_non_essential_members_blocks() {
    let size = BLOCK_SIZE as u32;
    let blocks = |start| (0..size).chain(start..start + size).collect::<Vec<_>>();
    // `t1` is weak in its first block, strong in its second.
    let members = |t0_start, t1_start| {
        [
            (blocks(t0_start), vec![5.0, 5.0]),
            (blocks(t1_start), vec![1.0, 9.0]),
        ]
    };
    let lists = Some((&[0_usize][..], &[1_usize][..]));
    let (group, is_split, num_asked) = split_in_window(&members(2_000, 1_000), 1_000, |_| true);
    assert_eq!(group.block_end_doc(), 999);
    assert_eq!((is_split, num_asked), (false, 1));
    let (group, is_split, _) = split_in_window(&members(2_000, 1_000), 999, |bound| bound < 1.5);
    assert!(is_split && group.member_split_lists() == lists);
    // `t0`, essential, starts its next block at 1,000, inside the window.
    let (group, is_split, _) = split_in_window(&members(1_000, 2_000), 1_000, |bound| bound < 1.5);
    assert!(is_split && group.member_split_lists() == lists);
}

/// Where the other clauses' bounds alone can compete (under a floor below
/// every block bound of `t3`), the members are not even read for a split.
#[test]
fn test_member_split_reads_no_member_where_the_other_clauses_alone_can_compete() {
    let corpus = split_corpus(0);
    let clauses: &[&[usize]] = &[&[0, 1], &[3]];
    let stats_under = |floor| {
        split_search(
            &corpus,
            clauses,
            Some(1_000),
            None,
            true,
            Some(floor),
            BulkAndMode::Off,
        )
        .1
    };
    let stats = stats_under(f32::MIN_POSITIVE);
    let num_split = stats.windows_with_non_essential_members;
    assert_eq!((stats.groups_read_for_a_split, num_split), (0, 0));
    let stats = stats_under(published_floor(&corpus, clauses, None));
    assert!(stats.groups_read_for_a_split > 0 && stats.windows_with_non_essential_members > 0);
}

/// The candidates with score bits, how many came before the seek, and the
/// seek's candidate and target.
type SeekRun = (Vec<(u64, u32)>, usize, (u64, u64));

/// Step the AND of `t0 | t1` and `t3` under `floor` to the `n`-th candidate
/// with the group split (or, unsplit, to `unsplit_at`) and `seek` from there,
/// inside the window or, with the group moved past the target by its
/// essential members, to the next document.
#[cfg_attr(coverage, coverage(off))]
fn seek_in_a_split_window(
    corpus: &SplitCorpus,
    floor: f32,
    is_group_past_the_target: bool,
    n: usize,
    unsplit_at: Option<(u64, u64)>,
) -> Option<SeekRun> {
    let mut wand = split_conjunction(corpus, &[&[0, 1], &[3]], unsplit_at.is_none());
    wand.threshold = floor;
    // `t3` is shorter than the group, so the group is the second clause.
    assert_eq!(wand.lead[1].member_doc_ids().len(), 2);
    let mut candidates = Vec::new();
    let mut next_candidate = |wand: &mut Wand<'_, MemBM25Scorer, DocSet>| {
        let (doc, _) = wand.next().unwrap()?;
        let score = wand.score_in_query_order(wand.documents.doc_length(&doc));
        candidates.push((doc.doc_id(), score.to_bits()));
        Some((doc.doc_id(), candidates.len()))
    };
    let mut num_split_passed = 0;
    let (candidate, target, num_before) = loop {
        let (doc, num_before) = next_candidate(&mut wand)?;
        let is_split = wand.lead[1].member_split_lists().is_some();
        match unsplit_at {
            Some((candidate, target)) if candidate == doc => break (candidate, target, num_before),
            None if is_split && num_split_passed == n => {
                let target = if is_group_past_the_target {
                    doc + 1
                } else {
                    doc + 1 + (wand.up_to?.max(doc) - doc) / 2
                };
                break (doc, target, num_before);
            }
            None if is_split => num_split_passed += 1,
            _ => {}
        }
    };
    if is_group_past_the_target {
        wand.lead[1].next_doc_id(candidate + 1, false);
        let group_doc = wand.lead[1].current_doc_id();
        let member_docs = wand.lead[1].member_doc_ids();
        let is_behind =
            |index: &&usize| member_docs[**index].is_some_and(|doc| Some(doc) < group_doc);
        if unsplit_at.is_none() {
            let (_, non_essential) = wand.lead[1].member_split_lists()?;
            non_essential.iter().find(is_behind)?;
        }
    }
    wand.seek(target);
    let group = &wand.lead[1];
    assert!(group.member_split_lists().is_none());
    let member_docs = group.member_doc_ids();
    let (lowest_member_doc, group_doc) =
        (member_docs.iter().flatten().min(), group.current_doc_id());
    assert!(lowest_member_doc.copied() >= group_doc, "{member_docs:?}");
    while next_candidate(&mut wand).is_some() {}
    Some((candidates, num_before, (candidate, target)))
}

/// `seek` ends a split in force, with the group behind the target or past it
/// (its non-essential members must come up); candidates and scores around it
/// are the unsplit group's.
#[rstest]
#[case::group_behind_the_target(false)]
#[case::group_past_the_target(true)]
fn test_member_split_ends_at_seek(#[case] is_group_past_the_target: bool) {
    // This corpus splits a group before the last candidate at the sibling floor.
    let corpus = split_corpus(1);
    let floor = published_floor(&corpus, &[&[0, 1], &[3]], None);
    let seek = |n, at| seek_in_a_split_window(&corpus, floor, is_group_past_the_target, n, at);
    let split = (0..64)
        .filter_map(|n| seek(n, None))
        .find(|(candidates, num_before, _)| candidates.len() > *num_before)
        .expect("a split window with candidates after the seek");
    assert_eq!(seek(0, Some(split.2)), Some(split));
}

/// Only finite, non-negative bounds can be non-essential; `NaN` sorts last.
#[rstest]
#[case::nan_stays_essential(
    [5.0, f32::NAN, 4.0, 1.0],
    (true, 2),
    Some((&[0, 1, 2][..], &[3][..]))
)]
#[case::negative([5.0, -1.0, 4.0, 1.0], (false, 0), None)]
#[case::infinite_or_nan([f32::INFINITY, f32::NAN, f32::INFINITY, f32::INFINITY], (false, 0), None)]
fn test_member_split_non_finite_and_negative_member_bounds(
    #[case] bounds: [f32; 4],
    #[case] is_split_and_num_asked: (bool, usize),
    #[case] lists: Option<(&[usize], &[usize])>,
) {
    let members = bounds.map(|bound| (vec![0, 10, 20], vec![bound]));
    let (group, is_split, num_asked) = split_in_window(&members, 100, |bound| bound < 4.5);
    assert_eq!((is_split, num_asked), is_split_and_num_asked);
    assert_eq!(group.member_split_lists(), lists);
}

/// The cut: the shortest member may hold two thirds of the shortest clause.
#[rstest]
#[case::two_thirds(2, 3, true)]
#[case::just_below(66, 100, true)]
#[case::just_above(67, 100, false)]
#[case::equal(5, 5, false)]
#[case::saturated(usize::MAX, usize::MAX, true)]
fn test_member_split_may_shorten_up_to_two_thirds(
    #[case] least_member_cost: usize,
    #[case] shortest_clause_cost: usize,
    #[case] expected: bool,
) {
    assert_eq!(
        member_split_may_shorten(least_member_cost, shortest_clause_cost),
        expected
    );
}

/// The clause bound slots of a splittable conjunction are charged.
#[test]
fn test_member_split_clause_bounds_are_reserved() -> Result<()> {
    let corpus = split_corpus(0);
    let clauses: &[&[usize]] = &[&[0, 1], &[2], &[3]];
    let wand = split_conjunction(&corpus, clauses, true);
    assert_eq!(wand.and_clause_bounds.len(), clauses.len());
    let reserved_bytes = wand.head.capacity() * size_of::<HeadPosting>()
        + wand.lead.capacity() * size_of::<Box<PostingIterator>>()
        + clauses.len() * (size_of::<PostingIterator>() + size_of::<f32>());
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let wand = wand.with_memory(Some(&memory), None)?;
    assert_eq!(pool.reserved(), reserved_bytes);
    drop(wand);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}
