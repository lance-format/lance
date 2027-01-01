// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::Array;

use super::super::posting::FREQ_LUT_BUCKETS;
use super::super::wide_window::{WIDE_MAX_SPAN, wide_auto_gate, wide_gate, wide_span_gate};
use super::*;
use crate::scalar::inverted::LEGACY_BLOCK_SIZE;
use crate::scalar::inverted::impact::ImpactSkipData;

type WideRow = (u64, u32, Vec<(u32, u32)>);

/// One conjunction run: the rows, the score bits of each row, the k-th score
/// bits published to the shared floor, and the window counters.
#[derive(Debug)]
struct WideRun {
    rows: Vec<WideRow>,
    scores: Vec<u32>,
    floor: u32,
    windows: usize,
    fit_windows: usize,
    blocks_skipped: usize,
    lead_freq_decodes: usize,
    pairwise_windows: usize,
}

fn run_wide_path<S: Scorer>(
    build: &impl Fn() -> Vec<PostingIterator>,
    docs: &DocSet,
    scorer: &impl Fn() -> S,
    params: &FtsSearchParams,
    mode: BulkAndMode,
    wide: WideOverride,
) -> WideRun {
    let floor = Arc::new(AtomicU32::new(0.0_f32.to_bits()));
    let mut wand = Wand::new(Operator::And, build().into_iter(), docs, scorer())
        .with_bulk_and_mode(mode)
        .with_bulk_and_wide(wide)
        .with_shared_threshold(floor.clone());
    let hits = wand.search(params, &NoOpMetricsCollector).unwrap();
    let mut rows = hits
        .into_iter()
        .map(|hit| {
            (
                (hit.document, hit.doc_length, hit.freqs.into_vec()),
                hit.score.to_bits(),
            )
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    let (rows, scores) = rows.into_iter().unzip();
    let stats = &wand.and_window_stats;
    WideRun {
        rows,
        scores,
        floor: floor.load(Ordering::Relaxed),
        windows: stats.wide_windows,
        fit_windows: stats.wide_fit_windows,
        blocks_skipped: stats.wide_blocks_skipped,
        lead_freq_decodes: stats.wide_lead_freq_decodes,
        pairwise_windows: stats.pairwise_intersections,
    }
}

/// The classic loop and the bulk path with the wide window following the gate
/// or forced on must return the same rows with the same score bits and
/// publish the same k-th score bits. Returns the forced run so callers can
/// check its counters.
fn assert_wide_paths_agree<S: Scorer>(
    build: &impl Fn() -> Vec<PostingIterator>,
    docs: &DocSet,
    scorer: &impl Fn() -> S,
    params: &FtsSearchParams,
) -> WideRun {
    let classic = run_wide_path(
        build,
        docs,
        scorer,
        params,
        BulkAndMode::Off,
        WideOverride::Off,
    );
    let auto = run_wide_path(
        build,
        docs,
        scorer,
        params,
        BulkAndMode::On,
        WideOverride::Auto,
    );
    assert_eq!(auto.rows, classic.rows, "Auto changed the rows");
    assert_eq!(auto.scores, classic.scores, "Auto changed a score");
    assert_eq!(auto.floor, classic.floor, "Auto changed the k-th score");
    let always = run_wide_path(
        build,
        docs,
        scorer,
        params,
        BulkAndMode::On,
        WideOverride::Always,
    );
    assert_eq!(always.rows, classic.rows, "Always changed the rows");
    assert_eq!(always.scores, classic.scores, "Always changed a score");
    assert_eq!(always.floor, classic.floor, "Always changed the k-th score");
    always
}

/// A clause from (doc, frequency) pairs. 256-document blocks carry impact
/// data; 128-document blocks carry stored block maxima.
fn wide_clause(
    term: u32,
    weight: f32,
    docs: &[(u32, u32)],
    block_size: usize,
    num_docs: usize,
) -> PostingIterator {
    let ids = docs.iter().map(|&(doc, _)| doc).collect::<Vec<_>>();
    let freqs = docs.iter().map(|&(_, freq)| freq).collect::<Vec<_>>();
    let list = if block_size == MAX_POSTING_BLOCK_SIZE {
        let lengths = vec![1; ids.len()];
        generate_impact_posting_list_with_freqs_and_block_size(ids, freqs, lengths, block_size)
    } else {
        let max_freq = freqs.iter().copied().max().unwrap_or(1);
        generate_posting_list_with_freqs(ids, freqs, weight * max_freq as f32, None, true)
    };
    PostingIterator::with_query_weight(format!("t{term}"), term, term, weight, list, num_docs)
}

/// A phrase clause from (doc, positions) pairs, with at most four positions
/// per document so the stored maximum stays a bound.
fn wide_phrase_clause(
    term: u32,
    weight: f32,
    docs: &[(u32, Vec<u32>)],
    num_docs: usize,
) -> PostingIterator {
    let ids = docs.iter().map(|&(doc, _)| doc).collect::<Vec<_>>();
    let positions = docs.iter().map(|(_, pos)| pos.clone()).collect::<Vec<_>>();
    let list = generate_posting_list_with_positions(ids, positions, weight * 4.0, true);
    PostingIterator::with_query_weight(format!("t{term}"), term, term, weight, list, num_docs)
}

fn unit_length_docs(num_docs: usize) -> DocSet {
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(doc_id as u64, 1);
    }
    docs
}

const WIDE_LIMITS: [usize; 4] = [1, 3, 10, 100];

fn wide_params(limit: usize) -> FtsSearchParams {
    FtsSearchParams::default().with_limit(Some(limit))
}

/// A 384-posting lead plus `follower_docs` postings split evenly across the
/// followers. With 128-document blocks, 6144 follower postings put
/// `8 * followers_cost` exactly on `block_size * lead_cost`.
fn gate_fixture(
    num_docs: usize,
    follower_docs: u32,
    clauses: usize,
) -> impl Fn() -> Vec<PostingIterator> {
    move || {
        let lead = (0..384u32).map(|doc| (doc, 1)).collect::<Vec<_>>();
        let share = (follower_docs / (clauses as u32 - 1).max(1)).max(1);
        let mut postings = vec![wide_clause(0, 1.0, &lead, LEGACY_BLOCK_SIZE, num_docs)];
        for term in 1..clauses {
            let docs = (0..share).map(|doc| (doc, 1)).collect::<Vec<_>>();
            postings.push(wide_clause(
                term as u32,
                1.0,
                &docs,
                LEGACY_BLOCK_SIZE,
                num_docs,
            ));
        }
        postings
    }
}

fn gate_probe(docs: &DocSet, follower_docs: u32, clauses: usize, limit: usize) -> WideRun {
    run_wide_path(
        &gate_fixture(docs.len(), follower_docs, clauses),
        docs,
        &|| UnitScorer,
        &wide_params(limit),
        BulkAndMode::On,
        WideOverride::Auto,
    )
}

#[test]
fn wide_gate_thresholds() {
    assert!(!wide_gate(0, 100), "zero lead never opens");
    assert!(!wide_gate(1, 3), "3 < 4 * 1");
    assert!(wide_gate(1, 4), "equality opens the gate");
    assert!(!wide_gate(384, 1_535), "1535 < 4 * 384");
    assert!(wide_gate(384, 1_536), "equality opens the gate");
    // Division keeps the extreme `u64::MAX` boundaries exact.
    assert!(wide_gate(1, u64::MAX));
    assert!(!wide_gate(u64::MAX, 1));
    assert!(!wide_gate(u64::MAX, u64::MAX));
    assert!(wide_gate(u64::MAX / 4, u64::MAX));

    // Span gate requires at least two follower blocks per estimated span.
    assert_eq!(WIDE_MAX_SPAN, 65_536);
    assert!(!wide_span_gate(1, 255, 128, 1));
    assert!(wide_span_gate(1, 256, 128, 1));
    assert!(!wide_span_gate(1, 511, 256, 1));
    assert!(wide_span_gate(1, 512, 256, 1));
    assert!(!wide_span_gate(100, 511, 128, 65_537));
    assert!(wide_span_gate(100, 512, 128, 65_537));
    assert!(!wide_auto_gate(10, 200, 128, 8_192));
    assert!(wide_auto_gate(10, 256, 128, 8_192));
}

/// Auto stays narrow when the densest follower cannot cover two blocks per
/// estimated span, while Always still bypasses both gates.
#[test]
fn wide_auto_keeps_single_block_sparse_queries_narrow() {
    let docs = unit_length_docs(8_192);
    let lead = (0..10u32).map(|doc| (doc * 10, 1)).collect::<Vec<_>>();
    let sparse_follower = (0..200u32).map(|doc| (doc * 10, 1)).collect::<Vec<_>>();
    let multi_block_follower = (0..256u32).map(|doc| (doc * 10, 1)).collect::<Vec<_>>();
    let sparse = || {
        vec![
            wide_clause(0, 1.0, &lead, LEGACY_BLOCK_SIZE, 8_192),
            wide_clause(1, 1.0, &sparse_follower, LEGACY_BLOCK_SIZE, 8_192),
        ]
    };
    let multi = || {
        vec![
            wide_clause(0, 1.0, &lead, LEGACY_BLOCK_SIZE, 8_192),
            wide_clause(1, 1.0, &multi_block_follower, LEGACY_BLOCK_SIZE, 8_192),
        ]
    };
    let auto_sparse = run_wide_path(
        &sparse,
        &docs,
        &|| UnitScorer,
        &wide_params(1),
        BulkAndMode::On,
        WideOverride::Auto,
    );
    assert_eq!(
        auto_sparse.windows + auto_sparse.fit_windows,
        0,
        "{auto_sparse:?}"
    );
    let always = assert_wide_paths_agree(&sparse, &docs, &|| UnitScorer, &wide_params(1));
    assert!(always.windows > 0, "Always bypasses the span gate");
    let auto_multi = run_wide_path(
        &multi,
        &docs,
        &|| UnitScorer,
        &wide_params(1),
        BulkAndMode::On,
        WideOverride::Auto,
    );
    assert!(auto_multi.windows > 0, "{auto_multi:?}");
    assert_eq!(auto_multi.rows, auto_sparse.rows);
}

/// A query built so that `max_follower_cost == 4 * lead_cost` opens the Auto
/// gate, and one follower posting less stays narrow.
#[rstest]
#[case::two_clauses(2)]
#[case::three_clauses(3)]
fn wide_gate_opens_at_exact_equality(#[case] clauses: usize) {
    let docs = unit_length_docs(8_192);
    let followers = clauses as u32 - 1;
    // `gate_fixture` gives each follower `follower_docs / followers` postings,
    // with `lead_cost = 384`, so `1536 * followers` puts each follower at 1536
    // (`== 4 * 384`), while `1536 * followers - 1` puts each at 1535 (`< 4 * 384`).
    let open = gate_probe(&docs, 1_536 * followers, clauses, 1);
    assert!(open.windows > 0, "{open:?}");
    let closed = gate_probe(&docs, 1_536 * followers - 1, clauses, 1);
    assert_eq!(closed.windows + closed.fit_windows, 0, "{closed:?}");
    assert_eq!(open.rows, closed.rows, "the gate must not change results");
}

#[test]
fn wide_gate_opens_for_every_clause_count_from_two() {
    let docs = unit_length_docs(8_192);
    for clauses in [2usize, 3, 4, 5, 6] {
        let probe = gate_probe(&docs, 1_536 * (clauses as u32 - 1), clauses, 1);
        assert!(probe.windows > 0, "{clauses}: {probe:?}");
    }
    // One clause has no follower to cut the lead block.
    let single = gate_probe(&docs, 1_536, 1, 1);
    assert_eq!(single.windows + single.fit_windows, 0, "{single:?}");
    // Four clauses just below 4x stay narrow (`1535` postings per follower).
    let closed = gate_probe(&docs, 1_535 * 3, 4, 1);
    assert_eq!(closed.windows + closed.fit_windows, 0, "{closed:?}");
}

/// A balanced query fails the gate. A skewed query whose narrow window already
/// reaches the lead block end passes it but keeps the narrow window.
#[test]
fn wide_gate_keeps_balanced_and_aligned_queries_narrow() {
    let num_docs = 2_048usize;
    let docs = unit_length_docs(num_docs);
    let all = (0..num_docs as u32)
        .map(|doc| (doc, 1 + doc % 3))
        .collect::<Vec<_>>();
    let balanced = move || {
        vec![
            wide_clause(0, 1.0, &all, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(1, 0.7, &all, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(2, 0.4, &all, LEGACY_BLOCK_SIZE, num_docs),
        ]
    };
    let auto = run_wide_path(
        &balanced,
        &docs,
        &|| UnitScorer,
        &wide_params(10),
        BulkAndMode::On,
        WideOverride::Auto,
    );
    assert_eq!((auto.windows, auto.fit_windows), (0, 0));
    let always = assert_wide_paths_agree(&balanced, &docs, &|| UnitScorer, &wide_params(10));
    assert!(always.windows > 0, "Always bypasses the gate");

    let aligned = gate_probe(&docs, 6_144, 2, 1);
    assert!(aligned.fit_windows > 0, "{aligned:?}");
}

/// Scattered clause densities make followers cross lead blocks. The clauses are
/// about equally dense, so below sixteen clauses the gate keeps them narrow and
/// the forced wide window carries the comparison.
#[rstest]
#[case::k2(2)]
#[case::k3(3)]
#[case::k4(4)]
#[case::k5(5)]
#[case::k8(8)]
#[case::k16(16)]
fn wide_window_matches_classic_on_bulk_corpus(#[case] num_clauses: usize) {
    let (docs, build) = bulk_corpus(num_clauses);
    let mut windows = 0;
    for limit in WIDE_LIMITS {
        windows +=
            assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &wide_params(limit)).windows;
        // Length-dependent BM25 scores are inexact, so their bits also check
        // the summation order and the norm cache.
        windows += assert_wide_paths_agree(
            &build,
            &docs,
            &|| VariedBm25ShapeScorer,
            &wide_params(limit),
        )
        .windows;
    }
    assert!(windows > 0);
}

/// With inexact BM25 scores over real document lengths the gate opens the wide
/// window, and every path still returns the same rows with the same score bits.
#[rstest]
#[case::k2(2)]
#[case::k3(3)]
#[case::k4(4)]
#[case::k5(5)]
fn wide_window_matches_classic_with_bm25_scores(#[case] num_clauses: usize) {
    let (docs, build) = skewed_bm25_corpus(num_clauses);
    let scorer = || VariedBm25ShapeScorer;
    for limit in WIDE_LIMITS {
        let always = assert_wide_paths_agree(&build, &docs, &scorer, &wide_params(limit));
        assert!(!always.rows.is_empty());
        let auto = run_wide_path(
            &build,
            &docs,
            &scorer,
            &wide_params(limit),
            BulkAndMode::On,
            WideOverride::Auto,
        );
        assert!(auto.windows > 0, "{limit}: {auto:?}");
    }
}

/// With two or three clauses the BM25 bounds of a follower block plus the
/// clauses after it fall below the floor for every candidate in some blocks,
/// so the wide window skips those blocks.
#[rstest]
#[case::k2(2)]
#[case::k3(3)]
fn wide_window_skips_follower_blocks_with_bm25_bounds(#[case] num_clauses: usize) {
    let (docs, build) = skewed_bm25_corpus(num_clauses);
    let scorer = || VariedBm25ShapeScorer;
    let skipped = [1, 3]
        .into_iter()
        .map(|limit| {
            run_wide_path(
                &build,
                &docs,
                &scorer,
                &wide_params(limit),
                BulkAndMode::On,
                WideOverride::Auto,
            )
            .blocks_skipped
        })
        .sum::<usize>();
    assert!(skipped > 0);
}

/// A wand factor up to one never prunes past the exact floor, so every path
/// keeps the classic results. Above one a candidate is dropped only when its
/// bound cannot reach the factor times the floor: every returned score is
/// still exact, and a document missing from the approximate results scores at
/// most the factor times the published k-th score.
#[rstest]
#[case::k2(2)]
#[case::k3(3)]
fn wide_window_wand_factor_bounds_what_it_drops(#[case] num_clauses: usize) {
    let (docs, build) = skewed_bm25_corpus(num_clauses);
    let scorer = || VariedBm25ShapeScorer;
    for factor in [0.0, 0.5, 1.0] {
        for limit in WIDE_LIMITS {
            let params = wide_params(limit).with_wand_factor(factor);
            assert_wide_paths_agree(&build, &docs, &scorer, &params);
        }
    }
    let all = run_wide_path(
        &build,
        &docs,
        &scorer,
        &FtsSearchParams::default(),
        BulkAndMode::Off,
        WideOverride::Off,
    );
    let factor = 1.5_f32;
    // Auto falls back to narrow windows where the narrow one already fits, and
    // those consume the factor too; only the forced run isolates the wide one.
    let mut dropped_by_wide = 0;
    for limit in WIDE_LIMITS {
        let exact = run_wide_path(
            &build,
            &docs,
            &scorer,
            &wide_params(limit),
            BulkAndMode::Off,
            WideOverride::Off,
        );
        for wide in [WideOverride::Auto, WideOverride::Always] {
            let approximate = run_wide_path(
                &build,
                &docs,
                &scorer,
                &wide_params(limit).with_wand_factor(factor),
                BulkAndMode::On,
                wide,
            );
            assert!(approximate.windows > 0, "{limit} {wide:?}: {approximate:?}");
            for (row, score) in approximate.rows.iter().zip(&approximate.scores) {
                let exact_score = all.scores[all.rows.binary_search(row).unwrap()];
                assert_eq!(*score, exact_score, "document {}", row.0);
            }
            let reach = factor * f32::from_bits(approximate.floor);
            for (row, score) in exact.rows.iter().zip(&exact.scores) {
                if approximate.rows.binary_search(row).is_err() {
                    if wide == WideOverride::Always {
                        dropped_by_wide += 1;
                    }
                    assert!(
                        f32::from_bits(*score) <= reach,
                        "{limit} {wide:?}: document {}",
                        row.0
                    );
                }
            }
        }
    }
    assert!(dropped_by_wide > 0);
}

/// A rare lead over dense followers in 128-document impact blocks. The impact
/// data sees the real document lengths and the follower frequencies change
/// every 512 documents, so the gate opens the wide window and the BM25 bounds
/// are tight enough to prune in it. The lead holds two blocks, so the second
/// window starts with a floor.
fn skewed_bm25_corpus(num_clauses: usize) -> (DocSet, impl Fn() -> Vec<PostingIterator>) {
    let num_docs = 8_192u32;
    let length = |doc: u32| 8 + doc.wrapping_mul(7_919) % 120;
    let mut docs = DocSet::default();
    for doc in 0..num_docs {
        docs.append(u64::from(doc), length(doc));
    }
    docs.set_quantized_scoring(true);
    let build = move || {
        (0..num_clauses as u32)
            .map(|term| {
                let ids = (0..num_docs)
                    .filter(|&doc| {
                        if term == 0 {
                            doc % 32 == 0
                        } else {
                            // A per-clause offset before the hash makes each
                            // follower keep about three quarters of the lead
                            // documents, independently of the others.
                            ((doc + term * 7_919).wrapping_mul(2_654_435_761) >> 13) & 3 != 0
                        }
                    })
                    .collect::<Vec<_>>();
                let freqs = ids
                    .iter()
                    .map(|&doc| 1 + (doc / 512 + term) % 4)
                    .collect::<Vec<_>>();
                let lengths = ids.iter().map(|&doc| length(doc)).collect::<Vec<_>>();
                PostingIterator::with_query_weight(
                    format!("t{term}"),
                    term,
                    term,
                    1.0 + term as f32 * 0.25,
                    generate_impact_posting_list_with_freqs_and_block_size(
                        ids,
                        freqs,
                        lengths,
                        LEGACY_BLOCK_SIZE,
                    ),
                    num_docs as usize,
                )
            })
            .collect::<Vec<_>>()
    };
    (docs, build)
}

/// A corpus whose documents have varied lengths and whose clause densities are
/// scattered, in 256-document impact blocks that see those lengths.
fn bulk_corpus(num_clauses: usize) -> (DocSet, impl Fn() -> Vec<PostingIterator>) {
    let num_docs = (BLOCK_SIZE * 8 + 37) as u32;
    let length = |doc: u32| 32 + doc % 57;
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(u64::from(doc_id), length(doc_id));
    }
    docs.set_quantized_scoring(true);
    let clause_docs = |modulus: u32, salt: u32| -> Vec<(u32, u32)> {
        (0..num_docs)
            .filter(|doc| (doc.wrapping_mul(2654435761).wrapping_add(salt)) % modulus < 2)
            .map(|doc| (doc, 1 + doc % 5))
            .collect()
    };
    let clauses = [
        clause_docs(3, 7),
        clause_docs(4, 13),
        clause_docs(5, 29),
        clause_docs(3, 41),
    ];
    let build = move || {
        (0..num_clauses)
            .map(|term| {
                let clause = &clauses[term % clauses.len()];
                let ids = clause.iter().map(|&(doc, _)| doc).collect::<Vec<_>>();
                let freqs = clause.iter().map(|&(_, freq)| freq).collect::<Vec<_>>();
                let lengths = ids.iter().map(|&doc| length(doc)).collect::<Vec<_>>();
                PostingIterator::with_query_weight(
                    format!("t{term}"),
                    term as u32,
                    term as u32,
                    1.0 + term as f32 * 0.5,
                    generate_impact_posting_list_with_freqs_and_block_size(
                        ids,
                        freqs,
                        lengths,
                        MAX_POSTING_BLOCK_SIZE,
                    ),
                    num_docs as usize,
                )
            })
            .collect::<Vec<_>>()
    };
    (docs, build)
}

#[rstest]
#[case::legacy_k4(4, LEGACY_BLOCK_SIZE)]
#[case::legacy_k5(5, LEGACY_BLOCK_SIZE)]
#[case::legacy_k8(8, LEGACY_BLOCK_SIZE)]
#[case::modern_k4(4, MAX_POSTING_BLOCK_SIZE)]
#[case::modern_k5(5, MAX_POSTING_BLOCK_SIZE)]
#[case::modern_k8(8, MAX_POSTING_BLOCK_SIZE)]
fn wide_window_handles_many_clauses(#[case] num_clauses: usize, #[case] block_size: usize) {
    let num_docs = 2_048usize;
    let docs = unit_length_docs(num_docs);
    let clauses = (0..num_clauses)
        .map(|term| {
            let modulus = 2 + (term as u32 % 5);
            (0..num_docs as u32)
                .filter(|doc| doc % modulus == 0)
                .map(|doc| (doc, 1 + (doc + term as u32) % 4))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let build = move || {
        clauses
            .iter()
            .enumerate()
            .map(|(term, ids)| {
                wide_clause(
                    term as u32,
                    1.0 - 0.05 * term as f32,
                    ids,
                    block_size,
                    num_docs,
                )
            })
            .collect::<Vec<_>>()
    };
    let run = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &wide_params(20));
    assert!(run.windows > 0);
}

/// The norm cache, quantized norms without addends, and exact token counts
/// must all give the narrow path's rows.
#[test]
fn wide_window_matches_classic_on_every_length_source() {
    let num_docs = 2_048usize;
    let mut quantized = DocSet::default();
    let mut exact = DocSet::default();
    for doc in 0..num_docs {
        quantized.append(doc as u64, 1 + (doc * 7 % 50) as u32);
        exact.append(doc as u64, 1 + (doc * 7 % 50) as u32);
    }
    quantized.set_quantized_scoring(true);
    let clauses = [
        (0..num_docs as u32)
            .filter(|doc| doc % 2 == 0)
            .map(|doc| (doc, 1 + doc % 6))
            .collect::<Vec<_>>(),
        (0..num_docs as u32)
            .filter(|doc| doc % 3 == 0)
            .map(|doc| (doc, 2))
            .collect::<Vec<_>>(),
    ];
    let build = move || {
        clauses
            .iter()
            .enumerate()
            .map(|(term, ids)| wide_clause(term as u32, 1.0, ids, MAX_POSTING_BLOCK_SIZE, num_docs))
            .collect::<Vec<_>>()
    };
    for limit in WIDE_LIMITS {
        assert_wide_paths_agree(
            &build,
            &quantized,
            &|| VariedBm25ShapeScorer,
            &wide_params(limit),
        );
    }
    assert_wide_paths_agree(&build, &quantized, &|| UnitScorer, &wide_params(10));
    assert_wide_paths_agree(&build, &exact, &|| UnitScorer, &wide_params(10));
}

/// Each lead candidate spans another follower block and is either in phrase
/// order (accepted) or inverted (rejected by the position check).
#[rstest]
fn wide_window_serves_phrases(#[values(0u32, 2)] slop: u32) {
    let num_docs = 30_000usize;
    let docs = unit_length_docs(num_docs);
    let lead = (0..30u32)
        .map(|i| (i * 1000, vec![i % 7]))
        .collect::<Vec<_>>();
    let middle = (0..15_000u32)
        .map(|i| {
            let doc = i * 2;
            (doc, vec![1 + (doc % 3)])
        })
        .collect::<Vec<_>>();
    let tail = (0..num_docs as u32)
        .map(|doc| (doc, vec![2 + (doc % 5)]))
        .collect::<Vec<_>>();
    let build = move || {
        vec![
            wide_phrase_clause(0, 1.0, &lead, num_docs),
            wide_phrase_clause(1, 0.6, &middle, num_docs),
            wide_phrase_clause(2, 0.3, &tail, num_docs),
        ]
    };
    let mut params = wide_params(10);
    params.phrase_slop = Some(slop);
    let run = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &params);
    assert!(run.windows > 0);
}

#[test]
fn wide_window_serves_a_phrase_with_repeated_tokens() {
    let num_docs = 30_000usize;
    let docs = unit_length_docs(num_docs);
    let lead = (0..30u32)
        .map(|i| (i * 1000, vec![i % 5]))
        .collect::<Vec<_>>();
    let second = (0..15_000u32)
        .map(|i| (i * 2, vec![1 + (i % 4)]))
        .collect::<Vec<_>>();
    // The same token as the lead, one position later.
    let third = (0..num_docs as u32)
        .map(|doc| (doc, vec![1 + (doc % 5)]))
        .collect::<Vec<_>>();
    let build = move || {
        vec![
            wide_phrase_clause(0, 1.0, &lead, num_docs),
            wide_phrase_clause(1, 0.7, &second, num_docs),
            wide_phrase_clause(2, 0.4, &third, num_docs),
        ]
    };
    let mut params = wide_params(10);
    params.phrase_slop = Some(1);
    let run = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &params);
    assert!(run.windows > 0);
}

/// Positions are checked after every follower has moved past the candidates'
/// blocks; the check must not decode those follower blocks a second time.
#[test]
fn wide_window_phrase_decodes_each_follower_block_once() {
    let num_docs = 30_000usize;
    let docs = unit_length_docs(num_docs);
    // Every lead document falls into its own block of both followers.
    let lead = (0..30u32)
        .map(|i| (i * 1000, vec![0u32]))
        .collect::<Vec<_>>();
    let middle = (0..15_000u32)
        .map(|i| (i * 2, vec![1u32]))
        .collect::<Vec<_>>();
    let tail = (0..num_docs as u32)
        .map(|doc| (doc, vec![2u32]))
        .collect::<Vec<_>>();
    let build = move || {
        vec![
            wide_phrase_clause(0, 1.0, &lead, num_docs),
            wide_phrase_clause(1, 1.0, &middle, num_docs),
            wide_phrase_clause(2, 1.0, &tail, num_docs),
        ]
    };
    // Without a limit every candidate reaches the position check.
    let params = FtsSearchParams::default().with_phrase_slop(Some(0));
    let decodes = |wide: WideOverride| {
        let mut wand = Wand::new(Operator::And, build().into_iter(), &docs, UnitScorer)
            .with_bulk_and_mode(BulkAndMode::On)
            .with_bulk_and_wide(wide);
        let hits = wand.search(&params, &NoOpMetricsCollector).unwrap();
        assert_eq!(hits.len(), 30);
        let decodes = wand
            .lead
            .iter()
            .map(|posting| posting.frequency_blocks_decoded())
            .collect::<Vec<_>>();
        (decodes, wand.and_window_stats.wide_windows)
    };
    let (narrow, _) = decodes(WideOverride::Off);
    let (wide, windows) = decodes(WideOverride::Always);
    assert!(windows > 0);
    assert_eq!(wide, narrow);
    assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &params);
}

/// Most candidates of one window pass the intersection and then fail the
/// exact position check.
#[test]
fn wide_window_phrase_position_failures_stay_correct() {
    let num_docs = 20_000usize;
    let docs = unit_length_docs(num_docs);
    let lead = (0..20u32)
        .map(|i| {
            let pos = if i % 3 == 0 {
                vec![i % 5]
            } else {
                vec![50 + (i % 5)]
            };
            (i * 900, pos)
        })
        .collect::<Vec<_>>();
    let middle = (0..10_000u32)
        .map(|i| {
            let doc = i * 2;
            let pos = if doc % 3 == 0 {
                vec![1 + (doc % 5)]
            } else {
                vec![60 + (doc % 4)]
            };
            (doc, pos)
        })
        .collect::<Vec<_>>();
    let tail = (0..num_docs as u32)
        .map(|doc| (doc, vec![2 + (doc % 6)]))
        .collect::<Vec<_>>();
    let build = move || {
        vec![
            wide_phrase_clause(0, 1.0, &lead, num_docs),
            wide_phrase_clause(1, 0.6, &middle, num_docs),
            wide_phrase_clause(2, 0.3, &tail, num_docs),
        ]
    };
    let mut params = wide_params(10);
    params.phrase_slop = Some(0);
    let run = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &params);
    assert!(run.windows > 0);
}

/// Phrase fixture over two spans of one lead block: the first span's three
/// documents fill the heap, the second holds two strong candidates around
/// doc 70_500, which only posts far-away positions.
fn lead_offset_fixture(middle_in_follower: bool) -> impl Fn() -> Vec<PostingIterator> {
    let num_docs = 80_000usize;
    let mut lead = vec![
        (0u32, (1..=4).collect::<Vec<u32>>()),
        (100, (1..=4).collect::<Vec<u32>>()),
        (200, (1..=3).collect::<Vec<u32>>()),
        (70_000, (1..=4).collect::<Vec<u32>>()),
        (71_000, (1..=4).collect::<Vec<u32>>()),
    ];
    let mut first = vec![
        (0u32, (2..=5).collect::<Vec<u32>>()),
        (100, (2..=4).collect::<Vec<u32>>()),
        (200, (2..=4).collect::<Vec<u32>>()),
        (70_000, (2..=5).collect::<Vec<u32>>()),
        (71_000, (2..=5).collect::<Vec<u32>>()),
    ];
    if middle_in_follower {
        // A lead frequency of one: the bound prunes it, not the intersection.
        lead.push((70_500, vec![50]));
        first.push((70_500, vec![51]));
    } else {
        lead.push((70_500, vec![50, 60, 70, 80]));
    }
    // Longer than the lead, so the lead stays the clause the cursor opens.
    first.extend((3_000..3_010u32).map(|doc| (doc, vec![2u32])));
    lead.sort_unstable_by_key(|&(doc, _)| doc);
    first.sort_unstable_by_key(|&(doc, _)| doc);
    move || {
        vec![
            wide_phrase_clause(0, 1.0, &lead, num_docs),
            wide_phrase_clause(1, 1.0, &first, num_docs),
        ]
    }
}

/// The last candidate is compacted over doc 70_500, so its position check must
/// read its own lead offset.
#[rstest]
#[case::dropped_by_the_intersection(false)]
#[case::dropped_by_the_bound(true)]
fn wide_window_phrase_keeps_the_lead_offset_of_a_compacted_candidate(
    #[case] middle_in_follower: bool,
) {
    let docs = unit_length_docs(80_000);
    let mut params = wide_params(3);
    params.phrase_slop = Some(0);
    let run = assert_wide_paths_agree(
        &lead_offset_fixture(middle_in_follower),
        &docs,
        &|| UnitScorer,
        &params,
    );
    assert!(run.windows > 0);
    let returned = run.rows.iter().map(|row| row.0).collect::<Vec<_>>();
    assert!(returned.contains(&70_000) && returned.contains(&71_000));
    assert!(!returned.contains(&70_500));
}

/// The last clause keeps two of six candidates; their clause columns must
/// travel with them through the compaction.
#[test]
fn wide_window_moves_survivor_columns() {
    let num_docs = 4_000usize;
    let docs = unit_length_docs(num_docs);
    let lead = (0..6u32).map(|i| (i * 10, 1 + i)).collect::<Vec<_>>();
    // Fillers keep the followers longer than the lead.
    let mut middle = (0..6u32).map(|i| (i * 10, 10 - i)).collect::<Vec<_>>();
    middle.extend((1_000..1_010u32).map(|doc| (doc, 1)));
    let mut tail = vec![(0u32, 3u32), (50u32, 4u32)];
    tail.extend((2_000..2_100u32).map(|doc| (doc, 1)));
    let build = move || {
        vec![
            wide_clause(0, 1.0, &lead, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &middle, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(2, 1.0, &tail, LEGACY_BLOCK_SIZE, num_docs),
        ]
    };
    let run = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &wide_params(10));
    assert!(run.windows > 0);
    let mut rows = run.rows;
    for row in rows.iter_mut() {
        row.2.sort_unstable();
    }
    assert_eq!(
        rows,
        vec![
            (0, 1, vec![(0, 1), (1, 10), (2, 3)]),
            (50, 1, vec![(0, 6), (1, 5), (2, 4)]),
        ]
    );
}

/// The span cap splits one lead block in two; in the second span a follower
/// block whose candidates are all out of reach is skipped without decoding.
#[test]
fn wide_window_skips_a_block_whose_candidates_all_fail() {
    let num_docs = 80_000usize;
    let docs = unit_length_docs(num_docs);
    let lead = vec![(0u32, 9u32), (100, 9), (200, 9), (66_000, 9), (68_000, 1)];
    // The filler at 65_921 keeps the second span's block bound high while the
    // candidate at 68_000 is missing from this clause.
    let first = (0..num_docs as u32)
        .filter(|&doc| doc != 68_000)
        .map(|doc| (doc, if doc < 256 || doc == 65_921 { 9 } else { 1 }))
        .collect::<Vec<_>>();
    let tail = (0..num_docs as u32).map(|doc| (doc, 1)).collect::<Vec<_>>();
    let build = move || {
        vec![
            wide_clause(0, 1.0, &lead, MAX_POSTING_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &first, MAX_POSTING_BLOCK_SIZE, num_docs),
            wide_clause(2, 1.0, &tail, MAX_POSTING_BLOCK_SIZE, num_docs),
        ]
    };
    let run = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &wide_params(3));
    assert!(run.windows > 0);
    assert_eq!(run.blocks_skipped, 2, "{run:?}");
    assert_eq!(run.rows.len(), 3);
}

/// A follower that runs out mid-window ends the conjunction, but the
/// candidates it kept must still clear the remaining clauses.
#[test]
fn wide_window_keeps_scoring_after_a_follower_is_exhausted() {
    let num_docs = 8_000usize;
    let docs = unit_length_docs(num_docs);
    let lead = (0..12u32).map(|i| (i * 700, 1)).collect::<Vec<_>>();
    let short = (0..2_000u32).map(|doc| (doc, 1)).collect::<Vec<_>>();
    let tail = (0..num_docs as u32).map(|doc| (doc, 2)).collect::<Vec<_>>();
    let build = move || {
        vec![
            wide_clause(0, 1.0, &lead, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &short, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(2, 1.0, &tail, LEGACY_BLOCK_SIZE, num_docs),
        ]
    };
    let run = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &wide_params(100));
    assert!(run.windows > 0);
    assert_eq!(
        run.rows,
        vec![
            (0, 1, vec![(0, 1), (1, 1), (2, 2)]),
            (700, 1, vec![(0, 1), (1, 1), (2, 2)]),
            (1_400, 1, vec![(0, 1), (1, 1), (2, 2)]),
        ]
    );
}

#[test]
fn wide_window_stops_when_a_follower_is_exhausted() {
    let num_docs = 8_000usize;
    let docs = unit_length_docs(num_docs);
    let lead = (0..8u32).map(|i| (i * 1000, 1)).collect::<Vec<_>>();
    let short = (0..2_000u32).map(|doc| (doc, 1)).collect::<Vec<_>>();
    let build = move || {
        vec![
            wide_clause(0, 1.0, &lead, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(1, 0.6, &short, LEGACY_BLOCK_SIZE, num_docs),
        ]
    };
    let run = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &wide_params(100));
    assert!(run.windows > 0);
    assert_eq!(run.rows.len(), 2);
}

/// Candidates in the gap between two follower blocks must not keep the cursor
/// from reaching the next block.
#[test]
fn wide_window_crosses_follower_block_gaps() {
    let num_docs = 5_000usize;
    let docs = unit_length_docs(num_docs);
    let lead = (0..8u32).map(|i| (i * 700, 1)).collect::<Vec<_>>();
    let gapped = (0..100u32)
        .chain(2_800..2_900)
        .map(|doc| (doc, 1))
        .collect::<Vec<_>>();
    let build = move || {
        vec![
            wide_clause(0, 1.0, &lead, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(1, 0.6, &gapped, LEGACY_BLOCK_SIZE, num_docs),
        ]
    };
    let run = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &wide_params(100));
    assert!(run.windows > 0);
    assert_eq!(run.rows.len(), 2, "0 and 2800 are in both clauses");
}

/// A skewed two-clause query intersects a sparse lead with a dense follower
/// one lead block at a time.
#[test]
fn wide_window_skips_follower_blocks_between_candidates() {
    let num_docs = 100_000usize;
    let docs = unit_length_docs(num_docs);
    let lead = [0u32, 1, 20_000, 20_001, 40_000, 40_001, 60_000, 60_001]
        .map(|doc| (doc, 1))
        .to_vec();
    let follower = (0..num_docs as u32).map(|doc| (doc, 1)).collect::<Vec<_>>();
    let build = move || {
        vec![
            wide_clause(0, 1.0, &lead, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(1, 0.6, &follower, LEGACY_BLOCK_SIZE, num_docs),
        ]
    };
    let run = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &wide_params(100));
    assert!(run.windows > 0);
}

/// The first lead block fills the heap with mediocre rows, the second holds
/// the winners, and the weak rest must be cut by the follower block bound.
#[test]
fn wide_window_prunes_against_a_rising_floor() {
    let num_docs = 2_048usize;
    let docs = unit_length_docs(num_docs);
    let ramp =
        |freq: u32, from: u32, to: u32| (from..to).map(|doc| (doc, freq)).collect::<Vec<_>>();
    let clause_a = ramp(5, 0, 128)
        .into_iter()
        .chain(ramp(6, 128, 256))
        .chain(ramp(1, 256, num_docs as u32))
        .collect::<Vec<_>>();
    let clause_b = clause_a.clone();
    let build = move || {
        vec![
            wide_clause(0, 1.0, &clause_a, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &clause_b, LEGACY_BLOCK_SIZE, num_docs),
        ]
    };
    let run = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &wide_params(3));
    assert!(run.windows > 0);
    assert!(run.blocks_skipped > 0, "{run:?}");
    assert_eq!(run.rows.len(), 3);
    assert_eq!(run.rows[0].0, 128, "the winners are the strong block");
}

#[test]
fn wide_window_respects_the_span_cap() {
    let num_docs = 120_000usize;
    let docs = unit_length_docs(num_docs);
    let rare = vec![(0u32, 1), (100_000, 1)];
    let dense = (0..num_docs as u32).map(|doc| (doc, 1)).collect::<Vec<_>>();
    let build = move || {
        vec![
            wide_clause(0, 1.0, &rare, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(1, 0.8, &dense, LEGACY_BLOCK_SIZE, num_docs),
        ]
    };
    let run = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &wide_params(10));
    assert!(run.windows >= 2, "{run:?}");
    assert_eq!(run.rows.len(), 2);
}

/// A high floor retires the second lead block's candidates on their bound, and
/// a single-document lead still ends the query.
#[test]
fn wide_window_skips_the_last_lead_block_on_the_bound() {
    let num_docs = 8_192usize;
    let docs = unit_length_docs(num_docs);
    let lead = (0..256u32)
        .map(|i| (i * 32, if i == 0 { 9 } else { 1 }))
        .collect::<Vec<_>>();
    let dense = (0..num_docs as u32).map(|doc| (doc, 1)).collect::<Vec<_>>();
    let dense_for_rare = dense.clone();
    let build = move || {
        vec![
            wide_clause(0, 1.0, &lead, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &dense, LEGACY_BLOCK_SIZE, num_docs),
        ]
    };
    let run = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &wide_params(1));
    assert_eq!(run.rows.len(), 1);
    assert!(run.windows >= 2);
    assert!(run.blocks_skipped > 0, "{run:?}");

    let rare = vec![(4_095u32, 1)];
    let rare_build = move || {
        vec![
            wide_clause(0, 1.0, &rare, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &dense_for_rare, LEGACY_BLOCK_SIZE, num_docs),
        ]
    };
    let run = assert_wide_paths_agree(&rare_build, &docs, &|| UnitScorer, &wide_params(10));
    assert_eq!(run.rows.len(), 1);
}

/// Lead frequencies are decoded once per window with candidates to score, not
/// once per window: not for a span without lead documents, and without a floor
/// not for a window whose candidates all miss a follower.
#[test]
fn wide_window_decodes_lead_frequencies_only_for_windows_with_survivors() {
    let num_docs = 200_001usize;
    let docs = unit_length_docs(num_docs);
    // Doc 0 fills the heap; follower blocks at 256..512 and 65536..65792 keep
    // the narrow window below `WIDE_MAX_SPAN`, so the span cap opens a second
    // wide window `[65536, 199999]` that holds no lead document.
    let lead = vec![(0u32, 9u32), (200_000, 1)];
    let mut follower = (0..512u32)
        .map(|doc| (doc, if doc == 0 { 9 } else { 1 }))
        .collect::<Vec<_>>();
    follower.extend((65_536..65_792u32).map(|doc| (doc, if doc == 65_536 { 9 } else { 1 })));
    follower.push((200_000, 1));
    let build = move || {
        vec![
            wide_clause(0, 1.0, &lead, MAX_POSTING_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &follower, MAX_POSTING_BLOCK_SIZE, num_docs),
        ]
    };
    let run = run_wide_path(
        &build,
        &docs,
        &|| UnitScorer,
        &wide_params(1),
        BulkAndMode::On,
        WideOverride::Always,
    );
    assert_eq!(run.windows, 2, "{run:?}");
    assert_eq!(run.lead_freq_decodes, 1, "{run:?}");
    assert_eq!(run.rows.len(), 1);

    let num_docs = 4_096usize;
    let docs = unit_length_docs(num_docs);
    let odd_lead = (0..64u32).map(|i| (i * 64 + 1, 1)).collect::<Vec<_>>();
    let even_follower = (0..num_docs as u32 / 2)
        .map(|i| (i * 2, 1))
        .collect::<Vec<_>>();
    let disjoint = move || {
        vec![
            wide_clause(0, 1.0, &odd_lead, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &even_follower, LEGACY_BLOCK_SIZE, num_docs),
        ]
    };
    let run = assert_wide_paths_agree(&disjoint, &docs, &|| UnitScorer, &wide_params(10));
    assert!(run.windows > 0);
    assert!(run.rows.is_empty());
    assert_eq!(run.lead_freq_decodes, 0, "{run:?}");
}

/// The gate, not heap fullness, decides the window: an unfilled heap still
/// takes the wide window, which prunes nothing but skips follower blocks.
#[test]
fn wide_window_runs_before_the_heap_is_full() {
    let docs = unit_length_docs(8_192);
    let build = gate_fixture(8_192, 8_192, 2);
    // 384 matches, so a limit of 4096 never fills the heap.
    let roomy = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &wide_params(4_096));
    assert_eq!(roomy.rows.len(), 384);
    assert!(roomy.windows > 0);
    let tight = assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &wide_params(1));
    assert_eq!(tight.rows, roomy.rows[..1].to_vec());
}

/// A positive shared floor with an unfilled heap: the wide window prunes later
/// blocks and matches the classic rows.
#[test]
fn wide_window_prunes_at_a_shared_floor_without_a_full_heap() {
    let num_docs = 8_192usize;
    let docs = unit_length_docs(num_docs);
    let lead = (0..256u32)
        .map(|i| (i * 32, if i == 0 { 9 } else { 1 }))
        .collect::<Vec<_>>();
    let dense = (0..num_docs as u32).map(|doc| (doc, 1)).collect::<Vec<_>>();
    let build = move || {
        vec![
            wide_clause(0, 1.0, &lead, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &dense, LEGACY_BLOCK_SIZE, num_docs),
        ]
    };
    let run = |mode: BulkAndMode, wide: WideOverride| {
        let floor = Arc::new(AtomicU32::new(5.0_f32.to_bits()));
        let mut wand = Wand::new(Operator::And, build().into_iter(), &docs, UnitScorer)
            .with_bulk_and_mode(mode)
            .with_bulk_and_wide(wide)
            .with_shared_threshold(floor);
        let rows = wand
            .search(&wide_params(4_096), &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|candidate| candidate.document)
            .collect::<Vec<_>>();
        (
            rows,
            wand.and_window_stats.wide_windows,
            wand.and_window_stats.wide_blocks_skipped,
        )
    };
    let (classic, ..) = run(BulkAndMode::Off, WideOverride::Off);
    let (rows, windows, skipped) = run(BulkAndMode::On, WideOverride::Auto);
    assert_eq!(classic.len(), 1);
    assert!(windows > 0);
    assert!(skipped > 0, "the shared floor must skip later blocks");
    assert_eq!(rows, classic);
}

#[test]
fn wide_paths_agree_without_a_limit() {
    let docs = unit_length_docs(8_192);
    let run = assert_wide_paths_agree(
        &gate_fixture(8_192, 8_192, 4),
        &docs,
        &|| UnitScorer,
        &FtsSearchParams::default(),
    );
    assert!(run.windows > 0);
}

#[test]
fn wide_paths_agree_with_inclusive_floor() {
    let docs = unit_length_docs(8_192);
    let build = gate_fixture(8_192, 8_192, 4);
    let run = |mode: BulkAndMode, wide: WideOverride| {
        let mut wand = Wand::new(Operator::And, build().into_iter(), &docs, UnitScorer)
            .with_bulk_and_mode(mode)
            .with_bulk_and_wide(wide)
            .with_floor_mode(CompetitiveFloorMode::Inclusive);
        let mut rows = wand
            .search(&wide_params(10), &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|hit| (hit.document, hit.doc_length, hit.freqs, hit.score.to_bits()))
            .collect::<Vec<_>>();
        rows.sort_unstable();
        (rows, wand.and_window_stats.wide_windows)
    };
    let (classic, _) = run(BulkAndMode::Off, WideOverride::Off);
    let (rows, windows) = run(BulkAndMode::On, WideOverride::Auto);
    assert_eq!(rows, classic);
    assert!(windows > 0);
}

/// Four clauses over 256-document impact blocks intersect pairwise in narrow
/// windows that start without a floor. With the gate open, a lead block whose
/// narrow window already reaches its end keeps that narrow window, so one query
/// can alternate between wide windows and pairwise narrow ones.
#[test]
fn wide_and_pairwise_windows_share_one_query() {
    // Every region holds one 256-posting lead block: a dense lead over sparse
    // followers fits its narrow window, a sparse lead over dense followers
    // takes the wide one.
    let dense_lead = 256u32;
    let period = dense_lead + 8_192;
    let num_docs = (2 * period) as usize;
    let docs = unit_length_docs(num_docs);
    let in_dense_lead = move |doc: u32| doc % period < dense_lead;
    let lead = (0..num_docs as u32)
        .filter(|&doc| in_dense_lead(doc) || (doc % period - dense_lead).is_multiple_of(32))
        .map(|doc| (doc, 1 + doc % 3))
        .collect::<Vec<_>>();
    let followers = (1..=3u32)
        .map(|term| {
            (0..num_docs as u32)
                .filter(|&doc| {
                    if in_dense_lead(doc) {
                        doc % 16 == 0
                    } else {
                        doc % 4 != term
                    }
                })
                .map(|doc| (doc, 1 + (doc + term) % 5))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let build = move || {
        let mut postings = vec![wide_clause(0, 1.0, &lead, MAX_POSTING_BLOCK_SIZE, num_docs)];
        for (term, docs) in followers.iter().enumerate() {
            postings.push(wide_clause(
                term as u32 + 1,
                1.0,
                docs,
                MAX_POSTING_BLOCK_SIZE,
                num_docs,
            ));
        }
        postings
    };
    // Without a limit no window has a floor; with one, only the first does.
    for params in [FtsSearchParams::default(), wide_params(10)] {
        assert_wide_paths_agree(&build, &docs, &|| UnitScorer, &params);
        let auto = run_wide_path(
            &build,
            &docs,
            &|| UnitScorer,
            &params,
            BulkAndMode::On,
            WideOverride::Auto,
        );
        assert!(auto.windows > 0 && auto.pairwise_windows > 0, "{auto:?}");
    }
}

/// The production default routes a conjunction of four or more clauses with
/// impact data into the bulk path, for either block size, and opens the wide
/// window once the gate allows it.
#[rstest]
#[case::legacy_blocks(LEGACY_BLOCK_SIZE)]
#[case::modern_blocks(MAX_POSTING_BLOCK_SIZE)]
fn auto_routes_impacted_wide_conjunctions_into_bulk(#[case] block_size: usize) {
    let num_docs = MAX_POSTING_BLOCK_SIZE * 8;
    let docs = unit_length_docs(num_docs);
    let lead = (0..128u32).collect::<Vec<_>>();
    let dense = (0..num_docs as u32).collect::<Vec<_>>();
    let build = || {
        [&lead, &dense, &dense, &dense]
            .into_iter()
            .enumerate()
            .map(|(term, ids)| {
                let len = ids.len();
                PostingIterator::with_query_weight(
                    format!("t{term}"),
                    term as u32,
                    term as u32,
                    1.0,
                    generate_impact_posting_list_with_freqs_and_block_size(
                        ids.clone(),
                        vec![1; len],
                        vec![1; len],
                        block_size,
                    ),
                    num_docs,
                )
            })
            .collect::<Vec<_>>()
    };
    let mut wand = Wand::new(Operator::And, build().into_iter(), &docs, UnitScorer);
    let hits = wand
        .search(&wide_params(10), &NoOpMetricsCollector)
        .unwrap();
    assert_eq!(hits.len(), 10);
    assert!(wand.bulk_and_searches > 0);
    assert!(wand.and_window_stats.wide_windows > 0);
    let mut rows = hits
        .into_iter()
        .map(|hit| {
            (
                (hit.document, hit.doc_length, hit.freqs.into_vec()),
                hit.score.to_bits(),
            )
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    let classic = run_wide_path(
        &build,
        &docs,
        &|| UnitScorer,
        &wide_params(10),
        BulkAndMode::Off,
        WideOverride::Off,
    );
    assert_eq!(
        rows,
        classic
            .rows
            .into_iter()
            .zip(classic.scores)
            .collect::<Vec<_>>()
    );
}

#[test]
fn frequency_bound_lut_tail_is_finite_for_impact_lists() {
    let num_docs = 512usize;
    let doc_ids = (0..num_docs as u32).collect::<Vec<_>>();
    let freqs = doc_ids
        .iter()
        .map(|&doc| if doc == 0 { 300 } else { 1 })
        .collect::<Vec<_>>();
    let list = generate_impact_posting_list_with_freqs_and_block_size(
        doc_ids,
        freqs,
        vec![1; num_docs],
        MAX_POSTING_BLOCK_SIZE,
    );
    let scorer = CountingBm25ShapeScorer {
        scored: Arc::new(AtomicUsize::new(0)),
    };
    let posting = PostingIterator::with_query_weight(String::from("t"), 0, 0, 1.0, list, num_docs);
    let lut = posting.frequency_bound_lut(&scorer);
    for (freq, bound) in lut.iter().enumerate().take(FREQ_LUT_BUCKETS - 1) {
        assert_eq!(*bound, posting.score(&scorer, freq as u32, 0));
    }
    assert_eq!(
        lut[FREQ_LUT_BUCKETS - 1],
        scorer.doc_weight_upper_bound().unwrap()
    );
}

#[test]
fn frequency_bound_lut_is_infinite_for_grouped_clauses() {
    let num_docs = 512usize;
    let doc_ids = (0..num_docs as u32).collect::<Vec<_>>();
    let list = generate_impact_posting_list_with_freqs_and_block_size(
        doc_ids,
        vec![7; num_docs],
        vec![1; num_docs],
        MAX_POSTING_BLOCK_SIZE,
    );
    let scorer = CountingBm25ShapeScorer {
        scored: Arc::new(AtomicUsize::new(0)),
    };
    let grouped_terms = Arc::<[GroupedTermScorer]>::from([GroupedTermScorer::new(1.0, &list)]);
    let posting = PostingIterator::with_query_weight(String::from("t"), 0, 0, 1.0, list, num_docs)
        .with_grouped_terms(grouped_terms);
    assert!(
        posting
            .frequency_bound_lut(&scorer)
            .iter()
            .all(|bound| *bound == f32::INFINITY)
    );
}

/// Lead documents beyond the last frequency bucket must be bounded by the
/// finite tail bucket, not dropped by it. The best document of the first lead
/// block sets the floor; the winner sits in the second lead block, so both
/// bulk paths meet it with that floor in place, and only its lead frequency
/// lifts it above the floor.
#[test]
fn bulk_frequency_prune_agrees_with_classic_at_high_lead_frequency() {
    let num_docs = (MAX_POSTING_BLOCK_SIZE * 4) as u32;
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(u64::from(doc_id), 1);
    }
    let run = |mode, wide| {
        let lead_docs = (0..num_docs).step_by(2).collect::<Vec<_>>();
        let lead_freqs = lead_docs
            .iter()
            .map(|&doc| match doc {
                0 => 100,
                768 => 200,
                _ => 1,
            })
            .collect::<Vec<_>>();
        let follower_docs = (0..num_docs).collect::<Vec<_>>();
        let follower_freqs = vec![1; follower_docs.len()];
        let clauses = [
            (lead_docs, lead_freqs),
            (follower_docs.clone(), follower_freqs.clone()),
            (follower_docs, follower_freqs),
        ];
        let postings = clauses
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
        let mut wand = Wand::new(
            Operator::And,
            postings.into_iter(),
            &docs,
            CountingBm25ShapeScorer {
                scored: Arc::new(AtomicUsize::new(0)),
            },
        )
        .with_bulk_and_mode(mode)
        .with_bulk_and_wide(wide);
        let hits = wand
            .search(&wide_params(1), &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|hit| (hit.document, hit.doc_length, hit.freqs, hit.score.to_bits()))
            .collect::<Vec<_>>();
        (hits, wand.threshold, wand.and_window_stats.wide_windows)
    };
    let (classic, classic_floor, _) = run(BulkAndMode::Off, WideOverride::Off);
    assert_eq!(classic[0].0, 768);
    // The gate keeps this corpus narrow; the forced wide window gives the
    // second lead block a window of its own, after the first set the floor.
    let (bulk, bulk_floor, _) = run(BulkAndMode::On, WideOverride::Auto);
    assert_eq!(bulk, classic);
    assert_eq!(bulk_floor, classic_floor);
    let (wide, wide_floor, windows) = run(BulkAndMode::On, WideOverride::Always);
    assert!(windows >= 2, "{windows}");
    assert_eq!(wide, classic);
    assert_eq!(wide_floor, classic_floor);
}

/// Contiguous doc ids where every document of a block shares that block's
/// frequency and length, so a block's exact contribution has a closed form.
struct BlockBoundFixture {
    posting: PostingIterator,
    num_blocks: usize,
}

impl BlockBoundFixture {
    const QUERY_WEIGHT: f32 = 1.7;

    fn new(num_blocks: usize, block_size: usize) -> Self {
        let total = num_blocks * block_size;
        let doc_ids = (0..total as u32).collect::<Vec<_>>();
        let freqs = (0..total)
            .map(|index| Self::freq_of(index / block_size))
            .collect::<Vec<_>>();
        let doc_lengths = (0..total)
            .map(|index| Self::len_of(index / block_size))
            .collect::<Vec<_>>();
        let list = if block_size == MAX_POSTING_BLOCK_SIZE {
            generate_impact_posting_list_with_freqs_and_block_size(
                doc_ids,
                freqs,
                doc_lengths,
                block_size,
            )
        } else {
            let block_max_scores = (0..num_blocks).map(Self::exact).collect::<Vec<_>>();
            let max_score = block_max_scores.iter().copied().fold(0.0_f32, f32::max);
            generate_posting_list_with_freqs(
                doc_ids,
                freqs,
                max_score,
                Some(block_max_scores),
                true,
            )
        };
        Self {
            posting: PostingIterator::with_query_weight(
                String::from("term"),
                0,
                0,
                Self::QUERY_WEIGHT,
                list,
                total,
            ),
            num_blocks,
        }
    }

    fn freq_of(block: usize) -> u32 {
        1 + (block % 4) as u32
    }

    fn len_of(block: usize) -> u32 {
        8 + ((block * 13) % 61) as u32
    }

    fn exact(block: usize) -> f32 {
        Self::QUERY_WEIGHT
            * VariedBm25ShapeScorer.doc_weight(Self::freq_of(block), Self::len_of(block))
    }

    /// `exact` at the quantized length that impact entries score.
    fn quantized_exact(block: usize) -> f32 {
        let length = crate::scalar::inverted::index::dequantize_doc_length(
            crate::scalar::inverted::index::quantize_doc_length(Self::len_of(block)),
        );
        Self::QUERY_WEIGHT * VariedBm25ShapeScorer.doc_weight(Self::freq_of(block), length)
    }
}

/// `block_bound_at` is the maximum score of the block it names, in both posting
/// formats, and answers +infinity for a block past the list.
#[rstest]
#[case::impact_blocks(MAX_POSTING_BLOCK_SIZE)]
#[case::stored_block_maxima(LEGACY_BLOCK_SIZE)]
fn block_bound_at_bounds_every_document(#[case] block_size: usize) {
    let fixture = BlockBoundFixture::new(6, block_size);
    for block in 0..fixture.num_blocks {
        let bound = fixture
            .posting
            .block_bound_at(block, &VariedBm25ShapeScorer);
        // Stored maxima use the exact length; impact entries the quantized one.
        // Current impact bounds are conservative, so they may sit above the
        // exact block maximum, but they must still cover every document.
        let expected = if block_size == MAX_POSTING_BLOCK_SIZE {
            BlockBoundFixture::quantized_exact(block)
        } else {
            BlockBoundFixture::exact(block)
        };
        if block_size == MAX_POSTING_BLOCK_SIZE {
            assert!(
                bound.is_finite() && bound >= expected,
                "block {block}: bound {bound} < {expected}"
            );
        } else {
            assert_eq!(bound, expected, "block {block}");
        }
    }
    for block in [fixture.num_blocks, fixture.num_blocks + 7] {
        assert_eq!(
            fixture
                .posting
                .block_bound_at(block, &VariedBm25ShapeScorer),
            f32::INFINITY
        );
    }
}

/// A malformed impact entry must read as "cannot prune" while its neighbours
/// keep answering.
#[test]
fn block_bound_at_reports_infinity_for_a_corrupt_entry() {
    let fixture = BlockBoundFixture::new(6, MAX_POSTING_BLOCK_SIZE);
    let QueryPosting::Compressed(ref list) = fixture.posting.list else {
        panic!("the fixture is compressed");
    };
    let impacts = list.impacts.as_ref().expect("the fixture carries impacts");
    let mut entries = arrow_array::builder::LargeBinaryBuilder::new();
    for index in 0..impacts.entries().len() {
        if index == 2 {
            entries.append_null();
        } else {
            entries.append_value(impacts.entries().value(index));
        }
    }
    let mut list = list.clone();
    list.impacts = Some(ImpactSkipData::new(entries.finish(), impacts.level0_len()).unwrap());
    let corrupted = PostingIterator::with_query_weight(
        String::from("term"),
        0,
        0,
        BlockBoundFixture::QUERY_WEIGHT,
        PostingList::Compressed(list),
        fixture.num_blocks * MAX_POSTING_BLOCK_SIZE,
    );
    let scorer = VariedBm25ShapeScorer;
    assert_eq!(corrupted.block_bound_at(2, &scorer), f32::INFINITY);
    assert!(corrupted.block_bound_at(1, &scorer).is_finite());
    assert!(corrupted.block_bound_at(3, &scorer).is_finite());
}

/// Wide windows must drop invisible high-score matches and keep the same
/// ranked rows and score bits as the classic loop.
#[rstest]
#[case::small(LEGACY_BLOCK_SIZE)]
#[case::large(MAX_POSTING_BLOCK_SIZE)]
fn wide_window_skips_invisible_high_score_docs(#[case] block_size: usize) {
    let stride = (block_size * 2) as u32;
    let num_docs = (stride * 8) as usize;
    let docs = unit_length_docs(num_docs);
    let hidden = [0u64, u64::from(stride)];
    let mask = RowAddrMask::from_block(hidden.into_iter().collect());
    let documents = LegacyWandDocuments::new(&docs, &mask);
    let lead = (0..8u32)
        .map(|i| (i * stride, if i < 2 { 20 } else { 1 + i % 3 }))
        .collect::<Vec<_>>();
    let follower = (0..num_docs as u32)
        .map(|doc| {
            (
                doc,
                if hidden.contains(&u64::from(doc)) {
                    20
                } else {
                    1
                },
            )
        })
        .collect::<Vec<_>>();
    let params = wide_params(5);
    let run = |documents: &LegacyWandDocuments<'_>, mode, wide| {
        let postings = vec![
            wide_clause(0, 1.0, &lead, block_size, num_docs),
            wide_clause(1, 1.0, &follower, block_size, num_docs),
        ];
        let mut wand = Wand::new(Operator::And, postings.into_iter(), documents, UnitScorer)
            .with_bulk_and_mode(mode)
            .with_bulk_and_wide(wide);
        let rows = wand
            .search(&params, &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|hit| (hit.document, hit.score.to_bits()))
            .collect::<Vec<_>>();
        (
            rows,
            wand.and_window_stats.wide_windows,
            wand.bulk_and_searches > 0,
        )
    };

    let all_mask = RowAddrMask::all_rows();
    let all_docs = LegacyWandDocuments::new(&docs, &all_mask);
    let (open_rows, _, _) = run(&all_docs, BulkAndMode::Off, WideOverride::Off);
    assert!(
        open_rows
            .iter()
            .any(|(document, _)| hidden.contains(document)),
        "unfiltered ranking must include the invisible high-score docs"
    );

    let (classic, _, classic_bulk) = run(&documents, BulkAndMode::Off, WideOverride::Off);
    assert!(!classic_bulk);
    assert_eq!(classic.len(), 5);
    assert!(
        classic
            .iter()
            .all(|(document, _)| !hidden.contains(document))
    );

    let (always, windows, always_bulk) = run(&documents, BulkAndMode::On, WideOverride::Always);
    assert!(always_bulk);
    assert!(windows > 0, "Always must open wide windows");
    assert_eq!(always, classic, "Always changed ranked rows or score bits");

    let (auto, auto_windows, auto_bulk) = run(&documents, BulkAndMode::On, WideOverride::Auto);
    assert!(auto_bulk);
    assert!(auto_windows > 0, "Auto must open wide windows");
    assert_eq!(auto, classic, "Auto changed ranked rows or score bits");
}

fn shared_clause(term: u32, pos: u32, list: &PostingList, num_docs: usize) -> PostingIterator {
    PostingIterator::with_query_weight(format!("t{term}"), term, pos, 1.0, list.clone(), num_docs)
}

/// Physical-group reuse eliminates duplicate-column copies/compaction, tightens
/// duplicate follower local block bounds (`mult[p] * block_bound`), and keeps
/// inclusive tie ordering exact with interleaved repeated clauses.
#[test]
fn wide_window_physical_reuse_skips_blocks_and_preserves_inclusive_ties() {
    let num_docs = 2_048usize;
    let docs = unit_length_docs(num_docs);
    let make_impact = |ids: Vec<u32>, freqs: Vec<u32>| {
        let len = ids.len();
        generate_impact_posting_list_with_freqs_and_block_size(
            ids,
            freqs,
            vec![1; len],
            MAX_POSTING_BLOCK_SIZE,
        )
    };

    // 6 logical / 4 physical (`not`, `or`, `be` x2, `to` x2): blocks 1280..2048
    // of `to` have `prefix 30 + 2*1 = 32 <= 40` and skip in O(1), whereas loose
    // `block_bound(1) + global_bound(10)` would not skip.
    let not_docs: Vec<_> = (0..512u32)
        .map(|i| (i * 4, if i < 4 { 5 } else { 10 }))
        .collect();
    let or_docs: Vec<_> = (0..1_024u32)
        .map(|i| (i * 2, if i < 8 { 5 } else { 10 }))
        .collect();
    let be_ids: Vec<u32> = (0..num_docs as u32)
        .filter(|&d| d.is_multiple_of(4) || !d.is_multiple_of(3))
        .collect();
    let be_list = make_impact(be_ids.clone(), vec![5; be_ids.len()]);
    let to_ids: Vec<u32> = (0..num_docs as u32).collect();
    let to_freqs = to_ids
        .iter()
        .map(|&d| if d < 16 || d == 1_025 { 10 } else { 1 })
        .collect();
    let to_list = make_impact(to_ids, to_freqs);

    let build_six = move || {
        vec![
            wide_clause(0, 1.0, &not_docs, MAX_POSTING_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &or_docs, MAX_POSTING_BLOCK_SIZE, num_docs),
            shared_clause(2, 2, &be_list, num_docs),
            shared_clause(2, 3, &be_list, num_docs),
            shared_clause(3, 4, &to_list, num_docs),
            shared_clause(3, 5, &to_list, num_docs),
        ]
    };
    let unpruned = assert_wide_paths_agree(
        &build_six,
        &docs,
        &|| UnitScorer,
        &FtsSearchParams::default(),
    );
    let pruned = assert_wide_paths_agree(&build_six, &docs, &|| UnitScorer, &wide_params(4));
    assert!(unpruned.windows >= 2 && pruned.windows >= 2 && pruned.blocks_skipped > 0);

    // Interleaved duplicates (`[a_0, b, a_1, c_0, c_1]`) under exclusive and inclusive floors.
    let a_ids: Vec<u32> = (0..512u32).map(|i| i * 4).collect();
    let a_freqs: Vec<u32> = a_ids
        .iter()
        .map(|&d| if d < 20 || d == 1_024 { 8 } else { 1 })
        .collect();
    let a_list = make_impact(a_ids.clone(), a_freqs.clone());
    let b_docs: Vec<_> = a_ids.into_iter().zip(a_freqs).collect();
    let c_ids: Vec<u32> = (0..num_docs as u32).collect();
    let c_freqs = c_ids
        .iter()
        .map(|&d| if d < 20 || d == 1_024 { 4 } else { 1 })
        .collect();
    let c_list = make_impact(c_ids, c_freqs);
    let build_interleaved = move || {
        vec![
            shared_clause(0, 0, &a_list, num_docs),
            wide_clause(1, 1.0, &b_docs, MAX_POSTING_BLOCK_SIZE, num_docs),
            shared_clause(0, 2, &a_list, num_docs),
            shared_clause(2, 3, &c_list, num_docs),
            shared_clause(2, 4, &c_list, num_docs),
        ]
    };
    for params in [FtsSearchParams::default(), wide_params(5)] {
        assert!(
            assert_wide_paths_agree(&build_interleaved, &docs, &|| UnitScorer, &params).windows
                >= 2
        );
    }
    let run_inc = |mode, wide| {
        let mut w = Wand::new(
            Operator::And,
            build_interleaved().into_iter(),
            &docs,
            UnitScorer,
        )
        .with_bulk_and_mode(mode)
        .with_bulk_and_wide(wide)
        .with_floor_mode(CompetitiveFloorMode::Inclusive);
        let mut r: Vec<_> = w
            .search(&wide_params(5), &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|h| (h.document, h.score.to_bits(), h.freqs))
            .collect();
        r.sort_unstable();
        r
    };
    assert_eq!(
        run_inc(BulkAndMode::On, WideOverride::Always),
        run_inc(BulkAndMode::Off, WideOverride::Off),
    );
}

/// Repeated-term phrase queries (`slop = 0, 2`, with/without floor) across
/// repeated lead, repeated follower, and all-duplicate topologies.
#[test]
fn wide_window_repeated_phrase_queries() {
    let num_docs = 1_024usize;
    let docs = unit_length_docs(num_docs);
    let make_pos = |ids: Vec<u32>, pos_fn: fn(u32) -> Vec<u32>| {
        let positions = ids.iter().map(|&d| pos_fn(d)).collect();
        generate_posting_list_with_positions(ids, positions, 4.0, true)
    };
    let to = make_pos((0..256u32).map(|i| i * 2).collect(), |d| {
        if d.is_multiple_of(8) {
            vec![0, 1, 2, 3]
        } else {
            vec![0, 2]
        }
    });
    let long_be = make_pos((0..512u32).map(|i| i * 2).collect(), |d| {
        if d.is_multiple_of(4) {
            vec![1, 3]
        } else {
            vec![5]
        }
    });
    let short_be = make_pos((0..128u32).map(|i| i * 4).collect(), |d| {
        if d.is_multiple_of(8) {
            vec![1, 3]
        } else {
            vec![5]
        }
    });

    let topologies: [&dyn Fn() -> Vec<PostingIterator>; 3] = [
        &|| {
            vec![
                shared_clause(0, 0, &to, num_docs),
                shared_clause(0, 1, &to, num_docs),
                shared_clause(1, 2, &long_be, num_docs),
            ]
        },
        &|| {
            vec![
                shared_clause(1, 0, &short_be, num_docs),
                shared_clause(0, 1, &to, num_docs),
                shared_clause(0, 2, &to, num_docs),
            ]
        },
        &|| {
            vec![
                shared_clause(0, 0, &to, num_docs),
                shared_clause(0, 1, &to, num_docs),
            ]
        },
    ];
    for slop in [0u32, 2] {
        for params in [
            FtsSearchParams::default().with_phrase_slop(Some(slop)),
            wide_params(3).with_phrase_slop(Some(slop)),
        ] {
            for (idx, build) in topologies.iter().enumerate() {
                let run = assert_wide_paths_agree(build, &docs, &|| UnitScorer, &params);
                assert!(!run.rows.is_empty());
                if idx < 2 {
                    assert!(run.windows > 0);
                } else {
                    // Single physical source (`num_phys == 1`) stays on the
                    // zero-copy narrow path even under `WideOverride::Always`.
                    assert_eq!(run.windows, 0);
                }
            }
        }
    }
}

/// Exercises O(1) `prefix_bound` block skip, `min_freq` integer cutoff (with
/// `freq >= FREQ_LUT_BUCKETS`), multi-segment follower advance (`i_end < n`),
/// and the non-monotone NaN LUT fallback (`InverseDocLengthScorer`).
#[test]
fn wide_window_prefix_skip_min_freq_cutoff_and_non_monotone_fallback() {
    let num_docs = 4_096usize;
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(doc_id as u64, 4 + (doc_id as u32 * 7) % 32);
    }
    docs.set_quantized_scoring(true);

    let lead: Vec<_> = (0..1_024u32)
        .map(|i| {
            (
                i * 4,
                if i < 6 {
                    80
                } else if i == 601 {
                    85
                } else if i.is_multiple_of(31) {
                    12
                } else {
                    1 + i % 3
                },
            )
        })
        .collect();
    let follower: Vec<_> = (0..num_docs as u32)
        .filter(|&d| !d.is_multiple_of(5))
        .map(|d| {
            (
                d,
                if d < 256 || d == 2_404 {
                    32
                } else if (1_024..2_048).contains(&d) || (2_560..3_200).contains(&d) {
                    1
                } else {
                    2 + d % 4
                },
            )
        })
        .collect();
    let build = move || {
        vec![
            wide_clause(0, 1.0, &lead, MAX_POSTING_BLOCK_SIZE, num_docs),
            wide_clause(1, 0.9, &follower, MAX_POSTING_BLOCK_SIZE, num_docs),
        ]
    };

    for params in [FtsSearchParams::default(), wide_params(4), wide_params(20)] {
        let run = assert_wide_paths_agree(&build, &docs, &|| VariedBm25ShapeScorer, &params);
        assert!(run.windows >= 2);
        if params.limit == Some(4) {
            assert!(run.blocks_skipped > 0);
        }
    }
    let unit_docs = unit_length_docs(num_docs);
    assert!(
        assert_wide_paths_agree(
            &build,
            &unit_docs,
            &|| InverseDocLengthScorer,
            &wide_params(4)
        )
        .windows
            >= 2
    );
}

/// Single-parameter `LANCE_FTS_WIDE_WINDOW` parsing, legacy narrow fallback
/// (`Off`), forced wide (`On`), and preservation of all safety boundaries
/// (`>16` clauses, `search_after`, memory reservation, and grouped terms).
#[test]
fn wide_window_mode_parse_fallback_and_safety_boundaries() {
    assert_eq!(WideWindowMode::default(), WideWindowMode::Auto);
    for (raw, expected) in [
        ("auto", Some(WideWindowMode::Auto)),
        ("  AUTO \n", Some(WideWindowMode::Auto)),
        ("on", Some(WideWindowMode::On)),
        ("1", Some(WideWindowMode::On)),
        ("off", Some(WideWindowMode::Off)),
        ("0", Some(WideWindowMode::Off)),
        ("", None),
        ("always", None),
        ("2", None),
    ] {
        assert_eq!(WideWindowMode::parse(raw), expected, "{raw:?}");
    }

    let params = wide_params(10);
    let run_mode = |build: &dyn Fn() -> Vec<PostingIterator>, docs: &DocSet, mode, wide| {
        let mut wand = Wand::new(Operator::And, build().into_iter(), docs, UnitScorer)
            .with_bulk_and_mode(mode)
            .with_wide_window_mode(wide);
        let mut rows: Vec<_> = wand
            .search(&params, &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|h| (h.document, h.score.to_bits()))
            .collect();
        rows.sort_unstable();
        (
            rows,
            wand.and_window_stats.wide_windows,
            wand.bulk_and_searches,
        )
    };

    // 1. `Off` forces legacy narrow on a skewed query that `Auto` sends to wide.
    let (skew_docs, skew_build) = skewed_bm25_corpus(2);
    let (classic, ..) = run_mode(
        &skew_build,
        &skew_docs,
        BulkAndMode::Off,
        WideWindowMode::Off,
    );
    let (auto, auto_wins, _) = run_mode(
        &skew_build,
        &skew_docs,
        BulkAndMode::On,
        WideWindowMode::Auto,
    );
    let (off, off_wins, off_bulk) = run_mode(
        &skew_build,
        &skew_docs,
        BulkAndMode::On,
        WideWindowMode::Off,
    );
    assert_eq!(auto, classic);
    assert_eq!(off, classic);
    assert!(auto_wins > 0 && off_bulk > 0 && off_wins == 0);

    // 2. `On` opens wide on a balanced query that `Auto` keeps narrow.
    let num_docs = MAX_POSTING_BLOCK_SIZE * 4;
    let bal_docs = unit_length_docs(num_docs);
    let bal_a: Vec<_> = (0..num_docs as u32)
        .step_by(2)
        .map(|d| (d, 1 + d % 3))
        .collect();
    let bal_b: Vec<_> = (0..num_docs as u32)
        .filter(|&d| d % 3 != 0)
        .map(|d| (d, 1 + d % 4))
        .collect();
    let bal_build = || {
        vec![
            wide_clause(0, 1.0, &bal_a, MAX_POSTING_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &bal_b, MAX_POSTING_BLOCK_SIZE, num_docs),
        ]
    };
    let (classic_bal, ..) = run_mode(&bal_build, &bal_docs, BulkAndMode::Off, WideWindowMode::Off);
    assert_eq!(
        run_mode(&bal_build, &bal_docs, BulkAndMode::On, WideWindowMode::Auto).1,
        0
    );
    let (on_bal, on_wins, _) = run_mode(&bal_build, &bal_docs, BulkAndMode::On, WideWindowMode::On);
    assert_eq!(on_bal, classic_bal);
    assert!(on_wins > 0);

    // 3. `On` never bypasses single-clause, >16 clauses, search_after,
    //    memory/candidate_memory reservations, plain postings, or groups.
    let single_build = || {
        vec![wide_clause(
            0,
            1.0,
            &bal_a,
            MAX_POSTING_BLOCK_SIZE,
            num_docs,
        )]
    };
    let (on_1, on_1_wins, _) = run_mode(
        &single_build,
        &bal_docs,
        BulkAndMode::On,
        WideWindowMode::On,
    );
    assert_eq!(
        on_1,
        run_mode(
            &single_build,
            &bal_docs,
            BulkAndMode::Off,
            WideWindowMode::Off
        )
        .0
    );
    assert_eq!(on_1_wins, 0, "single-clause must stay out of wide windows");

    let many_build = || {
        (0..17u32)
            .map(|t| wide_clause(t, 1.0, &bal_a, MAX_POSTING_BLOCK_SIZE, num_docs))
            .collect()
    };
    let (on_17, on_17_wins, _) =
        run_mode(&many_build, &bal_docs, BulkAndMode::On, WideWindowMode::On);
    assert_eq!(
        on_17,
        run_mode(
            &many_build,
            &bal_docs,
            BulkAndMode::Off,
            WideWindowMode::Off
        )
        .0
    );
    assert_eq!(on_17_wins, 0);

    let resolver = |key: u64| Ok(Some(key));
    let run_sa = |mode| {
        let mut w = Wand::new(
            Operator::And,
            bal_build().into_iter(),
            &bal_docs,
            UnitScorer,
        )
        .with_bulk_and_mode(mode)
        .with_wide_window_mode(WideWindowMode::On)
        .with_search_after(SearchAfterConfig {
            after: None,
            resolve_row_addr: &resolver,
            boost: 1.0,
        });
        let mut rows: Vec<_> = w
            .search(&params, &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|h| (h.document, h.score.to_bits()))
            .collect();
        rows.sort_unstable();
        (rows, w.and_window_stats.wide_windows)
    };
    let (sa_on, sa_wins) = run_sa(BulkAndMode::On);
    assert_eq!(sa_on, run_sa(BulkAndMode::Off).0);
    assert_eq!(sa_wins, 0);

    let pool: Arc<dyn datafusion_execution::memory_pool::MemoryPool> = Arc::new(
        datafusion_execution::memory_pool::GreedyMemoryPool::new(1 << 20),
    );
    let memory = crate::scalar::inverted::FtsSearchMemory::for_pool(&pool);
    let cand_res = memory.as_ref().map(|m| m.reservation());
    for (mem_arg, cand_arg) in [(memory.as_deref(), None), (None, cand_res.as_ref())] {
        let mut mem = Wand::new(
            Operator::And,
            bal_build().into_iter(),
            &bal_docs,
            UnitScorer,
        )
        .with_bulk_and_mode(BulkAndMode::On)
        .with_wide_window_mode(WideWindowMode::On)
        .with_memory(mem_arg, cand_arg)
        .unwrap();
        let mut rows: Vec<_> = mem
            .search(&params, &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|h| (h.document, h.score.to_bits()))
            .collect();
        rows.sort_unstable();
        assert_eq!(rows, classic_bal);
        assert_eq!(mem.and_window_stats.wide_windows, 0);
    }

    let plain_build = || {
        let plain_a = PostingList::Plain(PlainPostingList::new(
            ScalarBuffer::from_iter(bal_a.iter().map(|&(d, _)| u64::from(d))),
            ScalarBuffer::from_iter(bal_a.iter().map(|&(_, f)| f as f32)),
            Some(3.0),
            None,
        ));
        let plain_b = PostingList::Plain(PlainPostingList::new(
            ScalarBuffer::from_iter(bal_b.iter().map(|&(d, _)| u64::from(d))),
            ScalarBuffer::from_iter(bal_b.iter().map(|&(_, f)| f as f32)),
            Some(4.0),
            None,
        ));
        vec![
            shared_clause(0, 0, &plain_a, num_docs),
            shared_clause(1, 1, &plain_b, num_docs),
        ]
    };
    let (plain_on, plain_wins, _) =
        run_mode(&plain_build, &bal_docs, BulkAndMode::On, WideWindowMode::On);
    assert_eq!(
        plain_on,
        run_mode(
            &plain_build,
            &bal_docs,
            BulkAndMode::Off,
            WideWindowMode::Off
        )
        .0
    );
    assert_eq!(plain_wins, 0);

    let grp_build = || {
        let grouped = PostingIterator::same_position_union(
            String::from("g"),
            1,
            1,
            vec![
                wide_clause(1, 1.0, &bal_a, MAX_POSTING_BLOCK_SIZE, num_docs),
                wide_clause(2, 1.0, &bal_b, MAX_POSTING_BLOCK_SIZE, num_docs),
            ],
        )
        .unwrap();
        vec![
            wide_clause(0, 1.0, &bal_a, MAX_POSTING_BLOCK_SIZE, num_docs),
            grouped,
        ]
    };
    let (grp_on, grp_wins, _) =
        run_mode(&grp_build, &bal_docs, BulkAndMode::On, WideWindowMode::On);
    assert_eq!(
        grp_on,
        run_mode(&grp_build, &bal_docs, BulkAndMode::Off, WideWindowMode::Off).0
    );
    assert_eq!(grp_wins, 0);
}

/// Covers remaining wide-window edge paths: `p >= 2` `prefix_bound` accumulation
/// skip, `cutoff >= FREQ_LUT_BUCKETS` whole-segment skip, non-finite `fb_bound`
/// fallback, and `segment_last == u32::MAX` without overflow.
#[test]
fn wide_window_p2_prefix_cutoff64_non_finite_and_u32_max_edges() {
    let num_docs = 2_048usize;
    let docs = unit_length_docs(num_docs);
    let lead: Vec<_> = (0..512u32)
        .map(|i| {
            let d = i * 4;
            let f = if i < 4 {
                45
            } else if d == 1_024 {
                63
            } else if d >= 1_536 {
                40
            } else {
                30
            };
            (d, f)
        })
        .collect();
    let f1: Vec<_> = (0..num_docs as u32)
        .map(|d| {
            let f = if d < 16 {
                45
            } else if d == 1_025 {
                60
            } else if (1_280..1_536).contains(&d) {
                2
            } else if d >= 1_536 {
                40
            } else {
                30
            };
            (d, f)
        })
        .collect();
    let f2: Vec<_> = (0..num_docs as u32)
        .map(|d| {
            let f = if d == 1 {
                63
            } else if d < 16 {
                45
            } else if d == 1_025 || d == 1_793 {
                60
            } else {
                10
            };
            (d, f)
        })
        .collect();
    let build3 = move || {
        vec![
            wide_clause(0, 1.0, &lead, MAX_POSTING_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &f1, MAX_POSTING_BLOCK_SIZE, num_docs),
            wide_clause(2, 1.0, &f2, MAX_POSTING_BLOCK_SIZE, num_docs),
        ]
    };
    let run3 = assert_wide_paths_agree(&build3, &docs, &|| UnitScorer, &wide_params(4));
    assert!(run3.windows >= 2 && run3.blocks_skipped > 0);

    // Exercise `cutoff >= FREQ_LUT_BUCKETS` directly: legacy 128-doc blocks
    // carry a loose `block_max_score` (500.0) that passes `prefix_bound`, while
    // `BoundedScorer` caps `st.lut[63]` at 63.0 so `cutoff` reaches 64 and
    // skips the uncompeting follower block whole without decoding it.
    struct BoundedScorer;
    impl Scorer for BoundedScorer {
        fn query_weight(&self, _: &str) -> f32 {
            1.0
        }
        fn doc_weight(&self, freq: u32, _: u32) -> f32 {
            freq.min(63) as f32
        }
        fn impact_doc_weight_upper_bound(&self, max_freq: u32, _: u32) -> f32 {
            max_freq.min(63) as f32
        }
    }
    let leg_lead_ids: Vec<u32> = (0..256u32).map(|i| i * 4).collect();
    let leg_lead_freqs: Vec<u32> = (0..256u32).map(|i| if i < 4 { 63 } else { 5 }).collect();
    let leg_lead = PostingList::Compressed(CompressedPostingList::new(
        compress_posting_list_with_tail_codec_and_block_size(
            leg_lead_ids.len(),
            leg_lead_ids.iter(),
            leg_lead_freqs.iter(),
            [120.0_f32, 500.0_f32].into_iter(),
            crate::scalar::inverted::PostingTailCodec::VarintDelta,
            LEGACY_BLOCK_SIZE,
        )
        .unwrap(),
        500.0,
        leg_lead_ids.len() as u32,
        crate::scalar::inverted::PostingTailCodec::VarintDelta,
        LEGACY_BLOCK_SIZE,
        None,
        None,
    ));
    let leg_f1_ids: Vec<u32> = (0..1_024u32).collect();
    let leg_f1_freqs: Vec<u32> = (0..1_024u32).map(|d| if d < 16 { 63 } else { 1 }).collect();
    let leg_f1 = PostingList::Compressed(CompressedPostingList::new(
        compress_posting_list_with_tail_codec_and_block_size(
            leg_f1_ids.len(),
            leg_f1_ids.iter(),
            leg_f1_freqs.iter(),
            [63.0, 5.0, 5.0, 5.0, 63.0, 5.0, 5.0, 5.0].into_iter(),
            crate::scalar::inverted::PostingTailCodec::VarintDelta,
            LEGACY_BLOCK_SIZE,
        )
        .unwrap(),
        63.0,
        leg_f1_ids.len() as u32,
        crate::scalar::inverted::PostingTailCodec::VarintDelta,
        LEGACY_BLOCK_SIZE,
        None,
        None,
    ));
    let build_cutoff = || {
        vec![
            shared_clause(0, 0, &leg_lead, num_docs),
            shared_clause(1, 1, &leg_f1, num_docs),
        ]
    };
    let cutoff_run =
        assert_wide_paths_agree(&build_cutoff, &docs, &|| BoundedScorer, &wide_params(4));
    assert!(cutoff_run.windows >= 2 && cutoff_run.blocks_skipped > 0);

    struct InfLowBoundScorer;
    impl Scorer for InfLowBoundScorer {
        fn query_weight(&self, _: &str) -> f32 {
            1.0
        }
        fn doc_weight(&self, freq: u32, _: u32) -> f32 {
            freq as f32
        }
        fn impact_doc_weight_upper_bound(&self, max_freq: u32, _: u32) -> f32 {
            if max_freq <= 2 {
                f32::INFINITY
            } else {
                max_freq as f32
            }
        }
    }
    let inf_run = assert_wide_paths_agree(&build3, &docs, &|| InfLowBoundScorer, &wide_params(4));
    assert!(inf_run.windows >= 2);

    struct MaxDocSource;
    impl WandDocuments for MaxDocSource {
        type Candidate = u64;
        fn len(&self) -> usize {
            4
        }
        fn any_invisible(&self) -> bool {
            false
        }
        fn scoring_norms(&self) -> Option<&[u8]> {
            None
        }
        fn scoring_num_tokens(&self, _: u32) -> u32 {
            1
        }
        fn doc_length(&self, _: &DocInfo) -> u32 {
            1
        }
        fn document_key(&self, doc: &DocInfo) -> Option<u64> {
            Some(doc.doc_id())
        }
        fn document_key_for_doc_id(&self, doc_id: u32) -> Option<u64> {
            Some(u64::from(doc_id))
        }
        fn candidate_from_key(&self, key: u64) -> u64 {
            key
        }
        fn flat_documents(&self) -> Option<FlatDocuments<'_>> {
            None
        }
        fn flat_doc_length(&self, _: u64, _: u64, _: bool) -> u32 {
            1
        }
    }
    let tail_a = vec![(10u32, 1u32), (20, 2), (u32::MAX - 1, 3), (u32::MAX, 4)];
    let tail_b = vec![
        (10u32, 2u32),
        (20, 1),
        (u32::MAX - 2, 1),
        (u32::MAX - 1, 2),
        (u32::MAX, 5),
    ];
    let run_tail = |mode, wide| {
        let mut w = Wand::new(
            Operator::And,
            vec![
                wide_clause(0, 1.0, &tail_a, MAX_POSTING_BLOCK_SIZE, 4),
                wide_clause(1, 1.0, &tail_b, MAX_POSTING_BLOCK_SIZE, 4),
            ]
            .into_iter(),
            &MaxDocSource,
            UnitScorer,
        )
        .with_bulk_and_mode(mode)
        .with_wide_window_mode(wide);
        let mut rows: Vec<_> = w
            .search(&wide_params(4), &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|h| (h.document, h.score.to_bits()))
            .collect();
        rows.sort_unstable();
        (rows, w.and_window_stats.wide_windows)
    };
    let (tail_wide, tail_wins) = run_tail(BulkAndMode::On, WideWindowMode::On);
    assert_eq!(tail_wide, run_tail(BulkAndMode::Off, WideWindowMode::Off).0);
    // Single-block sparse postings spanning past `WIDE_MAX_SPAN` (`u32::MAX`)
    // must not be chopped into 65536-doc micro-windows: `wide_end >= win_end`
    // covers the whole block in one wide window.
    assert_eq!(tail_wins, 1);
    assert!(tail_wide.iter().any(|&(d, _)| d == u64::from(u32::MAX)));

    // Single physical posting repeated across 2 logical clauses (`num_phys == 1`)
    // must stay on narrow even under `WideWindowMode::On`.
    let dup_list = generate_impact_posting_list_with_freqs_and_block_size(
        vec![10u32, 20, 30, 40],
        vec![1, 2, 3, 4],
        vec![1; 4],
        MAX_POSTING_BLOCK_SIZE,
    );
    let run_dup = |mode, wide| {
        let mut w = Wand::new(
            Operator::And,
            vec![
                shared_clause(0, 0, &dup_list, 4),
                shared_clause(0, 1, &dup_list, 4),
            ]
            .into_iter(),
            &MaxDocSource,
            UnitScorer,
        )
        .with_bulk_and_mode(mode)
        .with_wide_window_mode(wide);
        let mut rows: Vec<_> = w
            .search(&wide_params(4), &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|h| (h.document, h.score.to_bits()))
            .collect();
        rows.sort_unstable();
        (rows, w.and_window_stats.wide_windows)
    };
    let (dup_on, dup_wins) = run_dup(BulkAndMode::On, WideWindowMode::On);
    assert_eq!(dup_on, run_dup(BulkAndMode::Off, WideWindowMode::Off).0);
    assert_eq!(dup_wins, 0);
}

/// Lazy lead-frequency decoding under a positive floor:
/// 1) Zero survivors without any `weakest + rem` prune decodes 0 lead freq blocks.
/// 2) Mid-`p == 1` transition resolves earlier `0..out` offsets and switches to
///    borrowed lead frequencies cleanly.
/// 3) Mid-`p == 2` transition resolves both `0..out` and `i..n` in one decode.
#[test]
fn wide_window_lazy_lead_freqs_transitions_and_zero_survivor_skip() {
    // Case 1: positive floor (via shared threshold = 5.0), follower block bound
    // 10 so `weakest(1) + 10 = 11 > 5` never triggers `weakest + rem`, and all
    // lead docs are odd while follower docs are even -> 0 survivors, 0 lead
    // frequency decodes.
    let num_docs = 1_024usize;
    let docs = unit_length_docs(num_docs);
    let odd_lead = (0..64u32).map(|i| (i * 16 + 1, 2)).collect::<Vec<_>>();
    let even_foll = (0..512u32).map(|i| (i * 2, 10)).collect::<Vec<_>>();
    let shared_floor = Arc::new(AtomicU32::new(5.0_f32.to_bits()));
    let mut wand = Wand::new(
        Operator::And,
        vec![
            wide_clause(0, 1.0, &odd_lead, MAX_POSTING_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &even_foll, MAX_POSTING_BLOCK_SIZE, num_docs),
        ]
        .into_iter(),
        &docs,
        UnitScorer,
    )
    .with_bulk_and_mode(BulkAndMode::On)
    .with_bulk_and_wide(WideOverride::Always)
    .with_shared_threshold(shared_floor);
    let hits = wand
        .search(&wide_params(10), &NoOpMetricsCollector)
        .unwrap();
    assert!(hits.is_empty());
    assert!(wand.and_window_stats.wide_windows > 0);
    assert_eq!(wand.and_window_stats.wide_lead_freq_decodes, 0);

    // Case 2: mid-`p == 1` transition with `lead_lo > 0` and positive floor=7.0.
    // Block 0 of follower 1 has max_freq=10 (`1 + 10 >= 7`, no prune) and
    // produces hits (`out > 0` holding raw offsets); block 1 has max_freq=3
    // (`1 + 3 < 7`, triggers lazy decode + resolves `0..out`); block 2 has
    // max_freq=8 (no prune, writes decoded frequencies directly).
    let num_docs = 2_048usize;
    let docs = unit_length_docs(num_docs);
    let lead = (0..64u32)
        .map(|i| (i * 16, if i % 4 == 0 { 6 } else { 1 }))
        .collect::<Vec<_>>();
    let mut f1 = (16..272u32)
        .map(|d| (d, if d == 16 { 10 } else { 2 }))
        .collect::<Vec<_>>();
    f1.extend((272..528u32).map(|d| (d, if d == 272 { 3 } else { 1 })));
    f1.extend((528..=1_008u32).map(|d| (d, if d == 528 { 8 } else { 1 })));
    let build_p1 = move || {
        vec![
            wide_clause(0, 1.0, &lead, MAX_POSTING_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &f1, MAX_POSTING_BLOCK_SIZE, num_docs),
        ]
    };
    let run_p1_seeded = |mode, wide| {
        let floor = Arc::new(AtomicU32::new(7.0_f32.to_bits()));
        let mut w = Wand::new(Operator::And, build_p1().into_iter(), &docs, UnitScorer)
            .with_bulk_and_mode(mode)
            .with_bulk_and_wide(wide)
            .with_shared_threshold(floor);
        let mut rows: Vec<_> = w
            .search(&wide_params(10), &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|h| (h.document, h.score.to_bits(), h.freqs))
            .collect();
        rows.sort_unstable();
        (
            rows,
            w.and_window_stats.wide_windows,
            w.and_window_stats.wide_lead_freq_decodes,
        )
    };
    let (classic_p1, _, _) = run_p1_seeded(BulkAndMode::Off, WideOverride::Off);
    let (wide_p1, wins_p1, decodes_p1) = run_p1_seeded(BulkAndMode::On, WideOverride::Always);
    assert_eq!(wide_p1, classic_p1);
    assert!(!wide_p1.is_empty());
    assert_eq!(wins_p1, 1);
    assert_eq!(decodes_p1, 1);

    // Case 3: mid-`p == 2` split transition (`0..out` + `i..n`) with positive
    // shared floor=12.0 and non-zero `lead_lo` (f1 starts at doc 16 > lead's
    // doc 0). Block 0 of f2 has max_freq=11 (`weakest(2) + 11 = 13 > 12`, no
    // prune, producing `out > 0` raw-offset hits); block 1 has max_freq=5
    // (`2 + 5 = 7 <= 12` triggers `resolve_lead_freqs_split` across both
    // non-empty `0..out` and `i..n`, while `prefix_bound(16) + 5 = 21 > 12`
    // avoids whole-block skipping).
    let lead3 = (0..96u32)
        .map(|i| (i * 16, 1 + (i % 7)))
        .collect::<Vec<_>>();
    let f1_3 = (16..1_536u32)
        .map(|d| (d, if d % 256 == 16 { 9 } else { 2 }))
        .collect::<Vec<_>>();
    let mut f2_3 = (16..272u32)
        .map(|d| (d, if d == 16 { 11 } else { 2 }))
        .collect::<Vec<_>>();
    f2_3.extend((272..528u32).map(|d| (d, if d == 272 { 5 } else { 4 })));
    f2_3.extend((528..1_536u32).map(|d| (d, if d == 528 { 8 } else { 2 })));
    let build_p2 = move || {
        vec![
            wide_clause(0, 1.0, &lead3, MAX_POSTING_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &f1_3, MAX_POSTING_BLOCK_SIZE, num_docs),
            wide_clause(2, 1.0, &f2_3, MAX_POSTING_BLOCK_SIZE, num_docs),
        ]
    };
    let floor_seed = 12.0_f32.to_bits();
    let run_with_seed = |mode, wide| {
        let floor = Arc::new(AtomicU32::new(floor_seed));
        let mut w = Wand::new(Operator::And, build_p2().into_iter(), &docs, UnitScorer)
            .with_bulk_and_mode(mode)
            .with_bulk_and_wide(wide)
            .with_shared_threshold(floor);
        let mut rows: Vec<_> = w
            .search(&wide_params(10), &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|h| (h.document, h.score.to_bits(), h.freqs))
            .collect();
        rows.sort_unstable();
        (rows, w.and_window_stats.wide_lead_freq_decodes)
    };
    let (classic_rows, _) = run_with_seed(BulkAndMode::Off, WideOverride::Off);
    let (wide_rows, decodes) = run_with_seed(BulkAndMode::On, WideOverride::Always);
    assert_eq!(wide_rows, classic_rows);
    assert!(
        wide_rows.iter().any(|&(doc, ..)| doc < 272)
            && wide_rows.iter().any(|&(doc, ..)| doc >= 272),
        "Case 3 must cover surviving docs from both sides of the split: {wide_rows:?}"
    );
    assert_eq!(decodes, 1);

    // Case 4: phrase query with `lead_lo > 0` and mid-`p == 1` borrowed-lead
    // transition verifies lazy `st.pidx[out]` indexing matches classic.
    let ph_lead = (0..64u32)
        .map(|i| {
            let pos = if i % 4 == 0 {
                vec![0, 5, 10, 15]
            } else {
                vec![0]
            };
            (i * 16, pos)
        })
        .collect::<Vec<_>>();
    let mut ph_f1 = (16..272u32)
        .map(|d| (d, if d == 16 { vec![1, 6, 11, 16] } else { vec![1] }))
        .collect::<Vec<_>>();
    ph_f1.extend((272..=1_008u32).map(|d| (d, vec![1])));
    let build_ph = move || {
        vec![
            wide_phrase_clause(0, 1.0, &ph_lead, num_docs),
            wide_phrase_clause(1, 1.0, &ph_f1, num_docs),
        ]
    };
    let run_ph = |mode, wide| {
        let floor = Arc::new(AtomicU32::new(3.0_f32.to_bits()));
        let mut w = Wand::new(Operator::And, build_ph().into_iter(), &docs, UnitScorer)
            .with_bulk_and_mode(mode)
            .with_bulk_and_wide(wide)
            .with_shared_threshold(floor);
        let mut rows: Vec<_> = w
            .search(
                &wide_params(10).with_phrase_slop(Some(0)),
                &NoOpMetricsCollector,
            )
            .unwrap()
            .into_iter()
            .map(|h| (h.document, h.score.to_bits(), h.freqs))
            .collect();
        rows.sort_unstable();
        rows
    };
    let ph_classic = run_ph(BulkAndMode::Off, WideOverride::Off);
    let ph_wide = run_ph(BulkAndMode::On, WideOverride::Always);
    assert_eq!(ph_wide, ph_classic);
    assert!(!ph_wide.is_empty());

    // Case 5: `wide_gate_inputs` takes the max physical follower cost, not the
    // sum: 3 distinct 2x followers sum to 6x (>= 4x) but max is 2x (< 4x), so
    // Auto stays narrow.
    let small_lead = (0..128u32).map(|i| (i * 8, 1)).collect::<Vec<_>>();
    let twice_foll = (0..256u32).map(|i| (i * 4, 1)).collect::<Vec<_>>();
    let build_max = move || {
        vec![
            wide_clause(0, 1.0, &small_lead, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(1, 1.0, &twice_foll, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(2, 1.0, &twice_foll, LEGACY_BLOCK_SIZE, num_docs),
            wide_clause(3, 1.0, &twice_foll, LEGACY_BLOCK_SIZE, num_docs),
        ]
    };
    let max_run = run_wide_path(
        &build_max,
        &docs,
        &|| UnitScorer,
        &wide_params(10),
        BulkAndMode::On,
        WideOverride::Auto,
    );
    assert_eq!(
        max_run.windows + max_run.fit_windows,
        0,
        "sum=6x but max=2x < 4x must keep Auto narrow: {max_run:?}"
    );

    // Case 6: 9 physical clauses exceed `SmallVec<[_; 8]>` inline capacity for
    // both `WideState::mult` (len 9) and `WideState::suffix` (len 10), exercise
    // incremental `weakest` across `p = 1..9` with pruning across 2 wide
    // windows, and hit every segment boundary fast path (1-doc, mid-slice
    // `i + 2..n - 1`, remaining-in-block, and final follower block).
    let nine_lead = (0..256u32)
        .map(|i| (i * 6, 1 + (i % 4)))
        .collect::<Vec<_>>();
    let nine_followers: Vec<Vec<(u32, u32)>> = (1..9usize)
        .map(|k| {
            let step = if k == 1 {
                1u32
            } else if k == 2 {
                2
            } else {
                3
            };
            (0..num_docs as u32)
                .step_by(step as usize)
                .map(|d| {
                    (
                        d,
                        if d % 18 == 0 {
                            5
                        } else {
                            1 + ((d + k as u32) % 3)
                        },
                    )
                })
                .collect()
        })
        .collect();
    let build_nine = move || {
        let mut clauses = Vec::with_capacity(9);
        clauses.push(wide_clause(0, 1.0, &nine_lead, LEGACY_BLOCK_SIZE, num_docs));
        for (idx, pairs) in nine_followers.iter().enumerate() {
            clauses.push(wide_clause(
                (idx + 1) as u32,
                1.0,
                pairs,
                LEGACY_BLOCK_SIZE,
                num_docs,
            ));
        }
        clauses
    };
    let nine_run = assert_wide_paths_agree(&build_nine, &docs, &|| UnitScorer, &wide_params(4));
    assert!(
        nine_run.windows >= 2,
        "9-clause test must execute across multiple wide windows: {nine_run:?}"
    );
}

fn singleton_wide_clause(
    term: u32,
    weight: f32,
    doc_id: u32,
    frequency: u32,
    block_size: usize,
    with_impact: bool,
    num_docs: usize,
) -> PostingIterator {
    let impact_norm = with_impact.then_some(crate::scalar::inverted::index::quantize_doc_length(1));
    let max_score = weight * frequency as f32;
    let singleton = SingletonPostingList::new(
        doc_id,
        frequency,
        max_score,
        block_size,
        crate::scalar::inverted::PostingTailCodec::VarintDelta,
        impact_norm,
    );
    PostingIterator::with_query_weight(
        format!("t{term}"),
        term,
        term,
        weight,
        QueryPosting::Singleton(singleton),
        num_docs,
    )
}

/// Gate-2 mandatory verification: WideWindow with a `QueryPosting::Singleton`
/// lead must initialize `lead_freqs_ptr` alongside `lead_freqs_resolved = true`,
/// exercising BOTH competitive-floor pruning AND surviving candidates with
/// `TF > 1` (including wide `TF >= 256`), plus singleton followers (late-id
/// resolution and pruned/phrase paths) and singleton posting reuse.
#[rstest]
#[case::v2_legacy(LEGACY_BLOCK_SIZE, false)]
#[case::v3_impact(MAX_POSTING_BLOCK_SIZE, true)]
fn wide_window_singleton_lead_pruning_and_tf_gt_1(
    #[case] block_size: usize,
    #[case] with_impact: bool,
) {
    let num_docs = 4096usize;
    let docs = unit_length_docs(num_docs);
    // Dense follower covering many blocks so WideWindow opens under Auto & Always.
    let dense_follower: Vec<(u32, u32)> = (0..num_docs as u32)
        .step_by(2)
        .map(|d| (d, 1 + (d % 3)))
        .collect();
    let dense_follower_2: Vec<(u32, u32)> = (0..num_docs as u32)
        .step_by(4)
        .map(|d| (d, 2 + (d % 2)))
        .collect();

    // Case 1: Singleton lead with TF > 1 (both byte TF = 7 and wide TF = 300)
    // survives and matches Compressed bit-for-bit under Classic, Auto, Always.
    for &(lead_doc, lead_tf) in &[(40u32, 1u32), (1024, 7), (2048, 300)] {
        let compressed_build = || {
            vec![
                wide_clause(0, 1.5, &[(lead_doc, lead_tf)], block_size, num_docs),
                wide_clause(1, 1.0, &dense_follower, block_size, num_docs),
                wide_clause(2, 1.0, &dense_follower_2, block_size, num_docs),
            ]
        };
        let singleton_build = || {
            vec![
                singleton_wide_clause(0, 1.5, lead_doc, lead_tf, block_size, with_impact, num_docs),
                wide_clause(1, 1.0, &dense_follower, block_size, num_docs),
                wide_clause(2, 1.0, &dense_follower_2, block_size, num_docs),
            ]
        };
        let baseline =
            assert_wide_paths_agree(&compressed_build, &docs, &|| UnitScorer, &wide_params(10));
        let singleton_run =
            assert_wide_paths_agree(&singleton_build, &docs, &|| UnitScorer, &wide_params(10));
        assert_eq!(singleton_run.rows, baseline.rows);
        assert_eq!(singleton_run.scores, baseline.scores);
        assert_eq!(singleton_run.floor, baseline.floor);
        assert_eq!(singleton_run.rows.len(), 1);
        assert_eq!(singleton_run.rows[0].0, u64::from(lead_doc));
        assert_eq!(singleton_run.rows[0].2[0], (0, lead_tf));
        assert!(singleton_run.windows >= 1);
        assert_eq!(
            singleton_run.lead_freq_decodes, 0,
            "singleton lead frequencies are resolved upfront without block decode"
        );
    }

    // Case 2: Competitive-floor pruning on a singleton lead (`wide_window.rs:507`)
    // AND surviving candidate with TF > 1 (`wide_window.rs:716`) under an active
    // shared floor using real BM25 impact/block bounds so `run_wide_window`
    // opens (`lead_block_max + follower_global_max >= floor`), then the per-block
    // follower bound at doc 1024 hits `weakest + rem < floor`:
    //   - `TF = 1` singleton lead is pruned via `lead_freqs_ptr` (`wide_blocks_skipped >= 1`);
    //   - `TF = 7` singleton lead survives and writes exact `freq = 7` at `:716`.
    let bm25_scorer = || {
        // Choose `w0 ≈ 3.91` (`df=1000 / 50_000`) and `w1 ≈ 8.48` (`df=10 / 50_000`)
        // so that on V3 impact lists, a high-TF block (freq=50) in docs 0..512 keeps
        // `follower.global_upper_bound()` well above `floor` while doc 1024's block
        // (freq=1) drops `weakest + fb_bound` strictly below `floor`!
        MemBM25Scorer::new(
            50_000,
            50_000,
            std::collections::HashMap::from([
                ("t0".to_owned(), 1_000usize),
                ("t1".to_owned(), 10usize),
            ]),
        )
    };
    let prunable_follower_docs: Vec<u32> = (0..num_docs as u32).step_by(2).collect();
    let prunable_follower_freqs: Vec<u32> = prunable_follower_docs
        .iter()
        .map(|&d| if with_impact && d < 512 { 50 } else { 1 })
        .collect();
    let prunable_follower_lens = vec![1u32; prunable_follower_docs.len()];
    let run_with_shared_floor = |lead_tf: u32, floor_score: f32| {
        let compressed_floor = Arc::new(AtomicU32::new(floor_score.to_bits()));
        let singleton_floor = Arc::new(AtomicU32::new(floor_score.to_bits()));
        let params = FtsSearchParams::default()
            .with_limit(Some(1))
            .with_wand_factor(1.0);
        let scorer = bm25_scorer();
        let w0 = scorer.query_weight("t0");
        let w1 = scorer.query_weight("t1");
        let lead_max_score = w0 * BM25_DOC_WEIGHT_UPPER_BOUND;
        let make_follower = || {
            let list = if with_impact {
                generate_impact_posting_list_with_freqs_and_block_size(
                    prunable_follower_docs.clone(),
                    prunable_follower_freqs.clone(),
                    prunable_follower_lens.clone(),
                    block_size,
                )
            } else {
                generate_posting_list_with_freqs(
                    prunable_follower_docs.clone(),
                    prunable_follower_freqs.clone(),
                    w1 * scorer.doc_weight(1, 1),
                    None,
                    true,
                )
            };
            PostingIterator::with_query_weight("t1".into(), 1, 1, w1, list, num_docs)
        };
        let compressed_lead = if with_impact {
            let list = generate_impact_posting_list_with_freqs_and_block_size(
                vec![1024],
                vec![lead_tf],
                vec![1],
                block_size,
            );
            PostingIterator::with_query_weight("t0".into(), 0, 0, w0, list, num_docs)
        } else {
            let list = generate_posting_list_with_freqs(
                vec![1024],
                vec![lead_tf],
                lead_max_score,
                None,
                true,
            );
            PostingIterator::with_query_weight("t0".into(), 0, 0, w0, list, num_docs)
        };
        let singleton_lead = PostingIterator::with_query_weight(
            "t0".into(),
            0,
            0,
            w0,
            QueryPosting::Singleton(SingletonPostingList::new(
                1024,
                lead_tf,
                lead_max_score,
                block_size,
                crate::scalar::inverted::PostingTailCodec::VarintDelta,
                with_impact.then_some(crate::scalar::inverted::index::quantize_doc_length(1)),
            )),
            num_docs,
        );

        let mut wand_compressed = Wand::new(
            Operator::And,
            vec![compressed_lead, make_follower()].into_iter(),
            &docs,
            bm25_scorer(),
        )
        .with_shared_threshold(compressed_floor)
        .with_bulk_and_mode(BulkAndMode::On)
        .with_bulk_and_wide(WideOverride::Always);
        let expected = wand_compressed
            .search(&params, &NoOpMetricsCollector)
            .unwrap();

        let mut wand_singleton = Wand::new(
            Operator::And,
            vec![singleton_lead, make_follower()].into_iter(),
            &docs,
            bm25_scorer(),
        )
        .with_shared_threshold(singleton_floor)
        .with_bulk_and_mode(BulkAndMode::On)
        .with_bulk_and_wide(WideOverride::Always);
        let actual = wand_singleton
            .search(&params, &NoOpMetricsCollector)
            .unwrap();

        let expected_pairs: Vec<(u64, u32)> = expected
            .iter()
            .map(|c| (c.document, c.score.to_bits()))
            .collect();
        let actual_pairs: Vec<(u64, u32)> = actual
            .iter()
            .map(|c| (c.document, c.score.to_bits()))
            .collect();
        assert_eq!(actual_pairs, expected_pairs);
        (
            actual_pairs,
            wand_singleton.and_window_stats.wide_windows,
            wand_singleton.and_window_stats.wide_blocks_skipped,
        )
    };

    // Compute exact floor strictly between (lut[1] + follower_block_1024_bound)
    // and (actual_tf7_lead + follower_exact_1024).
    let scorer_ref = bm25_scorer();
    let w0 = scorer_ref.query_weight("t0");
    let w1 = scorer_ref.query_weight("t1");
    let lut1_lead = w0 * scorer_ref.doc_weight(1, 0);
    let tf7_lead = w0 * scorer_ref.doc_weight(7, 1);
    let follower_block_1024_bound = w1 * scorer_ref.doc_weight(1, 1);
    let follower_exact_1024 = w1 * scorer_ref.doc_weight(1, 1);
    assert!(
        lut1_lead + follower_block_1024_bound < tf7_lead + follower_exact_1024,
        "BM25 TF=7 actual must exceed TF=1 LUT upper bound: lut1+fb={}, tf7+fexact={}",
        lut1_lead + follower_block_1024_bound,
        tf7_lead + follower_exact_1024
    );
    let mid_floor =
        0.5 * ((lut1_lead + follower_block_1024_bound) + (tf7_lead + follower_exact_1024));

    let (pruned_rows, pruned_windows, pruned_skips) = run_with_shared_floor(1, mid_floor);
    assert!(
        pruned_rows.is_empty(),
        "TF=1 singleton lead must be pruned under competitive floor {mid_floor}"
    );
    if !with_impact {
        // Without impact bounds, the conservative list max opens `run_wide_window`
        // and exercises per-candidate `lead_freqs_ptr` pruning at `:507`.
        // (With V3 impacts, `block_bound_at(0)` is already exact for a singleton,
        // so `and_advance_target` prunes the block before opening a wide window.)
        assert!(
            pruned_windows >= 1,
            "V2 TF=1 singleton lead must open wide window before per-candidate pruning"
        );
        assert!(
            pruned_skips >= 1,
            "V2 TF=1 singleton lead must trigger wide_window per-candidate block skip at :507"
        );
    }

    let (surviving_rows, surviving_windows, _) = run_with_shared_floor(7, mid_floor);
    assert!(
        surviving_windows >= 1,
        "TF=7 singleton lead must open wide window and score at :716"
    );
    assert_eq!(
        surviving_rows.len(),
        1,
        "TF=7 singleton lead must survive competitive floor {mid_floor}"
    );
    assert_eq!(surviving_rows[0].0, 1024);
    assert_eq!(
        surviving_rows[0].1,
        (tf7_lead + follower_exact_1024).to_bits()
    );

    // Case 3: Two singletons (so one is lead and the second is a genuine singleton
    // follower exercising `wide_window` follower intersection & `late_ids`
    // resolution) alongside a dense follower.
    let singleton_follower_build = || {
        vec![
            singleton_wide_clause(0, 1.0, 1024, 3, block_size, with_impact, num_docs),
            singleton_wide_clause(1, 1.0, 1024, 11, block_size, with_impact, num_docs),
            wide_clause(2, 1.0, &dense_follower, block_size, num_docs),
        ]
    };
    let follower_run = assert_wide_paths_agree(
        &singleton_follower_build,
        &docs,
        &|| UnitScorer,
        &wide_params(10),
    );
    assert_eq!(follower_run.rows.len(), 1);
    assert_eq!(follower_run.rows[0].0, 1024);
    assert!(follower_run.rows[0].2.contains(&(0, 3)));
    assert!(follower_run.rows[0].2.contains(&(1, 11)));
}
