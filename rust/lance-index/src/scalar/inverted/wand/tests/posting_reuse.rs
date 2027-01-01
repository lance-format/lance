// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::scalar::inverted::FtsSearchMemory;
use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

/// One conjunction result: document, length, `(term_index, frequency)` pairs
/// sorted by term index, and the score bits. Decode counts stay on the
/// posting iterators after the search.
type ReuseRow = (u64, u32, Vec<(u32, u32)>, u32);

#[derive(Debug)]
struct ReuseRun {
    rows: Vec<ReuseRow>,
    floor: u32,
    windows: usize,
    fit_windows: usize,
    bulk: bool,
    decodes: Vec<(u32, usize)>,
}

fn varied_docs(num_docs: usize) -> DocSet {
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(doc_id as u64, 1 + (doc_id as u32 % 17));
    }
    docs
}

fn compressed_freqs(docs: &[(u32, u32)], max_score: f32) -> PostingList {
    compressed_freqs_for_block(docs, max_score, crate::scalar::inverted::LEGACY_BLOCK_SIZE)
}

fn compressed_freqs_for_block(
    docs: &[(u32, u32)],
    max_score: f32,
    block_size: usize,
) -> PostingList {
    let ids = docs.iter().map(|&(doc, _)| doc).collect::<Vec<_>>();
    let freqs = docs.iter().map(|&(_, freq)| freq).collect::<Vec<_>>();
    if block_size == MAX_POSTING_BLOCK_SIZE {
        let lengths = ids.iter().map(|&doc| 1 + doc % 17).collect::<Vec<_>>();
        generate_impact_posting_list_with_freqs_and_block_size(ids, freqs, lengths, block_size)
    } else {
        generate_posting_list_with_freqs(ids, freqs, max_score, None, true)
    }
}

fn compressed_positions(docs: &[(u32, Vec<u32>)], max_score: f32) -> PostingList {
    let ids = docs.iter().map(|&(doc, _)| doc).collect::<Vec<_>>();
    let positions = docs.iter().map(|(_, pos)| pos.clone()).collect::<Vec<_>>();
    generate_posting_list_with_positions(ids, positions, max_score, true)
}

fn reuse_clause(
    token_id: u32,
    position: u32,
    weight: f32,
    list: PostingList,
    num_docs: usize,
) -> PostingIterator {
    PostingIterator::with_query_weight(
        format!("t{token_id}"),
        token_id,
        position,
        weight,
        list,
        num_docs,
    )
}

#[derive(Clone, Copy, Debug)]
enum ReuseBudget {
    None,
    Memory,
    Candidates,
}

fn run_reuse_path<S: Scorer>(
    build: &impl Fn() -> Vec<PostingIterator>,
    docs: &DocSet,
    scorer: &impl Fn() -> S,
    params: &FtsSearchParams,
    mode: BulkAndMode,
    wide: WideOverride,
) -> ReuseRun {
    run_reuse_path_budgeted(build, docs, scorer, params, mode, wide, ReuseBudget::None)
}

fn run_reuse_path_budgeted<S: Scorer>(
    build: &impl Fn() -> Vec<PostingIterator>,
    docs: &DocSet,
    scorer: &impl Fn() -> S,
    params: &FtsSearchParams,
    mode: BulkAndMode,
    wide: WideOverride,
    budget: ReuseBudget,
) -> ReuseRun {
    let floor = Arc::new(AtomicU32::new(0.0_f32.to_bits()));
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let memory = FtsSearchMemory::for_pool(&pool);
    let candidates = memory.as_ref().map(|memory| memory.reservation());
    let wand = Wand::new(Operator::And, build().into_iter(), docs, scorer())
        .with_bulk_and_mode(mode)
        .with_bulk_and_wide(wide)
        .with_shared_threshold(floor.clone());
    let mut wand = match budget {
        ReuseBudget::None => wand,
        ReuseBudget::Memory => wand
            .with_memory(memory.as_deref(), None)
            .expect("memory reservation"),
        ReuseBudget::Candidates => wand
            .with_memory(None, candidates.as_ref())
            .expect("candidate reservation"),
    };
    let hits = wand.search(params, &NoOpMetricsCollector).unwrap();
    let mut rows = hits
        .into_iter()
        .map(|hit| {
            let mut freqs = hit.freqs.into_vec();
            freqs.sort_unstable();
            (hit.document, hit.doc_length, freqs, hit.score.to_bits())
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    ReuseRun {
        rows,
        floor: floor.load(Ordering::Relaxed),
        windows: wand.and_window_stats.wide_windows,
        fit_windows: wand.and_window_stats.wide_fit_windows,
        bulk: wand.bulk_and_searches > 0,
        decodes: wand
            .lead
            .iter()
            .map(|posting| (posting.token_id, posting.frequency_blocks_decoded()))
            .collect(),
    }
}

fn assert_rows_match(actual: &ReuseRun, classic: &ReuseRun, label: &str) {
    assert_eq!(
        actual.rows, classic.rows,
        "{label} changed rows, term indexes, frequencies or score bits"
    );
    assert_eq!(
        actual.floor, classic.floor,
        "{label} changed the k-th score"
    );
}

/// A repeated token must not decode its frequencies once per logical copy.
/// Collapsing the lead to one iterator per token also satisfies the check.
fn assert_token_frequencies_shared(run: &ReuseRun, token_id: u32, label: &str) {
    let counts = run
        .decodes
        .iter()
        .filter(|(id, _)| *id == token_id)
        .map(|(_, decoded)| *decoded)
        .collect::<Vec<_>>();
    assert!(
        !counts.is_empty(),
        "{label}: token {token_id} left no posting iterator"
    );
    let sum = counts.iter().sum::<usize>();
    let max = counts.iter().copied().max().unwrap_or(0);
    assert!(
        max > 0,
        "{label}: token {token_id} never decoded frequencies"
    );
    assert_eq!(
        sum, max,
        "{label}: token {token_id} decoded frequencies once per logical copy: {counts:?}"
    );
}

/// Distinct payloads that share a token id must keep independent frequency
/// decode state: every logical copy decodes, so the sum exceeds the max.
fn assert_token_frequencies_unshared(run: &ReuseRun, token_id: u32, label: &str) {
    let counts = run
        .decodes
        .iter()
        .filter(|(id, _)| *id == token_id)
        .map(|(_, decoded)| *decoded)
        .collect::<Vec<_>>();
    assert!(
        counts.len() >= 2,
        "{label}: token {token_id} must keep every logical iterator"
    );
    assert!(
        counts.iter().all(|&decoded| decoded > 0),
        "{label}: token {token_id} skipped a distinct payload: {counts:?}"
    );
    let sum = counts.iter().sum::<usize>();
    let max = counts.iter().copied().max().unwrap_or(0);
    assert!(
        sum > max,
        "{label}: token {token_id} shared decode across distinct payloads: {counts:?}"
    );
}

fn sparse_docs(num_docs: u32, stride: u32, salt: u32) -> Vec<(u32, u32)> {
    (0..num_docs)
        .filter(|doc| doc % stride == 0)
        .map(|doc| (doc, 1 + (doc + salt) % 7))
        .collect()
}

fn dense_docs(num_docs: u32, salt: u32) -> Vec<(u32, u32)> {
    (0..num_docs)
        .map(|doc| (doc, 1 + (doc + salt) % 5))
        .collect()
}

/// Logical layouts that keep two copies of one token: non-adjacent in query
/// order, both copies on the lead after the cost sort, or both copies at the
/// tail. Frequencies vary by document so a dropped or swapped copy changes
/// the recorded pairs.
#[derive(Clone, Copy)]
enum RepeatLayout {
    Nonadjacent,
    Lead,
    Tail,
}

fn repeat_build(layout: RepeatLayout, num_docs: u32) -> impl Fn() -> Vec<PostingIterator> {
    move || {
        let rare = sparse_docs(num_docs, 8, 1);
        let common = dense_docs(num_docs, 3);
        let n = num_docs as usize;
        match layout {
            RepeatLayout::Nonadjacent => {
                let rare_list = compressed_freqs(&rare, 7.0);
                let common_list = compressed_freqs(&common, 16_777_216.0 * 5.0);
                vec![
                    reuse_clause(0, 0, 1.0, rare_list.clone(), n),
                    reuse_clause(1, 1, 16_777_216.0, common_list, n),
                    reuse_clause(0, 2, 1.0, rare_list, n),
                ]
            }
            RepeatLayout::Lead => {
                let rare_list = compressed_freqs(&rare, 7.0);
                let common_list = compressed_freqs(&common, 16_777_216.0 * 5.0);
                vec![
                    reuse_clause(0, 0, 1.0, rare_list.clone(), n),
                    reuse_clause(0, 1, 1.0, rare_list, n),
                    reuse_clause(1, 2, 16_777_216.0, common_list, n),
                ]
            }
            RepeatLayout::Tail => {
                let rare_list = compressed_freqs(&rare, 16_777_216.0 * 7.0);
                let common_list = compressed_freqs(&common, 5.0);
                vec![
                    reuse_clause(1, 0, 16_777_216.0, rare_list, n),
                    reuse_clause(0, 1, 1.0, common_list.clone(), n),
                    reuse_clause(0, 2, 1.0, common_list, n),
                ]
            }
        }
    }
}

/// Classic, forced-narrow bulk, forced-wide bulk and gated bulk must replay
/// the same documents, score bits, term indexes and frequencies. Forced
/// narrow and forced wide must also decode the repeated token once.
#[rstest]
#[case::nonadjacent(RepeatLayout::Nonadjacent)]
#[case::repeated_lead(RepeatLayout::Lead)]
#[case::repeated_tail(RepeatLayout::Tail)]
fn repeated_and_replays_logical_scores_and_shares_postings(#[case] layout: RepeatLayout) {
    let num_docs = 512u32;
    let docs = varied_docs(num_docs as usize);
    let build = repeat_build(layout, num_docs);
    let params = FtsSearchParams::default().with_limit(Some(10));
    let scorer = || VariedBm25ShapeScorer;
    let classic = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::Off,
        WideOverride::Off,
    );
    assert!(!classic.rows.is_empty());
    assert!(!classic.bulk);
    for row in &classic.rows {
        assert_eq!(row.2.len(), 3, "classic must keep every logical term index");
        let repeated = row
            .2
            .iter()
            .filter(|(term_index, _)| match layout {
                RepeatLayout::Nonadjacent => *term_index == 0 || *term_index == 2,
                RepeatLayout::Lead => *term_index == 0 || *term_index == 1,
                RepeatLayout::Tail => *term_index == 1 || *term_index == 2,
            })
            .map(|(_, freq)| *freq)
            .collect::<Vec<_>>();
        assert_eq!(repeated.len(), 2);
        assert_eq!(repeated[0], repeated[1]);
    }

    let narrow = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Off,
    );
    assert!(narrow.bulk);
    assert_eq!(narrow.windows, 0, "forced narrow opened a wide window");
    assert_rows_match(&narrow, &classic, "forced narrow");
    assert_token_frequencies_shared(&narrow, 0, "forced narrow");

    let wide = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Always,
    );
    assert!(wide.bulk);
    assert!(wide.windows > 0, "forced wide stayed on the narrow path");
    assert_rows_match(&wide, &classic, "forced wide");
    assert_token_frequencies_shared(&wide, 0, "forced wide");

    let auto = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Auto,
    );
    assert!(auto.bulk);
    assert_rows_match(&auto, &classic, "auto");
}

/// `"a b a"` lists: both `a` clauses clone one compressed source. Even
/// documents carry `[1, 3]`; odd documents carry `[1, 4]`. `b` sits at 2.
fn aba_phrase_build(num_docs: u32) -> impl Fn() -> Vec<PostingIterator> {
    let token_a = (0..num_docs)
        .map(|doc| {
            let positions = if doc % 2 == 0 { vec![1, 3] } else { vec![1, 4] };
            (doc, positions)
        })
        .collect::<Vec<_>>();
    let token_b = (0..num_docs).map(|doc| (doc, vec![2])).collect::<Vec<_>>();
    let list_a = compressed_positions(&token_a, 4.0);
    let list_b = compressed_positions(&token_b, 2.8);
    move || {
        vec![
            reuse_clause(0, 0, 1.0, list_a.clone(), num_docs as usize),
            reuse_clause(1, 1, 0.7, list_b.clone(), num_docs as usize),
            reuse_clause(0, 2, 1.0, list_a.clone(), num_docs as usize),
        ]
    }
}

/// Phrase `"a b a"` keeps two logical copies of `a`. A document matches only
/// when the positions follow that order; sharing one cursor for both copies
/// would accept or reject the wrong rows.
#[test]
fn repeated_phrase_keeps_occurrence_positions() {
    let num_docs = 512u32;
    let docs = varied_docs(num_docs as usize);
    let build = aba_phrase_build(num_docs);
    let mut params = FtsSearchParams::default().with_limit(Some(10));
    params.phrase_slop = Some(0);
    let scorer = || VariedBm25ShapeScorer;
    let classic = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::Off,
        WideOverride::Off,
    );
    assert!(!classic.rows.is_empty());
    assert_ne!(
        classic.floor, 0,
        "phrase top-10 must publish a positive floor"
    );
    assert!(
        classic.rows.iter().all(|row| row.0 % 2 == 0),
        "exact phrase must reject the odd documents whose second `a` is late"
    );
    for row in &classic.rows {
        assert_eq!(row.2, vec![(0, 2), (1, 1), (2, 2)]);
    }

    let narrow = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Off,
    );
    assert!(narrow.bulk);
    assert_eq!(narrow.windows, 0);
    assert_rows_match(&narrow, &classic, "phrase forced narrow");
    assert_eq!(
        narrow.decodes.iter().filter(|(id, _)| *id == 0).count(),
        2,
        "phrase reuse must keep both logical `a` iterators"
    );

    let wide = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Always,
    );
    assert!(wide.bulk);
    assert!(
        wide.windows > 0,
        "phrase forced wide stayed on the narrow path"
    );
    assert_rows_match(&wide, &classic, "phrase forced wide");
    assert_eq!(
        wide.decodes.iter().filter(|(id, _)| *id == 0).count(),
        2,
        "phrase reuse must keep both logical `a` iterators"
    );

    let auto = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Auto,
    );
    assert!(auto.bulk);
    assert_rows_match(&auto, &classic, "phrase auto");
}

/// Same `"a b a"` lists as `repeated_phrase_keeps_occurrence_positions`.
/// Slop 1 accepts the odd documents whose second `a` sits at position 4.
#[test]
fn repeated_phrase_slop_one_reuses_aba_lists() {
    let num_docs = 512u32;
    let docs = varied_docs(num_docs as usize);
    let build = aba_phrase_build(num_docs);
    let mut params = FtsSearchParams::default().with_limit(Some(10));
    params.phrase_slop = Some(1);
    let scorer = || VariedBm25ShapeScorer;
    let classic = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::Off,
        WideOverride::Off,
    );
    assert_eq!(classic.rows.len(), 10);
    assert_ne!(classic.floor, 0);
    assert!(classic.rows.iter().any(|row| row.0 % 2 == 1));
    for row in &classic.rows {
        assert_eq!(row.2, vec![(0, 2), (1, 1), (2, 2)]);
    }

    let narrow = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Off,
    );
    assert_rows_match(&narrow, &classic, "phrase slop-1 narrow");

    let wide = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Always,
    );
    assert!(wide.windows > 0);
    assert_rows_match(&wide, &classic, "phrase slop-1 wide");
}

/// Repeated `a` is rarer than `b`, so both copies sort onto the lead.
/// Exact `"a a b"` needs adjacent `a` positions followed by `b`.
#[test]
fn repeated_phrase_lead_keeps_occurrence_positions() {
    let num_docs = 512u32;
    let docs = varied_docs(num_docs as usize);
    let token_a = (0..num_docs)
        .filter(|doc| doc % 8 == 0)
        .map(|doc| {
            let positions = if doc % 16 == 0 {
                vec![1, 2]
            } else {
                vec![1, 3]
            };
            (doc, positions)
        })
        .collect::<Vec<_>>();
    let token_b = (0..num_docs).map(|doc| (doc, vec![3])).collect::<Vec<_>>();
    let list_a = compressed_positions(&token_a, 4.0);
    let list_b = compressed_positions(&token_b, 2.8);
    let build = move || {
        vec![
            reuse_clause(0, 0, 1.0, list_a.clone(), num_docs as usize),
            reuse_clause(0, 1, 1.0, list_a.clone(), num_docs as usize),
            reuse_clause(1, 2, 0.7, list_b.clone(), num_docs as usize),
        ]
    };
    let mut params = FtsSearchParams::default().with_limit(Some(10));
    params.phrase_slop = Some(0);
    let scorer = || VariedBm25ShapeScorer;
    let classic = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::Off,
        WideOverride::Off,
    );
    assert!(!classic.rows.is_empty());
    assert_ne!(classic.floor, 0);
    assert!(
        classic.rows.iter().all(|row| row.0 % 16 == 0),
        "exact `a a b` must reject documents whose second `a` is not adjacent"
    );
    for row in &classic.rows {
        assert_eq!(row.2, vec![(0, 2), (1, 2), (2, 1)]);
    }

    let narrow = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Off,
    );
    assert_rows_match(&narrow, &classic, "phrase lead narrow");

    let wide = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Always,
    );
    assert!(wide.windows > 0);
    assert_rows_match(&wide, &classic, "phrase lead wide");
}

fn assert_forced_paths_match_classic<S: Scorer>(
    build: &impl Fn() -> Vec<PostingIterator>,
    docs: &DocSet,
    scorer: &impl Fn() -> S,
    params: &FtsSearchParams,
    label: &str,
) -> (ReuseRun, ReuseRun, ReuseRun, ReuseRun) {
    let classic = run_reuse_path(
        build,
        docs,
        scorer,
        params,
        BulkAndMode::Off,
        WideOverride::Off,
    );
    assert!(
        !classic.rows.is_empty(),
        "{label}: classic returned no rows"
    );
    let narrow = run_reuse_path(
        build,
        docs,
        scorer,
        params,
        BulkAndMode::On,
        WideOverride::Off,
    );
    assert!(narrow.bulk, "{label}: forced narrow did not use bulk");
    assert_eq!(
        narrow.windows, 0,
        "{label}: forced narrow opened a wide window"
    );
    assert_rows_match(&narrow, &classic, &format!("{label} forced narrow"));
    let wide = run_reuse_path(
        build,
        docs,
        scorer,
        params,
        BulkAndMode::On,
        WideOverride::Always,
    );
    assert!(wide.bulk, "{label}: forced wide did not use bulk");
    assert!(
        wide.windows > 0,
        "{label}: forced wide stayed on the narrow path"
    );
    assert_rows_match(&wide, &classic, &format!("{label} forced wide"));
    let auto = run_reuse_path(
        build,
        docs,
        scorer,
        params,
        BulkAndMode::On,
        WideOverride::Auto,
    );
    assert!(auto.bulk, "{label}: auto did not use bulk");
    assert_rows_match(&auto, &classic, &format!("{label} auto"));
    (classic, narrow, wide, auto)
}

/// Same token id, token text and weight, but two independently built payloads.
/// Sharing by token id alone would intersect a list with itself.
#[rstest]
fn same_token_distinct_payloads_do_not_share(
    #[values(crate::scalar::inverted::LEGACY_BLOCK_SIZE, MAX_POSTING_BLOCK_SIZE)] block_size: usize,
) {
    let num_docs = 512u32;
    let docs = varied_docs(num_docs as usize);
    let even = (0..num_docs)
        .filter(|doc| doc % 2 == 0)
        .map(|doc| (doc, 1 + doc % 5))
        .collect::<Vec<_>>();
    let thirds = (0..num_docs)
        .filter(|doc| doc % 3 == 0)
        .map(|doc| (doc, 1 + doc % 7))
        .collect::<Vec<_>>();
    let even_list = compressed_freqs_for_block(&even, 5.0, block_size);
    let thirds_list = compressed_freqs_for_block(&thirds, 5.0, block_size);
    let build = move || {
        vec![
            reuse_clause(0, 0, 1.0, even_list.clone(), num_docs as usize),
            reuse_clause(0, 1, 1.0, thirds_list.clone(), num_docs as usize),
        ]
    };
    let params = FtsSearchParams::default().with_limit(Some(10));
    let scorer = || VariedBm25ShapeScorer;
    let (_classic, narrow, wide, _) =
        assert_forced_paths_match_classic(&build, &docs, &scorer, &params, "distinct payload");
    assert_token_frequencies_unshared(&narrow, 0, "distinct payload narrow");
    assert_token_frequencies_unshared(&wide, 0, "distinct payload wide");
}

/// One physical list repeated across every logical clause. Scores and term
/// indexes still replay each occurrence, including after the heap fills.
#[rstest]
fn single_physical_source_repeats_replay_every_term_index(
    #[values(crate::scalar::inverted::LEGACY_BLOCK_SIZE, MAX_POSTING_BLOCK_SIZE)] block_size: usize,
) {
    let num_docs = 512u32;
    let docs = varied_docs(num_docs as usize);
    let postings = dense_docs(num_docs, 2);
    let list = compressed_freqs_for_block(&postings, 5.0, block_size);
    let build = move || {
        vec![
            reuse_clause(0, 0, 1.0, list.clone(), num_docs as usize),
            reuse_clause(0, 1, 1.0, list.clone(), num_docs as usize),
            reuse_clause(0, 2, 1.0, list.clone(), num_docs as usize),
        ]
    };
    let params = FtsSearchParams::default().with_limit(Some(10));
    let scorer = || VariedBm25ShapeScorer;
    let classic = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::Off,
        WideOverride::Off,
    );
    assert!(
        !classic.rows.is_empty(),
        "single source: classic returned no rows"
    );
    let narrow = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Off,
    );
    assert!(narrow.bulk, "single source: forced narrow did not use bulk");
    assert_eq!(
        narrow.windows, 0,
        "single source: forced narrow opened a wide window"
    );
    assert_rows_match(&narrow, &classic, "single source forced narrow");
    let wide = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Always,
    );
    assert!(wide.bulk, "single source: forced wide did not use bulk");
    assert_eq!(
        (wide.windows, wide.fit_windows),
        (0, 0),
        "one physical source has no follower even when wide is forced"
    );
    assert_rows_match(&wide, &classic, "single source forced wide");
    let auto = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Auto,
    );
    assert!(auto.bulk, "single source: auto did not use bulk");
    assert_rows_match(&auto, &classic, "single source auto");
    assert_ne!(classic.floor, 0, "top-10 must raise the floor from zero");
    for row in &classic.rows {
        assert_eq!(row.2.len(), 3);
        assert_eq!(row.2[0].1, row.2[1].1);
        assert_eq!(row.2[1].1, row.2[2].1);
    }
    assert_token_frequencies_shared(&narrow, 0, "single source narrow");
    assert_token_frequencies_shared(&wide, 0, "single source wide");
    assert_eq!(
        (auto.windows, auto.fit_windows),
        (0, 0),
        "one physical source has no follower to open the gate"
    );
}

/// The existing non-adjacent fixture fills top-10, so the search starts with
/// no floor and later prunes against a positive k-th score.
#[test]
fn repeated_and_matches_classic_after_the_floor_rises() {
    let num_docs = 512u32;
    let docs = varied_docs(num_docs as usize);
    let build = repeat_build(RepeatLayout::Nonadjacent, num_docs);
    let params = FtsSearchParams::default().with_limit(Some(10));
    let scorer = || VariedBm25ShapeScorer;
    let (classic, narrow, wide, _) =
        assert_forced_paths_match_classic(&build, &docs, &scorer, &params, "floor rise");
    assert_eq!(classic.rows.len(), 10);
    assert_ne!(classic.floor, 0);
    assert_token_frequencies_shared(&narrow, 0, "floor rise narrow");
    assert_token_frequencies_shared(&wide, 0, "floor rise wide");
}

/// Sparse repeated lead plus a dense follower is skewed enough for the
/// physical-count gate. Auto must open wide windows: repeats are not banned.
#[rstest]
fn skewed_repeated_and_auto_opens_wide_windows(
    #[values(crate::scalar::inverted::LEGACY_BLOCK_SIZE, MAX_POSTING_BLOCK_SIZE)] block_size: usize,
) {
    let num_docs = 16_384u32;
    let docs = varied_docs(num_docs as usize);
    let rare = sparse_docs(num_docs, 32, 1);
    let common = dense_docs(num_docs, 3);
    let rare_list = compressed_freqs_for_block(&rare, 7.0, block_size);
    let common_list = compressed_freqs_for_block(&common, 5.0, block_size);
    let build = move || {
        vec![
            reuse_clause(0, 0, 1.0, rare_list.clone(), num_docs as usize),
            reuse_clause(1, 1, 0.7, common_list.clone(), num_docs as usize),
            reuse_clause(0, 2, 1.0, rare_list.clone(), num_docs as usize),
        ]
    };
    let params = FtsSearchParams::default().with_limit(Some(10));
    let scorer = || VariedBm25ShapeScorer;
    let (_classic, narrow, wide, auto) =
        assert_forced_paths_match_classic(&build, &docs, &scorer, &params, "skewed auto");
    assert!(
        auto.windows > 0,
        "Auto must still open wide windows for a skewed repeated query: {auto:?}"
    );
    assert_token_frequencies_shared(&narrow, 0, "skewed auto narrow");
    assert_token_frequencies_shared(&wide, 0, "skewed auto wide");
    assert_token_frequencies_shared(&auto, 0, "skewed auto");
}

/// Balanced repeated clauses fail the cost gate, so Auto stays on narrow
/// windows even though Always can still force the wide path.
#[rstest]
fn balanced_repeated_and_auto_stays_narrow(
    #[values(crate::scalar::inverted::LEGACY_BLOCK_SIZE, MAX_POSTING_BLOCK_SIZE)] block_size: usize,
) {
    let num_docs = 512u32;
    let docs = varied_docs(num_docs as usize);
    let common_a = dense_docs(num_docs, 1);
    let common_b = dense_docs(num_docs, 4);
    let list_a = compressed_freqs_for_block(&common_a, 5.0, block_size);
    let list_b = compressed_freqs_for_block(&common_b, 4.0, block_size);
    let build = move || {
        vec![
            reuse_clause(0, 0, 1.0, list_a.clone(), num_docs as usize),
            reuse_clause(1, 1, 0.7, list_b.clone(), num_docs as usize),
            reuse_clause(0, 2, 1.0, list_a.clone(), num_docs as usize),
        ]
    };
    let params = FtsSearchParams::default().with_limit(Some(10));
    let scorer = || VariedBm25ShapeScorer;
    let (_classic, narrow, wide, auto) =
        assert_forced_paths_match_classic(&build, &docs, &scorer, &params, "balanced auto");
    assert_eq!(
        (auto.windows, auto.fit_windows),
        (0, 0),
        "balanced costs must keep Auto on the narrow path"
    );
    assert_token_frequencies_shared(&narrow, 0, "balanced auto narrow");
    assert_token_frequencies_shared(&wide, 0, "balanced auto wide");
}

/// Counts `doc_weight` only. `doc_norm` stays `None`, so bulk scoring cannot
/// bypass the counter through the norm cache. Impact and list bounds stay
/// the conservative BM25 ceilings.
struct CountingFixedBm25Scorer {
    scored: Arc<AtomicUsize>,
}

impl Scorer for CountingFixedBm25Scorer {
    fn query_weight(&self, _token: &str) -> f32 {
        1.0
    }

    fn doc_weight(&self, freq: u32, _doc_tokens: u32) -> f32 {
        self.scored.fetch_add(1, Ordering::Relaxed);
        bm25_doc_weight_with_norm(freq, 1.2)
    }

    fn doc_weight_upper_bound(&self) -> Option<f32> {
        Some(BM25_DOC_WEIGHT_UPPER_BOUND)
    }

    fn impact_doc_weight_upper_bound(&self, max_freq: u32, _min_doc_tokens: u32) -> f32 {
        bm25_impact_doc_weight_upper_bound(max_freq, 1.2)
    }
}

/// A repeated physical source collapses to one merge list. After the floor
/// rises, that `(1, true)` window must still drop low-frequency documents
/// before the first-score check: same data without sharing already does.
/// Each later block keeps one frequency-13 document so its bound stays
/// competitive; the 128-block max is the scorer's bound at that frequency.
#[rstest]
fn single_physical_source_restores_narrow_frequency_prune(
    #[values(crate::scalar::inverted::LEGACY_BLOCK_SIZE, MAX_POSTING_BLOCK_SIZE)] block_size: usize,
) {
    let num_docs = 512u32;
    let docs = varied_docs(num_docs as usize);
    let block = block_size as u32;
    let postings = (0..num_docs)
        .map(|doc| {
            let freq = if doc < 16 {
                12
            } else if doc >= block && doc % block == 0 {
                13
            } else {
                1
            };
            (doc, freq)
        })
        .collect::<Vec<_>>();
    let max_score = bm25_impact_doc_weight_upper_bound(13, 1.2);
    let shared_list = compressed_freqs_for_block(&postings, max_score, block_size);
    let shared = move || {
        vec![
            reuse_clause(0, 0, 1.0, shared_list.clone(), num_docs as usize),
            reuse_clause(0, 1, 1.0, shared_list.clone(), num_docs as usize),
            reuse_clause(0, 2, 1.0, shared_list.clone(), num_docs as usize),
        ]
    };
    let unshared = move || {
        (0..3)
            .map(|position| {
                reuse_clause(
                    0,
                    position,
                    1.0,
                    compressed_freqs_for_block(&postings, max_score, block_size),
                    num_docs as usize,
                )
            })
            .collect::<Vec<_>>()
    };
    let params = FtsSearchParams::default().with_limit(Some(10));
    let scored = Arc::new(AtomicUsize::new(0));
    let scorer = || CountingFixedBm25Scorer {
        scored: scored.clone(),
    };
    let classic = run_reuse_path(
        &shared,
        &docs,
        &scorer,
        &params,
        BulkAndMode::Off,
        WideOverride::Off,
    );
    scored.store(0, Ordering::Relaxed);
    let shared_narrow = run_reuse_path(
        &shared,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Off,
    );
    let shared_scored = scored.load(Ordering::Relaxed);
    scored.store(0, Ordering::Relaxed);
    let unshared_narrow = run_reuse_path(
        &unshared,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Off,
    );
    let unshared_scored = scored.load(Ordering::Relaxed);
    assert!(shared_narrow.bulk, "shared prune did not use bulk");
    assert!(unshared_narrow.bulk, "unshared prune did not use bulk");
    assert_rows_match(&shared_narrow, &classic, "shared prune");
    assert_rows_match(&unshared_narrow, &classic, "unshared prune");
    assert_token_frequencies_shared(&shared_narrow, 0, "shared prune");
    assert!(
        shared_scored <= unshared_scored,
        "shared (1, true) must prune before first-score: scored {shared_scored} vs unshared {unshared_scored}"
    );
}

/// No-floor forced wide window. The last independent physical follower may
/// decode frequencies on its first hit. A trailing duplicate of that follower
/// must keep the same frequencies after the window crosses follower blocks.
#[rstest]
fn no_floor_forced_wide_keeps_tail_duplicate_freqs_across_blocks(
    #[values(crate::scalar::inverted::LEGACY_BLOCK_SIZE, MAX_POSTING_BLOCK_SIZE)] block_size: usize,
) {
    let num_docs = 1_024u32;
    let docs = varied_docs(num_docs as usize);
    let lead = (0..num_docs)
        .step_by(32)
        .map(|doc| (doc, 1 + (doc / 32) % 3))
        .collect::<Vec<_>>();
    let mid = (0..num_docs)
        .step_by(2)
        .map(|doc| (doc, 1 + doc % 3))
        .collect::<Vec<_>>();
    let last = (0..num_docs)
        .filter(|&doc| doc != 32)
        .map(|doc| (doc, 2 + doc % 5))
        .collect::<Vec<_>>();
    let lead_list = compressed_freqs_for_block(&lead, 4.0, block_size);
    let mid_list = compressed_freqs_for_block(&mid, 5.0, block_size);
    let last_list = compressed_freqs_for_block(&last, 6.0, block_size);
    let build = move || {
        vec![
            reuse_clause(0, 0, 1.0, lead_list.clone(), num_docs as usize),
            reuse_clause(1, 1, 1.0, mid_list.clone(), num_docs as usize),
            reuse_clause(2, 2, 1.0, last_list.clone(), num_docs as usize),
            reuse_clause(2, 3, 1.0, last_list.clone(), num_docs as usize),
        ]
    };
    let params = FtsSearchParams::default().with_limit(Some(100));
    let scorer = || VariedBm25ShapeScorer;
    let classic = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::Off,
        WideOverride::Off,
    );
    let wide = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Always,
    );
    assert!(!classic.rows.is_empty());
    assert!(classic.rows.len() < 100);
    assert_eq!(
        classic.floor, 0,
        "limit above the match count must keep no floor"
    );
    assert!(wide.bulk, "forced wide did not use bulk");
    assert!(wide.windows > 0, "forced wide stayed on the narrow path");
    assert_rows_match(&wide, &classic, "no-floor tail duplicate");
    for row in &wide.rows {
        assert_eq!(
            row.2[2].1, row.2[3].1,
            "tail duplicate lost the last-follower frequency"
        );
        assert!(
            (2..=6).contains(&row.2[2].1),
            "last follower frequency looks like a packed index: {}",
            row.2[2].1
        );
        assert_ne!(row.0, 32);
    }
    assert_token_frequencies_shared(&wide, 2, "no-floor tail duplicate");
}

fn shared_position_codec(list: &PostingList) -> PositionStreamCodec {
    let PostingList::Compressed(list) = list else {
        panic!("phrase lists must be compressed");
    };
    let Some(CompressedPositionStorage::SharedStream(stream)) = &list.positions else {
        panic!("phrase lists must carry a shared position stream");
    };
    stream.codec()
}

/// `compressed_positions` must already be PackedDelta. Varint is a rewrite of
/// that stream, not an assumption about the original ABA fixture.
fn phrase_positions(
    docs: &[(u32, Vec<u32>)],
    max_score: f32,
    codec: PositionStreamCodec,
) -> PostingList {
    let mut list = compressed_positions(docs, max_score);
    assert_eq!(
        shared_position_codec(&list),
        PositionStreamCodec::PackedDelta,
        "builder helper must emit PackedDelta before any rewrite"
    );
    if codec == PositionStreamCodec::PackedDelta {
        return list;
    }
    let PostingList::Compressed(compressed) = &mut list else {
        unreachable!();
    };
    let freqs = docs
        .iter()
        .map(|(_, pos)| pos.len() as u32)
        .collect::<Vec<_>>();
    let mut bytes = Vec::new();
    let mut offsets = Vec::new();
    for (doc_chunk, freq_chunk) in docs
        .chunks(compressed.block_size)
        .zip(freqs.chunks(compressed.block_size))
    {
        offsets.push(bytes.len() as u32);
        let flat = doc_chunk
            .iter()
            .flat_map(|(_, pos)| pos.iter().copied())
            .collect::<Vec<_>>();
        encode_position_stream_block_into(&flat, freq_chunk, codec, &mut bytes).unwrap();
    }
    compressed.positions = Some(CompressedPositionStorage::SharedStream(
        SharedPositionStream::new(codec, offsets, bytes.into()),
    ));
    assert_eq!(shared_position_codec(&list), codec);
    list
}

fn narrow_phrase_reuse_build(
    repeated_lead: bool,
    codec: PositionStreamCodec,
    num_docs: u32,
) -> impl Fn() -> Vec<PostingIterator> {
    let (token_a, token_b) = if repeated_lead {
        let token_a = (0..num_docs)
            .filter(|doc| doc % 8 == 0)
            .map(|doc| {
                let positions = if doc % 16 == 0 {
                    vec![1, 2]
                } else {
                    vec![1, 3]
                };
                (doc, positions)
            })
            .collect::<Vec<_>>();
        let token_b = (0..num_docs).map(|doc| (doc, vec![3])).collect::<Vec<_>>();
        (token_a, token_b)
    } else {
        let token_a = (0..num_docs)
            .map(|doc| {
                let positions = if doc % 2 == 0 { vec![1, 3] } else { vec![1, 4] };
                (doc, positions)
            })
            .collect::<Vec<_>>();
        let token_b = (0..num_docs).map(|doc| (doc, vec![2])).collect::<Vec<_>>();
        (token_a, token_b)
    };
    let list_a = phrase_positions(&token_a, 4.0, codec);
    let list_b = phrase_positions(&token_b, 2.8, codec);
    move || {
        if repeated_lead {
            vec![
                reuse_clause(0, 0, 1.0, list_a.clone(), num_docs as usize),
                reuse_clause(0, 1, 1.0, list_a.clone(), num_docs as usize),
                reuse_clause(1, 2, 0.7, list_b.clone(), num_docs as usize),
            ]
        } else {
            vec![
                reuse_clause(0, 0, 1.0, list_a.clone(), num_docs as usize),
                reuse_clause(1, 1, 0.7, list_b.clone(), num_docs as usize),
                reuse_clause(0, 2, 1.0, list_a.clone(), num_docs as usize),
            ]
        }
    }
}

/// Narrow phrase reuse shares the representative PackedDelta offset and hint.
/// The duplicate leaf must not decode frequencies. Varint keeps the fallback.
#[rstest]
fn narrow_phrase_reuse_skips_duplicate_frequency_decode(
    #[values(false, true)] repeated_lead: bool,
    #[values(0u32, 1)] slop: u32,
    #[values(PositionStreamCodec::PackedDelta, PositionStreamCodec::VarintDocDelta)]
    codec: PositionStreamCodec,
) {
    let num_docs = 512u32;
    let docs = varied_docs(num_docs as usize);
    let build = narrow_phrase_reuse_build(repeated_lead, codec, num_docs);
    let mut params = FtsSearchParams::default().with_limit(Some(10));
    params.phrase_slop = Some(slop);
    let scorer = || VariedBm25ShapeScorer;
    let classic = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::Off,
        WideOverride::Off,
    );
    let narrow = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Off,
    );
    assert!(!classic.rows.is_empty());
    assert_ne!(classic.floor, 0, "top-10 must raise the floor");
    assert!(narrow.bulk, "narrow phrase did not use bulk");
    assert_eq!(narrow.windows, 0, "narrow phrase opened a wide window");
    assert_rows_match(&narrow, &classic, "narrow phrase reuse");
    if codec == PositionStreamCodec::PackedDelta {
        assert_token_frequencies_shared(&narrow, 0, "PackedDelta phrase");
        let counts = narrow
            .decodes
            .iter()
            .filter(|(id, _)| *id == 0)
            .map(|(_, decoded)| *decoded)
            .collect::<Vec<_>>();
        assert_eq!(counts.len(), 2);
        assert!(
            counts.contains(&0),
            "PackedDelta duplicate must leave frequency decode at zero: {counts:?}"
        );
    }
}

/// One unique sparse lead plus `num_clauses - 1` copies of one dense token.
fn repeated_clause_build(num_clauses: usize, num_docs: u32) -> impl Fn() -> Vec<PostingIterator> {
    let rare = sparse_docs(num_docs, 8, 1);
    let common = dense_docs(num_docs, 3);
    let rare_list = compressed_freqs(&rare, 7.0);
    let common_list = compressed_freqs(&common, 5.0);
    move || {
        let mut clauses = Vec::with_capacity(num_clauses);
        clauses.push(reuse_clause(
            0,
            0,
            1.0,
            rare_list.clone(),
            num_docs as usize,
        ));
        for position in 1..num_clauses {
            clauses.push(reuse_clause(
                1,
                position as u32,
                0.7,
                common_list.clone(),
                num_docs as usize,
            ));
        }
        clauses
    }
}

/// 16 clauses still share and may open a wide window; 17 clauses stay
/// unshared and narrow. Both match classic rows.
#[rstest]
#[case::sixteen(16, true)]
#[case::seventeen(17, false)]
fn shared_and_budget_boundary_matches_classic(#[case] num_clauses: usize, #[case] admitted: bool) {
    let docs = varied_docs(512);
    let build = repeated_clause_build(num_clauses, 512);
    let params = FtsSearchParams::default().with_limit(Some(10));
    let scorer = || VariedBm25ShapeScorer;
    let classic = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::Off,
        WideOverride::Off,
    );
    let always = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Always,
    );
    assert!(!classic.rows.is_empty() && always.bulk);
    assert_rows_match(&always, &classic, "budget always");
    if admitted {
        assert_token_frequencies_shared(&always, 1, "16-clause");
        assert!(
            always.windows > 0,
            "16 clauses must still admit wide windows"
        );
    } else {
        assert_token_frequencies_unshared(&always, 1, "17-clause");
        assert_eq!(always.windows, 0, "17 clauses must stay narrow");
    }
}

/// A memory or candidate-memory reservation keeps the original unshared
/// narrow windows. The same query without a budget still shares postings.
#[rstest]
#[case::memory(ReuseBudget::Memory)]
#[case::candidates(ReuseBudget::Candidates)]
fn memory_budget_keeps_unshared_narrow_windows(#[case] budget: ReuseBudget) {
    let docs = varied_docs(512);
    let build = repeat_build(RepeatLayout::Nonadjacent, 512);
    let params = FtsSearchParams::default().with_limit(Some(10));
    let scorer = || VariedBm25ShapeScorer;
    let classic = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::Off,
        WideOverride::Off,
    );
    let unbounded = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Always,
    );
    let budgeted = run_reuse_path_budgeted(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Always,
        budget,
    );
    assert_rows_match(&unbounded, &classic, "unbounded");
    assert_rows_match(&budgeted, &classic, "budgeted");
    assert_token_frequencies_shared(&unbounded, 0, "unbounded");
    assert!(
        unbounded.windows > 0,
        "default queries must still admit wide windows"
    );
    assert_token_frequencies_unshared(&budgeted, 0, "budgeted");
    assert_eq!(budgeted.windows, 0, "memory budgets must stay narrow");
}

/// Search-after pagination keeps the original unshared narrow windows.
#[test]
fn search_after_keeps_unshared_narrow_windows() {
    let docs = varied_docs(512);
    let build = repeat_build(RepeatLayout::Nonadjacent, 512);
    let params = FtsSearchParams::default().with_limit(Some(10));
    let scorer = || VariedBm25ShapeScorer;
    let unbounded = run_reuse_path(
        &build,
        &docs,
        &scorer,
        &params,
        BulkAndMode::On,
        WideOverride::Always,
    );
    let resolver = |key: u64| Ok(Some(key));
    let run = |mode: BulkAndMode, wide: WideOverride| {
        let floor = Arc::new(AtomicU32::new(0.0_f32.to_bits()));
        let mut wand = Wand::new(Operator::And, build().into_iter(), &docs, scorer())
            .with_bulk_and_mode(mode)
            .with_bulk_and_wide(wide)
            .with_shared_threshold(floor.clone())
            .with_search_after(SearchAfterConfig {
                after: None,
                resolve_row_addr: &resolver,
                boost: 1.0,
            });
        let mut rows = wand
            .search(&params, &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|hit| {
                let mut freqs = hit.freqs.into_vec();
                freqs.sort_unstable();
                (hit.document, hit.doc_length, freqs, hit.score.to_bits())
            })
            .collect::<Vec<_>>();
        rows.sort_unstable();
        ReuseRun {
            rows,
            floor: floor.load(Ordering::Relaxed),
            windows: wand.and_window_stats.wide_windows,
            fit_windows: wand.and_window_stats.wide_fit_windows,
            bulk: wand.bulk_and_searches > 0,
            decodes: wand
                .lead
                .iter()
                .map(|posting| (posting.token_id, posting.frequency_blocks_decoded()))
                .collect(),
        }
    };
    let classic = run(BulkAndMode::Off, WideOverride::Off);
    let always = run(BulkAndMode::On, WideOverride::Always);
    assert_rows_match(&always, &classic, "search-after");
    assert_token_frequencies_shared(&unbounded, 0, "ordinary");
    assert!(unbounded.windows > 0);
    assert_token_frequencies_unshared(&always, 0, "search-after");
    assert_eq!(always.windows, 0, "search-after must stay narrow");
}
