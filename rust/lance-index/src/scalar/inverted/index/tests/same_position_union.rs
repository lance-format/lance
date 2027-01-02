// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::atomic::AtomicUsize;

use datafusion_common::DataFusionError;
use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool, PeakRecordingPool};

use super::*;
use crate::scalar::inverted::compound::compound_search;
use crate::scalar::inverted::index::partition::PostingLoadOptions;
use crate::scalar::inverted::query::{BooleanQuery, FtsQuery, MatchQuery, Occur};
use crate::scalar::inverted::wand::{MemberSplit, PostingIterator};
use crate::scalar::inverted::{FtsSearchMemory, PhraseTextMatcher};

/// Identifier surfaces whose analyzed forms share or almost share tokens. With
/// the default `lower_case`, `hashmap` and `datatype` index the originals of
/// `HashMap` and `DataType` without their first subwords, `neW_dataset` splits
/// as `ne`, `w`, `dataset`, and an all-caps constant is not split, so a group's
/// documents are not its first subword's.
const SAME_POSITION_SURFACES: &[&str] = &[
    "getUserName",
    "get_user_name",
    "getusername",
    "GETUSERNAME",
    "get",
    "user",
    "name",
    "new_dataset",
    "newDataset",
    "neW_dataset",
    "new",
    "dataset",
    "DataSet",
    "data",
    "date",
    "set",
    "HashMap",
    "hashmap",
    "hash",
    "map",
    "DataType",
    "datatype",
    "type",
    "assert_eq",
    "assert",
    "eq",
    "fn",
    "let",
    "self",
    "foo",
    "bar",
];

/// Query texts analyzed like the documents, and raw fuzzy tokens whose
/// expansions put several alternatives at one position: at edit distance 1,
/// `datx` reaches `data` and `date`, and `set` reaches `set`, `get` and `let`.
const SAME_POSITION_QUERIES: &[&str] = &[
    "getUserName",
    "new_dataset",
    "DataSet",
    "HashMap",
    "DataType",
    "assert_eq",
    "user getUserName",
    "getUserName new_dataset",
    "HashMap map",
    "data DataType",
];
const SAME_POSITION_FUZZY_QUERIES: &[&[&str]] =
    &[&["datx", "type"], &["dataset", "hasp"], &["set", "user"]];

/// Corpus seeds of the same-position sweeps.
const SAME_POSITION_SEEDS: std::ops::Range<u64> = 0..4;

/// SplitMix64, so every corpus is reproducible from its seed alone.
fn split_mix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn generate_same_position_corpus(seed: u64) -> Vec<String> {
    let mut state = seed;
    let num_docs = 1 + split_mix64(&mut state) as usize % (3 * BLOCK_SIZE);
    // A skewed choice makes some alternatives common and others rare, so
    // block bounds differ between members.
    let num_surfaces = 4 + split_mix64(&mut state) as usize % (SAME_POSITION_SURFACES.len() - 4);
    (0..num_docs)
        .map(|_| {
            // Some documents are empty and some hold only words no query
            // reaches; a group must return neither.
            let num_words = split_mix64(&mut state) as usize % 13;
            let is_off_query = split_mix64(&mut state).is_multiple_of(8);
            (0..num_words)
                .map(|_| {
                    let draw = split_mix64(&mut state) as usize;
                    if is_off_query {
                        return ["foo", "bar"][draw % 2];
                    }
                    let surface = draw % num_surfaces;
                    let surface = if draw.is_multiple_of(3) {
                        surface / 2
                    } else {
                        surface
                    };
                    SAME_POSITION_SURFACES[surface]
                })
                .collect::<Vec<_>>()
                // Odd seeds join words as call sites do, so both kinds of
                // separator reach the analyzer.
                .join(if seed.is_multiple_of(2) { " " } else { "(" })
        })
        .collect()
}

/// Analyze `docs` with `params` and write them as `num_partitions` partitions,
/// row `i` going to partition `i % num_partitions`.
async fn write_analyzed_partitions(
    store: &Arc<LanceIndexStore>,
    params: &InvertedIndexParams,
    docs: &[String],
    num_partitions: u64,
) {
    let mut tokenizer = params.build().unwrap();
    for partition_id in 0..num_partitions {
        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            partition_id,
            true,
            TokenSetFormat::default(),
            params.resolved_format_version(),
            params.posting_block_size(),
        );
        for (row_id, text) in docs
            .iter()
            .enumerate()
            .filter(|(row_id, _)| *row_id as u64 % num_partitions == partition_id)
        {
            let mut positions = Vec::<(String, u32)>::new();
            tokenizer.for_each_doc_token(text, &mut |token| {
                positions.push((token.text.clone(), token.position as u32));
                true
            });
            // The index builder leaves out documents without a token.
            if positions.is_empty() {
                continue;
            }
            // Alternatives at one position count once, as the code analyzer's
            // overlap discount does.
            let num_positions = positions
                .iter()
                .map(|(_, position)| *position)
                .collect::<std::collections::BTreeSet<_>>()
                .len() as u32;
            let doc_id = builder.docs.append(row_id as u64, num_positions);
            let mut positions_by_token =
                std::collections::BTreeMap::<String, smallvec::SmallVec<[u32; 2]>>::new();
            for (token, position) in positions {
                positions_by_token.entry(token).or_default().push(position);
            }
            for (token, positions) in positions_by_token {
                let token_id = builder.tokens.get_or_add(&token) as usize;
                if token_id == builder.posting_lists.len() {
                    builder
                        .posting_lists
                        .push(PostingListBuilder::new_with_block_size(
                            true,
                            params.posting_block_size(),
                        ));
                }
                builder.posting_lists[token_id].add(doc_id, PositionRecorder::Position(positions));
            }
        }
        builder.write(store.as_ref()).await.unwrap();
    }
    write_test_metadata(store, (0..num_partitions).collect(), params.clone()).await;
}

type RankedHits = Vec<(u64, u32)>;

async fn search_hits(
    index: &InvertedIndex,
    tokens: Arc<Tokens>,
    params: Arc<FtsSearchParams>,
) -> RankedHits {
    let (row_ids, scores) = index
        .bm25_search(
            tokens,
            params,
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    row_ids
        .into_iter()
        .zip(scores.into_iter().map(f32::to_bits))
        .collect()
}

fn ranked(mut hits: RankedHits) -> RankedHits {
    hits.sort_unstable_by(|lhs, rhs| {
        f32::from_bits(rhs.1)
            .total_cmp(&f32::from_bits(lhs.1))
            .then(lhs.0.cmp(&rhs.0))
    });
    hits
}

/// The same index with each same-position group it loads counting in `probe`
/// the seeks that find the group split.
fn with_member_split_probe(index: &InvertedIndex, probe: &Arc<AtomicUsize>) -> Arc<InvertedIndex> {
    let mut probed = index.clone();
    probed.partitions = Arc::new(
        index
            .partitions
            .iter()
            .map(|partition| {
                Arc::new(InvertedPartition {
                    member_split_probe: Some(probe.clone()),
                    ..partition.as_ref().clone()
                })
            })
            .collect(),
    );
    Arc::new(probed)
}

/// Index `generate_same_position_corpus(seed)` as code with identifiers split
/// and their originals kept, in `num_partitions` partitions of postings in
/// blocks of `block_size`. The index holds its posting cache weakly, so the
/// returned cache must outlive the searches.
async fn same_position_index(
    seed: u64,
    num_partitions: u64,
    block_size: usize,
) -> (Arc<InvertedIndex>, InvertedIndexParams, LanceCache) {
    let docs = generate_same_position_corpus(seed);
    let params = InvertedIndexParams::code()
        .split_identifiers(true)
        .preserve_original(true)
        .with_position(true)
        .block_size(block_size)
        .unwrap();
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        "index".into(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_analyzed_partitions(&store, &params, &docs, num_partitions).await;
    // Every search reads its postings through this cache; without one, each of
    // the sweep's searches would decode them from the store again.
    let cache = LanceCache::with_capacity(1 << 24);
    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    (index, params, cache)
}

/// Compare the lazily iterated same-position group with the eager union on
/// one generated corpus, for every query and limit, and check that pruned
/// top-k results are the exhaustive ones. Returns the number of rows the
/// unlimited searches found.
async fn assert_same_position_union_matches_eager(
    seed: u64,
    num_partitions: u64,
    block_size: usize,
    phrase_slop: Option<u32>,
) -> usize {
    let (lazy, params, _cache) = same_position_index(seed, num_partitions, block_size).await;
    let eager = with_eager_same_position_union(&lazy);

    let mut tokenizer = params.build().unwrap();
    let mut queries = Vec::new();
    for text in SAME_POSITION_QUERIES {
        let tokens = try_collect_query_tokens(text, &mut tokenizer).unwrap();
        queries.push((text.to_string(), Arc::new(tokens), 0));
    }
    if phrase_slop.is_none() {
        for tokens in SAME_POSITION_FUZZY_QUERIES {
            queries.push((
                tokens.join(" "),
                Arc::new(Tokens::new(
                    tokens.iter().map(|token| token.to_string()).collect(),
                    DocType::Text,
                )),
                1,
            ));
        }
    }

    let mut num_hits = 0;
    for (text, tokens, fuzziness) in queries {
        let mut exhaustive = None;
        for limit in [None, Some(100), Some(10), Some(1)] {
            let mut search_params = FtsSearchParams::new()
                .with_limit(limit)
                .with_fuzziness(Some(fuzziness));
            search_params.phrase_slop = phrase_slop;
            let search_params = Arc::new(search_params);
            let lazy_hits = search_hits(&lazy, tokens.clone(), search_params.clone()).await;
            let eager_hits = search_hits(&eager, tokens.clone(), search_params).await;
            assert_eq!(
                lazy_hits, eager_hits,
                "seed {seed}, {num_partitions} partitions, block size {block_size}, phrase \
                 slop {phrase_slop:?}, query {text:?}, limit {limit:?}: the lazy group must \
                 return the eager union's rows, order and score bits"
            );
            let lazy_hits = ranked(lazy_hits);
            let Some(limit) = limit else {
                num_hits += lazy_hits.len();
                exhaustive = Some(lazy_hits);
                continue;
            };
            let exhaustive = exhaustive.as_ref().unwrap();
            let expected_len = limit.min(exhaustive.len());
            assert_eq!(lazy_hits.len(), expected_len);
            // Rows tied with the k-th score may be cut either way; every
            // score and every row above the cut must be the exhaustive ones.
            assert_eq!(
                lazy_hits.iter().map(|hit| hit.1).collect::<Vec<_>>(),
                exhaustive[..expected_len]
                    .iter()
                    .map(|hit| hit.1)
                    .collect::<Vec<_>>(),
                "seed {seed}, query {text:?}, limit {limit}: pruned top-k scores"
            );
            if let Some(cut) = lazy_hits.last() {
                let cut = f32::from_bits(cut.1);
                let above_cut = |hits: &[(u64, u32)]| {
                    hits.iter()
                        .filter(|hit| f32::from_bits(hit.1) > cut)
                        .copied()
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    above_cut(&lazy_hits),
                    above_cut(&exhaustive[..expected_len]),
                    "seed {seed}, query {text:?}, limit {limit}: pruned top-k rows"
                );
            }
        }
    }
    num_hits
}

#[rstest::rstest]
#[case::one_partition_block_128(1, 128)]
#[case::three_partitions_block_128(3, 128)]
#[case::one_partition_block_256(1, 256)]
#[case::two_partitions_block_256(2, 256)]
#[tokio::test]
async fn test_and_same_position_union_matches_eager_union(
    #[case] num_partitions: u64,
    #[case] block_size: usize,
) {
    let mut num_hits = 0;
    for seed in SAME_POSITION_SEEDS {
        num_hits +=
            assert_same_position_union_matches_eager(seed, num_partitions, block_size, None).await;
    }
    assert!(num_hits > 0);
}

#[rstest::rstest]
#[case::one_partition_block_128(1, 128)]
#[case::three_partitions_block_128(3, 128)]
#[case::one_partition_block_256(1, 256)]
#[case::two_partitions_block_256(2, 256)]
#[tokio::test]
async fn test_phrase_same_position_union_matches_eager_union(
    #[case] num_partitions: u64,
    #[case] block_size: usize,
    #[values(0, 2)] phrase_slop: u32,
) {
    let mut num_hits = 0;
    for seed in SAME_POSITION_SEEDS {
        num_hits += assert_same_position_union_matches_eager(
            seed,
            num_partitions,
            block_size,
            Some(phrase_slop),
        )
        .await;
    }
    assert!(num_hits > 0);
}

/// The rows and score bits of a compound `query` over `index` at `limit`.
async fn compound_hits(
    index: &Arc<InvertedIndex>,
    query: &FtsQuery,
    limit: Option<usize>,
) -> RankedHits {
    let (row_ids, scores) = compound_search(
        std::slice::from_ref(index),
        query,
        &FtsSearchParams::new().with_limit(limit),
        Arc::new(NoFilter),
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap();
    row_ids
        .into_iter()
        .zip(scores.into_iter().map(f32::to_bits))
        .collect()
}

/// Under a boolean query with MUST_NOT, the collector's floor reaches the AND
/// leaf, whose group splits once the floor is positive, and the collector
/// seeks the leaf with the split in force: rows, order and score bits must be
/// the eager union's.
#[rstest::rstest]
#[case::one_partition(1)]
#[case::two_partitions(2)]
#[tokio::test]
async fn test_member_split_matches_eager_union_under_a_boolean_query(#[case] num_partitions: u64) {
    let (index, _, _cache) = same_position_index(2, num_partitions, 128).await;
    let probe = Arc::new(AtomicUsize::new(0));
    let split = with_member_split_probe(&index, &probe);
    let eager = with_eager_same_position_union(&index);
    for text in SAME_POSITION_QUERIES {
        let leaf = FtsQuery::Match(MatchQuery::new(text.to_string()).with_operator(Operator::And));
        let excluded = FtsQuery::Match(MatchQuery::new("self".to_owned()));
        let query = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, leaf),
            (Occur::MustNot, excluded),
        ]));
        for limit in [Some(10), Some(1)] {
            let split_hits = compound_hits(&split, &query, limit).await;
            let eager_hits = compound_hits(&eager, &query, limit).await;
            assert_eq!(split_hits, eager_hits, "query {query}, limit {limit:?}");
        }
    }
    assert!(probe.load(Ordering::Relaxed) > 0, "no split seek");
}

/// Legacy plain posting lists still merge a position's alternatives up front,
/// and the rescore reads that union's member frequencies too. On the released
/// 0.27.0 index, `hulpy` reaches `happy` and `puppy` at edit distance 2, and
/// every document holds `frodo` and one of them, so AND and OR (which scores
/// the expansions as separate terms) must rank the same rows with the same
/// scores.
#[tokio::test]
async fn test_legacy_plain_and_group_scores_match_or_expansions() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../test_data/0.27.0/legacy_fts_index/_indices/14e07e1c-324a-4bae-bc3a-753ed66d41fc",
    );
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        lance_io::storage::Path::from_filesystem_path(&fixture).unwrap(),
        Arc::new(LanceCache::no_cache()),
    ));
    let cache = LanceCache::with_capacity(4096);
    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    assert!(index.is_legacy());

    let mut results = Vec::new();
    for operator in [Operator::Or, Operator::And] {
        let tokens = Arc::new(Tokens::new(
            vec!["hulpy".to_owned(), "frodo".to_owned()],
            DocType::Text,
        ));
        let params = Arc::new(
            FtsSearchParams::new()
                .with_limit(Some(10))
                .with_fuzziness(Some(2)),
        );
        let (row_ids, scores) = index
            .bm25_search(
                tokens,
                params,
                operator,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        results.push(row_ids.into_iter().zip(scores).collect::<Vec<_>>());
    }
    let (or_hits, and_hits) = (&results[0], &results[1]);
    assert_eq!(and_hits.len(), 3);
    assert_eq!(
        or_hits.iter().map(|hit| hit.0).collect::<Vec<_>>(),
        and_hits.iter().map(|hit| hit.0).collect::<Vec<_>>()
    );
    // OR adds the expansions one by one, AND sums the group first, so the
    // scores may differ in the last bits only.
    for ((_, or_score), (_, and_score)) in or_hits.iter().zip(and_hits) {
        assert!(
            (or_score - and_score).abs() <= and_score.abs() * 1e-5,
            "OR {or_score} and AND {and_score} must sum the same matched expansions"
        );
    }
}

/// A compressed same-position group keeps the slice of its member iterators
/// and the state of their split for as long as the group lives, and its
/// members' query weights until the rescore. All grow with the number of
/// alternatives, so a finite pool must be charged for them while they live,
/// and a pool one byte below the peak must refuse the query with an error.
#[rstest::rstest]
#[case::and(None)]
#[case::phrase(Some(0))]
#[tokio::test]
async fn test_compressed_same_position_group_reserves_members_and_weights(
    #[case] phrase_slop: Option<u32>,
) {
    const NUM_ALTERNATIVES: usize = 8;
    let alternatives = (b'b'..)
        .take(NUM_ALTERNATIVES)
        .map(|c| format!("{}aaa", char::from(c)))
        .collect::<Vec<_>>();
    let docs = (0..4 * NUM_ALTERNATIVES)
        .map(|doc| format!("{} beta", alternatives[doc % NUM_ALTERNATIVES]))
        .collect::<Vec<_>>();
    let params = InvertedIndexParams::code().with_position(true);
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        "index".into(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_analyzed_partitions(&store, &params, &docs, 1).await;
    let cache = LanceCache::with_capacity(1 << 24);
    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    let partition = &index.partitions[0];
    // Every alternative sits at query position 0 and `beta` at position 1.
    let tokens = Tokens::with_positions(
        alternatives
            .iter()
            .cloned()
            .chain(std::iter::once("beta".to_owned()))
            .collect(),
        [0; NUM_ALTERNATIVES].into_iter().chain([1]).collect(),
        DocType::Text,
    );
    let mut search_params = FtsSearchParams::new();
    search_params.phrase_slop = phrase_slop;
    let scorer = MemBM25Scorer::new(
        2 * docs.len() as u64,
        docs.len(),
        alternatives
            .iter()
            .map(|token| (token.clone(), docs.len() / NUM_ALTERNATIVES))
            .chain(std::iter::once(("beta".to_owned(), docs.len())))
            .collect(),
    );
    let load = async |pool: &Arc<dyn MemoryPool>| {
        let memory = FtsSearchMemory::for_pool(pool).unwrap();
        partition
            .fetch_posting_lists(
                &tokens,
                &search_params,
                Operator::And,
                &NoOpMetricsCollector,
                PostingLoadOptions::read_ahead(),
                None,
                None,
            )
            .await
            .unwrap()
            .unwrap()
            .into_loaded(&tokens, &scorer, Some(&memory))
    };

    let recording = Arc::new(PeakRecordingPool::new(Arc::new(GreedyMemoryPool::new(
        1 << 20,
    ))));
    let pool: Arc<dyn MemoryPool> = recording.clone();
    let LoadedPostings {
        postings,
        postings_memory,
        grouped_expansions,
        ..
    } = load(&pool).await.unwrap();
    assert_eq!(postings.len(), 2);
    assert_eq!(grouped_expansions.len(), 1);
    assert_eq!(grouped_expansions[0].query_weights.len(), NUM_ALTERNATIVES);
    // Each member and `beta` hold their block buffers and token, the group
    // its token, the slice of its members and the boxed state of their split
    // (three lists of member indices, one entry per member each), the outer
    // `Vec<PostingIterator>` backing, and the rescore an `Arc<[f32]>` of the
    // members' query weights.
    let block_bytes = 2 * params.posting_block_size() * size_of::<u32>();
    let token_bytes = (NUM_ALTERNATIVES + 1) * "baaa".len() + "beta".len();
    let split_bytes = size_of::<MemberSplit>()
        + NUM_ALTERNATIVES * (2 * size_of::<usize>() + size_of::<(f32, usize)>());
    let weight_bytes = 2 * size_of::<usize>() + NUM_ALTERNATIVES * size_of::<f32>();
    let outer_postings_bytes = postings.capacity() * size_of::<PostingIterator>();
    assert_eq!(
        pool.reserved(),
        (NUM_ALTERNATIVES + 1) * block_bytes
            + token_bytes
            + NUM_ALTERNATIVES * size_of::<PostingIterator>()
            + outer_postings_bytes
            + split_bytes
            + weight_bytes
    );
    drop(postings);
    drop(postings_memory);
    assert_eq!(pool.reserved(), weight_bytes);
    drop(grouped_expansions);
    assert_eq!(pool.reserved(), 0);

    let peak = recording.peak_reserved();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(peak));
    assert_eq!(load(&pool).await.unwrap().postings.len(), 2);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(peak - 1));
    let error = load(&pool).await.unwrap_err();
    assert!(
        matches!(&error, Error::External { source }
            if matches!(source.downcast_ref::<DataFusionError>(),
                Some(DataFusionError::ResourcesExhausted(message)) if message.contains("FTS search"))),
        "{error:?}"
    );
}

/// 49 alternatives of `aaaa` at edit distance 1, each on 256 documents, AND
/// `beta`. Every hit holds one alternative, so its candidate records a single
/// pair for the group whatever the number of alternatives, and the unlimited
/// search returns every hit, with the scores of an unaccounted search, within
/// a 4 MiB pool.
#[tokio::test]
async fn test_unlimited_and_over_many_alternatives_fits_a_small_pool() {
    let alternatives = (b'b'..=b'z')
        .map(|c| format!("{}aaa", char::from(c)))
        .chain((b'b'..=b'y').map(|c| format!("a{}aa", char::from(c))))
        .collect::<Vec<_>>();
    assert_eq!(alternatives.len(), 49);
    let docs = (0..alternatives.len() * 256)
        .map(|doc| format!("{} beta", alternatives[doc % alternatives.len()]))
        .collect::<Vec<_>>();
    let params = InvertedIndexParams::code().with_position(true);
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        "index".into(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_analyzed_partitions(&store, &params, &docs, 1).await;
    let cache = LanceCache::with_capacity(1 << 24);
    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    let tokens = Arc::new(Tokens::new(
        vec!["aaaa".to_owned(), "beta".to_owned()],
        DocType::Text,
    ));
    let search_params = Arc::new(
        FtsSearchParams::new()
            .with_limit(None)
            .with_fuzziness(Some(1)),
    );
    let search = async |memory: Option<Arc<FtsSearchMemory>>| {
        index
            .bm25_search_documents_with_memory(
                tokens.clone(),
                search_params.clone(),
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                None,
                memory,
            )
            .await
            .unwrap()
            .iter()
            .map(|hit| (hit.row_id, hit.score.0.to_bits()))
            .collect::<Vec<_>>()
    };

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
    let hits = search(FtsSearchMemory::for_pool(&pool)).await;
    assert_eq!(hits.len(), docs.len());
    assert_eq!(hits, search(None).await);
    assert_eq!(pool.reserved(), 0);
}

/// Prose rows for the text matcher: stemming, stop-word gaps, case, and the
/// sloppy alignments the positional check skips (`alpha` at 1, `beta` at 4,
/// `gamma` at 7 is within slop 2 of each pair but not found by it).
const PHRASE_TEXT_DOCS: &[&str] = &[
    "zeta alpha beta zeta beta zeta zeta gamma",
    "alpha beta gamma",
    "alpha zeta beta zeta gamma",
    "alpha zeta zeta zeta beta gamma",
    "gamma beta alpha",
    "The Machine Learning algorithms are running",
    "a machine learned the algorithm",
    "University of California, Berkeley",
    "the university in california",
    "",
];
const PHRASE_TEXT_QUERIES: &[&str] = &[
    "alpha beta gamma",
    "beta alpha",
    "machine learning algorithm",
    "university of california",
    "berkeley",
];

/// Check that [`PhraseTextMatcher`] on the documents' text, with the index's
/// own tokenizer, accepts exactly the rows the positional phrase search returns.
async fn assert_text_matcher_agrees_with_positions(
    index: &InvertedIndex,
    params: &InvertedIndexParams,
    docs: &[String],
    queries: &[&str],
    phrase_slop: u32,
) -> usize {
    let mut tokenizer = params.build().unwrap();
    let mut num_hits = 0;
    for text in queries {
        let tokens = try_collect_query_tokens(text, &mut tokenizer).unwrap();
        let matcher = PhraseTextMatcher::new(&tokens, phrase_slop);
        let search_params = FtsSearchParams::new().with_phrase_slop(Some(phrase_slop));
        let mut expected = search_hits(index, Arc::new(tokens), Arc::new(search_params))
            .await
            .into_iter()
            .map(|(row_id, _)| row_id)
            .collect::<Vec<_>>();
        expected.sort_unstable();
        let matched = docs
            .iter()
            .enumerate()
            .filter(|(_, doc)| matcher.matches(tokenizer.as_mut(), doc).unwrap())
            .map(|(row_id, _)| row_id as u64)
            .collect::<Vec<_>>();
        assert_eq!(
            matched, expected,
            "phrase slop {phrase_slop}, query {text:?}: the text matcher must accept the \
             positional index's rows"
        );
        num_hits += expected.len();
    }
    num_hits
}

#[rstest::rstest]
#[tokio::test]
async fn test_phrase_text_matcher_agrees_with_positions_on_code(#[values(0, 2)] phrase_slop: u32) {
    let mut num_hits = 0;
    for seed in SAME_POSITION_SEEDS {
        let docs = generate_same_position_corpus(seed);
        let (index, params, _cache) = same_position_index(seed, 2, 128).await;
        num_hits += assert_text_matcher_agrees_with_positions(
            &index,
            &params,
            &docs,
            SAME_POSITION_QUERIES,
            phrase_slop,
        )
        .await;
    }
    assert!(num_hits > 0);
}

#[rstest::rstest]
#[tokio::test]
async fn test_phrase_text_matcher_agrees_with_positions_on_prose(
    #[values(0, 1, 2, 3)] phrase_slop: u32,
) {
    let docs = PHRASE_TEXT_DOCS
        .iter()
        .map(|doc| doc.to_string())
        .collect::<Vec<_>>();
    let params = InvertedIndexParams::default().with_position(true);
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        "index".into(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_analyzed_partitions(&store, &params, &docs, 1).await;
    let index = InvertedIndex::load(store, None, &LanceCache::no_cache())
        .await
        .unwrap();
    let num_hits = assert_text_matcher_agrees_with_positions(
        &index,
        &params,
        &docs,
        PHRASE_TEXT_QUERIES,
        phrase_slop,
    )
    .await;
    assert!(num_hits > 0);
}
