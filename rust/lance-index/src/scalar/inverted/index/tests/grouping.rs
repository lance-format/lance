// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use lance_core::cache::{CacheCodecImpl, CacheEntryReader, CacheEntryWriter};

#[rstest::rstest]
#[case::default(
    None,
    None,
    Some(PostingGroupPolicy::Bytes {
        max_bytes: DEFAULT_POSTING_GROUP_BYTES,
        adaptive_source_cap: Some(DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES),
    })
)]
#[case::explicit_default_bytes(
    Some("32768"),
    None,
    Some(PostingGroupPolicy::Bytes {
        max_bytes: 32768,
        adaptive_source_cap: None,
    })
)]
#[case::bytes(
    Some("8192"),
    None,
    Some(PostingGroupPolicy::Bytes {
        max_bytes: 8192,
        adaptive_source_cap: None,
    })
)]
#[case::tokens(None, Some("128"), Some(PostingGroupPolicy::Tokens(128)))]
#[case::both(Some("32768"), Some("128"), None)]
#[case::zero_bytes(Some("0"), None, None)]
#[case::zero_tokens(None, Some("0"), None)]
#[case::invalid(Some("32KiB"), None, None)]
#[case::negative(None, Some("-1"), None)]
#[case::token_overflow(None, Some("4294967296"), None)]
fn test_posting_group_policy(
    #[case] bytes: Option<&str>,
    #[case] tokens: Option<&str>,
    #[case] expected: Option<PostingGroupPolicy>,
) {
    let actual = PostingGroupPolicy::parse(bytes, tokens);
    match expected {
        Some(expected) => assert_eq!(actual.unwrap(), expected),
        None => {
            let error = actual.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("LANCE_FTS_POSTING_GROUP_MAX_"));
        }
    }
}

fn sized_posting_batch(payloads: &[usize]) -> RecordBatch {
    let mut posting = ListBuilder::new(LargeBinaryBuilder::new());
    for (row, size) in payloads.iter().enumerate() {
        posting.values().append_value(vec![row as u8; *size]);
        posting.append(true);
    }
    let array = Arc::new(posting.finish());
    RecordBatch::try_from_iter([(POSTING_COL, array as ArrayRef)]).unwrap()
}

#[rstest::rstest]
#[case::single_rows(1)]
#[case::pairs(2)]
#[case::three(3)]
#[case::five(5)]
#[case::whole(6)]
fn test_byte_groups_cross_read_chunks(#[case] chunk_rows: usize) {
    // One binary offset (8), one list offset (4), and score/length (8)
    // accompany each payload. The 80-byte row is intentionally oversized.
    let batch = sized_posting_batch(&[0, 0, 24, 60, 0, 0]);
    assert_eq!(posting_row_bytes(&batch).unwrap(), [20, 20, 44, 80, 20, 20]);
    let mut planner = ByteGroupPlanner::new(64);
    let mut groups = Vec::new();
    for start in (0..6).step_by(chunk_rows) {
        let end = (start + chunk_rows).min(6);
        groups.extend(
            planner
                .push(batch.slice(start, end - start), end == 6)
                .unwrap(),
        );
    }
    assert_eq!(
        groups
            .iter()
            .map(|(start, end, _)| (*start, *end))
            .collect::<Vec<_>>(),
        [(0, 2), (2, 3), (3, 4), (4, 6)]
    );
    for (start, end, group) in groups {
        assert_eq!(group, batch.slice(start as usize, (end - start) as usize));
    }
    assert!(planner.push(batch.slice(0, 0), true).unwrap().is_empty());
}

#[test]
fn test_byte_group_weights_include_impacts_and_exclude_positions() {
    let batch = sized_posting_batch(&[10, 20, 30]);
    let impacts = sized_posting_batch(&[2, 4, 6]).column(0).clone();
    let positions = Arc::new(LargeBinaryArray::from_iter_values([&[1u8; 1024][..]; 3]));
    let batch = batch
        .try_with_column(
            Field::new(IMPACT_COL, impacts.data_type().clone(), false),
            impacts,
        )
        .unwrap()
        .try_with_column(
            Field::new(COMPRESSED_POSITION_COL, DataType::LargeBinary, false),
            positions,
        )
        .unwrap();
    assert_eq!(posting_row_bytes(&batch).unwrap(), [44, 56, 68]);
    assert_eq!(posting_row_bytes(&batch.slice(1, 2)).unwrap(), [56, 68]);
}

#[rstest::rstest]
#[case::valid(vec![2,3,6], true)]
#[case::empty(vec![], false)]
#[case::zero(vec![0,6], false)]
#[case::descending(vec![2,1,6], false)]
#[case::duplicate(vec![2,2,6], false)]
fn test_byte_group_boundaries_codec(#[case] ends: Vec<u32>, #[case] valid: bool) {
    let mut buffer = Vec::new();
    let mut writer = CacheEntryWriter::new(&mut buffer);
    PostingGroupBoundaries { ends: ends.clone() }
        .serialize(&mut writer)
        .unwrap();
    let buffer = bytes::Bytes::from(buffer);
    let mut reader = CacheEntryReader::new(&buffer, 0, 1);
    let decoded = PostingGroupBoundaries::deserialize(&mut reader);
    if valid {
        assert_eq!(decoded.unwrap().ends, ends);
    } else {
        assert!(decoded.is_err());
    }
}

#[tokio::test]
async fn test_byte_group_directory_is_namespaced_by_policy_and_partition() {
    let cache = LanceCache::with_capacity(4096);
    let partition = cache.with_key_prefix("partition-0");
    let explicit_key = PostingGroupBoundariesKey {
        max_bytes: 32768,
        token_count: 6,
    };
    let adaptive_key = AdaptivePostingGroupBoundariesKey {
        max_bytes: DEFAULT_POSTING_GROUP_BYTES,
        source_cap: DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES,
        token_count: 6,
    };
    partition
        .insert_with_key(
            &explicit_key,
            Arc::new(PostingGroupBoundaries {
                ends: vec![1, 4, 6],
            }),
        )
        .await;
    partition
        .insert_with_key(
            &adaptive_key,
            Arc::new(PostingGroupBoundaries {
                ends: vec![2, 3, 6],
            }),
        )
        .await;
    assert!(partition.get_with_key(&adaptive_key).await.is_some());
    assert!(
        cache
            .with_key_prefix("partition-1")
            .get_with_key(&adaptive_key)
            .await
            .is_none()
    );
    assert!(
        partition
            .get_with_key(&AdaptivePostingGroupBoundariesKey {
                max_bytes: 65536,
                source_cap: DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES,
                token_count: 6
            })
            .await
            .is_none()
    );
    assert!(
        partition
            .get_with_key(&AdaptivePostingGroupBoundariesKey {
                max_bytes: DEFAULT_POSTING_GROUP_BYTES,
                source_cap: DEFAULT_POSTING_GROUP_BYTES * 2,
                token_count: 6
            })
            .await
            .is_none()
    );
    assert!(
        partition
            .get_with_key(&AdaptivePostingGroupBoundariesKey {
                max_bytes: DEFAULT_POSTING_GROUP_BYTES,
                source_cap: DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES,
                token_count: 7
            })
            .await
            .is_none()
    );
    // Default reader restores the adaptive key, not the explicit 32768 key.
    let grouping = PostingGrouping::for_reader(false, PositionsLayout::None, 6, &partition)
        .await
        .unwrap();
    assert_eq!(grouping.range_for_token(2, 6), Some((2, 3)));
    assert_eq!(grouping.range_for_token(5, 6), Some((3, 6)));
    assert_eq!(grouping.range_for_token(6, 6), None);

    // Explicit 32768 grouping restores only PostingGroupBoundariesKey, never adaptive.
    let explicit_grouping = PostingGrouping::byte_bounded(32768);
    explicit_grouping.restore(6, &partition).await;
    assert_eq!(explicit_grouping.range_for_token(0, 6), Some((0, 1)));
    assert_eq!(explicit_grouping.range_for_token(2, 6), Some((1, 4)));
    assert_eq!(explicit_grouping.range_for_token(5, 6), Some((4, 6)));
}

#[tokio::test]
async fn test_adaptive_directory_is_isolated_from_explicit_32k_policy_bidirectionally() {
    // Direction 1: adaptive prewarmed directory must NOT be restored by explicit 32768 policy.
    let cache_a = LanceCache::with_capacity(64 * 1024);
    let adaptive_only = PostingGrouping::adaptive_byte_bounded(
        DEFAULT_POSTING_GROUP_BYTES,
        DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES,
    );
    adaptive_only
        .insert_boundaries(
            &WeakLanceCache::from(&cache_a),
            10,
            Arc::new(PostingGroupBoundaries { ends: vec![10] }),
        )
        .await;
    let explicit_reader = PostingGrouping::byte_bounded(DEFAULT_POSTING_GROUP_BYTES);
    explicit_reader.restore(10, &cache_a).await;
    assert!(
        explicit_reader.current_boundaries().is_none(),
        "explicit 32768 policy must never restore an adaptive directory"
    );

    // Direction 2: explicit 32768 directory must NOT be restored by default adaptive policy.
    let cache_b = LanceCache::with_capacity(64 * 1024);
    let explicit_only = PostingGrouping::byte_bounded(DEFAULT_POSTING_GROUP_BYTES);
    explicit_only
        .insert_boundaries(
            &WeakLanceCache::from(&cache_b),
            10,
            Arc::new(PostingGroupBoundaries { ends: vec![4, 10] }),
        )
        .await;
    let adaptive_reader = PostingGrouping::adaptive_byte_bounded(
        DEFAULT_POSTING_GROUP_BYTES,
        DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES,
    );
    adaptive_reader.restore(10, &cache_b).await;
    assert!(
        adaptive_reader.current_boundaries().is_none(),
        "default adaptive policy must never restore an explicit 32768 directory"
    );
}

#[cfg(target_pointer_width = "64")]
#[tokio::test]
async fn test_posting_group_token_count_overflow_is_rejected() {
    let error = PostingGrouping::for_reader(
        false,
        PositionsLayout::None,
        u32::MAX as usize + 1,
        &LanceCache::no_cache(),
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::Index { .. }));
    assert!(error.to_string().contains("4294967296"));
}

fn posting_entries(posting: &PostingList) -> Vec<(u64, u32)> {
    posting.iter().map(|(doc, freq, _)| (doc, freq)).collect()
}

#[tokio::test]
async fn test_modern_posting_validation_is_cached_per_token() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder.tokens.get_or_add("term");
    let mut valid_builder = PostingListBuilder::new(false);
    valid_builder.add(0, PositionRecorder::Count(1));
    builder.posting_lists.push(valid_builder);
    builder.docs.append(1000, 1);
    builder.write(store.as_ref()).await.unwrap();

    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let mut posting_reader = PostingListReader::try_new(reader, &LanceCache::no_cache())
        .await
        .unwrap();
    posting_reader.modern_num_docs = Some(1);
    let validation = &posting_reader
        .modern_doc_id_validations
        .as_ref()
        .expect("modern readers have per-token validation state")[0];
    assert!(!validation.load(Ordering::Acquire));
    assert!(!posting_reader.modern_posting_is_validated(0).unwrap());

    let mut corrupt_builder = PostingListBuilder::new(false);
    corrupt_builder.add(1, PositionRecorder::Count(1));
    let corrupt_batch = corrupt_builder.to_batch(vec![1.0]).unwrap();
    let corrupt_posting = PostingList::from_batch(&corrupt_batch, Some(1.0), Some(1)).unwrap();
    let error = posting_reader
        .ensure_modern_query_posting_validated(0, &corrupt_posting.into())
        .await
        .unwrap_err();
    assert!(matches!(error, Error::Index { .. }));
    assert!(error.to_string().contains("DocId 1"));
    assert!(error.to_string().contains("[0, 1)"));
    assert!(!validation.load(Ordering::Acquire));
    assert!(!posting_reader.modern_posting_is_validated(0).unwrap());

    let first = posting_reader
        .posting_list(0, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(posting_entries(&first), vec![(0, 1)]);
    assert!(validation.load(Ordering::Acquire));
    assert!(posting_reader.modern_posting_is_validated(0).unwrap());

    let second = posting_reader
        .posting_list(0, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(posting_entries(&second), vec![(0, 1)]);
    assert!(validation.load(Ordering::Acquire));
}

/// Runtime synthetic grouping must return correct posting lists for every
/// token, including across synthetic group boundaries.
#[tokio::test]
async fn test_posting_list_synthetic_grouping_reads_group_boundaries() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let num_tokens = TEST_GROUP_TOKENS as u32 + 4;
    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    for t in 0..num_tokens {
        builder.tokens.get_or_add(&format!("t{t}"));
        let mut pl = PostingListBuilder::new(false);
        pl.add(t, PositionRecorder::Count(1));
        builder.posting_lists.push(pl);
        builder.docs.append(1000 + t as u64, 1);
    }
    builder.write(store.as_ref()).await.unwrap();

    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let cache = LanceCache::no_cache();
    let mut posting_reader = PostingListReader::try_new(reader, &cache).await.unwrap();
    posting_reader.modern_num_docs = Some(num_tokens as usize);
    posting_reader.grouping = PostingGrouping::SyntheticFixed { group_size: 128 };
    assert!(
        matches!(
            &posting_reader.grouping,
            PostingGrouping::SyntheticFixed { .. }
        ),
        "v2 reader must synthesize runtime posting groups",
    );

    let metrics = NoOpMetricsCollector;
    for token in 0..num_tokens {
        let posting = posting_reader
            .posting_list(token, false, &metrics)
            .await
            .unwrap();
        assert_eq!(
            posting_entries(&posting),
            vec![(token as u64, 1)],
            "synthetic grouping mismatch for token {token}",
        );
        assert_eq!(posting.len(), 1, "length mismatch for token {token}");
    }
}

/// Prewarm must populate exactly the `PostingListGroupKey`s the read path
/// looks up — in particular the final group, whose `end` both paths derive
/// from `self.len()`. If those derivations drifted (e.g. one used
/// `num_rows()` and the other the loaded posting count), the last group's
/// warm entry would be missing and prewarm silently wasted (issue #7040).
#[tokio::test]
async fn test_prewarm_group_keys_match_read_path() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let num_tokens = TEST_GROUP_TOKENS as u32 + 4;
    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    for t in 0..num_tokens {
        builder.tokens.get_or_add(&format!("t{t}"));
        let mut pl = PostingListBuilder::new(false);
        pl.add(t, PositionRecorder::Count(1));
        builder.posting_lists.push(pl);
        builder.docs.append(1000 + t as u64, 1);
    }
    builder.write(store.as_ref()).await.unwrap();

    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    // A real (strong) cache must outlive the reader's weak handle so the
    // prewarmed entries are still resolvable below.
    let cache = LanceCache::with_capacity(1 << 20);
    let mut posting_reader = PostingListReader::try_new(reader, &cache).await.unwrap();
    posting_reader.modern_num_docs = Some(num_tokens as usize);
    assert!(
        matches!(&posting_reader.grouping, PostingGrouping::Bytes { .. }),
        "modern reader should use byte-bounded groups",
    );

    posting_reader
        .prewarm_posting_lists(false, 2)
        .await
        .unwrap();
    assert!(posting_reader.modern_posting_validation_ready());
    assert!(
        posting_reader
            .modern_postings_validated
            .load(Ordering::Acquire)
    );

    for token in 0..num_tokens {
        let (start, end) = posting_reader.group_range_for_token(token).unwrap();
        assert!(
            posting_reader
                .index_cache
                .get_with_key(&posting_list_group_cache_key(
                    start,
                    end,
                    posting_reader.has_impacts,
                ))
                .await
                .is_some(),
            "prewarm did not populate group [{start}, {end}) that the read \
                 path requests for token {token}",
        );
    }

    let (_, last_end) = posting_reader
        .group_range_for_token(num_tokens - 1)
        .unwrap();
    assert_eq!(
        last_end, num_tokens,
        "the last group must end at the posting count ({num_tokens})",
    );
}

/// An empty partition has no synthetic groups because there are no token
/// rows to cache.
#[tokio::test]
async fn test_empty_partition_has_no_synthetic_groups() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder.write(store.as_ref()).await.unwrap();

    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let posting_reader = PostingListReader::try_new(reader, &LanceCache::no_cache())
        .await
        .unwrap();
    assert!(
        matches!(&posting_reader.grouping, PostingGrouping::None),
        "reader for an empty partition must not create cache groups",
    );
    assert!(posting_reader.is_empty());
}

/// A large posting list can share a runtime synthetic group with neighbors;
/// grouping is token-count based and should still read every member intact.
#[tokio::test]
async fn test_large_posting_reads_inside_synthetic_group() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    let big_docs = (BLOCK_SIZE * 3 + 5) as u32;
    builder.tokens.get_or_add("big");
    let mut big = PostingListBuilder::new(false);
    for d in 0..big_docs {
        big.add(d, PositionRecorder::Count(1));
    }
    builder.posting_lists.push(big);
    for t in 1..5u32 {
        builder.tokens.get_or_add(&format!("t{t}"));
        let mut pl = PostingListBuilder::new(false);
        pl.add(0, PositionRecorder::Count(1));
        builder.posting_lists.push(pl);
    }
    for d in 0..big_docs as u64 {
        builder.docs.append(1000 + d, 1);
    }
    builder.write(store.as_ref()).await.unwrap();

    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let mut posting_reader = PostingListReader::try_new(reader, &LanceCache::no_cache())
        .await
        .unwrap();
    posting_reader.grouping = PostingGrouping::SyntheticFixed { group_size: 128 };
    let expected_end = TEST_GROUP_TOKENS.min(5) as u32;

    assert_eq!(
        posting_reader.group_range_for_token(0),
        Some((0, expected_end)),
        "runtime synthetic grouping should group by token count, not posting bytes",
    );
    let big = posting_reader
        .posting_list(0, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(big.len(), big_docs as usize);
    // A trailing tiny term (in the next, multi-token group) still reads back.
    let tiny = posting_reader
        .posting_list(2, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(tiny.len(), 1);
}

/// Non-empty v2 indexes should prewarm synthetic `PostingListGroupKey`
/// entries, matching what the read path then looks up without persisted
/// grouping metadata.
#[tokio::test]
async fn test_prewarm_synthetic_grouping_populates_group_entries() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let num_tokens = 3u32;
    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    for t in 0..num_tokens {
        builder.tokens.get_or_add(&format!("t{t}"));
        let mut pl = PostingListBuilder::new(false);
        pl.add(t, PositionRecorder::Count(1));
        builder.posting_lists.push(pl);
        builder.docs.append(1000 + t as u64, 1);
    }
    builder.write(store.as_ref()).await.unwrap();

    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let cache = LanceCache::with_capacity(1 << 20);
    let mut posting_reader = PostingListReader::try_new(reader, &cache).await.unwrap();
    posting_reader.grouping = PostingGrouping::SyntheticFixed { group_size: 128 };

    posting_reader
        .prewarm_posting_lists(false, 2)
        .await
        .unwrap();

    for token_id in 0..num_tokens {
        let (start, end) = posting_reader.group_range_for_token(token_id).unwrap();
        let group = posting_reader
            .index_cache
            .get_with_key(&posting_list_group_cache_key(
                start,
                end,
                posting_reader.has_impacts,
            ))
            .await
            .unwrap_or_else(|| {
                panic!(
                    "synthetic prewarm should populate group [{start}, {end}) for token {token_id}"
                )
            });
        assert!(
            group.is_packed(),
            "no-position synthetic prewarm should insert a packed group"
        );
        assert!(
            posting_reader
                .index_cache
                .get_with_key(&posting_list_cache_key(
                    token_id,
                    posting_reader.has_impacts,
                ))
                .await
                .is_none(),
            "synthetic prewarm should not populate per-token entry {token_id}",
        );
    }
}

/// End-to-end BM25 search over a grouped multi-group index must return the
/// correct documents, and a warm-cache query must match the cold-cache
/// result exactly (issue #7040).
#[tokio::test]
async fn test_grouped_bm25_search_correct_and_cache_stable() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    // Rare tokens (one doc each) plus one common token in every doc. The
    // token count exceeds the runtime group size so scoring must index
    // into the right synthetic group slot.
    let num_rare = TEST_GROUP_TOKENS as u32 + 2;
    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    for t in 0..num_rare {
        builder.tokens.get_or_add(&format!("t{t}"));
        builder.posting_lists.push(PostingListBuilder::new(false));
    }
    let common_id = builder.tokens.get_or_add("common");
    builder.posting_lists.push(PostingListBuilder::new(false));
    for d in 0..num_rare {
        builder.posting_lists[d as usize].add(d, PositionRecorder::Count(1));
        builder.posting_lists[common_id as usize].add(d, PositionRecorder::Count(1));
        builder.docs.append(1000 + d as u64, 2);
    }
    builder.write(store.as_ref()).await.unwrap();

    let metadata = HashMap::from([
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0u64]).unwrap(),
        ),
        (
            "params".to_owned(),
            serde_json::to_string(&InvertedIndexParams::default()).unwrap(),
        ),
        (
            TOKEN_SET_FORMAT_KEY.to_owned(),
            TokenSetFormat::default().to_string(),
        ),
    ]);
    let mut writer = store
        .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
        .await
        .unwrap();
    writer.finish_with_metadata(metadata).await.unwrap();

    let cache = Arc::new(LanceCache::with_capacity(1 << 20));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();

    // A rare token in the middle of a group must resolve to its one doc.
    let query = |term: &str| {
        let index = index.clone();
        let term = term.to_string();
        async move {
            index
                .bm25_search(
                    Arc::new(Tokens::new(vec![term], DocType::Text)),
                    Arc::new(FtsSearchParams::new().with_limit(Some(num_rare as usize))),
                    Operator::Or,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    None,
                )
                .await
                .unwrap()
        }
    };

    let rare_query_id = num_rare / 2;
    let (rare_rows, _) = query(&format!("t{rare_query_id}")).await;
    assert_eq!(
        rare_rows,
        vec![1000 + rare_query_id as u64],
        "rare token must map to its single doc",
    );

    // Cold vs warm cache must agree for the common (large) token.
    let (cold_rows, cold_scores) = query("common").await;
    let (warm_rows, warm_scores) = query("common").await;
    assert_eq!(cold_rows.len(), num_rare as usize);
    assert_eq!(cold_rows, warm_rows, "warm-cache rows must match cold");
    assert_eq!(
        cold_scores, warm_scores,
        "warm-cache scores must match cold"
    );
}

#[tokio::test]
async fn flat_bm25_search_stop_word_query_over_unindexed_rows_returns_empty() {
    let schema = Arc::new(Schema::new(vec![
        lance_core::ROW_ADDR_FIELD.clone(),
        Field::new("text", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from(vec![0u64, 1, 2])),
            Arc::new(StringArray::from(vec![
                "the quick brown fox",
                "a lazy dog",
                "for the win",
            ])),
        ],
    )
    .unwrap();

    let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema.clone(),
        stream::iter(vec![Ok(batch)]),
    ));

    // Analyzer with an English stop-word filter, so the query "the"
    // tokenizes to zero terms -- exactly the production trigger.
    let tokenizer: Box<dyn LanceTokenizer> = Box::new(TextTokenizer::new(
        TextAnalyzer::builder(SimpleTokenizer::default())
            .filter(StopWordFilter::new(Language::English).unwrap())
            .build(),
    ));

    let result_stream = flat_bm25_search_stream_with_metrics(
        input,
        "text".to_string(),
        "the".to_string(),
        tokenizer,
        None,
        100,
        None,
    )
    .await
    .unwrap();

    let batches: Vec<_> = result_stream.try_collect().await.unwrap();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(
        total_rows, 0,
        "a stop-word-only query has no searchable terms and must match nothing"
    );
}

fn fallback_derived_state_bytes(group: &PostingListGroup) -> usize {
    match &group.storage {
        PostingListGroupStorage::Packed(packed) => {
            packed.first_docs_state_capacity_bytes + packed.impact_state_capacity_bytes
        }
        PostingListGroupStorage::Compact(compact) => compact
            .fallback
            .as_deref()
            .map(|fb| fb.first_docs_state_capacity_bytes + fb.impact_state_capacity_bytes)
            .unwrap_or(0),
        PostingListGroupStorage::Materialized(_) => 0,
    }
}

/// Build a valid V3 or V2 posting `RecordBatch` (without inline metadata columns)
/// plus parallel `(max_scores, lengths)` metadata slices for deterministic planner
/// and `PostingListGroup::deep_size_of()` verification.
fn build_synthetic_posting_batch(
    format_version: InvertedListFormatVersion,
    rows: &[Vec<(u32, u32)>],
) -> (RecordBatch, Vec<f32>, Vec<u32>, PostingTailCodec, usize) {
    let params = InvertedIndexParams::default()
        .with_position(false)
        .format_version(format_version);
    let block_size = params.posting_block_size();
    let tail_codec = format_version.posting_tail_codec();
    let has_impacts = matches!(format_version, InvertedListFormatVersion::V3);

    let mut postings = ListBuilder::new(LargeBinaryBuilder::new());
    let mut impacts = has_impacts.then(|| ListBuilder::new(LargeBinaryBuilder::new()));
    let mut max_scores = Vec::with_capacity(rows.len());
    let mut lengths = Vec::with_capacity(rows.len());

    let max_doc = rows
        .iter()
        .flat_map(|r| r.iter().map(|(d, _)| *d))
        .max()
        .unwrap_or(0) as usize
        + 1;
    let mut docs = DocSet::default();
    for d in 0..max_doc {
        docs.append(d as u64, 4);
    }
    let row_schema = inverted_list_schema_for_version_with_block_size_and_impacts(
        false,
        format_version,
        block_size,
        has_impacts,
    );

    for entries in rows {
        let mut pl = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false, tail_codec, block_size,
        );
        for &(doc_id, freq) in entries {
            pl.add(doc_id, PositionRecorder::Count(freq));
        }
        let batch = pl.to_batch_with_docs(&docs, row_schema.clone()).unwrap();
        let p_col = batch.column_by_name(POSTING_COL).unwrap().as_list::<i32>();
        let p_vals = p_col.values().as_binary::<i64>();
        for i in p_col.value_offsets()[0] as usize..p_col.value_offsets()[1] as usize {
            postings.values().append_value(p_vals.value(i));
        }
        postings.append(true);

        if let Some(imp_builder) = impacts.as_mut() {
            let i_col = batch.column_by_name(IMPACT_COL).unwrap().as_list::<i32>();
            let i_vals = i_col.values().as_binary::<i64>();
            for i in i_col.value_offsets()[0] as usize..i_col.value_offsets()[1] as usize {
                imp_builder.values().append_value(i_vals.value(i));
            }
            imp_builder.append(true);
        }

        let ms = batch
            .column_by_name(MAX_SCORE_COL)
            .unwrap()
            .as_primitive::<Float32Type>()
            .value(0);
        let len = batch
            .column_by_name(LENGTH_COL)
            .unwrap()
            .as_primitive::<UInt32Type>()
            .value(0);
        max_scores.push(ms);
        lengths.push(len);
    }

    let mut fields = vec![Field::new(
        POSTING_COL,
        DataType::List(Arc::new(Field::new("item", DataType::LargeBinary, true))),
        false,
    )];
    let mut columns: Vec<ArrayRef> = vec![Arc::new(postings.finish())];
    if let Some(mut imp_builder) = impacts {
        fields.push(Field::new(
            IMPACT_COL,
            DataType::List(Arc::new(Field::new("item", DataType::LargeBinary, true))),
            false,
        ));
        columns.push(Arc::new(imp_builder.finish()));
    }
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    (batch, max_scores, lengths, tail_codec, block_size)
}

fn attach_inline_metadata(batch: &RecordBatch, max_scores: &[f32], lengths: &[u32]) -> RecordBatch {
    batch
        .try_with_column(
            Field::new(MAX_SCORE_COL, DataType::Float32, false),
            Arc::new(Float32Array::from(max_scores.to_vec())),
        )
        .unwrap()
        .try_with_column(
            Field::new(LENGTH_COL, DataType::UInt32, false),
            Arc::new(UInt32Array::from(lengths.to_vec())),
        )
        .unwrap()
}

fn assert_adaptive_groups_within_budget(
    batch: &RecordBatch,
    max_scores: &[f32],
    lengths: &[u32],
    tail_codec: PostingTailCodec,
    block_size: usize,
    source_cap: usize,
    chunk_rows: usize,
) -> Vec<(u32, u32, usize, usize)> {
    let mut planner = ByteGroupPlanner::new_adaptive(
        DEFAULT_POSTING_GROUP_BYTES,
        source_cap,
        tail_codec,
        block_size,
    );
    let mut groups = Vec::new();
    let total = batch.num_rows();
    for start in (0..total).step_by(chunk_rows) {
        let end = (start + chunk_rows).min(total);
        groups.extend(
            planner
                .push_with_metadata(
                    batch.slice(start, end - start),
                    end == total,
                    Some(&max_scores[start..end]),
                    Some(&lengths[start..end]),
                )
                .unwrap(),
        );
    }

    let mut summary = Vec::with_capacity(groups.len());
    for (start, end, group_batch) in groups {
        let s = start as usize;
        let e = end as usize;
        let row_count = e - s;
        let single_oversized_row = row_count == 1;

        // Mode 1: Prewarm / pinned-metadata reload (store_inline_metadata = false)
        let prewarm_group = PostingListGroup::new_compact_or_packed(
            group_batch.clone(),
            tail_codec,
            block_size,
            false,
            Some(&max_scores[s..e]),
            Some(&lengths[s..e]),
            None,
        )
        .unwrap();
        let prewarm_ds = prewarm_group.deep_size_of();
        let prewarm_adj = prewarm_ds - fallback_derived_state_bytes(&prewarm_group);

        // Mode 2: Standalone reload with loaded_v2_metadata = None (inline metadata columns)
        let standalone_batch = attach_inline_metadata(
            &batch.slice(s, row_count).shrink_to_fit().unwrap(),
            &max_scores[s..e],
            &lengths[s..e],
        );
        let unloaded_group = PostingListGroup::new_compact_or_packed(
            standalone_batch,
            tail_codec,
            block_size,
            false,
            None,
            None,
            None,
        )
        .unwrap();
        let unloaded_ds = unloaded_group.deep_size_of();
        let unloaded_adj = unloaded_ds - fallback_derived_state_bytes(&unloaded_group);

        // Mode 3: Standalone reload with loaded_v2_metadata = Some (no inline metadata columns)
        let pinned_reload_group = PostingListGroup::new_compact_or_packed(
            batch.slice(s, row_count).shrink_to_fit().unwrap(),
            tail_codec,
            block_size,
            false,
            Some(&max_scores[s..e]),
            Some(&lengths[s..e]),
            None,
        )
        .unwrap();
        let pinned_ds = pinned_reload_group.deep_size_of();
        let pinned_adj = pinned_ds - fallback_derived_state_bytes(&pinned_reload_group);

        if !single_oversized_row {
            let arc_overhead = super::super::cache::CACHE_ARC_OVERHEAD_BYTES;
            assert!(
                prewarm_adj + arc_overhead <= DEFAULT_POSTING_GROUP_BYTES,
                "prewarm group [{start}, {end}) adjusted cache_entry_size {} (raw={prewarm_ds}) exceeded {DEFAULT_POSTING_GROUP_BYTES} (source_cap={source_cap}, chunk_rows={chunk_rows})",
                prewarm_adj + arc_overhead
            );
            assert!(
                unloaded_adj + arc_overhead <= DEFAULT_POSTING_GROUP_BYTES,
                "unloaded reload group [{start}, {end}) adjusted cache_entry_size {} (raw={unloaded_ds}) exceeded {DEFAULT_POSTING_GROUP_BYTES} (source_cap={source_cap}, chunk_rows={chunk_rows})",
                unloaded_adj + arc_overhead
            );
            assert!(
                pinned_adj + arc_overhead <= DEFAULT_POSTING_GROUP_BYTES,
                "pinned reload group [{start}, {end}) adjusted cache_entry_size {} (raw={pinned_ds}) exceeded {DEFAULT_POSTING_GROUP_BYTES} (source_cap={source_cap}, chunk_rows={chunk_rows})",
                pinned_adj + arc_overhead
            );
        }
        summary.push((start, end, prewarm_ds, unloaded_ds));
    }
    summary
}

#[rstest::rstest]
#[case::v3_64k(InvertedListFormatVersion::V3, 64 * 1024)]
#[case::v3_128k(InvertedListFormatVersion::V3, 128 * 1024)]
#[case::v3_192k(InvertedListFormatVersion::V3, 192 * 1024)]
#[case::v2_128k(InvertedListFormatVersion::V2, 128 * 1024)]
#[case::v2_192k(InvertedListFormatVersion::V2, 192 * 1024)]
fn test_adaptive_planner_pure_canonical_singletons_and_wide_freqs_stay_within_32k(
    #[case] format_version: InvertedListFormatVersion,
    #[case] source_cap: usize,
) {
    // 6,000 canonical singletons with a mix of normal freq (1..=255) and
    // wide freq (> 255) to verify wide_freqs (+8 B) accounting on unloaded reload.
    let rows: Vec<Vec<(u32, u32)>> = (0..6_000u32)
        .map(|i| {
            let freq = if i % 10 == 0 {
                300 + (i % 50)
            } else {
                1 + (i % 5)
            };
            vec![(i, freq)]
        })
        .collect();
    let (batch, max_scores, lengths, tail_codec, block_size) =
        build_synthetic_posting_batch(format_version, &rows);

    let baseline_groups = ByteGroupPlanner::new(DEFAULT_POSTING_GROUP_BYTES)
        .push(batch.clone(), true)
        .unwrap();
    let adaptive_groups = assert_adaptive_groups_within_budget(
        &batch,
        &max_scores,
        &lengths,
        tail_codec,
        block_size,
        source_cap,
        1024,
    );

    assert!(
        adaptive_groups.len() <= baseline_groups.len().div_ceil(2),
        "expected >= 2x fewer groups (up to ceiling) on canonical singletons (adaptive={} vs baseline={}, source_cap={source_cap})",
        adaptive_groups.len(),
        baseline_groups.len()
    );
}

#[test]
fn test_adaptive_planner_zero_singleton_controls_match_shipped_cuts_exactly() {
    // Control A: all-df=2 single-block postings (0% df=1).
    let df2_rows: Vec<Vec<(u32, u32)>> = (0..1_200u32)
        .map(|i| vec![(i * 2, 1), (i * 2 + 1, 2)])
        .collect();
    // Control B: multi-block postings (df=160 and df=320, 0% df=1).
    let multidoc_rows: Vec<Vec<(u32, u32)>> = (0..120u32)
        .map(|i| {
            let df = if i % 2 == 0 { 160 } else { 320 };
            (0..df).map(|d| (d * 2, 1 + (d % 3))).collect()
        })
        .collect();

    for rows in [df2_rows, multidoc_rows] {
        let (batch, max_scores, lengths, tail_codec, block_size) =
            build_synthetic_posting_batch(InvertedListFormatVersion::V3, &rows);
        let baseline_groups = ByteGroupPlanner::new(DEFAULT_POSTING_GROUP_BYTES)
            .push(batch.clone(), true)
            .unwrap();
        let baseline_ranges: Vec<(u32, u32)> =
            baseline_groups.iter().map(|(s, e, _)| (*s, *e)).collect();

        for source_cap in [64 * 1024, 128 * 1024, 192 * 1024] {
            let adaptive_groups = ByteGroupPlanner::new_adaptive(
                DEFAULT_POSTING_GROUP_BYTES,
                source_cap,
                tail_codec,
                block_size,
            )
            .push_with_metadata(batch.clone(), true, Some(&max_scores), Some(&lengths))
            .unwrap();
            let adaptive_ranges: Vec<(u32, u32)> =
                adaptive_groups.iter().map(|(s, e, _)| (*s, *e)).collect();
            assert_eq!(
                adaptive_ranges, baseline_ranges,
                "0%-singleton control cuts must be bit-for-bit identical to shipped baseline (source_cap={source_cap})"
            );
        }
    }
}

#[test]
fn test_adaptive_planner_mixed_groups_r3_8192_slice_r2_case_chunk_invariance_and_child_nulls() {
    // 1. R3 Gate-1 regression case: 8,192-row alternating df=2 / df=1 full-chunk slice.
    let r3_rows: Vec<Vec<(u32, u32)>> = (0..8_192u32)
        .map(|i| {
            if i % 2 == 0 {
                vec![(i * 2, 1), (i * 2 + 1, 2)]
            } else {
                vec![(i * 2, 1)]
            }
        })
        .collect();
    let (r3_batch, r3_scores, r3_lens, tail_codec, block_size) =
        build_synthetic_posting_batch(InvertedListFormatVersion::V3, &r3_rows);
    for source_cap in [64 * 1024, 128 * 1024, 192 * 1024] {
        // Full 8,192-row single-chunk slice — exact trigger for Arrow 59.3.3 take_list over-allocation.
        let ref_summary = assert_adaptive_groups_within_budget(
            &r3_batch, &r3_scores, &r3_lens, tail_codec, block_size, source_cap, 8_192,
        );
        let ref_ranges: Vec<(u32, u32)> = ref_summary.iter().map(|(s, e, _, _)| (*s, *e)).collect();

        // Also exercise the exact production `push_planned_with_metadata` path
        // on the 8,192-row alternating slice (full-chunk and cross-chunk, both
        // inline_metadata = false and true).
        for (chunk_rows, inline_meta) in [(8_192, false), (8_192, true), (513, false), (513, true)]
        {
            let mut planner = ByteGroupPlanner::new_adaptive(
                DEFAULT_POSTING_GROUP_BYTES,
                source_cap,
                tail_codec,
                block_size,
            );
            let mut planned = Vec::new();
            for start in (0..r3_batch.num_rows()).step_by(chunk_rows) {
                let end = (start + chunk_rows).min(r3_batch.num_rows());
                planned.extend(
                    planner
                        .push_planned_with_metadata(
                            r3_batch.slice(start, end - start),
                            end == r3_batch.num_rows(),
                            Some(&r3_scores[start..end]),
                            Some(&r3_lens[start..end]),
                            inline_meta,
                            None,
                        )
                        .unwrap(),
                );
            }
            let arc_overhead = super::super::cache::CACHE_ARC_OVERHEAD_BYTES;
            let mut planned_ranges = Vec::with_capacity(planned.len());
            for item in planned {
                let (s, e, group) = match item {
                    PlannedPostingGroup::Prebuilt(s, e, g) => (s, e, *g),
                    PlannedPostingGroup::RawBatch(s, e, gb) => {
                        let g = PostingListGroup::new_compact_or_packed(
                            gb,
                            tail_codec,
                            block_size,
                            inline_meta,
                            Some(&r3_scores[s as usize..e as usize]),
                            Some(&r3_lens[s as usize..e as usize]),
                            None,
                        )
                        .unwrap();
                        (s, e, g)
                    }
                    PlannedPostingGroup::MixedCompact {
                        start,
                        end,
                        data,
                        fallback_batch,
                        num_slots,
                        num_singletons,
                        num_wide_freqs,
                        flags,
                    } => {
                        let g = PostingListGroup::from_compact_data(
                            data,
                            Some(fallback_batch),
                            num_slots,
                            num_singletons,
                            num_wide_freqs,
                            tail_codec,
                            block_size,
                            flags,
                        )
                        .unwrap();
                        (start, end, g)
                    }
                };
                let adj = group.deep_size_of() - fallback_derived_state_bytes(&group);
                assert!(
                    adj + arc_overhead <= DEFAULT_POSTING_GROUP_BYTES,
                    "production push_planned_with_metadata group [{s}, {e}) exceeded 32 KiB: {} (source_cap={source_cap}, chunk_rows={chunk_rows}, inline_meta={inline_meta})",
                    adj + arc_overhead
                );
                planned_ranges.push((s, e));
            }
            assert_eq!(
                planned_ranges, ref_ranges,
                "production push_planned_with_metadata cuts diverged on 8,192-row alternating slice (source_cap={source_cap}, chunk_rows={chunk_rows}, inline_meta={inline_meta})"
            );
        }
    }

    // Also verify single-block mixed max_entry_deep_size <= baseline all-df=2 max_entry_deep_size.
    let df2_rows: Vec<Vec<(u32, u32)>> = (0..1_200u32)
        .map(|i| vec![(i * 2, 1), (i * 2 + 1, 2)])
        .collect();
    let (df2_batch, df2_scores, df2_lens, _, _) =
        build_synthetic_posting_batch(InvertedListFormatVersion::V3, &df2_rows);
    let baseline_df2_max_ds = ByteGroupPlanner::new(DEFAULT_POSTING_GROUP_BYTES)
        .push(df2_batch, true)
        .unwrap()
        .into_iter()
        .map(|(s, e, gb)| {
            PostingListGroup::new_compact_or_packed(
                gb.shrink_to_fit().unwrap(),
                tail_codec,
                block_size,
                false,
                Some(&df2_scores[s as usize..e as usize]),
                Some(&df2_lens[s as usize..e as usize]),
                None,
            )
            .unwrap()
            .deep_size_of()
        })
        .max()
        .unwrap();

    // 2. R2 Gate-1 regression case: 1,800 singletons + 300 df=2 rows + 32/33 & 64/65 transitions.
    let mut r2_rows = Vec::with_capacity(2_100);
    for i in 0..1_800u32 {
        r2_rows.push(vec![(i * 3, 1)]);
    }
    for i in 0..300u32 {
        r2_rows.push(vec![(i * 3 + 1, 1), (i * 3 + 2, 2)]);
    }
    let (r2_batch, r2_scores, r2_lens, _, _) =
        build_synthetic_posting_batch(InvertedListFormatVersion::V3, &r2_rows);
    for source_cap in [64 * 1024, 128 * 1024, 192 * 1024] {
        let r2_summary = assert_adaptive_groups_within_budget(
            &r2_batch, &r2_scores, &r2_lens, tail_codec, block_size, source_cap, 2_100,
        );
        let max_prewarm_ds = r2_summary.iter().map(|(_, _, p, _)| *p).max().unwrap();
        assert!(
            max_prewarm_ds <= baseline_df2_max_ds,
            "mixed single-block max_entry_deep_size ({max_prewarm_ds}) exceeded baseline all-df=2 max_entry_deep_size ({baseline_df2_max_ds}) at source_cap={source_cap}"
        );
    }

    // 3. Interleaved singletons, df=2, wide-freq singletons, and multi-block postings:
    // verify strict chunk-size invariance across chunk_rows = 1, 2, 3, 5, 17, 32, 33, 64, 65, full.
    let mut mixed_rows: Vec<Vec<(u32, u32)>> = Vec::with_capacity(900);
    for i in 0..900u32 {
        match i % 15 {
            0 => mixed_rows.push((0..140u32).map(|d| (d * 2, 1)).collect()), // multi-block
            1..=3 => mixed_rows.push(vec![(i * 2, 1), (i * 2 + 1, 2)]),      // df=2
            4 => mixed_rows.push(vec![(i * 2, 300)]),                        // wide-freq singleton
            _ => mixed_rows.push(vec![(i * 2, 1)]),                          // canonical singleton
        }
    }
    let (mixed_batch, mixed_scores, mixed_lens, _, _) =
        build_synthetic_posting_batch(InvertedListFormatVersion::V3, &mixed_rows);
    let full_ranges: Vec<(u32, u32)> = assert_adaptive_groups_within_budget(
        &mixed_batch,
        &mixed_scores,
        &mixed_lens,
        tail_codec,
        block_size,
        DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES,
        mixed_batch.num_rows(),
    )
    .into_iter()
    .map(|(s, e, _, _)| (s, e))
    .collect();
    for chunk_rows in [1, 2, 3, 5, 17, 32, 33, 64, 65] {
        let chunked_ranges: Vec<(u32, u32)> = assert_adaptive_groups_within_budget(
            &mixed_batch,
            &mixed_scores,
            &mixed_lens,
            tail_codec,
            block_size,
            DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES,
            chunk_rows,
        )
        .into_iter()
        .map(|(s, e, _, _)| (s, e))
        .collect();
        assert_eq!(
            chunked_ranges, full_ranges,
            "adaptive planner cuts must be invariant to prewarm chunk_rows={chunk_rows}"
        );
    }

    // 4. Non-canonical length == 1 row with child null in posting block must be
    // charged as fallback including child null-bitmap bytes and stay <= 32,768 B.
    let mut postings = ListBuilder::new(LargeBinaryBuilder::new());
    let mut scores = Vec::new();
    let mut lens = Vec::new();
    // 100 valid V2 canonical singletons + 50 fallback rows with null child blocks.
    let (valid_batch, valid_scores, valid_lens, v2_codec, v2_block_size) =
        build_synthetic_posting_batch(
            InvertedListFormatVersion::V2,
            &(0..100u32).map(|i| vec![(i, 1)]).collect::<Vec<_>>(),
        );
    let vp = valid_batch
        .column_by_name(POSTING_COL)
        .unwrap()
        .as_list::<i32>();
    let vp_vals = vp.values().as_binary::<i64>();
    for row in 0..100usize {
        for j in vp.value_offsets()[row] as usize..vp.value_offsets()[row + 1] as usize {
            postings.values().append_value(vp_vals.value(j));
        }
        postings.append(true);
        scores.push(valid_scores[row]);
        lens.push(valid_lens[row]);
    }
    for _ in 0..50usize {
        postings.values().append_null();
        postings.append(true);
        scores.push(1.0);
        lens.push(1);
    }
    let null_child_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            POSTING_COL,
            DataType::List(Arc::new(Field::new("item", DataType::LargeBinary, true))),
            false,
        )])),
        vec![Arc::new(postings.finish()) as ArrayRef],
    )
    .unwrap();
    assert_adaptive_groups_within_budget(
        &null_child_batch,
        &scores,
        &lens,
        v2_codec,
        v2_block_size,
        DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES,
        150,
    );
}

#[tokio::test]
async fn test_evicted_group_pinned_v2_metadata_reload_skips_inline_metadata_and_preserves_total_hits()
 {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let format_version = InvertedListFormatVersion::V3;
    let params = InvertedIndexParams::default()
        .with_position(false)
        .format_version(format_version);
    let block_size = params.posting_block_size();
    let tail_codec = format_version.posting_tail_codec();

    let num_tokens = 2_400u32;
    let mut builder = InnerBuilder::new_with_format_version_and_block_size(
        0,
        false,
        TokenSetFormat::default(),
        format_version,
        block_size,
    )
    .with_identity_column(
        crate::scalar::inverted::InvertedIndexPlugin::identity_column_for_version(
            crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION,
        ),
    );
    for t in 0..num_tokens {
        builder.tokens.get_or_add(&format!("rare{t:05}"));
        let mut pl = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false, tail_codec, block_size,
        );
        pl.add(t, PositionRecorder::Count(1));
        builder.posting_lists.push(pl);
        builder.docs.append(
            lance_core::utils::address::RowAddress::new_from_parts(0, t).into(),
            1,
        );
    }
    builder.write(store.as_ref()).await.unwrap();

    let cache = LanceCache::with_capacity(16 * 1024 * 1024);
    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let mut posting_reader = PostingListReader::try_new(reader, &cache).await.unwrap();
    posting_reader.modern_num_docs = Some(num_tokens as usize);
    posting_reader
        .prewarm_posting_lists(false, 2)
        .await
        .unwrap();

    // Adaptive grouping should pack 2,400 singletons into fewer groups than baseline (~5 groups).
    let (start, end) = posting_reader.group_range_for_token(0).unwrap();
    assert!(
        end > 1_000,
        "expected adaptive grouping to widen canonical singleton group beyond 1,000 tokens, got [{start}, {end})"
    );

    // Confirm posting_group_columns skips MAX_SCORE_COL and LENGTH_COL for multi-row ranges
    // when V2 metadata is pinned.
    let cols_with_meta = posting_reader.posting_group_columns(start, end, true).await;
    assert!(!cols_with_meta.contains(&MAX_SCORE_COL));
    assert!(!cols_with_meta.contains(&LENGTH_COL));
    let cols_without_meta = posting_reader
        .posting_group_columns(start, end, false)
        .await;
    assert!(cols_without_meta.contains(&MAX_SCORE_COL));
    assert!(cols_without_meta.contains(&LENGTH_COL));

    // Simulate group eviction while retaining PartitionPostingMetadata + PostingGroupBoundaries.
    let group_key = posting_list_group_cache_key(start, end, posting_reader.has_impacts);
    let warm_group = posting_reader
        .index_cache
        .get_with_key(&group_key)
        .await
        .expect("prewarmed group must exist");
    let warm_ds = warm_group.deep_size_of();
    assert!(warm_ds <= DEFAULT_POSTING_GROUP_BYTES);

    // Reopen a fresh reader on a cache containing ONLY PartitionPostingMetadata +
    // AdaptivePostingGroupBoundariesKey (no PostingListGroup entries) to force
    // a real multi-row ReadAhead reload with pinned V2 metadata.
    let reload_cache = LanceCache::with_capacity(16 * 1024 * 1024);
    let bounds = posting_reader
        .grouping
        .current_boundaries()
        .expect("adaptive boundaries must be published");
    posting_reader
        .grouping
        .insert_boundaries(
            &WeakLanceCache::from(&reload_cache),
            num_tokens as usize,
            bounds,
        )
        .await;
    let reader2 = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let mut reload_reader = PostingListReader::try_new(reader2, &reload_cache)
        .await
        .unwrap();
    reload_reader.modern_num_docs = Some(num_tokens as usize);
    // Load bulk V2 metadata into reload_reader's cache first.
    reload_reader.ensure_metadata_loaded().await.unwrap();
    assert!(reload_reader.loaded_v2_metadata().is_some());

    // Query a token in [start, end) via ReadAhead (exact path used by total_hits.rs:108).
    let target_token = (start + end) / 2;
    let reloaded_posting = reload_reader
        .query_posting(target_token, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    match &reloaded_posting {
        QueryPosting::Singleton(s) => {
            assert_eq!(s.doc_id, target_token);
            assert_eq!(s.frequency, 1);
        }
        other => panic!("expected compact singleton posting, got {other:?}"),
    }

    // Verify reloaded group skipped inline metadata (needs_external_metadata == true)
    // and matches prewarmed compact footprint.
    let reloaded_group = reload_cache
        .get_with_key(&group_key)
        .await
        .expect("reloaded group must populate cache");
    assert!(
        reloaded_group.needs_external_metadata(),
        "pinned-metadata multi-row ReadAhead reload must skip inline metadata"
    );
    assert_eq!(reloaded_group.deep_size_of(), warm_ds);
}

#[rstest::rstest]
#[case::v3_no_inline(InvertedListFormatVersion::V3, false)]
#[case::v3_inline(InvertedListFormatVersion::V3, true)]
#[case::v2_no_inline(InvertedListFormatVersion::V2, false)]
#[case::v2_inline(InvertedListFormatVersion::V2, true)]
fn test_push_planned_with_metadata_matches_new_compact_or_packed_across_all_transitions(
    #[case] format_version: InvertedListFormatVersion,
    #[case] inline_metadata: bool,
) {
    // Exercise pure-singleton, pure-fallback, singleton->mixed, and
    // fallback->mixed cross-chunk transitions with wide freqs and multi-block rows.
    let mut rows: Vec<Vec<(u32, u32)>> = Vec::new();
    // Run 1: pure singletons (includes wide freq > 255)
    for i in 0..80u32 {
        let freq = if i % 11 == 0 { 310 } else { 1 + (i % 4) };
        rows.push(vec![(i * 2, freq)]);
    }
    // Run 2: pure df=2 fallbacks
    for i in 80..140u32 {
        rows.push(vec![(i * 2, 1), (i * 2 + 1, 2)]);
    }
    // Run 3: interleaved singletons, df=2, multi-block
    for i in 140..420u32 {
        match i % 9 {
            0 => rows.push((0..140u32).map(|d| (d * 2, 1)).collect()),
            1 | 2 => rows.push(vec![(i * 2, 1), (i * 2 + 1, 3)]),
            3 => rows.push(vec![(i * 2, 280)]),
            _ => rows.push(vec![(i * 2, 1)]),
        }
    }
    let (batch, max_scores, lengths, tail_codec, block_size) =
        build_synthetic_posting_batch(format_version, &rows);
    let total = batch.num_rows();
    let num_docs = 2_000usize;

    let ref_batches = ByteGroupPlanner::new_adaptive(
        DEFAULT_POSTING_GROUP_BYTES,
        DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES,
        tail_codec,
        block_size,
    )
    .push_with_metadata(batch.clone(), true, Some(&max_scores), Some(&lengths))
    .unwrap();
    let ref_groups: Vec<(u32, u32, PostingListGroup)> = ref_batches
        .into_iter()
        .map(|(s, e, gb)| {
            let g = PostingListGroup::new_compact_or_packed(
                gb,
                tail_codec,
                block_size,
                inline_metadata,
                Some(&max_scores[s as usize..e as usize]),
                Some(&lengths[s as usize..e as usize]),
                Some((s, num_docs)),
            )
            .unwrap();
            (s, e, g)
        })
        .collect();

    for chunk_rows in [1, 2, 3, 5, 17, 32, 33, 64, 65, total] {
        let mut planner = ByteGroupPlanner::new_adaptive(
            DEFAULT_POSTING_GROUP_BYTES,
            DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES,
            tail_codec,
            block_size,
        );
        let mut planned = Vec::new();
        for start in (0..total).step_by(chunk_rows) {
            let end = (start + chunk_rows).min(total);
            planned.extend(
                planner
                    .push_planned_with_metadata(
                        batch.slice(start, end - start),
                        end == total,
                        Some(&max_scores[start..end]),
                        Some(&lengths[start..end]),
                        inline_metadata,
                        Some(num_docs),
                    )
                    .unwrap(),
            );
        }
        let built: Vec<(u32, u32, PostingListGroup)> = planned
            .into_iter()
            .map(|item| match item {
                PlannedPostingGroup::Prebuilt(s, e, g) => (s, e, *g),
                PlannedPostingGroup::RawBatch(s, e, gb) => {
                    let g = PostingListGroup::new_compact_or_packed(
                        gb,
                        tail_codec,
                        block_size,
                        inline_metadata,
                        Some(&max_scores[s as usize..e as usize]),
                        Some(&lengths[s as usize..e as usize]),
                        Some((s, num_docs)),
                    )
                    .unwrap();
                    (s, e, g)
                }
                PlannedPostingGroup::MixedCompact {
                    start,
                    end,
                    data,
                    fallback_batch,
                    num_slots,
                    num_singletons,
                    num_wide_freqs,
                    flags,
                } => {
                    let g = PostingListGroup::from_compact_data(
                        data,
                        Some(fallback_batch),
                        num_slots,
                        num_singletons,
                        num_wide_freqs,
                        tail_codec,
                        block_size,
                        flags,
                    )
                    .unwrap();
                    g.validate_modern_doc_ids(
                        start,
                        Some(&lengths[start as usize..end as usize]),
                        num_docs,
                    )
                    .unwrap();
                    (start, end, g)
                }
            })
            .collect();

        assert_eq!(built.len(), ref_groups.len(), "chunk_rows={chunk_rows}");
        for ((s1, e1, g1), (s2, e2, g2)) in built.iter().zip(ref_groups.iter()) {
            assert_eq!((s1, e1), (s2, e2), "chunk_rows={chunk_rows}");
            assert_eq!(
                g1.deep_size_of(),
                g2.deep_size_of(),
                "DeepSizeOf mismatch for [{s1}, {e1}) at chunk_rows={chunk_rows}"
            );
            for slot in 0..(e1 - s1) as usize {
                let tok = *s1 as usize + slot;
                let p1 = g1
                    .query_posting(slot, Some(max_scores[tok]), Some(lengths[tok]))
                    .unwrap()
                    .unwrap();
                let p2 = g2
                    .query_posting(slot, Some(max_scores[tok]), Some(lengths[tok]))
                    .unwrap()
                    .unwrap();
                assert_eq!(p1.len(), p2.len(), "len mismatch at tok={tok}");
                assert_eq!(
                    p1.max_score().map(f32::to_bits),
                    p2.max_score().map(f32::to_bits),
                    "max_score mismatch at tok={tok}"
                );
            }
        }
    }
}
