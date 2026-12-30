// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::scalar::inverted::InvertedIndexPlugin;
use crate::scalar::registry::ScalarIndexPlugin;
use futures::future::BoxFuture;
use lance_core::cache::{
    CacheBackend, CacheEntry, InternalCacheKey, MokaCacheBackend, QuickCacheBackend,
};
use lance_core::utils::address::RowAddress;

/// Keep postings serialized so a reopened reader cannot accidentally reuse
/// the original in-memory grouping state or posting objects.
#[derive(Debug, Default)]
struct SerializedPostingCache {
    entries: Mutex<HashMap<InternalCacheKey, (bytes::Bytes, usize)>>,
    write_barrier: Option<Arc<tokio::sync::Barrier>>,
    position_writes: std::sync::atomic::AtomicUsize,
    metadata: Option<QuickCacheBackend>,
    promotions: std::sync::atomic::AtomicUsize,
}

#[async_trait]
impl CacheBackend for SerializedPostingCache {
    async fn get(&self, key: &InternalCacheKey, codec: Option<CacheCodec>) -> Option<CacheEntry> {
        if codec.is_none() {
            return self.metadata.as_ref()?.get(key, None).await;
        }
        let bytes = self.entries.lock().await.get(key)?.0.clone();
        if let Some(metadata) = &self.metadata {
            self.promotions.fetch_add(1, Ordering::Relaxed);
            metadata.clear().await;
        }
        codec?.deserialize(&bytes).hit()
    }
    async fn get_resident(&self, key: &InternalCacheKey) -> Option<CacheEntry> {
        self.metadata.as_ref()?.get_resident(key).await
    }
    fn supports_non_promoting_reads(&self) -> bool {
        true
    }
    async fn get_without_promotion(
        &self,
        key: &InternalCacheKey,
        codec: Option<CacheCodec>,
    ) -> Option<CacheEntry> {
        if codec.is_none() {
            return self.get_resident(key).await;
        }
        let bytes = self.entries.lock().await.get(key)?.0.clone();
        codec?.deserialize(&bytes).hit()
    }
    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size: usize,
        codec: Option<CacheCodec>,
    ) {
        if let Some(barrier) = &self.write_barrier
            && entry.is::<Positions>()
            && self.position_writes.fetch_add(1, Ordering::Relaxed) < 2
        {
            // The first chunk must not stop the buffered stream from driving
            // another chunk's publication while its own insertion is pending.
            barrier.wait().await;
        }
        if let Some(codec) = codec {
            if let Some(metadata) = &self.metadata {
                metadata.clear().await;
            }
            let mut bytes = Vec::new();
            codec.serialize(&entry, &mut bytes).unwrap();
            self.entries.lock().await.insert(*key, (bytes.into(), size));
        } else if let Some(metadata) = &self.metadata {
            metadata.insert(key, entry, size, None).await;
        }
    }
    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: BoxFuture<'a, Result<(CacheEntry, usize)>>,
        codec: Option<CacheCodec>,
    ) -> Result<(CacheEntry, bool)> {
        if let Some(entry) = self.get(key, codec).await {
            return Ok((entry, true));
        }
        let (entry, size) = loader.await?;
        self.insert(key, entry.clone(), size, codec).await;
        Ok((entry, false))
    }
    async fn clear(&self) {
        self.entries.lock().await.clear();
        if let Some(metadata) = &self.metadata {
            metadata.clear().await;
        }
    }
    async fn num_entries(&self) -> usize {
        self.entries.lock().await.len()
            + match &self.metadata {
                Some(metadata) => metadata.num_entries().await,
                None => 0,
            }
    }
    async fn size_bytes(&self) -> usize {
        self.entries
            .lock()
            .await
            .values()
            .map(|(_, size)| size)
            .sum::<usize>()
            + match &self.metadata {
                Some(metadata) => metadata.size_bytes().await,
                None => 0,
            }
    }
}

#[rstest::rstest]
#[case::postings(false, 1, 2, 256, false)]
#[case::positions(true, 3, 2, 256, false)]
#[case::whole_chunk(true, 12, 1, 256, false)]
#[case::oversized(true, 2, 2, 1, false)]
#[case::concurrent_publication(true, 1, 2, 1, true)]
#[tokio::test]
async fn test_byte_prewarm_reopens_serialized_groups(
    #[case] with_position: bool,
    #[case] chunk_rows: usize,
    #[case] concurrency: usize,
    #[case] budget: usize,
    #[case] concurrent_publication: bool,
) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let format = InvertedListFormatVersion::V3;
    let mut builder =
        InnerBuilder::new_with_format_version(0, true, TokenSetFormat::default(), format);
    let mut doc_id = 0u32;
    let mut expected = Vec::new();
    for token in 0..12u32 {
        builder.tokens.get_or_add(&format!("term{token}"));
        let mut posting =
            PostingListBuilder::new_with_posting_tail_codec(true, format.posting_tail_codec());
        let mut rows = Vec::new();
        for _ in 0..=token % 4 {
            posting.add(doc_id, PositionRecorder::Position(vec![1, 3].into()));
            builder.docs.append(doc_id as u64, 2);
            rows.push((doc_id as u64, 2));
            doc_id += 1;
        }
        builder.posting_lists.push(posting);
        expected.push(rows);
    }
    builder.write(store.as_ref()).await.unwrap();
    let file = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let backend = Arc::new(SerializedPostingCache {
        write_barrier: concurrent_publication.then(|| Arc::new(tokio::sync::Barrier::new(2))),
        ..Default::default()
    });
    let cache = LanceCache::with_backend(backend.clone());
    let mut reader = PostingListReader::try_new(file.clone(), &cache)
        .await
        .unwrap();
    reader.modern_num_docs = Some(doc_id as usize);

    // Populate an old token-count entry before changing the policy. Its key
    // must not alias any of the smaller byte ranges in the same cache.
    reader.grouping = PostingGrouping::SyntheticFixed { group_size: 128 };
    reader
        .posting_list(0, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    reader.grouping = PostingGrouping::byte_bounded(budget);
    tokio::time::timeout(
        std::time::Duration::from_secs(1),
        reader.prewarm_posting_lists_chunked(with_position, Some(chunk_rows), concurrency),
    )
    .await
    .expect("prewarm must drive independent chunk publications concurrently")
    .unwrap();
    let ranges: Vec<_> = (0..12)
        .map(|token| reader.group_range_for_token(token).unwrap())
        .collect();
    if budget > 1 {
        assert!(ranges.iter().any(|(start, end)| end - start > 1));
    } else {
        assert!(ranges.iter().all(|(start, end)| end - start == 1));
    }
    assert!(ranges.iter().all(|(start, end)| end - start < 12));
    assert!(
        cache
            .get_with_key(&posting_list_group_cache_key(0, 12, reader.has_impacts))
            .await
            .is_some()
    );

    // Recover the byte directory from encoded cache bytes, as after restart.
    let key = PostingGroupBoundariesKey {
        max_bytes: budget,
        token_count: 12,
    };
    let bounds = cache.get_with_key(&key).await.unwrap();
    let expected_ends = bounds.ends.clone();
    drop(bounds);
    drop(reader);
    let mut reopened = PostingListReader::try_new(file, &cache).await.unwrap();
    reopened.grouping = PostingGrouping::byte_bounded(budget);
    reopened.grouping.restore(12, &cache).await;
    reopened.modern_num_docs = Some(doc_id as usize);
    reopened.ensure_metadata_loaded().await.unwrap();
    for token in 0..12u32 {
        assert_eq!(
            reopened.group_range_for_token(token),
            Some(ranges[token as usize])
        );
        let metrics = LocalMetricsCollector::default();
        let posting = reopened
            .posting_list_with_policy(
                token,
                with_position,
                &metrics,
                PostingReadPolicy::CacheAwareExact,
            )
            .await
            .unwrap();
        assert_eq!(
            posting
                .iter()
                .map(|(doc, freq, _)| (doc, freq))
                .collect::<Vec<_>>(),
            expected[token as usize]
        );
        assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 0);
        if with_position {
            for (_, _, positions) in posting.iter() {
                assert_eq!(positions.unwrap().collect::<Vec<_>>(), vec![1, 3]);
            }
        }
    }
    // A different read chunk size and concurrency must reconstruct identical
    // greedy boundaries, not duplicate groups based on I/O scheduling.
    reopened
        .prewarm_posting_lists_chunked(with_position, Some(2), 3)
        .await
        .unwrap();
    assert_eq!(cache.get_with_key(&key).await.unwrap().ends, expected_ends);

    // Rolling back to the old policy can still read the old cache entry.
    reopened.grouping = PostingGrouping::SyntheticFixed { group_size: 128 };
    let metrics = LocalMetricsCollector::default();
    let posting = reopened.posting_list(5, false, &metrics).await.unwrap();
    assert_eq!(
        posting
            .iter()
            .map(|(doc, freq, _)| (doc, freq))
            .collect::<Vec<_>>(),
        expected[5]
    );
    assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 0);
    // Losing only the directory keeps the old cold-read policy usable. The
    // persisted small groups remain harmless entries under their range keys.
    let directory_codec = CacheCodec::from_impl::<PostingGroupBoundaries>();
    backend
        .entries
        .lock()
        .await
        .retain(|_, (bytes, _)| directory_codec.deserialize(bytes).hit().is_none());
    reopened.grouping = PostingGrouping::byte_bounded(budget);
    reopened.grouping.restore(12, &cache).await;
    assert_eq!(reopened.group_range_for_token(5), Some((0, 12)));
    let posting = reopened
        .posting_list(5, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(
        posting
            .iter()
            .map(|(doc, freq, _)| (doc, freq))
            .collect::<Vec<_>>(),
        expected[5]
    );
}

#[rstest::rstest]
#[case::quick(Arc::new(QuickCacheBackend::with_capacity(1 << 20)))]
#[case::moka(Arc::new(MokaCacheBackend::with_capacity(1 << 20)))]
#[tokio::test]
async fn cached_fts_versions_release_posting_readers(
    #[case] backend: Arc<dyn lance_core::cache::CacheBackend>,
) {
    let tmpdir = TempObjDir::default();
    let metadata_cache = Arc::new(LanceCache::with_capacity(1 << 20));
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        metadata_cache.clone(),
    ));
    for (partition_id, row_id) in [(0, 100), (1, 200)] {
        let mut builder = InnerBuilder::new(partition_id, false, TokenSetFormat::default());
        builder.tokens.get_or_add("test");
        let mut posting = PostingListBuilder::new(false);
        posting.add(0, PositionRecorder::Count(1));
        builder.posting_lists.push(posting);
        builder.docs.append(row_id, 1);
        builder.write(store.as_ref()).await.unwrap();
    }
    write_test_metadata(&store, vec![0, 1], InvertedIndexParams::default()).await;

    let cache = LanceCache::with_backend(backend);
    let plugin = InvertedIndexPlugin;
    // Different namespaces model the UUIDs produced by repeated optimization.
    for version in 0..3 {
        let version_cache = cache.with_key_prefix(&version.to_string());
        let load_store = store.clone();
        let load_cache = version_cache.clone();
        let index = plugin
            .get_or_insert_in_cache(
                store.clone(),
                None,
                &version_cache,
                Box::pin(async move {
                    Ok(InvertedIndex::load(load_store, None, &load_cache).await?
                        as Arc<dyn ScalarIndex>)
                }),
            )
            .await
            .unwrap();
        let inverted = index.as_any().downcast_ref::<InvertedIndex>().unwrap();
        let mut readers = Vec::with_capacity(2);
        for partition in inverted.partitions.iter() {
            readers.push(Arc::downgrade(
                partition.inverted_list.reader.get().await.unwrap(),
            ));
        }
        inverted.prewarm().await.unwrap();
        drop(index);
        assert!(
            readers.iter().all(|reader| reader.upgrade().is_none()),
            "cached FTS version {version} retained a posting reader after its request ended"
        );

        // Exercise both the same binding and a new request's binding. Neither
        // may publish its live readers into the long-lived cache entry.
        for request_store in [
            store.clone(),
            Arc::new(LanceIndexStore::new(
                Storage::local().into(),
                tmpdir.clone(),
                metadata_cache.clone(),
            )),
        ] {
            let index = plugin
                .get_or_insert_in_cache(
                    request_store.clone(),
                    None,
                    &version_cache,
                    Box::pin(async { panic!("warm FTS state must not reload") }),
                )
                .await
                .unwrap();
            let inverted = index.as_any().downcast_ref::<InvertedIndex>().unwrap();
            readers.clear();
            for partition in inverted.partitions.iter() {
                readers.push(Arc::downgrade(
                    partition.inverted_list.reader.get().await.unwrap(),
                ));
            }
            let (mut row_ids, scores) = inverted
                .bm25_search(
                    Arc::new(Tokens::new(vec!["test".to_owned()], DocType::Text)),
                    Arc::new(FtsSearchParams::new().with_limit(Some(10))),
                    Operator::Or,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    None,
                )
                .await
                .unwrap();
            row_ids.sort_unstable();
            assert_eq!(row_ids, vec![100, 200]);
            assert!(scores.iter().all(|score| *score > 0.0));
            plugin
                .put_in_cache(request_store.clone(), &version_cache, index.clone())
                .await
                .unwrap();
            drop(index);
            assert!(readers.iter().all(|reader| reader.upgrade().is_none()));
            let index = plugin
                .get_from_cache(request_store, None, &version_cache)
                .await
                .unwrap()
                .expect("reader-free state must survive after its live handle is dropped");
            let inverted = index.as_any().downcast_ref::<InvertedIndex>().unwrap();
            let reader = Arc::downgrade(
                inverted.partitions[0]
                    .inverted_list
                    .reader
                    .get()
                    .await
                    .unwrap(),
            );
            drop(index);
            assert!(reader.upgrade().is_none());
        }
    }
    assert!(
        cache.size().await >= 3,
        "the version states must remain cached"
    );
    assert!(cache.size_bytes().await <= 1 << 20);
}

/// Resident probes are optional for custom and persistent cache backends.
#[derive(Debug)]
struct CacheWithoutResidentProbe(QuickCacheBackend);

#[async_trait]
impl CacheBackend for CacheWithoutResidentProbe {
    async fn get(&self, key: &InternalCacheKey, codec: Option<CacheCodec>) -> Option<CacheEntry> {
        self.0.get(key, codec).await
    }

    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size: usize,
        codec: Option<CacheCodec>,
    ) {
        self.0.insert(key, entry, size, codec).await;
    }

    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: BoxFuture<'a, Result<(CacheEntry, usize)>>,
        codec: Option<CacheCodec>,
    ) -> Result<(CacheEntry, bool)> {
        self.0.get_or_insert(key, loader, codec).await
    }

    async fn clear(&self) {
        self.0.clear().await;
    }

    async fn num_entries(&self) -> usize {
        self.0.num_entries().await
    }

    async fn size_bytes(&self) -> usize {
        self.0.size_bytes().await
    }
}

#[tokio::test]
async fn test_posting_cache_conflict_across_partitions() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    // Create first partition with one token and posting list length 1
    let mut builder1 = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder1.tokens.get_or_add("test");
    builder1.posting_lists.push(PostingListBuilder::new(false));
    builder1.posting_lists[0].add(0, PositionRecorder::Count(1));
    builder1.docs.append(100, 1); // row_id=100, num_tokens=1
    builder1.write(store.as_ref()).await.unwrap();

    // Create second partition with one token and posting list length 4
    let mut builder2 = InnerBuilder::new(1, false, TokenSetFormat::default());
    builder2.tokens.get_or_add("test"); // Use same token to test cache prefix fix
    builder2.posting_lists.push(PostingListBuilder::new(false));
    builder2.posting_lists[0].add(0, PositionRecorder::Count(2));
    builder2.posting_lists[0].add(1, PositionRecorder::Count(1));
    builder2.posting_lists[0].add(2, PositionRecorder::Count(3));
    builder2.posting_lists[0].add(3, PositionRecorder::Count(1));
    builder2.docs.append(200, 2); // row_id=200, num_tokens=2
    builder2.docs.append(201, 1); // row_id=201, num_tokens=1
    builder2.docs.append(202, 3); // row_id=202, num_tokens=3
    builder2.docs.append(203, 1); // row_id=203, num_tokens=1
    builder2.write(store.as_ref()).await.unwrap();

    // Create metadata file with both partitions
    let metadata = std::collections::HashMap::from_iter(vec![
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0u64, 1u64]).unwrap(),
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

    // Load the inverted index
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();

    // Verify the index structure
    assert_eq!(index.partitions.len(), 2);
    assert_eq!(index.partitions[0].tokens.len(), 1);
    assert_eq!(index.partitions[1].tokens.len(), 1);

    // Verify the partitions were loaded correctly

    // Verify posting list lengths (note: partition order may differ from creation order).
    // `posting_len_for_token` works for both legacy and v2 layouts without
    // forcing the V2-only bulk metadata load.
    let pl_0_0 = index.partitions[0]
        .inverted_list
        .posting_len_for_token(0, None)
        .await
        .unwrap();
    let pl_1_0 = index.partitions[1]
        .inverted_list
        .posting_len_for_token(0, None)
        .await
        .unwrap();
    if index.partitions[0].id() == 0 {
        assert_eq!(pl_0_0, 1);
        assert_eq!(pl_1_0, 4);
        assert_eq!(index.partitions[0].docs.len(), 1);
        assert_eq!(index.partitions[1].docs.len(), 4);
    } else {
        assert_eq!(pl_0_0, 4);
        assert_eq!(pl_1_0, 1);
        assert_eq!(index.partitions[0].docs.len(), 4);
        assert_eq!(index.partitions[1].docs.len(), 1);
    }

    // Prewarm the inverted index (this loads posting lists into cache)
    index.prewarm().await.unwrap();
    let diagnostics = cache.diagnostics();
    let warm = &diagnostics.activity.warm;
    assert!(warm.attempts > 0);
    assert!(warm.loads_succeeded > 0);
    assert!(warm.load_bytes > 0);

    let tokens = Arc::new(Tokens::new(vec!["test".to_string()], DocType::Text));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let prefilter = Arc::new(NoFilter);
    let metrics = Arc::new(NoOpMetricsCollector);

    let (row_ids, scores) = index
        .bm25_search(tokens, params, Operator::Or, prefilter, metrics, None)
        .await
        .unwrap();

    // Verify that we got search results
    // Expected to find 5 documents: 1 from first partition, 4 from second partition
    assert_eq!(row_ids.len(), 5, "row_ids: {:?}", row_ids);
    assert!(!row_ids.is_empty(), "Should find at least some documents");
    assert_eq!(row_ids.len(), scores.len());

    // All scores should be positive since all documents contain the search token
    for &score in &scores {
        assert!(score > 0.0, "All scores should be positive");
    }

    // Check that we got results from both partitions
    assert!(
        row_ids.contains(&100),
        "Should contain row_id from partition 0"
    );
    assert!(
        row_ids.iter().any(|&id| id >= 200),
        "Should contain row_id from partition 1"
    );
}

#[tokio::test]
async fn test_modern_prewarm_packs_group_with_shared_posting_buffer() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder.tokens.get_or_add("alpha");
    builder.tokens.get_or_add("beta");
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists.push(PostingListBuilder::new(false));
    // `alpha` spans two blocks (> LEGACY_BLOCK_SIZE), so it retains shared
    // group-level lazy state; `beta` fits in a single block and stays inline.
    let alpha_docs = LEGACY_BLOCK_SIZE as u32 + 2;
    for doc_id in 0..alpha_docs {
        builder.posting_lists[0].add(doc_id, PositionRecorder::Count((doc_id % 5) + 1));
        builder.docs.append(100 + doc_id as u64, (doc_id % 7) + 1);
    }
    builder.posting_lists[1].add(alpha_docs, PositionRecorder::Count(3));
    builder.posting_lists[1].add(alpha_docs + 1, PositionRecorder::Count(4));
    builder.docs.append(100 + alpha_docs as u64, 3);
    builder.docs.append(100 + alpha_docs as u64 + 1, 4);
    builder.write(store.as_ref()).await.unwrap();

    let metadata = std::collections::HashMap::from_iter(vec![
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

    let cache = Arc::new(LanceCache::with_capacity(64 * 1024));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();
    let inverted_list = &index.partitions[0].inverted_list;
    assert!(
        !inverted_list.is_legacy_layout(),
        "test should use modern posting layout"
    );
    assert!(
        inverted_list.has_impacts,
        "modern posting fixture should include impact skip data"
    );

    inverted_list.prewarm_posting_lists(false, 2).await.unwrap();

    // The two tokens land in a single cache group [0, 2) (issue
    // #7040); both postings are read out of that group entry.
    let (start, end) = inverted_list.group_range_for_token(0).unwrap();
    let group = inverted_list
        .index_cache
        .get_with_key(&posting_list_group_cache_key(
            start,
            end,
            inverted_list.has_impacts,
        ))
        .await
        .unwrap();

    assert!(
        group.is_packed(),
        "no-position prewarm should pack v2 groups"
    );
    assert!(
        group.needs_external_metadata(),
        "prewarmed packed groups must not duplicate reader score/length metadata"
    );
    // Prewarm validation must not eagerly warm multi-block lazy state, and
    // single-block `beta` must not occupy a multi-block state slot.
    let PostingListGroupStorage::Packed(packed) = &group.storage else {
        panic!("expected packed group");
    };
    let multi = packed
        .multi_block_states
        .as_ref()
        .expect("multi-block alpha must allocate multi_block_states");
    assert_eq!(multi.slots.as_ref(), &[0]);
    assert!(
        multi.first_docs[0].get().is_none(),
        "prewarm must not eagerly decode block heads"
    );
    assert!(
        multi.impacts.as_ref().unwrap()[0].get().is_none(),
        "prewarm validation must not eagerly construct ImpactSkipData"
    );
    assert!(
        !packed
            .single_block_impact_cache
            .as_ref()
            .expect("single-block beta must attach lazy bounded impact cache")
            .is_initialized(),
        "prewarm validation must not eagerly allocate single-block impact cache buckets"
    );

    let (alpha_score, alpha_len) = inverted_list.bulk_metadata_for_token(0);
    let PostingList::Compressed(alpha) = group
        .posting_list(0, alpha_score, alpha_len)
        .unwrap()
        .unwrap()
    else {
        panic!("expected compressed posting list for token 0");
    };
    let PostingList::Compressed(alpha_again) = group
        .posting_list(0, alpha_score, alpha_len)
        .unwrap()
        .unwrap()
    else {
        panic!("expected compressed posting list for repeated token 0 access");
    };
    let (beta_score, beta_len) = inverted_list.bulk_metadata_for_token(1);
    let PostingList::Compressed(beta) = group
        .posting_list(1, beta_score, beta_len)
        .unwrap()
        .unwrap()
    else {
        panic!("expected compressed posting list for token 1");
    };
    let PostingList::Compressed(beta_again) = group
        .posting_list(1, beta_score, beta_len)
        .unwrap()
        .unwrap()
    else {
        panic!("expected compressed posting list for repeated token 1 access");
    };

    assert!(
        alpha.impacts.is_some() && beta.impacts.is_some(),
        "packed prewarm must preserve impact skip data for multi- and single-block terms"
    );
    assert!(
        alpha
            .impacts
            .as_ref()
            .unwrap()
            .shares_derived_state_with(alpha_again.impacts.as_ref().unwrap()),
        "repeated multi-block packed slot access must share decoded impact state"
    );
    assert!(
        alpha.shares_first_docs_with(&alpha_again),
        "repeated multi-block packed slot access must share decoded block heads"
    );
    assert_eq!(
        alpha.block_first_docs().as_ptr(),
        alpha_again.block_first_docs().as_ptr(),
        "multi-block packed block heads should be decoded only once per slot"
    );
    assert_eq!(beta.block_first_docs(), &[alpha_docs]);
    assert_eq!(beta_again.block_first_docs(), &[alpha_docs]);
    assert!(
        !beta.shares_first_docs_with(&beta_again),
        "single-block packed slots use inline block heads with zero shared group state"
    );
    assert_eq!(
        alpha.blocks.values().as_ptr(),
        beta.blocks.values().as_ptr(),
        "packed posting views should share the group's values buffer"
    );
}

#[tokio::test]
async fn test_packed_group_validate_modern_doc_ids_rejects_out_of_range_without_warming_impacts() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder.tokens.get_or_add("multi");
    builder.tokens.get_or_add("single");
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists.push(PostingListBuilder::new(false));
    let doc_count = LEGACY_BLOCK_SIZE as u32 + 5;
    for doc_id in 0..doc_count {
        builder.posting_lists[0].add(doc_id, PositionRecorder::Count(1));
        builder.docs.append(1000 + doc_id as u64, 1);
    }
    builder.posting_lists[1].add(doc_count - 2, PositionRecorder::Count(1));
    builder.posting_lists[1].add(doc_count - 1, PositionRecorder::Count(1));
    builder.write(store.as_ref()).await.unwrap();

    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let cache = LanceCache::with_capacity(1 << 20);
    let mut posting_reader = PostingListReader::try_new(reader, &cache).await.unwrap();
    posting_reader.modern_num_docs = Some(doc_count as usize);
    posting_reader
        .prewarm_posting_lists(false, 1)
        .await
        .unwrap();
    let (start, end) = posting_reader.group_range_for_token(0).unwrap();
    let group = posting_reader
        .index_cache
        .get_with_key(&posting_list_group_cache_key(
            start,
            end,
            posting_reader.has_impacts,
        ))
        .await
        .unwrap();
    let lengths = [doc_count, 2];

    group
        .validate_modern_doc_ids(0, Some(&lengths), doc_count as usize)
        .unwrap();
    let err = group
        .validate_modern_doc_ids(0, Some(&lengths), (doc_count - 1) as usize)
        .unwrap_err();
    assert!(
        err.to_string().contains("contains DocId"),
        "expected out-of-range DocId error, got: {err}"
    );
    let PostingListGroupStorage::Packed(packed) = &group.storage else {
        panic!("expected packed group");
    };
    let multi = packed.multi_block_states.as_ref().unwrap();
    assert!(multi.first_docs[0].get().is_none());
    assert!(multi.impacts.as_ref().unwrap()[0].get().is_none());
    assert!(
        !packed
            .single_block_impact_cache
            .as_ref()
            .unwrap()
            .is_initialized()
    );
}

#[tokio::test]
async fn test_packed_prewarm_groups_do_not_retain_the_full_chunk() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    for token_id in 0..4u32 {
        builder.tokens.get_or_add(&format!("t{token_id}"));
        let mut posting = PostingListBuilder::new(false);
        // Use df=2 (sorted doc IDs) so the prewarm groups exercise multi-doc `Packed` Arrow
        // buffer sharing (singletons use `Compact`, covered by dedicated tests).
        let d0 = token_id;
        let d1 = (token_id + 1) % 4;
        posting.add(d0.min(d1), PositionRecorder::Count(1));
        posting.add(d0.max(d1), PositionRecorder::Count(1));
        builder.posting_lists.push(posting);
        builder.docs.append(1000 + token_id as u64, 1);
    }
    builder.write(store.as_ref()).await.unwrap();

    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let cache = LanceCache::with_capacity(1 << 20);
    let mut posting_reader = PostingListReader::try_new(reader, &cache).await.unwrap();
    posting_reader.grouping = PostingGrouping::SyntheticFixed { group_size: 2 };

    assert_eq!(
        posting_reader
            .prewarm_posting_lists_chunked(false, Some(4), 1)
            .await
            .unwrap(),
        1,
        "the test must read both groups in one prewarm chunk"
    );

    let first_group = posting_reader
        .index_cache
        .get_with_key(&posting_list_group_cache_key(
            0,
            2,
            posting_reader.has_impacts,
        ))
        .await
        .unwrap();
    let second_group = posting_reader
        .index_cache
        .get_with_key(&posting_list_group_cache_key(
            2,
            4,
            posting_reader.has_impacts,
        ))
        .await
        .unwrap();
    let (first_score, first_len) = posting_reader.bulk_metadata_for_token(0);
    let PostingList::Compressed(first) = first_group
        .posting_list(0, first_score, first_len)
        .unwrap()
        .unwrap()
    else {
        panic!("expected compressed posting list in first group");
    };
    let (neighbor_score, neighbor_len) = posting_reader.bulk_metadata_for_token(1);
    let PostingList::Compressed(first_neighbor) = first_group
        .posting_list(1, neighbor_score, neighbor_len)
        .unwrap()
        .unwrap()
    else {
        panic!("expected compressed posting list in first group");
    };
    let (second_score, second_len) = posting_reader.bulk_metadata_for_token(2);
    let PostingList::Compressed(second) = second_group
        .posting_list(0, second_score, second_len)
        .unwrap()
        .unwrap()
    else {
        panic!("expected compressed posting list in second group");
    };

    assert_eq!(
        first.blocks.values().as_ptr(),
        first_neighbor.blocks.values().as_ptr(),
        "postings in one group should share the group's values buffer"
    );
    assert_ne!(
        first.blocks.values().as_ptr(),
        second.blocks.values().as_ptr(),
        "each group must own a compact buffer instead of retaining the full chunk"
    );
}

#[test]
fn test_prewarm_chunk_ranges_preserve_group_boundaries() {
    let grouping = PostingGrouping::SyntheticFixed { group_size: 4 };
    assert_eq!(
        prewarm_chunk_ranges(&grouping, 13, 5),
        vec![(0, 4), (4, 8), (8, 13)],
        "grouped chunks may contain multiple groups but must never split one"
    );
    assert_eq!(
        prewarm_chunk_ranges(&PostingGrouping::None, 13, 5),
        vec![(0, 5), (5, 10), (10, 13)],
        "ungrouped chunk ranges should use plain token ranges"
    );
}

#[test]
fn test_synthetic_grouping_preserves_fixed_boundaries() {
    let grouping = PostingGrouping::SyntheticFixed { group_size: 4 };
    assert_eq!(
        grouping.range_for_token(5, 10),
        Some((4, 8)),
        "synthetic token groups should be fixed-size ranges"
    );
    assert_eq!(
        grouping.range_for_token(9, 10),
        Some((8, 10)),
        "the final synthetic group should end at token_count"
    );
    assert_eq!(
        prewarm_chunk_ranges(&grouping, 10, 6),
        vec![(0, 4), (4, 10)],
        "prewarm chunks may contain multiple synthetic groups but must not split one"
    );
    assert_eq!(
        grouping.ranges_for_chunk(4, 10, 10),
        vec![(4, 8), (8, 10)],
        "publish selection should enumerate synthetic groups in a chunk"
    );
}

/// Prewarming a large partition in multiple chunks must end up holding exactly the
/// same per-token posting lists (doc ids and frequencies) as the whole-file path.
/// Parametrized over layout: the legacy-v1 chunk path rebases global offsets to
/// chunk-local rows, while the modern one-row-per-token path covers both
/// legacy-sized v2 and 256-doc v3 posting blocks.
#[rstest::rstest]
#[case::v1(InvertedListFormatVersion::V1, LEGACY_BLOCK_SIZE)]
#[case::v2(InvertedListFormatVersion::V2, LEGACY_BLOCK_SIZE)]
#[case::v3(InvertedListFormatVersion::V3, 256)]
#[tokio::test]
async fn test_prewarm_streams_in_chunks_preserves_content(
    #[case] format_version: InvertedListFormatVersion,
    #[case] block_size: usize,
) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    // One partition with enough tokens to span multiple runtime synthetic
    // groups and several docs per token.
    let num_tokens = TEST_GROUP_TOKENS as u32 + 4;
    const DOCS_PER_TOKEN: u32 = 3;
    let posting_tail_codec = format_version.posting_tail_codec();
    let mut builder = InnerBuilder::new_with_format_version_and_block_size(
        0,
        false,
        TokenSetFormat::default(),
        format_version,
        block_size,
    );
    // expected[token] = [(doc_id, frequency)] in stored (doc-id) order.
    let mut expected: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut doc_id = 0u64;
    for t in 0..num_tokens {
        builder.tokens.get_or_add(&format!("tok_{t:03}"));
        let mut posting = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false,
            posting_tail_codec,
            block_size,
        );
        let mut docs = Vec::new();
        for _ in 0..DOCS_PER_TOKEN {
            posting.add(doc_id as u32, PositionRecorder::Count(1));
            builder.docs.append(doc_id, 1);
            docs.push((doc_id as u32, 1));
            doc_id += 1;
        }
        expected.push(docs);
        builder.posting_lists.push(posting);
    }
    builder.write(store.as_ref()).await.unwrap();

    let params = InvertedIndexParams::default()
        .block_size(block_size)
        .unwrap();
    let metadata = std::collections::HashMap::from_iter(vec![
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0u64]).unwrap(),
        ),
        ("params".to_owned(), serde_json::to_string(&params).unwrap()),
        (
            TOKEN_SET_FORMAT_KEY.to_owned(),
            TokenSetFormat::default().to_string(),
        ),
        (
            POSTING_TAIL_CODEC_KEY.to_owned(),
            posting_tail_codec.as_str().to_owned(),
        ),
        (
            FTS_FORMAT_VERSION_KEY.to_owned(),
            format_version.index_version().to_string(),
        ),
        (POSTING_BLOCK_SIZE_KEY.to_owned(), block_size.to_string()),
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
    let inverted_list = &index.partitions[0].inverted_list;
    assert_eq!(inverted_list.len(), num_tokens as usize);
    assert_eq!(inverted_list.block_size(), block_size);

    // Force a small target chunk. Since CHUNK_TOKENS is below the runtime
    // group size, synthetic group alignment should still split only at
    // group boundaries.
    const CHUNK_TOKENS: usize = 6;
    let chunk_count = inverted_list
        .prewarm_posting_lists_chunked(false, Some(CHUNK_TOKENS), 2)
        .await
        .unwrap();

    // (1) The partition was streamed in multiple chunks. The exact count is
    // group-alignment-dependent (chunks snap to whole groups), so just
    // require more than one.
    assert!(
        chunk_count > 1,
        "single partition must be streamed in more than one chunk, got {chunk_count}"
    );

    if block_size == 256 {
        let (start, end) = inverted_list.group_range_for_token(0).unwrap();
        let group = inverted_list
            .index_cache
            .get_with_key(&posting_list_group_cache_key(
                start,
                end,
                inverted_list.has_impacts,
            ))
            .await
            .expect("256-document blocks should populate the packed group cache");
        assert!(group.is_packed());
        let (max_score, length) = inverted_list.bulk_metadata_for_token(0);
        let PostingList::Compressed(posting) =
            group.posting_list(0, max_score, length).unwrap().unwrap()
        else {
            panic!("expected compressed posting list");
        };
        assert_eq!(posting.block_size, 256);
        assert!(
            posting.impacts.is_some(),
            "packed prewarm must preserve impact skip data"
        );
    }

    // (2) Correctness: every token's posting list round-trips with exactly
    // the doc ids and frequencies of the whole-file path.
    for token_id in 0..num_tokens {
        let actual = inverted_list
            .posting_list(token_id, false, &NoOpMetricsCollector)
            .await
            .unwrap()
            .iter()
            .map(|(doc_id, freq, _positions)| (doc_id as u32, freq))
            .collect::<Vec<_>>();
        assert_eq!(
            actual, expected[token_id as usize],
            "token {token_id} posting list mismatch after chunked prewarm"
        );
    }
}

/// With positions, chunked prewarm keeps position data separate from postings and
/// round-trip exact doc ids, frequencies, and positions across chunk boundaries.
#[rstest::rstest]
#[case::v2(InvertedListFormatVersion::V2)]
#[case::v3(InvertedListFormatVersion::V3)]
#[tokio::test]
async fn test_prewarm_streams_in_chunks_with_positions(
    #[case] format_version: InvertedListFormatVersion,
) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let posting_tail_codec = format_version.posting_tail_codec();
    let num_tokens = TEST_GROUP_TOKENS as u32 + 4;
    const DOCS_PER_TOKEN: u32 = 3;
    let mut builder =
        InnerBuilder::new_with_format_version(0, true, TokenSetFormat::default(), format_version);
    // expected[token] = [(doc_id, frequency, positions)].
    let mut expected: Vec<Vec<(u32, u32, Vec<u32>)>> = Vec::new();
    let mut doc_id = 0u64;
    for t in 0..num_tokens {
        builder.tokens.get_or_add(&format!("tok_{t:03}"));
        let mut posting = PostingListBuilder::new_with_posting_tail_codec(true, posting_tail_codec);
        let mut docs = Vec::new();
        for _ in 0..DOCS_PER_TOKEN {
            let positions = vec![t % 3, t % 3 + 2, t % 3 + 5];
            posting.add(
                doc_id as u32,
                PositionRecorder::Position(positions.clone().into()),
            );
            builder.docs.append(doc_id, positions.len() as u32);
            docs.push((doc_id as u32, positions.len() as u32, positions));
            doc_id += 1;
        }
        expected.push(docs);
        builder.posting_lists.push(posting);
    }
    builder.write(store.as_ref()).await.unwrap();

    let metadata = std::collections::HashMap::from_iter(vec![
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0u64]).unwrap(),
        ),
        (
            "params".to_owned(),
            serde_json::to_string(
                &InvertedIndexParams::default()
                    .with_position(true)
                    .format_version(format_version),
            )
            .unwrap(),
        ),
        (
            TOKEN_SET_FORMAT_KEY.to_owned(),
            TokenSetFormat::default().to_string(),
        ),
        (
            POSTING_TAIL_CODEC_KEY.to_owned(),
            posting_tail_codec.as_str().to_owned(),
        ),
        (
            POSITIONS_LAYOUT_KEY.to_owned(),
            POSITIONS_LAYOUT_SHARED_STREAM_V2.to_owned(),
        ),
        (
            POSITIONS_CODEC_KEY.to_owned(),
            PositionStreamCodec::PackedDelta.as_str().to_owned(),
        ),
    ]);
    let mut writer = store
        .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
        .await
        .unwrap();
    writer.finish_with_metadata(metadata).await.unwrap();

    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        CacheWithoutResidentProbe(QuickCacheBackend::with_capacity(1 << 20)),
    )));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();
    let inverted_list = &index.partitions[0].inverted_list;

    const CHUNK_TOKENS: usize = 5;
    let chunk_count = inverted_list
        .prewarm_posting_lists_chunked(true, Some(CHUNK_TOKENS), 2)
        .await
        .unwrap();
    assert!(
        chunk_count > 1,
        "partition must be streamed in more than one chunk, got {chunk_count}"
    );

    for token_id in 0..num_tokens {
        // The prewarmed posting cache entry is positions-free.
        let (start, end) = inverted_list.group_range_for_token(token_id).unwrap();
        let group = inverted_list
            .index_cache
            .get_with_key(&posting_list_group_cache_key(
                start,
                end,
                inverted_list.has_impacts,
            ))
            .await
            .unwrap();
        let slot = (token_id - start) as usize;
        assert!(group.is_packed());
        let (max_score, length) = inverted_list.bulk_metadata_for_token(token_id);
        assert!(
            !group
                .posting_list(slot, max_score, length)
                .unwrap()
                .unwrap()
                .has_position(),
            "token {token_id} posting cache entry must be positions-free after prewarm"
        );

        let metrics = LocalMetricsCollector::default();
        inverted_list
            .read_positions(token_id, &metrics)
            .await
            .unwrap();
        assert_eq!(metrics.index_cache_hits(), 1);
        assert_eq!(metrics.index_cache_misses(), 0);
        assert!(!group.needs_external_metadata());

        // Full content round-trips with positions supplied by their per-term cache entries.
        let actual = inverted_list
            .posting_list(token_id, true, &NoOpMetricsCollector)
            .await
            .unwrap()
            .iter()
            .map(|(doc_id, freq, positions)| {
                (doc_id as u32, freq, positions.unwrap().collect::<Vec<_>>())
            })
            .collect::<Vec<_>>();
        assert_eq!(
            actual, expected[token_id as usize],
            "token {token_id} posting list / positions mismatch after chunked prewarm"
        );
    }
    let before_readiness = cache.diagnostics().activity;
    assert_eq!(
        inverted_list.prewarm_readiness_status(true).await,
        (true, Some(true)),
        "active post-prewarm verification must not treat an unavailable probe as absence"
    );
    let after_readiness = cache.diagnostics().activity;
    assert_eq!(
        (
            after_readiness.hits - after_readiness.warm.hits,
            after_readiness.misses,
            after_readiness.loads_started
        ),
        (
            before_readiness.hits - before_readiness.warm.hits,
            before_readiness.misses,
            before_readiness.loads_started
        ),
        "active verification is prewarm work and must not count demand activity"
    );
    assert!(
        after_readiness.warm.attempts > before_readiness.warm.attempts
            && after_readiness.warm.hits > before_readiness.warm.hits,
        "active verification must read through a temporary warm handle"
    );
    assert_eq!(
        inverted_list.prewarm_residency_status(true).await,
        (false, Some(false)),
        "a backend without a resident probe cannot prove diagnostic residency"
    );

    let probe_cache = Arc::new(LanceCache::with_backend(Arc::new(
        QuickCacheBackend::with_capacity(1 << 20),
    )));
    let probe_index = InvertedIndex::load(store, None, probe_cache.as_ref())
        .await
        .unwrap();
    let probe_inverted_list = &probe_index.partitions[0].inverted_list;
    probe_inverted_list
        .prewarm_posting_lists_chunked(true, Some(CHUNK_TOKENS), 2)
        .await
        .unwrap();
    let before = probe_cache.diagnostics().activity;
    assert_eq!(
        probe_inverted_list.prewarm_residency_status(true).await,
        (true, Some(true))
    );
    let after = probe_cache.diagnostics().activity;
    assert_eq!(
        (after.hits, after.misses),
        (before.hits, before.misses),
        "residency diagnostics must not record lookups"
    );
    assert_eq!(
        (
            after.loads_started,
            after.warm.attempts,
            after.warm.loads_succeeded
        ),
        (
            before.loads_started,
            before.warm.attempts,
            before.warm.loads_succeeded
        ),
        "residency diagnostics must not record load or warm activity"
    );
}

#[rstest::rstest]
#[case::postings(false)]
#[case::positions(true)]
#[tokio::test]
async fn test_prewarm_restores_metadata_after_persistent_posting_pressure(
    #[case] with_position: bool,
) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let params = InvertedIndexParams::default()
        .with_position(with_position)
        .format_version(InvertedListFormatVersion::V3);
    let format = params.resolved_format_version();
    for partition_id in 0..4_u64 {
        let mut builder = InnerBuilder::new_with_format_version(
            partition_id,
            with_position,
            TokenSetFormat::default(),
            format,
        );
        builder.tokens.get_or_add(&format!("token_{partition_id}"));
        let mut posting = PostingListBuilder::new_with_posting_tail_codec(
            with_position,
            format.posting_tail_codec(),
        );
        for doc_id in 0..64_u32 {
            let positions = if with_position {
                PositionRecorder::Position(vec![0].into())
            } else {
                PositionRecorder::Count(1)
            };
            posting.add(doc_id, positions);
            builder.docs.append(partition_id * 1_000 + doc_id as u64, 1);
        }
        builder.posting_lists.push(posting);
        builder.write(store.as_ref()).await.unwrap();
    }
    write_test_metadata(&store, (0..4).collect(), params).await;
    let backend = Arc::new(SerializedPostingCache {
        metadata: Some(QuickCacheBackend::with_capacity(64 * 1024)),
        ..Default::default()
    });
    let cache = Arc::new(LanceCache::with_backend(backend.clone()));
    let index = InvertedIndex::load(store, None, cache.as_ref())
        .await
        .unwrap();
    let options = FtsPrewarmOptions {
        with_position,
        ..Default::default()
    };
    for attempt in 0..2 {
        if attempt != 0 {
            backend.metadata.as_ref().unwrap().clear().await;
        }
        let result = index.prewarm_with_options_result(&options).await.unwrap();
        assert!(result.fully_resident);
        assert!(index.partitions.iter().all(|part| part.docs.query_ready()));
        let promotions = backend.promotions.load(Ordering::Relaxed);
        assert!(
            index
                .prewarm_residency_result(with_position)
                .await
                .fully_resident
        );
        assert_eq!(backend.promotions.load(Ordering::Relaxed), promotions);
        assert!(index.partitions.iter().all(|part| part.docs.query_ready()));
        assert!(backend.metadata.as_ref().unwrap().size_bytes().await <= 64 * 1024);
    }
    backend.entries.lock().await.clear();
    assert!(
        !index
            .prewarm_residency_result(with_position)
            .await
            .fully_resident
    );
}

#[tokio::test]
async fn test_strict_modern_prewarm_fails_when_index_cache_cannot_hold_all_partitions() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let params = InvertedIndexParams::default().format_version(InvertedListFormatVersion::V2);
    let format_version = params.resolved_format_version();
    let partition_count = 6_u64;
    let docs_per_partition = 512_u32;

    for partition_id in 0..partition_count {
        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            partition_id,
            false,
            TokenSetFormat::default(),
            format_version,
            params.posting_block_size(),
        );
        builder.tokens.get_or_add(&format!("token_{partition_id}"));
        let mut posting = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false,
            format_version.posting_tail_codec(),
            params.posting_block_size(),
        );
        for doc_id in 0..docs_per_partition {
            posting.add(doc_id, PositionRecorder::Count(1));
            builder
                .docs
                .append(partition_id * 1_000_000 + doc_id as u64, 1);
        }
        builder.posting_lists.push(posting);
        builder.write(store.as_ref()).await.unwrap();
    }
    write_test_metadata(&store, (0..partition_count).collect(), params).await;

    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        QuickCacheBackend::with_capacity(8 * 1024),
    )));
    let index = InvertedIndex::load(store, None, cache.as_ref())
        .await
        .unwrap();

    let err = index
        .prewarm_with_options(&FtsPrewarmOptions::default())
        .await
        .unwrap_err();
    let err = err.to_string();
    assert!(err.contains("partition(s) are not fully resident"));
    assert!(err.contains("resident row-address projection"));
    assert!(
        index
            .partitions
            .iter()
            .any(|partition| !partition.docs.query_ready()),
        "strict prewarm should fail because at least one partition lost query-ready state"
    );
    assert!(
        index
            .partitions
            .iter()
            .all(|partition| partition.inverted_list.modern_posting_validation_ready()),
        "posting validation should complete; the strict failure should be the final residency postcondition"
    );
    assert!(
        index.partitions.iter().any(|partition| {
            let docs = partition.docs.modern().unwrap();
            !docs.projection_resident()
        }),
        "at least one modern document projection should be non-resident"
    );

    let result = index
        .prewarm_with_options_result(&FtsPrewarmOptions::default().best_effort())
        .await
        .unwrap();
    assert!(!result.fully_resident);
    let diagnostics = result
        .diagnostics
        .expect("best-effort partial prewarm should report diagnostics");
    assert_eq!(diagnostics.partition_count, partition_count as usize);
    assert!(!diagnostics.failing_partitions.is_empty());
    assert!(
        diagnostics
            .failing_partitions
            .iter()
            .all(|partition| partition.posting_validation_ready),
        "best-effort should not suppress posting validation failures"
    );
}

#[derive(Default, Debug)]
struct ScopedIoCounters {
    token_opens: std::sync::atomic::AtomicUsize,
    posting_opens: std::sync::atomic::AtomicUsize,
    doc_opens: std::sync::atomic::AtomicUsize,
    posting_payload_reads: std::sync::atomic::AtomicUsize,
    posting_metadata_reads: std::sync::atomic::AtomicUsize,
    doc_length_reads: std::sync::atomic::AtomicUsize,
}

#[derive(Clone, Copy, Debug)]
enum ScopedFileKind {
    Posting,
    Docs,
    Other,
}

struct ScopedCountingReader {
    inner: Arc<dyn IndexReader>,
    counters: Arc<ScopedIoCounters>,
    kind: ScopedFileKind,
}

impl ScopedCountingReader {
    fn record_read(&self, projection: Option<&[&str]>) {
        match self.kind {
            ScopedFileKind::Posting => {
                let is_metadata_only = projection.is_some_and(|cols| {
                    !cols.is_empty()
                        && cols
                            .iter()
                            .all(|col| *col == LENGTH_COL || *col == MAX_SCORE_COL)
                });
                if is_metadata_only {
                    self.counters
                        .posting_metadata_reads
                        .fetch_add(1, Ordering::Relaxed);
                } else {
                    self.counters
                        .posting_payload_reads
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            ScopedFileKind::Docs => {
                let reads_lengths = projection.is_none_or(|cols| cols.contains(&NUM_TOKEN_COL));
                if reads_lengths {
                    self.counters
                        .doc_length_reads
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            ScopedFileKind::Other => {}
        }
    }
}

#[async_trait]
impl IndexReader for ScopedCountingReader {
    fn metadata_cache(&self) -> Option<lance_core::cache::WeakLanceCache> {
        self.inner.metadata_cache()
    }

    async fn try_prepare_binary_value(
        &self,
        column: &str,
        row: u64,
    ) -> Result<Option<Arc<dyn crate::scalar::IndexBinaryReader>>> {
        self.record_read(Some(&[column]));
        self.inner.try_prepare_binary_value(column, row).await
    }

    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
        self.record_read(None);
        self.inner.read_record_batch(n, batch_size).await
    }

    async fn read_record_batches(
        &self,
        batch_numbers: &[u64],
        batch_size: u64,
    ) -> Result<Vec<RecordBatch>> {
        self.record_read(None);
        self.inner
            .read_record_batches(batch_numbers, batch_size)
            .await
    }

    async fn read_record_batches_projected(
        &self,
        batch_numbers: &[u64],
        batch_size: u64,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        self.record_read(projection);
        self.inner
            .read_record_batches_projected(batch_numbers, batch_size, projection)
            .await
    }

    async fn read_global_buffer(&self, index: u32) -> Result<bytes::Bytes> {
        self.record_read(None);
        self.inner.read_global_buffer(index).await
    }

    async fn read_range(
        &self,
        range: std::ops::Range<usize>,
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        self.record_read(projection);
        self.inner.read_range(range, projection).await
    }

    async fn read_ranges(
        &self,
        ranges: &[std::ops::Range<usize>],
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        self.record_read(projection);
        self.inner.read_ranges(ranges, projection).await
    }

    async fn num_batches(&self, batch_size: u64) -> u32 {
        self.inner.num_batches(batch_size).await
    }

    fn num_rows(&self) -> usize {
        self.inner.num_rows()
    }

    fn schema(&self) -> &lance_core::datatypes::Schema {
        self.inner.schema()
    }

    fn file_size_bytes(&self) -> Option<u64> {
        self.inner.file_size_bytes()
    }
}

#[derive(Clone, Debug)]
struct ScopedCountingStore {
    inner: Arc<dyn IndexStore>,
    counters: Arc<ScopedIoCounters>,
    binding_id: usize,
    fail_file_io: Option<(&'static str, &'static str)>,
}

impl lance_core::deepsize::DeepSizeOf for ScopedCountingStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for ScopedCountingStore {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(self.clone())
    }

    fn is_same_storage_binding(&self, other: &dyn IndexStore) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| self.binding_id == other.binding_id)
    }

    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
    }

    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(io_priority),
            counters: self.counters.clone(),
            binding_id: self.binding_id,
            fail_file_io: self.fail_file_io,
        })
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(bytes),
            counters: self.counters.clone(),
            binding_id: self.binding_id,
            fail_file_io: self.fail_file_io,
        })
    }

    async fn new_index_file(
        &self,
        name: &str,
        schema: Arc<arrow_schema::Schema>,
    ) -> Result<Box<dyn crate::scalar::IndexWriter>> {
        self.inner.new_index_file(name, schema).await
    }

    async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
        if let Some((target_file, message)) = self.fail_file_io
            && name == target_file
        {
            return Err(Error::io(message));
        }
        let kind = if name.ends_with("_tokens.lance") {
            self.counters.token_opens.fetch_add(1, Ordering::Relaxed);
            ScopedFileKind::Other
        } else if name.ends_with("_invert.lance") {
            self.counters.posting_opens.fetch_add(1, Ordering::Relaxed);
            ScopedFileKind::Posting
        } else if name.ends_with("_docs.lance") {
            self.counters.doc_opens.fetch_add(1, Ordering::Relaxed);
            ScopedFileKind::Docs
        } else {
            ScopedFileKind::Other
        };
        let reader = self.inner.open_index_file(name).await?;
        Ok(Arc::new(ScopedCountingReader {
            inner: reader,
            counters: self.counters.clone(),
            kind,
        }))
    }

    async fn copy_index_file(
        &self,
        name: &str,
        dest_store: &dyn IndexStore,
    ) -> Result<crate::scalar::IndexFile> {
        self.inner.copy_index_file(name, dest_store).await
    }

    async fn copy_index_file_to(
        &self,
        name: &str,
        new_name: &str,
        dest_store: &dyn IndexStore,
    ) -> Result<crate::scalar::IndexFile> {
        self.inner
            .copy_index_file_to(name, new_name, dest_store)
            .await
    }

    async fn rename_index_file(
        &self,
        name: &str,
        new_name: &str,
    ) -> Result<crate::scalar::IndexFile> {
        self.inner.rename_index_file(name, new_name).await
    }

    async fn delete_index_file(&self, name: &str) -> Result<()> {
        self.inner.delete_index_file(name).await
    }

    async fn list_files_with_sizes(&self) -> Result<Vec<crate::scalar::IndexFile>> {
        self.inner.list_files_with_sizes().await
    }
}

#[tokio::test]
async fn test_partition_scoped_load_validation_and_persistent_ids() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let params = InvertedIndexParams::default().format_version(InvertedListFormatVersion::V2);
    let format_version = params.resolved_format_version();

    for partition_id in [2_u64, 5_u64, 9_u64] {
        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            partition_id,
            false,
            TokenSetFormat::default(),
            format_version,
            params.posting_block_size(),
        );
        builder.tokens.get_or_add("alpha");
        let mut posting = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false,
            format_version.posting_tail_codec(),
            params.posting_block_size(),
        );
        for doc_id in 0..8_u32 {
            posting.add(doc_id, PositionRecorder::Count(1));
            builder.docs.append(partition_id * 100 + doc_id as u64, 1);
        }
        builder.posting_lists.push(posting);
        builder.write(store.as_ref()).await.unwrap();
    }
    write_test_metadata(&store, vec![2, 5, 9], params).await;

    let cache = LanceCache::with_capacity(16 * 1024 * 1024);
    // Deduplicates, sorts ascending, and preserves persistent partition IDs (5, 9 — not 0, 1).
    let scoped = InvertedIndex::load(store.clone(), None, &cache)
        .with_partition_ids(vec![9, 5, 9])
        .await
        .unwrap();
    assert_eq!(scoped.partition_ids(), vec![5, 9]);
    assert_eq!(scoped.partition_count(), 2);

    // Rejects empty partition scope.
    let err = InvertedIndex::load(store.clone(), None, &cache)
        .with_partition_ids(Vec::<u64>::new())
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("at least one partition ID"),
        "unexpected error: {err}"
    );

    // Rejects unknown partition ID rather than silently widening.
    let err = InvertedIndex::load(store.clone(), None, &cache)
        .with_partition_ids(vec![5, 42])
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("partition 42 does not exist"),
        "unexpected error: {err}"
    );

    // Rejects unpartitioned store without metadata.lance.
    let empty_dir = TempObjDir::default();
    let empty_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        empty_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let err = InvertedIndex::load(empty_store, None, &cache)
        .with_partition_ids(vec![0])
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("metadata.lance"),
        "unexpected error: {err}"
    );
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "missing metadata.lance should report InvalidInput, got {err:?}"
    );

    // Preserves non-NotFound errors (e.g. transient IO/timeouts) on metadata.lance instead of
    // rewriting them into InvalidInput / NotSupported or masking them via legacy fallback on both
    // scoped (`Some`) and whole-segment (`None`) opens.
    #[derive(Debug)]
    struct NoopBatchRemapper;
    #[async_trait]
    impl lance_index_core::remapping::BatchRowIdRemapper for NoopBatchRemapper {
        async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
            Ok(row_ids.iter().copied().map(Some).collect())
        }
    }

    let failing_store: Arc<dyn IndexStore> = Arc::new(ScopedCountingStore {
        inner: store.clone(),
        counters: Arc::new(ScopedIoCounters::default()),
        binding_id: 99,
        fail_file_io: Some((METADATA_FILE, "simulated transient object store timeout")),
    });
    let noop_remapper: Arc<dyn lance_index_core::remapping::BatchRowIdRemapper> =
        Arc::new(NoopBatchRemapper);
    let assert_transient_io = |label: &str, err: Error| {
        assert!(
            matches!(err, Error::IO { .. }),
            "{label} should preserve Error::IO, got {err:?}"
        );
        assert!(
            err.to_string()
                .contains("simulated transient object store timeout"),
            "{label} should preserve injected timeout message, got {err}"
        );
    };

    assert_transient_io(
        "scoped load",
        InvertedIndex::load(failing_store.clone(), None, &cache)
            .with_partition_ids(vec![5])
            .await
            .unwrap_err(),
    );
    assert_transient_io(
        "unscoped load",
        InvertedIndex::load(failing_store.clone(), None, &cache)
            .await
            .unwrap_err(),
    );
    assert_transient_io(
        "scoped load_with_remapping",
        InvertedIndex::load_with_remapping(failing_store.clone(), None, &cache)
            .with_partition_ids(vec![5])
            .await
            .unwrap_err(),
    );
    assert_transient_io(
        "unscoped load_with_remapping(None)",
        InvertedIndex::load_with_remapping(failing_store.clone(), None, &cache)
            .await
            .unwrap_err(),
    );
    assert_transient_io(
        "unscoped load_with_remapping(Some)",
        InvertedIndex::load_with_remapping(failing_store, Some(noop_remapper.clone()), &cache)
            .await
            .unwrap_err(),
    );

    // Real 0.27.0 legacy FTS fixture with simulated S3 403 (non-NotFound) on missing
    // `metadata.lance`: unscoped loads without a batch remapper must probe root `tokens.lance`
    // and load cleanly, while V1 batch remapping returns `NotSupported` and partition-scoped
    // loads return `InvalidInput`.
    let legacy_fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../test_data/0.27.0/legacy_fts_index/_indices/14e07e1c-324a-4bae-bc3a-753ed66d41fc",
    );
    let legacy_obj_path = lance_io::storage::Path::from_filesystem_path(&legacy_fixture_path)
        .expect("valid legacy fixture path");
    let legacy_inner: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        legacy_obj_path,
        Arc::new(LanceCache::no_cache()),
    ));
    let legacy_403_store: Arc<dyn IndexStore> = Arc::new(ScopedCountingStore {
        inner: legacy_inner.clone(),
        counters: Arc::new(ScopedIoCounters::default()),
        binding_id: 100,
        fail_file_io: Some((METADATA_FILE, "403 AccessDenied: metadata.lance")),
    });

    let happy_tokens = Arc::new(Tokens::new(
        vec!["happy".to_owned()],
        crate::scalar::inverted::document_tokenizer::DocType::Text,
    ));
    let legacy_search_params = Arc::new(FtsSearchParams::default().with_limit(Some(10)));

    let legacy_plain = InvertedIndex::load(legacy_403_store.clone(), None, &cache)
        .await
        .expect("legacy index should load when missing metadata.lance returns 403");
    assert!(legacy_plain.is_legacy());
    let hits = legacy_plain
        .bm25_search_documents(
            happy_tokens.clone(),
            legacy_search_params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);

    let legacy_remap_none =
        InvertedIndex::load_with_remapping(legacy_403_store.clone(), None, &cache)
            .await
            .expect("legacy index should load_with_remapping(None) on 403 metadata.lance");
    assert!(legacy_remap_none.is_legacy());
    let hits_remap = legacy_remap_none
        .bm25_search_documents(
            happy_tokens,
            legacy_search_params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(hits_remap.len(), 1);

    let err =
        InvertedIndex::load_with_remapping(legacy_403_store.clone(), Some(noop_remapper), &cache)
            .await
            .unwrap_err();
    assert!(
        matches!(err, Error::NotSupported { .. }),
        "legacy index with batch remapper should return NotSupported, got {err:?}"
    );

    let err = InvertedIndex::load(legacy_403_store.clone(), None, &cache)
        .with_partition_ids(vec![0])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "scoped load on legacy index (403 metadata.lance) should return InvalidInput, got {err:?}"
    );
    let err = InvertedIndex::load_with_remapping(legacy_403_store, None, &cache)
        .with_partition_ids(vec![0])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "scoped load_with_remapping on legacy index (403 metadata.lance) should return InvalidInput, got {err:?}"
    );

    // On the same 0.27.0 legacy fixture, when `metadata.lance` legitimately returns NotFound
    // and reading the existing root `tokens.lance` hits a transient I/O timeout, both unscoped
    // loaders must propagate the token I/O error rather than swallowing it behind NotFound.
    let legacy_token_timeout_store: Arc<dyn IndexStore> = Arc::new(ScopedCountingStore {
        inner: legacy_inner,
        counters: Arc::new(ScopedIoCounters::default()),
        binding_id: 101,
        fail_file_io: Some((
            crate::scalar::inverted::TOKENS_FILE,
            "simulated transient tokens.lance timeout",
        )),
    });
    for (label, err) in [
        (
            "legacy load with tokens.lance timeout",
            InvertedIndex::load(legacy_token_timeout_store.clone(), None, &cache)
                .await
                .unwrap_err(),
        ),
        (
            "legacy load_with_remapping(None) with tokens.lance timeout",
            InvertedIndex::load_with_remapping(legacy_token_timeout_store, None, &cache)
                .await
                .unwrap_err(),
        ),
    ] {
        assert!(
            matches!(err, Error::IO { .. }),
            "{label} should propagate Error::IO, got {err:?}"
        );
        assert!(
            err.to_string()
                .contains("simulated transient tokens.lance timeout"),
            "{label} should preserve injected tokens.lance timeout message, got {err}"
        );
    }
}

#[tokio::test]
async fn test_with_store_and_cache_rebinds_across_session_turnover_and_overlapping_scopes() {
    use lance_core::cache::QuickCacheBackend;

    let tmpdir = TempObjDir::default();
    let lance_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let base_store: Arc<dyn IndexStore> = lance_store.clone();
    let params = InvertedIndexParams::default().format_version(InvertedListFormatVersion::V2);
    let format_version = params.resolved_format_version();

    for partition_id in [0_u64, 1_u64, 2_u64] {
        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            partition_id,
            false,
            TokenSetFormat::default(),
            format_version,
            params.posting_block_size(),
        );
        builder.tokens.get_or_add("alpha");
        let mut posting = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false,
            format_version.posting_tail_codec(),
            params.posting_block_size(),
        );
        for doc_id in 0..16_u32 {
            posting.add(doc_id, PositionRecorder::Count(1));
            builder.docs.append(partition_id * 100 + doc_id as u64, 2);
        }
        builder.posting_lists.push(posting);
        builder.write(base_store.as_ref()).await.unwrap();
    }
    write_test_metadata(&lance_store, vec![0, 1, 2], params).await;

    let shared_backend = Arc::new(QuickCacheBackend::with_capacity(32 * 1024 * 1024));

    // Session 1: prewarm exact scope [0, 1], snapshot it, then DROP Session 1's LanceCache.
    let snapshot = {
        let session1_cache = LanceCache::with_backend(shared_backend.clone());
        let counters1 = Arc::new(ScopedIoCounters::default());
        let store1: Arc<dyn IndexStore> = Arc::new(ScopedCountingStore {
            inner: base_store.clone(),
            counters: counters1,
            binding_id: 1,
            fail_file_io: None,
        });
        let index1 = InvertedIndex::load(store1, None, &session1_cache)
            .with_partition_ids(vec![0, 1])
            .await
            .unwrap();
        let prewarm = index1
            .prewarm_with_options_result(&FtsPrewarmOptions::default())
            .await
            .unwrap();
        assert!(prewarm.fully_resident);
        index1.cache_snapshot().unwrap().unwrap()
    };

    // Session 2 (new LanceCache over the SAME shared backend + new store binding_id simulating
    // session turnover & credential rotation): rebind snapshot with live Session 2 cache.
    let session2_cache = LanceCache::with_backend(shared_backend.clone());
    let counters2 = Arc::new(ScopedIoCounters::default());
    let store2: Arc<dyn IndexStore> = Arc::new(ScopedCountingStore {
        inner: base_store.clone(),
        counters: counters2.clone(),
        binding_id: 2,
        fail_file_io: None,
    });
    let rebound = Arc::new(
        snapshot
            .with_store_and_cache(store2.clone(), None, Some(&session2_cache))
            .unwrap()
            .unwrap(),
    );
    let tokens = Arc::new(Tokens::new(
        vec!["alpha".to_string()],
        crate::scalar::inverted::document_tokenizer::DocType::Text,
    ));
    let search_params = Arc::new(FtsSearchParams::default().with_limit(Some(64)));
    let scorer = crate::scalar::inverted::build_global_bm25_scorer(
        std::slice::from_ref(&rebound),
        &tokens,
        &search_params,
        None,
    )
    .await
    .unwrap();
    let docs = rebound
        .bm25_search_documents(
            tokens.clone(),
            search_params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            Some(&scorer),
        )
        .await
        .unwrap();
    assert_eq!(docs.len(), 32);
    // Exact-scope reuse across session turnover + credential rotation incurs 0 origin opens or reads.
    assert_eq!(counters2.token_opens.load(Ordering::Relaxed), 0);
    assert_eq!(counters2.posting_opens.load(Ordering::Relaxed), 0);
    assert_eq!(counters2.doc_opens.load(Ordering::Relaxed), 0);
    assert_eq!(counters2.posting_payload_reads.load(Ordering::Relaxed), 0);
    assert_eq!(counters2.posting_metadata_reads.load(Ordering::Relaxed), 0);
    assert_eq!(counters2.doc_length_reads.load(Ordering::Relaxed), 0);

    // Overlapping different scope [0]: opens partition 0's token & doc metadata into the new
    // container handle while hitting the shared `part-0` posting payload cache on search.
    let counters3 = Arc::new(ScopedIoCounters::default());
    let store3: Arc<dyn IndexStore> = Arc::new(ScopedCountingStore {
        inner: base_store.clone(),
        counters: counters3.clone(),
        binding_id: 3,
        fail_file_io: None,
    });
    let overlap = InvertedIndex::load(store3, None, &session2_cache)
        .with_partition_ids(vec![0])
        .await
        .unwrap();
    let post_load_token_opens = counters3.token_opens.load(Ordering::Relaxed);
    let post_load_posting_opens = counters3.posting_opens.load(Ordering::Relaxed);
    let post_load_doc_opens = counters3.doc_opens.load(Ordering::Relaxed);
    let post_load_posting_payload_reads = counters3.posting_payload_reads.load(Ordering::Relaxed);
    let post_load_doc_length_reads = counters3.doc_length_reads.load(Ordering::Relaxed);
    assert_eq!(post_load_token_opens, 1);
    assert_eq!(post_load_posting_opens, 1);
    assert_eq!(post_load_doc_opens, 1);
    assert_eq!(post_load_posting_payload_reads, 0);
    assert_eq!(
        post_load_doc_length_reads, 0,
        "ModernDocSet loads NUM_TOKEN_COL lazily on first search"
    );

    let overlap_docs = overlap
        .bm25_search_documents(
            tokens.clone(),
            search_params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            Some(&scorer),
        )
        .await
        .unwrap();
    assert_eq!(overlap_docs.len(), 16);
    // First search on [0] must hit shared `part-0` posting cache (0 posting payload reads)
    // and load per-handle NUM_TOKEN_COL exactly once.
    assert_eq!(
        counters3.posting_payload_reads.load(Ordering::Relaxed),
        0,
        "overlapping scope [0] must hit shared part-0 posting cache with 0 posting payload reads"
    );
    let post_first_search_doc_length_reads = counters3.doc_length_reads.load(Ordering::Relaxed);
    assert_eq!(
        post_first_search_doc_length_reads, 1,
        "overlapping scope [0] must read NUM_TOKEN_COL exactly once on first search"
    );

    // Repeat search on [0] incurs 0 posting payload reads and 0 additional doc-length reads.
    let overlap_docs_repeat = overlap
        .bm25_search_documents(
            tokens,
            search_params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            Some(&scorer),
        )
        .await
        .unwrap();
    assert_eq!(overlap_docs_repeat.len(), 16);
    assert_eq!(counters3.posting_payload_reads.load(Ordering::Relaxed), 0);
    assert_eq!(
        counters3.doc_length_reads.load(Ordering::Relaxed),
        post_first_search_doc_length_reads
    );
    assert_eq!(
        counters3.posting_opens.load(Ordering::Relaxed),
        post_load_posting_opens
    );
    assert_eq!(
        counters3.token_opens.load(Ordering::Relaxed),
        post_load_token_opens
    );
}

#[test]
fn test_prewarm_weighted_chunk_ranges_isolates_heavy_tokens() {
    // 2 heavy tokens + 100 tiny tokens; total file = 24 MiB, target = 8 MiB.
    let mut lengths = vec![50_000u32, 50_000];
    lengths.extend(std::iter::repeat_n(1u32, 100));
    let file_size = 24 << 20;
    let target = 8 << 20;

    // Without fixed group snapping, each ~12 MiB heavy token is isolated into
    // its own 1-token chunk while the 100 tiny tokens stay packed together.
    let ranges = prewarm_weighted_chunk_ranges(&PostingGrouping::None, &lengths, file_size, target);
    assert_eq!(ranges, vec![(0, 1), (1, 2), (2, 102)]);

    // With SyntheticFixed(8), chunk boundaries stay aligned to group multiples.
    let fixed_ranges = prewarm_weighted_chunk_ranges(
        &PostingGrouping::SyntheticFixed { group_size: 8 },
        &lengths,
        file_size,
        target,
    );
    assert_eq!(fixed_ranges[0], (0, 8));
    assert_eq!(fixed_ranges.last().unwrap().1, lengths.len());
    assert!(
        fixed_ranges
            .iter()
            .take(fixed_ranges.len() - 1)
            .all(|(start, end)| start % 8 == 0 && end % 8 == 0)
    );

    // Empty and zero-posting edge cases do not panic or stall.
    assert!(
        prewarm_weighted_chunk_ranges(&PostingGrouping::None, &[], file_size, target).is_empty()
    );
    let zero_ranges =
        prewarm_weighted_chunk_ranges(&PostingGrouping::None, &[0, 0, 0, 0], 1024, target);
    assert_eq!(zero_ranges, vec![(0, 4)]);
}

#[rstest::rstest]
#[case::byte_grouping(false)]
#[case::synthetic_fixed_128(true)]
#[tokio::test]
async fn test_prewarm_same_df_high_tf_skew_preserves_positions_and_boundaries(
    #[case] synthetic_fixed: bool,
) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let format = InvertedListFormatVersion::V3;
    let mut builder =
        InnerBuilder::new_with_format_version(0, true, TokenSetFormat::default(), format);
    // Every token has identical document frequency (df = 4), while selected
    // tokens carry 256x more positions per document (high per-doc TF skew).
    let num_tokens = 136u32;
    let docs_per_token = 4u32;
    let mut expected: Vec<Vec<(u32, u32, Vec<u32>)>> = Vec::with_capacity(num_tokens as usize);
    for doc_id in 0..docs_per_token {
        builder.docs.append(u64::from(doc_id), 1024);
    }
    for token_id in 0..num_tokens {
        builder.tokens.get_or_add(&format!("skew_{token_id:03}"));
        let mut posting =
            PostingListBuilder::new_with_posting_tail_codec(true, format.posting_tail_codec());
        let tf: u32 = if token_id == 0 || token_id == 63 || token_id == 129 {
            256
        } else {
            1
        };
        let mut rows = Vec::with_capacity(docs_per_token as usize);
        for doc_id in 0..docs_per_token {
            let positions: Vec<u32> = (0..tf)
                .map(|p| doc_id * 1000 + p * 3 + (token_id % 5))
                .collect();
            posting.add(doc_id, PositionRecorder::Position(positions.clone().into()));
            rows.push((doc_id, tf, positions));
        }
        expected.push(rows);
        builder.posting_lists.push(posting);
    }
    builder.write(store.as_ref()).await.unwrap();

    let file = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let backend = Arc::new(SerializedPostingCache::default());
    let cache = LanceCache::with_backend(backend);
    let mut reader = PostingListReader::try_new(file.clone(), &cache)
        .await
        .unwrap();
    reader.modern_num_docs = Some(docs_per_token as usize);
    let budget = 256usize;
    reader.grouping = if synthetic_fixed {
        PostingGrouping::SyntheticFixed { group_size: 128 }
    } else {
        PostingGrouping::byte_bounded(budget)
    };

    let chunk_count = reader
        .prewarm_posting_lists_chunked(true, Some(16), 4)
        .await
        .unwrap();
    assert!(chunk_count > 1);

    let expected_bounds = if !synthetic_fixed {
        let key = PostingGroupBoundariesKey {
            max_bytes: budget,
            token_count: num_tokens as usize,
        };
        Some(cache.get_with_key(&key).await.unwrap().ends.clone())
    } else {
        None
    };

    // Reopen reader from serialized cache only; verify zero physical loads and
    // bit-exact doc IDs, frequencies, and positions for both light and heavy-TF terms.
    drop(reader);
    let mut reopened = PostingListReader::try_new(file, &cache).await.unwrap();
    reopened.modern_num_docs = Some(docs_per_token as usize);
    reopened.grouping = if synthetic_fixed {
        PostingGrouping::SyntheticFixed { group_size: 128 }
    } else {
        let g = PostingGrouping::byte_bounded(budget);
        g.restore(num_tokens as usize, &cache).await;
        g
    };
    reopened.ensure_metadata_loaded().await.unwrap();

    for token_id in 0..num_tokens {
        let (start, end) = reopened.group_range_for_token(token_id).unwrap();
        let group = reopened
            .index_cache
            .get_with_key(&posting_list_group_cache_key(
                start,
                end,
                reopened.has_impacts,
            ))
            .await
            .unwrap();
        assert!(group.is_packed());
        assert!(!group.needs_external_metadata());

        let metrics = LocalMetricsCollector::default();
        let posting = reopened
            .posting_list_with_policy(token_id, true, &metrics, PostingReadPolicy::CacheAwareExact)
            .await
            .unwrap();
        assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 0);
        let actual = posting
            .iter()
            .map(|(doc, freq, pos)| (doc as u32, freq, pos.unwrap().collect::<Vec<_>>()))
            .collect::<Vec<_>>();
        assert_eq!(
            actual, expected[token_id as usize],
            "token {token_id} mismatch"
        );
    }

    // Re-prewarming with different chunk size & concurrency yields identical byte boundaries.
    if let Some(expected_ends) = expected_bounds {
        reopened
            .prewarm_posting_lists_chunked(true, Some(7), 2)
            .await
            .unwrap();
        let key = PostingGroupBoundariesKey {
            max_bytes: budget,
            token_count: num_tokens as usize,
        };
        assert_eq!(cache.get_with_key(&key).await.unwrap().ends, expected_ends);
    }
}

#[derive(Clone, Copy)]
enum DirectPrepareMode {
    PassThrough,
    ReturnNone,
    ReturnErr,
}

struct DirectPrepareTestReader {
    inner: Arc<dyn IndexReader>,
    mode: DirectPrepareMode,
    prepare_calls: Arc<std::sync::atomic::AtomicUsize>,
    arrow_position_reads: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait]
impl IndexReader for DirectPrepareTestReader {
    fn metadata_cache(&self) -> Option<lance_core::cache::WeakLanceCache> {
        self.inner.metadata_cache()
    }

    async fn try_prepare_binary_value(
        &self,
        column: &str,
        row: u64,
    ) -> Result<Option<Arc<dyn crate::scalar::IndexBinaryReader>>> {
        self.prepare_calls.fetch_add(1, Ordering::Relaxed);
        match self.mode {
            DirectPrepareMode::PassThrough => {
                self.inner.try_prepare_binary_value(column, row).await
            }
            DirectPrepareMode::ReturnNone => Ok(None),
            DirectPrepareMode::ReturnErr => {
                Err(Error::io("injected direct prepare error".to_owned()))
            }
        }
    }

    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
        self.inner.read_record_batch(n, batch_size).await
    }

    async fn read_record_batches(
        &self,
        batch_numbers: &[u64],
        batch_size: u64,
    ) -> Result<Vec<RecordBatch>> {
        self.inner
            .read_record_batches(batch_numbers, batch_size)
            .await
    }

    async fn read_record_batches_projected(
        &self,
        batch_numbers: &[u64],
        batch_size: u64,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        self.inner
            .read_record_batches_projected(batch_numbers, batch_size, projection)
            .await
    }

    async fn read_global_buffer(&self, index: u32) -> Result<bytes::Bytes> {
        self.inner.read_global_buffer(index).await
    }

    async fn read_range(
        &self,
        range: std::ops::Range<usize>,
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        if projection.is_some_and(|cols| cols.contains(&COMPRESSED_POSITION_COL)) {
            self.arrow_position_reads.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.read_range(range, projection).await
    }

    async fn read_ranges(
        &self,
        ranges: &[std::ops::Range<usize>],
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        if projection.is_some_and(|cols| cols.contains(&COMPRESSED_POSITION_COL)) {
            self.arrow_position_reads.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.read_ranges(ranges, projection).await
    }

    async fn num_batches(&self, batch_size: u64) -> u32 {
        self.inner.num_batches(batch_size).await
    }

    fn num_rows(&self) -> usize {
        self.inner.num_rows()
    }

    fn schema(&self) -> &lance_core::datatypes::Schema {
        self.inner.schema()
    }

    fn file_size_bytes(&self) -> Option<u64> {
        self.inner.file_size_bytes()
    }
}

#[rstest::rstest]
#[case::direct(DirectPrepareMode::PassThrough)]
#[case::fallback_none(DirectPrepareMode::ReturnNone)]
#[case::error_propagates(DirectPrepareMode::ReturnErr)]
#[tokio::test]
async fn test_prewarm_direct_position_read_fallback_and_error(#[case] mode: DirectPrepareMode) {
    if !whole_positions::enabled() {
        return;
    }
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::with_format_version(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    let format = InvertedListFormatVersion::V3;
    let mut builder =
        InnerBuilder::new_with_format_version(0, true, TokenSetFormat::default(), format);
    let mut expected = Vec::new();
    for doc_id in 0..4u32 {
        builder.docs.append(u64::from(doc_id), 8);
    }
    for token_id in 0..4u32 {
        builder.tokens.get_or_add(&format!("direct_{token_id}"));
        let mut posting =
            PostingListBuilder::new_with_posting_tail_codec(true, format.posting_tail_codec());
        let mut rows = Vec::new();
        for doc_id in 0..3u32 {
            let pos = vec![token_id + 1, token_id + 5];
            posting.add(doc_id, PositionRecorder::Position(pos.clone().into()));
            rows.push((doc_id, 2u32, pos));
        }
        expected.push(rows);
        builder.posting_lists.push(posting);
    }
    builder.write(store.as_ref()).await.unwrap();
    super::query::rewrite_miniblock_position_encoding(&store, 0..1)
        .await
        .unwrap();

    let inner = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let prepare_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let arrow_position_reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let wrapped: Arc<dyn IndexReader> = Arc::new(DirectPrepareTestReader {
        inner,
        mode,
        prepare_calls: prepare_calls.clone(),
        arrow_position_reads: arrow_position_reads.clone(),
    });
    let cache = LanceCache::with_capacity(1 << 20);
    let mut reader = PostingListReader::try_new(wrapped, &cache).await.unwrap();
    reader.modern_num_docs = Some(4);
    reader.grouping = PostingGrouping::byte_bounded(256);

    let outcome = reader
        .prewarm_posting_lists_chunked_with_threshold(true, Some(1), 2, 0)
        .await;

    let bounds_key = PostingGroupBoundariesKey {
        max_bytes: 256,
        token_count: 4,
    };
    match mode {
        DirectPrepareMode::ReturnErr => {
            let err = outcome.unwrap_err();
            assert!(
                err.to_string().contains("injected direct prepare error"),
                "{err}"
            );
            assert!(
                cache.get_with_key(&bounds_key).await.is_none(),
                "error must not publish PostingGroupBoundaries"
            );
        }
        DirectPrepareMode::ReturnNone => {
            assert_eq!(outcome.unwrap(), 4);
            assert_eq!(prepare_calls.load(Ordering::Relaxed), 4);
            assert_eq!(arrow_position_reads.load(Ordering::Relaxed), 4);
            assert!(cache.get_with_key(&bounds_key).await.is_some());
            for (token_id, expected_rows) in expected.iter().enumerate() {
                let actual = reader
                    .posting_list(token_id as u32, true, &NoOpMetricsCollector)
                    .await
                    .unwrap()
                    .iter()
                    .map(|(d, f, p)| (d as u32, f, p.unwrap().collect::<Vec<_>>()))
                    .collect::<Vec<_>>();
                assert_eq!(&actual, expected_rows);
            }
        }
        DirectPrepareMode::PassThrough => {
            assert_eq!(outcome.unwrap(), 4);
            assert_eq!(prepare_calls.load(Ordering::Relaxed), 4);
            assert_eq!(
                arrow_position_reads.load(Ordering::Relaxed),
                0,
                "mini-block V2.2 fixture must prewarm single-token positions via direct reads without Arrow fallback"
            );
            assert!(cache.get_with_key(&bounds_key).await.is_some());
            for (token_id, expected_rows) in expected.iter().enumerate() {
                let actual = reader
                    .posting_list(token_id as u32, true, &NoOpMetricsCollector)
                    .await
                    .unwrap()
                    .iter()
                    .map(|(d, f, p)| (d as u32, f, p.unwrap().collect::<Vec<_>>()))
                    .collect::<Vec<_>>();
                assert_eq!(&actual, expected_rows);
            }
        }
    }
}

#[tokio::test]
async fn test_packed_single_block_bm25_search_populates_bound_cache_lazily() {
    use crate::FtsPrewarmOptions;
    use crate::prefilter::NoFilter;
    use crate::scalar::inverted::document_tokenizer::DocType;
    use crate::scalar::inverted::query::{FtsSearchParams, Operator, Tokens};

    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    for t in 0..5 {
        builder.tokens.get_or_add(&format!("hot_{t}"));
        builder.posting_lists.push(PostingListBuilder::new(false));
    }
    let mut doc_id = 0u32;
    for t in 0..5usize {
        for rank in 0..40u32 {
            let tf = 1 + (rank % 16);
            let doc_len = tf + rank * 8;
            builder.posting_lists[t].add(doc_id, PositionRecorder::Count(tf));
            builder.docs.append(10_000 + doc_id as u64, doc_len);
            doc_id += 1;
        }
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

    let cache = Arc::new(LanceCache::with_capacity(16 << 20));
    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    let prewarm_res = index
        .prewarm_with_options_result(&FtsPrewarmOptions::new().with_position(false))
        .await
        .unwrap();
    assert!(prewarm_res.fully_resident);
    assert!(index.supports_wand_exactness_certificate());

    let reader = &index.partitions[0].inverted_list;
    let (start, end) = reader.group_range_for_token(0).unwrap();
    let group = reader
        .index_cache
        .get_with_key(&posting_list_group_cache_key(
            start,
            end,
            reader.has_impacts,
        ))
        .await
        .unwrap();
    let PostingListGroupStorage::Packed(packed) = &group.storage else {
        panic!("expected packed group");
    };
    let sb_cache = packed
        .single_block_impact_cache
        .as_ref()
        .expect("single-block group with impacts must have bounded cache");
    assert!(
        !sb_cache.is_initialized(),
        "prewarm must leave SingleBlockImpactCache uninitialized"
    );

    let tokens = Arc::new(Tokens::new(
        (0..5).map(|t| format!("hot_{t}")).collect(),
        DocType::Text,
    ));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let (docs, scores) = index
        .bm25_search(
            tokens,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(docs.len(), 10);
    assert_eq!(scores.len(), 10);
    assert!(
        sb_cache.is_initialized(),
        "live BM25 OR search on packed single-block postings must enter keyed bounds evaluation"
    );
}

#[tokio::test]
async fn test_with_allowed_rows_shared_keeps_live_owner_filters_and_clears_on_snapshot() {
    let tmpdir = TempObjDir::default();
    let storage = Arc::new(Storage::local());
    let metadata_cache = LanceCache::with_capacity(4 * 1024 * 1024);
    let format_version = lance_file::version::ConcreteFileVersion::V2_0;
    let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::with_format_version(
        storage.clone(),
        tmpdir.clone(),
        Arc::new(metadata_cache.with_key_prefix((*tmpdir).as_ref())),
        format_version,
    ));

    let batch = RecordBatch::try_new(
        Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("doc", DataType::Utf8, false),
            arrow_schema::Field::new(lance_core::ROW_ADDR, DataType::UInt64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "alpha beta gamma",
                "alpha delta epsilon",
                "alpha zeta eta",
            ])),
            Arc::new(UInt64Array::from(vec![0u64, 1, 2])),
        ],
    )
    .unwrap();
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        stream::iter(vec![Ok(batch)]),
    ));
    let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default());
    builder.update(stream, store.as_ref(), None).await.unwrap();

    let cache = LanceCache::with_capacity(8 * 1024 * 1024);
    let root = InvertedIndex::load(store.clone(), None, &cache)
        .await
        .unwrap();
    let root_dyn: Arc<dyn ScalarIndex> = root.clone();
    let root_ptr = Arc::as_ptr(&root) as usize;
    let snapshot = root
        .cache_snapshot()
        .unwrap()
        .map(|snap| Arc::new(snap) as Arc<dyn ScalarIndex>);
    let entry = Arc::new(
        crate::scalar::registry::StoreBoundScalarIndexCacheEntry::with_snapshot(
            store.clone(),
            root_dyn,
            snapshot,
            &cache,
        ),
    );
    cache
        .insert_unsized_with_key(&crate::scalar::registry::ScalarIndexCacheKey, entry.clone())
        .await;

    // Create an allowed-rows view restricting to row 1 only, then drop the root handle.
    let mask = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([1u64])));
    let view = root.with_allowed_rows_shared(mask);
    drop(root);

    // The cache's Weak<dyn ScalarIndex> live binding must remain alive via `_live_owner`.
    let live = entry
        .live_index_for_lance_store(&storage, &tmpdir, &metadata_cache, format_version, &cache)
        .expect("with_allowed_rows_shared must keep root live_index alive");
    assert_eq!(Arc::as_ptr(&live) as *const () as usize, root_ptr);
    drop(live);

    // Search through `view` must filter to row 1 only.
    let tokens = Arc::new(Tokens::new(vec!["alpha".to_string()], DocType::Text));
    let (docs, _scores) = view
        .bm25_search(
            tokens,
            Arc::new(FtsSearchParams::new().with_limit(Some(10))),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(docs, vec![1u64]);

    // Neither `cache_snapshot()` nor `with_store_and_cache()` may retain `_live_owner`.
    let view_snapshot = view.cache_snapshot().unwrap().unwrap();
    let view_rebound = view
        .with_store_and_cache(store.clone(), None, Some(&cache))
        .unwrap()
        .unwrap();
    drop(view);

    assert!(
        entry
            .live_index_for_lance_store(&storage, &tmpdir, &metadata_cache, format_version, &cache)
            .is_none(),
        "dropping the shared view must release root live_index even while snapshot/rebound handles exist"
    );
    drop(view_snapshot);
    drop(view_rebound);
}

#[tokio::test]
async fn test_allowed_rows_and_scoped_prefilter_promote_to_doc_visibility_all() {
    struct StaticMaskPreFilter(Arc<RowAddrMask>);

    #[async_trait::async_trait]
    impl PreFilter for StaticMaskPreFilter {
        async fn wait_for_ready(&self) -> Result<()> {
            Ok(())
        }
        fn is_empty(&self) -> bool {
            self.0.is_select_all()
        }
        fn mask(&self) -> Arc<RowAddrMask> {
            self.0.clone()
        }
        fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
            self.0.selected_indices(row_ids)
        }
    }

    let tmpdir = TempObjDir::default();
    let storage = Arc::new(Storage::local());
    let cache = LanceCache::with_capacity(8 * 1024 * 1024);
    let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
        storage,
        (*tmpdir).clone(),
        Arc::new(cache.clone()),
    ));

    let addr = |frag: u32, offset: u32| u64::from(RowAddress::new_from_parts(frag, offset));
    let row_addrs = vec![addr(0, 0), addr(0, 1), addr(0, 2), addr(1, 0), addr(1, 1)];
    let batch = RecordBatch::try_new(
        Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("doc", DataType::Utf8, false),
            arrow_schema::Field::new(lance_core::ROW_ADDR, DataType::UInt64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "alpha beta gamma",
                "alpha alpha delta",
                "alpha epsilon",
                "alpha zeta",
                "alpha eta theta",
            ])),
            Arc::new(UInt64Array::from(row_addrs.clone())),
        ],
    )
    .unwrap();
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        stream::iter(vec![Ok(batch)]),
    ));
    let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default());
    builder.update(stream, store.as_ref(), None).await.unwrap();

    let root = InvertedIndex::load(store, None, &cache).await.unwrap();
    let tokens = Arc::new(Tokens::new(vec!["alpha".to_string()], DocType::Text));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let expected = root
        .bm25_search(
            tokens.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(expected.0.len(), 5);

    // 1. Multi-segment SegmentCoverage::allowed_row_mask (Full fragments 0 & 1).
    let mut full_frags = RowAddrTreeMap::new();
    full_frags.insert_fragment(0);
    full_frags.insert_fragment(1);
    let full_frag_mask = Arc::new(RowAddrMask::from_allowed(full_frags));
    let view = root.with_allowed_rows_shared(full_frag_mask.clone());

    let got_full = view
        .bm25_search(
            tokens.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(got_full, expected);

    // After the first search, every partition caches live_row_coverage and
    // resolves the restricted mask synchronously to DocVisibility::All.
    for part in view.partitions.iter() {
        let docs = part.docs.modern().unwrap();
        let effective = view.restrict_mask(Arc::new(RowAddrMask::all_rows()));
        assert!(
            matches!(
                docs.immediate_visibility(effective, false, None),
                Some(DocVisibility::All)
            ),
            "full-fragment allowed_rows view must promote to DocVisibility::All"
        );
    }

    // 2. Scoped worker prefilter (Partial AllowList covering all rows of frags 0 & 1).
    let scoped_mask = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(
        row_addrs.iter().copied(),
    )));
    let got_scoped = view
        .bm25_search(
            tokens.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(StaticMaskPreFilter(scoped_mask.clone())),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(got_scoped, expected);
    for part in view.partitions.iter() {
        let docs = part.docs.modern().unwrap();
        let effective = view.restrict_mask(scoped_mask.clone());
        assert!(
            matches!(
                docs.immediate_visibility(effective, false, None),
                Some(DocVisibility::All)
            ),
            "scoped worker prefilter covering all live partition rows must promote to DocVisibility::All"
        );
    }

    // 3. Negative control: DataReplacement pruned fragment 1 from allowed_rows;
    //    stale rows in fragment 1 must remain filtered out.
    let mut frag0_only = RowAddrTreeMap::new();
    frag0_only.insert_fragment(0);
    let pruned_view =
        root.with_allowed_rows_shared(Arc::new(RowAddrMask::from_allowed(frag0_only)));
    let (pruned_docs, _) = pruned_view
        .bm25_search(
            tokens,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(pruned_docs.len(), 3);
    assert!(
        pruned_docs
            .iter()
            .all(|&row_addr| RowAddress::from(row_addr).fragment_id() == 0),
        "pruned fragment 1 must be excluded"
    );
    for part in pruned_view.partitions.iter() {
        let docs = part.docs.modern().unwrap();
        let effective = pruned_view.restrict_mask(Arc::new(RowAddrMask::all_rows()));
        assert!(
            !matches!(
                docs.immediate_visibility(effective, false, None),
                Some(DocVisibility::All)
            ),
            "pruned allowed_rows view must not promote to DocVisibility::All"
        );
    }
}
