// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::scalar::inverted::FtsSearchMemory;
use crate::scalar::inverted::InvertedIndexPlugin;
use crate::scalar::registry::ScalarIndexPlugin;
use datafusion_common::DataFusionError;
use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use lance_io::storage::{BackendWrapper, StorageBackend};
use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy};

#[derive(Debug, Default)]
struct RequestWrapper {
    policy: Arc<std::sync::Mutex<ProxyBackendPolicy>>,
}

impl BackendWrapper for RequestWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(ProxyBackend::new(original, self.policy.clone()))
    }

    fn preserves_physical_store_identity(&self) -> bool {
        true
    }
}

#[derive(Debug, Default)]
struct OffsetBatchRemapper {
    calls: AtomicU32,
}

struct MaskFilter(RowAddrMask);

#[async_trait]
impl PreFilter for MaskFilter {
    async fn wait_for_ready(&self) -> Result<()> {
        Ok(())
    }

    fn is_empty(&self) -> bool {
        self.0.is_select_all()
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        Arc::new(self.0.clone())
    }

    fn filter_row_ids<'a>(&self, rows: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        rows.enumerate()
            .filter_map(|(position, row)| self.0.selected(*row).then_some(position as u64))
            .collect()
    }
}

#[rstest::rstest]
#[case::empty(0, false)]
#[case::sparse(1, false)]
#[case::broad(32, false)]
#[case::translated(32, true)]
#[case::full_bucket(64, false)]
#[tokio::test]
async fn test_prefilter_skips_excluded_partition_postings(
    #[case] selected_rows: u64,
    #[case] translated: bool,
) {
    let storage = Storage::memory();
    let directory = lance_io::storage::Path::from("index");
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(storage.clone()),
        directory.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    for partition in 0..2 {
        let rows = (0..64)
            .rev()
            .map(|row| {
                (
                    "alpha",
                    if row % 2 == 0 { "beta" } else { "gamma" },
                    (partition << 32) + row,
                )
            })
            .collect::<Vec<_>>();
        write_pair_partition(&store, partition, &rows).await;
    }
    write_test_metadata(&store, vec![0, 1], InvertedIndexParams::default()).await;
    let remapper =
        translated.then(|| Arc::new(OffsetBatchRemapper::default()) as Arc<dyn BatchRowIdRemapper>);
    let reference =
        InvertedIndex::load_with_remapping(store, remapper.clone(), &LanceCache::no_cache())
            .await
            .unwrap();
    let tokens = Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(128)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(&reference),
            tokens,
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let all = reference
        .bm25_search_prepared_documents(
            prepared.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    let offset = if translated { 1000 } else { 0 };
    let mask = if selected_rows == 64 {
        let mut allowed = RowAddrTreeMap::default();
        allowed.insert_fragment(0);
        RowAddrMask::from_allowed(allowed)
    } else {
        RowAddrMask::from_allowed((offset..offset + selected_rows).collect())
    };
    let mut expected = all
        .into_iter()
        .filter(|doc| mask.selected(doc.row_id))
        .map(|doc| (doc.row_id, doc.score.0.to_bits()))
        .collect::<Vec<_>>();
    expected.sort_unstable();
    assert_eq!(expected.len(), selected_rows as usize);

    let counter = Arc::new(super::stats::PostingMetadataCounter::default());
    let store = Arc::new(super::stats::CountingStore {
        inner: Arc::new(LanceIndexStore::new(
            Arc::new(storage),
            directory,
            Arc::new(LanceCache::no_cache()),
        )),
        posting_file: posting_file_path(1),
        counter: counter.clone(),
    });
    let index = InvertedIndex::load_with_remapping(store, remapper, &LanceCache::no_cache())
        .await
        .unwrap();
    // Statistics still cover both partitions. Only candidate posting reads may be skipped.
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(&index),
            prepared.tokens().as_ref().clone(),
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    assert_eq!(counter.posting_rows_read(), 0);
    let prefilter = Arc::new(MaskFilter(mask));
    let actual = index
        .bm25_search_prepared_documents(
            prepared.clone(),
            params.clone(),
            Operator::Or,
            prefilter.clone(),
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    let mut actual = actual
        .into_iter()
        .map(|doc| (doc.row_id, doc.score.0.to_bits()))
        .collect::<Vec<_>>();
    actual.sort_unstable();
    assert_eq!(actual, expected);
    // The ranked path schedules its own waves and breaks ties by address.
    expected.sort_unstable_by(|a, b| {
        f32::from_bits(b.1)
            .total_cmp(&f32::from_bits(a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    let ranked = index
        .bm25_search_prepared_after(
            prepared,
            params,
            Operator::Or,
            prefilter,
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            None,
        )
        .await
        .unwrap()
        .into_iter()
        .map(|(row, score)| (row, score.to_bits()))
        .collect::<Vec<_>>();
    assert_eq!(ranked, expected);
    assert_eq!(
        counter.posting_rows_read(),
        0,
        "excluded partition posting payload must not be read"
    );
}

#[async_trait]
impl BatchRowIdRemapper for OffsetBatchRemapper {
    async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(row_ids.iter().map(|row_id| Some(row_id + 1000)).collect())
    }
}

#[rstest::rstest]
#[case::plain_unfiltered(false, None)]
#[case::plain_kept(false, Some(true))]
#[case::plain_removed(false, Some(false))]
#[case::translated_unfiltered(true, None)]
#[case::translated_kept(true, Some(true))]
#[case::translated_removed(true, Some(false))]
#[tokio::test]
async fn test_single_partition_merge_preserves_remapping_and_filtering(
    #[case] translated: bool,
    #[case] keep_old: Option<bool>,
) -> Result<()> {
    let storage = Arc::new(Storage::memory());
    let source = Arc::new(LanceIndexStore::new(
        storage.clone(),
        "source".into(),
        Arc::new(LanceCache::no_cache()),
    ));
    let dest = Arc::new(LanceIndexStore::new(
        storage,
        "dest".into(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_single_partition_index(
        source.clone(),
        InvertedIndexParams::default(),
        TokenSetFormat::default(),
        "hit",
        100,
        true,
    )
    .await?;
    let remapper =
        translated.then(|| Arc::new(OffsetBatchRemapper::default()) as Arc<dyn BatchRowIdRemapper>);
    let index =
        InvertedIndex::load_with_remapping(source, remapper, &LanceCache::no_cache()).await?;
    let old_row = if translated { 1100 } else { 100 };
    let filter = keep_old.map(|keep| {
        crate::scalar::OldIndexDataFilter::RowIds(if keep {
            RowAddrTreeMap::from_iter([old_row])
        } else {
            RowAddrTreeMap::new()
        })
    });
    let batch = arrow_array::record_batch!(("doc", Utf8, ["hit"]), ("_rowaddr", UInt64, [200]))?;
    let input = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        stream::iter([Ok(batch)]),
    ));
    InvertedIndex::merge_segments(
        std::slice::from_ref(&index),
        input,
        dest.as_ref(),
        &[filter],
        crate::progress::noop_progress(),
    )
    .await?;
    // Reload without any translator: maintenance must have persisted the
    // current old address, while leaving the newly appended address alone.
    let updated = InvertedIndex::load(dest, None, &LanceCache::no_cache()).await?;
    let (mut row_ids, _) = updated
        .bm25_search(
            Arc::new(Tokens::new(vec!["hit".to_owned()], DocType::Text)),
            Arc::new(FtsSearchParams::new().with_limit(Some(10))),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await?;
    row_ids.sort_unstable();
    let mut expected = vec![200];
    if keep_old != Some(false) {
        expected.push(old_row);
    }
    expected.sort_unstable();
    assert_eq!(row_ids, expected);
    assert_eq!(updated.partition_count(), 1);
    Ok(())
}

#[tokio::test]
async fn translated_fts_snapshot_rebinds_current_store_and_releases_request_resources() {
    let storage = Storage::memory();
    let metadata_cache = Arc::new(LanceCache::with_capacity(1 << 20));
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(storage.clone()),
        "index".into(),
        metadata_cache.clone(),
    ));
    write_single_partition_index(
        store.clone(),
        InvertedIndexParams::default(),
        TokenSetFormat::default(),
        "hit",
        100,
        true,
    )
    .await
    .unwrap();
    let plugin = InvertedIndexPlugin;
    let remapper = Arc::new(OffsetBatchRemapper::default());
    let remapper_weak = Arc::downgrade(&remapper);
    let cache = LanceCache::with_capacity(1 << 20);
    let index = InvertedIndex::load_with_remapping(store, Some(remapper.clone()), &cache)
        .await
        .unwrap();
    index.prewarm().await.unwrap();
    let snapshot = plugin.cache_snapshot(index.as_ref()).unwrap().unwrap();
    let reader = Arc::downgrade(
        index.partitions[0]
            .inverted_list
            .reader
            .get()
            .await
            .unwrap(),
    );
    drop(index);
    drop(remapper);
    assert!(reader.upgrade().is_none());
    assert!(remapper_weak.upgrade().is_none());

    let wrapper = RequestWrapper::default();
    let revoked = Arc::new(AtomicBool::new(true));
    let policy_revoked = revoked.clone();
    wrapper.policy.lock().unwrap().set_before_policy(
        "credentials",
        Arc::new(move |_, _| {
            if policy_revoked.load(Ordering::Relaxed) {
                Err(Error::io("request credentials revoked"))
            } else {
                Ok(())
            }
        }),
    );
    let mut wrapped = storage;
    wrapped.apply_wrapper(&wrapper);
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(wrapped),
        "index".into(),
        metadata_cache,
    ));
    let remapper = Arc::new(OffsetBatchRemapper::default());
    let remapper_weak = Arc::downgrade(&remapper);
    let index = plugin
        .rebind_with_remapping(snapshot.as_ref(), store, Some(remapper.clone()))
        .unwrap()
        .unwrap();
    let inverted = index.as_any().downcast_ref::<InvertedIndex>().unwrap();
    assert!(
        inverted.shares_prewarm_state(snapshot.as_any().downcast_ref::<InvertedIndex>().unwrap())
    );
    let partition = &inverted.partitions[0];
    let posting_error = partition.inverted_list.reader.get().await.err().unwrap();
    let document_error = partition.docs.load_build_docset().await.err().unwrap();
    for error in [posting_error, document_error] {
        assert!(matches!(error, Error::IO { .. }), "{error:?}");
        assert!(error.to_string().contains("request credentials revoked"));
    }
    revoked.store(false, Ordering::Relaxed);
    let documents = partition.docs.load_build_docset().await.unwrap();
    assert_eq!(documents.row_id(0), 1100);
    assert_eq!(remapper.calls.load(Ordering::Relaxed), 1);
    let reader = Arc::downgrade(partition.inverted_list.reader.get().await.unwrap());
    let rebound_snapshot = plugin.cache_snapshot(index.as_ref()).unwrap().unwrap();
    drop(index);
    drop(remapper);
    assert!(reader.upgrade().is_none());
    assert!(remapper_weak.upgrade().is_none());
    assert!(
        rebound_snapshot
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .unwrap()
            .shares_prewarm_state(snapshot.as_any().downcast_ref::<InvertedIndex>().unwrap())
    );
}

#[tokio::test]
async fn test_request_wrappers_preserve_prewarmed_index_state() {
    let storage = Storage::memory();
    let directory = lance_io::storage::Path::from("index");
    let metadata_cache = Arc::new(LanceCache::with_capacity(1024 * 1024));
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(storage.clone()),
        directory.clone(),
        metadata_cache.clone(),
    ));
    write_pair_partition(&store, 0, &[("alpha", "beta", 0)]).await;
    write_pair_partition(&store, 1 << 32, &[("alpha", "gamma", 1 << 32)]).await;
    write_test_metadata(&store, vec![0, 1 << 32], InvertedIndexParams::default()).await;
    let cache = LanceCache::with_capacity(1024 * 1024);
    let terms = vec!["alpha".to_owned(), "beta".to_owned()];
    let mut first = None;
    for request in 0..3 {
        let mut wrapped = storage.clone();
        let wrapper = RequestWrapper::default();
        let requests = Arc::new(AtomicU32::new(0));
        let counted_requests = requests.clone();
        wrapper.policy.lock().unwrap().set_before_policy(
            "count_request_io",
            Arc::new(move |_, _| {
                counted_requests.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }),
        );
        wrapped.apply_wrapper(&wrapper);
        let request_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            Arc::new(wrapped),
            directory.clone(),
            metadata_cache.clone(),
        ));
        let load_store = request_store.clone();
        let load_cache = cache.clone();
        let index = InvertedIndexPlugin
            .get_or_insert_in_cache(
                request_store.clone(),
                None,
                &cache,
                async move {
                    Ok(InvertedIndex::load(load_store, None, &load_cache).await?
                        as Arc<dyn ScalarIndex>)
                }
                .boxed(),
            )
            .await
            .unwrap();
        let inverted = index.as_any().downcast_ref::<InvertedIndex>().unwrap();
        assert!(request_store.is_same_storage_binding(inverted.live_store().unwrap().as_ref()));
        if request == 0 {
            inverted.prewarm().await.unwrap();
            first = Some(index.clone());
        } else {
            assert_eq!(
                requests.load(Ordering::Relaxed),
                0,
                "a prewarmed request must not reopen partition files, even without file sizes"
            );
            assert!(!Arc::ptr_eq(first.as_ref().unwrap(), &index));
            assert!(
                first
                    .as_ref()
                    .unwrap()
                    .as_any()
                    .downcast_ref::<InvertedIndex>()
                    .unwrap()
                    .shares_prewarm_state(inverted)
            );
            assert!(
                inverted.corpus_stats.initialized(),
                "request {request} discarded immutable prewarmed corpus statistics"
            );
        }
        assert!(inverted.prewarmed_query_state_ready(false));
        assert_eq!(
            inverted
                .bm25_stats_for_terms_if_loaded(&terms)
                .unwrap()
                .map(|loaded| loaded.stats),
            Some((4, 2, vec![2, 1]))
        );
    }
    let independently_loaded = InvertedIndex::load(store, None, &cache).await.unwrap();
    assert!(
        !first
            .unwrap()
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .unwrap()
            .shares_prewarm_state(&independently_loaded),
        "loading the same index into a new container must not claim shared prewarm state"
    );
}

#[tokio::test]
async fn test_deferred_posting_reader_retries_current_credentials_and_validates_metadata() {
    let storage = Storage::memory();
    let metadata_cache = Arc::new(LanceCache::with_capacity(1024 * 1024));
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(storage.clone()),
        "index".into(),
        metadata_cache.clone(),
    ));
    write_pair_partition(&store, 0, &[("alpha", "beta", 0)]).await;
    let index = load_test_index(store, vec![0]).await;
    let wrapper = RequestWrapper::default();
    let revoked = Arc::new(AtomicBool::new(true));
    let requests = Arc::new(AtomicU32::new(0));
    let policy_revoked = revoked.clone();
    let policy_requests = requests.clone();
    wrapper.policy.lock().unwrap().set_before_policy(
        "credentials",
        Arc::new(move |_, _| {
            policy_requests.fetch_add(1, Ordering::Relaxed);
            if policy_revoked.load(Ordering::Relaxed) {
                Err(Error::io("request credentials revoked"))
            } else {
                Ok(())
            }
        }),
    );
    let mut wrapped = storage;
    wrapped.apply_wrapper(&wrapper);
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(wrapped),
        "index".into(),
        metadata_cache,
    ));
    let rebound = index.with_store(store, None).unwrap().unwrap();
    assert_eq!(requests.load(Ordering::Relaxed), 0);
    let reader = &rebound.partitions[0].inverted_list.reader;
    let Err(error) = reader.get().await else {
        panic!("revoked credentials must fail when the request needs a reader");
    };
    assert!(matches!(error, Error::IO { .. }), "{error:?}");
    assert!(error.to_string().contains("request credentials revoked"));
    revoked.store(false, Ordering::Relaxed);
    let readers = futures::future::try_join_all((0..8).map(|_| reader.get()))
        .await
        .unwrap();
    assert!(readers.iter().all(|reader| Arc::ptr_eq(reader, readers[0])));
    assert!(requests.load(Ordering::Relaxed) > 0);

    let changed_store = Arc::new(LanceIndexStore::new(
        Storage::memory().into(),
        "index".into(),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut writer = changed_store
        .new_index_file(&posting_file_path(0), Arc::new(Schema::empty()))
        .await
        .unwrap();
    writer.finish().await.unwrap();
    let changed = rebound.with_store(changed_store, None).unwrap().unwrap();
    let Err(error) = changed.partitions[0].inverted_list.reader.get().await else {
        panic!("changed posting metadata must be rejected before reading data");
    };
    assert!(matches!(error, Error::Index { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("changed while reopening an immutable index")
    );
}

// Enough distinct tokens that `write_posting_lists` emits several posting-list
// batches (the default batch size is 256 rows), exercising the restructured
// producer and async send path.
const MANY_BATCH_TOKENS: u64 = 1000;
const MANY_BATCH_ROW_ID_BASE: u64 = 1000;

// Writes a single partition whose posting lists span many output batches. Each
// token `tok{i:05}` maps to row id `MANY_BATCH_ROW_ID_BASE + i`.
async fn write_partition_spanning_many_batches(store: &dyn IndexStore) {
    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    for i in 0..MANY_BATCH_TOKENS {
        // Zero-padded so tokens are inserted in sorted order, as the set expects.
        builder.tokens.get_or_add(&format!("tok{i:05}"));
        let doc_id = builder.docs.append(MANY_BATCH_ROW_ID_BASE + i, 1);
        let mut posting_list = PostingListBuilder::new(false);
        posting_list.add(doc_id, PositionRecorder::Count(1));
        builder.posting_lists.push(posting_list);
    }
    builder
        .write(store)
        .await
        .expect("writing posting lists should succeed");
}

// Correctness guard for the restructured posting-list writer. The producer now
// builds each batch in its own `spawn_cpu` call, handing the builder and the
// remaining posting lists back out so state (the cross-batch cache-group
// accumulator) is preserved, and dispatches with an async `send().await`. This
// verifies that path over many batches by checking representative tokens after
// they cross the producer/consumer boundary.
//
// Note: this does not reproduce the single-thread-pool deadlock the async send
// fixes -- that requires a 1-thread CPU pool (a process-global singleton) plus
// ~8MB of buffered posting data to trigger a consumer-side encoder flush, which
// is impractical as a lightweight unit test.
#[tokio::test]
async fn test_write_many_posting_list_batches_preserves_all_batches() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    write_partition_spanning_many_batches(store.as_ref()).await;

    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();

    // Probe tokens from the first, a middle, and the last batch to confirm they
    // remain queryable after crossing the producer/consumer boundary.
    for token_idx in [0u64, MANY_BATCH_TOKENS / 2, MANY_BATCH_TOKENS - 1] {
        let tokens = Arc::new(Tokens::new(
            vec![format!("tok{token_idx:05}")],
            DocType::Text,
        ));
        let params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
        let (row_ids, _) = index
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
        assert_eq!(
            row_ids,
            vec![MANY_BATCH_ROW_ID_BASE + token_idx],
            "token tok{token_idx:05} should map to its single document"
        );
    }
}

#[tokio::test]
async fn test_and_query_skips_partition_missing_required_term() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder0 = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder0.tokens.get_or_add("alpha");
    builder0.posting_lists.push(PostingListBuilder::new(false));
    builder0.posting_lists[0].add(0, PositionRecorder::Count(1));
    builder0.docs.append(100, 1);
    builder0.write(store.as_ref()).await.unwrap();

    let mut builder1 = InnerBuilder::new(1, false, TokenSetFormat::default());
    builder1.tokens.get_or_add("alpha");
    builder1.tokens.get_or_add("beta");
    builder1.posting_lists.push(PostingListBuilder::new(false));
    builder1.posting_lists.push(PostingListBuilder::new(false));
    builder1.posting_lists[0].add(0, PositionRecorder::Count(1));
    builder1.posting_lists[1].add(0, PositionRecorder::Count(1));
    builder1.docs.append(200, 2);
    builder1.write(store.as_ref()).await.unwrap();

    write_test_metadata(&store, vec![0, 1], InvertedIndexParams::default()).await;
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();

    let tokens = Arc::new(Tokens::new(
        vec!["alpha".to_owned(), "beta".to_owned()],
        DocType::Text,
    ));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let (mut row_ids, _) = index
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
    row_ids.sort_unstable();
    assert_eq!(
        row_ids,
        vec![200],
        "partition missing beta must not contribute alpha-only hits"
    );
}

#[tokio::test]
async fn test_fuzzy_and_groups_expansions_by_original_position() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder.tokens.get_or_add("alpha");
    builder.tokens.get_or_add("alphi");
    builder.tokens.get_or_add("beta");
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists[0].add(0, PositionRecorder::Count(1));
    builder.posting_lists[1].add(1, PositionRecorder::Count(1));
    builder.posting_lists[2].add(0, PositionRecorder::Count(1));
    builder.posting_lists[2].add(1, PositionRecorder::Count(1));
    builder.docs.append(100, 2);
    builder.docs.append(101, 2);
    builder.write(store.as_ref()).await.unwrap();

    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();
    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(10))
            .with_fuzziness(Some(1)),
    );

    let missing_position_tokens = Arc::new(Tokens::new(
        vec!["betx".to_owned(), "zzzzz".to_owned()],
        DocType::Text,
    ));
    let (missing_and_row_ids, _) = index
        .bm25_search(
            missing_position_tokens.clone(),
            params.clone(),
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert!(
        missing_and_row_ids.is_empty(),
        "fuzzy AND must require at least one expansion for every original position"
    );

    let (mut or_row_ids, _) = index
        .bm25_search(
            missing_position_tokens,
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    or_row_ids.sort_unstable();
    assert_eq!(
        or_row_ids,
        vec![100, 101],
        "OR should still match present fuzzy expansions"
    );

    let grouped_tokens = Arc::new(Tokens::new(
        vec!["alphx".to_owned(), "betx".to_owned()],
        DocType::Text,
    ));
    let (mut grouped_row_ids, _) = index
        .bm25_search(
            grouped_tokens,
            params,
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    grouped_row_ids.sort_unstable();
    assert_eq!(
        grouped_row_ids,
        vec![100, 101],
        "each original fuzzy position should match any one of its expansions"
    );
}

#[rstest::rstest]
#[tokio::test]
async fn test_fuzzy_expansion_cap_applies_to_whole_query(
    #[values(false, true)] has_independent_groups: bool,
) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    for token in ["alpha", "alphi", "beta", "beti"] {
        builder.tokens.get_or_add(token);
        builder.posting_lists.push(PostingListBuilder::new(false));
    }
    for token_id in 0..4 {
        builder.posting_lists[token_id].add(token_id as u32, PositionRecorder::Count(1));
        builder.docs.append(100 + token_id as u64, 1);
    }
    builder.write(store.as_ref()).await.unwrap();

    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();
    let partition = index.partitions[0].clone();
    let params = FtsSearchParams::new()
        .with_fuzziness(Some(1))
        .with_max_expansions(3);
    let tokens = Tokens::with_positions(
        vec!["alphx".to_owned(), "betx".to_owned()],
        if has_independent_groups {
            vec![0, 0]
        } else {
            vec![0, 1]
        },
        DocType::Text,
    )
    .with_term_groups(vec![0, 1]);

    for expanded in [
        partition.expand_fuzzy(&tokens, &params).unwrap(),
        index.expand_fuzzy_tokens(&tokens, &params).unwrap(),
        crate::scalar::inverted::final_query_tokens(
            std::slice::from_ref(&index),
            &tokens,
            &params,
            Operator::Or,
        )
        .unwrap(),
    ] {
        let expanded_terms = (0..expanded.len())
            .map(|idx| (expanded.get_token(idx).to_owned(), expanded.term_group(idx)))
            .collect::<Vec<_>>();

        assert_eq!(
            expanded_terms,
            vec![
                ("alpha".to_owned(), 0),
                ("alphi".to_owned(), 0),
                ("beta".to_owned(), 1),
            ],
            "max_expansions should cap the whole fuzzy query, not each token"
        );
        assert_eq!(
            (0..expanded.len())
                .map(|index| expanded.position(index))
                .collect::<Vec<_>>(),
            if has_independent_groups {
                vec![0, 0, 0]
            } else {
                vec![0, 0, 1]
            },
            "fuzzy expansion must preserve phrase positions separately from Match groups"
        );
    }
}

/// Write one partition holding `variants` in order, with one
/// single-token doc per variant taken from `row_ids`.
async fn write_variant_partition(
    store: &Arc<LanceIndexStore>,
    partition_id: u64,
    variants: &[&str],
    row_ids: &[u64],
) {
    let mut builder = InnerBuilder::new(partition_id, false, TokenSetFormat::default());
    for token in variants {
        builder.tokens.get_or_add(token);
        builder.posting_lists.push(PostingListBuilder::new(false));
    }
    for (local_idx, row_id) in row_ids.iter().enumerate() {
        builder.posting_lists[local_idx].add(local_idx as u32, PositionRecorder::Count(1));
        builder.docs.append(*row_id, 1);
    }
    builder.write(store.as_ref()).await.unwrap();
}

async fn write_pair_partition(
    store: &Arc<LanceIndexStore>,
    partition_id: u64,
    documents: &[(&str, &str, u64)],
) {
    write_pair_partition_with_position(store, partition_id, documents, false).await;
}

/// [`write_pair_partition`] that, with `with_position`, records each
/// document's left token at position 0 and its right token at position 1.
async fn write_pair_partition_with_position(
    store: &Arc<LanceIndexStore>,
    partition_id: u64,
    documents: &[(&str, &str, u64)],
    with_position: bool,
) {
    let mut builder = InnerBuilder::new(partition_id, with_position, TokenSetFormat::default());
    let mut postings = BTreeMap::<String, PostingListBuilder>::new();
    for (left, right, row_id) in documents {
        let doc_id = builder.docs.append(*row_id, 2);
        for (position, token) in [left, right].into_iter().enumerate() {
            let recorder = if with_position {
                PositionRecorder::Position(vec![position as u32].into())
            } else {
                PositionRecorder::Count(1)
            };
            postings
                .entry((*token).to_owned())
                .or_insert_with(|| PostingListBuilder::new(with_position))
                .add(doc_id, recorder);
        }
    }
    for (token, posting) in postings {
        builder.tokens.get_or_add(&token);
        builder.posting_lists.push(posting);
    }
    builder.write(store.as_ref()).await.unwrap();
}

async fn load_test_index(
    store: Arc<LanceIndexStore>,
    partition_ids: Vec<u64>,
) -> Arc<InvertedIndex> {
    write_test_metadata(&store, partition_ids, InvertedIndexParams::default()).await;
    InvertedIndex::load(store, None, &LanceCache::with_capacity(4096))
        .await
        .unwrap()
}

fn token_positions(tokens: &Tokens) -> Vec<(String, u32)> {
    (0..tokens.len())
        .map(|index| (tokens.get_token(index).to_owned(), tokens.position(index)))
        .collect()
}

async fn prepared_results(
    indices: &[Arc<InvertedIndex>],
    prepared: Arc<crate::scalar::inverted::PreparedBm25Query>,
    params: Arc<FtsSearchParams>,
) -> Vec<(u64, u32)> {
    let mut results = Vec::new();
    for index in indices {
        let documents = index
            .bm25_search_prepared_documents(
                prepared.clone(),
                params.clone(),
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        results.extend(
            documents
                .into_iter()
                .map(|document| (document.row_id, document.score.0.to_bits())),
        );
    }
    results.sort_unstable();
    results
}

#[rstest::rstest]
#[case::match_query(None)]
#[case::phrase(Some(0))]
#[tokio::test]
async fn test_posting_admission_preserves_ranked_hits(#[case] slop: Option<u32>) {
    let store = Arc::new(LanceIndexStore::new(
        Storage::memory().into(),
        lance_io::storage::Path::from("index"),
        Arc::new(LanceCache::no_cache()),
    ));
    let phrase = slop.is_some();
    let terms = if phrase {
        vec!["alpha".to_owned(), "beta".to_owned()]
    } else {
        (0..16).map(|i| format!("word{i:02}")).collect()
    };
    for id in 0..2 {
        let mut builder = InnerBuilder::new(id, phrase, TokenSetFormat::default());
        for term in &terms {
            builder.tokens.get_or_add(term);
            builder.posting_lists.push(PostingListBuilder::new(phrase));
        }
        if phrase {
            // A large position stream with a phrase in every other row.
            for row in 0..1024u32 {
                let doc = builder
                    .docs
                    .append(id * 1024 + u64::from(row), 192 * 128 + row);
                builder.posting_lists[0].add(
                    doc,
                    PositionRecorder::Position((0..192).map(|i| i * 128).collect()),
                );
                builder.posting_lists[1]
                    .add(doc, PositionRecorder::Position(vec![1 + row % 2].into()));
            }
        } else {
            // Match skips positions. Vary frequencies across dense lists so
            // their joint backing dominates lengths and scoring scratch.
            for row in 0..8192u32 {
                let frequency = if row % 2 == 0 { 1 } else { 16384 };
                let doc = builder.docs.append(
                    id * 8192 + u64::from(row),
                    frequency * terms.len() as u32 + row,
                );
                for posting in &mut builder.posting_lists {
                    posting.add(doc, PositionRecorder::Count(frequency));
                }
            }
        }
        builder.write(store.as_ref()).await.unwrap();
    }
    let (index, _cache) = load_prewarmed_index(
        store,
        vec![0, 1],
        InvertedIndexParams::default().with_position(phrase),
    )
    .await;
    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(8))
            .with_phrase_slop(slop),
    );
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(&index),
            Tokens::new(terms, DocType::Text),
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let search = async |memory| {
        let (docs, locations) = index
            .bm25_search_prepared_with_locations(
                prepared.clone(),
                params.clone(),
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                memory,
            )
            .await?;
        Result::Ok(
            docs.iter()
                .zip(locations.iter())
                .map(|(doc, &location)| (doc.row_id, doc.score.0.to_bits(), location))
                .collect::<Vec<_>>(),
        )
    };
    let expected = search(None).await.unwrap();
    assert_eq!(expected.len(), 8);
    if slop.is_some() {
        assert!(expected.iter().all(|(row, _, _)| row % 2 == 0));
    }

    // Measure the exact joined inputs, including deduplication of shared
    // backing. Neither query may fit two partitions in the scoring budget.
    let probe: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 24));
    let accounting = FtsSearchMemory::for_pool(&probe).unwrap();
    let mut sizes = Vec::with_capacity(index.partitions.len());
    for part in index.partitions.iter() {
        let _permit = accounting.admit_partition().await;
        let postings = part
            .fetch_posting_lists(
                prepared.tokens(),
                &params,
                Operator::And,
                &NoOpMetricsCollector,
                PostingLoadOptions::cache_aware_exact(),
                None,
                Some(&accounting),
            )
            .await
            .unwrap()
            .unwrap();
        sizes.push(probe.reserved());
        drop(postings);
        assert_eq!(probe.reserved(), 0);
    }
    let budget = sizes.iter().max().unwrap() + (160 << 10);
    assert!(
        sizes.iter().sum::<usize>() > budget,
        "posting sizes: {sizes:?}"
    );
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(budget));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let actual = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        search(Some(memory.clone())),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(pool.reserved(), 0);

    // Posting progress cannot bypass the hard limit for other allocations.
    let tiny: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1));
    let error = search(FtsSearchMemory::for_pool(&tiny)).await.unwrap_err();
    assert!(
        matches!(&error, Error::External { source }
        if matches!(source.downcast_ref::<DataFusionError>(),
            Some(DataFusionError::ResourcesExhausted(message)) if message.contains("FTS search"))),
        "{error:?}"
    );
    assert_eq!(tiny.reserved(), 0);

    let cursor = FtsSearchAfter::from_raw(expected[0].1, expected[0].0);
    let page = async |pool, memory| {
        index
            .bm25_search_prepared_after_with_memory(
                prepared.clone(),
                params.clone(),
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                Some(cursor),
                1.0,
                None,
                pool,
                memory,
            )
            .await
            .unwrap()
            .iter()
            .map(|&(id, score)| (id, score.to_bits()))
            .collect::<Vec<_>>()
    };
    let expected_page = page(None, None).await;
    assert!(!expected_page.is_empty());
    assert_eq!(page(Some(pool.clone()), Some(memory)).await, expected_page);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn test_prepared_locations_follow_hits_and_hold_their_search_memory() {
    let store = Arc::new(LanceIndexStore::new(
        Storage::memory().into(),
        lance_io::storage::Path::from("index"),
        Arc::new(LanceCache::no_cache()),
    ));
    write_pair_partition(&store, 7, &[("skip", "other", 11), ("alpha", "beta", 12)]).await;
    write_pair_partition(&store, 42, &[("alpha", "beta", 21), ("skip", "other", 22)]).await;
    let index = load_test_index(store, vec![7, 42]).await;
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(2)));
    let prepared = crate::scalar::inverted::prepare_bm25_query(
        std::slice::from_ref(&index),
        Tokens::new(vec!["alpha".to_owned()], DocType::Text),
        &params,
        None,
        None,
    )
    .await
    .unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
    let (documents, locations) = index
        .bm25_search_prepared_with_locations(
            Arc::new(prepared),
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            FtsSearchMemory::for_pool(&pool),
        )
        .await
        .unwrap();

    assert_eq!(documents.len(), 2);
    assert_eq!(locations.len(), 2);
    let mut hits: Vec<_> = documents
        .iter()
        .zip(locations.iter())
        .map(|(document, &location)| (document.row_id, location))
        .collect();
    hits.sort_unstable();
    assert_eq!(hits, [(12, (7, 1)), (21, (42, 0))]);
    drop(documents);
    assert_eq!(
        pool.reserved(),
        locations.rows.capacity() * size_of::<(u64, u32)>()
    );
    drop(locations);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn test_sync_df_requires_all_segments_and_preserves_scorer_bits() {
    let first_dir = TempObjDir::default();
    let first_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        first_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_pair_partition(
        &first_store,
        0,
        &[("alpha", "beta", 100), ("alpha", "gamma", 101)],
    )
    .await;
    write_test_metadata(&first_store, vec![0], InvertedIndexParams::default()).await;
    let first_cache = Arc::new(LanceCache::with_capacity(4096));
    let first = InvertedIndex::load(first_store, None, first_cache.as_ref())
        .await
        .unwrap();

    let second_dir = TempObjDir::default();
    let second_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        second_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_pair_partition(&second_store, 0, &[("alpha", "beta", 200)]).await;
    write_test_metadata(&second_store, vec![0], InvertedIndexParams::default()).await;
    let second_cache = Arc::new(LanceCache::with_capacity(4096));
    let second = InvertedIndex::load(second_store, None, second_cache.as_ref())
        .await
        .unwrap();

    let indices = vec![first.clone(), second.clone()];
    let terms = vec!["alpha".to_string(), "beta".to_string()];
    assert!(
        crate::scalar::inverted::bm25_scorer_from_loaded_stats_with_enabled(
            &indices, &terms, false
        )
        .unwrap()
        .is_none(),
        "the kill switch must return before any readiness-dependent work"
    );
    assert!(first.corpus_stats.get().is_none());
    assert!(second.corpus_stats.get().is_none());
    assert!(
        crate::scalar::inverted::bm25_scorer_from_loaded_stats_with_enabled(&indices, &terms, true)
            .unwrap()
            .is_none(),
        "non-prewarmed segments must use the asynchronous path"
    );

    first
        .prewarm_with_options(&FtsPrewarmOptions::default())
        .await
        .unwrap();
    assert!(
        crate::scalar::inverted::bm25_scorer_from_loaded_stats_with_enabled(&indices, &terms, true)
            .unwrap()
            .is_none(),
        "one ready and one cold segment must fall back as one query"
    );

    second.aggregate_corpus_stats().await.unwrap();
    assert!(second.corpus_stats.get().is_some());
    assert!(!second.partitions[0].inverted_list.posting_lengths_loaded());
    assert!(
        crate::scalar::inverted::bm25_scorer_from_loaded_stats_with_enabled(&indices, &terms, true)
            .unwrap()
            .is_none(),
        "loaded corpus stats with stale posting metadata must still fall back atomically"
    );

    second
        .prewarm_with_options(&FtsPrewarmOptions::default())
        .await
        .unwrap();
    let (fast, token_ids) =
        crate::scalar::inverted::bm25_scorer_from_loaded_stats_with_enabled(&indices, &terms, true)
            .unwrap()
            .unwrap();
    for (index, token_ids) in indices.iter().zip(&token_ids) {
        let expected = index
            .partitions
            .iter()
            .flat_map(|partition| terms.iter().map(|term| partition.tokens.get(term)))
            .collect::<Vec<_>>();
        assert_eq!(token_ids.as_ref(), expected, "ids must be partition-major");
    }
    let mut async_stats = Vec::with_capacity(indices.len());
    for index in &indices {
        async_stats.push(index.bm25_stats_for_terms(&terms, None).await.unwrap());
    }
    let slow = crate::scalar::inverted::merge_loaded_bm25_stats(&terms, async_stats)
        .unwrap()
        .unwrap();
    assert_eq!(fast.total_tokens, slow.total_tokens);
    assert_eq!(fast.num_docs, slow.num_docs);
    assert_eq!(fast.token_docs, slow.token_docs);
    assert_eq!(fast.total_tokens, 6);
    assert_eq!(fast.num_docs, 3);
    assert_eq!(
        fast.token_docs,
        HashMap::from([("alpha".to_string(), 3), ("beta".to_string(), 2)])
    );
    for term in &terms {
        assert_eq!(
            fast.query_weight(term).to_bits(),
            slow.query_weight(term).to_bits(),
            "query weight changed for {term}"
        );
    }
    for (frequency, doc_tokens) in [(1, 1), (1, 2), (3, 7)] {
        assert_eq!(
            fast.doc_weight(frequency, doc_tokens).to_bits(),
            slow.doc_weight(frequency, doc_tokens).to_bits()
        );
    }

    let tokens = Arc::new(Tokens::new(
        vec!["alpha".to_string(), "beta".to_string()],
        DocType::Text,
    ));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let fast_prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            &indices,
            tokens.as_ref().clone(),
            params.as_ref(),
            None,
            None,
        )
        .await
        .unwrap(),
    );
    assert_eq!(fast_prepared.scorer().token_docs, fast.token_docs);
    assert!(fast_prepared.term_ids().is_some());
    let slow_prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            &indices,
            tokens.as_ref().clone(),
            params.as_ref(),
            None,
            Some(slow),
        )
        .await
        .unwrap(),
    );
    assert!(
        slow_prepared.term_ids().is_none(),
        "an injected scorer resolves no dictionary ids"
    );
    assert_eq!(
        prepared_results(&indices, fast_prepared, params.clone()).await,
        prepared_results(&indices, slow_prepared, params).await,
        "the synchronous scorer must preserve final score bits"
    );
}

async fn prepared_documents(
    index: &InvertedIndex,
    prepared: Arc<crate::scalar::inverted::PreparedBm25Query>,
    params: FtsSearchParams,
    operator: Operator,
) -> Vec<(u64, u32)> {
    let mut results = index
        .bm25_search_prepared_documents(
            prepared,
            Arc::new(params),
            operator,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap()
        .into_iter()
        .map(|document| (document.row_id, document.score.0.to_bits()))
        .collect::<Vec<_>>();
    results.sort_unstable();
    results
}

/// Load and fully prewarm an index. The index only holds a weak cache
/// reference, so the caller keeps the returned cache alive.
async fn load_prewarmed_index(
    store: Arc<LanceIndexStore>,
    partition_ids: Vec<u64>,
    params: InvertedIndexParams,
) -> (Arc<InvertedIndex>, LanceCache) {
    write_test_metadata(&store, partition_ids, params).await;
    let cache = LanceCache::with_capacity(1 << 20);
    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    index
        .prewarm_with_options(&FtsPrewarmOptions::default())
        .await
        .unwrap();
    (index, cache)
}

/// The same prepared statistics without recorded dictionary ids, so every
/// partition looks its tokens up again.
fn without_term_ids(
    prepared: &crate::scalar::inverted::PreparedBm25Query,
) -> Arc<crate::scalar::inverted::PreparedBm25Query> {
    Arc::new(crate::scalar::inverted::PreparedBm25Query::from_parts(
        prepared.tokens().clone(),
        prepared.scorer().clone(),
        true,
    ))
}

#[rstest::rstest]
// The repeated "alpha" maps two query positions to one unique term.
#[case::and(&["alpha", "beta", "alpha"], Operator::And, 0, None, vec![0, 8])]
#[case::or(&["alpha", "beta", "alpha"], Operator::Or, 0, None, vec![0, 1, 2, 3, 4, 5, 6, 8])]
#[case::phrase(&["alpha", "beta"], Operator::And, 0, Some(0), vec![0])]
// "alphx" expands to "alpha" and "alphb" at one query position.
#[case::fuzzy_and(&["alphx", "beta"], Operator::And, 1, None, vec![0, 2, 6, 8])]
#[case::fuzzy_or(&["alphx", "beta"], Operator::Or, 1, None, vec![0, 1, 2, 3, 4, 5, 6, 7, 8])]
#[case::fuzzy_phrase(&["alphx", "beta"], Operator::And, 1, Some(0), vec![0, 2, 6])]
#[tokio::test]
async fn test_prepared_term_ids_search_like_dictionary_lookups(
    #[case] query: &[&str],
    #[case] operator: Operator,
    #[case] edit_distance: u32,
    #[case] phrase_slop: Option<u32>,
    #[case] expected_rows: Vec<u64>,
) {
    let dir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    // Partition 0 holds both expansions of "alphx", so fuzzy leaves union two
    // postings at one position; row 8 has both terms but not as a phrase.
    // AND and phrase leaves must skip partition 1 (no "beta") and partition 2
    // (neither expansion). Partition 3 holds only "alphb": exact leaves skip
    // it, fuzzy leaves must not.
    let partitions: [&[(&str, &str, u64)]; 4] = [
        &[
            ("alpha", "beta", 0),
            ("alpha", "gamma", 1),
            ("alphb", "beta", 2),
            ("beta", "alpha", 8),
        ],
        &[("alpha", "gamma", 3)],
        &[("beta", "delta", 4), ("beta", "gamma", 5)],
        &[("alphb", "beta", 6), ("alphb", "gamma", 7)],
    ];
    for (partition_id, documents) in partitions.into_iter().enumerate() {
        write_pair_partition_with_position(&store, partition_id as u64, documents, true).await;
    }
    let (index, _cache) = load_prewarmed_index(
        store,
        vec![0, 1, 2, 3],
        InvertedIndexParams::default().with_position(true),
    )
    .await;
    let params = FtsSearchParams::new()
        .with_limit(Some(10))
        .with_fuzziness(Some(edit_distance))
        .with_phrase_slop(phrase_slop);
    let tokens = Tokens::new(
        query.iter().map(|token| (*token).to_owned()).collect(),
        DocType::Text,
    );
    let prepared = crate::scalar::inverted::prepare_bm25_query(
        std::slice::from_ref(&index),
        tokens,
        &params,
        None,
        None,
    )
    .await
    .unwrap();
    assert!(prepared.term_ids().is_some());

    let resolved =
        prepared_documents(&index, Arc::new(prepared.clone()), params.clone(), operator).await;
    let looked_up = prepared_documents(&index, without_term_ids(&prepared), params, operator).await;
    assert_eq!(resolved, looked_up);
    assert_eq!(
        resolved
            .iter()
            .map(|(row_id, _)| *row_id)
            .collect::<Vec<_>>(),
        expected_rows
    );
}

#[tokio::test]
async fn test_prepared_term_ids_apply_only_to_their_segment() {
    let prepared_dir = TempObjDir::default();
    let prepared_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        prepared_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_pair_partition(&prepared_store, 0, &[("alpha", "beta", 0)]).await;
    let (prepared_index, _prepared_cache) =
        load_prewarmed_index(prepared_store, vec![0], InvertedIndexParams::default()).await;

    // "aaa" shifts every id, so reusing the prepared segment's id for "alpha"
    // here would match the "aaa beta" document instead.
    let other_dir = TempObjDir::default();
    let other_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        other_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_pair_partition(
        &other_store,
        0,
        &[("aaa", "beta", 10), ("alpha", "beta", 11)],
    )
    .await;
    let other_index = load_test_index(other_store, vec![0]).await;

    let prepared = crate::scalar::inverted::prepare_bm25_query(
        std::slice::from_ref(&prepared_index),
        Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text),
        &FtsSearchParams::new().with_limit(Some(10)),
        None,
        None,
    )
    .await
    .unwrap();
    assert!(prepared.term_ids().is_some());

    let params = FtsSearchParams::new().with_limit(Some(10));
    let resolved = prepared_documents(
        &other_index,
        Arc::new(prepared.clone()),
        params.clone(),
        Operator::And,
    )
    .await;
    let looked_up = prepared_documents(
        &other_index,
        without_term_ids(&prepared),
        params,
        Operator::And,
    )
    .await;
    assert_eq!(resolved, looked_up);
    assert_eq!(
        resolved
            .iter()
            .map(|(row_id, _)| *row_id)
            .collect::<Vec<_>>(),
        vec![11]
    );
}

#[tokio::test]
async fn test_canonical_fuzzy_rewrite_is_independent_of_segment_and_partition_shape() {
    let documents = [
        ("alpha", "beta", 100),
        ("alpha", "betb", 101),
        ("alphb", "beta", 102),
        ("alphb", "betb", 103),
        ("alphc", "beta", 104),
        ("alphc", "betb", 105),
        ("alphd", "beta", 106),
        ("alphd", "betb", 107),
    ];

    let single_dir = TempObjDir::default();
    let single_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        single_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_pair_partition(&single_store, 0, &documents).await;
    let single = vec![load_test_index(single_store, vec![0]).await];

    let partitioned_dir = TempObjDir::default();
    let partitioned_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        partitioned_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    for (partition_id, document) in documents.iter().enumerate() {
        write_pair_partition(
            &partitioned_store,
            partition_id as u64,
            std::slice::from_ref(document),
        )
        .await;
    }
    let partitioned =
        vec![load_test_index(partitioned_store, (0_u64..documents.len() as u64).collect()).await];

    let mut segmented = Vec::with_capacity(documents.len());
    let mut segmented_dirs = Vec::with_capacity(documents.len());
    for document in &documents {
        let segment_dir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            segment_dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        write_pair_partition(&store, 0, std::slice::from_ref(document)).await;
        segmented.push(load_test_index(store, vec![0]).await);
        segmented_dirs.push(segment_dir);
    }

    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(10))
            .with_fuzziness(Some(1))
            .with_max_expansions(5),
    );
    let query_tokens = Tokens::new(vec!["alphx".to_owned(), "betx".to_owned()], DocType::Text);
    let expected_tokens = vec![
        ("alpha".to_owned(), 0),
        ("alphb".to_owned(), 0),
        ("alphc".to_owned(), 0),
        ("alphd".to_owned(), 0),
        ("beta".to_owned(), 1),
    ];

    let mut layouts = vec![single, partitioned, segmented.clone()];
    let mut reversed_segments = segmented;
    reversed_segments.reverse();
    layouts.push(reversed_segments);

    let mut all_results = Vec::new();
    for indices in layouts {
        let prepared = Arc::new(
            crate::scalar::inverted::prepare_bm25_query(
                &indices,
                query_tokens.clone(),
                params.as_ref(),
                None,
                None,
            )
            .await
            .unwrap(),
        );
        assert_eq!(token_positions(prepared.tokens()), expected_tokens);
        assert_eq!(prepared.scorer().total_tokens, 16);
        assert_eq!(prepared.scorer().num_docs, 8);
        assert_eq!(
            prepared.scorer().token_docs,
            HashMap::from([
                ("alpha".to_owned(), 2),
                ("alphb".to_owned(), 2),
                ("alphc".to_owned(), 2),
                ("alphd".to_owned(), 2),
                ("beta".to_owned(), 4),
            ])
        );
        all_results.push(prepared_results(&indices, prepared, params.clone()).await);
    }

    assert_eq!(
        all_results[0]
            .iter()
            .map(|(row_id, _)| *row_id)
            .collect::<Vec<_>>(),
        vec![100, 102, 104, 106]
    );
    assert!(all_results.windows(2).all(|pair| pair[0] == pair[1]));
}

#[tokio::test]
async fn test_fuzzy_injected_scorer_requires_prepared_vocabulary() {
    let subset_dir = TempObjDir::default();
    let subset_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        subset_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_variant_partition(&subset_store, 0, &["lance"], &[100]).await;
    let subset = load_test_index(subset_store, vec![0]).await;

    let other_dir = TempObjDir::default();
    let other_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        other_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_variant_partition(&other_store, 0, &["lancd"], &[200]).await;
    let other = load_test_index(other_store, vec![0]).await;

    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(10))
            .with_fuzziness(Some(1))
            .with_max_expansions(1),
    );
    let query_tokens = Tokens::new(vec!["lancx".to_owned()], DocType::Text);
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            &[subset.clone(), other],
            query_tokens.clone(),
            params.as_ref(),
            None,
            None,
        )
        .await
        .unwrap(),
    );
    assert_eq!(
        token_positions(prepared.tokens()),
        vec![("lancd".to_owned(), 0)]
    );

    let error = subset
        .bm25_search(
            Arc::new(query_tokens),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            Some(prepared.scorer().as_ref()),
        )
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains(
            "fuzzy BM25 search cannot use an injected scorer without its prepared vocabulary"
        ),
        "unexpected scorer-only fuzzy error: {error}"
    );

    let (row_ids, _) = subset
        .bm25_search_prepared(
            prepared,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    assert!(row_ids.is_empty());

    let exact_tokens = Arc::new(Tokens::new(vec!["lance".to_owned()], DocType::Text));
    let exact_params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let exact_scorer = subset
        .bm25_base_scorer(exact_tokens.as_ref(), exact_params.as_ref(), None)
        .await
        .unwrap();
    let (row_ids, _) = subset
        .bm25_search(
            exact_tokens,
            exact_params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            Some(&exact_scorer),
        )
        .await
        .unwrap();
    assert_eq!(row_ids, vec![100]);
}

#[tokio::test]
async fn test_unicode_fuzzy_prefix_uses_character_boundaries() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_variant_partition(&store, 0, &["éclair"], &[100]).await;
    let index = load_test_index(store, vec![0]).await;
    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(10))
            .with_fuzziness(Some(1))
            .with_prefix_length(1),
    );

    let (row_ids, _) = index
        .bm25_search(
            Arc::new(Tokens::new(vec!["éclait".to_owned()], DocType::Text)),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(row_ids, vec![100]);

    let (row_ids, _) = index
        .bm25_search(
            Arc::new(Tokens::new(vec!["àclait".to_owned()], DocType::Text)),
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert!(row_ids.is_empty());
}

#[tokio::test]
async fn test_fuzzy_expansion_uses_unicode_scalar_edit_distance() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_variant_partition(
        &store,
        0,
        &["بسرعة", "café", "éclair", "êclair"],
        &[100, 101, 102, 103],
    )
    .await;
    let index = load_test_index(store, vec![0]).await;
    let params = FtsSearchParams::new()
        .with_fuzziness(Some(1))
        .with_max_expansions(10);

    for (query, expected) in [
        // The inserted Arabic letter is two UTF-8 bytes but one scalar value.
        ("بسرع", vec!["بسرعة"]),
        // An ASCII query must still match a non-ASCII scalar substitution.
        ("cafe", vec!["café"]),
        // Replacing one accented scalar must cost one edit, not two bytes.
        ("èclair", vec!["éclair", "êclair"]),
    ] {
        let tokens = Tokens::new(vec![query.to_owned()], DocType::Text);
        let expanded = index.expand_fuzzy_tokens(&tokens, &params).unwrap();
        assert_eq!(
            token_positions(&expanded)
                .into_iter()
                .map(|(token, _)| token)
                .collect::<Vec<_>>(),
            expected,
            "fuzzy expansion must count Unicode scalar edits for {query:?}"
        );
    }
}

#[tokio::test]
async fn test_unicode_fuzzy_cap_order_is_independent_of_partition_shape() {
    let single_dir = TempObjDir::default();
    let single_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        single_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_variant_partition(
        &single_store,
        0,
        &["cafe", "cafè", "café", "cafê"],
        &[100, 101, 102, 103],
    )
    .await;
    let single = load_test_index(single_store, vec![0]).await;

    let split_dir = TempObjDir::default();
    let split_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        split_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_variant_partition(&split_store, 0, &["cafè", "cafê"], &[101, 103]).await;
    write_variant_partition(&split_store, 1, &["cafe", "café"], &[100, 102]).await;
    let split = load_test_index(split_store, vec![0, 1]).await;

    let params = FtsSearchParams::new()
        .with_fuzziness(Some(1))
        .with_max_expansions(3);
    let query = Tokens::new(vec!["café".to_owned()], DocType::Text);
    let expected = vec![
        ("cafe".to_owned(), 0),
        ("cafè".to_owned(), 0),
        ("café".to_owned(), 0),
    ];

    for index in [single, split] {
        let expanded = index.expand_fuzzy_tokens(&query, &params).unwrap();
        assert_eq!(
            token_positions(&expanded),
            expected,
            "the Unicode fuzzy cap must select the same lexicographic prefix across layouts"
        );
    }
}

#[tokio::test]
async fn test_json_fuzzy_prefix_keeps_path_and_type_exact() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_variant_partition(
        &store,
        0,
        &["other,str,éclair", "payload,str,éclair"],
        &[101, 100],
    )
    .await;
    let index = load_test_index(store, vec![0]).await;
    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(10))
            .with_fuzziness(None)
            .with_prefix_length(1),
    );
    let (row_ids, _) = index
        .bm25_search(
            Arc::new(Tokens::new(
                vec!["payload,str,éclait".to_owned()],
                DocType::Json,
            )),
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(row_ids, vec![100]);
}

#[tokio::test]
async fn test_fuzzy_expansion_cap_is_global_across_partitions() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    write_variant_partition(&store, 0, &["alpha", "alphb"], &[100, 101]).await;
    write_variant_partition(&store, 1, &["alphc", "alphd"], &[102, 103]).await;
    write_test_metadata(&store, vec![0, 1], InvertedIndexParams::default()).await;
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();

    let params = FtsSearchParams::new()
        .with_fuzziness(Some(1))
        .with_max_expansions(3);
    let tokens = Tokens::new(vec!["alphx".to_owned()], DocType::Text);

    let expanded = index.expand_fuzzy_tokens(&tokens, &params).unwrap();
    let expanded_terms = (0..expanded.len())
        .map(|idx| expanded.get_token(idx).to_owned())
        .collect::<Vec<_>>();
    assert_eq!(
        expanded_terms,
        vec!["alpha".to_owned(), "alphb".to_owned(), "alphc".to_owned()],
        "max_expansions must cap the whole query across partitions, \
             in lexicographic order"
    );
}

#[tokio::test]
async fn test_last_as_prefix_expands_only_the_last_query_term() {
    let dir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_variant_partition(&store, 0, &["lazy", "lazz", "wal", "walk"], &[0, 1, 2, 3]).await;
    write_variant_partition(
        &store,
        1,
        &["walnut", "wax", "éclair", "éclat"],
        &[4, 5, 6, 7],
    )
    .await;
    let index = load_test_index(store, vec![0, 1]).await;
    let expand = |query: &[&str], params: FtsSearchParams| {
        let tokens = Tokens::new(
            query.iter().map(|term| term.to_string()).collect(),
            DocType::Text,
        );
        token_positions(&index.expand_fuzzy_tokens(&tokens, &params).unwrap())
    };
    let prefix = FtsSearchParams::new().with_last_as_prefix(true);

    // `lazy` stays exact and `wal` matches every term that starts with it,
    // including itself, across both partitions.
    assert_eq!(
        expand(&["lazy", "wal"], prefix.clone()),
        vec![
            ("lazy".into(), 0),
            ("wal".into(), 1),
            ("walk".into(), 1),
            ("walnut".into(), 1),
        ]
    );
    // Only the last position is a prefix. `la` matches nothing exactly.
    assert_eq!(
        expand(&["la", "wax"], prefix.clone()),
        vec![("wax".into(), 1)]
    );
    // The prefix is a byte prefix of a whole character, so `é` finds both.
    assert_eq!(
        expand(&["écl"], prefix.clone()),
        vec![("éclair".into(), 0), ("éclat".into(), 0)]
    );
    // Expansions share `max_expansions` and keep the smallest terms.
    assert_eq!(
        expand(&["wa"], prefix.clone().with_max_expansions(2)),
        vec![("wal".into(), 0), ("walk".into(), 0)]
    );
    // Fuzzy options still apply to the other terms.
    assert_eq!(
        expand(&["lazx", "walk"], prefix.with_fuzziness(Some(1))),
        vec![("lazy".into(), 0), ("lazz".into(), 0), ("walk".into(), 1)]
    );
    // Without the flag `wal` is an exact term.
    assert_eq!(
        expand(&["wal"], FtsSearchParams::new().with_fuzziness(Some(1))),
        vec![("wal".into(), 0), ("walk".into(), 0), ("wax".into(), 0)]
    );
}

#[tokio::test]
async fn test_last_as_prefix_flat_search_expands_unindexed_terms() {
    let dir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_variant_partition(&store, 0, &["walk"], &[0]).await;
    let index = load_test_index(store, vec![0]).await;
    let flat = arrow_array::record_batch!(
        ("text", Utf8, ["lazy walrus", "lazy cat", "wall"]),
        ("_rowid", UInt64, [1_u64, 2, 3])
    )
    .unwrap();
    let input = Box::pin(RecordBatchStreamAdapter::new(
        flat.schema(),
        stream::iter([Ok(flat.clone())]),
    ));
    let tokenizer = index.tokenizer();
    let (output, _, prepared) = flat_bm25_search_stream_with_fuzzy_and_scorer(
        input,
        "text".into(),
        "lazy wal".into(),
        tokenizer.clone(),
        tokenizer,
        std::slice::from_ref(&index),
        None,
        FlatBm25SearchOptions {
            target_batch_size: 10,
            elapsed_compute: None,
            document_granularity: DocumentGranularity::Row,
            operator: Operator::And,
            boost: 1.0,
            phrase_slop: None,
        },
        FlatBm25FuzzyOptions {
            last_as_prefix: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let mut rows = output
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
        .iter()
        .flat_map(|batch| {
            batch[ROW_ID]
                .as_primitive::<arrow_array::types::UInt64Type>()
                .values()
                .to_vec()
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    assert_eq!(rows, vec![1]);
    assert_eq!(
        token_positions(prepared.unwrap().tokens()),
        // The default analyzer stems `lazy` to `lazi`, and the prefix is the
        // analyzed `wal`.
        vec![
            ("lazi".into(), 0),
            ("walk".into(), 1),
            ("wall".into(), 1),
            ("walrus".into(), 1),
        ]
    );
}

#[tokio::test]
async fn test_fuzzy_and_mixed_vocabulary_with_indexed_statistics() {
    let dir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_pair_partition(&store, 0, &[("cat", "dog", 0)]).await;
    let index = load_test_index(store, vec![0]).await;
    let flat = arrow_array::record_batch!(("text", Utf8, ["bat dog"]), ("_rowid", UInt64, [1_u64]))
        .unwrap();
    let stats = MemBM25Scorer::new(2, 1, HashMap::from([("cat".into(), 1), ("dog".into(), 1)]));
    for base in [None, Some(stats)] {
        let input = Box::pin(RecordBatchStreamAdapter::new(
            flat.schema(),
            stream::iter([Ok(flat.clone())]),
        ));
        let tokenizer = index.tokenizer();
        let (output, scorer, prepared) = flat_bm25_search_stream_with_fuzzy_and_scorer(
            input,
            "text".into(),
            "cat dog".into(),
            tokenizer.clone(),
            tokenizer,
            std::slice::from_ref(&index),
            base,
            FlatBm25SearchOptions {
                target_batch_size: 10,
                elapsed_compute: None,
                document_granularity: DocumentGranularity::Row,
                operator: Operator::And,
                boost: 1.0,
                phrase_slop: None,
            },
            FlatBm25FuzzyOptions {
                fuzziness: Some(1),
                max_expansions: 2,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let rows: usize = output
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(rows, 0);
        assert_eq!(
            token_positions(prepared.unwrap().tokens()),
            vec![("cat".into(), 0), ("dog".into(), 1)]
        );
        assert_eq!(scorer.num_docs(), 2);
        assert_eq!(
            scorer.token_docs,
            HashMap::from([("cat".into(), 1), ("dog".into(), 2)])
        );
    }
}

#[tokio::test]
async fn test_fuzzy_and_budget_redistributes_across_required_groups() {
    let dir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_variant_partition(
        &store,
        0,
        &["aapa", "abpa", "alpa", "beta", "betb", "betc", "zz"],
        &[0, 1, 2, 3, 4, 5, 6],
    )
    .await;
    let index = load_test_index(store, vec![0]).await;
    // zz has just one choice. Dense groups divide the remaining slots, with
    // the tie going to alpa in either input order. Its exact match sorts last.
    let rounds = ["alpa", "beta", "zz", "aapa", "betb", "abpa", "betc"];
    for sources in [["alpa", "beta", "zz"], ["zz", "beta", "alpa"]] {
        let tokens = Tokens::new(sources.map(str::to_owned).into(), DocType::Text);
        for budget in 0..=rounds.len() + 1 {
            let params = FtsSearchParams::new()
                .with_fuzziness(Some(1))
                .with_max_expansions(budget);
            let prepared = crate::scalar::inverted::prepare_bm25_query_with_operator(
                std::slice::from_ref(&index),
                tokens.clone(),
                &params,
                Operator::And,
                None,
                None,
            )
            .await
            .unwrap();
            let actual: BTreeSet<_> = prepared
                .tokens()
                .as_ref()
                .into_iter()
                .map(String::as_str)
                .collect();
            assert_eq!(actual, rounds.iter().take(budget).copied().collect());
            assert_eq!(prepared.has_all_query_positions(), budget >= sources.len());
        }
    }
    // Two occurrences of a required group cost two slots. Same-position
    // source alternatives share one group, including duplicate analyzer output.
    let tokens = Tokens::try_from_parts(
        ["alpa", "beta", "alpa", "alpa"].map(str::to_owned).into(),
        vec![0, 0, 0, 1],
        vec![0, 0, 0, 1],
        DocType::Text,
    )
    .unwrap();
    let params = FtsSearchParams::new()
        .with_fuzziness(Some(1))
        .with_max_expansions(2);
    let prepared = crate::scalar::inverted::prepare_bm25_query_with_operator(
        &[index],
        tokens,
        &params,
        Operator::And,
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        token_positions(prepared.tokens()),
        vec![("alpa".into(), 0), ("alpa".into(), 1)]
    );
    assert!(prepared.has_all_query_positions());
}

#[tokio::test]
async fn test_fuzzy_candidate_merge_stays_bounded_across_partitions() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    write_variant_partition(&store, 0, &["alphd", "alphe"], &[100, 101]).await;
    write_variant_partition(&store, 1, &["alpha", "alphf"], &[102, 103]).await;
    write_variant_partition(&store, 2, &["alphb", "alphc"], &[104, 105]).await;
    let index = load_test_index(store, vec![0, 1, 2]).await;
    let params = FtsSearchParams::new().with_fuzziness(Some(1));
    let limit = 2;
    let mut candidates = BTreeSet::new();
    let automaton = FuzzyAutomaton::new("alphx", &DocType::Text, &params, false).unwrap();

    index
        .collect_fuzzy_candidates_with_automaton(&automaton, limit, &mut candidates)
        .unwrap();

    assert!(candidates.len() <= limit);
    assert_eq!(
        candidates,
        BTreeSet::from(["alpha".to_owned(), "alphb".to_owned()])
    );
}

#[tokio::test]
async fn test_fuzzy_expansion_merges_same_position_alternatives_canonically() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    write_variant_partition(&store, 0, &["alpha", "betaa"], &[100, 101]).await;
    let index = load_test_index(store, vec![0]).await;
    let params = FtsSearchParams::new()
        .with_fuzziness(Some(1))
        .with_max_expansions(1);

    let forward = Tokens::with_positions(
        vec!["alphx".to_owned(), "betax".to_owned()],
        vec![0, 0],
        DocType::Text,
    );
    let reversed = Tokens::with_positions(
        vec!["betax".to_owned(), "alphx".to_owned()],
        vec![0, 0],
        DocType::Text,
    );

    let forward = index.expand_fuzzy_tokens(&forward, &params).unwrap();
    let reversed = index.expand_fuzzy_tokens(&reversed, &params).unwrap();
    let expected = vec![("alpha".to_owned(), 0)];
    assert_eq!(token_positions(&forward), expected);
    assert_eq!(token_positions(&reversed), expected);
}

#[tokio::test]
async fn test_fuzzy_results_independent_of_partition_shape() {
    // The same four single-variant docs, laid out as one partition and
    // as two. With a binding max_expansions the two shapes must still
    // match the same documents with the same scores.
    let single_dir = TempObjDir::default();
    let single_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        single_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_variant_partition(
        &single_store,
        0,
        &["alpha", "alphb", "alphc", "alphd"],
        &[100, 101, 102, 103],
    )
    .await;
    write_test_metadata(&single_store, vec![0], InvertedIndexParams::default()).await;

    let split_dir = TempObjDir::default();
    let split_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        split_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    write_variant_partition(&split_store, 0, &["alpha", "alphb"], &[100, 101]).await;
    write_variant_partition(&split_store, 1, &["alphc", "alphd"], &[102, 103]).await;
    write_test_metadata(&split_store, vec![0, 1], InvertedIndexParams::default()).await;

    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(10))
            .with_fuzziness(Some(1))
            .with_max_expansions(3),
    );

    let mut results = Vec::new();
    for store in [single_store, split_store] {
        let cache = LanceCache::with_capacity(4096);
        let index = InvertedIndex::load(store, None, &cache).await.unwrap();
        let tokens = Arc::new(Tokens::new(vec!["alphx".to_owned()], DocType::Text));
        let (row_ids, scores) = index
            .bm25_search(
                tokens,
                params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        let mut scored = row_ids.into_iter().zip(scores).collect::<Vec<_>>();
        scored.sort_unstable_by_key(|(row_id, _)| *row_id);
        results.push(scored);
    }

    assert_eq!(
        results[0]
            .iter()
            .map(|(row_id, _)| *row_id)
            .collect::<Vec<_>>(),
        vec![100, 101, 102],
        "a binding cap keeps the three lexicographically smallest variants"
    );
    assert_eq!(
        results[0], results[1],
        "fuzzy results must not depend on the partition shape"
    );
}

#[tokio::test]
async fn test_fuzzy_and_scores_grouped_expansions_by_matched_token() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder.tokens.get_or_add("alpha");
    builder.tokens.get_or_add("alphi");
    builder.tokens.get_or_add("beta");
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists[0].add(0, PositionRecorder::Count(1));
    builder.posting_lists[0].add(2, PositionRecorder::Count(1));
    builder.posting_lists[0].add(3, PositionRecorder::Count(1));
    builder.posting_lists[0].add(4, PositionRecorder::Count(1));
    builder.posting_lists[0].add(5, PositionRecorder::Count(1));
    builder.posting_lists[1].add(1, PositionRecorder::Count(1));
    builder.posting_lists[2].add(0, PositionRecorder::Count(1));
    builder.posting_lists[2].add(1, PositionRecorder::Count(1));
    builder.docs.append(100, 2);
    builder.docs.append(101, 2);
    builder.docs.append(102, 1);
    builder.docs.append(103, 1);
    builder.docs.append(104, 1);
    builder.docs.append(105, 1);
    builder.write(store.as_ref()).await.unwrap();

    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();

    let tokens = Arc::new(Tokens::new(
        vec!["alphx".to_owned(), "betx".to_owned()],
        DocType::Text,
    ));
    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(1))
            .with_fuzziness(Some(1)),
    );
    let (row_ids, _scores) = index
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

    assert_eq!(
        row_ids,
        vec![101],
        "the rare matched expansion should outrank the common expansion"
    );
}

#[tokio::test]
async fn test_fuzzy_or_expansion_scores_match_grouped_and() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    // Both query positions expand to two terms, and every document matches
    // both positions, so OR and AND return the same rows. OR scores each
    // expansion as its own posting while AND merges them per position; both
    // must sum the same matched terms.
    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    for token in ["alpha", "alphi", "beta", "betb"] {
        builder.tokens.get_or_add(token);
        builder.posting_lists.push(PostingListBuilder::new(false));
    }
    let documents = [
        (100u64, 7u32, vec![(0usize, 2u32), (1, 1), (2, 1), (3, 3)]),
        (101, 3, vec![(0, 1), (2, 2)]),
        (102, 11, vec![(1, 3), (3, 1)]),
    ];
    for (row_id, num_tokens, terms) in documents {
        let doc_id = builder.docs.append(row_id, num_tokens);
        for (term, freq) in terms {
            builder.posting_lists[term].add(doc_id, PositionRecorder::Count(freq));
        }
    }
    builder.write(store.as_ref()).await.unwrap();

    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();

    let run = |operator| {
        let index = index.clone();
        async move {
            let tokens = Arc::new(Tokens::new(
                vec!["alphx".to_owned(), "betx".to_owned()],
                DocType::Text,
            ));
            let params = Arc::new(
                FtsSearchParams::new()
                    .with_limit(Some(3))
                    .with_fuzziness(Some(1)),
            );
            index
                .bm25_search(
                    tokens,
                    params,
                    operator,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    None,
                )
                .await
                .unwrap()
        }
    };
    let (or_rows, or_scores) = run(Operator::Or).await;
    let (and_rows, and_scores) = run(Operator::And).await;
    assert_eq!(
        or_rows, and_rows,
        "OR and AND must rank the same rows when every document matches both positions"
    );
    // OR folds the split expansions left to right, while AND still sums each
    // merged position first, so the two orders may differ in the last bits.
    // They must agree up to f32 summation error, which is far below one basis
    // point here.
    for (or_score, and_score) in or_scores.iter().zip(&and_scores) {
        assert!(
            (or_score - and_score).abs() <= and_score.abs() * 1e-5,
            "split OR expansions must score like merged AND positions: or={or_score} and={and_score}"
        );
    }
    assert_eq!(or_rows.len(), 3, "every document matches both positions");
}

#[tokio::test]
async fn test_fuzzy_or_split_expansions_keep_pruned_top_k_exact() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    // Each partition has a long tail of short `beta`-only documents and a few
    // longer documents that also match rare expansions. Only the expansion
    // scores lift the long documents above the tail, so a wrong split
    // expansion bound would prune them. A small limit lifts the shared
    // threshold above the tail, and pruning must not change the published
    // top-k rows or score bits.
    let num_docs = BLOCK_SIZE * 2 + 4;
    let num_strong_docs = 12;
    for partition_id in 0..2u64 {
        let mut builder = InnerBuilder::new(partition_id, false, TokenSetFormat::default());
        for token in ["alpha", "alphi", "beta", "betb"] {
            builder.tokens.get_or_add(token);
            builder.posting_lists.push(PostingListBuilder::new(false));
        }
        for doc in 0..num_docs {
            let row_id = partition_id * 10_000 + doc as u64;
            let strong = doc % (num_docs / num_strong_docs) == 0;
            let num_tokens = if strong { 20 + doc as u32 / 16 } else { 10 };
            let doc_id = builder.docs.append(row_id, num_tokens);
            builder.posting_lists[2].add(doc_id, PositionRecorder::Count(1));
            if strong {
                builder.posting_lists[0].add(doc_id, PositionRecorder::Count(1 + doc as u32 % 3));
                if doc % 2 == 0 {
                    builder.posting_lists[1].add(doc_id, PositionRecorder::Count(2));
                }
                if partition_id == 1 {
                    builder.posting_lists[3].add(doc_id, PositionRecorder::Count(1));
                }
            }
        }
        builder.write(store.as_ref()).await.unwrap();
    }

    write_test_metadata(&store, vec![0, 1], InvertedIndexParams::default()).await;
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();

    let run = |limit| {
        let index = index.clone();
        async move {
            let tokens = Arc::new(Tokens::new(
                vec!["alphx".to_owned(), "betx".to_owned()],
                DocType::Text,
            ));
            let params = Arc::new(
                FtsSearchParams::new()
                    .with_limit(Some(limit))
                    .with_fuzziness(Some(1)),
            );
            let metrics = Arc::new(LocalMetricsCollector::default());
            let (row_ids, scores) = index
                .bm25_search(
                    tokens,
                    params,
                    Operator::Or,
                    Arc::new(NoFilter),
                    metrics.clone(),
                    None,
                )
                .await
                .unwrap();
            let mut hits = row_ids
                .into_iter()
                .zip(scores.into_iter().map(f32::to_bits))
                .collect::<Vec<_>>();
            hits.sort_unstable_by(|lhs, rhs| {
                f32::from_bits(rhs.1)
                    .total_cmp(&f32::from_bits(lhs.1))
                    .then(lhs.0.cmp(&rhs.0))
            });
            (hits, metrics.comparisons.load(Ordering::Relaxed))
        }
    };

    let limit = 5;
    let (exhaustive, exhaustive_comparisons) = run(2 * num_docs).await;
    let (pruned, pruned_comparisons) = run(limit).await;
    assert_eq!(
        exhaustive.len(),
        2 * num_docs,
        "every document matches beta"
    );
    assert!(
        f32::from_bits(exhaustive[limit - 1].1) > f32::from_bits(exhaustive[limit].1),
        "fixture must have a strict top-{limit} boundary: {exhaustive:?}"
    );
    assert_eq!(
        pruned,
        exhaustive[..limit],
        "pruned fuzzy OR must publish the exhaustive top-k rows and score bits"
    );
    assert!(
        pruned_comparisons < exhaustive_comparisons,
        "a small limit must prune the weak tail; pruned={pruned_comparisons}, exhaustive={exhaustive_comparisons}"
    );
}

#[rstest::rstest]
#[case::and(Operator::And)]
#[case::or(Operator::Or)]
#[tokio::test]
async fn test_grouped_scoring_keeps_exact_winner_outside_proxy_window(#[case] operator: Operator) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder.tokens.get_or_add("common");
    builder.tokens.get_or_add("rare");
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists.push(PostingListBuilder::new(false));
    for doc_id in 0..3 {
        builder.posting_lists[0].add(doc_id, PositionRecorder::Count(1));
        builder.docs.append(100 + doc_id as u64, 1);
    }
    builder.posting_lists[1].add(3, PositionRecorder::Count(1));
    builder.docs.append(103, 2);
    builder.write(store.as_ref()).await.unwrap();

    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();

    let tokens = Arc::new(Tokens::with_positions(
        vec!["common".to_owned(), "rare".to_owned()],
        vec![0, 0],
        DocType::Text,
    ));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(1)));
    let (row_ids, _scores) = index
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

    assert_eq!(
        row_ids,
        vec![103],
        "the rare term's exact IDF must win even when proxy scoring ranks it outside the old candidate cushion"
    );
}

#[tokio::test]
async fn test_fuzzy_and_grouped_rescore_keeps_wand_limit_bounded() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let num_docs = BLOCK_SIZE * 2 + 4;
    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder.tokens.get_or_add("alpha");
    builder.tokens.get_or_add("alphi");
    builder.tokens.get_or_add("beta");
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists.push(PostingListBuilder::new(false));

    builder.posting_lists[0].add(0, PositionRecorder::Count(1));
    builder.posting_lists[1].add(1, PositionRecorder::Count(1));
    for doc_id in 0..num_docs {
        builder.posting_lists[2].add(doc_id as u32, PositionRecorder::Count(1));
        if doc_id >= 2 {
            builder.posting_lists[0].add(doc_id as u32, PositionRecorder::Count(1));
        }
        let num_tokens = if doc_id < 2 { 2 } else { 100 };
        builder.docs.append(100 + doc_id as u64, num_tokens);
    }
    builder.write(store.as_ref()).await.unwrap();

    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();

    let tokens = Arc::new(Tokens::new(
        vec!["alphx".to_owned(), "betx".to_owned()],
        DocType::Text,
    ));
    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(1))
            .with_fuzziness(Some(1)),
    );
    let metrics = Arc::new(LocalMetricsCollector::default());
    let (row_ids, _scores) = index
        .bm25_search(
            tokens,
            params,
            Operator::And,
            Arc::new(NoFilter),
            metrics.clone(),
            None,
        )
        .await
        .unwrap();

    assert_eq!(
        row_ids,
        vec![101],
        "final rescoring should still rank by the matched expansion"
    );
    let comparisons = metrics.comparisons.load(Ordering::Relaxed);
    assert!(
        comparisons < num_docs,
        "grouped fuzzy AND should not clear the WAND top-k bound and scan every candidate; comparisons={comparisons}, num_docs={num_docs}"
    );
}

#[tokio::test]
async fn test_phrase_query_reads_legacy_per_doc_positions() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new_with_format_version(
        0,
        true,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V1,
    );
    builder.tokens.get_or_add("hello");
    builder.tokens.get_or_add("world");
    builder
        .posting_lists
        .push(PostingListBuilder::new_with_posting_tail_codec(
            true,
            PostingTailCodec::Fixed32,
        ));
    builder
        .posting_lists
        .push(PostingListBuilder::new_with_posting_tail_codec(
            true,
            PostingTailCodec::Fixed32,
        ));
    builder.posting_lists[0].add(0, PositionRecorder::Position(vec![0].into()));
    builder.posting_lists[1].add(0, PositionRecorder::Position(vec![1].into()));
    builder.posting_lists[0].add(1, PositionRecorder::Position(vec![0].into()));
    builder.posting_lists[1].add(1, PositionRecorder::Position(vec![2].into()));
    builder.docs.append(100, 2);
    builder.docs.append(101, 2);
    builder.write(store.as_ref()).await.unwrap();

    let metadata = std::collections::HashMap::from_iter(vec![
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0_u64]).unwrap(),
        ),
        (
            "params".to_owned(),
            serde_json::to_string(&InvertedIndexParams::default().with_position(true)).unwrap(),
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

    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();

    let tokens = Arc::new(Tokens::new(
        vec!["hello".to_owned(), "world".to_owned()],
        DocType::Text,
    ));
    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(10))
            .with_phrase_slop(Some(0)),
    );
    let prefilter = Arc::new(NoFilter);
    let metrics = Arc::new(NoOpMetricsCollector);

    let (row_ids, _scores) = index
        .bm25_search(tokens, params, Operator::And, prefilter, metrics, None)
        .await
        .unwrap();

    assert_eq!(row_ids, vec![100]);
}

#[tokio::test]
async fn budgeted_fts_open_reads_stock_v22_metadata() -> Result<()> {
    use lance_file::version::ConcreteFileVersion;

    let store = LanceIndexStore::with_format_version(
        Arc::new(Storage::memory()),
        "admitted-fts-v22".into(),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    );
    let batch = arrow_array::record_batch!(
        (
            "text",
            Utf8,
            ["alpha beta", "alpha near beta", "beta alpha"]
        ),
        (lance_core::ROW_ADDR, UInt64, [0, 1, 2])
    )?;
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        stream::once(async move { Ok(batch) }),
    ));
    let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default().with_position(true));
    let files = builder.update(stream, &store, None).await?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
    let budget = FtsSearchMemory::for_pool(&pool).unwrap();
    let store = store.with_payload_read_budget(budget);
    let mut postings = 0;
    let mut addresses = Vec::new();
    let mut dictionaries = 0;
    for file in files {
        let reader = store.open_index_file(&file.path).await?;
        assert!(pool.reserved() > 0);
        if file.path.ends_with(INVERT_LIST_FILE) {
            postings += 1;
            assert!(reader.schema().field(POSTING_COL).is_some());
            assert!(reader.schema().field(COMPRESSED_POSITION_COL).is_some());
            assert!(reader.schema().field(POSITION_BLOCK_OFFSET_COL).is_some());
        } else if file.path.ends_with(DOCS_FILE) {
            let docs = reader
                .read_range(0..reader.num_rows(), Some(&[lance_core::ROW_ADDR]))
                .await?;
            addresses.extend_from_slice(docs.column(0).as_primitive::<UInt64Type>().values());
        } else if file.path.ends_with(TOKENS_FILE) {
            let reader_bytes = pool.reserved();
            let dictionary = TokenSet::load_partition_dictionary(
                &LanceCache::no_cache(),
                &store,
                &file.path,
                TokenSetFormat::Fst,
            )
            .await?;
            let alpha = dictionary.get("alpha").expect("the index contains alpha");
            let cloned = (*dictionary).clone();
            drop(dictionary);
            assert!(pool.reserved() > reader_bytes);
            assert_eq!(cloned.get("alpha"), Some(alpha));
            drop(cloned);
            assert_eq!(pool.reserved(), reader_bytes);
            dictionaries += 1;
        }
        drop(reader);
        assert_eq!(pool.reserved(), 0);
    }
    addresses.sort_unstable();
    assert_eq!(addresses, [0, 1, 2]);
    assert_eq!(dictionaries, postings);
    assert!(postings > 0);
    Ok(())
}

#[tokio::test]
async fn budgeted_fts_bm25f_windows_preserve_native_score_bits() -> Result<()> {
    use crate::scalar::inverted::{
        CombinedFieldColumn, combined_fields_score_window_admitted,
        prepare_combined_fields_admitted,
    };
    use datafusion_execution::memory_pool::MemoryConsumer;
    use lance_file::version::ConcreteFileVersion;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let cache = Arc::new(LanceCache::no_cache());
    let mut storage = Storage::memory();
    let wrapper = RequestWrapper::default();
    let io = Arc::new(AtomicU64::new(0));
    let counted = io.clone();
    wrapper.policy.lock().unwrap().set_before_policy(
        "count admitted BM25F source operations",
        Arc::new(move |_, _| {
            counted.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }),
    );
    storage.apply_wrapper(&wrapper);
    let storage = Arc::new(storage);
    let mut columns = Vec::new();
    for (name, weight, text) in [
        (
            "title",
            1.0,
            ["alpha alpha beta", "beta", "alpha beta", "alpha"],
        ),
        (
            "body",
            2.5,
            ["gamma", "gamma gamma", "gamma", "gamma gamma gamma"],
        ),
        ("topic", 1.25, ["alpha", "alpha", "beta", "delta"]),
    ] {
        let store = LanceIndexStore::with_format_version(
            storage.clone(),
            name.into(),
            cache.clone(),
            ConcreteFileVersion::V2_2,
        );
        let batch = arrow_array::record_batch!(
            ("text", Utf8, text.to_vec()),
            (lance_core::ROW_ADDR, UInt64, [0, 1, 2, 3])
        )?;
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::once(async move { Ok(batch) }),
        ));
        InvertedIndexBuilder::new(InvertedIndexParams::default())
            .update(stream, &store, None)
            .await?;
        let store = Arc::new(store.with_payload_read_budget(memory.clone()));
        let index = InvertedIndex::load(store, None, cache.as_ref()).await?;
        columns.push(CombinedFieldColumn {
            column: name.into(),
            weight,
            indices: vec![index],
            stale_rows: None,
        });
    }

    let terms = ["alpha".to_owned(), "beta".to_owned()];
    let mut frequencies = vec![vec![0; terms.len()]; columns.len()];
    let mut totals = Vec::new();
    let mut counts = Vec::new();
    for (column, frequencies) in columns.iter().zip(&mut frequencies) {
        let (total, count) = column.indices[0]
            .accumulate_bm25_stats_admitted(&terms, frequencies, &memory, None)
            .await?;
        totals.push(total);
        counts.push(count);
    }
    assert_eq!(counts, [4, 4, 4]);
    assert_eq!(totals, [7, 7, 4]);
    assert_eq!(frequencies, [vec![3, 3], vec![0, 0], vec![2, 1]]);
    let tokens = Tokens::new(
        vec!["alpha".into(), "beta".into(), "alpha".into()],
        DocType::Text,
    );
    let prepared = prepare_combined_fields_admitted(&columns, &tokens, &memory, None).await?;
    assert_eq!(prepared.terms(), terms);
    assert_eq!(prepared.scorer().avg_doc_length(), 7.375);
    let mask = Arc::new(RowAddrMask::all_rows().also_block(RowAddrTreeMap::from_iter([1])));

    let guard = MemoryConsumer::new("BM25F constrained fixture").register(&pool);
    guard.try_grow((4 << 20) - pool.reserved() - 16).unwrap();
    let io_before = io.load(Ordering::Relaxed);
    let error = combined_fields_score_window_admitted(
        &columns,
        prepared.terms(),
        prepared.scorer(),
        Operator::Or,
        0..1,
        &mask,
        &NoOpMetricsCollector,
        &memory,
    )
    .await
    .expect_err("one row still needs an admitted posting decoder");
    assert!(error.to_string().contains("FTS search"));
    assert_eq!(io.load(Ordering::Relaxed), io_before);
    drop(guard);

    let expected = |alpha: f32, beta: f32, length: f32| {
        let idf = (1.5_f32 / 3.5 + 1.0).ln();
        let norm = 1.2_f32 * (1.0 - 0.75 + 0.75 * length / 7.375);
        let contribution = |frequency| idf * ((1.2_f32 + 1.0) * frequency / (frequency + norm));
        (1.75_f32 * (contribution(alpha) + contribution(beta))).to_bits()
    };
    for (operator, boost, expected_rows) in [
        (
            Operator::Or,
            1.75,
            vec![
                (0, expected(3.25, 1.0, 6.75)),
                (2, expected(1.0, 2.25, 5.75)),
                (3, expected(1.0, 0.0, 9.75)),
            ],
        ),
        (Operator::And, 0.0, vec![(0, 0), (2, 0)]),
    ] {
        let query = CombinedFieldsQuery::try_new(
            "alpha beta alpha".into(),
            vec!["title".into(), "body".into(), "topic".into()],
        )?
        .with_operator(operator)
        .try_with_boost(boost)?;
        let mut actual = Vec::new();
        for row in 0..4 {
            let results = combined_fields_score_window_admitted(
                &columns,
                prepared.terms(),
                prepared.scorer(),
                &query,
                row..row + 1,
                &mask,
                &NoOpMetricsCollector,
                &memory,
            )
            .await?;
            actual.extend(
                results
                    .rows
                    .iter()
                    .map(|&(address, score)| (address, score.to_bits())),
            );
        }
        assert_eq!(actual, expected_rows);
    }
    drop(prepared);
    drop(columns);
    drop(memory);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn budgeted_fts_bm25f_multiterm_chunks_stay_within_constrained_budget() -> Result<()> {
    use std::sync::atomic::AtomicUsize;

    use datafusion_execution::memory_pool::{MemoryConsumer, MemoryLimit, MemoryReservation};
    use lance_file::version::ConcreteFileVersion;

    use crate::scalar::inverted::{
        CombinedFieldColumn, combined_fields_score_windows_admitted_with_residual,
        prepare_combined_fields_admitted,
    };

    #[derive(Debug)]
    struct PeakPool {
        inner: GreedyMemoryPool,
        peak: AtomicUsize,
    }

    impl std::fmt::Display for PeakPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "PeakPool({})", self.inner)
        }
    }

    impl PeakPool {
        fn new(limit: usize) -> Arc<Self> {
            Arc::new(Self {
                inner: GreedyMemoryPool::new(limit),
                peak: AtomicUsize::new(0),
            })
        }

        fn reset_peak(&self) -> usize {
            let cur = self.inner.reserved();
            self.peak.store(cur, Ordering::SeqCst);
            cur
        }

        fn peak(&self) -> usize {
            self.peak.load(Ordering::SeqCst)
        }
    }

    impl MemoryPool for PeakPool {
        fn name(&self) -> &str {
            self.inner.name()
        }

        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            self.inner.grow(reservation, additional);
            self.peak.fetch_max(self.inner.reserved(), Ordering::SeqCst);
        }

        fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
            self.inner.shrink(reservation, shrink);
        }

        fn try_grow(
            &self,
            reservation: &MemoryReservation,
            additional: usize,
        ) -> datafusion_common::Result<()> {
            self.inner.try_grow(reservation, additional)?;
            self.peak.fetch_max(self.inner.reserved(), Ordering::SeqCst);
            Ok(())
        }

        fn reserved(&self) -> usize {
            self.inner.reserved()
        }

        fn memory_limit(&self) -> MemoryLimit {
            self.inner.memory_limit()
        }
    }

    const TERM_COUNT: usize = 40;
    const ROWS: usize = 64;

    let vocab: Vec<String> = (0..TERM_COUNT)
        .map(|k| {
            let hi = (b'b' + (k / 10) as u8) as char;
            let lo = (b'b' + (k % 10) as u8) as char;
            format!("q{hi}x{lo}z")
        })
        .collect();
    let absent_vocab: Vec<String> = (0..TERM_COUNT)
        .map(|k| {
            let hi = (b'b' + (k / 10) as u8) as char;
            let lo = (b'b' + (k % 10) as u8) as char;
            format!("z{hi}v{lo}z")
        })
        .collect();

    let pool_limit = 16 << 20;
    let tracker = PeakPool::new(pool_limit);
    let pool: Arc<dyn MemoryPool> = tracker.clone();
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let cache = Arc::new(LanceCache::no_cache());
    let mut storage = Storage::memory();
    let wrapper = RequestWrapper::default();
    let io = Arc::new(AtomicU64::new(0));
    let counted = io.clone();
    wrapper.policy.lock().unwrap().set_before_policy(
        "count multiterm BM25F posting source operations",
        Arc::new(move |_, path| {
            if path.as_ref().contains("posting") {
                counted.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        }),
    );
    storage.apply_wrapper(&wrapper);
    let storage = Arc::new(storage);

    let mut columns = Vec::new();
    for (col_idx, (name, weight)) in [("title", 1.0_f32), ("body", 2.0_f32)]
        .into_iter()
        .enumerate()
    {
        let texts: Vec<String> = (0..ROWS)
            .map(|row| {
                let mut words = Vec::new();
                for (k, term) in vocab.iter().enumerate() {
                    if !(row + k * 3 + col_idx).is_multiple_of(3) {
                        let reps = 1 + ((row + k * 5 + col_idx * 2) % (2 + (k % 5)));
                        words.extend(std::iter::repeat_n(term.as_str(), reps));
                    }
                }
                words.extend(std::iter::repeat_n("qzxzz", (row + col_idx) % 7));
                words.join(" ")
            })
            .collect();
        let row_addrs: Vec<u64> = (0..ROWS as u64).collect();
        let store = LanceIndexStore::with_format_version(
            storage.clone(),
            name.into(),
            cache.clone(),
            ConcreteFileVersion::V2_2,
        );
        let batch = arrow_array::record_batch!(
            ("text", Utf8, texts),
            (lance_core::ROW_ADDR, UInt64, row_addrs)
        )?;
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::once(async move { Ok(batch) }),
        ));
        InvertedIndexBuilder::new(InvertedIndexParams::default())
            .update(stream, &store, None)
            .await?;
        let store = Arc::new(store.with_payload_read_budget(memory.clone()));
        let index = InvertedIndex::load(store, None, cache.as_ref()).await?;
        columns.push(CombinedFieldColumn {
            column: name.into(),
            weight,
            indices: vec![index],
            stale_rows: None,
        });
    }

    let toks_8 = Tokens::new(vocab[..8].to_vec(), DocType::Text);
    let toks_40 = Tokens::new(vocab.clone(), DocType::Text);
    let toks_abs_8 = Tokens::new(absent_vocab[..8].to_vec(), DocType::Text);
    let toks_abs_40 = Tokens::new(absent_vocab.clone(), DocType::Text);

    let prep_8 = prepare_combined_fields_admitted(&columns, &toks_8, &memory, None).await?;
    let prep_40 = prepare_combined_fields_admitted(&columns, &toks_40, &memory, None).await?;
    let prep_abs_8 = prepare_combined_fields_admitted(&columns, &toks_abs_8, &memory, None).await?;
    let prep_abs_40 =
        prepare_combined_fields_admitted(&columns, &toks_abs_40, &memory, None).await?;

    let mask = Arc::new(RowAddrMask::all_rows());
    let win = 0..ROWS as u64;
    let cf_8 =
        CombinedFieldsQuery::try_new(vocab[..8].join(" "), vec!["title".into(), "body".into()])?
            .try_with_boosts(vec![1.0, 2.0])?
            .with_operator(Operator::Or);
    let cf_40 = CombinedFieldsQuery::try_new(vocab.join(" "), vec!["title".into(), "body".into()])?
        .try_with_boosts(vec![1.0, 2.0])?
        .with_operator(Operator::Or);
    let cf_abs_8 = CombinedFieldsQuery::try_new(
        absent_vocab[..8].join(" "),
        vec!["title".into(), "body".into()],
    )?
    .with_operator(Operator::Or);
    let cf_abs_40 =
        CombinedFieldsQuery::try_new(absent_vocab.join(" "), vec!["title".into(), "body".into()])?
            .with_operator(Operator::Or);

    // Warm document lengths / address projections once.
    let _warm = combined_fields_score_windows_admitted_with_residual(
        &columns,
        &prep_8,
        &cf_8,
        std::slice::from_ref(&win),
        &mask,
        &NoOpMetricsCollector,
        &memory,
        None,
    )
    .await?;
    drop(_warm);

    let base = tracker.reset_peak();
    let abs8 = combined_fields_score_windows_admitted_with_residual(
        &columns,
        &prep_abs_8,
        &cf_abs_8,
        std::slice::from_ref(&win),
        &mask,
        &NoOpMetricsCollector,
        &memory,
        None,
    )
    .await?;
    let win_res_8 = tracker.peak() - base;
    drop(abs8);

    let base = tracker.reset_peak();
    let abs40 = combined_fields_score_windows_admitted_with_residual(
        &columns,
        &prep_abs_40,
        &cf_abs_40,
        std::slice::from_ref(&win),
        &mask,
        &NoOpMetricsCollector,
        &memory,
        None,
    )
    .await?;
    let win_res_40 = tracker.peak() - base;
    drop(abs40);

    let base = tracker.reset_peak();
    let hits8 = combined_fields_score_windows_admitted_with_residual(
        &columns,
        &prep_8,
        &cf_8,
        std::slice::from_ref(&win),
        &mask,
        &NoOpMetricsCollector,
        &memory,
        None,
    )
    .await?;
    let delta_8 = tracker.peak() - base;
    drop(hits8);

    let base = tracker.reset_peak();
    let hits40 = combined_fields_score_windows_admitted_with_residual(
        &columns,
        &prep_40,
        &cf_40,
        std::slice::from_ref(&win),
        &mask,
        &NoOpMetricsCollector,
        &memory,
        None,
    )
    .await?;
    let delta_40 = tracker.peak() - base;
    let expected_40: Vec<(u64, u32)> = hits40.rows.iter().map(|&(a, s)| (a, s.to_bits())).collect();
    assert_eq!(expected_40.len(), ROWS);
    drop(hits40);
    assert_eq!(pool.reserved(), base);

    let chunk_8 = delta_8.saturating_sub(win_res_8);
    let chunk_40 = delta_40.saturating_sub(win_res_40);
    assert!(
        chunk_40 > 0 && chunk_40 <= chunk_8 + 4096,
        "40-term posting chunk peak ({chunk_40} B) exceeded 8-term chunk bound ({chunk_8} B)"
    );
    assert!(delta_40 + 4096 < win_res_40 + 3 * chunk_40);

    // Constrained budget that fits one 8-term chunk + WindowScores(40), not 40 retained postings.
    {
        let clamp = MemoryConsumer::new("bm25f_multiterm_clamp").register(&pool);
        clamp
            .try_grow((pool_limit - pool.reserved()) - (delta_40 + 4096))
            .unwrap();
        let clamped_hits = combined_fields_score_windows_admitted_with_residual(
            &columns,
            &prep_40,
            &cf_40,
            std::slice::from_ref(&win),
            &mask,
            &NoOpMetricsCollector,
            &memory,
            None,
        )
        .await?;
        assert_eq!(
            clamped_hits
                .rows
                .iter()
                .map(|&(a, s)| (a, s.to_bits()))
                .collect::<Vec<_>>(),
            expected_40,
        );
    }
    assert_eq!(pool.reserved(), base);

    // Pre-posting-I/O refusal when remaining headroom fits WindowScores(40) + ResidentAddressProjection
    // (`win_res_40`) + 64 bytes (< `chunk_lease`): `docs.lance` succeeds and `chunk_lease` fails BEFORE
    // any `posting.lance` read (`io` counts `posting` paths only).
    {
        let clamp = MemoryConsumer::new("bm25f_multiterm_pre_io").register(&pool);
        clamp
            .try_grow((pool_limit - pool.reserved()) - (win_res_40 + 64))
            .unwrap();
        let reserved_with_clamp = pool.reserved();
        let io_before = io.load(Ordering::Relaxed);
        let err = combined_fields_score_windows_admitted_with_residual(
            &columns,
            &prep_40,
            &cf_40,
            std::slice::from_ref(&win),
            &mask,
            &NoOpMetricsCollector,
            &memory,
            None,
        )
        .await
        .expect_err("posting chunk container admission must fail before posting I/O");
        assert!(err.is_backpressure() || err.to_string().contains("FTS search"));
        assert_eq!(io.load(Ordering::Relaxed), io_before);
        assert_eq!(pool.reserved(), reserved_with_clamp);
    }
    assert_eq!(pool.reserved(), base);

    drop((prep_abs_40, prep_abs_8, prep_40, prep_8, columns, memory));
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn budgeted_fts_phrase_pages_match_stock_v22_native_scores() -> Result<()> {
    use lance_file::version::ConcreteFileVersion;

    let store = LanceIndexStore::with_format_version(
        Arc::new(Storage::memory()),
        lance_io::storage::Path::from("admitted-fts-phrase-v22"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    );
    let batch = arrow_array::record_batch!(
        (
            "text",
            Utf8,
            ["alpha beta", "alpha near beta", "beta alpha", "alpha beta"]
        ),
        (lance_core::ROW_ADDR, UInt64, [0, 1, 2, 3])
    )?;
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        stream::once(async move { Ok(batch) }),
    ));
    let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default().with_position(true));
    builder.update(stream, &store, None).await?;

    let cache = LanceCache::no_cache();
    let ordinary = InvertedIndex::load(Arc::new(store.clone()), None, &cache).await?;
    let params = FtsSearchParams::new()
        .with_limit(Some(1))
        .with_phrase_slop(Some(0));
    let tokens = Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text);
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&ordinary),
            tokens.clone(),
            &params,
            Operator::And,
            None,
            None,
        )
        .await?,
    );
    let expected = ordinary
        .bm25_search_prepared_after(
            prepared,
            Arc::new(params.clone().with_limit(Some(4))),
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            None,
        )
        .await?;
    // Rows with both words in reversed or separated order must be excluded.
    assert_eq!(
        expected.iter().map(|(row, _)| *row).collect::<Vec<_>>(),
        [0, 3]
    );
    assert_eq!(expected[0].1.to_bits(), expected[1].1.to_bits());

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let scoped_store = Arc::new(store.with_payload_read_budget(memory.clone()));
    let admitted = InvertedIndex::load(scoped_store, None, &cache).await?;
    assert!(admitted.cache_snapshot()?.is_none());
    let error = crate::scalar::inverted::prepare_bm25_query_with_operator(
        &[ordinary, admitted.clone()],
        tokens.clone(),
        &params,
        Operator::And,
        None,
        None,
    )
    .await
    .expect_err("admitted statistics must use one budget for every segment");
    assert!(error.to_string().contains("share one budget"));
    let fuzzy = params.clone().with_fuzziness(Some(1));
    let error = crate::scalar::inverted::prepare_bm25_query_with_operator(
        std::slice::from_ref(&admitted),
        tokens.clone(),
        &fuzzy,
        Operator::And,
        None,
        None,
    )
    .await
    .expect_err("the initial admitted path must decline unbounded vocabulary expansion");
    assert!(error.is_backpressure());
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&admitted),
            tokens,
            &params,
            Operator::And,
            None,
            None,
        )
        .await?,
    );
    let params = Arc::new(params);
    let wrong_memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let error = admitted
        .bm25_search_prepared_after_with_memory(
            prepared.clone(),
            params.clone(),
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
            Some(wrong_memory),
        )
        .await
        .expect_err("opening and scoring must share one budget context");
    assert!(error.to_string().contains("same budget"));
    let mut after = None;
    for (row, score) in expected {
        let page = admitted
            .bm25_search_prepared_after_with_memory(
                prepared.clone(),
                params.clone(),
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                after,
                1.0,
                None,
                Some(pool.clone()),
                Some(memory.clone()),
            )
            .await?;
        let [(actual_row, actual_score)] = page.rows.as_slice() else {
            panic!("each tied result occupies one page");
        };
        assert_eq!(
            (*actual_row, actual_score.to_bits()),
            (row, score.to_bits())
        );
        after = Some(FtsSearchAfter::new(*actual_score, *actual_row));
    }
    let end = admitted
        .bm25_search_prepared_after_with_memory(
            prepared,
            params,
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            after,
            1.0,
            None,
            Some(pool.clone()),
            Some(memory),
        )
        .await?;
    assert!(end.rows.is_empty());
    drop((end, admitted));
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[rstest::rstest]
#[case::and(Operator::And)]
#[case::or(Operator::Or)]
#[tokio::test]
async fn test_exact_single_term_phrase_uses_frequencies_without_positions(
    #[case] operator: Operator,
    #[values(0, 17)] query_position: u32,
) {
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        "index".into(),
        Arc::new(LanceCache::no_cache()),
    ));
    let params = InvertedIndexParams::default().with_position(true);
    let format = params.resolved_format_version();
    let mut partition =
        InnerBuilder::new_with_format_version(0, true, TokenSetFormat::default(), format);
    partition.tokens.get_or_add("hit");
    let mut posting =
        PostingListBuilder::new_with_posting_tail_codec(true, format.posting_tail_codec());
    posting.add(0, PositionRecorder::Position(vec![3, 7, 9].into()));
    posting.add(1, PositionRecorder::Position(vec![4].into()));
    partition.posting_lists.push(posting);
    partition.docs.append(100, 10);
    partition.docs.append(200, 6);
    partition.docs.append(300, 6);
    partition.write(store.as_ref()).await.unwrap();
    write_test_metadata(&store, vec![0], params).await;

    let index = InvertedIndex::load(store, None, &LanceCache::with_capacity(1 << 20))
        .await
        .unwrap();
    let tokens = Arc::new(Tokens::with_positions(
        vec!["hit".to_owned()],
        vec![query_position],
        DocType::Text,
    ));
    let params = FtsSearchParams::new().with_limit(Some(10));
    let phrase = index
        .bm25_search(
            tokens.clone(),
            Arc::new(params.clone().with_phrase_slop(Some(0))),
            operator,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert!(
        index.partitions[0]
            .inverted_list
            .index_cache
            .get_with_key(&PositionKey { token_id: 0 })
            .await
            .is_none(),
        "a singleton exact phrase must not read or cache its position stream"
    );
    let matched = index
        .bm25_search(
            tokens,
            Arc::new(params),
            operator,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(phrase, matched);
    let mut rows = phrase.0;
    rows.sort_unstable();
    assert_eq!(rows, vec![100, 200]);
}

#[tokio::test]
async fn test_exact_single_term_phrase_still_requires_positional_index() {
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        "index".into(),
        Arc::new(LanceCache::no_cache()),
    ));
    let index = write_single_partition_index(
        store,
        InvertedIndexParams::default().with_position(false),
        TokenSetFormat::default(),
        "hit",
        100,
        true,
    )
    .await
    .unwrap();
    let error = index
        .bm25_search(
            Arc::new(Tokens::new(vec!["hit".to_owned()], DocType::Text)),
            Arc::new(FtsSearchParams::new().with_phrase_slop(Some(0))),
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("position is not found"),
        "{error}"
    );
}

pub(super) async fn rewrite_miniblock_position_encoding(
    store: &Arc<LanceIndexStore>,
    partition_ids: impl IntoIterator<Item = u64>,
) -> Result<()> {
    // Use the existing mini-block positions encoding emitted by final mergers.
    for partition_id in partition_ids {
        let path = posting_file_path(partition_id);
        let reader = store.open_index_file(&path).await?;
        let metadata = reader.schema().metadata.clone();
        let batch = reader.read_range(0..reader.num_rows(), None).await?;
        let schema = batch.schema();
        let fields = schema
            .fields()
            .iter()
            .map(|field| {
                if field.name() == COMPRESSED_POSITION_COL {
                    let mut metadata = field.metadata().clone();
                    metadata.insert(
                        lance_encoding::constants::STRUCTURAL_ENCODING_META_KEY.into(),
                        lance_encoding::constants::STRUCTURAL_ENCODING_MINIBLOCK.into(),
                    );
                    Arc::new(field.as_ref().clone().with_metadata(metadata))
                } else {
                    field.clone()
                }
            })
            .collect::<Vec<_>>();
        let schema = Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()));
        let batch = RecordBatch::try_new(schema.clone(), batch.columns().to_vec())?;
        drop(reader);
        let mut writer = store.new_index_file(&path, schema).await?;
        writer.write_record_batch(batch).await?;
        writer.finish_with_metadata(metadata).await?;
    }
    Ok(())
}

#[tokio::test]
async fn direct_whole_positions_match_committed_arrow_streams() -> Result<()> {
    let dir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::with_format_version(
        Arc::new(Storage::local()),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    for partition_id in 0..2 {
        let documents = (0..385)
            .map(|row| {
                let (left, right) = if row % 3 == 0 {
                    ("alpha", "alpha")
                } else if row % 3 == 1 {
                    ("alpha", "beta")
                } else {
                    ("beta", "alpha")
                };
                (left, right, partition_id * 385 + row)
            })
            .collect::<Vec<_>>();
        write_pair_partition_with_position(&store, partition_id, &documents, true).await;
    }
    rewrite_miniblock_position_encoding(&store, 0..2).await?;
    let (index, _) = load_prewarmed_index(
        store.clone(),
        vec![0, 1],
        InvertedIndexParams::default().with_position(true),
    )
    .await;
    for partition in index.partitions.iter() {
        let inverted = &partition.inverted_list;
        let PositionsLayout::SharedStream(codec) = inverted.positions_layout else {
            panic!("fixture must use current shared position streams");
        };
        let reader = inverted.reader.get().await?;
        for token_id in 0..inverted.len() as u32 {
            let batch = reader
                .read_range(
                    token_id as usize..token_id as usize + 1,
                    Some(&[COMPRESSED_POSITION_COL, POSITION_BLOCK_OFFSET_COL]),
                )
                .await?;
            let offsets = batch[POSITION_BLOCK_OFFSET_COL].as_list::<i32>().value(0);
            let expected = SharedPositionStream::from_arrow(
                codec,
                offsets.as_primitive::<UInt32Type>().values().to_vec(),
                batch[COMPRESSED_POSITION_COL].as_binary::<i64>().clone(),
            );
            // Compare the entire encoded stream, not only rows selected by a
            // query. This includes repeated positions and the partial tail.
            assert!(expected.block_count() > 1);
            for _ in 0..2 {
                let actual = whole_positions::try_read(reader.as_ref(), token_id, codec)
                    .await?
                    .expect("mini-block fixture must support direct reads");
                assert_eq!(actual, expected);
                assert_eq!(
                    actual.size(),
                    actual.bytes().len() + std::mem::size_of_val(actual.block_offsets()),
                );
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn test_bm25_search_prepared_after_rejects_list_element_granularity() {
    // Gate 2 R1 Finding 4: public `bm25_search_prepared_after` must reject
    // `ListElement` indices directly because `(score, _rowaddr)` cannot
    // distinguish multiple matching elements within one row.
    let storage = Storage::memory();
    let directory = lance_io::storage::Path::from("list_elem_index");
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(storage),
        directory,
        Arc::new(LanceCache::no_cache()),
    ));
    let schema = Arc::new(arrow_schema::Schema::new(vec![
        Field::new("text", DataType::Utf8, true),
        Field::new(lance_core::ROW_ADDR, DataType::UInt64, false),
        Field::new(doc_index_storage_column(0), DataType::UInt32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["alpha", "alpha"])),
            Arc::new(UInt64Array::from(vec![0u64, 0u64])),
            Arc::new(UInt32Array::from(vec![0u32, 1u32])),
        ],
    )
    .unwrap();
    let mut builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default().document_granularity(DocumentGranularity::ListElement),
    );
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::once(async move { Ok(batch) }),
    ));
    builder.update(stream, store.as_ref(), None).await.unwrap();

    let index = InvertedIndex::load(store, None, &LanceCache::no_cache())
        .await
        .unwrap();
    assert!(index.params.get_document_granularity().is_list_element());
    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(1)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(&index),
            tokens,
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let err = index
        .bm25_search_prepared_after(
            prepared,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            None,
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, lance_core::Error::InvalidInput { .. }),
        "expected InvalidInput for ListElement granularity, got {err:?}"
    );
}

#[tokio::test]
async fn test_bm25_search_prepared_after_cold_address_projection_memory_admission() {
    // Gate 2 R1 Finding 5: loading a cold modern partition's address projection
    // must reserve its decode bytes from the supplied DataFusion MemoryPool
    // before decoding `ROW_ID`, failing cleanly on a tight memory budget.
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    let storage = Storage::memory();
    let directory = lance_io::storage::Path::from("cold_addr_pool_index");
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(storage),
        directory,
        Arc::new(LanceCache::no_cache()),
    ));
    let rows: Vec<(&str, &str, u64)> = (0..128u64).map(|r| ("alpha", "beta", r)).collect();
    write_pair_partition(&store, 0, &rows).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store, None, &LanceCache::no_cache())
        .await
        .unwrap();
    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(1)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(&index),
            tokens,
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );

    // 128 docs * 8 bytes = 1024 bytes; a 128-byte pool must reject BEFORE decode.
    let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128));
    let err = index
        .bm25_search_prepared_after(
            prepared.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(tiny_pool),
        )
        .await
        .unwrap_err();
    let msg = err.to_string().to_lowercase();
    assert!(
        msg.contains("resources exhausted") || msg.contains("memory"),
        "expected memory-limit resource error, got: {err}"
    );
    // Verify the cold address projection was NOT loaded after rejection.
    assert!(
        index.partitions[0]
            .docs
            .modern()
            .unwrap()
            .resident_address_projection()
            .is_none(),
        "cold address projection must not be decoded when reservation fails"
    );

    // With a sufficient pool, the same query succeeds and releases its reservation.
    let ok_pool = Arc::new(GreedyMemoryPool::new(64 * 1024));
    let hits = index
        .bm25_search_prepared_after(
            prepared,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(ok_pool.clone()),
        )
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(ok_pool.reserved(), 0);
}

#[tokio::test]
async fn test_bm25_search_prepared_after_selective_reverse_lookup_and_pinning_memory_admission() {
    // Gate 2 R2 Finding 2:
    // (a) Selective OR on an unordered, unremapped partition needs `8N` for
    //     the cold address column PLUS `4N` for `AddressDocIdLookup::Sorted`
    //     (`12N` total); an `8N` pool must reject before decoding either.
    // (b) When cached/resident, the projection is pinned for the whole query
    //     (succeeds with 0-byte pool); after cache eviction, cold reload is
    //     again gated by the memory pool.
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    const N: usize = 128;
    let addr_bytes = N * std::mem::size_of::<u64>(); // 1024 (8N)
    let lookup_bytes = N * std::mem::size_of::<u32>(); // 512 (4N)

    let storage = Arc::new(Storage::memory());
    let directory = lance_io::storage::Path::from("selective_reverse_lookup_pool_index");
    let store = Arc::new(LanceIndexStore::new(
        storage.clone(),
        directory.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    // Unordered (descending) addresses force `AddressDocIdLookup::Sorted`.
    let rows: Vec<(&str, &str, u64)> = (0..N as u64)
        .map(|r| ("alpha", "beta", N as u64 - r))
        .collect();
    write_pair_partition(&store, 0, &rows).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store.clone(), None, &LanceCache::no_cache())
        .await
        .unwrap();
    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(4)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(&index),
            tokens.clone(),
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );

    // Select 4 out of 128 rows (3.1% <= 10% -> materialize_selected = true).
    let allowed = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([5u64, 17, 64, 100]));
    let filter: Arc<dyn PreFilter> = Arc::new(MaskFilter(allowed));

    // (a1) A pool sized only for `8N` (addresses alone, not `12N`) must reject!
    let pool_8n: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(addr_bytes));
    let err = index
        .bm25_search_prepared_after(
            prepared.clone(),
            params.clone(),
            Operator::Or,
            filter.clone(),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool_8n),
        )
        .await
        .unwrap_err();
    let msg = err.to_string().to_lowercase();
    assert!(
        msg.contains("resources exhausted") || msg.contains("memory"),
        "expected memory exhaustion for 8N pool on 12N selective OR, got: {err}"
    );
    let docs = index.partitions[0].docs.modern().unwrap();
    assert!(docs.resident_address_projection().is_none());
    assert!(!docs.prewarm_status().reverse_lookup_ready);

    // (a2) A pool sized to `12N` admits both buffers, succeeds, and frees to 0.
    let pool_12n = Arc::new(GreedyMemoryPool::new(addr_bytes + lookup_bytes));
    let hits = index
        .bm25_search_prepared_after(
            prepared,
            params.clone(),
            Operator::Or,
            filter.clone(),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool_12n.clone()),
        )
        .await
        .unwrap();
    let hit_addrs: Vec<u64> = hits.into_iter().map(|(addr, _)| addr).collect();
    assert_eq!(hit_addrs, vec![5, 17, 64, 100]);
    assert_eq!(pool_12n.reserved(), 0);

    // (b) Cached index: once resident + reverse lookup initialized, a 0-byte
    // pool succeeds because the projection is pinned; after cache eviction,
    // cold reload is gated by the pool again.
    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        lance_core::cache::QuickCacheBackend::with_capacity(1024 * 1024),
    )));
    let cached_store = Arc::new(LanceIndexStore::new(storage, directory, cache.clone()));
    let cached_index = InvertedIndex::load(cached_store, None, &cache)
        .await
        .unwrap();
    let cached_prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(&cached_index),
            tokens,
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let warm_pool = Arc::new(GreedyMemoryPool::new(addr_bytes + lookup_bytes));
    let warm_hits = cached_index
        .bm25_search_prepared_after(
            cached_prepared.clone(),
            params.clone(),
            Operator::Or,
            filter.clone(),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(warm_pool.clone()),
        )
        .await
        .unwrap();
    assert_eq!(warm_hits.len(), 4);
    assert_eq!(warm_pool.reserved(), 0);

    // Resident + reverse lookup warm: reverse lookup (`4N`) is permanently
    // initialized in `OnceCell`, while the evictable `Shared` address column
    // still reserves `8N` for the query's lifetime (so mid-flight cache
    // eviction cannot leave the reader holding uncharged bytes). Thus an `8N`
    // pool succeeds (no `12N` charge!) while a `4N` pool rejects.
    let small_4n_pool = Arc::new(GreedyMemoryPool::new(lookup_bytes));
    let err_4n = cached_index
        .bm25_search_prepared_after(
            cached_prepared.clone(),
            params.clone(),
            Operator::Or,
            filter.clone(),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(small_4n_pool),
        )
        .await
        .unwrap_err();
    let msg_4n = err_4n.to_string().to_lowercase();
    assert!(
        msg_4n.contains("resources exhausted") || msg_4n.contains("memory"),
        "expected 4N pool to reject warm evictable 8N address column, got: {err_4n}"
    );

    let warm_8n_pool = Arc::new(GreedyMemoryPool::new(addr_bytes));
    let resident_hits = cached_index
        .bm25_search_prepared_after(
            cached_prepared.clone(),
            params.clone(),
            Operator::Or,
            filter.clone(),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(warm_8n_pool.clone()),
        )
        .await
        .unwrap();
    assert_eq!(resident_hits.len(), 4);
    assert_eq!(warm_8n_pool.reserved(), 0);

    // Evict cache -> address column is cold again -> tiny pool must reject!
    cache.clear().await;
    assert!(
        cached_index.partitions[0]
            .docs
            .modern()
            .unwrap()
            .resident_address_projection()
            .is_none()
    );
    let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128));
    let err = cached_index
        .bm25_search_prepared_after(
            cached_prepared,
            params,
            Operator::Or,
            filter,
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(tiny_pool),
        )
        .await
        .unwrap_err();
    let msg = err.to_string().to_lowercase();
    assert!(
        msg.contains("resources exhausted") || msg.contains("memory"),
        "expected memory exhaustion after cache eviction, got: {err}"
    );
}

#[tokio::test]
async fn test_bm25_search_prepared_after_cancellation_holds_reverse_lookup_reservation() {
    // Gate 2 R3 Finding 3: cancelling a selective OR query while
    // `AddressDocIdLookup::build` is running inside `spawn_cpu` must keep the
    // memory reservation charged until the blocking worker actually exits.
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    const N: usize = 128;
    let addr_bytes = N * std::mem::size_of::<u64>();
    let lookup_bytes = N * std::mem::size_of::<u32>();

    let storage = Arc::new(Storage::memory());
    let directory = lance_io::storage::Path::from("cancel_reverse_lookup_pool_index");
    let store = Arc::new(LanceIndexStore::new(
        storage,
        directory,
        Arc::new(LanceCache::no_cache()),
    ));
    let rows: Vec<(&str, &str, u64)> = (0..N as u64)
        .map(|r| ("alpha", "beta", N as u64 - r))
        .collect();
    write_pair_partition(&store, 0, &rows).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = Arc::new(
        InvertedIndex::load(store, None, &LanceCache::no_cache())
            .await
            .unwrap(),
    );
    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(4)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(index.as_ref()),
            tokens,
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let allowed = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([5u64, 17, 64, 100]));
    let filter: Arc<dyn PreFilter> = Arc::new(MaskFilter(allowed));

    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
    let started_tx = std::sync::Mutex::new(Some(started_tx));
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = std::sync::Mutex::new(release_rx);
    index.partitions[0]
        .docs
        .modern()
        .unwrap()
        .set_reverse_lookup_pause_hook(Some(Arc::new(move || {
            if let Some(tx) = started_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let _ = release_rx.lock().unwrap().recv();
        })));

    let total_budget = addr_bytes + lookup_bytes;
    let pool = Arc::new(GreedyMemoryPool::new(total_budget));
    let index_task = index.clone();
    let prepared_task = prepared.clone();
    let params_task = params.clone();
    let filter_task = filter.clone();
    let pool_task = pool.clone();
    let handle = tokio::spawn(async move {
        index_task
            .bm25_search_prepared_after(
                prepared_task,
                params_task,
                Operator::Or,
                filter_task,
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                Some(pool_task),
            )
            .await
    });

    // Wait asynchronously until the blocking `spawn_cpu` worker is paused inside
    // `AddressDocIdLookup::build`.
    tokio::time::timeout(std::time::Duration::from_secs(10), started_rx)
        .await
        .expect("reverse-lookup worker did not start")
        .expect("reverse-lookup worker dropped started_tx");
    assert_eq!(pool.reserved(), total_budget);

    // Abort/cancel the query future and wait for the tokio task to terminate.
    handle.abort();
    let _ = handle.await;

    // The blocking worker still owns its `Arc<MemoryReservation>` clone, so the
    // bytes stay charged and an immediate retry cannot double-admit!
    assert_eq!(
        pool.reserved(),
        total_budget,
        "cancellation must not release memory while AddressDocIdLookup::build worker is alive"
    );
    let retry_err = index
        .bm25_search_prepared_after(
            prepared,
            params,
            Operator::Or,
            filter,
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
        )
        .await
        .unwrap_err();
    let msg = retry_err.to_string().to_lowercase();
    assert!(
        msg.contains("resources exhausted") || msg.contains("memory"),
        "retry during paused worker must hit memory limit, got: {retry_err}"
    );

    // Release the blocking worker and confirm the reservation drops to 0 on exit.
    release_tx.send(()).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while pool.reserved() != 0 && std::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    assert_eq!(
        pool.reserved(),
        0,
        "reservation must release once the paused worker finishes"
    );
}

#[tokio::test]
async fn test_bm25_search_prepared_after_cold_batch_remapping_memory_admission() {
    // Gate 2 R3 Finding 4: cold batch remapping allocates raw `8N`, remapped
    // `8N`, `live_docs` RoaringBitmap, AND `remap_row_ids_async` chunk scratch
    // (`Vec<Option<u64>>` buffers). A pool sized only to `16N` must reject
    // before decoding, while a pool sized to `address_projection_decode_bytes()`
    // must succeed and release back to 0.
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    const N: usize = 128;
    let storage = Arc::new(Storage::memory());
    let directory = lance_io::storage::Path::from("cold_batch_remap_pool_index");
    let store = Arc::new(LanceIndexStore::new(
        storage,
        directory,
        Arc::new(LanceCache::no_cache()),
    ));
    let rows: Vec<(&str, &str, u64)> = (0..N as u64).map(|r| ("alpha", "beta", r)).collect();
    write_pair_partition(&store, 0, &rows).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let remapper: Arc<dyn BatchRowIdRemapper> = Arc::new(OffsetBatchRemapper::default());
    let index = InvertedIndex::load_with_remapping(store, Some(remapper), &LanceCache::no_cache())
        .await
        .unwrap();
    let docs = index.partitions[0].docs.modern().unwrap();

    // Independently derive peak production remapping budget for N = 128 without
    // reading `docs.address_projection_decode_bytes()`:
    //   raw u64 (8N) + remapped u64 (8N) + roaring bitmap (<= 2N + 64)
    //   + QueryRowIdRemapper/remap_row_ids_async + StablePartitionMapping requests (105N)
    //   + full RowMapChunk held labels (32 * 65,536 * 2 + 32 * 65,536 / 8 = 4,456,448 B).
    let row_map_chunk_bytes = 32usize * 65_536 * 2 + (32usize * 65_536).div_ceil(8);
    let old_126n_budget = N * (8 + 8 + 2 + 108) + 64; // 126N + 64: missing full RowMapChunk bound
    let independent_sufficient_budget = N * (8 + 8 + 2 + 105) + 64 + row_map_chunk_bytes;

    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(4)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(&index),
            tokens,
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );

    // A pool sized to the old 126N + 64 estimate must reject before decoding `ROW_ID`.
    let pool_small: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(old_126n_budget));
    let err = index
        .bm25_search_prepared_after(
            prepared.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool_small),
        )
        .await
        .unwrap_err();
    let msg = err.to_string().to_lowercase();
    assert!(
        msg.contains("resources exhausted") || msg.contains("memory"),
        "expected memory exhaustion for 126N+64 pool on batch remapping, got: {err}"
    );
    assert!(docs.resident_address_projection().is_none());

    // An independently derived sufficient pool (123N + 64 + RowMapChunk) succeeds and frees to 0.
    let ok_pool = Arc::new(GreedyMemoryPool::new(independent_sufficient_budget));
    let hits = index
        .bm25_search_prepared_after(
            prepared.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(ok_pool.clone()),
        )
        .await
        .unwrap();
    assert_eq!(hits.len(), 4);
    assert_eq!(ok_pool.reserved(), 0);

    // Gate 2 R4 Finding 5: second unfiltered query on the now-resident remapped
    // projection shares the immutable `Arc<RoaringBitmap>` without cloning it,
    // succeeding with a 0-byte pool and identical Arc pointer across calls.
    let proj = docs
        .resident_address_projection()
        .expect("remapped projection stays resident");
    let vis1 = docs
        .visibility_with_projection(
            proj.clone(),
            Arc::new(RowAddrMask::all_rows()),
            false,
            None,
            None,
        )
        .await
        .unwrap();
    let vis2 = docs
        .visibility_with_projection(proj, Arc::new(RowAddrMask::all_rows()), false, None, None)
        .await
        .unwrap();
    match (vis1, vis2) {
        (DocVisibility::Selected(b1), DocVisibility::Selected(b2)) => {
            assert!(
                Arc::ptr_eq(&b1, &b2),
                "warm remapped select-all visibility must share immutable Arc<RoaringBitmap>"
            );
        }
        other => panic!("expected shared Selected visibility, got {other:?}"),
    }
    let zero_pool = Arc::new(GreedyMemoryPool::new(0));
    let hits2 = index
        .bm25_search_prepared_after(
            prepared,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(zero_pool),
        )
        .await
        .unwrap();
    assert_eq!(hits2.len(), 4);
}

#[tokio::test]
async fn test_bm25_search_prepared_after_cold_sync_remapping_with_deletions_memory_admission() {
    // Synchronous remapping builds `live_docs: RoaringBitmap` directly without
    // allocating an unreserved `Vec<u32>` scratch buffer when rows are deleted,
    // so a pool sized exactly to `address_projection_decode_bytes()` suffices
    // across all deletion patterns (first-dead, interior-dead, all-dead).
    use crate::scalar::RowIdRemapper;
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    #[derive(Debug, Clone, Copy)]
    enum DeletePattern {
        InteriorMod3,
        FirstAndMod3,
        AllDead,
        AlternatingAfter3Live,
        SecondContainerAlternatingAfter3Live,
    }

    impl DeletePattern {
        fn is_deleted(self, row_id: u64) -> bool {
            match self {
                Self::InteriorMod3 => row_id % 3 == 1,
                Self::FirstAndMod3 => row_id == 0 || row_id % 3 == 1,
                Self::AllDead => true,
                Self::AlternatingAfter3Live => row_id >= 3 && (row_id & 1) == 1,
                Self::SecondContainerAlternatingAfter3Live => row_id >= 65_539 && (row_id & 1) == 1,
            }
        }
    }

    #[derive(Debug)]
    struct DeletingOffsetRemapper {
        pattern: DeletePattern,
    }

    impl RowIdRemapper for DeletingOffsetRemapper {
        fn remap_row_id(&self, row_id: u64) -> Option<u64> {
            if self.pattern.is_deleted(row_id) {
                None
            } else {
                Some(row_id + 100_000)
            }
        }

        fn remap_row_addrs_tree_map(
            &self,
            _: &lance_select::RowAddrTreeMap,
        ) -> lance_select::RowAddrTreeMap {
            unimplemented!()
        }

        fn remap_row_ids_roaring_tree_map(
            &self,
            _: &roaring::RoaringTreemap,
        ) -> roaring::RoaringTreemap {
            unimplemented!()
        }

        fn remap_row_ids_record_batch(
            &self,
            _: arrow_array::RecordBatch,
            _: usize,
        ) -> std::result::Result<arrow_array::RecordBatch, lance_core::Error> {
            unimplemented!()
        }
    }

    for (label, num_docs, pattern) in [
        ("interior_dead", 16_384usize, DeletePattern::InteriorMod3),
        ("first_dead", 16_384, DeletePattern::FirstAndMod3),
        ("all_dead", 16_384, DeletePattern::AllDead),
        (
            "alternating_after_3_live",
            65_536,
            DeletePattern::AlternatingAfter3Live,
        ),
        (
            "second_container_alternating_after_3_live",
            65_536 + 16_384,
            DeletePattern::SecondContainerAlternatingAfter3Live,
        ),
    ] {
        let containers = num_docs.div_ceil(65_536);
        let live_docs_upper = (num_docs * std::mem::size_of::<u16>())
            .min(containers * 8 * 1024)
            .saturating_add(containers * 64);
        let expected_budget = 2 * num_docs * std::mem::size_of::<u64>() + live_docs_upper;

        let storage = Arc::new(Storage::memory());
        let directory = lance_io::storage::Path::from(format!("cold_sync_remap_{label}"));
        let store = Arc::new(LanceIndexStore::new(
            storage,
            directory,
            Arc::new(LanceCache::no_cache()),
        ));
        let rows: Vec<(&str, &str, u64)> =
            (0..num_docs as u64).map(|r| ("alpha", "beta", r)).collect();
        write_pair_partition(&store, 0, &rows).await;
        write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

        let remapper: Arc<dyn RowIdRemapper> = Arc::new(DeletingOffsetRemapper { pattern });
        let index = InvertedIndex::load(store, Some(remapper), &LanceCache::no_cache())
            .await
            .unwrap();
        let docs = index.partitions[0].docs.modern().unwrap();
        assert_eq!(
            docs.address_projection_decode_bytes(),
            expected_budget,
            "sync remap decode budget ({label}) must equal 16N + live_docs_upper with no 4N Vec<u32>"
        );

        let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
        let params = Arc::new(FtsSearchParams::new().with_limit(Some(8)));
        let prepared = Arc::new(
            crate::scalar::inverted::prepare_bm25_query(
                std::slice::from_ref(&index),
                tokens,
                &params,
                None,
                None,
            )
            .await
            .unwrap(),
        );

        let pool_too_small: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(expected_budget - 1));
        let err = index
            .bm25_search_prepared_after(
                prepared.clone(),
                params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                Some(pool_too_small),
            )
            .await
            .unwrap_err();
        let msg = err.to_string().to_lowercase();
        assert!(
            msg.contains("resources exhausted") || msg.contains("memory"),
            "pool 1 byte below decode budget must fail ({label}), got: {err}"
        );
        assert!(docs.resident_address_projection().is_none());

        let ok_pool = Arc::new(GreedyMemoryPool::new(expected_budget));
        let hits = index
            .bm25_search_prepared_after(
                prepared,
                params,
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                Some(ok_pool.clone()),
            )
            .await
            .unwrap();
        if matches!(pattern, DeletePattern::AllDead) {
            assert!(hits.is_empty(), "all-dead remap must return 0 hits");
        } else {
            assert_eq!(hits.len(), 8, "live remap ({label}) must return 8 hits");
            for (addr, _) in &hits {
                let orig = addr.checked_sub(100_000).expect("remapped offset");
                assert!(
                    !pattern.is_deleted(orig),
                    "deleted row {orig} leaked ({label})"
                );
            }
        }
        assert_eq!(
            ok_pool.reserved(),
            0,
            "reservation must drain to 0 ({label})"
        );

        let proj = docs
            .resident_address_projection()
            .expect("sync remapped projection must stay resident");
        let expected_live = (0..num_docs as u64)
            .filter(|&r| !pattern.is_deleted(r))
            .count();
        assert_eq!(
            proj.live_len(),
            expected_live,
            "live_docs cardinality mismatch ({label})"
        );
        let live_bytes = proj
            .live_docs_serialized_size()
            .expect("sync remapped projection must own live_docs bitmap");
        assert!(
            live_bytes <= live_docs_upper,
            "live_docs representation size {live_bytes} exceeded reserved upper bound {live_docs_upper} ({label})"
        );
    }
}

#[tokio::test]
async fn test_bm25_search_prepared_after_cancellation_holds_sync_remap_reservation() {
    // Cancelling a query while `VersionAddressProjection::try_new_async` is
    // offloaded to `spawn_cpu` must keep the decode `MemoryReservation` charged
    // until the blocking remapping closure exits, across both uncached OnceCell
    // and cache-backed paths.
    use crate::scalar::RowIdRemapper;
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    #[derive(Debug)]
    struct PausingRemapper {
        started: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        release: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    }

    impl RowIdRemapper for PausingRemapper {
        fn remap_row_id(&self, row_id: u64) -> Option<u64> {
            if let Some(tx) = self.started.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.release.lock().unwrap().take() {
                let _ = rx.recv();
            }
            if row_id.is_multiple_of(5) {
                None
            } else {
                Some(row_id + 50_000)
            }
        }

        fn remap_row_addrs_tree_map(
            &self,
            _: &lance_select::RowAddrTreeMap,
        ) -> lance_select::RowAddrTreeMap {
            unimplemented!()
        }

        fn remap_row_ids_roaring_tree_map(
            &self,
            _: &roaring::RoaringTreemap,
        ) -> roaring::RoaringTreemap {
            unimplemented!()
        }

        fn remap_row_ids_record_batch(
            &self,
            _: arrow_array::RecordBatch,
            _: usize,
        ) -> std::result::Result<arrow_array::RecordBatch, lance_core::Error> {
            unimplemented!()
        }
    }

    const N: usize = 16_384;
    for (label, use_physical_cache, cache) in [
        ("no_cache", false, LanceCache::no_cache()),
        (
            "with_physical_cache",
            true,
            LanceCache::with_capacity(64 * 1024 * 1024),
        ),
    ] {
        let _tmp = tempfile::tempdir().unwrap();
        let (storage, directory) = if use_physical_cache {
            let dir = lance_io::storage::Path::from_filesystem_path(_tmp.path()).unwrap();
            (Arc::new(Storage::local()), dir)
        } else {
            (
                Arc::new(Storage::memory()),
                lance_io::storage::Path::from(format!("cancel_sync_remap_{label}")),
            )
        };
        let store = Arc::new(LanceIndexStore::new(
            storage,
            directory,
            Arc::new(cache.clone()),
        ));
        let rows: Vec<(&str, &str, u64)> = (0..N as u64).map(|r| ("alpha", "beta", r)).collect();
        write_pair_partition(&store, 0, &rows).await;
        write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

        let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let remapper: Arc<dyn RowIdRemapper> = Arc::new(PausingRemapper {
            started: std::sync::Mutex::new(Some(started_tx)),
            release: std::sync::Mutex::new(Some(release_rx)),
        });

        let load = InvertedIndex::load(store, Some(remapper), &cache);
        let index = if use_physical_cache {
            load.with_physical_cache().await.unwrap()
        } else {
            load.await.unwrap()
        };
        let docs = index.partitions[0].docs.modern().unwrap();
        let total_budget = docs.address_projection_decode_bytes();

        let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
        let params = Arc::new(FtsSearchParams::new().with_limit(Some(4)));
        let prepared = Arc::new(
            crate::scalar::inverted::prepare_bm25_query(
                std::slice::from_ref(&index),
                tokens,
                &params,
                None,
                None,
            )
            .await
            .unwrap(),
        );

        let pool = Arc::new(GreedyMemoryPool::new(total_budget));
        let index_task = index.clone();
        let prepared_task = prepared.clone();
        let params_task = params.clone();
        let pool_task = pool.clone();
        let handle = tokio::spawn(async move {
            index_task
                .bm25_search_prepared_after(
                    prepared_task,
                    params_task,
                    Operator::Or,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    None,
                    1.0,
                    None,
                    Some(pool_task),
                )
                .await
        });

        tokio::time::timeout(std::time::Duration::from_secs(10), started_rx)
            .await
            .expect("sync remap worker did not start")
            .expect("sync remap worker dropped started_tx");
        assert_eq!(
            pool.reserved(),
            total_budget,
            "worker must hold full budget ({label})"
        );

        handle.abort();
        let _ = handle.await;

        assert_eq!(
            pool.reserved(),
            total_budget,
            "cancellation must not release memory while sync remap spawn_cpu worker is alive ({label})"
        );
        let retry_err = index
            .bm25_search_prepared_after(
                prepared,
                params,
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                Some(pool.clone()),
            )
            .await
            .unwrap_err();
        let msg = retry_err.to_string().to_lowercase();
        assert!(
            msg.contains("resources exhausted") || msg.contains("memory"),
            "retry while paused sync remap worker runs must hit memory limit ({label}), got: {retry_err}"
        );

        release_tx.send(()).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while pool.reserved() != 0 && std::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(
            pool.reserved(),
            0,
            "reservation must release cleanly once paused sync remap worker exits ({label})"
        );
    }
}

#[tokio::test]
async fn test_bm25_search_prepared_after_cancellation_holds_live_hull_reservation() {
    // Gate 2 R4 Finding 3: cancelling a cold query while `visibility.may_match()`
    // is paused inside `spawn_cpu` computing `live_address_hull()` must keep the
    // address reservation charged so a different cold partition cannot acquire
    // the same budget until the hull worker exits.
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    const N: usize = 128;
    let addr_bytes = N * std::mem::size_of::<u64>(); // 1024 B per cold partition

    let storage = Arc::new(Storage::memory());
    let dir0 = lance_io::storage::Path::from("cancel_hull_pool_index_0");
    let store0 = Arc::new(LanceIndexStore::new(
        storage.clone(),
        dir0,
        Arc::new(LanceCache::no_cache()),
    ));
    let rows0: Vec<(&str, &str, u64)> = (0..N as u64).map(|r| ("alpha", "beta", r)).collect();
    write_pair_partition(&store0, 0, &rows0).await;
    write_test_metadata(&store0, vec![0], InvertedIndexParams::default()).await;

    let dir1 = lance_io::storage::Path::from("cancel_hull_pool_index_1");
    let store1 = Arc::new(LanceIndexStore::new(
        storage,
        dir1,
        Arc::new(LanceCache::no_cache()),
    ));
    let rows1: Vec<(&str, &str, u64)> =
        (0..N as u64).map(|r| ("alpha", "beta", 1000 + r)).collect();
    write_pair_partition(&store1, 0, &rows1).await;
    write_test_metadata(&store1, vec![0], InvertedIndexParams::default()).await;

    let index0 = Arc::new(
        InvertedIndex::load(store0, None, &LanceCache::no_cache())
            .await
            .unwrap(),
    );
    let index1 = Arc::new(
        InvertedIndex::load(store1, None, &LanceCache::no_cache())
            .await
            .unwrap(),
    );
    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(4)));
    let prepared0 = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(index0.as_ref()),
            tokens.clone(),
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let prepared1 = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(index1.as_ref()),
            tokens,
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );

    // Broad allow-list (50% > 10% flat threshold) -> DocVisibility::Filtered ->
    // `may_match_with_guard` spawns `live_address_hull()` on `spawn_cpu`.
    let broad_allowed = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(0..64u64));
    let filter0: Arc<dyn PreFilter> = Arc::new(MaskFilter(broad_allowed));

    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
    let started_tx = std::sync::Mutex::new(Some(started_tx));
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = std::sync::Mutex::new(release_rx);
    index0.partitions[0]
        .docs
        .modern()
        .unwrap()
        .set_live_hull_pause_hook(Some(Arc::new(move || {
            if let Some(tx) = started_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let _ = release_rx.lock().unwrap().recv();
        })));

    // Pool sized for ONE cold partition (`8N`).
    let pool = Arc::new(GreedyMemoryPool::new(addr_bytes));
    let index0_task = index0.clone();
    let prepared0_task = prepared0.clone();
    let params_task = params.clone();
    let pool_task = pool.clone();
    let handle = tokio::spawn(async move {
        index0_task
            .bm25_search_prepared_after(
                prepared0_task,
                params_task,
                Operator::Or,
                filter0,
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                Some(pool_task),
            )
            .await
    });

    tokio::time::timeout(std::time::Duration::from_secs(10), started_rx)
        .await
        .expect("live-hull worker did not start")
        .expect("live-hull worker dropped started_tx");
    assert_eq!(pool.reserved(), addr_bytes);

    // Abort query 0 while its hull worker is paused.
    handle.abort();
    let _ = handle.await;
    assert_eq!(
        pool.reserved(),
        addr_bytes,
        "cancellation must not release address reservation while live_address_hull worker is alive"
    );

    // A DIFFERENT cold partition must be rejected while partition 0's worker holds the budget!
    let err = index1
        .bm25_search_prepared_after(
            prepared1.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
        )
        .await
        .unwrap_err();
    let msg = err.to_string().to_lowercase();
    assert!(
        msg.contains("resources exhausted") || msg.contains("memory"),
        "different cold partition must be rejected while hull worker holds budget, got: {err}"
    );
    assert!(
        index1.partitions[0]
            .docs
            .modern()
            .unwrap()
            .resident_address_projection()
            .is_none()
    );

    // Unblock partition 0's hull worker -> budget releases to 0 -> partition 1 succeeds!
    release_tx.send(()).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while pool.reserved() != 0 && std::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    assert_eq!(pool.reserved(), 0);
    let hits1 = index1
        .bm25_search_prepared_after(
            prepared1,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
        )
        .await
        .unwrap();
    assert_eq!(hits1.len(), 4);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn test_bm25_search_prepared_after_grouped_fuzzy_and_bounded_exact() {
    // Gate 2 R1 Finding 6: grouped fuzzy AND must execute with bounded O(limit)
    // TopKCollector admission rather than falling back to `with_limit(None)`,
    // while matching the full exact oracle bit-for-bit across all pages.
    let storage = Storage::memory();
    let directory = lance_io::storage::Path::from("grouped_fuzzy_and_index");
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(storage),
        directory,
        Arc::new(LanceCache::no_cache()),
    ));
    let rows: Vec<(&str, &str, u64)> = (0..256u64)
        .map(|r| {
            let first = if r % 2 == 0 { "alpha" } else { "alphe" };
            (first, "beta", 256 - r)
        })
        .collect();
    write_pair_partition(&store, 0, &rows).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store, None, &LanceCache::no_cache())
        .await
        .unwrap();
    let tokens = Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text);
    let base_params = FtsSearchParams::new()
        .with_fuzziness(Some(1))
        .with_max_expansions(10);
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            tokens,
            &base_params,
            Operator::And,
            None,
            None,
        )
        .await
        .unwrap(),
    );

    let full_docs = index
        .bm25_search_prepared_documents(
            prepared.clone(),
            Arc::new(base_params.clone().with_limit(None)),
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    let mut oracle: Vec<(u64, u32)> = full_docs
        .into_iter()
        .map(|d| {
            (
                d.row_id,
                crate::scalar::inverted::normalize_fts_score(d.score.0).to_bits(),
            )
        })
        .collect();
    oracle.sort_unstable_by(|a, b| {
        f32::from_bits(b.1)
            .total_cmp(&f32::from_bits(a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    assert_eq!(oracle.len(), 256);

    for page_size in [1usize, 7] {
        let mut after: Option<FtsSearchAfter> = None;
        let mut paged: Vec<(u64, u32)> = Vec::new();
        loop {
            let hits = index
                .bm25_search_prepared_after(
                    prepared.clone(),
                    Arc::new(base_params.clone().with_limit(Some(page_size))),
                    Operator::And,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    after,
                    1.0,
                    None,
                    None,
                )
                .await
                .unwrap();
            if hits.is_empty() {
                break;
            }
            assert!(hits.len() <= page_size);
            for &(addr, score) in &hits {
                paged.push((
                    addr,
                    crate::scalar::inverted::normalize_fts_score(score).to_bits(),
                ));
            }
            if hits.len() < page_size {
                break;
            }
            let &(last_addr, last_score) = hits.last().unwrap();
            after = Some(FtsSearchAfter::new(last_score, last_addr));
        }
        assert_eq!(
            paged, oracle,
            "grouped fuzzy AND mismatch for page_size={page_size}"
        );
    }
}

#[tokio::test]
async fn test_bm25_search_prepared_after_uncached_concurrent_reader_pins_reservation() {
    // Gate 2 R5 Finding 3: when Query A loads a cold uncached (`no_cache()`)
    // partition's address column under a DataFusion MemoryPool, a concurrent
    // Reader B that upgrades `shared_addresses` MUST share A's MemoryReservation.
    // Once Query A finishes, the `8N` reservation stays charged until Reader B
    // drops its projection, blocking Query C on a different cold partition from
    // reusing the same pool budget concurrently.
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    const N: usize = 128;
    let addr_bytes = N * std::mem::size_of::<u64>();

    let storage = Arc::new(Storage::memory());
    let store0 = Arc::new(LanceIndexStore::new(
        storage.clone(),
        lance_io::storage::Path::from("uncached_shared_res_0"),
        Arc::new(LanceCache::no_cache()),
    ));
    let rows0: Vec<(&str, &str, u64)> = (0..N as u64).map(|r| ("alpha", "beta", r)).collect();
    write_pair_partition(&store0, 0, &rows0).await;
    write_test_metadata(&store0, vec![0], InvertedIndexParams::default()).await;

    let store1 = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from("uncached_shared_res_1"),
        Arc::new(LanceCache::no_cache()),
    ));
    let rows1: Vec<(&str, &str, u64)> =
        (0..N as u64).map(|r| ("alpha", "beta", 2000 + r)).collect();
    write_pair_partition(&store1, 0, &rows1).await;
    write_test_metadata(&store1, vec![0], InvertedIndexParams::default()).await;

    let index0 = Arc::new(
        InvertedIndex::load(store0, None, &LanceCache::no_cache())
            .await
            .unwrap(),
    );
    let index1 = Arc::new(
        InvertedIndex::load(store1, None, &LanceCache::no_cache())
            .await
            .unwrap(),
    );
    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(4)));
    let prepared0 = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(index0.as_ref()),
            tokens.clone(),
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let prepared1 = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(index1.as_ref()),
            tokens,
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );

    let broad_allowed = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(0..64u64));
    let filter0: Arc<dyn PreFilter> = Arc::new(MaskFilter(broad_allowed));

    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
    let started_tx = std::sync::Mutex::new(Some(started_tx));
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = std::sync::Mutex::new(release_rx);
    let docs0 = index0.partitions[0].docs.modern().unwrap();
    docs0.set_live_hull_pause_hook(Some(Arc::new(move || {
        if let Some(tx) = started_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let _ = release_rx.lock().unwrap().recv();
    })));

    // Pool sized for ONE cold partition (`8N`).
    let pool = Arc::new(GreedyMemoryPool::new(addr_bytes));
    let index0_task = index0.clone();
    let prepared0_task = prepared0.clone();
    let params_task = params.clone();
    let pool_task = pool.clone();
    let query_a = tokio::spawn(async move {
        index0_task
            .bm25_search_prepared_after(
                prepared0_task,
                params_task,
                Operator::Or,
                filter0,
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                Some(pool_task),
            )
            .await
    });

    // Wait until Query A has decoded `index0`'s uncached address column and paused.
    tokio::time::timeout(std::time::Duration::from_secs(10), started_rx)
        .await
        .expect("Query A did not reach pause hook")
        .expect("started_tx dropped");
    assert_eq!(pool.reserved(), addr_bytes);

    // Concurrent Reader B upgrades `shared_addresses` while Query A is active.
    let reader_b_projection = docs0
        .resident_address_projection()
        .expect("Reader B must observe Query A's resident projection");
    assert!(reader_b_projection.has_query_reservation());

    // Release Query A and wait for it to finish completely.
    release_tx.send(()).unwrap();
    let hits_a = query_a.await.unwrap().unwrap();
    assert_eq!(hits_a.len(), 4);

    // Query A has returned, yet Reader B still keeps the uncached `8N` array alive:
    // the pool MUST remain charged at `addr_bytes` and reject cold Query C on `index1`!
    assert_eq!(
        pool.reserved(),
        addr_bytes,
        "pool must stay charged while concurrent Reader B holds uncached shared addresses"
    );
    let err_c = index1
        .bm25_search_prepared_after(
            prepared1.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
        )
        .await
        .unwrap_err();
    let msg = err_c.to_string().to_lowercase();
    assert!(
        msg.contains("resources exhausted") || msg.contains("memory"),
        "cold partition C must be rejected while Reader B pins A's uncached array, got: {err_c}"
    );

    // Once Reader B drops its projection, the reservation releases to 0 and Query C succeeds.
    drop(reader_b_projection);
    assert_eq!(pool.reserved(), 0);
    assert!(docs0.resident_address_projection().is_none());

    let hits_c = index1
        .bm25_search_prepared_after(
            prepared1,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
        )
        .await
        .unwrap();
    assert_eq!(hits_c.len(), 4);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn test_bm25_search_prepared_after_positive_boost_exact_and_invalid_boost_rejected() {
    // Gate 2 R5 Finding 4: `bm25_search_prepared_after` rejects non-positive /
    // non-finite boosts and produces bit-identical paginated results for positive boosts.
    let storage = Storage::memory();
    let directory = lance_io::storage::Path::from("boosted_search_after_index");
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(storage),
        directory,
        Arc::new(LanceCache::no_cache()),
    ));
    let rows: Vec<(&str, &str, u64)> = (0..128u64)
        .map(|r| {
            if r % 3 == 0 {
                ("alpha", "beta", 128 - r)
            } else {
                ("alpha", "gamma", 128 - r)
            }
        })
        .collect();
    write_pair_partition(&store, 0, &rows).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store, None, &LanceCache::no_cache())
        .await
        .unwrap();
    let tokens = Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text);
    let base_params = FtsSearchParams::new();
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            tokens,
            &base_params,
            Operator::Or,
            None,
            None,
        )
        .await
        .unwrap(),
    );

    for bad_boost in [
        0.0_f32,
        -0.0,
        -2.5,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let err = index
            .bm25_search_prepared_after(
                prepared.clone(),
                Arc::new(base_params.clone().with_limit(Some(4))),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                bad_boost,
                None,
                None,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput for boost={bad_boost}, got {err:?}"
        );
    }

    const BOOST: f32 = 2.5;
    let full_docs = index
        .bm25_search_prepared_documents(
            prepared.clone(),
            Arc::new(base_params.clone().with_limit(None)),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    let mut oracle: Vec<(u64, u32)> = full_docs
        .into_iter()
        .map(|d| {
            (
                d.row_id,
                crate::scalar::inverted::normalize_fts_score(d.score.0 * BOOST).to_bits(),
            )
        })
        .collect();
    oracle.sort_unstable_by(|a, b| {
        f32::from_bits(b.1)
            .total_cmp(&f32::from_bits(a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    assert_eq!(oracle.len(), 128);

    let mut after: Option<FtsSearchAfter> = None;
    let mut paged: Vec<(u64, u32)> = Vec::new();
    loop {
        let hits = index
            .bm25_search_prepared_after(
                prepared.clone(),
                Arc::new(base_params.clone().with_limit(Some(5))),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                after,
                BOOST,
                None,
                None,
            )
            .await
            .unwrap();
        if hits.is_empty() {
            break;
        }
        for &(addr, score) in &hits {
            paged.push((
                addr,
                crate::scalar::inverted::normalize_fts_score(score).to_bits(),
            ));
        }
        if hits.len() < 5 {
            break;
        }
        let &(last_addr, last_score) = hits.last().unwrap();
        after = Some(FtsSearchAfter::new(last_score, last_addr));
    }
    assert_eq!(paged, oracle);
}

#[tokio::test]
async fn test_bm25_search_prepared_after_cached_eviction_concurrent_reader_pins_reservation() {
    // Gate 2 Step 2B R1 Finding 2: Query A loads a cold partition into a live
    // `index_cache` (`QuickCacheBackend`), then `cache.clear()` evicts the entry
    // while Query A is still holding the array. Query B upgrades the weak array
    // reference, Query A finishes and exits, yet Query B MUST keep the `8N`
    // memory pool reservation pinned until Query B drops (blocking cold Query C
    // on a different partition from reusing the same pool budget concurrently).
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    const N: usize = 128;
    let addr_bytes = N * std::mem::size_of::<u64>();

    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        lance_core::cache::QuickCacheBackend::with_capacity(1024 * 1024),
    )));

    let store0 = Arc::new(LanceIndexStore::new(
        storage.clone(),
        lance_io::storage::Path::from("cached_evict_shared_res_0"),
        cache.clone(),
    ));
    let rows0: Vec<(&str, &str, u64)> = (0..N as u64).map(|r| ("alpha", "beta", r)).collect();
    write_pair_partition(&store0, 0, &rows0).await;
    write_test_metadata(&store0, vec![0], InvertedIndexParams::default()).await;

    let store1 = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from("cached_evict_shared_res_1"),
        cache.clone(),
    ));
    let rows1: Vec<(&str, &str, u64)> =
        (0..N as u64).map(|r| ("alpha", "beta", 2000 + r)).collect();
    write_pair_partition(&store1, 0, &rows1).await;
    write_test_metadata(&store1, vec![0], InvertedIndexParams::default()).await;

    let index0 = Arc::new(InvertedIndex::load(store0, None, &cache).await.unwrap());
    let index1 = Arc::new(InvertedIndex::load(store1, None, &cache).await.unwrap());
    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(4)));
    let prepared0 = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(index0.as_ref()),
            tokens.clone(),
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let prepared1 = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(index1.as_ref()),
            tokens,
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );

    let broad_allowed = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(0..64u64));
    let filter0: Arc<dyn PreFilter> = Arc::new(MaskFilter(broad_allowed));

    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
    let started_tx = std::sync::Mutex::new(Some(started_tx));
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = std::sync::Mutex::new(release_rx);
    let docs0 = index0.partitions[0].docs.modern().unwrap();
    docs0.set_live_hull_pause_hook(Some(Arc::new(move || {
        if let Some(tx) = started_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let _ = release_rx.lock().unwrap().recv();
    })));

    // Pool sized for ONE cold partition (`8N`).
    let pool = Arc::new(GreedyMemoryPool::new(addr_bytes));
    let index0_task = index0.clone();
    let prepared0_task = prepared0.clone();
    let params_task = params.clone();
    let pool_task = pool.clone();
    let query_a = tokio::spawn(async move {
        index0_task
            .bm25_search_prepared_after(
                prepared0_task,
                params_task,
                Operator::Or,
                filter0,
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                Some(pool_task),
            )
            .await
    });

    // 1. Query A loads `index0` into `cache` and pauses inside `may_match_with_guard`.
    tokio::time::timeout(std::time::Duration::from_secs(10), started_rx)
        .await
        .expect("Query A did not reach pause hook")
        .expect("started_tx dropped");
    assert_eq!(pool.reserved(), addr_bytes);

    // 2. Cache evicts `index0`'s `CachedDocRowIds` entry while Query A still holds `values`.
    cache.clear().await;

    // 3. Concurrent Query B upgrades the still-live weak array reference AFTER eviction.
    let reader_b_projection = docs0
        .resident_address_projection()
        .expect("Reader B upgrades A's still-live array after cache eviction");
    assert!(
        reader_b_projection.has_query_reservation(),
        "Reader B must share Query A's reservation after cache eviction"
    );

    // 4. Query A finishes and exits cleanly.
    release_tx.send(()).unwrap();
    let hits_a = query_a.await.unwrap().unwrap();
    assert_eq!(hits_a.len(), 4);

    // 5. While Reader B holds the evicted array, `pool` MUST remain charged at `8N`
    //    and reject cold Query C on `index1`!
    assert_eq!(
        pool.reserved(),
        addr_bytes,
        "evicted cached array must remain charged while Reader B still holds it"
    );
    let err_c = index1
        .bm25_search_prepared_after(
            prepared1.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
        )
        .await
        .unwrap_err();
    let msg = err_c.to_string().to_lowercase();
    assert!(
        msg.contains("resources exhausted") || msg.contains("memory"),
        "cold Query C must be rejected while Reader B pins evicted array, got: {err_c}"
    );

    // 6. Once Reader B drops, the reservation releases to 0 and Query C succeeds.
    drop(reader_b_projection);
    assert_eq!(pool.reserved(), 0);
    assert!(docs0.resident_address_projection().is_none());

    let hits_c = index1
        .bm25_search_prepared_after(
            prepared1,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
        )
        .await
        .unwrap();
    assert_eq!(hits_c.len(), 4);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn test_bm25_search_prepared_after_warm_cache_hit_eviction_blocks_cold_query() {
    // Gate 2 Step 2B R2 Finding 2:
    // Query A loads a cold partition into `QuickCacheBackend`, finishes, and
    // releases its reservation (`pool.reserved() == 0`). Query B then hits the
    // warm cache and reserves `8N` for its hold period. While Query B is active,
    // `cache.clear()` evicts the entry. Query B MUST keep `pool.reserved() == 8N`
    // and reject cold Query C on a different partition until Query B exits.
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    const N: usize = 128;
    let addr_bytes = N * std::mem::size_of::<u64>();

    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        lance_core::cache::QuickCacheBackend::with_capacity(1024 * 1024),
    )));

    let store0 = Arc::new(LanceIndexStore::new(
        storage.clone(),
        lance_io::storage::Path::from("warm_evict_blocks_cold_0"),
        cache.clone(),
    ));
    let rows0: Vec<(&str, &str, u64)> = (0..N as u64).map(|r| ("alpha", "beta", r)).collect();
    write_pair_partition(&store0, 0, &rows0).await;
    write_test_metadata(&store0, vec![0], InvertedIndexParams::default()).await;

    let store1 = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from("warm_evict_blocks_cold_1"),
        cache.clone(),
    ));
    let rows1: Vec<(&str, &str, u64)> =
        (0..N as u64).map(|r| ("alpha", "beta", 4000 + r)).collect();
    write_pair_partition(&store1, 0, &rows1).await;
    write_test_metadata(&store1, vec![0], InvertedIndexParams::default()).await;

    let index0 = Arc::new(InvertedIndex::load(store0, None, &cache).await.unwrap());
    let index1 = Arc::new(InvertedIndex::load(store1, None, &cache).await.unwrap());
    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(4)));
    let prepared0 = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(index0.as_ref()),
            tokens.clone(),
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let prepared1 = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(index1.as_ref()),
            tokens,
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );

    // 1. Query A loads `index0` cold into `cache`, finishes, and releases its reservation.
    let pool = Arc::new(GreedyMemoryPool::new(addr_bytes));
    let hits_a = index0
        .bm25_search_prepared_after(
            prepared0.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
        )
        .await
        .unwrap();
    assert_eq!(hits_a.len(), 4);
    assert_eq!(pool.reserved(), 0);
    let docs0 = index0.partitions[0].docs.modern().unwrap();
    assert!(docs0.resident_address_projection().is_some());

    // 2. Query B hits the warm cache on `index0` with a filtered allow-list so it
    //    pauses inside `may_match_with_guard` while holding the array.
    let broad_allowed = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(0..64u64));
    let filter_b: Arc<dyn PreFilter> = Arc::new(MaskFilter(broad_allowed));
    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
    let started_tx = std::sync::Mutex::new(Some(started_tx));
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = std::sync::Mutex::new(release_rx);
    docs0.set_live_hull_pause_hook(Some(Arc::new(move || {
        if let Some(tx) = started_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let _ = release_rx.lock().unwrap().recv();
    })));

    let index0_task = index0.clone();
    let prepared0_task = prepared0.clone();
    let params_task = params.clone();
    let pool_task = pool.clone();
    let query_b = tokio::spawn(async move {
        index0_task
            .bm25_search_prepared_after(
                prepared0_task,
                params_task,
                Operator::Or,
                filter_b,
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                Some(pool_task),
            )
            .await
    });

    tokio::time::timeout(std::time::Duration::from_secs(10), started_rx)
        .await
        .expect("Warm Query B did not reach pause hook")
        .expect("started_tx dropped");
    assert_eq!(
        pool.reserved(),
        addr_bytes,
        "Warm Query B must reserve 8N while holding the evictable address column"
    );

    // 3. Evict the cache entry while Query B is actively holding the array.
    cache.clear().await;
    assert_eq!(pool.reserved(), addr_bytes);

    // 4. Cold Query C on `index1` MUST be rejected while Query B holds `8N`!
    let err_c = index1
        .bm25_search_prepared_after(
            prepared1.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
        )
        .await
        .unwrap_err();
    let msg = err_c.to_string().to_lowercase();
    assert!(
        msg.contains("resources exhausted") || msg.contains("memory"),
        "cold Query C must be rejected while warm Query B holds evicted 8N array, got: {err_c}"
    );

    // 5. Release Query B -> reservation drops to 0 -> Query C succeeds.
    release_tx.send(()).unwrap();
    let hits_b = query_b.await.unwrap().unwrap();
    assert_eq!(hits_b.len(), 4);
    assert_eq!(pool.reserved(), 0);
    assert!(docs0.resident_address_projection().is_none());

    let hits_c = index1
        .bm25_search_prepared_after(
            prepared1,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
        )
        .await
        .unwrap();
    assert_eq!(hits_c.len(), 4);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_bm25_search_prepared_after_concurrent_warm_readers_same_pool_no_double_charge() {
    // Gate 2 Step 2B R3 Finding 1: two synchronized warm readers starting
    // concurrently on the SAME `8N` MemoryPool against the same resident
    // address array MUST both succeed with peak total reservation == `8N`
    // (never double-charging `16N` and failing with `Resources exhausted`).
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    const N: usize = 128;
    let addr_bytes = N * std::mem::size_of::<u64>();

    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        lance_core::cache::QuickCacheBackend::with_capacity(1024 * 1024),
    )));
    let store = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from("concurrent_warm_same_pool"),
        cache.clone(),
    ));
    let rows: Vec<(&str, &str, u64)> = (0..N as u64).map(|r| ("alpha", "beta", r)).collect();
    write_pair_partition(&store, 0, &rows).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = Arc::new(InvertedIndex::load(store, None, &cache).await.unwrap());
    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(4)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(index.as_ref()),
            tokens,
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );

    // Warm the cache once and release the initial reservation back to 0.
    let pool = Arc::new(GreedyMemoryPool::new(addr_bytes));
    let warmup = index
        .bm25_search_prepared_after(
            prepared.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
        )
        .await
        .unwrap();
    assert_eq!(warmup.len(), 4);
    assert_eq!(pool.reserved(), 0);

    // Run 16 rounds of two barrier-synchronized concurrent warm readers on the
    // exact `8N` pool: both MUST succeed every round, never exceeding `8N`.
    for _ in 0..16 {
        let start = Arc::new(tokio::sync::Barrier::new(2));
        let mut handles = Vec::with_capacity(2);
        for _ in 0..2 {
            let start = start.clone();
            let index = index.clone();
            let prepared = prepared.clone();
            let params = params.clone();
            let pool = pool.clone();
            handles.push(tokio::spawn(async move {
                start.wait().await;
                index
                    .bm25_search_prepared_after(
                        prepared,
                        params,
                        Operator::Or,
                        Arc::new(NoFilter),
                        Arc::new(NoOpMetricsCollector),
                        None,
                        1.0,
                        None,
                        Some(pool),
                    )
                    .await
            }));
        }
        for handle in handles {
            let hits = handle
                .await
                .unwrap()
                .expect("concurrent warm readers on the same exact 8N pool must not double-charge");
            assert_eq!(hits.len(), 4);
        }
        assert_eq!(pool.reserved(), 0);
    }
}

#[tokio::test]
async fn test_bm25_search_prepared_after_different_pools_enforce_independent_budgets() {
    // Gate 2 Step 2B R3 Finding 2: Query A reserves `8N` on `pool_a`. While A
    // holds the array, Query B on a DIFFERENT `4N` `pool_b` MUST NOT hitchhike
    // on A's reservation — it MUST be rejected by `pool_b`. Meanwhile Query B2
    // on a separate `8N` `pool_b2` succeeds, and after cache eviction + A exit,
    // `pool_a` releases to 0 while `pool_b2` stays charged until B2 drops.
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    const N: usize = 128;
    let addr_bytes = N * std::mem::size_of::<u64>();

    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        lance_core::cache::QuickCacheBackend::with_capacity(1024 * 1024),
    )));
    let store = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from("different_pools_independent"),
        cache.clone(),
    ));
    let rows: Vec<(&str, &str, u64)> = (0..N as u64).map(|r| ("alpha", "beta", r)).collect();
    write_pair_partition(&store, 0, &rows).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = Arc::new(InvertedIndex::load(store, None, &cache).await.unwrap());
    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(4)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(index.as_ref()),
            tokens,
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );

    let broad_allowed = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(0..64u64));
    let filter_a: Arc<dyn PreFilter> = Arc::new(MaskFilter(broad_allowed));

    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
    let started_tx = std::sync::Mutex::new(Some(started_tx));
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = std::sync::Mutex::new(release_rx);
    let docs = index.partitions[0].docs.modern().unwrap();
    docs.set_live_hull_pause_hook(Some(Arc::new(move || {
        if let Some(tx) = started_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let _ = release_rx.lock().unwrap().recv();
    })));

    // 1. Query A loads/reserves `8N` on `pool_a` and pauses.
    let pool_a = Arc::new(GreedyMemoryPool::new(addr_bytes));
    let index_a = index.clone();
    let prepared_a = prepared.clone();
    let params_a = params.clone();
    let pool_a_task = pool_a.clone();
    let query_a = tokio::spawn(async move {
        index_a
            .bm25_search_prepared_after(
                prepared_a,
                params_a,
                Operator::Or,
                filter_a,
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                Some(pool_a_task),
            )
            .await
    });

    tokio::time::timeout(std::time::Duration::from_secs(10), started_rx)
        .await
        .expect("Query A did not reach pause hook")
        .expect("started_tx dropped");
    assert_eq!(pool_a.reserved(), addr_bytes);

    // 2. Query B arrives on a DIFFERENT `4N` `pool_b` while A holds `8N` on `pool_a`.
    //    `pool_b` MUST reject Query B rather than reusing `pool_a`'s reservation!
    let pool_b_4n = Arc::new(GreedyMemoryPool::new(addr_bytes / 2));
    let err_b = index
        .bm25_search_prepared_after(
            prepared.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool_b_4n.clone()),
        )
        .await
        .unwrap_err();
    let msg = err_b.to_string().to_lowercase();
    assert!(
        msg.contains("resources exhausted") || msg.contains("memory"),
        "4N pool_b must reject Query B instead of hitchhiking on pool_a, got: {err_b}"
    );
    assert_eq!(pool_b_4n.reserved(), 0);
    assert_eq!(pool_a.reserved(), addr_bytes);

    // 3. Query B2 on a separate `8N` `pool_b2` acquires its OWN independent `8N`
    //    reservation; after cache eviction and Query A exiting, `pool_a` drops to 0
    //    while `pool_b2` stays charged at `8N` until B2 drops!
    let pool_b2: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(addr_bytes));
    let (proj_b2, res_b2) = docs
        .acquire_resident_address_projection(Some(&pool_b2))
        .unwrap()
        .expect("B2 acquires resident projection on its own 8N pool");
    assert!(res_b2.is_some());
    assert_eq!(pool_b2.reserved(), addr_bytes);
    assert_eq!(pool_a.reserved(), addr_bytes);

    cache.clear().await;
    release_tx.send(()).unwrap();
    let hits_a = query_a.await.unwrap().unwrap();
    assert_eq!(hits_a.len(), 4);
    assert_eq!(
        pool_a.reserved(),
        0,
        "pool_a must release once A finishes; B2 is charged to pool_b2"
    );
    assert_eq!(
        pool_b2.reserved(),
        addr_bytes,
        "pool_b2 must stay charged while B2 holds the evicted array"
    );

    drop((proj_b2, res_b2));
    assert_eq!(pool_b2.reserved(), 0);
}

#[tokio::test]
async fn test_address_projection_reuses_cold_reservation_after_another_pool_warms_it() {
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};

    const N: usize = 128;
    let addr_bytes = N * std::mem::size_of::<u64>();

    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        lance_core::cache::QuickCacheBackend::with_capacity(1024 * 1024),
    )));
    let store = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from("cold_to_warm_no_double_reserve"),
        cache.clone(),
    ));
    let rows: Vec<(&str, &str, u64)> = (0..N as u64).map(|r| ("alpha", "beta", r)).collect();
    write_pair_partition(&store, 0, &rows).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    let docs = index.partitions[0].docs.modern().unwrap();
    let pool_a: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(addr_bytes));
    let pool_b: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(addr_bytes));
    let reserve_projection = |pool: &Arc<dyn MemoryPool>| {
        let reservation = MemoryConsumer::new("FtsSearchAfterAddressProjection").register(pool);
        reservation.try_grow(addr_bytes).unwrap();
        Arc::new(reservation)
    };

    // The first caller sees a cold projection and reserves exactly its bytes.
    assert!(
        docs.acquire_resident_address_projection(Some(&pool_a))
            .unwrap()
            .is_none()
    );
    assert_eq!(docs.address_projection_decode_bytes(), addr_bytes);
    let cold_reservation = reserve_projection(&pool_a);

    // The other pool publishes the address column before the first caller
    // enters the load. Each pool needs its own projection reservation.
    let (warming_projection, warming_reservation) = docs
        .address_projection_with_pool_reservation(
            Some((&pool_b, reserve_projection(&pool_b))),
            None,
        )
        .await
        .unwrap();
    let (resumed_projection, resumed_reservation) = docs
        .address_projection_with_pool_reservation(Some((&pool_a, cold_reservation.clone())), None)
        .await
        .expect("the warm column must reuse the first caller's existing reservation");
    let resumed_reservation = resumed_reservation.unwrap();
    assert!(Arc::ptr_eq(&resumed_reservation, &cold_reservation));
    assert_eq!(resumed_projection.address(DocId::new(42)), Some(42));
    assert_eq!(warming_projection.address(DocId::new(42)), Some(42));

    drop((cold_reservation, resumed_reservation, warming_reservation));
    assert_eq!(pool_a.reserved(), addr_bytes);
    assert_eq!(pool_b.reserved(), addr_bytes);
    drop(resumed_projection);
    assert_eq!(pool_a.reserved(), 0);
    assert_eq!(pool_b.reserved(), addr_bytes);
    drop(warming_projection);
    assert_eq!(pool_b.reserved(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn budgeted_fts_compressed_phrase_retains_position_charge_across_blocked_sibling_read()
-> Result<()> {
    use datafusion_execution::memory_pool::MemoryConsumer;
    use lance_file::version::ConcreteFileVersion;

    let base_os = Storage::memory();
    let write_store = Arc::new(LanceIndexStore::with_format_version(
        Arc::new(base_os.clone()),
        lance_io::storage::Path::from("admitted-zstd-phrase-v22"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    ));

    // Give "alpha" an aperiodic multi-kilobyte position stream and "beta" a tiny
    // stream in a distinct row so FullZip Zstd writes separate compressed position frames.
    let mut lcg = 0x9e37_79b9_7f4a_7c15u64;
    let mut build_doc = |seed_xor: u64| {
        lcg ^= seed_xor;
        let mut words = Vec::with_capacity(64_000);
        for _ in 0..8000 {
            words.push("alpha");
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            let gap = ((lcg >> 60) as usize) + 1;
            words.extend(std::iter::repeat_n("noise", gap));
        }
        words.push("alpha");
        words.push("beta");
        words.join(" ")
    };
    let mut texts = vec![
        build_doc(0x1111),
        "noise only".to_owned(),
        build_doc(0x2222),
    ];
    for i in 0..32 {
        texts.push(format!("filler_{i} extra words"));
    }
    let addrs: Vec<u64> = (0..texts.len() as u64).collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("text", DataType::Utf8, false),
        Field::new(lance_core::ROW_ADDR, DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(texts)) as ArrayRef,
            Arc::new(UInt64Array::from(addrs)) as ArrayRef,
        ],
    )?;
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::once(async move { Ok(batch) }),
    ));
    InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(1),
    )
    .update(stream, write_store.as_ref(), None)
    .await?;

    // Rewrite the single partition's `*_invert.lance` so `_compressed_position` uses
    // FullZip + Zstd, forcing `whole_positions::try_read` to return `None` and
    // exercising the Arrow fallback (`SharedPositionStream` owned copy).
    let built_idx = InvertedIndex::load(write_store.clone(), None, &LanceCache::no_cache()).await?;
    assert_eq!(built_idx.partitions.len(), 1);
    let invert_path = posting_file_path(built_idx.partitions[0].id());
    drop(built_idx);
    let orig_reader = write_store.open_index_file(&invert_path).await?;
    let file_meta = orig_reader.schema().metadata.clone();
    let full_batch = orig_reader
        .read_range(0..orig_reader.num_rows(), None)
        .await?;
    let fields = full_batch
        .schema()
        .fields()
        .iter()
        .map(|field| {
            if field.name() == COMPRESSED_POSITION_COL {
                let mut meta = field.metadata().clone();
                meta.insert(
                    lance_encoding::constants::STRUCTURAL_ENCODING_META_KEY.into(),
                    lance_encoding::constants::STRUCTURAL_ENCODING_FULLZIP.into(),
                );
                meta.insert(
                    lance_encoding::constants::COMPRESSION_META_KEY.into(),
                    "zstd".into(),
                );
                Arc::new(field.as_ref().clone().with_metadata(meta))
            } else {
                field.clone()
            }
        })
        .collect::<Vec<_>>();
    let rewritten_schema = Arc::new(Schema::new_with_metadata(
        fields,
        full_batch.schema().metadata().clone(),
    ));
    let rewritten_batch =
        RecordBatch::try_new(rewritten_schema.clone(), full_batch.columns().to_vec())?;
    drop(orig_reader);
    let mut writer = write_store
        .new_index_file(&invert_path, rewritten_schema)
        .await?;
    writer.write_record_batch(rewritten_batch).await?;
    writer.finish_with_metadata(file_meta).await?;

    // Inspect the rewritten partition to locate "alpha" and "beta" token IDs and
    // verify `whole_positions::try_read` returns `None` on Zstd FullZip.
    let cache = LanceCache::no_cache();
    let inspect_idx = InvertedIndex::load(write_store.clone(), None, &cache).await?;
    let part = &inspect_idx.partitions[0];
    let alpha_id = part.tokens.get("alpha").unwrap();
    let beta_id = part.tokens.get("beta").unwrap();
    assert_ne!(alpha_id, beta_id);
    let PositionsLayout::SharedStream(pos_codec) = part.inverted_list.positions_layout else {
        panic!("expected SharedStream positions layout");
    };
    let raw_reader = part.inverted_list.reader.get().await?;
    assert!(
        whole_positions::try_read(raw_reader.as_ref(), alpha_id, pos_codec)
            .await?
            .is_none(),
        "Zstd FullZip positions must take the Arrow fallback path"
    );
    let alpha_row = raw_reader
        .read_range(
            alpha_id as usize..alpha_id as usize + 1,
            Some(&[COMPRESSED_POSITION_COL, POSITION_BLOCK_OFFSET_COL]),
        )
        .await?;
    let alpha_offsets = alpha_row[POSITION_BLOCK_OFFSET_COL]
        .as_list::<i32>()
        .value(0);
    let alpha_offsets_slice = alpha_offsets.as_primitive::<UInt32Type>().values();
    let alpha_payload_len = alpha_row[COMPRESSED_POSITION_COL]
        .as_binary::<i64>()
        .value_length(0) as usize;
    let alpha_owned_bytes = 2 * std::mem::size_of::<usize>()
        + std::mem::size_of::<(bytes::Bytes, Arc<dyn IndexReader>)>()
        + std::mem::size_of_val(alpha_offsets_slice.as_ref())
        + alpha_payload_len;
    assert!(
        alpha_owned_bytes > 8192,
        "expected >8 KiB compressed position stream for alpha, got {alpha_owned_bytes}"
    );
    drop((alpha_offsets, alpha_row, raw_reader));
    drop(inspect_idx);

    let mut admitted_allocs = crate::scalar::inverted::search_memory::PostingAllocations::default();
    SharedPositionStream::new_admitted(
        pos_codec,
        Arc::from([0_u32].as_slice()),
        bytes::Bytes::from_static(b"x"),
    )
    .add_allocations(&mut admitted_allocs, None);
    assert_eq!(
        admitted_allocs.bytes(),
        0,
        "admitted SharedPositionStream must retain its own charge instead of double-charging pin_postings"
    );

    let (alpha_at_pos_tx, alpha_at_pos_rx) = tokio::sync::oneshot::channel::<()>();
    let alpha_at_pos_tx = Arc::new(std::sync::Mutex::new(Some(alpha_at_pos_tx)));
    let (beta_at_pos_tx, beta_at_pos_rx) = tokio::sync::oneshot::channel::<()>();
    let beta_at_pos_tx = Arc::new(std::sync::Mutex::new(Some(beta_at_pos_tx)));
    let (alpha_proceed_tx, alpha_proceed_rx) = tokio::sync::oneshot::channel::<()>();
    let alpha_proceed_rx = Arc::new(tokio::sync::Mutex::new(Some(alpha_proceed_rx)));
    let (beta_proceed_tx, beta_proceed_rx) = tokio::sync::oneshot::channel::<()>();
    let beta_proceed_rx = Arc::new(tokio::sync::Mutex::new(Some(beta_proceed_rx)));
    let (alpha_done_tx, alpha_done_rx) = tokio::sync::oneshot::channel::<()>();
    let alpha_done_tx = Arc::new(std::sync::Mutex::new(Some(alpha_done_tx)));

    let pool_limit: usize = 8 << 20;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(pool_limit));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let store = Arc::new(
        LanceIndexStore::with_format_version(
            Arc::new(base_os),
            lance_io::storage::Path::from("admitted-zstd-phrase-v22"),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        )
        .with_payload_read_budget(memory.clone()),
    );
    let admitted = InvertedIndex::load(store, None, &cache).await?;
    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(10))
            .with_phrase_slop(Some(0)),
    );
    let tokens = Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text);
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&admitted),
            tokens,
            params.as_ref(),
            Operator::And,
            None,
            None,
        )
        .await?,
    );
    // Settle one-time `OnceLock` / `OnceCell` partition metadata on `admitted`;
    // postings and positions are uncached (`LanceCache::no_cache()`) and drop cleanly.
    let warmup_page = admitted
        .bm25_search_prepared_after_with_memory(
            prepared.clone(),
            params.clone(),
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
            Some(memory.clone()),
        )
        .await?;
    let mut warmup_rows: Vec<u64> = warmup_page.rows.iter().map(|(r, _)| *r).collect();
    warmup_rows.sort_unstable();
    assert_eq!(warmup_rows, [0, 2]);
    drop(warmup_page);

    let a_at_tx = alpha_at_pos_tx.clone();
    let b_at_tx = beta_at_pos_tx.clone();
    let a_go_rx = alpha_proceed_rx.clone();
    let b_go_rx = beta_proceed_rx.clone();
    let before_hook: crate::scalar::inverted::index::posting_reader::PositionReadTestHook =
        Arc::new(move |tok| {
            let a_at_tx = a_at_tx.clone();
            let b_at_tx = b_at_tx.clone();
            let a_go_rx = a_go_rx.clone();
            let b_go_rx = b_go_rx.clone();
            Box::pin(async move {
                if tok == alpha_id {
                    if let Some(tx) = a_at_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = a_go_rx.lock().await.take() {
                        let _ = rx.await;
                    }
                } else if tok == beta_id {
                    if let Some(tx) = b_at_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = b_go_rx.lock().await.take() {
                        let _ = rx.await;
                    }
                }
            })
        });
    let ad_tx = alpha_done_tx.clone();
    let after_hook: crate::scalar::inverted::index::posting_reader::PositionReadTestHook =
        Arc::new(move |tok| {
            let ad_tx = ad_tx.clone();
            Box::pin(async move {
                if tok == alpha_id
                    && let Some(tx) = ad_tx.lock().unwrap().take()
                {
                    let _ = tx.send(());
                }
            })
        });
    admitted.partitions[0]
        .inverted_list
        .set_position_read_hooks(Some(before_hook), Some(after_hook));

    let idx_task = admitted.clone();
    let prep_task = prepared.clone();
    let params_arc = params.clone();
    let pool_task = pool.clone();
    let mem_task = memory.clone();
    let search_handle = tokio::spawn(async move {
        idx_task
            .bm25_search_prepared_after_with_memory(
                prep_task,
                params_arc,
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                Some(pool_task),
                Some(mem_task),
            )
            .await
    });

    // Park both sibling tokens after their posting lists are loaded, before either
    // enters `read_positions`.
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        alpha_at_pos_rx.await.unwrap();
        beta_at_pos_rx.await.unwrap();
    })
    .await
    .expect("both tokens must reach read_positions entry");
    let pre_positions_reserved = pool.reserved();

    // Let `alpha` complete `read_positions` (copying positions + dropping `batch`)
    // while `beta` stays parked before `read_positions` and before `pin_postings`.
    alpha_proceed_tx.send(()).unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(10), alpha_done_rx)
        .await
        .expect("alpha did not finish read_positions")
        .expect("alpha_done_tx dropped");

    let during_block = pool.reserved();
    assert_eq!(
        during_block,
        pre_positions_reserved + alpha_owned_bytes,
        "alpha's copied position stream ({alpha_owned_bytes} B) must stay reserved and temporary Arrow batch must already be dropped while sibling is parked before pin_postings"
    );
    let thief = MemoryConsumer::new("competing_sibling").register(&pool);
    assert!(
        thief.try_grow(pool_limit - during_block + 1).is_err(),
        "another consumer must not be able to steal alpha's position stream capacity"
    );
    thief
        .try_grow(pool_limit - during_block)
        .expect("exact remaining pool capacity should still be available");
    drop(thief);

    beta_proceed_tx.send(()).unwrap();
    let page = search_handle.await.unwrap()?;
    let mut page_rows: Vec<u64> = page.rows.iter().map(|(r, _)| *r).collect();
    page_rows.sort_unstable();
    assert_eq!(page_rows, [0, 2]);
    admitted.partitions[0]
        .inverted_list
        .set_position_read_hooks(None, None);
    drop((page, prepared, admitted, memory));
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn budgeted_fts_prepared_query_enforces_identity_across_ordinary_and_cross_query_replay()
-> Result<()> {
    use lance_file::version::ConcreteFileVersion;

    let os = Arc::new(Storage::memory());
    let base_store = LanceIndexStore::with_format_version(
        os,
        lance_io::storage::Path::from("admitted-prepared-identity-v22"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    );
    let batch = arrow_array::record_batch!(
        ("text", Utf8, ["alpha beta", "alpha", "beta alpha"]),
        (lance_core::ROW_ADDR, UInt64, [0, 1, 2])
    )?;
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        stream::once({
            let b = batch.clone();
            async move { Ok(b) }
        }),
    ));
    InvertedIndexBuilder::new(InvertedIndexParams::default().with_position(true))
        .update(stream, &base_store, None)
        .await?;

    let cache = LanceCache::no_cache();
    let ordinary = InvertedIndex::load(Arc::new(base_store.clone()), None, &cache).await?;

    let pool_a: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
    let memory_a = FtsSearchMemory::for_pool(&pool_a).unwrap();
    let admitted_a = InvertedIndex::load(
        Arc::new(
            base_store
                .clone()
                .with_payload_read_budget(memory_a.clone()),
        ),
        None,
        &cache,
    )
    .await?;

    // Query B on the SAME pool_a (different FtsSearchMemory instance!) and Query C on pool_c.
    let memory_b = FtsSearchMemory::for_pool(&pool_a).unwrap();
    let admitted_b = InvertedIndex::load(
        Arc::new(
            base_store
                .clone()
                .with_payload_read_budget(memory_b.clone()),
        ),
        None,
        &cache,
    )
    .await?;
    let pool_c: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
    let memory_c = FtsSearchMemory::for_pool(&pool_c).unwrap();
    let admitted_c = InvertedIndex::load(
        Arc::new(base_store.with_payload_read_budget(memory_c.clone())),
        None,
        &cache,
    )
    .await?;

    let params = Arc::new(FtsSearchParams::new().with_limit(Some(4)));
    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);

    let ordinary_prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&ordinary),
            tokens.clone(),
            &params,
            Operator::Or,
            None,
            None,
        )
        .await?,
    );
    let prepared_a = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&admitted_a),
            tokens.clone(),
            &params,
            Operator::Or,
            None,
            None,
        )
        .await?,
    );
    let before_injected = pool_a.reserved();
    let prepared_a_injected = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&admitted_a),
            tokens.clone(),
            &params,
            Operator::Or,
            None,
            Some(ordinary_prepared.scorer().clone()),
        )
        .await?,
    );
    assert!(
        pool_a.reserved() > before_injected,
        "injected scorer preparation must reserve vocabulary/scorer bytes under Query A's budget"
    );

    // 1. Both normal and injected admitted PreparedBm25Query must be rejected on an ordinary reader
    //    across document, ranked, window, and flat entry points.
    for cand in [&prepared_a, &prepared_a_injected] {
        assert!(matches!(
            ordinary
                .bm25_search_prepared(
                    cand.clone(),
                    params.clone(),
                    Operator::Or,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                )
                .await
                .unwrap_err(),
            lance_core::Error::InvalidInput { .. }
        ));
        assert!(matches!(
            ordinary
                .bm25_search_prepared_with_locations(
                    cand.clone(),
                    params.clone(),
                    Operator::Or,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    Some(memory_a.clone()),
                )
                .await
                .unwrap_err(),
            lance_core::Error::InvalidInput { .. }
        ));
        assert!(matches!(
            ordinary
                .bm25_search_prepared_after_with_memory(
                    cand.clone(),
                    params.clone(),
                    Operator::Or,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    None,
                    1.0,
                    None,
                    Some(pool_a.clone()),
                    Some(memory_a.clone()),
                )
                .await
                .unwrap_err(),
            lance_core::Error::InvalidInput { .. }
        ));
        assert!(matches!(
            ordinary
                .bm25_score_window_admitted(
                    cand,
                    &FtsSearchParams::new(),
                    Operator::Or,
                    1.0,
                    0..3,
                    &RowAddrMask::all_rows(),
                    Arc::new(NoOpMetricsCollector),
                    pool_a.clone(),
                    memory_a.clone(),
                )
                .await
                .unwrap_err(),
            lance_core::Error::InvalidInput { .. }
        ));
        let flat_input = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::once({
                let b = batch.clone();
                async move { Ok(b) }
            }),
        ));
        assert!(
            flat_bm25_search_stream_with_fuzzy_and_scorer(
                flat_input,
                "text".to_owned(),
                "alpha".to_owned(),
                ordinary.tokenizer(),
                ordinary.tokenizer(),
                &[],
                None,
                FlatBm25SearchOptions {
                    target_batch_size: 16,
                    elapsed_compute: None,
                    document_granularity: DocumentGranularity::Row,
                    operator: Operator::Or,
                    boost: 1.0,
                    phrase_slop: None,
                },
                FlatBm25FuzzyOptions {
                    prepared_query: Some(cand.clone()),
                    ..Default::default()
                },
            )
            .await
            .is_err()
        );
        let root_match: crate::scalar::inverted::query::FtsQuery =
            crate::scalar::inverted::query::MatchQuery::new("alpha".to_owned()).into();
        // Unfolded `compound_search_with_scorer_plan` / `compound_search_prepared_match` replay.
        assert!(matches!(
            crate::scalar::inverted::compound::compound_search_with_scorer_plan(
                std::slice::from_ref(&ordinary),
                &root_match,
                params.as_ref(),
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                None,
                Some(std::slice::from_ref(cand)),
                None,
            )
            .await
            .unwrap_err(),
            lance_core::Error::InvalidInput { .. }
        ));
        assert!(matches!(
            crate::scalar::inverted::compound_search_prepared_match(
                std::slice::from_ref(&ordinary),
                &root_match,
                &params.as_ref().clone().with_phrase_slop(Some(0)),
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                cand.clone(),
            )
            .await
            .unwrap_err(),
            lance_core::Error::InvalidInput { .. }
        ));
        assert!(matches!(
            crate::scalar::inverted::compound_search_prepared_match(
                std::slice::from_ref(&admitted_b),
                &root_match,
                params.as_ref(),
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                cand.clone(),
            )
            .await
            .unwrap_err(),
            lance_core::Error::Backpressure { .. }
        ));
        // Folded Boolean (`BooleanQuery` of foldable Match leaves) replay.
        let folded_bool = crate::scalar::inverted::query::FtsQuery::Boolean(
            crate::scalar::inverted::query::BooleanQuery::new(vec![
                (
                    crate::scalar::inverted::query::Occur::Should,
                    crate::scalar::inverted::query::MatchQuery::new("alpha".to_owned()).into(),
                ),
                (
                    crate::scalar::inverted::query::Occur::Should,
                    crate::scalar::inverted::query::MatchQuery::new("beta".to_owned()).into(),
                ),
            ]),
        );
        assert!(matches!(
            crate::scalar::inverted::compound_search_prepared_leaves(
                std::slice::from_ref(&ordinary),
                &folded_bool,
                params.as_ref(),
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                &[cand.clone(), ordinary_prepared.clone()],
            )
            .await
            .unwrap_err(),
            lance_core::Error::InvalidInput { .. }
        ));
        assert!(matches!(
            crate::scalar::inverted::cross_column_compound_search_prepared_leaves(
                &[
                    ("title".to_owned(), vec![ordinary.clone()]),
                    ("body".to_owned(), vec![ordinary.clone()]),
                ],
                &folded_bool,
                params.as_ref(),
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                &[cand.clone(), ordinary_prepared.clone()],
            )
            .await
            .unwrap_err(),
            lance_core::Error::InvalidInput { .. }
        ));
    }

    // 2. Cross-query reuse (Query B on the same pool_a, or Query C on pool_c) must be rejected
    //    across document, ranked, and window entry points.
    for cand in [&prepared_a, &prepared_a_injected] {
        for (other_idx, other_pool, other_mem) in [
            (&admitted_b, &pool_a, &memory_b),
            (&admitted_c, &pool_c, &memory_c),
        ] {
            assert!(matches!(
                other_idx
                    .bm25_search_prepared_documents_with_memory(
                        cand.clone(),
                        params.clone(),
                        Operator::Or,
                        Arc::new(NoFilter),
                        Arc::new(NoOpMetricsCollector),
                        None,
                        Some(other_mem.clone()),
                    )
                    .await
                    .unwrap_err(),
                lance_core::Error::InvalidInput { .. }
            ));
            assert!(matches!(
                other_idx
                    .bm25_search_prepared_after_with_memory(
                        cand.clone(),
                        params.clone(),
                        Operator::Or,
                        Arc::new(NoFilter),
                        Arc::new(NoOpMetricsCollector),
                        None,
                        1.0,
                        None,
                        Some(other_pool.clone()),
                        Some(other_mem.clone()),
                    )
                    .await
                    .unwrap_err(),
                lance_core::Error::InvalidInput { .. }
            ));
            assert!(matches!(
                other_idx
                    .bm25_score_window_admitted(
                        cand,
                        &FtsSearchParams::new(),
                        Operator::Or,
                        1.0,
                        0..3,
                        &RowAddrMask::all_rows(),
                        Arc::new(NoOpMetricsCollector),
                        other_pool.clone(),
                        other_mem.clone(),
                    )
                    .await
                    .unwrap_err(),
                lance_core::Error::InvalidInput { .. }
            ));
        }
    }

    // 3. Replaying an ordinary/unadmitted PreparedBm25Query on an admitted reader must be rejected.
    assert!(matches!(
        admitted_a
            .bm25_search_prepared_documents_with_memory(
                ordinary_prepared.clone(),
                params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                Some(memory_a.clone()),
            )
            .await
            .unwrap_err(),
        lance_core::Error::InvalidInput { .. }
    ));
    assert!(matches!(
        admitted_a
            .bm25_search_prepared_after_with_memory(
                ordinary_prepared.clone(),
                params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                Some(pool_a.clone()),
                Some(memory_a.clone()),
            )
            .await
            .unwrap_err(),
        lance_core::Error::InvalidInput { .. }
    ));
    assert!(matches!(
        admitted_a
            .bm25_score_window_admitted(
                &ordinary_prepared,
                &FtsSearchParams::new(),
                Operator::Or,
                1.0,
                0..3,
                &RowAddrMask::all_rows(),
                Arc::new(NoOpMetricsCollector),
                pool_a.clone(),
                memory_a.clone(),
            )
            .await
            .unwrap_err(),
        lance_core::Error::InvalidInput { .. }
    ));

    // 4. Matching Query A reader + memory + pool succeeds on document, window, and ranked paths.
    for cand in [&prepared_a, &prepared_a_injected] {
        let docs = admitted_a
            .bm25_search_prepared_documents_with_memory(
                cand.clone(),
                params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                Some(memory_a.clone()),
            )
            .await?;
        assert_eq!(docs.rows.len(), 3);
        let win = admitted_a
            .bm25_score_window_admitted(
                cand,
                &FtsSearchParams::new(),
                Operator::Or,
                1.0,
                0..3,
                &RowAddrMask::all_rows(),
                Arc::new(NoOpMetricsCollector),
                pool_a.clone(),
                memory_a.clone(),
            )
            .await?;
        assert_eq!(win.rows.len(), 3);
        let ranked = admitted_a
            .bm25_search_prepared_after_with_memory(
                cand.clone(),
                params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                Some(pool_a.clone()),
                Some(memory_a.clone()),
            )
            .await?;
        assert_eq!(ranked.rows.len(), 3);
    }

    drop((
        prepared_a,
        prepared_a_injected,
        admitted_a,
        admitted_b,
        admitted_c,
        memory_a,
        memory_b,
        memory_c,
    ));
    assert_eq!(pool_a.reserved(), 0);
    assert_eq!(pool_c.reserved(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn budgeted_fts_document_search_skips_selective_or_lookup_and_retains_prepared_lease_on_cancel()
-> Result<()> {
    use lance_file::version::ConcreteFileVersion;
    use lance_index_core::metrics::MetricsCollector;

    struct PauseInCpuScoringMetrics {
        entered_tx: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        proceed_rx: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        dropped_tx: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    }

    impl MetricsCollector for PauseInCpuScoringMetrics {
        fn record_parts_loaded(&self, _num_parts: usize) {}
        fn record_index_loads(&self, _num_indexes: usize) {}
        fn record_comparisons(&self, _num_comparisons: usize) {
            if let Some(tx) = self.entered_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.proceed_rx.lock().unwrap().take() {
                let _ = rx.recv();
            }
        }
    }

    impl Drop for PauseInCpuScoringMetrics {
        fn drop(&mut self) {
            if let Some(tx) = self.dropped_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
        }
    }

    const N: usize = 128;
    let os = Arc::new(Storage::memory());
    let base_store = LanceIndexStore::with_format_version(
        os,
        lance_io::storage::Path::from("admitted-doc-search-selective-cancel-v22"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    );
    let addrs: Vec<u64> = (0..N as u64).rev().collect();
    let texts: Vec<String> = addrs
        .iter()
        .map(|&addr| {
            if addr == 17 {
                "alpha beta".to_owned()
            } else {
                "alpha other".to_owned()
            }
        })
        .collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("text", DataType::Utf8, false),
        Field::new(lance_core::ROW_ADDR, DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(texts)) as ArrayRef,
            Arc::new(UInt64Array::from(addrs)) as ArrayRef,
        ],
    )?;
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::once(async move { Ok(batch) }),
    ));
    InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(1),
    )
    .update(stream, &base_store, None)
    .await?;

    let cache = LanceCache::no_cache();
    let ordinary = InvertedIndex::load(Arc::new(base_store.clone()), None, &cache).await?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let admitted = InvertedIndex::load(
        Arc::new(base_store.with_payload_read_budget(memory.clone())),
        None,
        &cache,
    )
    .await?;
    let open_reserved = pool.reserved();

    let params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let tokens = Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text);
    let filter: Arc<dyn PreFilter> = Arc::new(MaskFilter(RowAddrMask::from_allowed(
        RowAddrTreeMap::from_iter([5_u64, 17, 64, 100]),
    )));

    // Unprepared document search on an admitted reader must be rejected.
    assert!(matches!(
        admitted
            .bm25_search_documents_with_memory(
                Arc::new(tokens.clone()),
                params.clone(),
                Operator::Or,
                filter.clone(),
                Arc::new(NoOpMetricsCollector),
                None,
                None,
                Some(memory.clone()),
            )
            .await
            .unwrap_err(),
        lance_core::Error::Backpressure { .. }
    ));

    // 1. Selective OR on unordered addresses builds the reverse lookup on ordinary readers,
    //    but skips unaccounted reverse-lookup materialization on admitted readers while
    //    returning identical scored rows.
    let ordinary_prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&ordinary),
            tokens.clone(),
            &params,
            Operator::Or,
            None,
            None,
        )
        .await?,
    );
    let ordinary_docs = ordinary
        .bm25_search_prepared_documents(
            ordinary_prepared,
            params.clone(),
            Operator::Or,
            filter.clone(),
            Arc::new(NoOpMetricsCollector),
        )
        .await?;
    assert!(
        ordinary.partitions[0]
            .docs
            .prewarm_status()
            .reverse_lookup_ready
    );

    let admitted_prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&admitted),
            tokens.clone(),
            &params,
            Operator::Or,
            None,
            None,
        )
        .await?,
    );
    let admitted_docs = admitted
        .bm25_search_prepared_documents_with_memory(
            admitted_prepared,
            params.clone(),
            Operator::Or,
            filter,
            Arc::new(NoOpMetricsCollector),
            None,
            Some(memory.clone()),
        )
        .await?;
    assert!(
        !admitted.partitions[0]
            .docs
            .prewarm_status()
            .reverse_lookup_ready,
        "admitted selective OR document search must not build an unaccounted reverse lookup"
    );
    assert_eq!(admitted_docs.rows, ordinary_docs);
    drop(admitted_docs);
    let settled_reserved = pool.reserved();
    assert!(settled_reserved >= open_reserved);

    // 2. Cancelling `bm25_search_prepared_documents_with_memory` while CPU scoring is active
    //    must retain `PreparedBm25Query` admission leases until the CPU closure finishes.
    let cancel_prepared = crate::scalar::inverted::prepare_bm25_query_with_operator(
        std::slice::from_ref(&admitted),
        tokens,
        &params,
        Operator::Or,
        None,
        None,
    )
    .await?;
    let extra_lease = memory.reservation();
    extra_lease.try_grow(64 * 1024).unwrap();
    let cancel_prepared = Arc::new(cancel_prepared.with_input_reservation(extra_lease));
    let reserved_with_prepared = pool.reserved();
    assert!(reserved_with_prepared >= settled_reserved + 64 * 1024);

    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
    let (proceed_tx, proceed_rx) = std::sync::mpsc::channel();
    let (dropped_tx, dropped_rx) = tokio::sync::oneshot::channel();
    let pause_metrics: Arc<dyn MetricsCollector> = Arc::new(PauseInCpuScoringMetrics {
        entered_tx: std::sync::Mutex::new(Some(entered_tx)),
        proceed_rx: std::sync::Mutex::new(Some(proceed_rx)),
        dropped_tx: std::sync::Mutex::new(Some(dropped_tx)),
    });
    let idx_task = admitted.clone();
    let prep_task = cancel_prepared;
    let mem_task = memory.clone();
    let handle = tokio::spawn(async move {
        idx_task
            .bm25_search_prepared_documents_with_memory(
                prep_task,
                params,
                Operator::Or,
                Arc::new(NoFilter),
                pause_metrics,
                None,
                Some(mem_task),
            )
            .await
    });

    tokio::time::timeout(std::time::Duration::from_secs(10), entered_rx)
        .await
        .expect("CPU scoring did not enter record_comparisons")
        .unwrap();
    handle.abort();
    let _ = handle.await;
    assert!(
        pool.reserved() >= reserved_with_prepared,
        "cancelling document search must keep prepared query reservations ({reserved_with_prepared} B) live while CPU scoring is still running; got {} B",
        pool.reserved()
    );

    proceed_tx.send(()).unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(10), dropped_rx)
        .await
        .expect("CPU scoring closure did not finish after unblock")
        .unwrap();
    for _ in 0..50 {
        if pool.reserved() == settled_reserved {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(pool.reserved(), settled_reserved);

    drop((admitted, memory));
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn test_bm25_search_prepared_after_cursor_pruning_multi_partition_parity_and_skip()
-> Result<()> {
    // End-to-end verification of Layer 1 (Exclusive floor on monotonic projections)
    // and Layer 2 (suffix-first Phase A/B seek + cross-partition hull ordering &
    // cursor-tie saturation skipping) across 3 partitions with multi-tier scores,
    // large equal-score BM25 plateaus, phrase queries, positive boosts, selective
    // masks, and tight memory pool accounting.
    use crate::metrics::MetricsCollector;
    use crate::scalar::inverted::query::{FtsSearchAfter, normalize_fts_score};
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingMetrics(AtomicUsize);
    impl MetricsCollector for CountingMetrics {
        fn record_parts_loaded(&self, _num_parts: usize) {}
        fn record_index_loads(&self, _num_indexes: usize) {}
        fn record_comparisons(&self, comparisons: usize) {
            self.0.fetch_add(comparisons, Ordering::Relaxed);
        }
    }

    const PART_SIZE: u64 = 512;
    const NUM_PARTS: u64 = 3;
    const TOTAL_DOCS: u64 = PART_SIZE * NUM_PARTS;

    let storage = Arc::new(Storage::memory());
    let directory = lance_io::storage::Path::from("wand_cursor_pruning_multi_part");
    let cache = Arc::new(LanceCache::with_capacity(64 << 20));
    let store = Arc::new(LanceIndexStore::new(storage, directory, cache.clone()));

    // Build 3 monotonic partitions with non-overlapping `_rowaddr` hulls and
    // deliberate equal-score plateaus + lower-score prefix and suffix rows so
    // Phase A saturation, Phase A -> Phase B spillover, bounded `<= limit`
    // two-phase merge, and cross-partition skipping are all exercised.
    let mut part_ids = Vec::new();
    for p in 0..NUM_PARTS {
        let base = p * PART_SIZE;
        let rows: Vec<(&str, &str, u64)> = (0..PART_SIZE)
            .map(|offset| {
                let addr = base + offset;
                // First 24 rows and last 24 rows of each partition have lower
                // score (only "alpha"); middle rows have both "alpha" and
                // "beta" (identical BM25 score plateau).
                if !(24..PART_SIZE - 24).contains(&offset) {
                    ("alpha", "gamma", addr)
                } else {
                    ("alpha", "beta", addr)
                }
            })
            .collect();
        write_pair_partition_with_position(&store, p, &rows, true).await;
        part_ids.push(p);
    }
    write_test_metadata(
        &store,
        part_ids,
        InvertedIndexParams::default().with_position(true),
    )
    .await;

    let index = InvertedIndex::load(store, None, cache.as_ref()).await?;

    // Test OR, AND, Phrase (slop=0), and boosted OR across full pagination
    // with real `FtsSearchMemory` accounting (verifying reservation drainage
    // after dropping results on every single page).
    let cases = [
        ("or_unboosted", Operator::Or, None, 1.0_f32, 17usize),
        ("and_unboosted", Operator::And, None, 1.0_f32, 19usize),
        ("phrase_slop0", Operator::And, Some(0), 1.0_f32, 13usize),
        ("or_boosted", Operator::Or, None, 2.35_f32, 23usize),
    ];
    for (label, operator, phrase_slop, boost, page_size) in cases {
        let tokens = Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text);
        let oracle_params = Arc::new(
            FtsSearchParams::new()
                .with_limit(Some(TOTAL_DOCS as usize))
                .with_phrase_slop(phrase_slop),
        );
        let prepared = Arc::new(
            crate::scalar::inverted::prepare_bm25_query_with_operator(
                std::slice::from_ref(&index),
                tokens,
                &oracle_params,
                operator,
                None,
                None,
            )
            .await?,
        );
        let mut oracle = index
            .bm25_search_prepared_after(
                prepared.clone(),
                oracle_params,
                operator,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                boost,
                None,
                None,
            )
            .await?;
        oracle.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        assert!(!oracle.is_empty(), "oracle must be non-empty ({label})");

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));
        let page_params = Arc::new(
            FtsSearchParams::new()
                .with_limit(Some(page_size))
                .with_phrase_slop(phrase_slop),
        );
        let mut after: Option<FtsSearchAfter> = None;
        let mut collected: Vec<(u64, f32)> = Vec::new();
        loop {
            let search_memory = FtsSearchMemory::for_pool(&pool);
            let page = index
                .bm25_search_prepared_after_with_memory(
                    prepared.clone(),
                    page_params.clone(),
                    operator,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    after,
                    boost,
                    None,
                    Some(pool.clone()),
                    search_memory,
                )
                .await?;
            let page_rows = page.rows.clone();
            let page_len = page_rows.len();
            if page_len > 0 {
                assert!(
                    pool.reserved() > 0,
                    "live FtsSearchResults must hold memory reservation ({label})"
                );
            }
            drop(page);
            assert_eq!(
                pool.reserved(),
                0,
                "memory pool must drain to 0 after dropping results ({label})"
            );
            if page_rows.is_empty() {
                break;
            }
            assert!(page_len <= page_size);
            collected.extend_from_slice(&page_rows);
            if page_len < page_size {
                break;
            }
            let &(last_addr, last_score) = page_rows.last().unwrap();
            after = Some(FtsSearchAfter::new(
                normalize_fts_score(last_score),
                last_addr,
            ));
        }
        assert_eq!(
            collected, oracle,
            "exhaustive paginated results must match oracle bit-for-bit ({label})"
        );
    }

    // Verify deterministic >= 80% comparison drop on a deep plateau continuation
    // cursor inside Partition 1 (Wave 0 scores straddling Partition 1 alone,
    // saturates `cursor_tie_kth_row_addr`, and Wave 1 skips Partition 0 and
    // Partition 2 before I/O or scoring).
    let tokens = Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text);
    let deep_params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            tokens,
            &deep_params,
            Operator::Or,
            None,
            None,
        )
        .await?,
    );
    // Warm the index so cached ordered hulls are resident (matching steady-state PE serving).
    let first_page = index
        .bm25_search_prepared_after(
            prepared.clone(),
            deep_params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            None,
        )
        .await?;
    let plateau_score = first_page[0].1;
    let deep_cursor = Some(FtsSearchAfter::new(plateau_score, PART_SIZE + 250));
    let counting = Arc::new(CountingMetrics(AtomicUsize::new(0)));
    let deep_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));
    let deep_page = index
        .bm25_search_prepared_after_with_memory(
            prepared.clone(),
            deep_params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            counting.clone(),
            deep_cursor,
            1.0,
            None,
            Some(deep_pool.clone()),
            FtsSearchMemory::for_pool(&deep_pool),
        )
        .await?;
    assert_eq!(deep_page.rows.len(), 10);
    assert_eq!(
        deep_page.rows.iter().map(|(a, _)| *a).collect::<Vec<_>>(),
        (PART_SIZE + 251..=PART_SIZE + 260).collect::<Vec<_>>()
    );
    drop(deep_page);
    assert_eq!(deep_pool.reserved(), 0);
    let comparisons = counting.0.load(Ordering::Relaxed);
    assert!(
        comparisons <= 64,
        "expected deterministic >95% comparison drop on deep plateau cursor (got {comparisons} of {TOTAL_DOCS})"
    );

    Ok(())
}

#[tokio::test]
async fn test_bm25_search_prepared_after_isolated_phase_a_to_b_spillover_and_budget_refusal()
-> lance_core::Result<()> {
    // Isolated single-partition test proving:
    // 1. When Phase A suffix returns fewer than `limit` plateau rows, Phase B
    //    prefix supplies the exact lower-tier prefix winners (with no second
    //    partition higher-tier rows able to conceal a broken Phase B merge).
    // 2. A tight memory budget strictly above Phase A's peak but below Phase B /
    //    spillover peak allows Phase A to run (`comparisons > 0`), rejects the
    //    spillover reservation with `DataFusionError::ResourcesExhausted`, and
    //    drains all memory pool reservations back to 0.
    use crate::scalar::inverted::query::FtsSearchAfter;
    use datafusion_common::DataFusionError;
    use datafusion_execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool, MemoryReservation,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct PeakTrackingPool {
        inner: GreedyMemoryPool,
        peak: AtomicUsize,
    }
    impl PeakTrackingPool {
        fn new(limit: usize) -> Self {
            Self {
                inner: GreedyMemoryPool::new(limit),
                peak: AtomicUsize::new(0),
            }
        }
        fn record_peak(&self) {
            self.peak.fetch_max(self.inner.reserved(), Ordering::SeqCst);
        }
        fn peak(&self) -> usize {
            self.peak.load(Ordering::SeqCst)
        }
    }
    impl std::fmt::Display for PeakTrackingPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            std::fmt::Display::fmt(&self.inner, f)
        }
    }
    impl MemoryPool for PeakTrackingPool {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            self.inner.grow(reservation, additional);
            self.record_peak();
        }
        fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
            self.inner.shrink(reservation, shrink);
        }
        fn try_grow(
            &self,
            reservation: &MemoryReservation,
            additional: usize,
        ) -> datafusion_common::Result<()> {
            let res = self.inner.try_grow(reservation, additional);
            if res.is_ok() {
                self.record_peak();
            }
            res
        }
        fn reserved(&self) -> usize {
            self.inner.reserved()
        }
        fn memory_limit(&self) -> datafusion_execution::memory_pool::MemoryLimit {
            self.inner.memory_limit()
        }
        fn register(&self, consumer: &MemoryConsumer) {
            self.inner.register(consumer);
        }
        fn unregister(&self, consumer: &MemoryConsumer) {
            self.inner.unregister(consumer);
        }
    }

    struct CountingMetrics(AtomicUsize);
    impl MetricsCollector for CountingMetrics {
        fn record_comparisons(&self, comparisons: usize) {
            self.0.fetch_add(comparisons, Ordering::Relaxed);
        }
        fn record_index_loads(&self, _loads: usize) {}
        fn record_parts_loaded(&self, _parts: usize) {}
    }

    const PREFIX_COUNT: u64 = 490;
    const SUFFIX_COUNT: u64 = 22;
    const TOTAL_DOCS: u64 = PREFIX_COUNT + SUFFIX_COUNT;
    const BASE_ADDR: u64 = 1000;

    let storage = Arc::new(Storage::memory());
    let directory = lance_io::storage::Path::from("wand_isolated_spillover_and_refusal");
    let cache = Arc::new(LanceCache::with_capacity(64 << 20));
    let store = Arc::new(LanceIndexStore::new(storage, directory, cache.clone()));

    let mut texts = Vec::with_capacity(TOTAL_DOCS as usize);
    let mut addrs = Vec::with_capacity(TOTAL_DOCS as usize);
    for i in 0..TOTAL_DOCS {
        if i < PREFIX_COUNT {
            // Strictly lower score tier in the prefix.
            texts.push("alpha filler filler filler");
        } else {
            // Strictly higher plateau score tier in the suffix.
            texts.push("alpha beta");
        }
        addrs.push(BASE_ADDR + i);
    }

    let schema = Arc::new(arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("text", arrow_schema::DataType::Utf8, false),
        arrow_schema::Field::new("_rowaddr", arrow_schema::DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(arrow_array::StringArray::from(texts)),
            Arc::new(arrow_array::UInt64Array::from(addrs)),
        ],
    )?;
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        futures::stream::iter(vec![Ok(batch)]),
    ));
    let mut builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(false)
            .base_tokenizer("simple".to_string())
            .lower_case(true),
    );
    builder.update(stream, store.as_ref(), None).await?;

    let index = InvertedIndex::load(store, None, &cache).await?;
    let tokens = Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text);
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            tokens,
            &FtsSearchParams::new(),
            Operator::Or,
            None,
            None,
        )
        .await?,
    );

    // Unbounded oracle across the single partition.
    let full_oracle = index
        .bm25_search_prepared_after(
            prepared.clone(),
            Arc::new(FtsSearchParams::new().with_limit(None)),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            None,
        )
        .await?;
    assert_eq!(full_oracle.len(), TOTAL_DOCS as usize);
    let plateau_score = full_oracle[0].1;
    let lower_score = full_oracle[SUFFIX_COUNT as usize].1;
    assert!(
        plateau_score > lower_score,
        "suffix plateau score ({plateau_score}) must strictly exceed prefix score ({lower_score})"
    );

    // Cursor at 3rd-from-last suffix row (`BASE_ADDR + TOTAL_DOCS - 3`):
    // Phase A suffix (> cursor) yields exactly 2 plateau rows, while limit = 64
    // forces 62 rows to spill over from Phase B prefix (`BASE_ADDR..BASE_ADDR + 62`).
    let cursor_addr = BASE_ADDR + TOTAL_DOCS - 3;
    let cursor = Some(FtsSearchAfter::new(plateau_score, cursor_addr));

    let expected_addrs: Vec<u64> = (cursor_addr + 1..BASE_ADDR + TOTAL_DOCS)
        .chain(BASE_ADDR..BASE_ADDR + 62)
        .collect();
    assert_eq!(expected_addrs.len(), 64);

    // Measure Phase-A-only peak (limit = 2 saturates inside Phase A and skips Phase B).
    let phase_a_pool = Arc::new(PeakTrackingPool::new(16 << 20));
    let phase_a_dyn: Arc<dyn MemoryPool> = phase_a_pool.clone();
    let phase_a_page = index
        .bm25_search_prepared_after_with_memory(
            prepared.clone(),
            Arc::new(FtsSearchParams::new().with_limit(Some(2))),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            cursor,
            1.0,
            None,
            Some(phase_a_dyn.clone()),
            FtsSearchMemory::for_pool(&phase_a_dyn),
        )
        .await?;
    assert_eq!(
        phase_a_page
            .rows
            .iter()
            .map(|(a, _)| *a)
            .collect::<Vec<_>>(),
        vec![cursor_addr + 1, cursor_addr + 2]
    );
    drop(phase_a_page);
    assert_eq!(phase_a_pool.reserved(), 0);
    let phase_a_peak = phase_a_pool.peak();

    // Measure full spillover run (limit = 64) and assert exact Phase A + Phase B winners.
    let spillover_pool = Arc::new(PeakTrackingPool::new(16 << 20));
    let spillover_dyn: Arc<dyn MemoryPool> = spillover_pool.clone();
    let spillover_page = index
        .bm25_search_prepared_after_with_memory(
            prepared.clone(),
            Arc::new(FtsSearchParams::new().with_limit(Some(64))),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            cursor,
            1.0,
            None,
            Some(spillover_dyn.clone()),
            FtsSearchMemory::for_pool(&spillover_dyn),
        )
        .await?;
    assert_eq!(
        spillover_page
            .rows
            .iter()
            .map(|(a, _)| *a)
            .collect::<Vec<_>>(),
        expected_addrs
    );
    assert!(
        spillover_pool.reserved() > 0,
        "live spillover results must hold pool reservation"
    );
    drop(spillover_page);
    assert_eq!(spillover_pool.reserved(), 0);
    let spillover_peak = spillover_pool.peak();
    assert!(
        spillover_peak > phase_a_peak,
        "spillover peak ({spillover_peak}) must exceed Phase-A-only peak ({phase_a_peak})"
    );

    // Run the exact spillover query with budget = spillover_peak - 1 (>= phase_a_peak):
    // Phase A completes (comparisons > 0), then Phase B / bounded merge refuses
    // with `DataFusionError::ResourcesExhausted` and drains all reservations to 0.
    let tight_budget = spillover_peak - 1;
    assert!(tight_budget >= phase_a_peak);
    let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(tight_budget));
    let refusal_metrics = Arc::new(CountingMetrics(AtomicUsize::new(0)));
    let refused = index
        .bm25_search_prepared_after_with_memory(
            prepared,
            Arc::new(FtsSearchParams::new().with_limit(Some(64))),
            Operator::Or,
            Arc::new(NoFilter),
            refusal_metrics.clone(),
            cursor,
            1.0,
            None,
            Some(tight_pool.clone()),
            FtsSearchMemory::for_pool(&tight_pool),
        )
        .await;
    let err = refused.expect_err("tight post-Phase-A budget must fail spillover reservation");
    assert!(
        refusal_metrics.0.load(Ordering::Relaxed) > 0,
        "Phase A must execute before post-Phase-A reservation refusal"
    );
    match err {
        lance_core::Error::External { source } => {
            let df_err = source
                .downcast_ref::<DataFusionError>()
                .expect("expected DataFusionError from memory pool refusal");
            assert!(
                matches!(df_err, DataFusionError::ResourcesExhausted(_)),
                "expected ResourcesExhausted, got {df_err:?}"
            );
        }
        other => panic!("expected Error::External(ResourcesExhausted), got {other:?}"),
    }
    assert_eq!(
        tight_pool.reserved(),
        0,
        "memory pool must drain completely to 0 after post-Phase-A reservation refusal"
    );

    Ok(())
}

#[tokio::test]
async fn test_bm25_search_prepared_after_cursor_pruning_non_monotonic_fallback_parity()
-> lance_core::Result<()> {
    // Non-monotonic partition (out-of-order `_rowaddr`s) and SRID-style
    // remapped `resolve_rank_key` must safely disengage monotonic cursor-tie
    // saturation and suffix-first splitting while preserving exact pagination parity.
    use crate::scalar::inverted::query::{FtsSearchAfter, normalize_fts_score};

    let storage = Arc::new(Storage::memory());
    let directory = lance_io::storage::Path::from("wand_cursor_pruning_non_monotonic");
    let cache = Arc::new(LanceCache::with_capacity(64 << 20));
    let store = Arc::new(LanceIndexStore::new(storage, directory, cache.clone()));

    // Deliberately reverse row addresses within Partition 0 so doc_id order is NOT monotonic.
    let rows0: Vec<(&str, &str, u64)> = (0..128u64)
        .map(|i| {
            let addr = 500 - i * 3;
            if i % 7 == 0 {
                ("alpha", "gamma", addr)
            } else {
                ("alpha", "beta", addr)
            }
        })
        .collect();
    let rows1: Vec<(&str, &str, u64)> = (0..128u64).map(|i| ("alpha", "beta", 600 + i)).collect();
    write_pair_partition_with_position(&store, 0, &rows0, false).await;
    write_pair_partition_with_position(&store, 1, &rows1, false).await;
    write_test_metadata(&store, vec![0, 1], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store, None, &LanceCache::with_capacity(16 << 20)).await?;
    let tokens = Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text);
    let oracle_params = Arc::new(FtsSearchParams::new().with_limit(Some(512)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            tokens,
            &oracle_params,
            Operator::Or,
            None,
            None,
        )
        .await?,
    );
    let mut oracle = index
        .bm25_search_prepared_after(
            prepared.clone(),
            oracle_params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            None,
        )
        .await?;
    oracle.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let page_params = Arc::new(FtsSearchParams::new().with_limit(Some(11)));
    let mut after = None;
    let mut collected = Vec::new();
    loop {
        let page = index
            .bm25_search_prepared_after(
                prepared.clone(),
                page_params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                after,
                1.0,
                None,
                None,
            )
            .await?;
        if page.is_empty() {
            break;
        }
        collected.extend_from_slice(&page);
        if page.len() < 11 {
            break;
        }
        let &(last_addr, last_score) = page.last().unwrap();
        after = Some(FtsSearchAfter::new(
            normalize_fts_score(last_score),
            last_addr,
        ));
    }
    assert_eq!(collected, oracle);

    Ok(())
}

#[tokio::test]
async fn test_bm25_search_prepared_after_piecewise_monotonic_runs_parity_and_pruning()
-> lance_core::Result<()> {
    // Mimic Lance's parallel inverted index builder: 6 strictly-increasing
    // `_rowaddr` runs interleaved in 16-row batches across 3,072 rows inside a
    // single partition (`is_strictly_ordered_row_addresses() == false`, `K = 6`).
    use crate::scalar::inverted::query::{FtsSearchAfter, normalize_fts_score};

    use std::sync::atomic::AtomicUsize;

    struct CountingMetrics(AtomicUsize);
    impl crate::metrics::MetricsCollector for CountingMetrics {
        fn record_comparisons(&self, comparisons: usize) {
            self.0.fetch_add(comparisons, Ordering::Relaxed);
        }
        fn record_parts_loaded(&self, _num_parts: usize) {}
        fn record_index_loads(&self, _num_indexes: usize) {}
    }

    struct MaskPreFilter(Arc<RowAddrMask>);
    #[async_trait::async_trait]
    impl crate::prefilter::PreFilter for MaskPreFilter {
        async fn wait_for_ready(&self) -> lance_core::Result<()> {
            Ok(())
        }
        fn is_empty(&self) -> bool {
            false
        }
        fn mask(&self) -> Arc<RowAddrMask> {
            self.0.clone()
        }
        fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
            row_ids.copied().filter(|id| self.0.selected(*id)).collect()
        }
    }

    let storage = Arc::new(Storage::memory());
    let directory = lance_io::storage::Path::from("wand_cursor_pruning_k6_runs");
    let cache = Arc::new(LanceCache::with_capacity(64 << 20));
    let store = Arc::new(LanceIndexStore::new(storage, directory, cache.clone()));

    let num_runs = 6u64;
    let batches_per_run = 32u64;
    let batch_size = 16u64;
    let mut rows: Vec<(&str, &str, u64)> = Vec::with_capacity(3072);
    for run in 0..num_runs {
        for b in 0..batches_per_run {
            let base_addr = (b * num_runs + run) * batch_size;
            for off in 0..batch_size {
                let addr = base_addr + off;
                let pair = match addr % 5 {
                    0..=2 => ("alpha", "beta"),
                    3 => ("alpha", "gamma"),
                    _ => ("gamma", "delta"),
                };
                rows.push((pair.0, pair.1, addr));
            }
        }
    }
    write_pair_partition_with_position(&store, 0, &rows, true).await;
    write_test_metadata(
        &store,
        vec![0],
        InvertedIndexParams::default().with_position(true),
    )
    .await;

    let index = InvertedIndex::load(store, None, &LanceCache::with_capacity(16 << 20)).await?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));

    // Check parity across single-term OR (plateau), boosted multi-term OR,
    // multi-term AND, Phrase, and sparse deletion filter.
    let cases = [
        (vec!["alpha"], Operator::Or, None, 1.0_f32, false),
        (vec!["alpha", "beta"], Operator::Or, None, 1.75_f32, false),
        (vec!["alpha", "beta"], Operator::And, None, 1.0_f32, false),
        (
            vec!["alpha", "beta"],
            Operator::And,
            Some(0),
            1.0_f32,
            false,
        ),
        (vec!["alpha"], Operator::Or, None, 1.0_f32, true),
    ];

    for (terms, operator, slop, boost, filtered) in cases {
        let tokens = Tokens::new(
            terms.iter().map(|t| (*t).to_owned()).collect(),
            DocType::Text,
        );
        let mut oracle_params = FtsSearchParams::new().with_limit(Some(4096));
        if let Some(s) = slop {
            oracle_params = oracle_params.with_phrase_slop(Some(s));
        }
        let oracle_params = Arc::new(oracle_params);
        let prepared = Arc::new(
            crate::scalar::inverted::prepare_bm25_query_with_operator(
                std::slice::from_ref(&index),
                tokens,
                &oracle_params,
                operator,
                None,
                None,
            )
            .await?,
        );
        let prefilter: Arc<dyn crate::prefilter::PreFilter> = if filtered {
            let blocked: RowAddrTreeMap = (0..3072u64).filter(|a| a % 4 == 0).collect();
            Arc::new(MaskPreFilter(Arc::new(
                RowAddrMask::all_rows().also_block(blocked),
            )))
        } else {
            Arc::new(NoFilter)
        };
        let mut oracle = index
            .bm25_search_prepared_after(
                prepared.clone(),
                oracle_params,
                operator,
                prefilter.clone(),
                Arc::new(NoOpMetricsCollector),
                None,
                boost,
                None,
                None,
            )
            .await?;
        let canonical = normalize_fts_score;
        oracle.sort_by(|a, b| {
            canonical(b.1)
                .total_cmp(&canonical(a.1))
                .then_with(|| a.0.cmp(&b.0))
        });
        assert!(!oracle.is_empty());

        let page_size = 25usize;
        let mut page_params = FtsSearchParams::new().with_limit(Some(page_size));
        if let Some(s) = slop {
            page_params = page_params.with_phrase_slop(Some(s));
        }
        let page_params = Arc::new(page_params);

        let mut after = None;
        let mut collected = Vec::new();
        let mut plateau_page_comparisons = None;
        let mut page_idx = 0usize;
        loop {
            let metrics = Arc::new(CountingMetrics(AtomicUsize::new(0)));
            let page = index
                .bm25_search_prepared_after_with_memory(
                    prepared.clone(),
                    page_params.clone(),
                    operator,
                    prefilter.clone(),
                    metrics.clone(),
                    after,
                    boost,
                    None,
                    Some(pool.clone()),
                    FtsSearchMemory::for_pool(&pool),
                )
                .await?;
            if page_idx == 2 && terms == ["alpha"] && !filtered {
                plateau_page_comparisons = Some(metrics.0.load(Ordering::Relaxed));
            }
            if page.is_empty() {
                break;
            }
            collected.extend_from_slice(&page.rows);
            let &(last_addr, last_score) = page.rows.last().unwrap();
            let len = page.rows.len();
            drop(page);
            if len < page_size {
                break;
            }
            after = Some(FtsSearchAfter::new(canonical(last_score), last_addr));
            page_idx += 1;
        }
        assert_eq!(
            collected, oracle,
            "mismatch for terms={terms:?} op={operator:?} slop={slop:?} boost={boost} filtered={filtered}"
        );
        if let Some(comps) = plateau_page_comparisons {
            // 2,457 matching docs across 6 runs; piecewise-monotonic cursor pruning
            // must evaluate only a small fraction (<< 600) on a 25-row plateau page.
            assert!(
                comps < 600,
                "expected piecewise-monotonic cursor pruning to skip most of 2,457 docs, got {comps} comparisons"
            );
        }
    }
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn test_bm25_search_prepared_after_piecewise_monotonic_stale_cutoff_counterexample()
-> lance_core::Result<()> {
    // Gate 1 Addendum Round 1 counterexample + u64::MAX boundary:
    //   Run 0: (addr=20, lower score), (addr=100, higher score)
    //   Run 1: (addr=10, higher score), (addr=30, higher score), (addr=u64::MAX, lower score)
    // After Run 0, heap holds [(high, 100), (low, 20)] (S_old=low, R_old=20).
    // Run 1 Sub-window 1 (addr <= 20) admits (high, 10), raising S_new=high and
    // R_new=100. Sub-window 2 (addr > 20) MUST still admit (high, 30) across all
    // cursor placements (exact tie saturation, Phase A above-high, Phase B above-high).
    use crate::scalar::inverted::query::{FtsSearchAfter, normalize_fts_score};

    let storage = Arc::new(Storage::memory());
    let directory = lance_io::storage::Path::from("wand_cursor_pruning_stale_cutoff");
    let cache = Arc::new(LanceCache::with_capacity(64 << 20));
    let store = Arc::new(LanceIndexStore::new(storage, directory, cache.clone()));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    let mut posting = PostingListBuilder::new(false);
    // Run 0 (strictly increasing): addr 20 (freq=1 -> low), addr 100 (freq=2 -> high)
    // Run 1 (strictly increasing): addr 10 (freq=2 -> high), addr 30 (freq=2 -> high),
    //                              addr u64::MAX (freq=1 -> low)
    for (addr, freq) in [(20u64, 1u32), (100, 2), (10, 2), (30, 2), (u64::MAX, 1)] {
        let doc_id = builder.docs.append(addr, 2);
        posting.add(doc_id, PositionRecorder::Count(freq));
    }
    builder.tokens.get_or_add("alpha");
    builder.posting_lists.push(posting);
    builder.write(store.as_ref()).await.unwrap();
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store, None, &LanceCache::with_capacity(16 << 20)).await?;
    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(2)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            tokens,
            &params,
            Operator::Or,
            None,
            None,
        )
        .await?,
    );

    for boost in [1.0_f32, 1.5_f32] {
        let full = index
            .bm25_search_prepared_after(
                prepared.clone(),
                Arc::new(FtsSearchParams::new().with_limit(Some(10))),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                boost,
                None,
                None,
            )
            .await?;
        let canonical = normalize_fts_score;
        let high_score = canonical(full[0].1);
        let low_score = canonical(full.last().unwrap().1);
        assert!(high_score > low_score);
        let above_high = high_score + 1.0;

        for cursor in [
            // Phase A saturation during Sub-window 1
            FtsSearchAfter::new(high_score, 0),
            // Phase A score jump (S_old < S_new < cursor.score)
            FtsSearchAfter::new(above_high, 0),
            // Phase B score jump (all docs have addr <= 101 except u64::MAX)
            FtsSearchAfter::new(above_high, 101),
            // Cursor at u64::MAX (Phase A empty without overflow)
            FtsSearchAfter::new(above_high, u64::MAX),
        ] {
            let page = index
                .bm25_search_prepared_after(
                    prepared.clone(),
                    params.clone(),
                    Operator::Or,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    Some(cursor),
                    boost,
                    None,
                    None,
                )
                .await?;
            let addrs: Vec<u64> = page.iter().map(|&(a, _)| a).collect();
            assert_eq!(
                addrs,
                vec![10, 30],
                "stale-cutoff regression for boost={boost} cursor={cursor:?}: got {addrs:?}"
            );
        }

        // Also verify cursor just before u64::MAX returns u64::MAX cleanly.
        let tail_page = index
            .bm25_search_prepared_after(
                prepared.clone(),
                params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                Some(FtsSearchAfter::new(low_score, 20)),
                boost,
                None,
                None,
            )
            .await?;
        assert_eq!(
            tail_page.iter().map(|&(a, _)| a).collect::<Vec<_>>(),
            vec![u64::MAX]
        );
    }

    Ok(())
}

#[tokio::test]
async fn test_bm25_search_prepared_after_piecewise_monotonic_preserves_cold_query_invariants()
-> lance_core::Result<()> {
    // Non-cursor (`after = None`) and SRID resolver (`resolve_rank_key = Some`)
    // searches must never trigger an O(N) ordered/monotonic-runs validation scan.
    use crate::scalar::inverted::documents::CachedRowAddressOrder;
    use crate::scalar::inverted::query::FtsSearchAfter;

    let storage = Arc::new(Storage::memory());
    let directory = lance_io::storage::Path::from("wand_cursor_pruning_cold_invariants");
    let cache = Arc::new(LanceCache::with_capacity(64 << 20));
    let store = Arc::new(LanceIndexStore::new(storage, directory, cache.clone()));

    let rows: Vec<(&str, &str, u64)> = vec![
        ("alpha", "beta", 10),
        ("alpha", "beta", 20),
        ("alpha", "beta", 5),
        ("alpha", "beta", 15),
    ];
    write_pair_partition_with_position(&store, 0, &rows, false).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store, None, &LanceCache::with_capacity(16 << 20)).await?;
    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(2)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            tokens,
            &params,
            Operator::Or,
            None,
            None,
        )
        .await?,
    );

    // 1. Cold non-cursor query (`after = None`) must not validate order.
    let _ = index
        .bm25_search_prepared_after(
            prepared.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            None,
        )
        .await?;
    let (proj, _) = index.partitions[0]
        .docs
        .modern()
        .unwrap()
        .address_projection_for_search(None, None)
        .await?;
    assert_eq!(
        proj.cached_row_address_order(),
        CachedRowAddressOrder::Unknown
    );

    // 2. Cursor query with external `resolve_rank_key` (SRID) must not validate order.
    let identity_resolver: crate::scalar::inverted::query::RowIdToAddrFn =
        Arc::new(|id| Ok(Some(id)));
    let _ = index
        .bm25_search_prepared_after(
            prepared.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            Some(FtsSearchAfter::new(100.0, 0)),
            1.0,
            Some(identity_resolver),
            None,
        )
        .await?;
    assert_eq!(
        proj.cached_row_address_order(),
        CachedRowAddressOrder::Unknown
    );

    // 3. Eligible cursor query (`after = Some`, `resolve_rank_key = None`) builds
    //    and caches the 2-run decomposition and publishes `OutOfOrder`.
    let _ = index
        .bm25_search_prepared_after(
            prepared,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            Some(FtsSearchAfter::new(100.0, 0)),
            1.0,
            None,
            None,
        )
        .await?;
    assert_eq!(
        proj.cached_row_address_order(),
        CachedRowAddressOrder::OutOfOrder
    );
    let runs = proj.monotonic_row_address_runs().expect("2 runs cached");
    assert_eq!(runs.runs().len(), 2);

    Ok(())
}

#[tokio::test]
async fn test_bm25_search_prepared_after_piecewise_monotonic_sparse_remapped_live_docs()
-> lance_core::Result<()> {
    // Exercise sparse remapped `live_docs` (`live_docs.len() != projection.len()`)
    // with deletions at run starts, run ends, interior slots, and an entire dead
    // middle run (3 raw runs collapsing to 2 live runs).
    use crate::scalar::inverted::query::{FtsSearchAfter, normalize_fts_score};

    #[derive(Debug)]
    struct BoundaryDeleteRemapper;

    #[async_trait::async_trait]
    impl BatchRowIdRemapper for BoundaryDeleteRemapper {
        async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
            Ok(row_ids
                .iter()
                .map(|&raw| {
                    // Raw addresses:
                    //   Run 0: 100 (del: leading), 110, 120 (del: interior), 130, 140 (del: run end)
                    //   Run 1: 50, 60, 70 (all deleted -> entire middle run dead)
                    //   Run 2: 20 (del: run start), 30, 115, 135, 200 (del: trailing)
                    match raw {
                        100 | 120 | 140 | 50 | 60 | 70 | 20 | 200 => None,
                        other => Some(other + 1000),
                    }
                })
                .collect())
        }
    }

    let storage = Arc::new(Storage::memory());
    let directory = lance_io::storage::Path::from("wand_cursor_pruning_sparse_remapped");
    let cache = Arc::new(LanceCache::with_capacity(64 << 20));
    let store = Arc::new(LanceIndexStore::new(storage, directory, cache.clone()));

    let rows: Vec<(&str, &str, u64)> = vec![
        // Raw Run 0
        ("alpha", "beta", 100),
        ("alpha", "beta", 110),
        ("alpha", "gamma", 120),
        ("alpha", "beta", 130),
        ("alpha", "beta", 140),
        // Raw Run 1 (entirely deleted by remapper)
        ("alpha", "beta", 50),
        ("alpha", "beta", 60),
        ("alpha", "beta", 70),
        // Raw Run 2
        ("alpha", "beta", 20),
        ("alpha", "gamma", 30),
        ("alpha", "beta", 115),
        ("alpha", "beta", 135),
        ("alpha", "beta", 200),
    ];
    write_pair_partition_with_position(&store, 0, &rows, true).await;
    write_test_metadata(
        &store,
        vec![0],
        InvertedIndexParams::default().with_position(true),
    )
    .await;

    let remapper: Arc<dyn BatchRowIdRemapper> = Arc::new(BoundaryDeleteRemapper);
    let index =
        InvertedIndex::load_with_remapping(store, Some(remapper), &LanceCache::no_cache()).await?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));

    let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let oracle_params = Arc::new(FtsSearchParams::new().with_limit(Some(64)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            tokens,
            &oracle_params,
            Operator::Or,
            None,
            None,
        )
        .await?,
    );
    let mut oracle = index
        .bm25_search_prepared_after(
            prepared.clone(),
            oracle_params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            None,
        )
        .await?;
    oracle.sort_by(|a, b| {
        normalize_fts_score(b.1)
            .total_cmp(&normalize_fts_score(a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    // Live remapped addresses must be exactly [1030, 1110, 1115, 1130, 1135].
    let mut oracle_addrs: Vec<u64> = oracle.iter().map(|&(a, _)| a).collect();
    oracle_addrs.sort_unstable();
    assert_eq!(oracle_addrs, vec![1030, 1110, 1115, 1130, 1135]);

    // Paginate 2 rows at a time and verify exact parity + cached 2-run sparse decomposition.
    let page_params = Arc::new(FtsSearchParams::new().with_limit(Some(2)));
    let mut after = None;
    let mut collected = Vec::new();
    loop {
        let page = index
            .bm25_search_prepared_after_with_memory(
                prepared.clone(),
                page_params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                after,
                1.0,
                None,
                Some(pool.clone()),
                FtsSearchMemory::for_pool(&pool),
            )
            .await?;
        if page.is_empty() {
            break;
        }
        collected.extend_from_slice(&page.rows);
        let &(last_addr, last_score) = page.rows.last().unwrap();
        let len = page.rows.len();
        drop(page);
        if len < 2 {
            break;
        }
        after = Some(FtsSearchAfter::new(
            normalize_fts_score(last_score),
            last_addr,
        ));
    }
    assert_eq!(collected, oracle);

    let (proj, _) = index.partitions[0]
        .docs
        .modern()
        .unwrap()
        .address_projection_for_search(None, None)
        .await?;
    assert_eq!(proj.live_len(), 5);
    let runs = proj
        .monotonic_row_address_runs()
        .expect("sparse remapped 2 runs");
    assert_eq!(runs.runs().len(), 2);
    assert_eq!(runs.live_address_hull(), Some((1030, 1135)));
    assert_eq!(runs.runs()[0].lower_bound(&proj, 1111), Some(3));
    assert_eq!(runs.runs()[1].lower_bound(&proj, 1115), Some(10));
    assert_eq!(runs.runs()[1].lower_bound(&proj, 1136), None);
    assert_eq!(pool.reserved(), 0);

    Ok(())
}

#[tokio::test]
async fn test_bm25_search_prepared_after_piecewise_monotonic_exhausted_window_memory_budget()
-> lance_core::Result<()> {
    // Regression for Step 2A r1: an exhausted AND sub-window on a K=2
    // piecewise-monotonic partition MUST reserve `window_postings` backing
    // storage before allocation, refuse cleanly under a tight pool, and leave
    // zero leaked reservations on both refusal and success.
    use crate::scalar::inverted::query::FtsSearchAfter;
    use datafusion_execution::memory_pool::TrackConsumersPool;
    use std::num::NonZeroUsize;

    let storage = Arc::new(Storage::memory());
    let directory = lance_io::storage::Path::from("wand_cursor_pruning_exhausted_window_mem");
    let cache = Arc::new(LanceCache::with_capacity(64 << 20));
    let store = Arc::new(LanceIndexStore::new(storage, directory, cache.clone()));

    // Disjoint terms across 2 monotonic runs so every AND sub-window is exhausted
    // (`window_empty == true`) and returns before WAND starts.
    let rows: Vec<(&str, &str, u64)> = vec![
        ("alpha", "gamma", 10),
        ("alpha", "gamma", 20),
        ("beta", "delta", 5),
        ("beta", "delta", 15),
    ];
    write_pair_partition_with_position(&store, 0, &rows, true).await;
    write_test_metadata(
        &store,
        vec![0],
        InvertedIndexParams::default().with_position(true),
    )
    .await;

    let index = InvertedIndex::load(store, None, &LanceCache::with_capacity(16 << 20)).await?;
    let tokens = Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(1)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            tokens,
            &params,
            Operator::And,
            None,
            None,
        )
        .await?,
    );
    let cursor = Some(FtsSearchAfter::new(10.0, 6));

    // Warm the index and address projection once, then measure the exact peak
    // reservation of the exhausted-window continuation query.
    use std::sync::atomic::AtomicUsize;

    #[derive(Debug)]
    struct PeakPool {
        inner: GreedyMemoryPool,
        peak: AtomicUsize,
    }
    impl std::fmt::Display for PeakPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "PeakPool({})", self.inner)
        }
    }
    impl MemoryPool for PeakPool {
        fn name(&self) -> &str {
            "PeakPool"
        }
        fn grow(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            additional: usize,
        ) {
            self.inner.grow(reservation, additional);
            self.peak
                .fetch_max(self.inner.reserved(), Ordering::Relaxed);
        }
        fn shrink(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            shrink: usize,
        ) {
            self.inner.shrink(reservation, shrink);
        }
        fn try_grow(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            additional: usize,
        ) -> datafusion_common::Result<()> {
            self.inner.try_grow(reservation, additional)?;
            self.peak
                .fetch_max(self.inner.reserved(), Ordering::Relaxed);
            Ok(())
        }
        fn reserved(&self) -> usize {
            self.inner.reserved()
        }
    }

    let warm_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
    let warm_page = index
        .bm25_search_prepared_after_with_memory(
            prepared.clone(),
            params.clone(),
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            cursor,
            1.0,
            None,
            Some(warm_pool.clone()),
            FtsSearchMemory::for_pool(&warm_pool),
        )
        .await?;
    assert!(warm_page.is_empty());
    drop(warm_page);
    assert_eq!(warm_pool.reserved(), 0);

    // Measure exact peak on a warm exhausted-window query; peak MUST include
    // `window_postings` (`2 * size_of::<PostingIterator>()`), succeed at exact
    // `peak`, and refuse cleanly at `peak - 1` with zero leaked reservations.
    let probe = Arc::new(PeakPool {
        inner: GreedyMemoryPool::new(64 << 20),
        peak: AtomicUsize::new(0),
    });
    let probe_pool: Arc<dyn MemoryPool> = probe.clone();
    let probe_page = index
        .bm25_search_prepared_after_with_memory(
            prepared.clone(),
            params.clone(),
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            cursor,
            1.0,
            None,
            Some(probe_pool.clone()),
            FtsSearchMemory::for_pool(&probe_pool),
        )
        .await?;
    assert!(probe_page.is_empty());
    drop(probe_page);
    assert_eq!(probe_pool.reserved(), 0);

    let peak = probe.peak.load(Ordering::Relaxed);
    let min_window_postings_bytes =
        2 * std::mem::size_of::<crate::scalar::inverted::wand::PostingIterator>();
    assert!(
        peak >= min_window_postings_bytes,
        "expected exhausted sub-window peak ({peak}) to include window_postings ({min_window_postings_bytes} bytes)"
    );

    let exact_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(peak));
    let exact_page = index
        .bm25_search_prepared_after_with_memory(
            prepared.clone(),
            params.clone(),
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            cursor,
            1.0,
            None,
            Some(exact_pool.clone()),
            FtsSearchMemory::for_pool(&exact_pool),
        )
        .await?;
    assert!(exact_page.is_empty());
    drop(exact_page);
    assert_eq!(exact_pool.reserved(), 0);

    let tight_pool: Arc<dyn MemoryPool> = Arc::new(TrackConsumersPool::new(
        GreedyMemoryPool::new(peak - 1),
        NonZeroUsize::new(8).unwrap(),
    ));
    let err = index
        .bm25_search_prepared_after_with_memory(
            prepared.clone(),
            params.clone(),
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            cursor,
            1.0,
            None,
            Some(tight_pool.clone()),
            FtsSearchMemory::for_pool(&tight_pool),
        )
        .await
        .expect_err("exhausted AND sub-window must refuse when pool is 1 byte below peak");
    assert!(
        err.to_string().contains("Resources exhausted")
            || err.to_string().contains("Failed to allocate"),
        "expected memory-budget refusal, got: {err}"
    );
    assert_eq!(tight_pool.reserved(), 0);

    // Step 2A r2 regression 1: large limit on a sparse/exhausted continuation
    // must NOT pre-reserve `min(limit, live_len)` entries for `merged_topk`.
    let large_limit_params = Arc::new(FtsSearchParams::new().with_limit(Some(100_000)));
    let large_probe = Arc::new(PeakPool {
        inner: GreedyMemoryPool::new(64 << 20),
        peak: AtomicUsize::new(0),
    });
    let large_probe_pool: Arc<dyn MemoryPool> = large_probe.clone();
    let large_page = index
        .bm25_search_prepared_after_with_memory(
            prepared,
            large_limit_params,
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            cursor,
            1.0,
            None,
            Some(large_probe_pool.clone()),
            FtsSearchMemory::for_pool(&large_probe_pool),
        )
        .await?;
    assert!(large_page.is_empty());
    drop(large_page);
    assert_eq!(large_probe_pool.reserved(), 0);
    assert_eq!(
        large_probe.peak.load(Ordering::Relaxed),
        peak,
        "large limit on exhausted continuation must not grow peak reservation"
    );

    // Step 2A r2 regression 2: nonempty single-term OR sub-window must cover
    // the exact `Wand::new` conversion overlap and hand off the reservation
    // cleanly without double-charging `PostingIterator` during search.
    let single_tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
    let single_params = Arc::new(FtsSearchParams::new().with_limit(Some(2)));
    let single_prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            single_tokens,
            &single_params,
            Operator::Or,
            None,
            None,
        )
        .await?,
    );
    let single_probe = Arc::new(PeakPool {
        inner: GreedyMemoryPool::new(64 << 20),
        peak: AtomicUsize::new(0),
    });
    let single_probe_pool: Arc<dyn MemoryPool> = single_probe.clone();
    let single_page = index
        .bm25_search_prepared_after_with_memory(
            single_prepared.clone(),
            single_params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            cursor,
            1.0,
            None,
            Some(single_probe_pool.clone()),
            FtsSearchMemory::for_pool(&single_probe_pool),
        )
        .await?;
    assert_eq!(single_page.rows.len(), 2);
    drop(single_page);
    assert_eq!(single_probe_pool.reserved(), 0);

    let single_peak = single_probe.peak.load(Ordering::Relaxed);
    let min_conversion_bytes =
        std::mem::size_of::<crate::scalar::inverted::wand::PostingIterator>()
            + crate::scalar::inverted::wand::wand_conversion_overlap_bytes(Operator::Or, 1);
    assert!(
        single_peak >= min_conversion_bytes,
        "nonempty 1-term OR peak ({single_peak}) must cover Vec + Wand::new conversion ({min_conversion_bytes} bytes)"
    );
    let exact_single_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(single_peak));
    let exact_single_page = index
        .bm25_search_prepared_after_with_memory(
            single_prepared.clone(),
            single_params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            cursor,
            1.0,
            None,
            Some(exact_single_pool.clone()),
            FtsSearchMemory::for_pool(&exact_single_pool),
        )
        .await?;
    assert_eq!(exact_single_page.rows.len(), 2);
    drop(exact_single_page);
    assert_eq!(exact_single_pool.reserved(), 0);

    let tight_single_pool: Arc<dyn MemoryPool> = Arc::new(TrackConsumersPool::new(
        GreedyMemoryPool::new(single_peak - 1),
        NonZeroUsize::new(8).unwrap(),
    ));
    let single_err = index
        .bm25_search_prepared_after_with_memory(
            single_prepared,
            single_params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            cursor,
            1.0,
            None,
            Some(tight_single_pool.clone()),
            FtsSearchMemory::for_pool(&tight_single_pool),
        )
        .await
        .expect_err("nonempty 1-term OR sub-window must refuse 1 byte below peak");
    assert!(
        single_err.to_string().contains("Resources exhausted")
            || single_err.to_string().contains("Failed to allocate"),
        "expected memory-budget refusal, got: {single_err}"
    );
    assert_eq!(tight_single_pool.reserved(), 0);

    Ok(())
}

#[tokio::test]
async fn test_bm25_search_prepared_after_piecewise_monotonic_selective_flat_search_parity()
-> Result<()> {
    // Regression test for `DocVisibility::Selected` (`<= 10%` allow-list ->
    // `flat_search_sorted` via `RoaringBitmap::range`) over a 4-run
    // piecewise-monotonic partition: verifies full multi-page continuation
    // (covering both Phase A cursor-tier saturation and Phase A + Phase B
    // cross-tier transitions, plus empty sub-window skips) matches exhaustive
    // `(score DESC, row_addr ASC)` order bit-for-bit with zero pool leaks.
    use std::num::NonZeroUsize;

    use crate::scalar::inverted::query::FtsSearchAfter;
    use datafusion_execution::memory_pool::TrackConsumersPool;
    use lance_io::storage::Path;

    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("piecewise_monotonic_selective_flat_search"),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut rows: Vec<(String, String, u64)> = Vec::new();
    // 4 interleaved monotonic runs × 100 docs = 400 docs; 2 score tiers.
    for run_idx in 0..4u64 {
        for i in 0..100u64 {
            let row_addr = i * 4 + run_idx + 10;
            let (first, second) = if (i + run_idx) % 3 == 0 {
                ("cloud".to_owned(), "cloud".to_owned())
            } else {
                ("cloud".to_owned(), "padding".to_owned())
            };
            rows.push((first, second, row_addr));
        }
    }
    let row_refs: Vec<(&str, &str, u64)> = rows
        .iter()
        .map(|(a, b, addr)| (a.as_str(), b.as_str(), *addr))
        .collect();
    write_pair_partition_with_position(&store, 0, &row_refs, false).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store, None, &LanceCache::no_cache()).await?;
    let runs = index.partitions[0]
        .docs
        .modern()
        .unwrap()
        .address_projection_for_search(None, None)
        .await?
        .0
        .monotonic_row_address_runs()
        .expect("4-run partition must decompose into monotonic runs");
    assert_eq!(runs.runs().len(), 4);

    // Select 15 rows (~3.75% <= 10% FLAT_SEARCH_PERCENT_THRESHOLD) spanning
    // runs 0, 1, and 3 while leaving run 2 empty to exercise empty-window skip.
    let selected_addrs: Vec<u64> = rows
        .iter()
        .enumerate()
        .filter_map(|(idx, (_, _, addr))| {
            let run_idx = idx / 100;
            let local = idx % 100;
            (run_idx != 2 && local % 20 == 5).then_some(*addr)
        })
        .collect();
    assert!(selected_addrs.len() * 100 <= 10 * rows.len());
    let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(selected_addrs));
    let filter: Arc<dyn PreFilter> = Arc::new(MaskFilter(mask));

    let tokens = Tokens::new(vec!["cloud".to_owned()], DocType::Text);
    let oracle_params = Arc::new(FtsSearchParams::new().with_limit(Some(rows.len())));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            tokens,
            &oracle_params,
            Operator::Or,
            None,
            None,
        )
        .await?,
    );
    let oracle = index
        .bm25_search_prepared_after(
            prepared.clone(),
            oracle_params,
            Operator::Or,
            filter.clone(),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            None,
        )
        .await?;
    assert_eq!(oracle.len(), 15);

    // Walk every page with page_size = 3 under a tracked memory pool.
    let pool: Arc<dyn MemoryPool> = Arc::new(TrackConsumersPool::new(
        GreedyMemoryPool::new(64 << 20),
        NonZeroUsize::new(8).unwrap(),
    ));
    let page_params = Arc::new(FtsSearchParams::new().with_limit(Some(3)));
    let mut cursor = None;
    let mut paginated = Vec::new();
    loop {
        let page = index
            .bm25_search_prepared_after_with_memory(
                prepared.clone(),
                page_params.clone(),
                Operator::Or,
                filter.clone(),
                Arc::new(NoOpMetricsCollector),
                cursor,
                1.0,
                None,
                Some(pool.clone()),
                FtsSearchMemory::for_pool(&pool),
            )
            .await?;
        let rows_out = page.rows.clone();
        drop(page);
        assert_eq!(pool.reserved(), 0);
        if rows_out.is_empty() {
            break;
        }
        let &(last_addr, last_score) = rows_out.last().unwrap();
        cursor = Some(FtsSearchAfter::new(last_score, last_addr));
        paginated.extend(rows_out);
    }
    assert_eq!(paginated, oracle);
    Ok(())
}

#[tokio::test]
async fn test_bm25_search_prepared_after_piecewise_monotonic_partial_or_exhaustion_memory()
-> Result<()> {
    // Regression for Step 2A r3: when an OR sub-window has 21 query terms but
    // only 1 term has postings inside `[win_start, win_end)`, the 20 exhausted
    // OR iterators MUST NOT be retained into `Wand` conversion so a bounded
    // pool does not reserve 20 unnecessary `PostingIterator` boxes.
    use std::num::NonZeroUsize;
    use std::sync::atomic::AtomicUsize;

    use crate::scalar::inverted::query::FtsSearchAfter;
    use crate::scalar::inverted::wand::{PostingIterator, wand_conversion_overlap_bytes};
    use datafusion_execution::memory_pool::TrackConsumersPool;
    use lance_io::storage::Path;

    #[derive(Debug)]
    struct PeakPool {
        inner: GreedyMemoryPool,
        peak: AtomicUsize,
    }
    impl std::fmt::Display for PeakPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "PeakPool({})", self.inner)
        }
    }
    impl MemoryPool for PeakPool {
        fn name(&self) -> &str {
            "PeakPool"
        }
        fn grow(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            additional: usize,
        ) {
            self.inner.grow(reservation, additional);
            self.peak
                .fetch_max(self.inner.reserved(), Ordering::Relaxed);
        }
        fn shrink(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            shrink: usize,
        ) {
            self.inner.shrink(reservation, shrink);
        }
        fn try_grow(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            additional: usize,
        ) -> datafusion_common::Result<()> {
            self.inner.try_grow(reservation, additional)?;
            self.peak
                .fetch_max(self.inner.reserved(), Ordering::Relaxed);
            Ok(())
        }
        fn reserved(&self) -> usize {
            self.inner.reserved()
        }
        fn memory_limit(&self) -> datafusion_execution::memory_pool::MemoryLimit {
            self.inner.memory_limit()
        }
    }

    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("piecewise_monotonic_partial_or_exhaustion_mem"),
        Arc::new(LanceCache::no_cache()),
    ));
    // Run 0 (docs 0..10, row_addrs 200..210): holds 20 distinct terms `t01..t20`.
    // Run 1 (docs 10..18, row_addrs 10..18): holds ONLY `t00` (repeated twice so
    // its BM25 score dominates and Phase A saturates solely inside run 1).
    let mut owned_rows: Vec<(String, String, u64)> = Vec::new();
    for i in 0..10u64 {
        let a = format!("t{:02}", i * 2 + 1);
        let b = format!("t{:02}", i * 2 + 2);
        owned_rows.push((a, b, 200 + i));
    }
    for i in 0..8u64 {
        owned_rows.push(("t00".to_owned(), "t00".to_owned(), 10 + i));
    }
    let row_refs: Vec<(&str, &str, u64)> = owned_rows
        .iter()
        .map(|(a, b, addr)| (a.as_str(), b.as_str(), *addr))
        .collect();
    write_pair_partition_with_position(&store, 0, &row_refs, false).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store, None, &LanceCache::with_capacity(16 << 20)).await?;
    let runs = index.partitions[0]
        .docs
        .modern()
        .unwrap()
        .address_projection_for_search(None, None)
        .await?
        .0
        .monotonic_row_address_runs()
        .expect("2-run partition");
    assert_eq!(runs.runs().len(), 2);

    let params = Arc::new(FtsSearchParams::new().with_limit(Some(2)));
    let single_tokens = Tokens::new(vec!["t00".to_owned()], DocType::Text);
    let single_prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            single_tokens,
            &params,
            Operator::Or,
            None,
            None,
        )
        .await?,
    );
    let mut all_term_names = vec!["t00".to_owned()];
    for i in 1..=20u64 {
        all_term_names.push(format!("t{:02}", i));
    }
    let multi_tokens = Tokens::new(all_term_names, DocType::Text);
    let multi_prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            multi_tokens,
            &params,
            Operator::Or,
            None,
            None,
        )
        .await?,
    );

    // Get exact score of `t00` from page 1, then run continuation cursor at
    // `(score(t00), row_addr=11)` so run 1 fills limit=2 (row_addrs 12, 13) and
    // run 0 (`min_row_addr = 200`) is pruned via cursor-tie saturation.
    let first_page = index
        .bm25_search_prepared_after(
            single_prepared.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            None,
        )
        .await?;
    assert_eq!(first_page.len(), 2);
    let cursor = Some(FtsSearchAfter::new(first_page[1].1, first_page[1].0));

    // Measure 1-term OR control peak (same surviving clause count in run 1).
    let control_probe = Arc::new(PeakPool {
        inner: GreedyMemoryPool::new(64 << 20),
        peak: AtomicUsize::new(0),
    });
    let control_pool: Arc<dyn MemoryPool> = control_probe.clone();
    let control_page = index
        .bm25_search_prepared_after_with_memory(
            single_prepared,
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            cursor,
            1.0,
            None,
            Some(control_pool.clone()),
            FtsSearchMemory::for_pool(&control_pool),
        )
        .await?;
    assert_eq!(control_page.rows.len(), 2);
    let expected_rows = control_page.rows.clone();
    drop(control_page);
    assert_eq!(control_pool.reserved(), 0);
    let control_peak = control_probe.peak.load(Ordering::Relaxed);

    // Measure 21-term OR peak & every individual `try_grow` size (20 terms
    // exhausted before run 1's window).
    #[derive(Debug)]
    struct TracePool {
        inner: GreedyMemoryPool,
        grows: std::sync::Mutex<Vec<usize>>,
        peak: AtomicUsize,
        post_drop_peak: AtomicUsize,
        saw_initial_drop: std::sync::atomic::AtomicBool,
    }
    impl std::fmt::Display for TracePool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "TracePool({})", self.inner)
        }
    }
    impl MemoryPool for TracePool {
        fn name(&self) -> &str {
            "TracePool"
        }
        fn grow(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            additional: usize,
        ) {
            self.inner.grow(reservation, additional);
            let now = self.inner.reserved();
            self.peak.fetch_max(now, Ordering::Relaxed);
            if self.saw_initial_drop.load(Ordering::Relaxed) {
                self.post_drop_peak.fetch_max(now, Ordering::Relaxed);
            }
        }
        fn shrink(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            shrink: usize,
        ) {
            self.inner.shrink(reservation, shrink);
            let peak = self.peak.load(Ordering::Relaxed);
            if peak > 0 && self.inner.reserved() * 4 < peak {
                self.saw_initial_drop.store(true, Ordering::Relaxed);
            }
        }
        fn try_grow(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            additional: usize,
        ) -> datafusion_common::Result<()> {
            self.inner.try_grow(reservation, additional)?;
            self.grows.lock().unwrap().push(additional);
            let now = self.inner.reserved();
            self.peak.fetch_max(now, Ordering::Relaxed);
            if self.saw_initial_drop.load(Ordering::Relaxed) {
                self.post_drop_peak.fetch_max(now, Ordering::Relaxed);
            }
            Ok(())
        }
        fn reserved(&self) -> usize {
            self.inner.reserved()
        }
        fn memory_limit(&self) -> datafusion_execution::memory_pool::MemoryLimit {
            self.inner.memory_limit()
        }
    }

    let multi_probe = Arc::new(TracePool {
        inner: GreedyMemoryPool::new(64 << 20),
        grows: std::sync::Mutex::new(Vec::new()),
        peak: AtomicUsize::new(0),
        post_drop_peak: AtomicUsize::new(0),
        saw_initial_drop: std::sync::atomic::AtomicBool::new(false),
    });
    let multi_pool: Arc<dyn MemoryPool> = multi_probe.clone();
    let multi_page = index
        .bm25_search_prepared_after_with_memory(
            multi_prepared.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            cursor,
            1.0,
            None,
            Some(multi_pool.clone()),
            FtsSearchMemory::for_pool(&multi_pool),
        )
        .await?;
    assert_eq!(multi_page.rows, expected_rows);
    drop(multi_page);
    assert_eq!(multi_pool.reserved(), 0);

    let one_term_overlap = wand_conversion_overlap_bytes(Operator::Or, 1);
    let twenty_one_term_overlap = wand_conversion_overlap_bytes(Operator::Or, 21);
    assert!(
        twenty_one_term_overlap - one_term_overlap >= 20 * std::mem::size_of::<PostingIterator>(),
        "unneeded 21-term overlap must exceed 1-term overlap by >= 20 PostingIterator boxes"
    );
    let grows = multi_probe.grows.lock().unwrap().clone();
    assert!(
        grows.contains(&one_term_overlap),
        "run_subwindow must reserve exact 1-survivor conversion overlap ({one_term_overlap}), grows={grows:?}"
    );
    assert!(
        !grows.contains(&twenty_one_term_overlap),
        "run_subwindow must NOT reserve unpruned 21-term conversion overlap ({twenty_one_term_overlap})"
    );
    assert!(
        multi_probe.saw_initial_drop.load(Ordering::Relaxed),
        "initial 21-term postings must drop before run_subwindow executes"
    );
    let post_drop_peak = multi_probe.post_drop_peak.load(Ordering::Relaxed);
    let initial_peak = multi_probe.peak.load(Ordering::Relaxed);
    // Retaining all 20 exhausted iterators inside run_subwindow would hold all
    // 21 decompressed iterators concurrently (> initial_peak / 2) plus the
    // unneeded 21-term conversion overlap. Dropping exhausted OR iterators
    // keeps the sub-window peak near the 1-term control peak.
    assert!(
        post_drop_peak < initial_peak / 2,
        "post-drop run_subwindow peak ({post_drop_peak}) must stay far below initial 21-iterator peak ({initial_peak})"
    );
    assert!(
        post_drop_peak
            < control_peak
                + 20 * std::mem::size_of::<PostingIterator>()
                + (twenty_one_term_overlap - one_term_overlap),
        "post-drop run_subwindow peak ({post_drop_peak}) must stay below unpruned 21-term conversion floor"
    );

    // Direct isolated conversion-budget test (no MaxScore scratch or initial
    // multi-term loading noise): construct a capacity-50 Vec containing ONLY 1
    // surviving OR iterator (simulating 49 exhausted OR terms dropped before
    // `Wand` conversion) while keeping all 50 Vec slots charged until handoff.
    let mut sparse_postings: Vec<PostingIterator> = Vec::with_capacity(50);
    let vec_cap_bytes = sparse_postings.capacity() * std::mem::size_of::<PostingIterator>();
    let live_iter = {
        let mut iter = PostingIterator::new(
            "t00".to_owned(),
            0,
            0,
            PostingList::Plain(PlainPostingList::new(
                arrow::buffer::ScalarBuffer::from(vec![10u64, 11, 12]),
                arrow::buffer::ScalarBuffer::from(vec![2.0f32, 2.0, 2.0]),
                None,
                None,
            )),
            100,
        );
        iter.seek_lower_bound(10);
        iter
    };
    sparse_postings.push(live_iter);
    let exact_conv_budget = vec_cap_bytes + wand_conversion_overlap_bytes(Operator::Or, 1);
    let unpruned_50_budget = vec_cap_bytes + wand_conversion_overlap_bytes(Operator::Or, 50);
    assert!(exact_conv_budget < unpruned_50_budget);

    let iso_pool: Arc<dyn MemoryPool> = Arc::new(TrackConsumersPool::new(
        GreedyMemoryPool::new(exact_conv_budget),
        NonZeroUsize::new(8).unwrap(),
    ));
    let iso_mem = FtsSearchMemory::for_pool(&iso_pool);
    let handoff_res = iso_mem.as_ref().unwrap().reservation();
    handoff_res.try_grow(vec_cap_bytes)?;
    handoff_res.try_grow(wand_conversion_overlap_bytes(
        Operator::Or,
        sparse_postings.len(),
    ))?;
    let scorer = Arc::new(MemBM25Scorer::new(
        100,
        10,
        HashMap::from([("t00".to_owned(), 3usize)]),
    ));
    let docs = DocSet::default();
    let wand = crate::scalar::inverted::wand::Wand::new(
        Operator::Or,
        sparse_postings.into_iter(),
        &docs,
        scorer,
    )
    .with_memory_handoff(iso_mem.as_deref(), None, Some(handoff_res))?;
    // After handoff, the 50-slot Vec reservation is released and only the 1
    // boxed live iterator + 4-slot BinaryHeap remain charged.
    assert_eq!(
        iso_pool.reserved(),
        wand_conversion_overlap_bytes(Operator::Or, 1)
    );
    drop(wand);
    assert_eq!(iso_pool.reserved(), 0);

    // 1 byte below the independently calculated conversion budget MUST refuse.
    let mut sparse_postings_2: Vec<PostingIterator> = Vec::with_capacity(50);
    let live_iter_2 = PostingIterator::new(
        "t00".to_owned(),
        0,
        0,
        PostingList::Plain(PlainPostingList::new(
            arrow::buffer::ScalarBuffer::from(vec![10u64, 11, 12]),
            arrow::buffer::ScalarBuffer::from(vec![2.0f32, 2.0, 2.0]),
            None,
            None,
        )),
        100,
    );
    sparse_postings_2.push(live_iter_2);
    let tight_iso_pool: Arc<dyn MemoryPool> = Arc::new(TrackConsumersPool::new(
        GreedyMemoryPool::new(exact_conv_budget - 1),
        NonZeroUsize::new(8).unwrap(),
    ));
    let tight_iso_mem = FtsSearchMemory::for_pool(&tight_iso_pool);
    let tight_res = tight_iso_mem.as_ref().unwrap().reservation();
    tight_res.try_grow(vec_cap_bytes)?;
    let conv_err = tight_res
        .try_grow(wand_conversion_overlap_bytes(
            Operator::Or,
            sparse_postings_2.len(),
        ))
        .expect_err("1 byte below isolated conversion budget must refuse");
    assert!(
        conv_err.to_string().contains("Resources exhausted"),
        "{conv_err}"
    );
    drop(sparse_postings_2);
    drop(tight_res);
    assert_eq!(tight_iso_pool.reserved(), 0);

    Ok(())
}

#[tokio::test]
async fn test_bm25_search_prepared_after_positional_singleton_phrase_parity()
-> lance_core::Result<()> {
    use crate::scalar::inverted::query::FtsSearchAfter;
    use crate::scalar::inverted::search_memory::FtsSearchMemory;
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    const TOTAL_DOCS: u64 = 128;
    const BASE_ADDR: u64 = 2_000;

    let storage = Arc::new(Storage::memory());
    let directory = lance_io::storage::Path::from("wand_positional_singleton_phrase_search_after");
    let cache = Arc::new(LanceCache::with_capacity(64 << 20));
    let store = Arc::new(LanceIndexStore::new(storage, directory, cache.clone()));

    // Build a modern row-address index with positions containing:
    // - multi-doc term "common" across all docs,
    // - df == 1 positional singletons in both the prefix (< cursor 80) and suffix (> cursor 80).
    let mut texts = Vec::with_capacity(TOTAL_DOCS as usize);
    let mut addrs = Vec::with_capacity(TOTAL_DOCS as usize);
    for i in 0..TOTAL_DOCS {
        let text = match i {
            20 => "common rarehit tail common rarehit".to_owned(),
            60 => "common filler rareslop tail".to_owned(),
            90 => "common raresuffix tail".to_owned(),
            100 => "common filler filler filler raremiss".to_owned(),
            _ => "common filler tail".to_owned(),
        };
        texts.push(text);
        addrs.push(BASE_ADDR + i);
    }

    let schema = Arc::new(arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("text", arrow_schema::DataType::Utf8, false),
        arrow_schema::Field::new("_rowaddr", arrow_schema::DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(arrow_array::StringArray::from(texts)),
            Arc::new(arrow_array::UInt64Array::from(addrs)),
        ],
    )?;
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        futures::stream::iter(vec![Ok(batch)]),
    ));
    let mut builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .base_tokenizer("simple".to_string())
            .lower_case(true),
    );
    builder.update(stream, store.as_ref(), None).await?;

    let index = InvertedIndex::load(store, None, &cache).await?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));

    for (singleton_term, slop, expect_addr) in [
        ("rarehit", 0u32, Some(BASE_ADDR + 20)),
        ("rareslop", 0u32, None),
        ("rareslop", 1u32, Some(BASE_ADDR + 60)),
        ("raresuffix", 0u32, Some(BASE_ADDR + 90)),
        ("raremiss", 1u32, None),
    ] {
        let tokens = Tokens::new(
            vec!["common".to_owned(), singleton_term.to_owned()],
            DocType::Text,
        );
        let base_params = FtsSearchParams::new().with_phrase_slop(Some(slop));
        let prepared = Arc::new(
            crate::scalar::inverted::prepare_bm25_query_with_operator(
                std::slice::from_ref(&index),
                tokens,
                &base_params,
                Operator::And,
                None,
                None,
            )
            .await?,
        );
        let oracle = index
            .bm25_search_prepared_after(
                prepared.clone(),
                Arc::new(base_params.clone().with_limit(None)),
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                None,
            )
            .await?;
        let oracle_bits: Vec<(u64, u32)> = oracle.iter().map(|&(a, s)| (a, s.to_bits())).collect();
        assert_eq!(
            oracle.first().map(|&(a, _)| a),
            expect_addr,
            "term={singleton_term} slop={slop}"
        );

        // Pass an explicit cursor whose score is strictly higher than the singleton hit
        // and whose `_rowaddr` straddles the partition, forcing `search.rs` cursor pruning
        // to extract `PostingSeed`s and reconstruct `SharedStream` singleton iterators
        // across both Phase A (suffix) and Phase B (prefix).
        let cursor = Some(FtsSearchAfter::new(100.0, BASE_ADDR + 80));
        let paged = index
            .bm25_search_prepared_after_with_memory(
                prepared,
                Arc::new(base_params.with_limit(Some(4))),
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                cursor,
                1.0,
                None,
                Some(pool.clone()),
                FtsSearchMemory::for_pool(&pool),
            )
            .await?;
        let paged_bits: Vec<(u64, u32)> =
            paged.rows.iter().map(|&(a, s)| (a, s.to_bits())).collect();
        assert_eq!(
            paged_bits, oracle_bits,
            "cursor pagination parity failed for term={singleton_term} slop={slop}"
        );
        drop(paged);
        assert_eq!(pool.reserved(), 0);
    }

    Ok(())
}
