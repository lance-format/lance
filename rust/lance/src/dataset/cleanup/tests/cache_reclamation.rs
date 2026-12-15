// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

/// Regression test for https://github.com/lance-format/lance/issues/1983.
///
/// Every commit inserts new version-scoped entries into the session's
/// metadata/index caches (manifests, transactions, row id indexes, and
/// index metadata are all keyed by version). Nothing evicted them for
/// versions cleanup had already made unreachable on disk, so a
/// long-running writer sharing one `Session` across many commits saw
/// these caches grow roughly linearly with commit count -- looking like a
/// memory leak even though every entry was legitimately referenced.
///
/// This test writes many versions under one shared `Session`, including a
/// real vector index build and a later `optimize_indices()` call so the
/// index cache (not just the metadata cache) accumulates version-keyed
/// entries the way production code populates them, runs cleanup to retain
/// only the latest version, and asserts that the metadata cache shrinks
/// because the stale versions' entries were invalidated. The index cache is
/// asserted unchanged: index-metadata listings are deliberately kept, since
/// an already-open handle can still commit an index over a cleaned-up
/// version by re-reading them through the conflict resolver.
#[tokio::test]
async fn cleanup_evicts_stale_version_caches() {
    use crate::session::Session;
    use lance_index::optimize::OptimizeOptions;

    let dataset_path = "shared-memory://cleanup_cache_reclamation";
    // Large capacity so nothing is evicted by the normal capacity-based
    // policy during this test -- any shrinkage we observe must come from
    // cleanup's explicit invalidation, not incidental LRU eviction.
    let session = Arc::new(Session::new(
        1 << 30,
        1 << 30,
        Arc::new(ObjectStoreRegistry::default()),
    ));

    // v1: create the dataset.
    Dataset::write(
        some_batch(),
        dataset_path,
        Some(WriteParams {
            session: Some(session.clone()),
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // v2: build a vector index -- a real, separate commit whose
    // transaction carries non-empty index metadata, inserting a genuine
    // `IndexMetadataKey` entry into the index cache.
    let mut dataset = DatasetBuilder::from_uri(dataset_path)
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    let index_params = VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 5);
    dataset
        .create_index(
            &["indexable"],
            IndexType::Vector,
            Some("some_index".to_owned()),
            &index_params,
            false,
        )
        .await
        .unwrap();

    // v3-v5: appends. These don't touch the index, so they only add
    // metadata-cache entries (matching most of production traffic).
    const NUM_APPENDS_BEFORE_OPTIMIZE: usize = 3;
    for _ in 0..NUM_APPENDS_BEFORE_OPTIMIZE {
        Dataset::write(
            some_batch(),
            dataset_path,
            Some(WriteParams {
                session: Some(session.clone()),
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }

    // v6: fold the newly-appended, unindexed fragments into the index.
    // Another real commit with non-empty index metadata -- a second,
    // distinct `IndexMetadataKey` entry, at a version that will itself
    // become stale once more commits follow.
    let mut dataset = DatasetBuilder::from_uri(dataset_path)
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    // v7-v11: more appends, so v1-v6 are all old by the time cleanup runs.
    const NUM_APPENDS_AFTER_OPTIMIZE: usize = 5;
    for _ in 0..NUM_APPENDS_AFTER_OPTIMIZE {
        Dataset::write(
            some_batch(),
            dataset_path,
            Some(WriteParams {
                session: Some(session.clone()),
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }

    let dataset = DatasetBuilder::from_uri(dataset_path)
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    let expected_rows = dataset.count_rows(None).await.unwrap();

    let metadata_before = session.metadata_cache_stats().await;
    let index_before = session.index_cache_stats().await;
    cleanup_old_versions(
        &dataset,
        CleanupPolicy {
            before_version: Some(11),
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let metadata_after = session.metadata_cache_stats().await;
    let index_after = session.index_cache_stats().await;
    assert_lt!(metadata_after.num_entries, metadata_before.num_entries);
    // Index-metadata listings survive cleanup on purpose: they are the last
    // copy a live handle can rebase an index commit over. The row id index
    // entries, which are reclaimed, are covered by
    // `cleanup_reclaims_stale_row_id_index_entries`.
    assert_eq!(index_after.num_entries, index_before.num_entries);

    // The surviving dataset must still be fully readable after the
    // invalidation: evicting stale versions must not touch live entries.
    let dataset = DatasetBuilder::from_uri(dataset_path)
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    assert_eq!(dataset.version().version, 11);
    assert_eq!(dataset.count_rows(None).await.unwrap(), expected_rows);
}

#[rstest]
#[tokio::test]
async fn cleanup_reclaims_only_expired_manifest_transactions(
    #[values(false, true)] delete_unverified: bool,
) {
    use crate::session::caches::ManifestTransactionKey;

    let uri = format!("shared-memory://cleanup_transactions_{delete_unverified}");
    let mut writer = Dataset::write(some_batch(), &uri, None).await.unwrap();
    writer.append(some_batch(), None).await.unwrap();
    // Resolve both generations through storage, since a writer may lack the listing ETag.
    let old = DatasetBuilder::from_uri(&uri)
        .with_session(writer.session.clone())
        .with_version(1)
        .load()
        .await
        .unwrap();
    let live = DatasetBuilder::from_uri(&uri)
        .with_session(writer.session.clone())
        .load()
        .await
        .unwrap();
    let state = &live.table_state;
    let cache = &state.metadata_cache;
    let old_key =
        ManifestTransactionKey::new(&state.object_store, old.manifest_location()).unwrap();
    let live_key =
        ManifestTransactionKey::new(&state.object_store, live.manifest_location()).unwrap();
    let old_txn = old.read_transaction().await.unwrap().unwrap();
    let live_txn = live.read_transaction().await.unwrap().unwrap();
    assert_eq!(
        cache.get_with_key(&old_key).await.unwrap().uuid,
        old_txn.uuid
    );
    assert_eq!(
        cache.get_with_key(&live_key).await.unwrap().uuid,
        live_txn.uuid
    );

    let cleanup = live.cleanup(expire_below(2, delete_unverified));
    assert_eq!(cleanup.explain().await.unwrap().stats.old_versions, 1);
    assert!(cache.get_with_key(&old_key).await.is_some());
    assert_eq!(cleanup.execute().await.unwrap().old_versions, 1);
    assert!(cache.get_with_key(&old_key).await.is_none());
    assert_eq!(
        cache.get_with_key(&live_key).await.unwrap().uuid,
        live_txn.uuid
    );
    assert_eq!(
        live.read_transaction().await.unwrap().unwrap().uuid,
        live_txn.uuid
    );
}

/// The row id index lives in the dataset's *index* cache (its insertion path,
/// `get_row_id_index_with`, passes `&dataset.index_cache`), so cleanup must
/// invalidate it there. Invalidation that still targeted the metadata cache
/// would compile but leave every entry resident until capacity eviction.
///
/// A positive lookup before cleanup distinguishes "cached and reclaimed" from
/// "never cached": without it, a store that supplied no e-tags would make the
/// entries private and the test would pass vacuously.
#[tokio::test]
async fn cleanup_reclaims_stale_row_id_index_entries() {
    use crate::dataset::rowids::get_row_id_index_with;
    use crate::session::Session;
    use crate::session::index_caches::RowIdIndexKey;

    let dataset_path = "shared-memory://cleanup_row_id_index_reclamation";
    // Large capacity so nothing is evicted by the normal capacity-based
    // policy during this test -- any shrinkage we observe must come from
    // cleanup's explicit invalidation, not incidental LRU eviction.
    let session = Arc::new(Session::new(
        1 << 30,
        1 << 30,
        Arc::new(ObjectStoreRegistry::default()),
    ));

    // v1: create the dataset with stable row ids, so lookups populate
    // row-id-index entries keyed by manifest version.
    Dataset::write(
        some_batch(),
        dataset_path,
        Some(WriteParams {
            session: Some(session.clone()),
            mode: WriteMode::Create,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Populate both `with_deletions` variants for v1 through a pinned
    // old-version handle, the same path real readers take.
    let old_dataset = DatasetBuilder::from_uri(dataset_path)
        .with_session(session.clone())
        .with_version(1)
        .load()
        .await
        .unwrap();
    let v1_e_tag = old_dataset
        .table_state
        .manifest_location
        .e_tag
        .clone()
        .expect("shared-memory manifests carry e-tags, which the row id index needs to be shared");
    let index_with_deletions = get_row_id_index_with(&old_dataset, true)
        .await
        .unwrap()
        .expect("a stable-row-id dataset has a row id index");
    let index_without_deletions = get_row_id_index_with(&old_dataset, false)
        .await
        .unwrap()
        .expect("a stable-row-id dataset has a row id index");
    drop(index_with_deletions);
    drop(index_without_deletions);
    drop(old_dataset);

    let key_for = |with_deletions: bool| RowIdIndexKey {
        version: 1,
        with_deletions,
        e_tag: Some(v1_e_tag.as_str()),
    };
    let dataset = DatasetBuilder::from_uri(dataset_path)
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    assert!(
        dataset
            .index_cache
            .get_with_key(&key_for(true))
            .await
            .is_some(),
        "precondition: v1's row id index must be resident in the index cache for the reclamation claim to be observable"
    );
    assert!(
        dataset
            .index_cache
            .get_with_key(&key_for(false))
            .await
            .is_some(),
        "precondition: v1's deletions-free row id index must be resident in the index cache for the reclamation claim to be observable"
    );

    // v2: more appends so v1 is stale by cleanup's policy.
    for _ in 0..3 {
        Dataset::write(
            some_batch(),
            dataset_path,
            Some(WriteParams {
                session: Some(session.clone()),
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }

    let dataset = DatasetBuilder::from_uri(dataset_path)
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    let expected_rows = dataset.count_rows(None).await.unwrap();
    cleanup_old_versions(
        &dataset,
        CleanupPolicy {
            before_version: Some(4),
            ..Default::default()
        },
    )
    .await
    .unwrap();

    assert!(
        dataset
            .index_cache
            .get_with_key(&key_for(true))
            .await
            .is_none(),
        "v1's row id index must be reclaimed from the index cache by cleanup"
    );
    assert!(
        dataset
            .index_cache
            .get_with_key(&key_for(false))
            .await
            .is_none(),
        "v1's deletions-free row id index must be reclaimed from the index cache by cleanup"
    );

    // The surviving dataset must still be fully readable after the
    // invalidation: evicting stale versions must not touch live entries.
    let dataset = DatasetBuilder::from_uri(dataset_path)
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    assert_eq!(dataset.version().version, 4);
    assert_eq!(dataset.count_rows(None).await.unwrap(), expected_rows);
}
