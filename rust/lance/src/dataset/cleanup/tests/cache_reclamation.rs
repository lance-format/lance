// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

/// Every commit inserts version-scoped entries into the session's metadata
/// cache (the manifest and its transaction) and, for stable row ids, the
/// index cache. Nothing evicted them for versions cleanup had already made
/// unreachable on disk, so a long-running writer sharing one `Session`
/// across many commits saw these caches grow roughly linearly with commit
/// count -- looking like a memory leak even though every entry was
/// legitimately referenced.
///
/// This test commits through writer handles with no reloads, so the entries
/// under test are exactly the ones `record_successful_commit` inserted,
/// keyed by the e-tag the commit handler returned. It asserts a stale
/// version's `ManifestKey` and `ManifestTransactionKey` entries are
/// resident before cleanup, gone after it, and that the surviving
/// version's entries are untouched. Cleanup rebuilds those keys from the
/// manifest listing's e-tag, so these exact-key assertions also pin the
/// writer's e-tag and the listing's e-tag to the same value: if they ever
/// disagree, the eviction misses and the stale assertions fail.
#[tokio::test]
async fn cleanup_evicts_stale_version_caches() {
    use crate::session::Session;
    use crate::session::caches::{ManifestKey, ManifestTransactionKey};

    let dataset_path = "shared-memory://cleanup_cache_reclamation";
    // Large capacity so nothing is evicted by the normal capacity-based
    // policy during this test -- any shrinkage we observe must come from
    // cleanup's explicit invalidation, not incidental LRU eviction.
    let session = Arc::new(Session::new(
        1 << 30,
        1 << 30,
        Arc::new(ObjectStoreRegistry::default()),
    ));

    // v1: create the dataset through a writer handle, kept alive so the
    // stale keys can be rebuilt from the location the commit returned.
    let stale_writer = Dataset::write(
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
    assert!(
        stale_writer.table_state.manifest_location.e_tag.is_some(),
        "precondition: shared-memory manifests carry e-tags, which the exact-key assertions need"
    );

    // v2-v5: appends through fresh writer handles. No reload happens, so
    // every metadata-cache entry came from a writer insert.
    const TOTAL_VERSIONS: u64 = 5;
    let mut dataset = stale_writer.clone();
    for _ in 1..TOTAL_VERSIONS {
        dataset = Dataset::write(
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

    let state = &dataset.table_state;
    let cache = &state.metadata_cache;
    let stale_keys = (
        ManifestKey {
            version: 1,
            e_tag: stale_writer.table_state.manifest_location.e_tag.as_deref(),
        },
        ManifestTransactionKey::new(
            &state.object_store,
            &stale_writer.table_state.manifest_location,
        )
        .expect("shared-memory manifests carry e-tags, which the exact-key assertions need"),
    );
    let live_keys = (
        ManifestKey {
            version: TOTAL_VERSIONS,
            e_tag: state.manifest_location.e_tag.as_deref(),
        },
        ManifestTransactionKey::new(&state.object_store, &state.manifest_location)
            .expect("shared-memory manifests carry e-tags, which the exact-key assertions need"),
    );
    assert!(
        cache.get_with_key(&stale_keys.0).await.is_some(),
        "precondition: the writer-inserted v1 manifest must be resident for the reclamation claim to be observable"
    );
    assert!(
        cache.get_with_key(&stale_keys.1).await.is_some(),
        "precondition: the writer-inserted v1 transaction must be resident for the reclamation claim to be observable"
    );
    assert!(cache.get_with_key(&live_keys.0).await.is_some());
    assert!(cache.get_with_key(&live_keys.1).await.is_some());

    let expected_rows = dataset.count_rows(None).await.unwrap();
    cleanup_old_versions(
        &dataset,
        CleanupPolicy {
            before_version: Some(TOTAL_VERSIONS),
            ..Default::default()
        },
    )
    .await
    .unwrap();

    assert!(
        cache.get_with_key(&stale_keys.0).await.is_none(),
        "the writer-inserted v1 manifest must be reclaimed by cleanup"
    );
    assert!(
        cache.get_with_key(&stale_keys.1).await.is_none(),
        "the writer-inserted v1 transaction must be reclaimed by cleanup"
    );
    // The surviving version's entries must stay: evicting stale versions
    // must not touch live entries.
    assert!(
        cache.get_with_key(&live_keys.0).await.is_some(),
        "cleanup must not evict the live version's manifest"
    );
    assert!(
        cache.get_with_key(&live_keys.1).await.is_some(),
        "cleanup must not evict the live version's transaction"
    );

    // The surviving dataset must still be fully readable after the
    // invalidation.
    let dataset = DatasetBuilder::from_uri(dataset_path)
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    assert_eq!(dataset.version().version, TOTAL_VERSIONS);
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
