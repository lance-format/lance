// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::mem_wal::DatasetMemWalExt;
use crate::index::DatasetIndexExt;
use arrow_array::{ArrayRef, Int32Array, StructArray};
use lance_core::FenceReason;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_table::format::{IndexMetadata, Manifest, Transaction};
use lance_table::io::commit::{
    CommitError, CommitHandler, ManifestLocation, ManifestNamingScheme, ManifestWriter,
};
use object_store::ObjectStoreExt;

/// Stand in for a registry that resolves an already committed, unlisted manifest.
#[derive(Debug)]
struct RegisteredLatest(Option<ManifestLocation>);

#[lance_derive::async_trait]
impl CommitHandler for RegisteredLatest {
    async fn resolve_latest_location(
        &self,
        base: &Path,
        _store: &ObjectStore,
    ) -> Result<ManifestLocation> {
        self.0.clone().ok_or_else(|| {
            Error::dataset_not_found(
                base.to_string(),
                "test registry has no latest manifest".into(),
            )
        })
    }

    async fn commit(
        &self,
        _manifest: &mut Manifest,
        _indices: Option<Vec<IndexMetadata>>,
        _base: &Path,
        _store: &ObjectStore,
        _writer: ManifestWriter,
        _scheme: ManifestNamingScheme,
        _transaction: Option<Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        panic!("test registry is read-only");
    }
}

#[derive(Clone, Copy)]
enum Base {
    Plain,
    UnlistedLatest,
    Branch,
    MissingLatest,
}

#[rstest]
#[case::plain(Base::Plain, false)]
#[case::unlisted_latest(Base::UnlistedLatest, false)]
#[case::indexed_retry_with_unlisted_latest(Base::UnlistedLatest, true)]
#[case::named_branch(Base::Branch, false)]
#[case::handler_failure(Base::MissingLatest, false)]
#[tokio::test]
async fn stale_owner_cannot_publish_lossy_generation(#[case] base: Base, #[case] retry: bool) {
    let mut fixture = Fixture::new(blob_row(90, b"base")).await;
    let root_uri = fixture.uri.clone();
    if matches!(base, Base::Branch) {
        fixture.dataset = fixture
            .dataset
            .create_branch("ingest", 1, None)
            .await
            .unwrap();
        fixture.uri = fixture.dataset.uri().to_string();
        fixture.base = fixture.dataset.branch_location().path;
    }
    if retry {
        fixture
            .dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".to_string()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }
    fixture
        .dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();
    let mut stale = fixture.dataset.clone();
    fixture
        .dataset
        .add_columns(
            NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![Field::new(
                "note",
                DataType::Utf8,
                true,
            )]))),
            None,
            None,
        )
        .await
        .unwrap();
    if matches!(base, Base::Branch) {
        assert!(
            Dataset::open(&root_uri)
                .await
                .unwrap()
                .schema()
                .field("note")
                .is_none()
        );
        assert!(
            Dataset::open(&fixture.uri)
                .await
                .unwrap()
                .schema()
                .field("note")
                .is_some()
        );
    }
    if matches!(base, Base::UnlistedLatest | Base::MissingLatest) {
        let handler = if matches!(base, Base::UnlistedLatest) {
            let mut location = fixture.dataset.manifest_location().clone();
            let unlisted = fixture
                .base
                .clone()
                .join("_versions")
                .join("registry.manifest-invisible");
            fixture
                .store
                .inner
                .rename(&location.path, &unlisted)
                .await
                .unwrap();
            location.path = unlisted;
            location.e_tag = None;
            let handler = Arc::new(RegisteredLatest(Some(location)));
            assert!(
                Dataset::open(&fixture.uri)
                    .await
                    .unwrap()
                    .schema()
                    .field("note")
                    .is_none()
            );
            fixture.dataset = DatasetBuilder::from_uri(&fixture.uri)
                .with_commit_handler(handler.clone())
                .load()
                .await
                .unwrap();
            assert!(fixture.dataset.schema().field("note").is_some());
            handler
        } else {
            Arc::new(RegisteredLatest(None))
        };
        stale = DatasetBuilder::from_uri(&fixture.uri)
            .with_version(stale.version().version)
            .with_commit_handler(handler)
            .load()
            .await
            .unwrap();
    }

    let shard = fixture.config.shard_id;
    let first = fixture
        .dataset
        .mem_wal_writer_builder(shard)
        .with_full_config(fixture.config.clone())
        .open()
        .await
        .unwrap();
    fixture.config.dir_id = first.config().dir_id.clone();
    first
        .put(vec![with_note(1, b"packed", "note", "keep")])
        .await
        .unwrap();
    let wal = first.wal_flusher.wal_appender().wal_entry_path(1);
    let wal_before = fixture.store.read_one_all(&wal).await.unwrap();
    let target = fixture.target(1).await;
    drop(first);

    let old = stale
        .mem_wal_writer_builder(shard)
        .with_full_config(fixture.config.clone())
        .open()
        .await
        .unwrap();
    if retry {
        fixture.stage_legacy_generation(&old, &target, true).await;
    }
    let file = fixture
        .data_dir(&target)
        .join(target.data_file_name.as_str());
    let file_before = if retry {
        Some(fixture.store.read_one_all(&file).await.unwrap())
    } else {
        None
    };
    let sidecars = blob_sidecars(&fixture.store, &fixture.data_dir(&target)).await;
    assert_eq!(sidecars.len(), 1);
    let blob_before = fixture.store.read_one_all(&sidecars[0]).await.unwrap();
    let before = fixture.manifest().await;
    let outcome = old.close().await;
    let after = fixture.manifest().await;
    let Err(error) = outcome else {
        panic!(
            "stale snapshot published generation {} and advanced replay cursor to {}",
            after.current_generation, after.replay_after_wal_entry_position
        );
    };
    let expected = if matches!(base, Base::MissingLatest) {
        "test registry has no latest manifest"
    } else {
        "would lose replayed row values"
    };
    assert_eq!(error.fence_reason(), Some(FenceReason::PersistenceFailure));
    assert!(error.to_string().contains(expected), "{error}");
    assert_eq!(before.current_generation, after.current_generation);
    assert_eq!(
        before.replay_after_wal_entry_position,
        after.replay_after_wal_entry_position
    );
    assert!(after.sstables.is_empty());
    assert_eq!(fixture.store.read_one_all(&wal).await.unwrap(), wal_before);
    assert_eq!(
        blob_sidecars(&fixture.store, &fixture.data_dir(&target)).await,
        sidecars
    );
    assert_eq!(
        fixture.store.read_one_all(&sidecars[0]).await.unwrap(),
        blob_before
    );

    let generation_uri = fixture.generation_uri(&target.generation_dir);
    let latest = fixture
        .dataset
        .mem_wal_writer_builder(shard)
        .with_full_config(fixture.config.clone())
        .open()
        .await
        .unwrap();
    if let Some(bytes) = file_before {
        assert_eq!(fixture.store.read_one_all(&file).await.unwrap(), bytes);
        assert_eq!(
            Dataset::open(&generation_uri)
                .await
                .unwrap()
                .version()
                .version,
            1
        );
        assert!(
            latest
                .close()
                .await
                .unwrap_err()
                .to_string()
                .contains("would lose replayed row values")
        );
        let after_retry = fixture.manifest().await;
        assert_eq!(
            before.replay_after_wal_entry_position,
            after_retry.replay_after_wal_entry_position
        );
        assert!(after_retry.sstables.is_empty());
    } else {
        assert!(!fixture.store.exists(&file).await.unwrap());
        assert!(matches!(
            Dataset::open(&generation_uri).await,
            Err(Error::DatasetNotFound { .. })
        ));
        latest.close().await.unwrap();
        let published = fixture.manifest().await;
        assert_eq!(published.sstables.len(), 1);
        assert_eq!(published.sstables[0].path, target.generation_dir);
        assert_eq!(published.current_generation, before.current_generation + 1);
        assert!(published.replay_after_wal_entry_position > before.replay_after_wal_entry_position);
        let generation = Arc::new(Dataset::open(&generation_uri).await.unwrap());
        let mut scan = generation.scan();
        scan.project(&["note"]).unwrap();
        assert_eq!(
            scan.try_into_batch().await.unwrap()["note"]
                .as_string::<i32>()
                .value(0),
            "keep"
        );
        let blobs = generation
            .take_blobs_by_indices(&[0], "blob")
            .await
            .unwrap();
        assert_eq!(
            blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"packed"
        );
    }
}

#[rstest]
#[case::new_file(None, false)]
#[case::reserved_file(Some(false), false)]
#[case::inner_manifest(Some(true), false)]
#[case::inner_manifest_before_drop(Some(true), true)]
#[tokio::test]
async fn stale_owner_can_publish_after_a_non_key_column_drop(
    #[case] has_manifest: Option<bool>,
    #[case] is_staged_before_drop: bool,
    #[values(false, true)] is_nested: bool,
) {
    let row = |id, blob, note| {
        if is_nested {
            let children = vec![
                (
                    Arc::new(Field::new("retained", DataType::Int32, false)),
                    Arc::new(Int32Array::from(vec![id])) as ArrayRef,
                ),
                (
                    Arc::new(Field::new("note", DataType::Utf8, false)),
                    Arc::new(StringArray::from(vec![note])) as ArrayRef,
                ),
            ];
            with_column(
                blob_row(id, blob),
                "info",
                Arc::new(StructArray::from(children)),
            )
        } else {
            with_note(id, blob, "note", note)
        }
    };
    let mut fixture = Fixture::new(row(90, b"base".as_slice(), "base")).await;
    fixture
        .dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();
    let stale = fixture.dataset.clone();
    let shard = fixture.config.shard_id;
    let first = stale
        .mem_wal_writer_builder(shard)
        .with_full_config(fixture.config.clone())
        .open()
        .await
        .unwrap();
    fixture.config.dir_id = first.config().dir_id.clone();
    first
        .put(vec![row(1, b"packed".as_slice(), "keep")])
        .await
        .unwrap();
    let target = fixture.target(1).await;
    drop(first);
    if is_staged_before_drop {
        let owner = fixture.open(&fixture.dataset).await;
        fixture.fail_close(owner, true).await;
    }
    let dropped = if is_nested { "info.note" } else { "note" };
    fixture.dataset.drop_columns(&[dropped]).await.unwrap();

    let generation_uri = fixture.generation_uri(&target.generation_dir);
    let data_file = fixture
        .data_dir(&target)
        .join(target.data_file_name.as_str());
    let staged = if let Some(has_manifest) = has_manifest {
        if !is_staged_before_drop {
            let latest = fixture.open(&fixture.dataset).await;
            fixture.fail_close(latest, has_manifest).await;
        }
        assert_eq!(Dataset::open(&generation_uri).await.is_ok(), has_manifest);
        Some(fixture.store.read_one_all(&data_file).await.unwrap())
    } else {
        None
    };
    let before = fixture.manifest().await;
    assert!(before.sstables.is_empty());
    assert_eq!(before.replay_after_wal_entry_position, 0);
    let snapshot = if is_staged_before_drop {
        &fixture.dataset
    } else {
        &stale
    };
    snapshot
        .mem_wal_writer_builder(shard)
        .with_full_config(fixture.config.clone())
        .open()
        .await
        .unwrap()
        .close()
        .await
        .unwrap();

    let manifest = fixture.manifest().await;
    assert_eq!(manifest.sstables.len(), 1);
    assert_eq!(manifest.sstables[0].path, target.generation_dir);
    assert!(manifest.replay_after_wal_entry_position > before.replay_after_wal_entry_position);
    let generation = Arc::new(Dataset::open(&generation_uri).await.unwrap());
    if let Some(staged) = staged {
        assert_eq!(
            generation.schema().field(dropped).is_some(),
            is_staged_before_drop
        );
        assert_eq!(
            fixture.store.read_one_all(&data_file).await.unwrap(),
            staged
        );
    }
    if is_nested {
        let mut scan = generation.scan();
        scan.project(&["info"]).unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        assert_eq!(
            batch["info"]
                .as_struct()
                .column_by_name("retained")
                .unwrap()
                .as_primitive::<Int32Type>()
                .value(0),
            1
        );
    }
    let blobs = generation
        .take_blobs_by_indices(&[0], "blob")
        .await
        .unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"packed"
    );
}
