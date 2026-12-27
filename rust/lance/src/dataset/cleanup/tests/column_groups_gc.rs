// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! WP7a: base-aware reference protection, orphan grace and explicit cleanup
//! for the scheme-B column-group layout.
//!
//! These tests exercise the cleanup side of the A1 rules: references collected
//! from definitions/refs/group objects protect group objects and indices on
//! every base, missing evidence fails closed, and unknown objects are only
//! reclaimed with age or an explicit `delete_unverified` request.

use super::*;
use crate::dataset::CommitBuilder;
use crate::dataset::{
    ColumnGroupKey, ColumnGroupMode, ColumnGroupSpec, ColumnGroupWriteMode, NewColumnTransform,
};
use lance_table::format::IndexFile;
use lance_table::transaction::action::{
    Action, AddIndexSegment, AddIndexSegmentParts, CompositeOperation, DropIndex, FieldRef, Ref,
    UserStep,
};
use std::collections::BTreeSet;
use std::path::Path as StdPath;
use std::time::{Duration as StdDuration, UNIX_EPOCH};

fn grouped_batch() -> RecordBatch {
    arrow_array::record_batch!(
        ("id", Int32, [1, 2, 3]),
        ("label", Utf8, ["a", "b", "c"]),
        ("value", Int32, [10, 20, 30])
    )
    .unwrap()
}

async fn write_root_grouped(uri: &str) -> Dataset {
    let batch = grouped_batch();
    let params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(1),
        skip_auto_cleanup: true,
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(params),
    )
    .await
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
}

async fn write_base_grouped(uri: &str, base: &str) -> Dataset {
    let batch = grouped_batch();
    let params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(1),
        initial_bases: Some(vec![BasePath::new(1, base.to_string(), None, false)]),
        skip_auto_cleanup: true,
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(params),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("base_only".into(), "id".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "base_group".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["base_only".to_string()],
                base_id: Some(1),
            },
        )
        .await
        .unwrap();
    dataset
}

fn files_under(root: &StdPath) -> BTreeSet<String> {
    fn walk(dir: &StdPath, root: &StdPath, out: &mut BTreeSet<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, root, out);
            } else if let Ok(relative) = path.strip_prefix(root) {
                out.insert(relative.to_string_lossy().into_owned());
            }
        }
    }
    let mut out = BTreeSet::new();
    walk(root, root, &mut out);
    out
}

fn dir_has_files(dir: &StdPath) -> bool {
    std::fs::read_dir(dir)
        .map(|mut entries| entries.next().is_some())
        .unwrap_or(false)
}

fn set_mtime(path: &StdPath, seconds_since_epoch: u64) {
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_times(
        std::fs::FileTimes::new()
            .set_modified(UNIX_EPOCH + StdDuration::from_secs(seconds_since_epoch)),
    )
    .unwrap();
}

fn group_owned_index_action(uuid: Uuid, group_id: u32, fragment_id: u64, file_len: u64) -> Action {
    Action::AddIndexSegment(
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            uuid,
            name: "root_owned_idx".into(),
            fields: vec![FieldRef::Committed(0)],
            covering_fields: Vec::new(),
            index_details: Some(
                prost_types::Any::from_msg(&lance_index::pbold::BTreeIndexDetails::default())
                    .unwrap()
                    .into(),
            ),
            index_version: 1,
            covered_fragments: Some(vec![Ref::Committed(fragment_id)]),
            files: vec![IndexFile {
                path: "index.idx".into(),
                size_bytes: file_len,
                file_metadata_size_bytes: None,
                digest: Some(vec![0x41; 32]),
            }],
            base: None,
            column_group: Some(Ref::Committed(u64::from(group_id))),
            created_at: None,
            dataset_version: None,
            clustering_id: None,
            metadata: Default::default(),
            data_change: false,
            minor_version: 0,
        })
        .unwrap(),
    )
}

/// A root group's co-located index is stored in the group object, not the root
/// index section. Cleanup must still protect its `_indices/<uuid>/` directory
/// while the group references it, and reclaim it once it is dropped.
#[tokio::test]
async fn root_group_owned_index_is_protected_until_dropped() {
    let temp = TempStrDir::default();
    let uri = temp.as_str();
    let dataset = write_root_grouped(uri).await;
    let group_id = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.field_ids.contains(&0))
        .expect("field 0 must belong to a group")
        .group_id;
    let fragment_id = dataset.manifest().fragments[0].id;

    let index_uuid = Uuid::new_v4();
    let index_dir = StdPath::new(uri)
        .join("_indices")
        .join(index_uuid.to_string());
    std::fs::create_dir_all(&index_dir).unwrap();
    let index_file = index_dir.join("index.idx");
    std::fs::write(&index_file, b"root-group-index").unwrap();

    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "add_root_group_index",
            vec![group_owned_index_action(
                index_uuid,
                group_id,
                fragment_id,
                b"root-group-index".len() as u64,
            )],
        )])),
        None,
    );
    let committed = CommitBuilder::new(Arc::new(dataset))
        .with_experimental_composite_operations(true)
        .execute(transaction)
        .await
        .unwrap();

    // Precondition: the index is owned by the group and stored at the root;
    // the root index section does not name it.
    let owned = committed
        .load_indices_by_name("root_owned_idx")
        .await
        .unwrap();
    assert_eq!(owned.len(), 1);
    assert_eq!(owned[0].column_group_id, Some(group_id));
    assert_eq!(owned[0].base_id, None);
    let reference = committed
        .manifest()
        .column_manifests
        .iter()
        .find(|reference| reference.group_id == group_id)
        .expect("group reference");
    assert_eq!(reference.has_indices, Some(true));

    // Aggressive cleanup (delete_unverified) must keep the referenced index.
    let current = committed.version_id();
    let policy = CleanupPolicy {
        before_version: Some(current),
        delete_unverified: true,
        ..Default::default()
    };
    committed.cleanup(policy).execute().await.unwrap();
    assert!(
        index_file.exists(),
        "a root group-owned index referenced by the current group object must survive cleanup"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), current);
    assert_eq!(
        reopened
            .load_indices_by_name("root_owned_idx")
            .await
            .unwrap()
            .len(),
        1
    );

    // Dropping the group-owned index drops the reference; the next cleanup
    // reclaims the directory through the verified-expired path.
    let drop_txn = Transaction::new(
        reopened.manifest.version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "drop_root_group_index",
            vec![Action::DropIndex(
                DropIndex::try_new("root_owned_idx").unwrap(),
            )],
        )])),
        None,
    );
    let dropped = CommitBuilder::new(Arc::new(reopened))
        .with_experimental_composite_operations(true)
        .execute(drop_txn)
        .await
        .unwrap();
    let after_drop = dropped.version_id();
    dropped
        .cleanup(CleanupPolicy {
            before_version: Some(after_drop),
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    assert!(
        !index_file.exists(),
        "the dropped root group-owned index directory should be reclaimed"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), after_drop);
    assert!(
        reopened
            .load_indices_by_name("root_owned_idx")
            .await
            .unwrap()
            .is_empty()
    );
}

/// A missing group object of a retained (or retained-by-history) old manifest
/// is not proof that its objects are unreferenced. Cleanup must abort without
/// deleting anything instead of skipping the manifest as "removed".
#[tokio::test]
async fn cleanup_refuses_to_skip_a_manifest_whose_group_object_is_missing() {
    let temp = TempStrDir::default();
    let uri = temp.as_str();
    let dataset = write_root_grouped(uri).await;
    let root = StdPath::new(uri);
    let current = dataset.version_id();

    // Delete exactly the group objects of version 1: current refs name the
    // version-2 objects (a different fragment list), so everything else is
    // version 1's.
    let current_refs: BTreeSet<String> = dataset
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| reference.manifest_path.clone())
        .collect();
    let mut removed = 0usize;
    for relative in files_under(root) {
        if !relative.starts_with("_column_manifests/") || current_refs.contains(&relative) {
            continue;
        }
        std::fs::remove_file(root.join(&relative)).unwrap();
        removed += 1;
    }
    assert!(
        removed >= 1,
        "fixture must have version-1 group objects distinct from version 2"
    );
    let before = files_under(root);

    let error = dataset
        .cleanup(CleanupPolicy {
            before_version: Some(current),
            delete_unverified: true,
            ..Default::default()
        })
        .execute()
        .await
        .expect_err("cleanup must not skip a manifest whose group object is missing");
    assert!(
        error.is_not_found() || error.to_string().contains("column-group"),
        "unexpected cleanup error: {error:?}"
    );
    assert_eq!(
        files_under(root),
        before,
        "a failed cleanup must not delete any file"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), current);
    assert_eq!(
        reopened.scan().try_into_batch().await.unwrap().num_rows(),
        6
    );
}

/// Orphan group objects and index-only directories are retained by default and
/// only removed when explicitly requested (`delete_unverified`) or once they
/// age past the existing unverified threshold.
#[tokio::test]
async fn orphan_group_artifacts_need_age_or_explicit_delete_unverified() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let dataset = write_base_grouped(uri, base.as_str()).await;
    let current = dataset.version_id();
    let base_path = StdPath::new(base.as_str());
    let root = StdPath::new(uri);
    let base_manifest_files: BTreeSet<String> = dataset
        .manifest()
        .column_groups
        .iter()
        .filter(|definition| definition.base_id == Some(1))
        .filter_map(|definition| {
            dataset
                .manifest()
                .column_manifests
                .iter()
                .find(|reference| reference.group_id == definition.group_id)
                .map(|reference| reference.manifest_path.clone())
        })
        .collect();
    assert!(
        !base_manifest_files.is_empty(),
        "fixture must place a group object on the data-only base"
    );

    // Young orphans on root and base: an unknown group manifest and an
    // index-only directory that no manifest names.
    let root_orphan = root.join("_column_manifests/zz/root_young.manifest");
    std::fs::create_dir_all(root_orphan.parent().unwrap()).unwrap();
    std::fs::write(&root_orphan, b"root-orphan").unwrap();
    let root_index = root.join("_indices").join(Uuid::new_v4().to_string());
    std::fs::create_dir_all(&root_index).unwrap();
    let root_index_file = root_index.join("index.idx");
    std::fs::write(&root_index_file, b"root-index-orphan").unwrap();

    let base_orphan = base_path.join("_column_manifests/zz/base_young.manifest");
    std::fs::create_dir_all(base_orphan.parent().unwrap()).unwrap();
    std::fs::write(&base_orphan, b"base-orphan").unwrap();
    let base_index = base_path.join(Uuid::new_v4().to_string());
    std::fs::create_dir_all(&base_index).unwrap();
    let base_index_file = base_index.join("index.idx");
    std::fs::write(&base_index_file, b"base-index-orphan").unwrap();

    // Default policy: everything young survives.
    dataset
        .cleanup(CleanupPolicy {
            before_version: Some(current),
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    for path in [
        &root_orphan,
        &root_index_file,
        &base_orphan,
        &base_index_file,
    ] {
        assert!(
            path.exists(),
            "young orphan {} must survive the default policy",
            path.display()
        );
    }
    for relative in &base_manifest_files {
        assert!(
            base_path.join(relative).exists(),
            "referenced base group object {relative} must survive"
        );
    }

    // Explicit cleanup (`delete_unverified`) reclaims the young orphans.
    dataset
        .cleanup(CleanupPolicy {
            before_version: Some(current),
            delete_unverified: true,
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    assert!(!root_orphan.exists());
    assert!(!root_index.exists());
    assert!(!base_orphan.exists());
    assert!(!base_index.exists());
    // References still protect the current group objects, data and index.
    for relative in &base_manifest_files {
        assert!(
            base_path.join(relative).exists(),
            "referenced base group object {relative} must still survive the explicit sweep"
        );
    }
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), current);
    assert_eq!(
        reopened.scan().try_into_batch().await.unwrap().num_rows(),
        3
    );
}

/// Referenced base group objects, base group-owned indices and data files are
/// protected from even an aggressive (`delete_unverified`) cleanup while the
/// current manifest names them.
#[tokio::test]
async fn aggressive_cleanup_keeps_referenced_base_groups_indices_and_data() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let mut dataset = write_base_grouped(uri, base.as_str()).await;
    dataset
        .create_index_on_base(
            &["base_only"],
            IndexType::BTree,
            Some("base_only_idx".into()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    let current = dataset.version_id();
    let base_path = StdPath::new(base.as_str());
    let root = StdPath::new(uri);

    // Every object the current version references must survive, while objects
    // of expired versions are reclaimed in the same pass.
    let mut referenced: Vec<std::path::PathBuf> = Vec::new();
    for definition in &dataset.manifest().column_groups {
        let reference = dataset
            .manifest()
            .column_manifests
            .iter()
            .find(|reference| reference.group_id == definition.group_id)
            .expect("every definition has a reference");
        let directory = match definition.base_id {
            Some(1) => base_path.to_path_buf(),
            None => root.to_path_buf(),
            other => panic!("unexpected group base {other:?}"),
        };
        referenced.push(directory.join(&reference.manifest_path));
    }
    // Index files live in UUID-named directories on the base (and the root
    // `_indices` namespace). Every current index directory file must survive.
    let before_base = files_under(base_path);
    let before_root = files_under(root);
    let index_dir_files: Vec<std::path::PathBuf> = before_base
        .iter()
        .filter(|relative| {
            relative
                .split('/')
                .next()
                .and_then(|name| Uuid::parse_str(name).ok())
                .is_some()
        })
        .map(|relative| base_path.join(relative))
        .chain(
            before_root
                .iter()
                .filter(|relative| relative.starts_with("_indices/"))
                .map(|relative| root.join(relative)),
        )
        .collect();
    assert!(
        index_dir_files
            .iter()
            .any(|path| path.starts_with(base_path) && path.is_file()),
        "fixture must have index files on the base: {index_dir_files:?}"
    );
    referenced.extend(index_dir_files);
    for fragment in dataset.manifest().fragments.iter() {
        for file in &fragment.files {
            let path = match file.base_id {
                Some(1) => base_path.join(&file.path),
                None => root.join("data").join(&file.path),
                other => panic!("unexpected data base {other:?}"),
            };
            referenced.push(path);
        }
    }
    assert!(
        referenced
            .iter()
            .any(|path| path.to_string_lossy().contains("_column_manifests/")),
        "fixture must reference group objects"
    );
    for path in &referenced {
        assert!(
            path.exists(),
            "fixture object {} must exist",
            path.display()
        );
    }

    let policy = CleanupPolicy {
        before_version: Some(current),
        delete_unverified: true,
        ..Default::default()
    };
    let explanation = dataset.cleanup(policy.clone()).explain().await.unwrap();
    let removed = dataset.cleanup(policy).execute().await.unwrap();
    assert_eq!(removed, explanation.stats);

    for path in &referenced {
        assert!(
            path.exists(),
            "referenced object {} must survive aggressive cleanup",
            path.display()
        );
    }
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), current);
    assert_eq!(
        reopened
            .load_indices_by_name("base_only_idx")
            .await
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        reopened.scan().try_into_batch().await.unwrap().num_rows(),
        3
    );
}

/// Orphan grace on a base group object: a young orphan is kept even with
/// `delete_unverified=false`, while an orphan aged past the existing
/// unverified threshold is reclaimed and reported identically by Explain and
/// Execute.
#[tokio::test]
async fn aged_base_group_orphan_is_reclaimed_after_the_grace_period() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let dataset = write_base_grouped(uri, base.as_str()).await;
    let current = dataset.version_id();
    let base_path = StdPath::new(base.as_str());
    let orphan = base_path.join("_column_manifests/zz/aged.manifest");
    std::fs::create_dir_all(orphan.parent().unwrap()).unwrap();
    std::fs::write(&orphan, b"aged-orphan").unwrap();
    // Cleanup now is day 10; the unverified threshold is day 3.
    MockClock::set_system_time(StdDuration::from_secs(10 * 86_400));
    set_mtime(&orphan, 86_400);

    let policy = CleanupPolicy {
        before_version: Some(current),
        ..Default::default()
    };
    let explanation = dataset.cleanup(policy.clone()).explain().await.unwrap();
    assert!(
        explanation.candidate_files.iter().any(|candidate| {
            candidate.path.ends_with("aged.manifest")
                && candidate.kind == CleanupFileKind::GroupManifest
                && candidate.unverified
        }),
        "Explain must list the aged base group orphan: {:?}",
        explanation.candidate_files
    );
    let removed = dataset.cleanup(policy).execute().await.unwrap();
    assert_eq!(removed, explanation.stats);
    assert!(!orphan.exists());
    assert_eq!(Dataset::open(uri).await.unwrap().version_id(), current);
}

/// A publish that fails before submitting the manifest is confirmed
/// `NotPublished`: the group objects it created must be reclaimed (per base),
/// while pre-existing/retained objects are untouched and a later retry works.
#[tokio::test]
async fn failed_publish_reclaims_only_the_group_objects_it_created() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let batch = grouped_batch();
    let params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(1),
        skip_auto_cleanup: true,
        store_params: Some(fixture.os_params()),
        commit_handler: Some(Arc::new(RenameCommitHandler)),
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(params),
    )
    .await
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    let dataset_root = StdPath::new(fixture.tmpdir.as_str()).join("my_db");
    let manifests_dir = dataset_root.join("_column_manifests");
    let before_manifests = files_under(&manifests_dir);
    let before_version = Dataset::open(&fixture.dataset_path)
        .await
        .unwrap()
        .version_id();
    assert!(
        before_manifests.len() >= 3,
        "fixture must have group objects for several groups: {before_manifests:?}"
    );

    // Let the first group-object write succeed and fail the second, so a
    // partial publish has something to reclaim.
    let put_attempts = Arc::new(AtomicUsize::new(0));
    let attempts = put_attempts.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "fail_second_group_object_write",
        Arc::new(move |operation, path| {
            if operation.starts_with("put") && path.as_ref().contains("_column_manifests/") {
                let attempt = attempts.fetch_add(1, Ordering::SeqCst);
                if attempt >= 1 {
                    return Err(Error::io("injected column-group object write failure"));
                }
            }
            Ok(())
        }),
    );

    let mut dataset = fixture.open().await.unwrap();
    let error = dataset
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .expect_err("the injected group-object write failure must fail the commit");
    assert!(
        error
            .to_string()
            .contains("injected column-group object write failure")
            || error.to_string().contains("injected"),
        "unexpected error: {error:?}"
    );
    assert!(
        put_attempts.load(Ordering::SeqCst) >= 2,
        "fixture must have attempted at least two group-object writes"
    );
    let after_manifests = files_under(&manifests_dir);
    assert_eq!(
        after_manifests, before_manifests,
        "a NotPublished publish must reclaim the group object it created and keep every retained object"
    );
    // Retained objects are still readable and the version did not advance.
    let reopened = Dataset::open(&fixture.dataset_path).await.unwrap();
    assert_eq!(reopened.version_id(), before_version);
    assert_eq!(
        reopened.scan().try_into_batch().await.unwrap().num_rows(),
        6
    );

    // A retry after clearing the failure publishes normally and writes the
    // missing group objects again.
    fixture
        .mock_store
        .policy
        .lock()
        .unwrap()
        .clear_before_policy("fail_second_group_object_write");
    let mut retried = fixture.open().await.unwrap();
    retried
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(retried.version_id(), before_version + 1);
    let after_retry = files_under(&manifests_dir);
    assert!(
        after_retry.len() > before_manifests.len(),
        "retry must write the new group objects: before={before_manifests:?} after={after_retry:?}"
    );
}

/// A grouped create that fails while writing its group objects reclaims the
/// objects it created before publication, leaves no visible dataset behind, and
/// a retry succeeds and writes them again.
#[tokio::test]
async fn failed_grouped_create_reclaims_group_objects_it_created() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let batch = grouped_batch();
    let params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(1),
        skip_auto_cleanup: true,
        store_params: Some(fixture.os_params()),
        commit_handler: Some(Arc::new(RenameCommitHandler)),
        ..Default::default()
    };
    let dataset_root = StdPath::new(fixture.tmpdir.as_str()).join("my_db");
    let manifests_dir = dataset_root.join("_column_manifests");

    // Let the first group-object write succeed and fail the second, so the
    // create has one object to reclaim before publication.
    let put_attempts = Arc::new(AtomicUsize::new(0));
    let attempts = put_attempts.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "fail_second_create_group_object_write",
        Arc::new(move |operation, path| {
            if operation.starts_with("put") && path.as_ref().contains("_column_manifests/") {
                let attempt = attempts.fetch_add(1, Ordering::SeqCst);
                if attempt >= 1 {
                    return Err(Error::io("injected column-group object write failure"));
                }
            }
            Ok(())
        }),
    );

    let error = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(params.clone()),
    )
    .await
    .expect_err("the injected group-object write failure must fail the create");
    assert!(
        error.to_string().contains("injected"),
        "unexpected error: {error:?}"
    );
    assert!(
        put_attempts.load(Ordering::SeqCst) >= 2,
        "the fixture must have attempted at least two group-object writes"
    );
    assert!(
        files_under(&manifests_dir).is_empty(),
        "the group object created by the failed create must be reclaimed: {:?}",
        files_under(&manifests_dir)
    );
    assert!(
        fixture.open().await.is_err(),
        "a failed create must not leave a visible dataset behind"
    );

    // A retry after clearing the failure publishes normally and writes the
    // group objects again.
    fixture
        .mock_store
        .policy
        .lock()
        .unwrap()
        .clear_before_policy("fail_second_create_group_object_write");
    let created = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(params),
    )
    .await
    .unwrap();
    assert_eq!(created.version_id(), 1);
    assert_eq!(created.scan().try_into_batch().await.unwrap().num_rows(), 3);
    assert!(
        !files_under(&manifests_dir).is_empty(),
        "the retry must write the group objects"
    );
}

/// A detached commit that fails while writing group objects reclaims only the
/// objects it created; the current version's objects survive, and a retry
/// publishes a detached version that reads correctly.
#[tokio::test]
async fn failed_detached_commit_reclaims_only_group_objects_it_created() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let batch = grouped_batch();
    let create_params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(1),
        skip_auto_cleanup: true,
        store_params: Some(fixture.os_params()),
        commit_handler: Some(Arc::new(RenameCommitHandler)),
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(create_params),
    )
    .await
    .unwrap();
    let dataset = Arc::new(*fixture.open().await.unwrap());
    let dataset_root = StdPath::new(fixture.tmpdir.as_str()).join("my_db");
    let manifests_dir = dataset_root.join("_column_manifests");
    let before_manifests = files_under(&manifests_dir);
    assert!(
        before_manifests.len() >= 3,
        "fixture must have group objects for the root groups: {before_manifests:?}"
    );

    let write_params = WriteParams {
        mode: WriteMode::Append,
        store_params: Some(fixture.os_params()),
        commit_handler: Some(Arc::new(RenameCommitHandler)),
        ..Default::default()
    };
    let transaction = InsertBuilder::new(dataset.clone())
        .with_params(&write_params)
        .execute_uncommitted(vec![batch.clone()])
        .await
        .unwrap();

    // Fail the second group-object write of the detached publish so a partial
    // publish has one newly created object to reclaim.
    let put_attempts = Arc::new(AtomicUsize::new(0));
    let attempts = put_attempts.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "fail_second_detached_group_object_write",
        Arc::new(move |operation, path| {
            if operation.starts_with("put") && path.as_ref().contains("_column_manifests/") {
                let attempt = attempts.fetch_add(1, Ordering::SeqCst);
                if attempt >= 1 {
                    return Err(Error::io(
                        "injected detached column-group object write failure",
                    ));
                }
            }
            Ok(())
        }),
    );
    let error = CommitBuilder::new(dataset.clone())
        .with_detached(true)
        .with_experimental_composite_operations(true)
        .execute(transaction)
        .await
        .expect_err("the injected detached group-object write failure must fail the commit");
    assert!(
        error.to_string().contains("injected"),
        "unexpected error: {error:?}"
    );
    assert!(
        put_attempts.load(Ordering::SeqCst) >= 2,
        "the fixture must have attempted at least two group-object writes"
    );
    assert_eq!(
        files_under(&manifests_dir),
        before_manifests,
        "a failed detached publish must reclaim only the group object it created and keep \
         every object the current version references"
    );
    assert!(
        dataset.list_detached_manifests().await.unwrap().is_empty(),
        "a failed detached commit must not leave a detached manifest"
    );
    assert_eq!(
        dataset.scan().try_into_batch().await.unwrap().num_rows(),
        3,
        "the current version must stay readable"
    );

    // A retry after clearing the failure publishes a readable detached version.
    fixture
        .mock_store
        .policy
        .lock()
        .unwrap()
        .clear_before_policy("fail_second_detached_group_object_write");
    let transaction = InsertBuilder::new(dataset.clone())
        .with_params(&write_params)
        .execute_uncommitted(vec![batch.clone()])
        .await
        .unwrap();
    let detached = CommitBuilder::new(dataset.clone())
        .with_detached(true)
        .with_experimental_composite_operations(true)
        .execute(transaction)
        .await
        .unwrap();
    assert!(
        lance_table::format::is_detached_version(detached.version_id()),
        "retry must publish a detached version"
    );
    assert_eq!(
        detached.scan().try_into_batch().await.unwrap().num_rows(),
        6
    );
    assert_eq!(dataset.version_id(), 1);
    assert_eq!(dataset.list_detached_manifests().await.unwrap().len(), 1);
}

/// A grouped create whose group object lives on a data-only base reclaims the
/// object it created through that base's store when publication fails, leaving
/// pre-existing base objects and the root untouched; a retry succeeds.
#[tokio::test]
async fn failed_grouped_create_reclaims_base_group_object_on_its_own_base() {
    use crate::dataset::CreateColumnGroupSpec;

    let fixture = MockDatasetFixture::try_new().unwrap();
    let base = TempStrDir::default();
    let base_uri = format!("file-object-store://{}", base.as_str());
    let base_path = StdPath::new(base.as_str());
    let base_manifests_dir = base_path.join("_column_manifests");
    let base_sentinel = base_manifests_dir.join("zz/other-worker.keep");
    std::fs::create_dir_all(base_sentinel.parent().unwrap()).unwrap();
    std::fs::write(&base_sentinel, b"keep").unwrap();

    let batch =
        arrow_array::record_batch!(("col_0", Int32, [1, 2, 3]), ("col_1", Int32, [10, 20, 30]))
            .unwrap();
    let base_store_params = HashMap::from([(base_uri.clone(), fixture.os_params())]);
    let params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(1),
        column_group_specs: vec![
            CreateColumnGroupSpec {
                name: Some("on_base".into()),
                version: Some("v1".into()),
                columns: vec!["col_0".into()],
                base_id: Some(1),
            },
            CreateColumnGroupSpec {
                name: Some("at_root".into()),
                version: Some("v1".into()),
                columns: vec!["col_1".into()],
                base_id: None,
            },
        ],
        initial_bases: Some(vec![BasePath::new(1, base_uri, None, false)]),
        base_store_params: Some(base_store_params.clone()),
        skip_auto_cleanup: true,
        store_params: Some(fixture.os_params()),
        commit_handler: Some(Arc::new(RenameCommitHandler)),
        ..Default::default()
    };
    let dataset_root = StdPath::new(fixture.tmpdir.as_str()).join("my_db");
    let root_manifests_dir = dataset_root.join("_column_manifests");

    // Fail the second group-object write: the first (base group) object has
    // been written and must be reclaimed through the base store.
    let put_attempts = Arc::new(AtomicUsize::new(0));
    let attempts = put_attempts.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "fail_second_base_create_group_object_write",
        Arc::new(move |operation, path| {
            if operation.starts_with("put") && path.as_ref().contains("_column_manifests/") {
                let attempt = attempts.fetch_add(1, Ordering::SeqCst);
                if attempt >= 1 {
                    return Err(Error::io("injected base column-group object write failure"));
                }
            }
            Ok(())
        }),
    );

    let error = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(params.clone()),
    )
    .await
    .expect_err("the injected base group-object write failure must fail the create");
    assert!(
        error.to_string().contains("injected"),
        "unexpected error: {error:?}"
    );
    assert!(
        put_attempts.load(Ordering::SeqCst) >= 2,
        "the fixture must have attempted at least two group-object writes"
    );
    assert_eq!(
        files_under(&base_manifests_dir),
        BTreeSet::from(["zz/other-worker.keep".to_string()]),
        "the base group object created by the failed create must be reclaimed through the base store"
    );
    assert!(
        files_under(&root_manifests_dir).is_empty(),
        "no root group object should be left by the failed create"
    );
    assert!(base_sentinel.exists());
    assert!(
        fixture.open().await.is_err(),
        "a failed create must not leave a visible dataset behind"
    );

    // A retry succeeds and writes the base group object again.
    fixture
        .mock_store
        .policy
        .lock()
        .unwrap()
        .clear_before_policy("fail_second_base_create_group_object_write");
    let created = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(params),
    )
    .await
    .unwrap();
    assert_eq!(created.version_id(), 1);
    assert_eq!(created.scan().try_into_batch().await.unwrap().num_rows(), 3);
    assert!(
        created
            .manifest()
            .column_groups
            .iter()
            .any(|definition| definition.base_id == Some(1)),
        "the retry must place a group on the data-only base"
    );
    assert!(
        files_under(&base_manifests_dir)
            .iter()
            .any(|relative| relative != "zz/other-worker.keep"),
        "the retry must write the base group object: {:?}",
        files_under(&base_manifests_dir)
    );
}

/// A detached CreateIndex commit that fails before publication reclaims the
/// per-base index directory it minted when the caller opted in
/// (`ReclaimOnLoss::MintedIndexDirs`), keeps unrelated directories, and leaves
/// the directory when the caller did not opt in. A successful detached commit
/// keeps it and the detached version reads the index.
#[tokio::test]
async fn detached_commit_reclaims_opted_in_base_index_directory() {
    use crate::dataset::write::CommitArtifacts;

    let root = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = root.as_str();
    let base_path = StdPath::new(base.as_str());
    let batch = arrow_array::record_batch!(("id", Int32, [1, 2, 3, 4])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    let dataset = Arc::new(
        Arc::new(dataset)
            .add_bases(
                vec![BasePath::new(
                    0,
                    format!("file://{}", base.as_str()),
                    None,
                    false,
                )],
                None,
            )
            .await
            .unwrap(),
    );
    let base_id = dataset.manifest.base_paths.keys().next().copied().unwrap();
    let base_v2 = (*dataset).clone();

    // An unrelated base directory and the (empty) root index namespace must
    // survive both reclaim and a successful commit.
    let unrelated = base_path.join(Uuid::new_v4().to_string());
    std::fs::create_dir_all(&unrelated).unwrap();
    std::fs::write(unrelated.join("keep"), b"keep").unwrap();
    let root_indices = StdPath::new(uri).join("_indices");

    // Build a base-local index from the current version, then advance the
    // dataset with an overwrite that removes the indexed fragment. The detached
    // CreateIndex can no longer verify its coverage and fails before publish.
    let mut builder_ds = base_v2.clone();
    let index = builder_ds
        .create_index_builder(&["id"], IndexType::BTree, &ScalarIndexParams::default())
        .base_id(Some(base_id))
        .name("id_idx".into())
        .execute_uncommitted()
        .await
        .unwrap();
    let index_dir = base_path.join(index.uuid.to_string());
    assert!(
        index_dir.is_dir(),
        "the build must mint a base-local directory"
    );
    let replacement = arrow_array::record_batch!(("id", Int32, [5, 6])).unwrap();
    let latest = Dataset::write(
        RecordBatchIterator::new([Ok(replacement.clone())], replacement.schema()),
        uri,
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(latest.version_id() > base_v2.version_id());

    let transaction = Transaction::new(
        base_v2.version_id(),
        Operation::CreateIndex {
            new_indices: vec![index.clone()],
            removed_indices: vec![],
        },
        None,
    );
    let expected_error = CommitBuilder::new(Arc::new(base_v2.clone()))
        .with_detached(true)
        .with_artifacts(CommitArtifacts::new().with_reclaim_minted_index_dirs(true))
        .execute(transaction)
        .await
        .expect_err("stale coverage must fail the detached CreateIndex");
    assert!(
        expected_error
            .to_string()
            .contains("cannot publish unverified coverage"),
        "unexpected error: {expected_error:?}"
    );
    assert!(
        !index_dir.exists(),
        "an opted-in detached commit loss must reclaim its minted base index directory"
    );
    assert!(unrelated.join("keep").exists());
    assert!(!root_indices.exists() || files_under(&root_indices).is_empty());

    // Without the opt-in, a failed detached commit leaves the minted directory
    // for dataset GC (it may be a caller-named directory or retried).
    let mut builder_ds = base_v2.clone();
    let kept = builder_ds
        .create_index_builder(&["id"], IndexType::BTree, &ScalarIndexParams::default())
        .base_id(Some(base_id))
        .name("id_idx_opt_out".into())
        .execute_uncommitted()
        .await
        .unwrap();
    let kept_dir = base_path.join(kept.uuid.to_string());
    assert!(kept_dir.is_dir());
    let transaction = Transaction::new(
        base_v2.version_id(),
        Operation::CreateIndex {
            new_indices: vec![kept.clone()],
            removed_indices: vec![],
        },
        None,
    );
    let error = CommitBuilder::new(Arc::new(base_v2.clone()))
        .with_detached(true)
        .execute(transaction)
        .await
        .expect_err("stale coverage must also fail the non-opted-in commit");
    assert!(
        error
            .to_string()
            .contains("cannot publish unverified coverage"),
        "unexpected error: {error:?}"
    );
    assert!(
        kept_dir.is_dir(),
        "without the opt-in, a failed detached commit must not reclaim the minted directory"
    );
    assert!(unrelated.join("keep").exists());

    // A successful detached CreateIndex keeps the directory and its version
    // reads the index.
    let success_root = TempStrDir::default();
    let success_base = TempStrDir::default();
    let success_uri = success_root.as_str();
    let success_base_path = StdPath::new(success_base.as_str());
    let success = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        success_uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    let success = Arc::new(
        Arc::new(success)
            .add_bases(
                vec![BasePath::new(
                    0,
                    format!("file://{}", success_base.as_str()),
                    None,
                    false,
                )],
                None,
            )
            .await
            .unwrap(),
    );
    let success_base_id = success.manifest.base_paths.keys().next().copied().unwrap();
    let mut success_ds = (*success).clone();
    let committed_index = success_ds
        .create_index_builder(&["id"], IndexType::BTree, &ScalarIndexParams::default())
        .base_id(Some(success_base_id))
        .name("id_idx".into())
        .execute_uncommitted()
        .await
        .unwrap();
    let committed_dir = success_base_path.join(committed_index.uuid.to_string());
    assert!(committed_dir.is_dir());
    let transaction = Transaction::new(
        success.version_id(),
        Operation::CreateIndex {
            new_indices: vec![committed_index.clone()],
            removed_indices: vec![],
        },
        None,
    );
    let detached = CommitBuilder::new(success.clone())
        .with_detached(true)
        .with_artifacts(CommitArtifacts::new().with_reclaim_minted_index_dirs(true))
        .execute(transaction)
        .await
        .unwrap();
    assert!(lance_table::format::is_detached_version(
        detached.version_id()
    ));
    assert!(
        committed_dir.is_dir(),
        "a successful detached commit must keep its minted base index directory"
    );
    assert_eq!(
        detached.load_indices_by_name("id_idx").await.unwrap().len(),
        1
    );
    assert_eq!(success.version_id(), 2);
}

/// Relocating a root/global index onto a data-only base protects its new base
/// directory but must not keep the stale root `_indices/<uuid>` directory
/// alive once the root-resident version has expired.
#[tokio::test]
async fn relocated_root_global_index_reclaims_old_root_directory() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let base_id = 1u32;
    let mut dataset = write_base_grouped(uri, base.as_str()).await;
    let index = dataset
        .create_index(
            &["value"],
            IndexType::BTree,
            Some("value_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(index.column_group_id, None);
    assert_eq!(index.base_id, None);
    let root_dir = StdPath::new(uri)
        .join("_indices")
        .join(index.uuid.to_string());
    assert!(
        dir_has_files(&root_dir),
        "precondition: the root-resident index files exist at {}; root files: {:?}, dataset indices dir: {:?}",
        root_dir.display(),
        files_under(StdPath::new(uri)),
        dataset.indices_dir()
    );

    dataset
        .move_index_to_base("value_idx", base_id)
        .await
        .unwrap();
    let current = dataset.version_id();
    let base_dir = StdPath::new(base.as_str()).join(index.uuid.to_string());
    assert!(
        dir_has_files(&base_dir),
        "precondition: the relocated index files exist on base {base_id} at {}; base files: {:?}",
        base_dir.display(),
        files_under(StdPath::new(base.as_str()))
    );

    let policy = CleanupPolicy {
        before_version: Some(current),
        delete_unverified: true,
        ..Default::default()
    };
    dataset.cleanup(policy).execute().await.unwrap();
    assert!(
        !root_dir.exists(),
        "the stale root index directory of an expired pre-relocation version must be reclaimed"
    );
    assert!(
        dir_has_files(&base_dir),
        "the relocated index directory on its current base must survive cleanup"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    let live = reopened.load_indices_by_name("value_idx").await.unwrap();
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].base_id, Some(base_id));
    assert_eq!(live[0].uuid, index.uuid);
}

/// A branch that inherits a data-only base from this dataset can create a
/// base-local index there. The parent's per-base cleanup must retain that
/// index while the branch exists, even though no parent manifest references
/// its UUID.
#[tokio::test]
async fn branch_index_on_inherited_false_base_survives_parent_cleanup() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let batch = arrow_array::record_batch!(("id", Int32, [1, 2])).unwrap();
    let mut parent = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        None,
    )
    .await
    .unwrap();
    let base_registration = BasePath::new(0, format!("file://{}", base.as_str()), None, false);
    parent = Arc::new(parent)
        .add_bases(vec![base_registration], None)
        .await
        .unwrap();
    let base_id = parent.manifest.base_paths.keys().next().copied().unwrap();
    let mut branch = parent
        .create_branch("feature", parent.version_id(), None)
        .await
        .unwrap();
    let index = branch
        .create_index_on_base(
            &["id"],
            IndexType::BTree,
            Some("branch_idx".into()),
            &ScalarIndexParams::default(),
            true,
            base_id,
        )
        .await
        .unwrap();
    assert_eq!(index.base_id, Some(base_id));
    let index_dir = StdPath::new(base.as_str()).join(index.uuid.to_string());
    assert!(
        dir_has_files(&index_dir),
        "precondition: the branch's base-local index files exist at {}; base files: {:?}",
        index_dir.display(),
        files_under(StdPath::new(base.as_str()))
    );

    // Aggressive cleanup would delete an unverified UUID directory on the
    // registered false base; branch lineage protection must retain it.
    parent
        .cleanup(CleanupPolicy {
            delete_unverified: true,
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    assert!(
        dir_has_files(&index_dir),
        "the branch's index on the inherited false base must survive parent cleanup"
    );
    assert_eq!(
        branch
            .load_indices_by_name("branch_idx")
            .await
            .unwrap()
            .len(),
        1
    );
}

/// A detached grouped version whose group object is missing is corrupt, not a
/// removed manifest: cleanup must fail closed and delete nothing rather than
/// treating its data/index references as unreferenced.
#[tokio::test]
async fn detached_grouped_manifest_missing_group_object_fails_closed() {
    let temp = TempStrDir::default();
    let uri = temp.as_str();
    let dataset = write_root_grouped(uri).await;
    let batch = grouped_batch();
    let transaction = InsertBuilder::new(Arc::new(dataset.clone()))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            skip_auto_cleanup: true,
            ..Default::default()
        })
        .execute_uncommitted(vec![batch])
        .await
        .unwrap();
    let detached = CommitBuilder::new(Arc::new(dataset.clone()))
        .with_detached(true)
        .execute(transaction)
        .await
        .unwrap();
    assert!(lance_table::format::is_detached_version(
        detached.version_id()
    ));
    let locations = dataset.list_detached_manifests().await.unwrap();
    assert_eq!(locations.len(), 1);
    let location = &locations[0];
    let store = dataset.table_state.storage.clone();
    let root = lance_table::io::manifest::read_manifest_root(
        store.as_ref(),
        &location.path,
        location.size,
    )
    .await
    .unwrap();
    let current_paths: HashSet<&str> = dataset
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| reference.manifest_path.as_str())
        .collect();
    let victim = root
        .column_manifests
        .iter()
        .find(|reference| !current_paths.contains(reference.manifest_path.as_str()))
        .expect("the detached append must own a group object the current version does not");
    let group_file = StdPath::new(uri).join(&victim.manifest_path);
    assert!(
        group_file.is_file(),
        "precondition: {}",
        group_file.display()
    );
    let data_before = files_under(&StdPath::new(uri).join("data"));
    std::fs::remove_file(&group_file).unwrap();

    let error = dataset
        .cleanup(CleanupPolicy {
            before_version: Some(u64::MAX),
            delete_unverified: true,
            ..Default::default()
        })
        .execute()
        .await
        .expect_err("a missing group object of a detached version must fail cleanup closed");
    let message = error.to_string();
    let lower = message.to_lowercase();
    assert!(
        lower.contains("cannot verify")
            || lower.contains("column-group")
            || lower.contains("missing")
            || lower.contains("not found"),
        "{message}"
    );
    assert_eq!(
        files_under(&StdPath::new(uri).join("data")),
        data_before,
        "a failed cleanup inspection must not delete live data files"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), dataset.version_id());
    assert_eq!(
        reopened.scan().try_into_batch().await.unwrap().num_rows(),
        6
    );
}
