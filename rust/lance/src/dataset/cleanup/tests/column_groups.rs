// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cleanup safety for column groups and data-only bases.
//!
//! Base-root objects (`_column_manifests/`, index UUID directories) are not
//! covered by the root listing. Distributed cleanup does not transport their
//! references, and local cleanup must apply the same proof, age, tag and fence
//! rules as for root objects instead of deleting by directory name.

use super::*;
use crate::dataset::{
    ColumnGroupKey, ColumnGroupMode, ColumnGroupSpec, ColumnGroupWriteMode, NewColumnTransform,
};
use std::collections::BTreeSet;
use std::num::NonZeroU32;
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

// Building a grouped table requires a single initial write plus one append so
// cleanup has an expired version whose group manifest/index can be reclaimed.
async fn write_grouped(uri: &str, base: Option<&str>) -> Dataset {
    let batch = grouped_batch();
    let params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(1),
        // Grouped create mints base ids from the high-water mark (the first
        // initial base is 1); the fixture refers to the minted id.
        initial_bases: base.map(|path| vec![BasePath::new(1, path.to_string(), None, false)]),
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
    if base.is_some() {
        // Register a group whose data and manifest live on the data-only base.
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
    }
    if base.is_none() {
        // A second version leaves the initial group manifests on an expired
        // version so cleanup has something to reclaim.
        dataset
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                None,
            )
            .await
            .unwrap();
    }
    dataset
}

async fn write_base_only(uri: &str, base: &str) -> Dataset {
    let batch = grouped_batch();
    let params = WriteParams {
        initial_bases: Some(vec![BasePath::new(7, base.to_string(), None, false)]),
        target_bases: Some(vec![7]),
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

/// Set a file's modification time in the mocked cleanup clock's epoch.
///
/// `utc_now()` reads `mock_instant` under `cfg(test)`, which starts at
/// `Duration::ZERO`; filesystem times must be expressed in that same epoch for
/// the unverified-retention threshold to compare meaningfully.
fn set_mtime(path: &StdPath, seconds_since_epoch: u64) {
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_times(
        std::fs::FileTimes::new()
            .set_modified(UNIX_EPOCH + StdDuration::from_secs(seconds_since_epoch)),
    )
    .unwrap();
}

#[tokio::test]
async fn distributed_cleanup_rejects_grouped_table_with_base_without_deleting() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let dataset = write_grouped(uri, Some(base.as_str())).await;
    assert!(!dataset.manifest().column_manifests.is_empty());
    assert!(
        dataset
            .manifest()
            .base_paths
            .values()
            .any(|registered| !registered.is_dataset_root),
        "fixture must register a data-only base"
    );
    let before_root = files_under(StdPath::new(uri));
    let before_base = files_under(StdPath::new(base.as_str()));
    assert!(!before_base.is_empty());

    let policy = CleanupPolicy {
        before_version: Some(dataset.version_id()),
        delete_unverified: true,
        ..Default::default()
    };
    let error = dataset
        .cleanup(policy)
        .plan_distributed(NonZeroU32::new(2).unwrap(), None)
        .await
        .err()
        .unwrap();
    assert!(
        matches!(&error, Error::NotSupported { .. }),
        "expected NotSupported, got {error:?}"
    );
    assert!(
        error.to_string().contains("column groups") || error.to_string().contains("data-only base"),
        "unexpected message: {error}"
    );

    // Nothing was removed by planning: the current group manifests, base data
    // and base index/group directories all survive.
    assert_eq!(files_under(StdPath::new(uri)), before_root);
    assert_eq!(files_under(StdPath::new(base.as_str())), before_base);
    assert_eq!(
        Dataset::open(uri).await.unwrap().version_id(),
        dataset.version_id()
    );
}

#[tokio::test]
async fn distributed_cleanup_rejects_root_grouped_table() {
    let temp = TempStrDir::default();
    let uri = temp.as_str();
    let dataset = write_grouped(uri, None).await;
    assert!(!dataset.manifest().column_manifests.is_empty());
    let before = files_under(StdPath::new(uri));

    let policy = CleanupPolicy {
        before_version: Some(dataset.version_id()),
        delete_unverified: true,
        ..Default::default()
    };
    let error = dataset
        .cleanup(policy)
        .plan_distributed(NonZeroU32::new(2).unwrap(), None)
        .await
        .err()
        .unwrap();
    assert!(
        matches!(&error, Error::NotSupported { .. }),
        "expected NotSupported, got {error:?}"
    );
    assert_eq!(files_under(StdPath::new(uri)), before);
}

#[tokio::test]
async fn distributed_cleanup_rejects_data_only_base_without_groups() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let dataset = write_base_only(uri, base.as_str()).await;
    assert!(dataset.manifest().column_manifests.is_empty());
    let before_root = files_under(StdPath::new(uri));
    let before_base = files_under(StdPath::new(base.as_str()));

    let policy = CleanupPolicy {
        before_version: Some(dataset.version_id()),
        delete_unverified: true,
        ..Default::default()
    };
    let error = dataset
        .cleanup(policy)
        .plan_distributed(NonZeroU32::new(2).unwrap(), None)
        .await
        .err()
        .unwrap();
    assert!(
        matches!(&error, Error::NotSupported { .. }),
        "expected NotSupported, got {error:?}"
    );
    assert_eq!(files_under(StdPath::new(uri)), before_root);
    assert_eq!(files_under(StdPath::new(base.as_str())), before_base);
}

/// A partial inspection (what the distributed finalizer builds from its scan
/// summary) must fail closed before deleting from a data-only base instead of
/// treating empty retained maps as "nothing is retained".
#[tokio::test]
async fn delete_state_fails_closed_without_base_reference_tracking() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let dataset = write_grouped(uri, Some(base.as_str())).await;

    let operation = dataset.cleanup(CleanupPolicy::default());
    let task = CleanupTask::new(&operation, CleanupAction::Execute).unwrap();
    let error = task
        .delete_state(&CleanupInspection::default(), false)
        .err()
        .unwrap();
    assert!(
        matches!(&error, Error::NotSupported { .. }),
        "expected NotSupported, got {error:?}"
    );
    assert!(error.to_string().contains("base"));
}

/// P2-1: `Explain` lists the same base group-manifest candidates that Execute
/// removes, for both verified expired group manifests and aged orphans.
#[tokio::test]
async fn explain_and_execute_agree_on_base_group_manifests() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let dataset = write_grouped(uri, Some(base.as_str())).await;
    let current = dataset.version_id();
    let current_manifest_paths = dataset
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| reference.manifest_path.clone())
        .collect::<Vec<_>>();
    let base_manifest_paths = dataset
        .manifest()
        .column_groups
        .iter()
        .filter(|definition| definition.base_id == Some(1))
        .map(|definition| {
            dataset
                .manifest()
                .column_manifests
                .iter()
                .find(|reference| reference.group_id == definition.group_id)
                .expect("every definition has a reference")
                .manifest_path
                .clone()
        })
        .collect::<Vec<_>>();
    assert!(
        !base_manifest_paths.is_empty(),
        "fixture must place a group manifest on the data-only base"
    );

    let manifest_root = StdPath::new(base.as_str()).join("_column_manifests");
    let orphan_dir = manifest_root.join("zz");
    std::fs::create_dir_all(&orphan_dir).unwrap();
    let young_orphan = orphan_dir.join("young.manifest");
    std::fs::write(&young_orphan, b"orphan").unwrap();
    let aged_orphan = orphan_dir.join("aged.manifest");
    std::fs::write(&aged_orphan, b"orphan").unwrap();
    // Cleanup now is day 10; the unverified threshold is day 3. The aged orphan
    // is day 1, while the young orphan keeps its real (future) mtime.
    MockClock::set_system_time(StdDuration::from_secs(10 * 86_400));
    set_mtime(&aged_orphan, 86_400);
    // Default policy: unverified deletion is off, so the young orphan is
    // reported/removed only when it ages past the verification threshold.
    let policy = CleanupPolicy {
        before_version: Some(current),
        ..Default::default()
    };
    let explanation = dataset.cleanup(policy.clone()).explain().await.unwrap();
    assert!(explanation.stats.column_manifests_removed >= 1);
    assert!(
        explanation.candidate_files.iter().any(|candidate| candidate
            .path
            .ends_with("aged.manifest")
            && candidate.kind == CleanupFileKind::GroupManifest
            && candidate.unverified),
        "Explain must list the aged base group manifest: {:?}",
        explanation.candidate_files
    );
    assert!(
        !explanation
            .candidate_files
            .iter()
            .any(|candidate| candidate.path.ends_with("young.manifest")),
        "Explain must not list a young orphan group manifest without delete_unverified"
    );
    assert!(young_orphan.exists(), "Explain must not delete anything");

    let removed = dataset.cleanup(policy).execute().await.unwrap();
    assert_eq!(removed, explanation.stats);
    assert!(!aged_orphan.exists(), "aged orphan should be removed");
    assert!(
        young_orphan.exists(),
        "young orphan must survive delete_unverified=false"
    );

    // Every current group manifest on the base is retained, including any
    // manifest of the root-backed group.
    for relative in &current_manifest_paths {
        if base_manifest_paths.contains(relative) {
            assert!(
                StdPath::new(base.as_str()).join(relative).exists(),
                "retained group manifest {relative} must survive cleanup"
            );
        }
    }
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), current);
    assert_eq!(
        reopened.scan().try_into_batch().await.unwrap().num_rows(),
        3
    );
}

/// P1-1: a verified base group index directory is reclaimed once its version
/// expires, while the current manifest's index directory survives.
#[tokio::test]
async fn base_index_directories_follow_retained_references() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let batch = grouped_batch();
    let params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(1),
        initial_bases: Some(vec![BasePath::new(
            1,
            base.as_str().to_string(),
            None,
            false,
        )]),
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
    // Drop the index so only expired versions still name its base directory:
    // the current manifest must keep the data, not the index files.
    dataset.drop_index("base_only_idx").await.unwrap();
    let current = dataset.version_id();
    let base_path = StdPath::new(base.as_str());
    let index_dirs = std::fs::read_dir(base_path)
        .unwrap()
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .parse::<uuid::Uuid>()
                .is_ok()
        })
        .map(|entry| entry.file_name())
        .collect::<Vec<_>>();
    assert!(
        !index_dirs.is_empty(),
        "fixture must write the base index under a UUID directory"
    );

    let policy = CleanupPolicy {
        before_version: Some(current),
        ..Default::default()
    };
    let explanation = dataset.cleanup(policy.clone()).explain().await.unwrap();
    assert!(
        explanation.stats.index_files_removed >= 1,
        "Explain must include reclaimed base index files: {:?}",
        explanation.stats
    );
    let removed = dataset.cleanup(policy).execute().await.unwrap();
    assert_eq!(removed, explanation.stats);
    for name in &index_dirs {
        assert!(
            !base_path.join(name).exists(),
            "expired base index directory {name:?} should be reclaimed"
        );
    }
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), current);
    assert!(
        reopened
            .load_indices_by_name("base_only_idx")
            .await
            .unwrap()
            .is_empty()
    );
}

/// P2-2: UUID-named directories on a data-only base that are not proven index
/// directories must never be deleted: Blob v2 sidecars and preassigned UUID
/// data-file directories live there too.
#[tokio::test]
async fn base_sweep_preserves_uuid_named_sidecar_and_data_directories() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let dataset = write_grouped(uri, Some(base.as_str())).await;
    let current = dataset.version_id();
    let base_path = StdPath::new(base.as_str());

    // Simulates the Blob v2 sidecar directory for a preassigned
    // `{uuid}.lance` data file: `<base>/<uuid>/<blob>.blob`.
    let sidecar_uuid = uuid::Uuid::new_v4();
    let sidecar_dir = base_path.join(sidecar_uuid.to_string());
    std::fs::create_dir_all(&sidecar_dir).unwrap();
    let sidecar_file = sidecar_dir.join("00000000000000000000000000000001.blob");
    std::fs::write(&sidecar_file, b"blob-sidecar").unwrap();
    set_mtime(&sidecar_file, 86_400);

    // Simulates a preassigned data-file target directory created before data
    // is written; it is empty and has no manifest reference.
    let preassigned_uuid = uuid::Uuid::new_v4();
    let preassigned_dir = base_path.join(preassigned_uuid.to_string());
    std::fs::create_dir_all(&preassigned_dir).unwrap();

    let policy = CleanupPolicy {
        before_version: Some(current),
        delete_unverified: true,
        ..Default::default()
    };
    let stats = dataset.cleanup(policy).execute().await.unwrap();
    assert!(
        sidecar_dir.exists(),
        "Blob sidecar directory must survive base index sweep"
    );
    assert!(sidecar_file.exists());
    assert!(
        preassigned_dir.exists(),
        "empty preassigned UUID directory must survive base index sweep"
    );
    let _ = stats;
    assert_eq!(Dataset::open(uri).await.unwrap().version_id(), current);
}

/// P1-1/P2-2: an unreferenced index-only directory (no manifest names its
/// UUID) is unverified: kept while young with `delete_unverified=false`, and
/// reclaimed only when it ages past the verification threshold.
#[tokio::test]
async fn unknown_orphan_index_directory_requires_age_or_delete_unverified() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let dataset = write_grouped(uri, Some(base.as_str())).await;
    let current = dataset.version_id();
    let base_path = StdPath::new(base.as_str());
    let orphan_uuid = uuid::Uuid::new_v4();
    let orphan_dir = base_path.join(orphan_uuid.to_string());
    std::fs::create_dir_all(&orphan_dir).unwrap();
    let orphan_index = orphan_dir.join("index.idx");
    std::fs::write(&orphan_index, b"orphan-index").unwrap();
    // Cleanup now is day 10; the unverified threshold is day 3.
    MockClock::set_system_time(StdDuration::from_secs(10 * 86_400));
    set_mtime(&orphan_index, 9 * 86_400);

    // Young orphan: unverified deletion is off, so it must survive.
    let policy = CleanupPolicy {
        before_version: Some(current),
        ..Default::default()
    };
    let explanation = dataset.cleanup(policy.clone()).explain().await.unwrap();
    assert!(
        !explanation
            .candidate_files
            .iter()
            .any(|candidate| candidate.path.ends_with("index.idx")),
        "young unknown index directory must not be a candidate: {:?}",
        explanation.candidate_files
    );
    dataset.cleanup(policy).execute().await.unwrap();
    assert!(orphan_index.exists());

    // Once old enough, the index-only shape plus age makes it an unverified
    // candidate. Explain and Execute agree.
    set_mtime(&orphan_index, 86_400);
    let explanation = dataset
        .cleanup(CleanupPolicy {
            before_version: Some(current),
            ..Default::default()
        })
        .explain()
        .await
        .unwrap();
    assert!(
        explanation.candidate_files.iter().any(|candidate| {
            candidate.path.ends_with("index.idx")
                && candidate.kind == CleanupFileKind::Index
                && candidate.unverified
                && candidate.size_bytes == b"orphan-index".len() as u64
        }),
        "aged index-only orphan should be a candidate: {:?}",
        explanation.candidate_files
    );
    dataset
        .cleanup(CleanupPolicy {
            before_version: Some(current),
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    assert!(
        !orphan_dir.exists(),
        "aged index-only orphan should be reclaimed"
    );
}

#[test]
fn base_relative_path_fails_closed_outside_base() {
    let base = Path::parse("tmp/base").unwrap();
    let inside = Path::parse("tmp/base/_column_manifests/ab/hash.manifest").unwrap();
    assert_eq!(
        crate::dataset::cleanup::deletion::base_relative_path(&base, &inside)
            .unwrap()
            .as_ref(),
        "_column_manifests/ab/hash.manifest"
    );
    let outside = Path::parse("tmp/other/_column_manifests/ab/hash.manifest").unwrap();
    let error = crate::dataset::cleanup::deletion::base_relative_path(&base, &outside).unwrap_err();
    assert!(
        error.to_string().contains("outside registered base"),
        "unexpected error: {error}"
    );
}

// ---------------------------------------------------------------------------
// WP6 C5: IndexSummary identity fallback and duplicate-UUID fail-closed
// ---------------------------------------------------------------------------

fn group_id_for_field(dataset: &Dataset, field_name: &str) -> u32 {
    let field_id = dataset
        .schema()
        .field(field_name)
        .unwrap_or_else(|| panic!("missing field {field_name}"))
        .id;
    dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.field_ids.contains(&field_id))
        .unwrap_or_else(|| panic!("field {field_name} has no column group"))
        .group_id
}

async fn direct_write_manifest(
    dataset: &Dataset,
    manifest: &mut Manifest,
    indices: Option<Vec<IndexMetadata>>,
) -> crate::Result<()> {
    let naming_scheme = dataset.table_state.manifest_location.naming_scheme;
    crate::dataset::write_manifest_file(
        dataset.table_state.storage.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        manifest,
        indices,
        &lance_table::format::ManifestBuildConfig::default(),
        naming_scheme,
        None,
        false,
    )
    .await
    .map(|_| ())
    .map_err(|error| {
        let error: Error = error.into();
        error
    })
}

/// The fallback predicate: on the column-group layout a summary without the
/// complete content identity selects the entry for a full decode, while a
/// complete summary stays selective. The legacy layout keeps its upstream
/// selective behavior; system indexes always decode in full.
#[test]
fn needs_full_index_metadata_falls_back_for_incomplete_column_group_summaries() {
    use super::super::inspection::needs_full_index_metadata;
    use lance_table::io::manifest::{IndexFileSummary, IndexSummary};

    let complete = IndexSummary {
        uuid: uuid::Uuid::new_v4(),
        name: "idx".into(),
        index_version: 1,
        base_id: Some(1),
        column_group_id: Some(2),
        content_digest: Some(vec![0x11; 32]),
        files: Some(vec![IndexFileSummary {
            path: "index.idx".into(),
            size_bytes: 10,
            file_metadata_size_bytes: None,
            digest: Some(vec![0x22; 32]),
        }]),
    };
    assert!(complete.has_content_identity());
    assert!(!needs_full_index_metadata(&complete, true));
    assert!(!needs_full_index_metadata(&complete, false));

    let file = complete.files.as_ref().unwrap()[0].clone();
    let incomplete = [
        IndexSummary {
            content_digest: None,
            ..complete.clone()
        },
        IndexSummary {
            files: None,
            ..complete.clone()
        },
        IndexSummary {
            files: Some(vec![IndexFileSummary {
                digest: None,
                ..file.clone()
            }]),
            ..complete.clone()
        },
        IndexSummary {
            files: Some(vec![IndexFileSummary {
                digest: Some(vec![0x22; 31]),
                ..file.clone()
            }]),
            ..complete.clone()
        },
        IndexSummary {
            content_digest: Some(vec![0x11; 31]),
            ..complete.clone()
        },
    ];
    for summary in &incomplete {
        assert!(!summary.has_content_identity(), "{}", summary.name);
        assert!(
            needs_full_index_metadata(summary, true),
            "B layout must decode an entry without the full content identity"
        );
        assert!(
            !needs_full_index_metadata(summary, false),
            "the legacy layout keeps its selective read"
        );
    }

    let tagged = IndexSummary {
        name: lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME.to_string(),
        index_version: 1,
        ..complete.clone()
    };
    assert!(needs_full_index_metadata(&tagged, false));
    assert!(needs_full_index_metadata(&tagged, true));
    let mem_wal = IndexSummary {
        name: lance_table::system_index::mem_wal::MEM_WAL_INDEX_NAME.to_string(),
        ..complete.clone()
    };
    assert!(needs_full_index_metadata(&mem_wal, false));
    assert!(needs_full_index_metadata(&mem_wal, true));
}

/// B summary fallback end to end: a root/global index on a base and a
/// group-owned index on that base lose their recorded digests. The selective
/// read of the root section falls back to full metadata for the incomplete
/// summary (and stays selective for the complete root-group entry), and
/// cleanup still protects every live index directory and file on the base and
/// at the root.
#[tokio::test]
async fn cleanup_protects_indexes_when_b_summary_lacks_content_identity() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let mut dataset = write_grouped(uri, Some(base.as_str())).await;
    let root_group = group_id_for_field(&dataset, "id");
    let base_group = group_id_for_field(&dataset, "base_only");

    // A root-group-owned index at the root, a group-owned index on base 1, a
    // complete root/global index at the root and a root/global index relocated
    // to base 1.
    let root_owned = dataset
        .create_group_index(
            root_group,
            &["id"],
            IndexType::BTree,
            Some("root_group_idx".into()),
            &ScalarIndexParams::default(),
            true,
            None,
        )
        .await
        .unwrap();
    assert_eq!(root_owned.base_id, None);
    assert_eq!(root_owned.column_group_id, Some(root_group));

    let base_owned = dataset
        .create_index_on_base(
            &["base_only"],
            IndexType::BTree,
            Some("owned_base_idx".into()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    assert_eq!(base_owned.base_id, Some(1));
    assert_eq!(base_owned.column_group_id, Some(base_group));

    let global = dataset
        .create_index(
            &["label"],
            IndexType::BTree,
            Some("root_label_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(global.column_group_id, None);
    dataset
        .move_index_to_base("root_label_idx", 1)
        .await
        .unwrap();
    let root_global = dataset
        .create_index(
            &["value"],
            IndexType::BTree,
            Some("root_global_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(root_global.column_group_id, None);
    assert_eq!(root_global.base_id, None);

    // Strip the recorded content identity from the root/global segment and the
    // group object entry, then publish that manifest through the direct-write
    // path (a legacy/imported digest-less shape on a B table).
    let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
    let mut stripped = 0;
    for index in &mut indices {
        if index.name == "root_label_idx" || index.name == "owned_base_idx" {
            index.files = None;
            index.content_digest = None;
            stripped += 1;
        }
    }
    assert_eq!(stripped, 2);
    let mut manifest = dataset.manifest().clone();
    manifest.version += 1;
    for reference in &mut manifest.column_manifests {
        reference.manifest_path.clear();
        reference.manifest_size = None;
    }
    direct_write_manifest(&dataset, &mut manifest, Some(indices))
        .await
        .expect("direct write should publish the digest-less entries");

    let dataset = Dataset::open(uri).await.unwrap();
    let current = dataset.version_id();
    let live = dataset.load_indices().await.unwrap();
    let live = live.as_ref();
    assert_eq!(live.len(), 4, "all four live segments stay visible");
    let owned_meta = live
        .iter()
        .find(|index| index.name == "owned_base_idx")
        .expect("group-owned index stays live");
    assert_eq!(owned_meta.base_id, Some(1));
    assert_eq!(owned_meta.column_group_id, Some(base_group));
    assert_eq!(owned_meta.files, None);
    assert_eq!(owned_meta.content_digest, None);

    // The root section reads selectively: the complete root/global entry stays
    // encoded, the digest-less root/global entry falls back to full metadata,
    // and group-owned entries are read in full from their group objects.
    let location = dataset.table_state.manifest_location.clone();
    let store = dataset.table_state.storage.clone();
    let on_b = lance_table::io::manifest::read_manifest_indexes_selective(
        &store,
        &location,
        dataset.manifest(),
        |summary| super::super::inspection::needs_full_index_metadata(summary, true),
    )
    .await
    .unwrap();
    let global_summary = on_b
        .iter()
        .find(|entry| entry.summary.name == "root_label_idx")
        .expect("root/global index is in the root section");
    assert_eq!(global_summary.summary.base_id, Some(1));
    assert_eq!(global_summary.summary.column_group_id, None);
    assert!(!global_summary.summary.has_content_identity());
    assert_eq!(global_summary.summary.files, None);
    assert_eq!(global_summary.summary.content_digest, None);
    let global_metadata = global_summary
        .metadata
        .as_ref()
        .expect("an incomplete B summary must fall back to full metadata");
    assert_eq!(global_metadata.base_id, Some(1));
    assert_eq!(global_metadata.column_group_id, None);
    assert_eq!(global_metadata.files, None);
    assert!(
        !on_b
            .iter()
            .any(|entry| entry.summary.name == "owned_base_idx"),
        "group-owned indices live in the group objects, not the root section"
    );

    let root_group_summary = on_b
        .iter()
        .find(|entry| entry.summary.name == "root_group_idx");
    assert!(
        root_group_summary.is_none(),
        "a root-group-owned index is written to its group object, not the root section"
    );
    // The root-group entry is still read in full from its group object.
    let root_group_meta = live
        .iter()
        .find(|index| index.name == "root_group_idx")
        .expect("root-group index stays live");
    assert_eq!(root_group_meta.base_id, None);
    assert_eq!(root_group_meta.column_group_id, Some(root_group));
    assert!(root_group_meta.files.as_ref().is_some_and(|files| {
        !files.is_empty()
            && files.iter().all(|file| {
                file.digest
                    .as_ref()
                    .is_some_and(|digest| digest.len() == lance_table::format::CONTENT_DIGEST_LEN)
            })
    }));

    let root_summary = on_b
        .iter()
        .find(|entry| entry.summary.name == "root_global_idx")
        .expect("root/global index is in the root section");
    assert!(root_summary.summary.has_content_identity());
    assert_eq!(root_summary.summary.base_id, None);
    assert_eq!(root_summary.summary.column_group_id, None);
    assert!(root_summary.summary.files.as_ref().is_some_and(|files| {
        !files.is_empty() && files.iter().all(|file| file.has_valid_digest())
    }));
    assert!(
        root_summary.metadata.is_none(),
        "a complete summary stays encoded"
    );

    // The legacy predicate on the same manifest does not fall back: the B
    // layout is what selects full metadata for incomplete summaries.
    let on_legacy = lance_table::io::manifest::read_manifest_indexes_selective(
        &store,
        &location,
        dataset.manifest(),
        |summary| super::super::inspection::needs_full_index_metadata(summary, false),
    )
    .await
    .unwrap();
    assert!(
        on_legacy
            .iter()
            .find(|entry| entry.summary.name == "root_label_idx")
            .expect("root/global entry present")
            .metadata
            .is_none(),
        "the legacy layout predicate does not decode an ordinary entry"
    );

    // Cleanup protects the live index directories and files even though the
    // root summary (and the group object) carry no digest.
    let protected = [
        "root_label_idx",
        "owned_base_idx",
        "root_group_idx",
        "root_global_idx",
    ]
    .map(|name| {
        let index = live
            .iter()
            .find(|index| index.name == name)
            .unwrap_or_else(|| panic!("missing live index {name}"));
        // `index_dir_for_base` returns an object-store path (absolute local
        // paths lose their leading slash), so build the local filesystem
        // location from the recorded base root instead.
        let base_root = match index.base_id {
            Some(base_id) => dataset
                .manifest()
                .base_paths
                .get(&base_id)
                .unwrap_or_else(|| panic!("{name} lives on unregistered base {base_id}"))
                .path
                .clone(),
            None => temp.as_str().to_string(),
        };
        let dir = match index.base_id {
            Some(_) => StdPath::new(base_root.as_str()).join(index.uuid.to_string()),
            None => StdPath::new(base_root.as_str())
                .join("_indices")
                .join(index.uuid.to_string()),
        };
        (name, dir)
    });
    for (name, dir) in &protected {
        assert!(
            dir.is_dir(),
            "precondition: {name} directory {} exists",
            dir.display()
        );
        assert!(
            std::fs::read_dir(dir).unwrap().next().is_some(),
            "precondition: {name} directory {} holds index files",
            dir.display()
        );
    }
    let policy = CleanupPolicy {
        before_version: Some(current),
        ..Default::default()
    };
    let explanation = dataset.cleanup(policy.clone()).explain().await.unwrap();
    let candidate_paths: Vec<&str> = explanation
        .candidate_files
        .iter()
        .map(|candidate| candidate.path.as_str())
        .collect();
    for (name, dir) in &protected {
        let prefix = dir.to_string_lossy().into_owned();
        assert!(
            !candidate_paths.iter().any(|path| path.starts_with(&prefix)),
            "a live index directory must not be a cleanup candidate: {name} at {prefix} in {candidate_paths:?}"
        );
    }
    dataset.cleanup(policy).execute().await.unwrap();
    for (name, dir) in &protected {
        assert!(
            dir.is_dir(),
            "protected index directory {name} at {} must survive cleanup",
            dir.display()
        );
        assert!(
            std::fs::read_dir(dir).unwrap().next().is_some(),
            "protected index directory {name} at {} must keep its files",
            dir.display()
        );
    }
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), current);
    assert!(
        reopened
            .load_indices()
            .await
            .unwrap()
            .iter()
            .any(|index| index.name == "owned_base_idx")
    );
}

/// A root+group mirror of one segment (same UUID, name, owner and base) is
/// legal on the column-group layout: reads collapse it to one entry and
/// cleanup protects the shared index. Any other UUID reuse across the root
/// section and a group object fails both reads and cleanup closed, naming the
/// UUID.
#[tokio::test]
async fn cleanup_allows_a_root_group_mirror_and_rejects_uuid_conflicts() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let mut dataset = write_grouped(uri, Some(base.as_str())).await;
    let owned = dataset
        .create_index_on_base(
            &["base_only"],
            IndexType::BTree,
            Some("owned_base_idx".into()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    let location = dataset.table_state.manifest_location.clone();
    let store = dataset.table_state.storage.clone();
    // The manifest on disk is the stored root form (its fragments hold only the
    // root files); the in-memory handle reassembles the group files. Raw
    // rewrites must start from the stored root or the group files would appear
    // both at the root and in the group objects.
    let stored_root =
        lance_table::io::manifest::read_manifest_root(&store, &location.path, location.size)
            .await
            .unwrap();
    let root_indices =
        lance_table::io::manifest::read_manifest_indexes(&store, &location, &stored_root)
            .await
            .unwrap();
    assert!(
        root_indices.is_empty(),
        "a group-owned index is not materialized in the root section"
    );

    // Positive: the root section carries a mirror of the group-owned segment.
    let mut with_mirror = root_indices.clone();
    with_mirror.push(owned.clone());
    let mut manifest = stored_root.clone();
    lance_table::io::commit::write_manifest_file_to_path(
        &store,
        &mut manifest,
        Some(with_mirror),
        &location.path,
        None,
    )
    .await
    .unwrap();

    let opened = Dataset::open(uri).await.unwrap();
    let loaded = opened.load_indices().await.unwrap();
    assert_eq!(loaded.len(), 1, "the mirror collapses to one segment entry");
    assert_eq!(loaded[0].uuid, owned.uuid);
    assert_eq!(loaded[0].column_group_id, owned.column_group_id);
    assert_eq!(loaded[0].base_id, owned.base_id);
    let base_dir = StdPath::new(base.as_str()).join(owned.uuid.to_string());
    assert!(base_dir.is_dir());
    let policy = CleanupPolicy {
        before_version: Some(opened.version_id()),
        ..Default::default()
    };
    opened
        .cleanup(policy.clone())
        .explain()
        .await
        .expect("a same-identity mirror is allowed on cleanup reads");
    opened.cleanup(policy).execute().await.unwrap();
    assert!(
        base_dir.is_dir(),
        "the mirrored segment's base directory must survive cleanup"
    );
    assert!(std::fs::read_dir(&base_dir).unwrap().next().is_some());

    // Negative: the same UUID with a different name, base or owner is
    // corruption for both the query read path and cleanup.
    let conflicts = [
        {
            let mut conflict = owned.clone();
            conflict.name = "ghost_idx".into();
            conflict
        },
        {
            let mut conflict = owned.clone();
            conflict.base_id = None;
            conflict
        },
        {
            let mut conflict = owned.clone();
            conflict.column_group_id = None;
            conflict
        },
    ];
    for conflict in conflicts {
        let mut conflicting = root_indices.clone();
        conflicting.push(conflict);
        let mut manifest = stored_root.clone();
        lance_table::io::commit::write_manifest_file_to_path(
            &store,
            &mut manifest,
            Some(conflicting),
            &location.path,
            None,
        )
        .await
        .unwrap();
        let opened = Dataset::open(uri).await.unwrap();
        let error = opened
            .load_indices()
            .await
            .expect_err("a conflicting root copy must fail closed");
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains(&owned.uuid.to_string()),
            "{error}"
        );
        assert!(
            error.to_string().contains("must name one logical index"),
            "{error}"
        );

        let error = opened
            .cleanup(CleanupPolicy {
                before_version: Some(opened.version_id()),
                ..Default::default()
            })
            .explain()
            .await
            .expect_err("cleanup must fail closed on a conflicting root copy");
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains(&owned.uuid.to_string()),
            "{error}"
        );
        assert!(
            error.to_string().contains("must name one logical index"),
            "{error}"
        );
    }
}

/// A root+group mirror with the same identity but a different content identity
/// (digest/files) is corruption: query reads, cleanup and artifact listings
/// must fail closed instead of silently keeping the root copy.
#[tokio::test]
async fn cleanup_rejects_a_divergent_root_group_mirror() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let mut dataset = write_grouped(uri, Some(base.as_str())).await;
    let owned = dataset
        .create_index_on_base(
            &["base_only"],
            IndexType::BTree,
            Some("owned_base_idx".into()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    let location = dataset.table_state.manifest_location.clone();
    let store = dataset.table_state.storage.clone();
    let stored_root =
        lance_table::io::manifest::read_manifest_root(&store, &location.path, location.size)
            .await
            .unwrap();
    let root_indices =
        lance_table::io::manifest::read_manifest_indexes(&store, &location, &stored_root)
            .await
            .unwrap();
    assert!(
        root_indices.is_empty(),
        "a group-owned index is not materialized in the root section"
    );

    let mut divergent = owned.clone();
    let files = divergent
        .files
        .as_mut()
        .expect("a B-layout index records its files");
    assert!(
        files[0].digest.is_some(),
        "a B-layout index file records a digest"
    );
    files[0].digest = Some(vec![0xab; lance_table::format::CONTENT_DIGEST_LEN]);
    divergent.content_digest = Some(lance_table::format::content_digest_of(files).unwrap());

    let mut with_divergent_mirror = root_indices;
    with_divergent_mirror.push(divergent);
    let mut manifest = stored_root;
    lance_table::io::commit::write_manifest_file_to_path(
        &store,
        &mut manifest,
        Some(with_divergent_mirror),
        &location.path,
        None,
    )
    .await
    .unwrap();

    let opened = Dataset::open(uri).await.unwrap();
    let error = opened
        .load_indices()
        .await
        .expect_err("a divergent mirror must fail closed on reads");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("content identity"), "{error}");
    assert!(
        error.to_string().contains(&owned.uuid.to_string()),
        "{error}"
    );

    let error = opened
        .cleanup(CleanupPolicy {
            before_version: Some(opened.version_id()),
            ..Default::default()
        })
        .explain()
        .await
        .expect_err("cleanup must fail closed on a divergent mirror");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("content identity"), "{error}");
    assert!(
        error.to_string().contains(&owned.uuid.to_string()),
        "{error}"
    );

    let error = opened
        .index_artifacts(None)
        .await
        .expect_err("artifact listing must fail closed on a divergent mirror");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("content identity"), "{error}");
    assert!(
        error.to_string().contains(&owned.uuid.to_string()),
        "{error}"
    );
}

/// Two group objects that carry the same segment UUID are corruption: both the
/// query read path and cleanup fail closed instead of protecting or dropping
/// one of them.
#[tokio::test]
async fn cleanup_rejects_a_duplicate_uuid_across_group_objects() {
    let temp = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = temp.as_str();
    let mut dataset = write_grouped(uri, Some(base.as_str())).await;
    let root_group = group_id_for_field(&dataset, "label");
    let owned = dataset
        .create_index_on_base(
            &["base_only"],
            IndexType::BTree,
            Some("owned_base_idx".into()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();

    // A second group-owned entry reuses the segment UUID under a different
    // logical name and owner (a root group on an explicit fast base).
    let mut duplicate = owned.clone();
    duplicate.name = "dup_label_idx".into();
    duplicate.column_group_id = Some(root_group);
    duplicate.base_id = Some(1);
    let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
    indices.push(duplicate);
    let mut manifest = dataset.manifest().clone();
    manifest.version += 1;
    for reference in &mut manifest.column_manifests {
        reference.manifest_path.clear();
        reference.manifest_size = None;
    }
    direct_write_manifest(&dataset, &mut manifest, Some(indices))
        .await
        .expect("direct write should publish the duplicate for the read test");

    let opened = Dataset::open(uri).await.unwrap();
    let error = opened
        .load_indices()
        .await
        .expect_err("a duplicate UUID across group objects must fail closed");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains(&owned.uuid.to_string()),
        "{error}"
    );
    assert!(
        error.to_string().contains("must name one logical index")
            || error.to_string().contains("duplicate index segment UUID"),
        "{error}"
    );

    let error = opened
        .cleanup(CleanupPolicy {
            before_version: Some(opened.version_id()),
            ..Default::default()
        })
        .explain()
        .await
        .expect_err("cleanup must fail closed on a duplicate UUID across group objects");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains(&owned.uuid.to_string()),
        "{error}"
    );
    assert!(
        error.to_string().contains("duplicate index segment UUID"),
        "{error}"
    );
}

/// A duplicate segment UUID within the root index section alone is corruption
/// on the column-group layout: the query read path and cleanup both fail
/// closed instead of silently keeping one copy.
#[tokio::test]
async fn cleanup_rejects_a_root_only_duplicate_uuid() {
    let temp = TempStrDir::default();
    let uri = temp.as_str();
    let mut dataset = write_grouped(uri, None).await;
    let index = dataset
        .create_index(
            &["label"],
            IndexType::BTree,
            Some("root_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(index.column_group_id, None);
    assert_eq!(index.base_id, None);

    // Re-encode the current manifest with the same root/global segment listed
    // twice; the group refs and objects are unchanged.
    let location = dataset.table_state.manifest_location.clone();
    let store = dataset.table_state.storage.clone();
    let mut manifest =
        lance_table::io::manifest::read_manifest_root(&store, &location.path, location.size)
            .await
            .unwrap();
    lance_table::io::commit::write_manifest_file_to_path(
        &store,
        &mut manifest,
        Some(vec![index.clone(), index.clone()]),
        &location.path,
        None,
    )
    .await
    .unwrap();

    let opened = Dataset::open(uri).await.unwrap();
    let error = opened
        .load_indices()
        .await
        .expect_err("a duplicate root UUID must fail closed");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains(&index.uuid.to_string()),
        "{error}"
    );
    assert!(
        error.to_string().contains("duplicate index segment UUID"),
        "{error}"
    );
    assert!(
        error.to_string().contains("the root index section"),
        "{error}"
    );

    let error = opened
        .cleanup(CleanupPolicy {
            before_version: Some(opened.version_id()),
            ..Default::default()
        })
        .explain()
        .await
        .expect_err("cleanup must fail closed on a root-only duplicate UUID");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains(&index.uuid.to_string()),
        "{error}"
    );
    assert!(
        error.to_string().contains("duplicate index segment UUID"),
        "{error}"
    );
    assert!(
        error.to_string().contains("the root index section"),
        "{error}"
    );
}
