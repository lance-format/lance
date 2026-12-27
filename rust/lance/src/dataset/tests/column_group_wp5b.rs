// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! WP5b audit controls.
//!
//! * The retained weak tests from the old-test ledger: D12 (drop keeps the
//!   group-id high-water mark and never reuses ids), D63 (restore round-trips
//!   group state, ownership, index and values), D66 (default cleanup retains
//!   orphan group objects; only an explicit unverified sweep removes them),
//!   D73 (the plain manifest reader refuses a grouped root and old/port flags
//!   fail closed) and D75 (`has_indices` is only a hint; missing or tampered
//!   group objects fail closed while index-free groups may be skipped).
//!   D14/D15/D16/D18/D20 are strengthened inside the root-group Q4 test below.
//! * Legacy `file_base` override is gone: a group file that does not live on
//!   its group's definition base is refused by publish instead of rebasing the
//!   group from the file.
//! * Managed blob and lineage placement: blob files stay at the dataset root
//!   across append, update, compaction and overwrite; a root group holding a
//!   blob cannot move to a false base (Q4 or 3A); a Q4 move of a stable-row-id
//!   group leaves hidden lineage data at the root and keeps row ids stable.
//! * Root-group Q4 intermediate state: the data commit (`None -> Some(target)`)
//!   keeps co-located root indices at `base_id = None`; the retry relocates
//!   them with the same UUID/owner/digest in a single index commit; explicit
//!   fast and root/global indices stay put; old versions stay readable; the
//!   index-artifact listing and diff report the intermediate state exactly.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;
use std::sync::Arc;

use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, UInt64Array};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use bytes::Bytes;
use futures::TryStreamExt;
use lance_core::{Error, ROW_ID};
use lance_file::version::LanceFileVersion;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_table::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
use lance_table::format::overlay::TOMBSTONE_FIELD_ID;
use lance_table::format::{
    BasePath, ColumnManifest, ColumnManifestRef, IndexMetadata, Manifest, ManifestBuildConfig,
    ROW_ID_FIELD_ID, RowIdMeta,
};
use lance_table::io::column_manifest::{
    read_column_manifest_checked, resolve_column_manifest_path,
};
use lance_table::io::manifest::{read_manifest, read_manifest_indexes, read_manifest_root};
use lance_table::transaction::action::{
    Action, AddColumnGroup, CompositeOperation, FieldRef, UserStep,
};

use crate::Dataset;
use crate::dataset::blob::test_util::{complete_blob_v2_array, complete_blob_v2_field};
use crate::dataset::cleanup::{CleanupPolicy, cleanup_old_versions};
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::transaction::{Operation, Transaction};
use crate::dataset::{
    ColumnGroupInfo, ColumnGroupKey, ColumnGroupMode, ColumnGroupSpec, ColumnGroupWriteMode,
    CommitBuilder, CreateColumnGroupSpec, NewColumnTransform, RegroupColumnGroupsRequest,
    RegroupGroup, UpdateBuilder, WriteMode, WriteParams,
};
use crate::index::artifacts::IndexArtifacts;
use crate::index::{ArtifactWarningCode, ChangeKind, DatasetIndexExt, GroupChangeKind};

const ROWS: usize = 8;

// ---------------------------------------------------------------------------
// Fixtures and helpers
// ---------------------------------------------------------------------------

fn int_schema(names: &[&str]) -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(
        names
            .iter()
            .map(|name| ArrowField::new(*name, DataType::Int32, true))
            .collect::<Vec<_>>(),
    ))
}

/// Deterministic integer batches: column `c` of fragment `f` row `r` is
/// `f * 1000 + c * 100 + r`.
fn int_batches(schema: &Arc<ArrowSchema>, fragments: usize) -> Vec<RecordBatch> {
    (0..fragments)
        .map(|fragment| {
            let base = (fragment * 1000) as i32;
            let columns = (0..schema.fields().len())
                .map(|column| {
                    Arc::new(Int32Array::from_iter_values(
                        (0..ROWS).map(|row| base + (column as i32) * 100 + row as i32),
                    )) as ArrayRef
                })
                .collect::<Vec<_>>();
            RecordBatch::try_new(schema.clone(), columns).unwrap()
        })
        .collect()
}

fn open_base(base_id: u32, path: &Path, name: &str) -> BasePath {
    BasePath::new(
        base_id,
        format!("file://{}", path.display()),
        Some(name.to_string()),
        false,
    )
}

fn create_spec(name: &str, columns: &[&str], base_id: Option<u32>) -> CreateColumnGroupSpec {
    CreateColumnGroupSpec {
        name: Some(name.to_string()),
        version: Some("v1".to_string()),
        columns: columns.iter().map(|column| (*column).to_string()).collect(),
        base_id,
    }
}

fn group_spec(name: &str, columns: &[&str], base_id: Option<u32>) -> ColumnGroupSpec {
    ColumnGroupSpec {
        key: ColumnGroupKey {
            name: name.to_string(),
            version: "v1".to_string(),
        },
        mode: ColumnGroupWriteMode::NewGeneration,
        columns: columns.iter().map(|column| (*column).to_string()).collect(),
        base_id,
    }
}

fn base_id_for_path(dataset: &Dataset, path: &Path) -> u32 {
    let needle = path.to_str().unwrap();
    dataset
        .manifest()
        .base_paths
        .iter()
        .find_map(|(id, base)| base.path.contains(needle).then_some(*id))
        .unwrap_or_else(|| {
            panic!(
                "base at {needle} is not registered: {:?}",
                dataset.manifest().base_paths
            )
        })
}

fn group_id(dataset: &Dataset, name: &str) -> u32 {
    dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.name == name)
        .unwrap_or_else(|| panic!("missing column group `{name}`"))
        .group_id
}

fn field_id(dataset: &Dataset, name: &str) -> i32 {
    dataset
        .schema()
        .field(name)
        .unwrap_or_else(|| panic!("missing field `{name}`"))
        .id
}

fn group_info(dataset: &Dataset, name: &str) -> ColumnGroupInfo {
    dataset
        .list_column_groups()
        .unwrap()
        .into_iter()
        .find(|group| group.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("missing column group `{name}`"))
}

async fn group_object_ref(
    dataset: &Dataset,
    group_id: u32,
) -> (
    Arc<lance_io::storage::Storage>,
    lance_io::storage::Path,
    ColumnManifestRef,
) {
    let reference = dataset
        .manifest()
        .column_manifests
        .iter()
        .find(|reference| reference.group_id == group_id)
        .expect("group reference")
        .clone();
    let (store, path) = crate::dataset::group_manifest_location(
        dataset.table_state.storage.as_ref(),
        &dataset.table_state.base,
        dataset.manifest(),
        &reference,
    )
    .await
    .unwrap();
    (store, path, reference)
}

async fn group_object(dataset: &Dataset, group_id: u32) -> ColumnManifest {
    let (store, path, reference) = group_object_ref(dataset, group_id).await;
    read_column_manifest_checked(
        store.as_ref(),
        &path,
        &reference.manifest_path,
        reference.manifest_size,
    )
    .await
    .unwrap()
}

async fn root_indices(dataset: &Dataset) -> Vec<IndexMetadata> {
    read_manifest_indexes(
        dataset.table_state.storage.as_ref(),
        dataset.manifest_location(),
        dataset.manifest(),
    )
    .await
    .unwrap()
}

async fn index_by_name(dataset: &Dataset, name: &str) -> IndexMetadata {
    let mut found = dataset.load_indices_by_name(name).await.unwrap();
    assert_eq!(found.len(), 1, "index `{name}` should have one segment");
    found.remove(0)
}

async fn values(dataset: &Dataset, column: &str) -> Vec<i32> {
    let batch = dataset
        .scan()
        .project(&[column])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    batch
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec()
}

async fn filtered_rows(dataset: &Dataset, filter: &str) -> usize {
    let batches = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    batches.iter().map(|batch| batch.num_rows()).sum()
}

async fn blob_rows(dataset: &Dataset) -> usize {
    dataset
        .scan()
        .project(&["blob"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap()
        .num_rows()
}

async fn commit_raw_manifest(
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
        &ManifestBuildConfig::default(),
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

async fn commit_actions(dataset: &Dataset, actions: Vec<Action>) -> Dataset {
    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "wp5b-audit",
            actions,
        )])),
        None,
    );
    CommitBuilder::new(Arc::new(dataset.clone()))
        .with_experimental_composite_operations(true)
        .execute(transaction)
        .await
        .unwrap()
}

// ---------------------------------------------------------------------------
// Root-group Q4 intermediate state
// ---------------------------------------------------------------------------

fn root_q4_schema() -> Arc<ArrowSchema> {
    int_schema(&["a1", "a2", "b1", "b2", "b3", "b4"])
}

async fn root_q4_dataset(
    uri: &str,
) -> (
    Dataset,
    tempfile::TempDir,
    tempfile::TempDir,
    tempfile::TempDir,
) {
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let base3 = tempfile::tempdir().unwrap();
    let schema = root_q4_schema();
    let batches = int_batches(&schema, 2);
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![
                create_spec("nonroot", &["a1", "a2"], Some(1)),
                create_spec("rootgroup", &["b1", "b2", "b3", "b4"], None),
            ],
            initial_bases: Some(vec![
                open_base(1, base1.path(), "wp5b-base1"),
                open_base(2, base2.path(), "wp5b-base2"),
                open_base(3, base3.path(), "wp5b-base3"),
            ]),
            data_storage_version: Some(LanceFileVersion::V2_2),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    (dataset, base1, base2, base3)
}

/// A root group (`base_id = None`) with two co-located root indices, one
/// explicit fast index on another false base and one root/global index moves to
/// a false base:
///
/// * the data commit moves only the data and sets the definition base
///   (`None -> Some(target)`); both co-located indices stay at `base_id = None`
///   (the root-group Q4 intermediate exception);
/// * the retry commits only the index relocation: both root indices move with
///   the same UUID/owner/digest to the target in one index commit, while the
///   explicit fast index and the root/global index stay where they were;
/// * old versions remain readable; a third call is a no-op; the single-version
///   listing and the diff report `q4_intermediate` only for the root-group
///   intermediate state and never for the explicit fast or global index.
#[tokio::test]
async fn root_group_q4_relocates_colocated_root_indices_while_fast_and_global_stay() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, base1, base2, base3) = root_q4_dataset(uri).await;
    let base1_id = base_id_for_path(&dataset, base1.path());
    let base2_id = base_id_for_path(&dataset, base2.path());
    let base3_id = base_id_for_path(&dataset, base3.path());
    let nonroot = group_id(&dataset, "nonroot");
    let root_group = group_id(&dataset, "rootgroup");

    // Two co-located root-group indices at the dataset root.
    let owned_b1 = dataset
        .create_group_index(
            root_group,
            &["b1"],
            IndexType::BTree,
            Some("owned_b1".to_string()),
            &ScalarIndexParams::default(),
            true,
            None,
        )
        .await
        .unwrap();
    let owned_b2 = dataset
        .create_group_index(
            root_group,
            &["b2"],
            IndexType::BTree,
            Some("owned_b2".to_string()),
            &ScalarIndexParams::default(),
            true,
            None,
        )
        .await
        .unwrap();
    // Explicit fast placement: a base-pinned build is auto-owned by the root
    // group and placed on base 2.
    let fast_b3 = dataset
        .create_index_on_base(
            &["b3"],
            IndexType::BTree,
            Some("fast_b3".to_string()),
            &ScalarIndexParams::default(),
            true,
            base2_id,
        )
        .await
        .unwrap();
    // Root/global: a root build stays root/global even over a group's field.
    let global_b4 = dataset
        .create_index(
            &["b4"],
            IndexType::BTree,
            Some("global_b4".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    for owned in [&owned_b1, &owned_b2] {
        assert_eq!(owned.column_group_id, Some(root_group));
        assert_eq!(owned.base_id, None, "co-located at the root");
    }
    assert_eq!(fast_b3.column_group_id, Some(root_group));
    assert_eq!(fast_b3.base_id, Some(base2_id), "explicit fast placement");
    assert_eq!(global_b4.column_group_id, None);
    assert_eq!(global_b4.base_id, None, "root/global placement");

    let owned_b1_uuid = owned_b1.uuid;
    let owned_b2_uuid = owned_b2.uuid;
    let fast_uuid = fast_b3.uuid;
    let global_uuid = global_b4.uuid;
    let owned_b1_files = owned_b1.files.clone().expect("digest-bearing files");
    let owned_b2_files = owned_b2.files.clone().expect("digest-bearing files");
    let owned_b1_digest = owned_b1.content_digest.clone();
    let owned_b2_digest = owned_b2.content_digest.clone();
    assert_eq!(owned_b1.column_group_id, Some(root_group));
    assert!(!owned_b1_files.is_empty());

    let expected_a1 = values(&dataset, "a1").await;
    let expected_b1 = values(&dataset, "b1").await;
    let expected_b2 = values(&dataset, "b2").await;
    let version_before = dataset.version_id();

    // Block only the second commit: an unexpected object sits in the target
    // directory of the first co-located root index.
    let target_store = dataset.storage(Some(base3_id)).await.unwrap();
    let target_index_dir = dataset
        .index_dir_for_base(Some(base3_id))
        .unwrap()
        .join(owned_b1_uuid.to_string());
    let stray = target_index_dir.join("stray.idx");
    target_store
        .put(&stray, &Bytes::from_static(b"stray"))
        .await
        .unwrap();
    let error = dataset
        .move_column_group("rootgroup", "v1", base3_id)
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("unexpected object"),
        "unexpected error: {error}"
    );

    // Intermediate version: data moved, root indices still at the root.
    let intermediate = Dataset::open(uri).await.unwrap();
    let intermediate_version = version_before + 1;
    assert_eq!(intermediate.version_id(), intermediate_version);
    let mid_group = group_info(&intermediate, "rootgroup");
    assert_eq!(mid_group.group_id, root_group);
    assert_eq!(mid_group.base_id, Some(base3_id));
    let mid_object = group_object(&intermediate, root_group).await;
    assert!(
        mid_object
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .all(|file| file.base_id == Some(base3_id)),
        "the root group's data files must move to the target base"
    );
    for name in ["owned_b1", "owned_b2"] {
        let index = index_by_name(&intermediate, name).await;
        assert_eq!(
            index.base_id, None,
            "the root group intermediate keeps its co-located index at the root"
        );
        assert_eq!(index.column_group_id, Some(root_group));
    }
    let mid_fast = index_by_name(&intermediate, "fast_b3").await;
    assert_eq!(mid_fast.base_id, Some(base2_id));
    assert_eq!(mid_fast.column_group_id, Some(root_group));
    let mid_global = index_by_name(&intermediate, "global_b4").await;
    assert_eq!(mid_global.base_id, None);
    assert_eq!(mid_global.column_group_id, None);
    let mid_root_names: Vec<String> = root_indices(&intermediate)
        .await
        .into_iter()
        .map(|index| index.name)
        .collect();
    assert_eq!(
        mid_root_names,
        vec!["global_b4".to_string()],
        "the root index section must not hold a copy of a group-owned root index"
    );
    // Explicit ownership is independent of placement: the group object owns
    // all three group-owned indices, at the root (co-located) or at the
    // explicit fast base.
    let mut mid_group_indices: Vec<(String, Option<u32>)> = mid_object
        .indices
        .iter()
        .map(|index| (index.name.clone(), index.base_id))
        .collect();
    mid_group_indices.sort();
    assert_eq!(
        mid_group_indices,
        vec![
            ("fast_b3".to_string(), Some(base2_id)),
            ("owned_b1".to_string(), None),
            ("owned_b2".to_string(), None),
        ],
        "the intermediate group object owns both co-located root indices and the explicit fast one"
    );
    assert_eq!(
        values(&intermediate, "b1").await,
        expected_b1,
        "the intermediate version reads the moved data"
    );
    assert!(filtered_rows(&intermediate, "b1 = 200").await > 0);
    assert!(filtered_rows(&intermediate, "b2 = 300").await > 0);

    // Old version: still at the root, with the co-located indices at the root.
    let old = intermediate.checkout_version(version_before).await.unwrap();
    assert_eq!(group_info(&old, "rootgroup").base_id, None);
    assert_eq!(index_by_name(&old, "owned_b1").await.base_id, None);
    assert_eq!(
        index_by_name(&old, "owned_b1").await.column_group_id,
        Some(root_group)
    );
    assert_eq!(index_by_name(&old, "fast_b3").await.base_id, Some(base2_id));
    assert_eq!(values(&old, "b1").await, expected_b1);
    assert_eq!(values(&old, "a1").await, expected_a1);

    // Single-version listing: only the root group's co-located indices are a
    // Q4 intermediate state; the explicit fast and global indices are not.
    let intermediate_artifacts = intermediate
        .index_artifacts(Some(intermediate_version))
        .await
        .unwrap();
    let q4: Vec<String> = intermediate_artifacts
        .warnings
        .iter()
        .filter(|warning| warning.code == ArtifactWarningCode::Q4Intermediate)
        .filter_map(|warning| warning.uuid.clone())
        .collect();
    assert_eq!(
        q4.iter().cloned().collect::<HashSet<_>>(),
        HashSet::from([owned_b1_uuid.to_string(), owned_b2_uuid.to_string()]),
        "warnings: {:?}",
        intermediate_artifacts.warnings
    );
    assert!(
        intermediate_artifacts
            .warnings
            .iter()
            .all(|warning| warning.index.as_deref() != Some("fast_b3")
                && warning.index.as_deref() != Some("global_b4")),
        "explicit fast/global must not be flagged: {:?}",
        intermediate_artifacts.warnings
    );
    assert_eq!(
        intermediate_artifacts
            .logical_index("owned_b1")
            .unwrap()
            .base_id,
        None
    );
    assert_eq!(
        intermediate_artifacts
            .logical_index("owned_b1")
            .unwrap()
            .column_group_id,
        Some(root_group)
    );
    assert_eq!(
        intermediate_artifacts
            .logical_index("fast_b3")
            .unwrap()
            .base_id,
        Some(base2_id)
    );
    assert_eq!(
        intermediate_artifacts
            .logical_index("global_b4")
            .unwrap()
            .column_group_id,
        None
    );

    // Diff to the intermediate version: only the group base changed; the index
    // itself is reported as Q4 intermediate, never as changed.
    let diff_inter = intermediate
        .index_artifact_diff(version_before, intermediate_version)
        .await
        .unwrap();
    assert!(
        diff_inter.changed.is_empty(),
        "changed: {:?}",
        diff_inter.changed
    );
    assert_eq!(diff_inter.group_changes.len(), 1);
    assert_eq!(diff_inter.group_changes[0].group_id, root_group);
    assert_eq!(
        diff_inter.group_changes[0].changes,
        vec![GroupChangeKind::BaseChanged]
    );
    assert_eq!(
        diff_inter.group_changes[0].old.as_ref().unwrap().base_id,
        None
    );
    assert_eq!(
        diff_inter.group_changes[0].new.as_ref().unwrap().base_id,
        Some(base3_id)
    );
    let q4: HashSet<String> = diff_inter
        .warnings
        .iter()
        .filter(|warning| warning.code == ArtifactWarningCode::Q4Intermediate)
        .filter_map(|warning| warning.uuid.clone())
        .collect();
    assert_eq!(
        q4,
        HashSet::from([owned_b1_uuid.to_string(), owned_b2_uuid.to_string()]),
        "warnings: {:?}",
        diff_inter.warnings
    );
    assert!(diff_inter.prewarm_plan().prewarm.is_empty());

    // Retry after clearing the obstruction: only the index relocation lands.
    let mut retry = intermediate;
    let intermediate_store = retry.storage(Some(base3_id)).await.unwrap();
    intermediate_store.delete(&stray).await.unwrap();
    retry
        .move_column_group("rootgroup", "v1", base3_id)
        .await
        .unwrap();
    assert_eq!(
        retry.version_id(),
        version_before + 2,
        "the retry must commit only the index relocation"
    );
    // Reopen so the index-section position matches the committed manifest.
    let finished = Dataset::open(uri).await.unwrap();
    let final_version = version_before + 2;
    assert_eq!(finished.version_id(), final_version);
    let target_store = finished.storage(Some(base3_id)).await.unwrap();
    let root_store = finished.storage(None).await.unwrap();
    let target_index_dir = finished.index_dir_for_base(Some(base3_id)).unwrap();
    let root_index_dir = finished.index_dir_for_base(None).unwrap();
    for (name, uuid, digest, files) in [
        (
            "owned_b1",
            owned_b1_uuid,
            owned_b1_digest.clone(),
            owned_b1_files.clone(),
        ),
        (
            "owned_b2",
            owned_b2_uuid,
            owned_b2_digest.clone(),
            owned_b2_files.clone(),
        ),
    ] {
        let index = index_by_name(&finished, name).await;
        assert_eq!(index.uuid, uuid, "relocation keeps the segment UUID");
        assert_eq!(index.column_group_id, Some(root_group));
        assert_eq!(
            index.base_id,
            Some(base3_id),
            "the root-group index relocation must land on the target base"
        );
        assert_eq!(index.content_digest, digest, "relocation keeps the digest");
        assert_eq!(
            index.files,
            Some(files.clone()),
            "relocation keeps the same files (path/size/digest)"
        );
        let target_dir = target_index_dir.clone().join(uuid.to_string());
        for file in &files {
            assert!(
                target_store
                    .exists(&target_dir.clone().join(file.path.as_str()))
                    .await
                    .unwrap(),
                "index file {} must exist on the target base",
                file.path
            );
            assert!(
                root_store
                    .exists(
                        &root_index_dir
                            .clone()
                            .join(uuid.to_string())
                            .join(file.path.as_str())
                    )
                    .await
                    .unwrap(),
                "the source copy of {} must stay at the root for old versions",
                file.path
            );
        }
    }
    let final_fast = index_by_name(&finished, "fast_b3").await;
    assert_eq!(final_fast.uuid, fast_uuid);
    assert_eq!(
        final_fast.base_id,
        Some(base2_id),
        "explicit fast stays put"
    );
    assert_eq!(final_fast.column_group_id, Some(root_group));
    let final_global = index_by_name(&finished, "global_b4").await;
    assert_eq!(final_global.uuid, global_uuid);
    assert_eq!(final_global.base_id, None, "root/global stays put");
    assert_eq!(final_global.column_group_id, None);
    let final_root_names: Vec<String> = root_indices(&finished)
        .await
        .into_iter()
        .map(|index| index.name)
        .collect();
    assert_eq!(final_root_names, vec!["global_b4".to_string()]);
    let final_object = group_object(&finished, root_group).await;
    let mut final_group_indices: Vec<(String, Option<u32>, Option<u32>)> = final_object
        .indices
        .iter()
        .map(|index| (index.name.clone(), index.base_id, index.column_group_id))
        .collect();
    final_group_indices.sort();
    assert_eq!(
        final_group_indices,
        vec![
            ("fast_b3".to_string(), Some(base2_id), Some(root_group)),
            ("owned_b1".to_string(), Some(base3_id), Some(root_group)),
            ("owned_b2".to_string(), Some(base3_id), Some(root_group)),
        ],
        "the final group object owns the relocated root indices and the explicit fast one"
    );
    assert!(
        final_object
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .all(|file| file.base_id == Some(base3_id))
    );
    let untouched = group_info(&finished, "nonroot");
    assert_eq!(untouched.group_id, nonroot);
    assert_eq!(untouched.base_id, Some(base1_id));
    assert_eq!(values(&finished, "a1").await, expected_a1);
    assert_eq!(values(&finished, "b1").await, expected_b1);
    assert_eq!(values(&finished, "b2").await, expected_b2);
    assert!(filtered_rows(&finished, "b1 = 200").await > 0);
    assert!(filtered_rows(&finished, "b2 = 300").await > 0);

    // Old version remains readable after the relocation.
    let old = finished.checkout_version(version_before).await.unwrap();
    assert_eq!(group_info(&old, "rootgroup").base_id, None);
    assert_eq!(index_by_name(&old, "owned_b1").await.base_id, None);
    assert_eq!(index_by_name(&old, "owned_b2").await.base_id, None);
    assert_eq!(values(&old, "b1").await, expected_b1);

    // Final listing and diffs: relocations only, no Q4 warnings.
    let final_artifacts: IndexArtifacts = finished.index_artifacts(None).await.unwrap();
    assert!(
        final_artifacts
            .warnings
            .iter()
            .all(|warning| warning.code != ArtifactWarningCode::Q4Intermediate),
        "warnings: {:?}",
        final_artifacts.warnings
    );
    assert_eq!(
        final_artifacts
            .groups
            .iter()
            .find(|group| group.group_id == root_group)
            .unwrap()
            .base_id,
        Some(base3_id)
    );
    let diff_final = finished
        .index_artifact_diff(version_before, final_version)
        .await
        .unwrap();
    assert_eq!(
        diff_final.changed.len(),
        2,
        "changed: {:?}",
        diff_final.changed
    );
    for change in &diff_final.changed {
        assert_eq!(change.change_kind, ChangeKind::Relocation);
        assert_eq!(change.old.base_id, None);
        assert_eq!(change.new.base_id, Some(base3_id));
        assert_eq!(change.old_owner, Some(root_group));
        assert_eq!(change.new_owner, Some(root_group));
    }
    let prewarm: HashSet<String> = diff_final.prewarm_plan().prewarm.into_iter().collect();
    assert_eq!(
        prewarm,
        HashSet::from([owned_b1_uuid.to_string(), owned_b2_uuid.to_string()])
    );
    assert!(
        diff_final
            .warnings
            .iter()
            .all(|warning| warning.code != ArtifactWarningCode::Q4Intermediate)
    );
    assert_eq!(diff_final.group_changes.len(), 1);
    // Intermediate -> final: relocation only, no group change, no Q4 warning.
    let diff_second = finished
        .index_artifact_diff(intermediate_version, final_version)
        .await
        .unwrap();
    assert_eq!(diff_second.changed.len(), 2);
    assert!(
        diff_second
            .changed
            .iter()
            .all(|change| change.change_kind == ChangeKind::Relocation
                && change.old.base_id.is_none()
                && change.new.base_id == Some(base3_id))
    );
    assert!(diff_second.group_changes.is_empty());
    assert!(
        diff_second
            .warnings
            .iter()
            .all(|warning| warning.code != ArtifactWarningCode::Q4Intermediate)
    );

    // A further call is a no-op: data and both root indices are already moved.
    let mut again = Dataset::open(uri).await.unwrap();
    again
        .move_column_group("rootgroup", "v1", base3_id)
        .await
        .unwrap();
    assert_eq!(
        again.version_id(),
        final_version,
        "a repeated move must not allocate a version"
    );
}

// ---------------------------------------------------------------------------
// Legacy file_base override is gone: publish refuses a base mismatch
// ---------------------------------------------------------------------------

/// A group's data file must live on the base its definition names. Publishing a
/// manifest whose group file is on a different base is refused with the
/// actionable Q4/regroup error; the commit does not fall back to rebasing the
/// group from the file (the removed legacy `file_base` override).
#[tokio::test]
async fn publish_refuses_a_group_file_off_its_definition_base_instead_of_rebasing() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let schema = int_schema(&["a", "b"]);
    let batches = int_batches(&schema, 2);
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![create_spec("labels", &["a", "b"], Some(1))],
            initial_bases: Some(vec![open_base(1, base1.path(), "wp5b-labels-base")]),
            data_storage_version: Some(LanceFileVersion::V2_2),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let labels = group_id(&dataset, "labels");
    let version_before = dataset.version_id();
    assert_eq!(group_info(&dataset, "labels").base_id, Some(1));
    let group = group_object(&dataset, labels).await;
    assert!(
        group
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .all(|file| file.base_id == Some(1)),
        "precondition: the group's data lives on its definition base"
    );

    // Build a candidate manifest that moves the definition back to the root
    // while the data files stay on base 1. A writer that still derived the
    // group's base from its files (`file_base` override) would accept this.
    let mut candidate = dataset.manifest().clone();
    candidate.version += 1;
    candidate
        .column_groups
        .iter_mut()
        .find(|definition| definition.group_id == labels)
        .unwrap()
        .base_id = None;
    let error = commit_raw_manifest(&dataset, &mut candidate, None)
        .await
        .expect_err("publishing a group file off its definition base must be refused");
    let message = error.to_string();
    assert!(
        message.contains("move_column_group")
            || message.contains("RegroupColumnGroupsRequest")
            || message.contains("definition"),
        "unexpected error: {message}"
    );
    assert!(
        message.contains("data file") || message.contains("base"),
        "unexpected error: {message}"
    );

    // Nothing was published and the old version still reads from base 1.
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), version_before);
    assert_eq!(group_info(&reopened, "labels").base_id, Some(1));
    assert_eq!(values(&reopened, "a").await.len(), 2 * ROWS);
}

// ---------------------------------------------------------------------------
// Managed blob and lineage placement
// ---------------------------------------------------------------------------

fn blob_schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("col_0", DataType::Int32, true),
        complete_blob_v2_field("blob", true),
    ]))
}

fn blob_batch(schema: &Arc<ArrowSchema>, offset: i32) -> RecordBatch {
    let id = Arc::new(Int32Array::from_iter_values(
        (0..ROWS).map(|row| offset + row as i32),
    )) as ArrayRef;
    let col = Arc::new(Int32Array::from_iter_values(
        (0..ROWS).map(|row| offset + 100 + row as i32),
    )) as ArrayRef;
    let blob = complete_blob_v2_array(
        (0..ROWS).map(|_| Some(b"hello".to_vec())).collect(),
        vec![None; ROWS],
        vec![None; ROWS],
        vec![None; ROWS],
        None,
    );
    RecordBatch::try_new(schema.clone(), vec![id, col, blob]).unwrap()
}

fn blob_batches(schema: &Arc<ArrowSchema>, fragments: usize) -> Vec<RecordBatch> {
    (0..fragments)
        .map(|fragment| blob_batch(schema, (fragment * 1000) as i32))
        .collect()
}

/// A grouped table with a false-base group (`labels`: `id`, `col_0` on base 1)
/// and a root group (`docs`) that holds the blob column. The root group is
/// created with one V2 `AddColumnGroup` action on the existing ungrouped blob
/// field: a root group may hold a blob, a false-base group may not.
async fn blob_grouped_dataset(uri: &str) -> (Dataset, tempfile::TempDir, tempfile::TempDir) {
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let schema = blob_schema();
    let batches = blob_batches(&schema, 2);
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![create_spec("labels", &["id", "col_0"], Some(1))],
            initial_bases: Some(vec![
                open_base(1, base1.path(), "wp5b-blob-base1"),
                open_base(2, base2.path(), "wp5b-blob-base2"),
            ]),
            data_storage_version: Some(LanceFileVersion::V2_2),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let blob_id = field_id(&dataset, "blob");
    let add = AddColumnGroup::try_new(
        0,
        "docs".to_string(),
        "v1".to_string(),
        vec![FieldRef::Committed(blob_id)],
        None,
    )
    .unwrap();
    let dataset = commit_actions(&dataset, vec![Action::AddColumnGroup(add)]).await;
    (dataset, base1, base2)
}

/// Every file carrying the blob field is at the dataset root, and every live
/// group data file is on the group's base.
fn assert_blob_at_root_and_group_on_base(dataset: &Dataset, group_base: Option<u32>) {
    // Field ids may be freshly assigned by a grouped overwrite, so resolve the
    // blob field on the dataset being inspected.
    let blob_id = field_id(dataset, "blob");
    let owners = lance_table::format::top_level_owner_map(&dataset.schema().fields);
    let mut saw_blob = false;
    let mut saw_group = false;
    for fragment in dataset.manifest().fragments.iter() {
        for file in fragment.files.iter() {
            if file.fields.contains(&blob_id) {
                saw_blob = true;
                assert_eq!(
                    file.base_id, None,
                    "blob file `{}` must stay at the dataset root",
                    file.path
                );
            } else if file
                .fields
                .iter()
                .any(|id| *id != TOMBSTONE_FIELD_ID && owners.contains_key(id))
            {
                saw_group = true;
                assert_eq!(
                    file.base_id, group_base,
                    "group file `{}` must stay on its group base",
                    file.path
                );
            }
        }
    }
    assert!(saw_blob, "a blob data file must exist at the root");
    assert!(saw_group, "a grouped data file must exist");
}

/// A root group carrying a managed blob cannot move to a false base (Q4 and 3A
/// both refuse it before writing); a non-blob group still moves, while the blob
/// group and its data stay at the root and old versions stay readable.
#[tokio::test]
async fn blob_root_group_refuses_q4_and_regroup_to_false_base_while_non_blob_group_moves() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, base1, base2) = blob_grouped_dataset(uri).await;
    let base1_id = base_id_for_path(&dataset, base1.path());
    let base2_id = base_id_for_path(&dataset, base2.path());
    let docs = group_id(&dataset, "docs");
    assert_eq!(group_info(&dataset, "docs").base_id, None);
    assert_eq!(group_info(&dataset, "labels").base_id, Some(base1_id));
    assert_blob_at_root_and_group_on_base(&dataset, Some(base1_id));
    let expected_id = values(&dataset, "id").await;
    let expected_blob_rows = blob_rows(&dataset).await;
    let version_before = dataset.version_id();
    let definitions_before = dataset.manifest().column_groups.clone();

    // Q4: a root group with a blob member cannot move to a false base.
    let error = dataset
        .move_column_group("docs", "v1", base2_id)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("blob"), "{error}");
    assert_eq!(dataset.version_id(), version_before);
    assert_eq!(dataset.manifest().column_groups, definitions_before);
    assert_eq!(
        std::fs::read_dir(base2.path()).unwrap().count(),
        0,
        "a refused Q4 move must not write to the target base"
    );

    // 3A: regrouping the blob group onto a false base is refused before any write.
    let error = dataset
        .regroup_column_groups(RegroupColumnGroupsRequest {
            source_groups: vec![docs],
            groups: vec![RegroupGroup::retain(docs, ["blob"]).with_base(base2_id)],
        })
        .await
        .unwrap_err();
    assert!(error.to_string().contains("blob"), "{error}");
    assert_eq!(dataset.version_id(), version_before);
    assert_eq!(dataset.manifest().column_groups, definitions_before);
    assert_eq!(std::fs::read_dir(base2.path()).unwrap().count(), 0);

    // Positive: the non-blob group moves to base 2, the blob group stays at the
    // root, and the old version still reads from base 1.
    dataset
        .move_column_group("labels", "v1", base2_id)
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), version_before + 1);
    assert_eq!(group_info(&dataset, "labels").base_id, Some(base2_id));
    assert_eq!(group_info(&dataset, "docs").group_id, docs);
    assert_eq!(group_info(&dataset, "docs").base_id, None);
    assert_blob_at_root_and_group_on_base(&dataset, Some(base2_id));
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(values(&reopened, "id").await, expected_id);
    assert_eq!(blob_rows(&reopened).await, expected_blob_rows);
    let old = reopened.checkout_version(version_before).await.unwrap();
    assert_eq!(group_info(&old, "labels").base_id, Some(base1_id));
    assert_eq!(values(&old, "id").await, expected_id);
    assert_eq!(blob_rows(&old).await, expected_blob_rows);
}

/// Blob data stays at the root across append, update, compaction and overwrite,
/// and a 3A base change of a non-blob group keeps the root blob group in place.
#[tokio::test]
async fn blob_stays_at_root_across_append_update_compaction_overwrite_and_regroup() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, base1, base2) = blob_grouped_dataset(uri).await;
    let base1_id = base_id_for_path(&dataset, base1.path());
    let base2_id = base_id_for_path(&dataset, base2.path());
    let docs = group_id(&dataset, "docs");
    let labels = group_id(&dataset, "labels");
    let definitions_before = dataset.manifest().column_groups.clone();

    // Append: one group file on the group's base plus one root blob file per
    // fragment; groups are unchanged.
    let append_version = dataset.version_id();
    let schema = blob_schema();
    let append_batch = blob_batch(&schema, 2000);
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(append_batch)], schema),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), append_version + 1);
    assert_eq!(dataset.manifest().column_groups, definitions_before);
    assert_blob_at_root_and_group_on_base(&dataset, Some(base1_id));
    assert_eq!(dataset.count_rows(None).await.unwrap(), 3 * ROWS);
    let ids = values(&dataset, "id").await;
    assert!(ids.contains(&2000), "the appended row is visible");
    assert_eq!(blob_rows(&dataset).await, 3 * ROWS);
    let old = dataset.checkout_version(append_version).await.unwrap();
    assert_eq!(values(&old, "id").await.len(), 2 * ROWS);

    // Update: the grouped writer rewrites rows but still keeps blob files at
    // the root and group files on the group's base.
    let update_version = dataset.version_id();
    let expected_col = values(&dataset, "col_0").await;
    let updated = UpdateBuilder::new(Arc::new(dataset.clone()))
        .update_where("id >= 0")
        .unwrap()
        .set("col_0", "col_0 + 1000")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;
    dataset = Arc::try_unwrap(updated).unwrap_or_else(|dataset| dataset.as_ref().clone());
    assert_eq!(dataset.version_id(), update_version + 1);
    assert_eq!(dataset.manifest().column_groups, definitions_before);
    assert_blob_at_root_and_group_on_base(&dataset, Some(base1_id));
    let updated_col = values(&dataset, "col_0").await;
    assert_eq!(updated_col.len(), expected_col.len());
    assert_eq!(updated_col[0], expected_col[0] + 1000);
    assert_eq!(blob_rows(&dataset).await, 3 * ROWS);
    let old = dataset.checkout_version(update_version).await.unwrap();
    assert_eq!(values(&old, "col_0").await, expected_col);

    // Append another batch so compaction has more than one fragment to merge
    // (an update may already have consolidated its rewrite into one fragment).
    let second_append = dataset.version_id();
    let second_batch = blob_batch(&blob_schema(), 3000);
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(second_batch)], blob_schema()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), second_append + 1);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 4 * ROWS);
    assert_blob_at_root_and_group_on_base(&dataset, Some(base1_id));

    // Compaction: groups, bases and root blob placement survive the rewrite.
    let compact_version = dataset.version_id();
    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert!(dataset.version_id() > compact_version);
    assert_eq!(dataset.manifest().column_groups, definitions_before);
    assert_blob_at_root_and_group_on_base(&dataset, Some(base1_id));
    assert_eq!(dataset.count_rows(None).await.unwrap(), 4 * ROWS);
    assert_eq!(blob_rows(&dataset).await, 4 * ROWS);

    // 3A: move the non-blob group to base 2 while the root blob group is
    // retained; blob data stays at the root and the table stays readable.
    let regroup_version = dataset.version_id();
    dataset
        .regroup_column_groups(RegroupColumnGroupsRequest {
            source_groups: vec![labels],
            groups: vec![RegroupGroup::retain(labels, ["id", "col_0"]).with_base(base2_id)],
        })
        .await
        .unwrap();
    assert!(dataset.version_id() > regroup_version);
    assert_eq!(group_info(&dataset, "labels").base_id, Some(base2_id));
    assert_eq!(group_info(&dataset, "docs").group_id, docs);
    assert_eq!(group_info(&dataset, "docs").base_id, None);
    assert_blob_at_root_and_group_on_base(&dataset, Some(base2_id));
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(values(&reopened, "id").await.len(), 4 * ROWS);
    assert_eq!(blob_rows(&reopened).await, 4 * ROWS);

    // Overwrite: explicit specs rebuild the layout on the registered base; the
    // blob stays ungrouped at the root and the old versions stay readable.
    let pre_overwrite = reopened.version_id();
    let expected_id_before_overwrite = values(&reopened, "id").await;
    let overwrite_schema = blob_schema();
    let overwrite_batch = blob_batch(&overwrite_schema, 5000);
    let overwritten = Dataset::write(
        RecordBatchIterator::new(vec![Ok(overwrite_batch)], overwrite_schema),
        uri,
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            max_rows_per_file: ROWS,
            column_group_specs: vec![create_spec("labels", &["id", "col_0"], Some(base2_id))],
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(overwritten.version_id() > pre_overwrite);
    assert_eq!(overwritten.manifest().column_groups.len(), 1);
    assert_eq!(group_info(&overwritten, "labels").base_id, Some(base2_id));
    assert_eq!(overwritten.count_rows(None).await.unwrap(), ROWS);
    assert_eq!(
        values(&overwritten, "id").await,
        (5000..5000 + ROWS as i32).collect::<Vec<_>>()
    );
    assert_eq!(blob_rows(&overwritten).await, ROWS);
    assert_blob_at_root_and_group_on_base(&overwritten, Some(base2_id));
    let old = overwritten.checkout_version(pre_overwrite).await.unwrap();
    assert_eq!(values(&old, "id").await, expected_id_before_overwrite);
    assert_eq!(blob_rows(&old).await, 4 * ROWS);
}

fn lineage_schema() -> Arc<ArrowSchema> {
    int_schema(&["id", "a", "b"])
}

/// A stable-row-id grouped table whose update spills row lineage to hidden
/// data-file columns: the hidden lineage file stays at the root across a Q4
/// move of a root group, row ids stay stable, and old versions remain readable.
#[tokio::test]
async fn stable_row_id_q4_keeps_row_ids_and_leaves_hidden_lineage_at_root() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let schema = lineage_schema();
    let batches = int_batches(&schema, 2);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            enable_stable_row_ids: true,
            data_storage_version: Some(LanceFileVersion::Stable),
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![
                create_spec("root_data", &["id", "a"], None),
                create_spec("other", &["b"], Some(1)),
            ],
            initial_bases: Some(vec![
                open_base(1, base1.path(), "wp5b-lineage-base1"),
                open_base(2, base2.path(), "wp5b-lineage-base2"),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let base1_id = base_id_for_path(&dataset, base1.path());
    let base2_id = base_id_for_path(&dataset, base2.path());
    assert!(dataset.manifest().uses_stable_row_ids());

    // Spill row lineage to hidden data-file columns, then update rows.
    dataset
        .update_config([
            ("lance.row_lineage.spill", "true"),
            ("lance.row_lineage.inline_max_bytes", "0"),
        ])
        .await
        .unwrap();
    let updated = UpdateBuilder::new(Arc::new(dataset.clone()))
        .update_where("id >= 4")
        .unwrap()
        .set("a", "a + 100")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;
    let mut dataset = Arc::try_unwrap(updated).unwrap_or_else(|dataset| dataset.as_ref().clone());

    // The update spilled row lineage into a hidden file at the root.
    let mut spilled_count = 0usize;
    let mut lineage_file_keys: BTreeSet<(String, Option<u32>)> = BTreeSet::new();
    for fragment in dataset.manifest().fragments.iter() {
        if !matches!(fragment.row_id_meta, Some(RowIdMeta::Column)) {
            continue;
        }
        spilled_count += 1;
        assert!(
            !fragment.spilled_row_lineage_field_ids().is_empty(),
            "a spilled fragment must name its hidden lineage fields"
        );
        let lineage_file = fragment
            .row_lineage_file(ROW_ID_FIELD_ID)
            .unwrap()
            .expect("a spilled fragment must carry a hidden lineage file");
        assert_eq!(
            lineage_file.base_id, None,
            "the hidden lineage file stays at the dataset root"
        );
        lineage_file_keys.insert((lineage_file.path.clone(), lineage_file.base_id));
    }
    assert!(
        spilled_count > 0,
        "the update must spill row ids to a hidden column"
    );
    assert!(!lineage_file_keys.is_empty());

    // Record the stable row id of every row before the move.
    let rows_before = row_ids_by_id(&dataset).await;
    let expected_b = values(&dataset, "b").await;
    let version_before = dataset.version_id();

    // Q4: move the root group to base 2. The visible group data moves; the
    // hidden lineage file stays at the root.
    dataset
        .move_column_group("root_data", "v1", base2_id)
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), version_before + 1);
    let moved = group_info(&dataset, "root_data");
    assert_eq!(moved.base_id, Some(base2_id));
    assert_eq!(group_info(&dataset, "other").base_id, Some(base1_id));
    let moved_object = group_object(&dataset, moved.group_id).await;
    assert!(
        moved_object
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .all(|file| file.base_id == Some(base2_id)),
        "the group's visible data files must move to the target base"
    );

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        row_ids_by_id(&reopened).await,
        rows_before,
        "stable row ids must not change across a Q4 move"
    );
    assert_eq!(values(&reopened, "b").await, expected_b);
    let a_values = values(&reopened, "a").await;
    assert_eq!(a_values.len(), 2 * ROWS);
    assert_eq!(
        a_values[4], 204,
        "the updated value is visible after the move"
    );

    // The hidden lineage file is still reachable at the root for the current
    // version (never moved onto a false base).
    let reopened_spilled: Vec<_> = reopened
        .manifest()
        .fragments
        .iter()
        .filter(|fragment| matches!(fragment.row_id_meta, Some(RowIdMeta::Column)))
        .collect();
    assert_eq!(reopened_spilled.len(), spilled_count);
    for fragment in reopened_spilled {
        let lineage_file = fragment
            .row_lineage_file(ROW_ID_FIELD_ID)
            .unwrap()
            .expect("the hidden lineage file must survive the move");
        assert_eq!(
            lineage_file.base_id, None,
            "Q4 must not move the hidden lineage file onto a false base"
        );
    }
    assert!(
        reopened
            .manifest()
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .filter(|file| file.fields.contains(&ROW_ID_FIELD_ID))
            .all(|file| file.base_id.is_none()),
        "no hidden lineage file may live on a false base"
    );

    // Old version readable and unchanged.
    let old = reopened.checkout_version(version_before).await.unwrap();
    assert_eq!(group_info(&old, "root_data").base_id, None);
    assert_eq!(row_ids_by_id(&old).await, rows_before);
    assert_eq!(values(&old, "b").await, expected_b);

    // Listing has no false-base lineage residual warning: the remnant is at
    // the root, where hidden lineage data belongs.
    let artifacts = reopened.index_artifacts(None).await.unwrap();
    assert!(
        artifacts
            .warnings
            .iter()
            .all(|warning| warning.code != ArtifactWarningCode::HiddenLineageResidual),
        "warnings: {:?}",
        artifacts.warnings
    );
}

/// Map each logical row's user `id` to its stable `_rowid`, so a move can be
/// checked for row-id stability regardless of scan order.
async fn row_ids_by_id(dataset: &Dataset) -> BTreeMap<i32, u64> {
    let batch = dataset
        .scan()
        .project(&["id", ROW_ID])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = batch
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec();
    let row_ids = batch
        .column_by_name(ROW_ID)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .values()
        .to_vec();
    ids.into_iter().zip(row_ids).collect()
}

// ---------------------------------------------------------------------------
// Retained weak tests: D12, D63, D66, D73, D75
// ---------------------------------------------------------------------------

/// D12 control: dropping a named group keeps the group-id high-water mark and
/// never hands the id out again; unrelated group objects are untouched.
#[tokio::test]
async fn retained_d12_drop_keeps_high_water_and_never_reuses_group_ids() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = int_schema(&["c0", "c1", "c2", "c3"]);
    let batches = int_batches(&schema, 2);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(2),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.manifest().column_groups.len(), 2);
    assert_eq!(dataset.manifest().max_column_group_id, Some(1));
    let untouched: BTreeMap<u32, String> = dataset
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| (reference.group_id, reference.manifest_path.clone()))
        .collect();

    // A named group takes the next allocator id.
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("extra".into(), "c0".into())]),
            None,
            None,
            group_spec("extra", &["extra"], None),
        )
        .await
        .unwrap();
    let extra = group_id(&dataset, "extra");
    assert_eq!(extra, 2);
    assert_eq!(dataset.manifest().max_column_group_id, Some(extra));

    // Dropping the group removes its definition, reference and member field,
    // but keeps the high-water mark.
    dataset.drop_column_group("extra", "v1").await.unwrap();
    let reopened = Dataset::open(uri).await.unwrap();
    assert!(reopened.schema().field("extra").is_none());
    assert_eq!(reopened.manifest().max_column_group_id, Some(extra));
    assert_eq!(
        reopened
            .manifest()
            .column_groups
            .iter()
            .map(|definition| definition.group_id)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    let after: BTreeMap<u32, String> = reopened
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| (reference.group_id, reference.manifest_path.clone()))
        .collect();
    for (group_id, path) in &untouched {
        assert_eq!(
            after.get(group_id),
            Some(path),
            "unrelated group {group_id} object moved"
        );
    }
    assert_eq!(values(&reopened, "c0").await.len(), 2 * ROWS);

    // The next allocated group gets high_water + 1, never the dropped id.
    let mut reopened = reopened;
    reopened
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("later".into(), "c0".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    let ids: Vec<u32> = reopened
        .manifest()
        .column_groups
        .iter()
        .map(|definition| definition.group_id)
        .collect();
    assert_eq!(ids, vec![0, 1, 3]);
    assert_eq!(reopened.manifest().max_column_group_id, Some(3));
    assert!(
        reopened
            .manifest()
            .column_groups
            .iter()
            .all(|definition| definition.group_id != extra),
        "the dropped id must not be reused"
    );
    assert_eq!(
        values(&reopened, "later").await,
        values(&reopened, "c0").await
    );
}

/// D63 control: restore round-trips the full group state: definitions,
/// references, group objects, ownership/placement of a co-located index,
/// values and the never-decreasing high-water mark; restoring forward brings
/// the newer group back.
#[tokio::test]
async fn retained_d63_restore_roundtrips_group_state_index_and_values() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let schema = int_schema(&["a", "b", "c"]);
    let batches = int_batches(&schema, 2);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![
                create_spec("g1", &["a", "b"], Some(1)),
                create_spec("g2", &["c"], None),
            ],
            initial_bases: Some(vec![open_base(1, base1.path(), "wp5b-restore-base")]),
            data_storage_version: Some(LanceFileVersion::V2_2),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let g1 = group_id(&dataset, "g1");
    let base1_id = base_id_for_path(&dataset, base1.path());

    // A co-located index on g1, then a new group g3 (id 2).
    let created_index = dataset
        .create_index_on_base(
            &["a"],
            IndexType::BTree,
            Some("a_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            base1_id,
        )
        .await
        .unwrap();
    assert_eq!(created_index.column_group_id, Some(g1));
    assert_eq!(created_index.base_id, Some(base1_id));
    let restore_version = dataset.version_id();
    let definitions_at_restore = dataset.manifest().column_groups.clone();
    let refs_at_restore: BTreeMap<u32, String> = dataset
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| (reference.group_id, reference.manifest_path.clone()))
        .collect();
    let expected_a = values(&dataset, "a").await;
    let expected_b = values(&dataset, "b").await;

    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("d".into(), "a".into())]),
            None,
            None,
            group_spec("g3", &["d"], None),
        )
        .await
        .unwrap();
    let newer_version = dataset.version_id();
    let g3 = group_id(&dataset, "g3");
    assert_eq!(g3, 2);
    assert_eq!(dataset.manifest().max_column_group_id, Some(2));
    assert_eq!(values(&dataset, "d").await, expected_a);

    // Restore the older grouped version.
    let mut old = dataset.checkout_version(restore_version).await.unwrap();
    old.restore().await.unwrap();
    let restored = Dataset::open(uri).await.unwrap();
    assert!(restored.schema().field("d").is_none());
    assert_eq!(restored.manifest().column_groups, definitions_at_restore);
    let refs: BTreeMap<u32, String> = restored
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| (reference.group_id, reference.manifest_path.clone()))
        .collect();
    assert_eq!(
        refs, refs_at_restore,
        "restore reuses the target group objects"
    );
    assert_eq!(
        restored.manifest().max_column_group_id,
        Some(2),
        "restore must never decrease the group-id high-water mark"
    );
    let index = index_by_name(&restored, "a_idx").await;
    assert_eq!(index.uuid, created_index.uuid);
    assert_eq!(index.column_group_id, Some(g1));
    assert_eq!(index.base_id, Some(base1_id));
    assert_eq!(index.content_digest, created_index.content_digest);
    assert_eq!(values(&restored, "a").await, expected_a);
    assert_eq!(values(&restored, "b").await, expected_b);
    assert_eq!(values(&restored, "c").await.len(), 2 * ROWS);
    assert!(filtered_rows(&restored, "a = 0").await > 0);
    for definition in &definitions_at_restore {
        let object = group_object(&restored, definition.group_id).await;
        assert_eq!(object.field_ids, definition.field_ids);
    }

    // Restore forward to the newer grouped version: g3 and its field come back
    // under the same id, reusing the high-water mark without rewinding it.
    let mut newer = restored.checkout_version(newer_version).await.unwrap();
    newer.restore().await.unwrap();
    let forward = Dataset::open(uri).await.unwrap();
    assert_eq!(forward.manifest().max_column_group_id, Some(2));
    let g3_info = group_info(&forward, "g3");
    assert_eq!(g3_info.group_id, g3);
    assert_eq!(
        forward.schema().field("d").unwrap().id,
        g3_info.field_ids[0]
    );
    assert_eq!(values(&forward, "d").await, expected_a);
    assert_eq!(
        index_by_name(&forward, "a_idx").await.base_id,
        Some(base1_id),
        "the co-located index follows the restored layout"
    );
    let old = forward.checkout_version(restore_version).await.unwrap();
    assert_eq!(values(&old, "a").await, expected_a);
    assert!(old.schema().field("d").is_none());
}

/// D66 control: the D66 fixture's fake orphan group manifest is retained by the
/// default cleanup policy and only removed by an explicit unverified sweep;
/// live group objects and data files are kept throughout.
#[tokio::test]
async fn retained_d66_default_cleanup_keeps_orphans_until_explicit_delete() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = int_schema(&["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"]);
    let batches = int_batches(&schema, 2);
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(4),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.manifest().column_manifests.len(), 2);
    let latest = dataset.version_id();
    let expected_c5 = values(&dataset, "c5").await;

    // A fake orphan group manifest copied from a live object, plus an orphan
    // index directory that no manifest names.
    let root_store = dataset.storage(None).await.unwrap();
    let live_ref = dataset.manifest().column_manifests[0].manifest_path.clone();
    let live_path = resolve_column_manifest_path(&dataset.table_state.base, &live_ref);
    let live_bytes = root_store.read_one_all(&live_path).await.unwrap();
    let orphan_rel = "_column_manifests/zz/orphan.manifest";
    let orphan_path = resolve_column_manifest_path(&dataset.table_state.base, orphan_rel);
    root_store.put(&orphan_path, &live_bytes).await.unwrap();
    let orphan_file = dir.path().join(orphan_rel);
    let orphan_index_dir = dir
        .path()
        .join("_indices")
        .join("11111111-1111-1111-1111-111111111111");
    std::fs::create_dir_all(&orphan_index_dir).unwrap();
    let orphan_index_file = orphan_index_dir.join("stray.idx");
    std::fs::write(&orphan_index_file, b"orphan index").unwrap();

    // Default policy: young unknown objects survive and are reported as kept.
    let stats = cleanup_old_versions(
        &dataset,
        CleanupPolicy {
            before_version: Some(latest),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(
        stats.column_manifests_removed, 0,
        "the default policy must not remove an unverified group manifest"
    );
    assert!(
        orphan_file.is_file(),
        "the orphan group manifest must survive"
    );
    assert!(
        orphan_index_file.is_file(),
        "the orphan index directory must survive the default policy"
    );
    for reference in dataset.manifest().column_manifests.iter() {
        assert!(
            dir.path().join(&reference.manifest_path).is_file(),
            "live group object {} must survive",
            reference.manifest_path
        );
    }
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(values(&reopened, "c5").await, expected_c5);

    // Explicit unverified sweep: only the orphans go; live groups and data stay.
    let stats = cleanup_old_versions(
        &dataset,
        CleanupPolicy {
            before_version: Some(latest),
            delete_unverified: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(
        stats.column_manifests_removed >= 1,
        "the explicit sweep must remove the orphan group manifest"
    );
    assert!(!orphan_file.is_file(), "the orphan group manifest is gone");
    assert!(
        !orphan_index_file.is_file(),
        "the orphan index file is gone"
    );
    for reference in dataset.manifest().column_manifests.iter() {
        assert!(
            dir.path().join(&reference.manifest_path).is_file(),
            "live group object {} must survive the explicit sweep",
            reference.manifest_path
        );
    }
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(values(&reopened, "c5").await, expected_c5);
    assert_eq!(reopened.count_rows(None).await.unwrap(), 2 * ROWS);
}

/// D73 control: the plain manifest reader refuses a grouped root (it cannot
/// reassemble the hidden files) and still reads a plain root; old prototype /
/// port flags and a half-set layout flag fail closed on the dataset handle; an
/// empty B layout has no hidden grouped files, so the plain root reader accepts
/// it while the sticky layout flag and high-water mark remain.
#[tokio::test]
async fn retained_d73_plain_reader_refuses_grouped_root_and_signals_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    // Two groupable columns form two root groups; the blob column stays
    // ungrouped at the root and remains after both groups are dropped, so the
    // empty B layout still has rows to read.
    let schema = blob_schema();
    let batches = blob_batches(&schema, 2);
    let mut grouped = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone()),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(1),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Plain reader: a grouped root is refused rather than returning a manifest
    // whose grouped files look absent.
    let location = grouped.manifest_location().clone();
    let error = read_manifest(
        grouped.table_state.storage.as_ref(),
        &location.path,
        location.size,
    )
    .await
    .unwrap_err();
    assert!(
        error.to_string().contains("column-group"),
        "unexpected error: {error}"
    );

    // A plain (L0) root is still accepted by the same reader.
    let plain_dir = tempfile::tempdir().unwrap();
    let plain_uri = plain_dir.path().to_str().unwrap();
    let plain = Dataset::write(
        RecordBatchIterator::new(blob_batches(&schema, 2).into_iter().map(Ok), schema.clone()),
        plain_uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Disabled,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let location = plain.manifest_location().clone();
    let manifest = read_manifest(
        plain.table_state.storage.as_ref(),
        &location.path,
        location.size,
    )
    .await
    .unwrap();
    assert!(manifest.column_manifests.is_empty());
    assert!(!manifest.has_column_groups());

    // Handle-level flag matrix: LP flags, old port bits and a half-set layout
    // flag all fail closed.
    let mut lp = grouped.clone();
    {
        let manifest = Arc::make_mut(&mut lp.manifest);
        manifest.reader_feature_flags |= (1 << 26) | (1 << 27) | (1 << 28);
        manifest.writer_feature_flags |= (1 << 26) | (1 << 27) | (1 << 28);
    }
    let error = lp.index_artifacts(None).await.unwrap_err();
    assert!(
        matches!(
            error,
            Error::CorruptFile { .. } | Error::NotSupported { .. } | Error::InvalidInput { .. }
        ),
        "{error:?}"
    );
    let message = error.to_string();
    assert!(
        message.contains("prototype") || message.contains("column-group") || message.contains("2^"),
        "{message}"
    );

    let mut port = grouped.clone();
    {
        let manifest = Arc::make_mut(&mut port.manifest);
        manifest.reader_feature_flags |= (1 << 27) | (1 << 28);
        manifest.writer_feature_flags |= (1 << 27) | (1 << 28);
    }
    let error = port.index_artifacts(None).await.unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("2^27") || message.contains("2^28") || message.contains("FLAG_"),
        "{message}"
    );

    let mut half_set = grouped.clone();
    {
        let manifest = Arc::make_mut(&mut half_set.manifest);
        manifest.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags &= !FLAG_COLUMN_GROUP_LAYOUT;
    }
    let error = half_set.index_artifacts(None).await.unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("column-group")
            || message.contains("paired")
            || message.contains("layout"),
        "{message}"
    );

    // Bit 27 alone is reserved for #12768 and refused as unsupported rather
    // than mistaken for an old port.
    let mut future = grouped.clone();
    {
        let manifest = Arc::make_mut(&mut future.manifest);
        manifest.reader_feature_flags |= 1 << 27;
        manifest.writer_feature_flags |= 1 << 27;
    }
    let error = future.index_artifacts(None).await.unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    assert!(
        error.to_string().contains("FLAG_TYPE_PROMOTION") || error.to_string().contains("2^27"),
        "{error}"
    );

    // Empty B layout: after dropping both groups there are no hidden grouped
    // files, so the plain root reader can reassemble it; the sticky layout flag
    // and high-water mark remain and the dataset handle still reads it.
    let first_group = grouped.manifest().column_groups[0].group_id;
    let second_group = grouped.manifest().column_groups[1].group_id;
    let first_group_id = group_id_of_index(&grouped, 0);
    let second_group_id = group_id_of_index(&grouped, 1);
    assert_eq!(
        (first_group, second_group),
        (first_group_id, second_group_id)
    );
    grouped
        .name_column_group(first_group, "first", "v1")
        .await
        .unwrap();
    grouped
        .name_column_group(second_group, "second", "v1")
        .await
        .unwrap();
    grouped.drop_column_group("first", "v1").await.unwrap();
    grouped.drop_column_group("second", "v1").await.unwrap();
    let empty = Dataset::open(uri).await.unwrap();
    assert!(empty.manifest().has_column_groups());
    assert!(empty.manifest().column_manifests.is_empty());
    assert_eq!(empty.manifest().max_column_group_id, Some(1));
    assert_ne!(
        empty.manifest().reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
        0
    );
    assert_ne!(
        empty.manifest().writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
        0
    );
    let location = empty.manifest_location().clone();
    let root = read_manifest(
        empty.table_state.storage.as_ref(),
        &location.path,
        location.size,
    )
    .await
    .unwrap();
    assert!(root.column_manifests.is_empty());
    assert_eq!(root.max_column_group_id, Some(1));
    assert_eq!(empty.count_rows(None).await.unwrap(), 2 * ROWS);
}

/// D75 control: `has_indices` is a hint used to skip reading index-free group
/// objects for index bookkeeping, while data loading and object integrity stay
/// fail-closed:
///
/// * deleting an index-free group object still fails an eager open (the data
///   files live in that object), while index listing on an open handle skips
///   it;
/// * a tampered or missing index-owning group object fails the open;
/// * a `has_indices` hint that disagrees with the loaded object (in either
///   direction) is rejected by reassembly.
#[tokio::test]
async fn retained_d75_group_hint_is_only_a_hint_and_missing_objects_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = int_schema(&["c0", "c1"]);
    let batches = int_batches(&schema, 2);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(1),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let first = group_id_of_index(&dataset, 0);
    let second = group_id_of_index(&dataset, 1);
    let created = dataset
        .create_group_index(
            first,
            &["c0"],
            IndexType::BTree,
            Some("first_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            None,
        )
        .await
        .unwrap();
    assert_eq!(created.column_group_id, Some(first));
    assert_eq!(created.base_id, None);

    // Reopen so the references carry the published `has_indices` hints.
    let dataset = Dataset::open(uri).await.unwrap();
    let hints: BTreeMap<u32, Option<bool>> = dataset
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| (reference.group_id, reference.has_indices))
        .collect();
    assert_eq!(hints.get(&first), Some(&Some(true)));
    assert_eq!(hints.get(&second), Some(&Some(false)));

    // Hint/object disagreement is rejected in both directions by reassembly.
    // Reassemble from the root manifest (the stored form), not from the
    // already-reassembled logical manifest held by the dataset handle.
    let groups = vec![
        group_object(&dataset, first).await,
        group_object(&dataset, second).await,
    ];
    let location = dataset.manifest_location().clone();
    let manifest = read_manifest_root(
        dataset.table_state.storage.as_ref(),
        &location.path,
        location.size,
    )
    .await
    .unwrap();
    manifest.reassemble_column_groups(&groups).unwrap();
    let mut wrong_false = manifest.clone();
    wrong_false
        .column_manifests
        .iter_mut()
        .find(|reference| reference.group_id == first)
        .unwrap()
        .has_indices = Some(false);
    let error = wrong_false
        .reassemble_column_groups(&groups)
        .expect_err("a hint that hides an index must be rejected");
    assert!(
        error.to_string().contains("has_indices=false"),
        "unexpected error: {error}"
    );
    let mut wrong_true = manifest.clone();
    wrong_true
        .column_manifests
        .iter_mut()
        .find(|reference| reference.group_id == second)
        .unwrap()
        .has_indices = Some(true);
    let error = wrong_true
        .reassemble_column_groups(&groups)
        .expect_err("a hint that claims an index must be rejected");
    assert!(
        error.to_string().contains("has_indices=true"),
        "unexpected error: {error}"
    );

    // Delete the index-free group object: index bookkeeping on the open handle
    // may skip it (its hint says index-free), but an eager open must fail.
    let (store, path, _) = group_object_ref(&dataset, second).await;
    store.as_ref().delete(&path).await.unwrap();
    let previous = crate::dataset::read_group_indices_for_commit(
        dataset.table_state.storage.as_ref(),
        &dataset.table_state.base,
        dataset.manifest(),
        None,
    )
    .await
    .unwrap();
    assert!(previous.contains_key(&first));
    assert!(
        !previous.contains_key(&second),
        "the index-free group must be skipped by the hint"
    );
    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    assert_eq!(indices[0].uuid, created.uuid);
    let error = Dataset::open(uri)
        .await
        .expect_err("a missing index-free group object must still fail data loading");
    let message = error.to_string();
    assert!(
        message.contains("column")
            || message.contains("manifest")
            || message.contains("not found")
            || message.contains("corrupt"),
        "unexpected error: {message}"
    );

    // Fresh fixture: tampering with the index-owning group object fails the
    // open, and removing it entirely fails too (no silent index drop).
    for tamper in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let schema = int_schema(&["c0", "c1"]);
        let batches = int_batches(&schema, 2);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
            uri,
            Some(WriteParams {
                max_rows_per_file: ROWS,
                column_groups: ColumnGroupMode::Fixed(1),
                skip_auto_cleanup: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let first = group_id_of_index(&dataset, 0);
        dataset
            .create_group_index(
                first,
                &["c0"],
                IndexType::BTree,
                Some("first_idx".to_string()),
                &ScalarIndexParams::default(),
                true,
                None,
            )
            .await
            .unwrap();
        let dataset = Dataset::open(uri).await.unwrap();
        let (store, path, reference) = group_object_ref(&dataset, first).await;
        if tamper {
            // Overwrite the object in place; its content address no longer
            // matches the recorded path.
            store
                .as_ref()
                .put(&path, &Bytes::from_static(b"tampered group object"))
                .await
                .unwrap();
        } else {
            store.as_ref().delete(&path).await.unwrap();
        }
        let error = Dataset::open(uri)
            .await
            .expect_err("an unreadable index-owning group object must fail closed");
        let message = error.to_string();
        assert!(
            message.contains("column")
                || message.contains("manifest")
                || message.contains("corrupt")
                || message.contains("not found")
                || message.contains(reference.manifest_path.as_str()),
            "unexpected error: {message}"
        );
        assert!(
            !reference.manifest_path.is_empty(),
            "reference path is recorded"
        );
    }
}

/// The group id of the `index`-th definition in definition order.
fn group_id_of_index(dataset: &Dataset, index: usize) -> u32 {
    dataset.manifest().column_groups[index].group_id
}
