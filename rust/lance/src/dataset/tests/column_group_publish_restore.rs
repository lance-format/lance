// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! WP5a: publish explicit ownership/group-object writing, base-aware group
//! loading, B-aware restore and direct-write guards.
//!
//! These tests cover the persisted objects and versions rather than the writer
//! call matrix: what a B table writes under `_column_manifests`, which base a
//! restore reads an old group from, and what a direct write refuses to point
//! the root manifest at.

use std::sync::Arc;

use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use futures::TryStreamExt;

use crate::Dataset;
use crate::dataset::{
    ColumnGroupKey, ColumnGroupMode, ColumnGroupSpec, ColumnGroupWriteMode, NewColumnTransform,
    ProjectedDataset, WriteDestination, WriteMode, WriteParams,
};
use crate::index::DatasetIndexExt;
use lance_core::Error;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_table::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
use lance_table::format::{
    BasePath, ColumnGroupDefinition, ColumnManifest, ColumnManifestRef, IndexMetadata, Manifest,
    ManifestBuildConfig,
};
use lance_table::io::column_manifest::read_column_manifest_checked;
use lance_table::io::commit::{CommitError, ManifestLocation};

const ROWS: usize = 8;

fn ab_schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
    ]))
}

fn ab_batches(schema: &Arc<ArrowSchema>, fragments: usize) -> Vec<RecordBatch> {
    (0..fragments)
        .map(|fragment| {
            let columns = (0..2)
                .map(|column| {
                    Arc::new(Int32Array::from_iter_values(
                        (0..ROWS).map(|row| (fragment * 100 + column * 10 + row) as i32),
                    )) as ArrayRef
                })
                .collect::<Vec<_>>();
            RecordBatch::try_new(schema.clone(), columns).unwrap()
        })
        .collect()
}

/// A two-column table with one anonymous group (`group_id = 0`) at the root.
async fn grouped_dataset(uri: &str) -> Dataset {
    let schema = ab_schema();
    let batches = ab_batches(&schema, 2);
    Dataset::write(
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
    .unwrap()
}

fn group_spec(name: &str, column: &str, base_id: Option<u32>) -> ColumnGroupSpec {
    ColumnGroupSpec {
        key: ColumnGroupKey {
            name: name.to_string(),
            version: "v1".to_string(),
        },
        mode: ColumnGroupWriteMode::NewGeneration,
        columns: vec![column.to_string()],
        base_id,
    }
}

fn group_for_field<'a>(
    dataset: &'a Dataset,
    field_name: &str,
) -> (ColumnGroupDefinition, &'a ColumnManifestRef) {
    let field_id = dataset
        .schema()
        .field(field_name)
        .unwrap_or_else(|| panic!("missing field {field_name}"))
        .id;
    let manifest = dataset.manifest();
    let definition = manifest
        .column_groups
        .iter()
        .find(|definition| definition.field_ids.contains(&field_id))
        .unwrap_or_else(|| panic!("no column group owns field {field_name}"))
        .clone();
    let reference = manifest
        .column_manifests
        .iter()
        .find(|reference| reference.group_id == definition.group_id)
        .expect("every definition has a reference");
    (definition, reference)
}

async fn read_group_object(dataset: &Dataset, reference: &ColumnManifestRef) -> ColumnManifest {
    let (store, path) = crate::dataset::group_manifest_location(
        dataset.table_state.storage.as_ref(),
        &dataset.table_state.base,
        dataset.manifest(),
        reference,
    )
    .await
    .unwrap();
    read_column_manifest_checked(
        store.as_ref(),
        &path,
        &reference.manifest_path,
        reference.manifest_size,
    )
    .await
    .unwrap()
}

async fn column_values(dataset: &Dataset, column: &str) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.project(&[column]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    batch
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec()
}

fn open_file_base(base_id: u32, path: &std::path::Path) -> BasePath {
    BasePath::new(
        base_id,
        format!("file://{}", path.display()),
        Some(format!("group-base-{base_id}")),
        false,
    )
}

/// Build a grouped dataset with a named group on a registered false base.
async fn dataset_with_base_group(uri: &str) -> (Dataset, tempfile::TempDir) {
    let base_dir = tempfile::tempdir().unwrap();
    let schema = ab_schema();
    let batches = ab_batches(&schema, 2);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(2),
            initial_bases: Some(vec![open_file_base(1, base_dir.path())]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "a".into())]),
            None,
            None,
            group_spec("traffic_light", "tl_red", Some(1)),
        )
        .await
        .unwrap();
    (dataset, base_dir)
}

/// Like [`dataset_with_base_group`], with two registered false bases.
async fn dataset_with_two_bases(uri: &str) -> (Dataset, tempfile::TempDir, tempfile::TempDir) {
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let schema = ab_schema();
    let batches = ab_batches(&schema, 2);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(2),
            initial_bases: Some(vec![
                open_file_base(1, base1.path()),
                open_file_base(2, base2.path()),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "a".into())]),
            None,
            None,
            group_spec("traffic_light", "tl_red", Some(1)),
        )
        .await
        .unwrap();
    (dataset, base1, base2)
}

/// Ownership is explicit: a root/global index moved onto a group's data base
/// stays root/global. Publish must not co-locate it from `base_id` + `fields`.
#[tokio::test]
async fn publish_keeps_an_explicit_root_global_owner_on_a_group_base() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, base_dir) = dataset_with_base_group(uri).await;

    dataset
        .create_index(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    // The index starts at the root with no owner. Moving its files to the
    // group's base keeps that explicit `None` owner.
    dataset.move_index_to_base("tl_red_idx", 1).await.unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    let (definition, reference) = group_for_field(&reopened, "tl_red");
    assert_eq!(definition.base_id, Some(1));
    assert_eq!(
        reference.has_indices,
        Some(false),
        "a root/global index on the group's base must not be stored in the group object"
    );
    let group = read_group_object(&reopened, reference).await;
    assert!(
        group.indices.is_empty(),
        "publish moved a root/global index into the group object by inference"
    );

    let loaded = reopened.load_indices_by_name("tl_red_idx").await.unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].base_id, Some(1));
    assert_eq!(
        loaded[0].column_group_id, None,
        "explicit root/global ownership must survive publish"
    );
    assert!(
        base_dir.path().join(loaded[0].uuid.to_string()).is_dir(),
        "the root/global index files must be tracked on the group base"
    );
    assert!(column_values(&reopened, "tl_red").await.contains(&0));
}

/// A group whose columns hold no data (S2) still gets a content-addressed empty
/// object; unchanged groups reuse their previous object.
#[tokio::test]
async fn publish_writes_empty_group_objects_and_reuses_unchanged_ones() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = grouped_dataset(uri).await;
    let before: Vec<(u32, String)> = dataset
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| (reference.group_id, reference.manifest_path.clone()))
        .collect();

    // An all-null column writes no data file; its new group is an empty (S2)
    // group that still has a definition, a base, a reference and an object.
    let null_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "empty",
        DataType::Int32,
        true,
    )]));
    dataset
        .add_columns_with_groups(
            NewColumnTransform::AllNulls(null_schema),
            None,
            None,
            group_spec("empty_group", "empty", None),
        )
        .await
        .unwrap();

    let reopened = Dataset::open(uri).await.unwrap();
    let (definition, reference) = group_for_field(&reopened, "empty");
    assert_eq!(definition.name, "empty_group");
    assert!(!reference.manifest_path.is_empty());
    let group = read_group_object(&reopened, reference).await;
    assert_eq!(group.group_id, definition.group_id);
    assert_eq!(group.field_ids, definition.field_ids.clone());
    assert!(
        group.fragments.is_empty(),
        "an all-null group has no fragments in its object"
    );
    assert_eq!(reference.has_indices, Some(false));

    // The anonymous base group was untouched by the add: its reference and
    // object are reused instead of rewritten.
    let after = &reopened.manifest().column_manifests;
    for (group_id, path) in &before {
        let current = after
            .iter()
            .find(|reference| reference.group_id == *group_id)
            .expect("the base group survives");
        assert_eq!(
            &current.manifest_path, path,
            "unchanged group {group_id} should reuse its content-addressed object"
        );
    }
    // The all-null column reads back as nulls.
    let mut scan = reopened.scan();
    scan.project(&["empty"]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 2 * ROWS);
    assert_eq!(batch.column(0).null_count(), 2 * ROWS);
}

/// Moving a group to another base writes a fresh object on the new base; the
/// old reference/object is no longer read by the new version, and the old base
/// object remains readable for the old version.
#[tokio::test]
async fn publish_writes_the_group_object_on_the_new_base_and_keeps_the_old_one() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, base1, base2) = dataset_with_two_bases(uri).await;
    let (pre_def, pre_ref) = group_for_field(&dataset, "tl_red");
    let pre_ref = pre_ref.clone();
    let pre_group = read_group_object(&dataset, &pre_ref).await;
    assert_eq!(pre_def.base_id, Some(1));
    let old_path = base1.path().join(&pre_ref.manifest_path);
    assert!(old_path.is_file(), "group object on base 1 before the move");

    dataset
        .move_column_group("traffic_light", "v1", 2)
        .await
        .unwrap();

    let moved = Dataset::open(uri).await.unwrap();
    let (definition, reference) = group_for_field(&moved, "tl_red");
    assert_eq!(definition.base_id, Some(2));
    let moved_group = read_group_object(&moved, reference).await;
    assert_eq!(moved_group.group_id, pre_group.group_id);
    assert_eq!(moved_group.field_ids, pre_group.field_ids);
    // The old base object is untouched and the new version resolves the object
    // against the new definition base.
    assert!(
        old_path.is_file(),
        "the old version's group object must stay for old versions"
    );
    let moved_path = base2.path().join(&reference.manifest_path);
    assert!(
        moved_path.is_file(),
        "the new version's group object is on base 2"
    );
}

/// Restoring a version written before a group moved to another base reads that
/// version's object from the old base and publishes its definitions/refs/base
/// again (the old base is never resolved against the current definition base).
#[tokio::test]
async fn restore_to_a_pre_move_group_version_reads_the_old_base_object() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let schema = ab_schema();
    let batches = ab_batches(&schema, 2);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(2),
            initial_bases: Some(vec![
                open_file_base(1, base1.path()),
                open_file_base(2, base2.path()),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "a".into())]),
            None,
            None,
            group_spec("traffic_light", "tl_red", Some(1)),
        )
        .await
        .unwrap();
    dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    let pre_move = dataset.version_id();
    let (pre_def, pre_ref) = group_for_field(&dataset, "tl_red");
    let pre_ref = pre_ref.clone();
    assert_eq!(pre_def.base_id, Some(1));

    // Move the group (data + co-located index) to base 2.
    dataset
        .move_column_group("traffic_light", "v1", 2)
        .await
        .unwrap();
    let moved = Dataset::open(uri).await.unwrap();
    assert_eq!(group_for_field(&moved, "tl_red").0.base_id, Some(2));
    let moved_index = moved.load_indices_by_name("tl_red_idx").await.unwrap();
    assert_eq!(moved_index.len(), 1);
    assert_eq!(moved_index[0].base_id, Some(2));
    assert_eq!(moved_index[0].column_group_id, Some(pre_def.group_id));

    // Restore the pre-move version: its group object and index live on base 1.
    let mut old = dataset.checkout_version(pre_move).await.unwrap();
    old.restore().await.unwrap();

    let restored = Dataset::open(uri).await.unwrap();
    let (definition, reference) = group_for_field(&restored, "tl_red");
    assert_eq!(definition.base_id, Some(1));
    assert_eq!(
        reference.manifest_path, pre_ref.manifest_path,
        "the restore must reuse the target version's group object pointer"
    );
    let group = read_group_object(&restored, reference).await;
    assert_eq!(group.field_ids, pre_def.field_ids);
    let index = restored.load_indices_by_name("tl_red_idx").await.unwrap();
    assert_eq!(index.len(), 1);
    assert_eq!(index[0].base_id, Some(1));
    assert_eq!(index[0].column_group_id, Some(pre_def.group_id));
    assert!(column_values(&restored, "tl_red").await.contains(&0));
    assert!(base1.path().join("_column_manifests").is_dir());
}

/// Restoring an older grouped version keeps the group-id high-water mark (ids
/// are never handed out twice) and the paired sticky layout flag, while the
/// definitions/refs/objects come from the target version.
#[tokio::test]
async fn restore_to_an_older_grouped_version_keeps_the_high_water_mark() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = grouped_dataset(uri).await;
    let v1 = dataset.version_id();
    assert_eq!(dataset.manifest().max_column_group_id, Some(0));

    // A second group gets the next allocator id, raising the high-water mark.
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("c".into(), "a".into())]),
            None,
            None,
            group_spec("second_group", "c", None),
        )
        .await
        .unwrap();
    let high_water = dataset.manifest().max_column_group_id;
    assert_eq!(dataset.manifest().column_groups.len(), 2);
    let second_group_id = dataset
        .manifest()
        .column_groups
        .iter()
        .map(|definition| definition.group_id)
        .max()
        .unwrap();
    assert!(second_group_id > 0);
    assert_eq!(high_water, Some(second_group_id));

    let mut old = dataset.checkout_version(v1).await.unwrap();
    old.restore().await.unwrap();

    let restored = Dataset::open(uri).await.unwrap();
    assert_eq!(
        restored.manifest().max_column_group_id,
        high_water,
        "restore must never decrease the group-id high-water mark"
    );
    assert_eq!(
        restored.manifest().column_group_high_water(),
        high_water,
        "the restored manifest still covers every id the rolled-back version handed out"
    );
    assert_eq!(
        restored.manifest().column_groups.len(),
        1,
        "definitions come from the target version"
    );
    assert_eq!(restored.manifest().column_groups[0].group_id, 0);
    assert_eq!(restored.manifest().column_manifests.len(), 1);
    assert_ne!(
        restored.manifest().reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
        0
    );
    assert_ne!(
        restored.manifest().writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
        0
    );
    assert!(
        !column_values(&restored, "a").await.is_empty(),
        "the restored groups read back"
    );
    // The restored group object is complete and owned by its group.
    let (_, reference) = group_for_field(&restored, "a");
    let group = read_group_object(&restored, reference).await;
    assert_eq!(group.group_id, 0);
    assert!(!group.fragments.is_empty());
}

/// A table that was grouped after a legacy (pre-group) version restores to
/// that pre-group version: the result is still an empty B layout, with the
/// high-water mark and the paired layout flag kept.
#[tokio::test]
async fn restore_to_a_pre_group_version_publishes_an_empty_b_layout() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = ab_schema();
    let batches = ab_batches(&schema, 2);
    // Legacy L0 version 1.
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let l0_version = dataset.version_id();
    assert!(!dataset.manifest().has_column_groups());

    // M7 removed the implicit L0→B conversion, so a lineage that was grouped
    // after a legacy version is constructed as a test fixture: commit the
    // sticky B state (layout flag + high-water mark, no definitions) on top of
    // the L0 version, then restore to the pre-group snapshot.
    let grouped = commit_flag_only_b_layout(&dataset, uri).await;
    assert!(grouped.manifest().has_column_groups());
    let high_water = grouped.manifest().max_column_group_id;
    assert!(high_water.is_some());

    let expected = {
        let pre_group = grouped.checkout_version(l0_version).await.unwrap();
        column_values(&pre_group, "a").await
    };
    let mut old = dataset.checkout_version(l0_version).await.unwrap();
    old.restore().await.unwrap();

    let restored = Dataset::open(uri).await.unwrap();
    let manifest = restored.manifest();
    assert!(
        manifest.has_column_groups(),
        "the restored version must stay in the B layout"
    );
    assert!(
        manifest.column_groups.is_empty(),
        "a pre-group target restores with empty definitions"
    );
    assert!(manifest.column_manifests.is_empty());
    assert!(
        manifest.schema_directory.is_empty(),
        "a pre-group target carries no group schema directory"
    );
    assert!(
        manifest.column_groups_pack_size().unwrap().is_none(),
        "a flag-only empty B layout has no configured pack size, so publish skips the split"
    );
    assert_eq!(
        manifest.max_column_group_id, high_water,
        "the group-id high-water mark survives a restore onto a pre-group version"
    );
    assert_ne!(manifest.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
    assert_ne!(manifest.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
    // Data and root/global state come from the target version.
    assert_eq!(column_values(&restored, "a").await, expected);
    assert_eq!(column_values(&restored, "b").await.len(), expected.len());
}

/// A B table must refuse a restore onto a pre-group version whose data lives
/// on a dataset-root-layout (`is_dataset_root=true`) extra base: the B layout
/// only allows the dataset root or a false base for group data.
#[tokio::test]
async fn restore_to_a_pre_group_version_rejects_true_extra_base_data() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let true_base = tempfile::tempdir().unwrap();
    let schema = ab_schema();
    let batches = ab_batches(&schema, 2);
    // L0 version 1: all data lives on the true extra base.
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            initial_bases: Some(vec![BasePath::new(
                2,
                format!("file://{}", true_base.path().display()),
                Some("other-root".into()),
                true,
            )]),
            target_bases: Some(vec![2]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let true_base_version = dataset.version_id();
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .any(|file| file.base_id == Some(2)),
        "precondition: the L0 target stores data on the true extra base"
    );

    // Rewrite the data at the root (an L0 overwrite), then commit the sticky B
    // state on top of it as a fixture. The older L0 version still holds the
    // true-base data.
    let schema = ab_schema();
    let batches = ab_batches(&schema, 2);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let dataset = Dataset::write(
        reader,
        WriteDestination::Dataset(Arc::new(dataset.clone())),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            max_rows_per_file: ROWS,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let grouped = commit_flag_only_b_layout(&dataset, uri).await;
    assert!(grouped.manifest().has_column_groups());
    let latest_before = grouped.version_id();

    let mut old = dataset.checkout_version(true_base_version).await.unwrap();
    let error = old
        .restore()
        .await
        .expect_err("restoring true-extra-base data into the B layout must fail");
    let message = error.to_string();
    assert!(
        message.contains("is_dataset_root=true") || message.contains("dataset-root-layout"),
        "unexpected error: {message}"
    );

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.version_id(),
        latest_before,
        "a refused restore must not publish a version"
    );
    assert!(reopened.manifest().has_column_groups());
}

/// Restore refuses a target whose group object is missing or corrupt and
/// publishes nothing; the current version stays intact.
#[tokio::test]
async fn restore_refuses_missing_and_tampered_group_objects() {
    for tamper in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let mut dataset = grouped_dataset(uri).await;
        let v1 = dataset.version_id();
        let v1_ref = dataset.manifest().column_manifests[0].clone();
        let v1_path = dir.path().join(&v1_ref.manifest_path);
        assert!(v1_path.is_file());

        // Append rows so the current version writes a new object for the base
        // group; version 1's object is then only referenced by the old version.
        let schema = ab_schema();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef,
                Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef,
            ],
        )
        .unwrap();
        dataset
            .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
            .await
            .unwrap();
        let latest = dataset.version_id();
        assert_ne!(
            dataset.manifest().column_manifests[0].manifest_path,
            v1_ref.manifest_path
        );
        if tamper {
            let mut corrupted = std::fs::read(&v1_path).unwrap();
            let middle = corrupted.len() / 2;
            corrupted[middle] ^= 0xFF;
            std::fs::write(&v1_path, corrupted).unwrap();
        } else {
            std::fs::remove_file(&v1_path).unwrap();
        }

        let mut old = dataset.checkout_version(v1).await.unwrap();
        let error = old
            .restore()
            .await
            .expect_err("restore must refuse an unreadable target group object");
        let message = error.to_string();
        assert!(
            message.to_lowercase().contains("not found")
                || message.contains("_column_manifests")
                || message.contains("column-group")
                || message.contains("column manifest")
                || message.contains("corrupt"),
            "unexpected error: {message}"
        );

        let reopened = Dataset::open(uri).await.unwrap();
        assert_eq!(
            reopened.version_id(),
            latest,
            "a refused restore must not publish a version (tamper={tamper})"
        );
        assert_eq!(reopened.manifest().column_groups.len(), 1);
        assert!(
            reopened.manifest().column_manifests[0].manifest_path != v1_ref.manifest_path,
            "the current version still points at its own object"
        );
        assert!(!column_values(&reopened, "a").await.is_empty());
    }
}

/// Loading a group object from a registered base is fail-closed: a missing or
/// tampered object fails, and a copy under the dataset root is never used as a
/// fallback. Projection and lazy scans resolve the group on its base.
#[tokio::test]
async fn loader_reads_groups_from_their_base_and_never_falls_back_to_root() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (dataset, base_dir) = dataset_with_base_group(uri).await;
    let (_, reference) = group_for_field(&dataset, "tl_red");
    let base_object = base_dir.path().join(&reference.manifest_path);
    let root_fallback = dir.path().join(&reference.manifest_path);
    assert!(base_object.is_file());
    assert!(!root_fallback.exists());

    // Projection-scoped and lazy opens resolve the group through its base.
    let projected = ProjectedDataset::open(uri, &["tl_red"]).await.unwrap();
    assert!(
        column_values(projected.dataset(), "tl_red")
            .await
            .contains(&0)
    );
    let lazy = Dataset::open_lazy(uri).await.unwrap();
    let batches = lazy
        .scan(&["tl_red"])
        .await
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert!(batches.iter().map(|batch| batch.num_rows()).sum::<usize>() > 0);

    // Put an identical copy at the dataset root and truncate the base object:
    // the reader must fail instead of silently reading the root copy.
    let bytes = std::fs::read(&base_object).unwrap();
    std::fs::create_dir_all(root_fallback.parent().unwrap()).unwrap();
    std::fs::write(&root_fallback, &bytes).unwrap();
    std::fs::write(&base_object, b"truncated").unwrap();
    let error = Dataset::open(uri)
        .await
        .expect_err("a tampered base-resident group object must fail closed");
    let message = error.to_string();
    assert!(
        message.contains("column") || message.contains("manifest") || message.contains("corrupt"),
        "unexpected error: {message}"
    );
    // Removing the base object entirely also fails; the root copy is not a
    // fallback.
    std::fs::remove_file(&base_object).unwrap();
    let error = Dataset::open(uri)
        .await
        .expect_err("a missing base-resident group object must fail closed");
    let message = error.to_string();
    assert!(
        message.to_lowercase().contains("not found")
            || message.contains("column")
            || message.contains("manifest"),
        "unexpected error: {message}"
    );
}

async fn commit_manifest(
    dataset: &Dataset,
    manifest: &mut Manifest,
    indices: Option<Vec<IndexMetadata>>,
) -> Result<ManifestLocation, CommitError> {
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
}

/// Commit a flag-only empty B layout on top of the current manifest.
///
/// M7 removed every implicit L0→B conversion, so a test that needs "this
/// lineage was grouped before" commits the sticky state directly: the paired
/// layout flag plus a group-id high-water mark, with no definitions or
/// references. This is a test fixture for the restore/overwrite paths, not a
/// production write path.
async fn commit_flag_only_b_layout(dataset: &Dataset, uri: &str) -> Dataset {
    let mut manifest = dataset.manifest().clone();
    manifest.version = dataset.version_id() + 1;
    manifest.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
    manifest.writer_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
    manifest.max_column_group_id = Some(0);
    commit_manifest(dataset, &mut manifest, None)
        .await
        .expect("a flag-only empty B layout is a valid manifest");
    Dataset::open(uri).await.unwrap()
}

/// Direct writes must either name the exact content-addressed group object or
/// let publish write it: a forged/stale reference or a missing object is
/// refused before the root manifest is written.
#[tokio::test]
async fn direct_write_guards_group_object_references() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = grouped_dataset(uri).await;
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "a".into())]),
            None,
            None,
            group_spec("traffic_light", "tl_red", None),
        )
        .await
        .unwrap();
    let base_version = dataset.version_id();
    let indices = dataset.load_indices().await.unwrap().as_ref().clone();

    // 1) A forged (non content-addressed) reference is refused.
    let mut forged = dataset.manifest().clone();
    forged.version = base_version + 1;
    let forged_group_id = group_for_field(&dataset, "tl_red").1.group_id;
    forged
        .column_manifests
        .iter_mut()
        .find(|reference| reference.group_id == forged_group_id)
        .unwrap()
        .manifest_path = format!("_column_manifests/00/{}.manifest", "0".repeat(64));
    let error = commit_manifest(&dataset, &mut forged, Some(indices.clone()))
        .await
        .expect_err("a forged group reference must be refused");
    let error: Error = error.into();
    assert!(
        error.to_string().contains("content address"),
        "unexpected error: {error}"
    );

    // 2) A reference that matches the content address but names a missing
    //    object is refused.
    let object_dir = dir.path().join("_column_manifests");
    let backup = tempfile::tempdir().unwrap();
    let mut backed_up = Vec::new();
    for entry in std::fs::read_dir(&object_dir).unwrap() {
        let entry = entry.unwrap();
        if entry.path().is_dir() {
            for file in std::fs::read_dir(entry.path()).unwrap() {
                let file = file.unwrap();
                let target = backup.path().join(file.file_name());
                std::fs::copy(file.path(), &target).unwrap();
                backed_up.push((file.path(), target));
            }
        }
    }
    assert!(!backed_up.is_empty());
    for (path, _) in &backed_up {
        std::fs::remove_file(path).unwrap();
    }
    let mut missing = dataset.manifest().clone();
    missing.version = base_version + 1;
    let error = commit_manifest(&dataset, &mut missing, Some(indices.clone()))
        .await
        .expect_err("a missing group object must be refused");
    let error: Error = error.into();
    assert!(
        error.to_string().contains("direct-write"),
        "unexpected error: {error}"
    );
    for (path, saved) in &backed_up {
        std::fs::copy(saved, path).unwrap();
    }
    assert_eq!(Dataset::open(uri).await.unwrap().version_id(), base_version);

    // 3) A complete direct write (correct references and objects) succeeds.
    let mut complete = dataset.manifest().clone();
    complete.version = base_version + 1;
    let location = commit_manifest(&dataset, &mut complete, Some(indices.clone()))
        .await
        .unwrap();
    assert_eq!(location.version, base_version + 1);
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.manifest().column_groups,
        dataset.manifest().column_groups
    );
    assert_eq!(
        reopened.manifest().column_manifests.len(),
        dataset.manifest().column_manifests.len()
    );

    // 4) A direct write with placeholder (empty) paths lets publish write the
    //    group objects and fill the references.
    let mut placeholder = reopened.manifest().clone();
    placeholder.version = reopened.version_id() + 1;
    for reference in &mut placeholder.column_manifests {
        reference.manifest_path.clear();
        reference.manifest_size = None;
    }
    let location = commit_manifest(&reopened, &mut placeholder, Some(indices))
        .await
        .unwrap();
    assert_eq!(location.version, reopened.version_id() + 1);
    let opened = Dataset::open(uri).await.unwrap();
    assert!(
        opened
            .manifest()
            .column_manifests
            .iter()
            .all(|reference| !reference.manifest_path.is_empty()
                && reference.manifest_size.is_some()),
        "publish must fill the content-addressed reference it wrote"
    );
    let (_, reference) = group_for_field(&opened, "tl_red");
    let group = read_group_object(&opened, reference).await;
    assert_eq!(group.group_id, reference.group_id);
}

/// A direct write whose live index list names a group-owned index without a
/// matching definition is refused (no orphan owner).
#[tokio::test]
async fn publish_refuses_a_group_owned_index_without_a_definition() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, _base_dir) = dataset_with_base_group(uri).await;
    dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_red_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
    let mut had_owner = false;
    for index in &mut indices {
        if index.column_group_id.is_some() {
            had_owner = true;
            // A group id that has no definition in the manifest.
            index.column_group_id = Some(99);
        }
    }
    assert!(had_owner, "precondition: the index is group-owned");

    let mut manifest = dataset.manifest().clone();
    manifest.version += 1;

    let error = commit_manifest(&dataset, &mut manifest, Some(indices))
        .await
        .expect_err("an index owned by a missing group must be refused");
    let error: Error = error.into();
    assert!(
        error.to_string().contains("no column-group definition"),
        "unexpected error: {error}"
    );
}
