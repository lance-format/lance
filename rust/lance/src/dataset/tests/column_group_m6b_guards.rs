// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: The Lance Authors

//! WP4-M6b maintenance guards and Q3 write-path tests.
//!
//! These pin the "keep the group layout" contract of ordinary writes and
//! maintenance on a B-layout table:
//!
//! * a persisted layout with a single group is still written per group (the
//!   group's base and fields outside the groups stay authoritative);
//! * writes that can only produce one file (V1, dictionary, fixed name,
//!   target bases) are refused before writing instead of leaving group data
//!   on the wrong base or in a cross-group file;
//! * append, update and merge insert keep one file per group on each group's
//!   definition base and publish exactly one version; compaction's rewrite
//!   keeps the same layout and publishes the upstream reservation version plus
//!   the rewrite version (see
//!   `grouped_maintenance_keeps_groups_with_expected_version_accounting`);
//! * old cross-group (legacy/imported) files are repaired by maintenance or
//!   reported with the fragment id, never skipped silently;
//! * repack and compaction destinations cannot change a group's base without
//!   an explicit group action.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_core::Error;
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_file::writer::FileWriterOptions;
use lance_io::utils::CachedFileSize;
use lance_table::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
use lance_table::format::column_manifest::field_contains_blob;
use lance_table::format::{
    BasePath, ColumnGroupDefinition, DataFile, Fragment, ManifestBuildConfig,
    file_top_level_fields, top_level_owner_map,
};

use crate::Dataset;
use crate::dataset::optimize::{
    CompactionGroup, CompactionOptions, DefaultCompactionPlanner, RepackFileSpec,
    RepackFragmentRequest, compact_files, execute_repack_plan_with_output_bases,
    plan_repack_columns_with_output_bases, regroup_columns_preserving_groups,
};
use crate::dataset::transaction::Operation;
use crate::dataset::{
    CreateColumnGroupSpec, InsertBuilder, MergeInsertBuilder, MergeInsertWriteMode, UpdateBuilder,
    WhenMatched, WhenNotMatched, WriteDestination, WriteMode, WriteParams,
};

const ROWS: usize = 8;

fn flat_schema(columns: usize) -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(
        (0..columns)
            .map(|column| ArrowField::new(format!("col_{column}"), DataType::Int32, true))
            .collect::<Vec<_>>(),
    ))
}

/// Build one batch whose `col_j` value is `offset + j * 100 + row`.
fn flat_batch(schema: &Arc<ArrowSchema>, offset: i32) -> RecordBatch {
    let columns = (0..schema.fields().len())
        .map(|column| {
            Arc::new(Int32Array::from_iter_values(
                (0..ROWS).map(|row| offset + (column * 100 + row) as i32),
            )) as ArrayRef
        })
        .collect::<Vec<_>>();
    RecordBatch::try_new(schema.clone(), columns).unwrap()
}

fn flat_batches(schema: &Arc<ArrowSchema>, fragments: usize, offset: i32) -> Vec<RecordBatch> {
    (0..fragments)
        .map(|fragment| flat_batch(schema, offset + (fragment * 1000) as i32))
        .collect()
}

fn spec(
    name: Option<&str>,
    version: Option<&str>,
    columns: &[&str],
    base_id: Option<u32>,
) -> CreateColumnGroupSpec {
    CreateColumnGroupSpec {
        name: name.map(str::to_string),
        version: version.map(str::to_string),
        columns: columns.iter().map(|column| column.to_string()).collect(),
        base_id,
    }
}

async fn create_grouped(
    uri: &str,
    spec: Vec<CreateColumnGroupSpec>,
    fragments: usize,
    initial_bases: Option<Vec<BasePath>>,
) -> Dataset {
    let columns = spec.iter().map(|spec| spec.columns.len()).sum::<usize>();
    let schema = flat_schema(columns);
    let batches = flat_batches(&schema, fragments, 0);
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_group_specs: spec,
            initial_bases,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn column_values(dataset: &Dataset, column: &str) -> Vec<i32> {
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

fn member_ids(dataset: &Dataset, columns: &[&str]) -> Vec<i32> {
    columns
        .iter()
        .map(|column| dataset.schema().field(column).unwrap().id)
        .collect()
}

fn group_snapshot(dataset: &Dataset) -> Vec<(u32, Vec<i32>, Option<u32>)> {
    dataset
        .manifest()
        .column_groups
        .iter()
        .map(|definition| {
            (
                definition.group_id,
                definition.field_ids.clone(),
                definition.base_id,
            )
        })
        .collect()
}

fn group_of_field(defs: &[ColumnGroupDefinition], field_id: i32) -> Option<&ColumnGroupDefinition> {
    defs.iter()
        .find(|definition| definition.field_ids.contains(&field_id))
}

/// Assert every data file belongs to at most one column group and sits on that
/// group's definition base (or, with `allow_root_mix`, may also carry root-only
/// columns at the root).
fn assert_grouped_placement(dataset: &Dataset) {
    let schema = dataset.schema();
    let owners = top_level_owner_map(&schema.fields);
    let definitions = &dataset.manifest().column_groups;
    for fragment in dataset.manifest().fragments.iter() {
        for file in &fragment.files {
            let Some(tops) = file_top_level_fields(file, &owners) else {
                continue;
            };
            let groups: HashSet<u32> = tops
                .iter()
                .filter_map(|top| group_of_field(definitions, *top))
                .map(|definition| definition.group_id)
                .collect();
            assert!(
                groups.len() <= 1,
                "fragment {} file '{}' spans column groups {:?}",
                fragment.id,
                file.path,
                groups
            );
            if let Some(group_id) = groups.iter().next() {
                let definition = definitions
                    .iter()
                    .find(|definition| definition.group_id == *group_id)
                    .unwrap();
                assert_eq!(
                    file.base_id, definition.base_id,
                    "fragment {} file '{}' holds fields of group {group_id} on the wrong base",
                    fragment.id, file.path
                );
                for top in &tops {
                    if definition.field_ids.contains(top) {
                        continue;
                    }
                    let field = schema.field_by_id(*top).expect("top-level field");
                    assert!(
                        field_contains_blob(field),
                        "fragment {} file '{}' mixes group {group_id} with ungrouped field {top}",
                        fragment.id,
                        file.path
                    );
                }
            } else {
                assert!(
                    file.base_id.is_none(),
                    "fragment {} file '{}' carries ungrouped fields on a false base",
                    fragment.id,
                    file.path
                );
            }
        }
    }
}

fn files_by_group(dataset: &Dataset) -> Vec<(u64, Vec<Vec<i32>>)> {
    let owners = top_level_owner_map(&dataset.schema().fields);
    dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| {
            let mut files = fragment
                .files
                .iter()
                .map(|file| {
                    let mut tops = file_top_level_fields(file, &owners).expect("known fields");
                    tops.sort_unstable();
                    tops
                })
                .collect::<Vec<_>>();
            files.sort();
            (fragment.id, files)
        })
        .collect()
}

/// Write one V2_1 data file covering every column and commit it as an `Append`
/// fragment: an old/imported all-column root file that spans groups.
async fn append_legacy_all_column_fragment(dataset: &Dataset, offset: i32) -> (Dataset, u64) {
    use lance_file::versions::v2_1;

    let full_schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let batch = flat_batch(&full_schema, offset);
    let relative = "legacy-all-column.lance";
    let path = dataset.data_dir().join(relative);
    let object_writer = dataset.table_state.storage.create(&path).await.unwrap();
    let group_schema = dataset.schema().clone();
    let mut writer =
        v2_1::create_writer(object_writer, group_schema, FileWriterOptions::default()).unwrap();
    for (column_idx, array) in batch.columns().iter().enumerate() {
        writer
            .write_column(column_idx, array.clone())
            .await
            .unwrap();
    }
    let summary = writer.finish().await.unwrap();
    let mut data_file = DataFile::new_unstarted(relative, ConcreteFileVersion::V2_1);
    data_file.fields = dataset
        .schema()
        .fields
        .iter()
        .map(|field| field.id)
        .collect::<Vec<_>>()
        .into();
    data_file.column_indices = (0..dataset.schema().fields.len() as i32)
        .collect::<Vec<_>>()
        .into();
    data_file.file_size_bytes = CachedFileSize::new(summary.size_bytes);
    let mut fragment = Fragment::new(0);
    fragment.physical_rows = Some(ROWS);
    fragment.files = vec![data_file];

    let before: HashSet<u64> = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.id)
        .collect();
    let committed = Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset.clone())),
        Operation::Append {
            fragments: vec![fragment],
        },
        Some(dataset.version().version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap();
    let new_id = committed
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.id)
        .find(|id| !before.contains(id))
        .expect("the legacy fragment is published");
    (committed, new_id)
}

fn update_builder(dataset: &Dataset, condition: &str) -> UpdateBuilder {
    UpdateBuilder::new(Arc::new(dataset.clone()))
        .update_where(condition)
        .unwrap()
}

fn unwrap_dataset(dataset: Arc<Dataset>) -> Dataset {
    Arc::try_unwrap(dataset).unwrap_or_else(|dataset| dataset.as_ref().clone())
}

/// The transaction operation names published for `(from, to]`, in order.
async fn version_operations(dataset: &Dataset, from: u64, to: u64) -> Vec<String> {
    let mut operations = Vec::with_capacity((to - from) as usize);
    for version in (from + 1)..=to {
        let transaction = dataset
            .read_transaction_by_version(version)
            .await
            .unwrap()
            .unwrap_or_else(|| panic!("version {version} must carry a transaction"));
        operations.push(transaction.operation.name().to_string());
    }
    operations
}

// ---------------------------------------------------------------------------
// Single-group persisted layouts (root and false base)
// ---------------------------------------------------------------------------

/// A single group on a false base still writes its own file on that base for
/// append, update and merge insert: the group id, base and definitions stay
/// unchanged, each call publishes one version, and the previous version stays
/// readable.
#[tokio::test]
async fn single_false_base_group_append_update_merge_insert_stay_on_base() {
    let dir = tempfile::tempdir().unwrap();
    let base_dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base_uri = format!("file://{}", base_dir.path().display());

    let mut dataset = create_grouped(
        uri,
        vec![spec(
            Some("all"),
            Some("v1"),
            &["col_0", "col_1", "col_2"],
            Some(1),
        )],
        2,
        Some(vec![BasePath::new(1, base_uri, Some("fast".into()), false)]),
    )
    .await;
    let base_id = *dataset.manifest().base_paths.keys().next().unwrap();
    let definitions = group_snapshot(&dataset);
    assert_eq!(definitions.len(), 1);
    assert_eq!(definitions[0].2, Some(base_id));
    let members = member_ids(&dataset, &["col_0", "col_1", "col_2"]);
    for fragment in dataset.manifest().fragments.iter() {
        assert_eq!(fragment.files.len(), 1);
        assert_eq!(fragment.files[0].base_id, Some(base_id));
    }
    assert_grouped_placement(&dataset);

    // Append: one file, on the group's base.
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let version = dataset.version_id();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(flat_batch(&schema, 10_000))], schema.clone()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), version + 1);
    assert_eq!(group_snapshot(&dataset), definitions);
    let appended = dataset.manifest().fragments.last().unwrap();
    assert_eq!(appended.files.len(), 1);
    assert_eq!(appended.files[0].base_id, Some(base_id));
    assert_eq!(appended.files[0].fields.to_vec(), members);
    assert_grouped_placement(&dataset);

    // Update: one version (the grouped writer leaves nothing for the repair
    // pass), same definition and base, files stay on the base.
    let version = dataset.version_id();
    let values_before = column_values(&dataset, "col_1").await;
    let updated = update_builder(&dataset, "col_0 >= 0")
        .set("col_1", "col_1 + 1")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;
    dataset = unwrap_dataset(updated);
    assert_eq!(
        dataset.version_id(),
        version + 1,
        "a normal grouped update must not add a repair version"
    );
    assert_eq!(group_snapshot(&dataset), definitions);
    for fragment in dataset.manifest().fragments.iter() {
        assert_eq!(fragment.files.len(), 1);
        assert_eq!(fragment.files[0].base_id, Some(base_id));
        assert_eq!(fragment.files[0].fields.to_vec(), members);
    }
    assert_grouped_placement(&dataset);
    let values_after = column_values(&dataset, "col_1").await;
    assert_eq!(
        values_after,
        values_before
            .iter()
            .map(|value| value + 1)
            .collect::<Vec<_>>()
    );
    let previous = dataset.checkout_version(version).await.unwrap();
    assert_eq!(column_values(&previous, "col_1").await, values_before);
    assert_eq!(group_snapshot(&previous), definitions);

    // Merge insert: updated and inserted rows are written as one file per
    // group on the group's base, in one version.
    let mut b =
        MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["col_0".into()]).unwrap();
    b.when_matched(WhenMatched::UpdateAll);
    b.when_not_matched(WhenNotMatched::InsertAll);
    let source_schema = flat_schema(3);
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 90_000, 90_001])) as ArrayRef,
            Arc::new(Int32Array::from(vec![5000, 5001, 5002, 5003, 5004, 5005])) as ArrayRef,
            Arc::new(Int32Array::from(vec![6000, 6001, 6002, 6003, 6004, 6005])) as ArrayRef,
        ],
    )
    .unwrap();
    let version = dataset.version_id();
    let rows_before = dataset.count_rows(None).await.unwrap();
    let (new_dataset, _stats) = b
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new(vec![Ok(source)], source_schema))
        .await
        .unwrap();
    dataset = unwrap_dataset(new_dataset);
    assert_eq!(dataset.version_id(), version + 1);
    assert_eq!(group_snapshot(&dataset), definitions);
    assert_eq!(
        dataset.count_rows(None).await.unwrap(),
        rows_before + 2,
        "four matched updates and two inserts"
    );
    for fragment in dataset.manifest().fragments.iter() {
        assert_eq!(fragment.files.len(), 1);
        assert_eq!(fragment.files[0].base_id, Some(base_id));
        assert_eq!(fragment.files[0].fields.to_vec(), members);
    }
    assert_grouped_placement(&dataset);
    let col_0 = column_values(&dataset, "col_0").await;
    let col_1 = column_values(&dataset, "col_1").await;
    let row = col_0.iter().position(|value| *value == 0).unwrap();
    assert_eq!(col_1[row], 5000);
    let inserted = col_0.iter().position(|value| *value == 90_000).unwrap();
    assert_eq!(col_1[inserted], 5004);
    let previous = dataset.checkout_version(version).await.unwrap();
    assert_eq!(
        previous.count_rows(None).await.unwrap(),
        rows_before,
        "the version before the merge insert stays readable"
    );
    assert_eq!(group_snapshot(&previous), definitions);
}

/// A single root group whose table also holds an ungrouped (blob) column keeps
/// separate files on create, append and overwrite: the group's own file and a
/// root file for the ungrouped column. The create shortcut must not leave the
/// only group with no group file.
#[tokio::test]
async fn single_root_group_splits_ungrouped_blob_on_append() {
    use crate::dataset::blob::test_util::{complete_blob_v2_array, complete_blob_v2_field};

    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let blob_field = complete_blob_v2_field("blob", true);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("col_0", DataType::Int32, true),
        ArrowField::new("col_1", DataType::Int32, true),
        blob_field,
    ]));
    let make_batch = |offset: i32| {
        let blobs = complete_blob_v2_array(
            (0..ROWS).map(|_| Some(b"hello".to_vec())).collect(),
            vec![None; ROWS],
            vec![None; ROWS],
            vec![None; ROWS],
            None,
        );
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from_iter_values(
                (0..ROWS).map(|row| offset + row as i32),
            )) as ArrayRef,
            Arc::new(Int32Array::from_iter_values(
                (0..ROWS).map(|row| offset + 100 + row as i32),
            )) as ArrayRef,
            blobs,
        ];
        RecordBatch::try_new(schema.clone(), columns).unwrap()
    };
    let batch = make_batch(0);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
        uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            max_rows_per_file: ROWS,
            column_group_specs: vec![spec(None, None, &["col_0", "col_1"], None)],
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let definitions = group_snapshot(&dataset);
    assert_eq!(definitions.len(), 1);
    let blob_id = dataset.schema().field("blob").unwrap().id;
    // The blob column is outside the explicit spec, and the strict split keeps
    // uncovered fields ungrouped at the root: the group holds only the named
    // columns and the writer never puts a blob in a group file.
    assert!(!definitions[0].1.contains(&blob_id), "{definitions:?}");
    let group_members = member_ids(&dataset, &["col_0", "col_1"]);
    assert_eq!(
        dataset.manifest().fragments[0].files.len(),
        2,
        "create must split the group file from the root blob file"
    );

    let version = dataset.version_id();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(make_batch(10_000))], schema.clone()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), version + 1);
    assert_eq!(group_snapshot(&dataset), definitions);
    let appended = dataset.manifest().fragments.last().unwrap();
    assert_eq!(
        appended.files.len(),
        2,
        "one file for the single group and one root file for the blob"
    );
    let owners = top_level_owner_map(&dataset.schema().fields);
    let mut files: Vec<(Vec<i32>, Option<u32>)> = appended
        .files
        .iter()
        .map(|file| {
            let mut tops = file_top_level_fields(file, &owners).unwrap();
            tops.sort_unstable();
            (tops, file.base_id)
        })
        .collect();
    files.sort();
    let mut expected_members = group_members.clone();
    expected_members.sort_unstable();
    assert_eq!(files, vec![(expected_members, None), (vec![blob_id], None)]);
    assert_grouped_placement(&dataset);
    let previous = dataset.checkout_version(version).await.unwrap();
    assert_eq!(previous.count_rows(None).await.unwrap(), ROWS);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2 * ROWS);
}

// ---------------------------------------------------------------------------
// merge insert: grouped normal path and patch-path guards
// ---------------------------------------------------------------------------

/// A full-schema grouped merge insert rewrites both matched and inserted rows
/// through the grouped writer: every fragment keeps one file per root group,
/// the definitions and ids do not change, and the call adds one version.
#[tokio::test]
async fn grouped_merge_insert_writes_one_file_per_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = create_grouped(
        uri,
        vec![
            spec(Some("left"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("right"), Some("v1"), &["col_2", "col_3"], None),
        ],
        2,
        None,
    )
    .await;
    let definitions = group_snapshot(&dataset);
    let left = member_ids(&dataset, &["col_0", "col_1"]);
    let right = member_ids(&dataset, &["col_2", "col_3"]);

    let source_schema = flat_schema(4);
    // Update four existing rows and add two new ones.
    let ids = Int32Array::from(vec![0, 1, 2, 3, 80_000, 80_001]);
    let col_1 = Int32Array::from(vec![7000, 7001, 7002, 7003, 7004, 7005]);
    let col_2 = Int32Array::from(vec![8000, 8001, 8002, 8003, 8004, 8005]);
    let col_3 = Int32Array::from(vec![9000, 9001, 9002, 9003, 9004, 9005]);
    let source_batch = RecordBatch::try_new(
        source_schema.clone(),
        vec![
            Arc::new(ids) as ArrayRef,
            Arc::new(col_1) as ArrayRef,
            Arc::new(col_2) as ArrayRef,
            Arc::new(col_3) as ArrayRef,
        ],
    )
    .unwrap();

    let mut b =
        MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["col_0".into()]).unwrap();
    b.when_matched(WhenMatched::UpdateAll);
    b.when_not_matched(WhenNotMatched::InsertAll);
    let version = dataset.version_id();
    let rows_before = dataset.count_rows(None).await.unwrap();
    let (new_dataset, _stats) = b
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new(
            vec![Ok(source_batch)],
            source_schema,
        ))
        .await
        .unwrap();
    dataset = unwrap_dataset(new_dataset);
    assert_eq!(dataset.version_id(), version + 1);
    assert_eq!(group_snapshot(&dataset), definitions);
    assert_eq!(dataset.count_rows(None).await.unwrap(), rows_before + 2);
    assert_grouped_placement(&dataset);

    let mut expected_files = vec![left, right];
    expected_files.sort();
    for fragment in dataset.manifest().fragments.iter() {
        let owners = top_level_owner_map(&dataset.schema().fields);
        let mut files: Vec<Vec<i32>> = fragment
            .files
            .iter()
            .map(|file| {
                let mut tops = file_top_level_fields(file, &owners).unwrap();
                tops.sort_unstable();
                tops
            })
            .collect();
        files.sort();
        assert_eq!(
            files, expected_files,
            "fragment {} must hold one file per group",
            fragment.id
        );
    }
    let col_0 = column_values(&dataset, "col_0").await;
    let col_3 = column_values(&dataset, "col_3").await;
    let updated = col_0.iter().position(|value| *value == 0).unwrap();
    assert_eq!(col_3[updated], 9000);
    let inserted = col_0.iter().position(|value| *value == 80_000).unwrap();
    assert_eq!(col_3[inserted], 9004);

    let previous = dataset.checkout_version(version).await.unwrap();
    assert_eq!(previous.count_rows(None).await.unwrap(), rows_before);
    assert_eq!(group_snapshot(&previous), definitions);
}

/// RewriteColumns patches one root group's column in place: the patch file
/// stays in that group's root file set and the layout keeps one file per group.
#[tokio::test]
async fn grouped_merge_insert_rewrite_columns_patches_one_root_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = create_grouped(
        uri,
        vec![
            spec(Some("left"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("right"), Some("v1"), &["col_2"], None),
        ],
        2,
        None,
    )
    .await;
    let definitions = group_snapshot(&dataset);
    let right = member_ids(&dataset, &["col_2"]);

    let source_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("col_0", DataType::Int32, true),
        ArrowField::new("col_2", DataType::Int32, true),
    ]));
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as ArrayRef,
            Arc::new(Int32Array::from(vec![7777, 7778, 7779, 7780])) as ArrayRef,
        ],
    )
    .unwrap();

    let mut b =
        MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["col_0".into()]).unwrap();
    b.when_matched(WhenMatched::UpdateAll);
    b.when_not_matched(WhenNotMatched::DoNothing);
    b.write_mode(MergeInsertWriteMode::RewriteColumns);
    let version = dataset.version_id();
    let (new_dataset, _stats) = b
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new(vec![Ok(source)], source_schema))
        .await
        .unwrap();
    dataset = unwrap_dataset(new_dataset);
    assert_eq!(dataset.version_id(), version + 1);
    assert_eq!(group_snapshot(&dataset), definitions);
    assert_grouped_placement(&dataset);
    // The touched fragment now has the untouched left group file and the new
    // right-group patch file; the untouched fragment keeps its two files.
    for fragment in dataset.manifest().fragments.iter() {
        assert!(fragment.files.len() <= 2, "fragment {}", fragment.id);
        assert!(
            fragment
                .files
                .iter()
                .any(|file| file.fields.to_vec() == right),
            "fragment {} keeps a file for the updated group",
            fragment.id
        );
    }
    let col_0 = column_values(&dataset, "col_0").await;
    let col_2 = column_values(&dataset, "col_2").await;
    let patched = col_0.iter().position(|value| *value == 0).unwrap();
    assert_eq!(col_2[patched], 7777);
    let previous = dataset.checkout_version(version).await.unwrap();
    assert_ne!(
        column_values(&previous, "col_2").await[patched],
        7777,
        "the version before the patch keeps the old values"
    );
}

/// RewriteColumns patch path: updating a column whose group lives on a false
/// base is refused before any file is written, because the patch would land at
/// the dataset root instead of the group's base.
#[tokio::test]
async fn partial_merge_insert_rejects_a_false_base_group_patch() {
    let dir = tempfile::tempdir().unwrap();
    let base_dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base_uri = format!("file://{}", base_dir.path().display());
    let dataset = create_grouped(
        uri,
        vec![
            spec(Some("fast"), Some("v1"), &["col_0", "col_1"], Some(1)),
            spec(Some("slow"), Some("v1"), &["col_2"], None),
        ],
        2,
        Some(vec![BasePath::new(1, base_uri, Some("fast".into()), false)]),
    )
    .await;
    let definitions = group_snapshot(&dataset);
    let version = dataset.version_id();

    let source_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("col_0", DataType::Int32, true),
        ArrowField::new("col_1", DataType::Int32, true),
    ]));
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1])) as ArrayRef,
            Arc::new(Int32Array::from(vec![1234, 1235])) as ArrayRef,
        ],
    )
    .unwrap();
    let mut b =
        MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["col_0".into()]).unwrap();
    b.when_matched(WhenMatched::UpdateAll);
    b.when_not_matched(WhenNotMatched::DoNothing);
    b.write_mode(MergeInsertWriteMode::RewriteColumns);
    let error = b
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new(vec![Ok(source)], source_schema))
        .await
        .expect_err("a patch cannot move a false-base group's column to the root");
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    assert!(error.to_string().contains("column group"), "{error}");
    assert!(error.to_string().contains("base"), "{error}");
    assert_eq!(
        dataset.version_id(),
        version,
        "a refused merge publishes nothing"
    );
    assert_eq!(group_snapshot(&dataset), definitions);
}

/// RewriteColumns patch path: updating columns from two root groups is refused
/// before writing, because the single column patch would mix both groups.
#[tokio::test]
async fn partial_merge_insert_rejects_a_cross_group_patch() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = create_grouped(
        uri,
        vec![
            spec(Some("left"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("right"), Some("v1"), &["col_2", "col_3"], None),
        ],
        2,
        None,
    )
    .await;
    let definitions = group_snapshot(&dataset);
    let version = dataset.version_id();

    let source_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("col_0", DataType::Int32, true),
        ArrowField::new("col_1", DataType::Int32, true),
        ArrowField::new("col_3", DataType::Int32, true),
    ]));
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1])) as ArrayRef,
            Arc::new(Int32Array::from(vec![11, 12])) as ArrayRef,
            Arc::new(Int32Array::from(vec![13, 14])) as ArrayRef,
        ],
    )
    .unwrap();
    let mut b =
        MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["col_0".into()]).unwrap();
    b.when_matched(WhenMatched::UpdateAll);
    b.when_not_matched(WhenNotMatched::DoNothing);
    b.write_mode(MergeInsertWriteMode::RewriteColumns);
    let error = b
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new(vec![Ok(source)], source_schema))
        .await
        .expect_err("one patch cannot cover two column groups");
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    assert!(error.to_string().contains("column groups"), "{error}");
    assert_eq!(dataset.version_id(), version);
    assert_eq!(group_snapshot(&dataset), definitions);
}

// ---------------------------------------------------------------------------
// Single-file fallbacks are refused on a table with persisted groups
// ---------------------------------------------------------------------------

/// Every write that can only produce a single file is refused before it writes
/// on a table with persisted group definitions: target bases, a fixed output
/// name, V1 files and dictionary-typed schemas, for append and merge insert.
#[tokio::test]
async fn single_file_fallbacks_are_refused_on_a_grouped_table() {
    let dir = tempfile::tempdir().unwrap();
    let base_dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base_uri = format!("file://{}", base_dir.path().display());
    let mut dataset = create_grouped(
        uri,
        vec![
            spec(Some("left"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("right"), Some("v1"), &["col_2", "col_3"], None),
        ],
        2,
        Some(vec![BasePath::new(
            1,
            base_uri,
            Some("extra".into()),
            false,
        )]),
    )
    .await;
    let base_id = *dataset.manifest().base_paths.keys().next().unwrap();
    let definitions = group_snapshot(&dataset);
    let version = dataset.version_id();
    let schema = flat_schema(4);
    let batch = flat_batch(&schema, 50_000);

    // 1. Append with target bases: the round-robin destination cannot place a
    // group on its own base.
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone());
    let error = dataset
        .append(
            reader,
            Some(WriteParams {
                target_bases: Some(vec![base_id]),
                ..Default::default()
            }),
        )
        .await
        .expect_err("target bases cannot express per-group placement");
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    assert!(
        error.to_string().contains("single file") || error.to_string().contains("persisted groups"),
        "{error}"
    );
    assert_eq!(dataset.version_id(), version);
    assert_eq!(group_snapshot(&dataset), definitions);

    // 2. A fixed/preassigned output name requires one fragment file.
    let append_params = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    let error = InsertBuilder::new(WriteDestination::Dataset(Arc::new(dataset.clone())))
        .with_params(&append_params)
        .with_preassigned_data_file_name("fixed.lance")
        .execute(vec![batch.clone()])
        .await
        .expect_err("a fixed name cannot be split per group");
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    assert!(
        error.to_string().contains("preassigned data-file name"),
        "{error}"
    );
    assert_eq!(dataset.version_id(), version);
    assert_eq!(group_snapshot(&dataset), definitions);

    // 3. Merge insert routing new fragments to target bases is refused before
    // the write as well.
    let source_schema = flat_schema(4);
    let mut b =
        MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["col_0".into()]).unwrap();
    b.when_matched(WhenMatched::UpdateAll);
    b.when_not_matched(WhenNotMatched::InsertAll);
    b.target_bases(vec![base_id]);
    let error = b
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new(
            vec![Ok(flat_batch(&source_schema, 60_000))],
            source_schema,
        ))
        .await
        .expect_err("target bases cannot route merge insert fragments per group");
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    assert!(
        error.to_string().contains("single file") || error.to_string().contains("persisted groups"),
        "{error}"
    );
    assert_eq!(dataset.version_id(), version);

    // 4. A V1 write to a grouped table is refused: V1 files cannot be split.
    let v1_dir = tempfile::tempdir().unwrap();
    let v1_uri = v1_dir.path().to_str().unwrap();
    let v1_schema = flat_schema(2);
    let mut v1_dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(flat_batch(&v1_schema, 0))], v1_schema.clone()),
        v1_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            max_rows_per_file: ROWS,
            // Create-time layout: the V1 all-column file spans both groups and
            // stays at the root, so later writes face a persisted layout.
            column_groups: crate::dataset::ColumnGroupMode::Fixed(1),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(v1_dataset.manifest().has_column_groups());
    let v1_version = v1_dataset.version_id();
    let v1_batch = flat_batch(&v1_schema, 500);
    let error = v1_dataset
        .append(
            RecordBatchIterator::new(vec![Ok(v1_batch)], v1_schema.clone()),
            None,
        )
        .await
        .expect_err("a V1 write cannot be split per group");
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    assert!(error.to_string().contains("V1"), "{error}");
    assert_eq!(v1_dataset.version_id(), v1_version);

    // 5. A dictionary-typed write to a grouped table is refused as well.
    let dict_dir = tempfile::tempdir().unwrap();
    let dict_uri = dict_dir.path().to_str().unwrap();
    let dict_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
    let dict_arrow = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("d", dict_type.clone(), true),
    ]));
    let keys = arrow_array::Int8Array::from_iter_values((0..ROWS as i8).map(|row| row % 2));
    let values = Arc::new(arrow_array::StringArray::from(vec!["a", "b"]));
    let dictionary = arrow_array::Int8DictionaryArray::try_new(keys, values).unwrap();
    let dict_batch = RecordBatch::try_new(
        dict_arrow.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef,
            Arc::new(dictionary) as ArrayRef,
        ],
    )
    .unwrap();
    let mut dict_dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(dict_batch.clone())], dict_arrow.clone()),
        dict_uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: crate::dataset::ColumnGroupMode::Fixed(1),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(dict_dataset.manifest().has_column_groups());
    let dict_version = dict_dataset.version_id();
    let error = dict_dataset
        .append(
            RecordBatchIterator::new(vec![Ok(dict_batch)], dict_arrow),
            None,
        )
        .await
        .expect_err("a dictionary-typed write cannot be split per group");
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    assert!(error.to_string().contains("dictionary"), "{error}");
    assert_eq!(dict_dataset.version_id(), dict_version);
}

// ---------------------------------------------------------------------------
// Empty B layout and sharding
// ---------------------------------------------------------------------------

/// An empty B layout (every group dropped by restoring to a pre-group version)
/// accepts ungrouped root data on append; with schema sharding enabled the same
/// append is refused before it writes because the root data would be ungrouped.
#[tokio::test]
async fn empty_b_layout_allows_root_appends_unless_sharded() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = flat_schema(2);
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(flat_batch(&schema, 0))], schema.clone()),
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
    // M7 removed the implicit L0→B conversion, so the grouped-then-restored
    // state is built as a test fixture: commit the sticky B state (layout flag
    // + high-water mark, no definitions) on top of the L0 version, then restore
    // to the pre-group snapshot.
    let grouped = commit_flag_only_b_layout(&dataset, uri).await;
    assert!(grouped.manifest().has_column_groups());
    let high_water = grouped.manifest().max_column_group_id;
    let mut old = dataset.checkout_version(l0_version).await.unwrap();
    old.restore().await.unwrap();

    let mut restored = Dataset::open(uri).await.unwrap();
    assert!(restored.manifest().has_column_groups());
    assert!(restored.manifest().column_groups.is_empty());
    assert!(
        restored
            .manifest()
            .column_groups_pack_size()
            .unwrap()
            .is_none(),
        "a flag-only empty B layout has no configured pack size"
    );
    assert_eq!(restored.manifest().max_column_group_id, high_water);
    let version = restored.version_id();
    restored
        .append(
            RecordBatchIterator::new(vec![Ok(flat_batch(&schema, 10_000))], schema.clone()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(restored.version_id(), version + 1);
    assert!(
        restored.manifest().column_groups.is_empty(),
        "an empty B layout must not start grouping from ungrouped appends"
    );
    assert_eq!(restored.manifest().max_column_group_id, high_water);
    assert_eq!(restored.count_rows(None).await.unwrap(), 2 * ROWS);
    let appended = restored.manifest().fragments.last().unwrap();
    assert_eq!(appended.files.len(), 1);
    assert_eq!(appended.files[0].base_id, None);

    // With sharding enabled, the same ungrouped root append is refused before
    // any file is written.
    restored
        .update_config([("lance.column_groups.shard_schema", "true")])
        .await
        .unwrap();
    let version = restored.version_id();
    let error = restored
        .append(
            RecordBatchIterator::new(vec![Ok(flat_batch(&schema, 20_000))], schema),
            None,
        )
        .await
        .expect_err("sharding requires every field to belong to a group");
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    assert!(error.to_string().contains("sharding"), "{error}");
    assert_eq!(restored.version_id(), version);
}

// ---------------------------------------------------------------------------
// Legacy cross-group layouts: repair and version accounting
// ---------------------------------------------------------------------------

/// An old/imported all-column root file spanning groups is repaired explicitly:
/// an update that only touches another fragment commits the update and then a
/// repair version (two versions), and compaction rewrites everything per group
/// in its rewrite version (two versions in total, because upstream compaction
/// reserves the new fragment ids first). Either way the definitions, ids and
/// bases stay unchanged, the result has no cross-group file, and the previous
/// version stays readable.
#[tokio::test]
async fn legacy_cross_group_fragment_is_repaired_by_update_and_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base = create_grouped(
        uri,
        vec![
            spec(Some("left"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("right"), Some("v1"), &["col_2", "col_3"], None),
        ],
        2,
        None,
    )
    .await;
    let definitions = group_snapshot(&base);
    let (mut dataset, legacy_id) = append_legacy_all_column_fragment(&base, 300).await;
    let legacy = dataset
        .manifest()
        .fragments
        .iter()
        .find(|fragment| fragment.id == legacy_id)
        .unwrap();
    assert_eq!(
        legacy.files.len(),
        1,
        "the legacy fragment is one all-column root file"
    );
    assert_eq!(
        legacy.files[0].fields.to_vec(),
        vec![
            dataset.schema().field("col_0").unwrap().id,
            dataset.schema().field("col_1").unwrap().id,
            dataset.schema().field("col_2").unwrap().id,
            dataset.schema().field("col_3").unwrap().id,
        ],
        "the legacy file spans both groups"
    );

    // Update that matches only the first fragment: the legacy fragment is not
    // rewritten by the update, so the repair pass adds its own version.
    let version = dataset.version_id();
    let updated = update_builder(&dataset, "col_0 < 8")
        .set("col_1", "col_1 + 1")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;
    dataset = unwrap_dataset(updated);
    assert_eq!(
        dataset.version_id(),
        version + 2,
        "the update publishes its rewrite plus one repair version for the legacy fragment"
    );
    assert_eq!(group_snapshot(&dataset), definitions);
    assert_grouped_placement(&dataset);
    let repaired = dataset
        .manifest()
        .fragments
        .iter()
        .find(|fragment| fragment.id == legacy_id)
        .unwrap();
    assert_eq!(
        repaired.files.len(),
        2,
        "the repaired legacy fragment is one file per group"
    );
    let previous = dataset.checkout_version(version).await.unwrap();
    let previous_legacy = previous
        .manifest()
        .fragments
        .iter()
        .find(|fragment| fragment.id == legacy_id)
        .unwrap();
    assert_eq!(
        previous_legacy.files.len(),
        1,
        "the version before the repair keeps its legacy layout"
    );
    assert_eq!(
        previous.count_rows(None).await.unwrap(),
        3 * ROWS,
        "the legacy version stays readable"
    );

    // Compaction on a fresh copy of the same legacy layout: the rewrite writes
    // per-group files directly, so the repair pass adds nothing. The two
    // published versions are upstream compaction's fixed accounting (see
    // `grouped_maintenance_keeps_groups_with_expected_version_accounting`): the
    // document reservation, then the rewrite. The legacy layout is still
    // readable at the reservation version because that version only reserves
    // fragment ids.
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base = create_grouped(
        uri,
        vec![
            spec(Some("left"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("right"), Some("v1"), &["col_2", "col_3"], None),
        ],
        2,
        None,
    )
    .await;
    let definitions = group_snapshot(&base);
    let (mut dataset, _legacy_id) = append_legacy_all_column_fragment(&base, 300).await;
    let version = dataset.version_id();
    let fragments_before = dataset.manifest().fragments.clone();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: ROWS * 100,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let compact_versions = dataset.version_id() - version;
    assert_eq!(
        compact_versions, 2,
        "compaction publishes the fragment-id reservation and the rewrite"
    );
    assert_eq!(
        version_operations(&dataset, version, dataset.version_id()).await,
        vec!["ReserveFragments", "Rewrite"],
        "the repair pass adds no version: the rewrite writes per-group files"
    );
    let reserved = dataset.checkout_version(version + 1).await.unwrap();
    assert_eq!(
        reserved.manifest().fragments,
        fragments_before,
        "the reservation version keeps the legacy layout"
    );
    assert_eq!(group_snapshot(&reserved), definitions);
    assert_eq!(
        reserved.count_rows(None).await.unwrap(),
        3 * ROWS,
        "the reservation version stays readable"
    );
    assert_eq!(group_snapshot(&dataset), definitions);
    assert_grouped_placement(&dataset);
    let fragments = &dataset.manifest().fragments;
    assert_eq!(fragments.len(), 1);
    assert_eq!(fragments[0].files.len(), 2);
    let previous = dataset.checkout_version(version).await.unwrap();
    assert_eq!(previous.count_rows(None).await.unwrap(), 3 * ROWS);
    // The final layout is already clean: a second repair pass is a no-op and
    // publishes no version.
    let repaired = regroup_columns_preserving_groups(&mut dataset, &CompactionOptions::default())
        .await
        .unwrap();
    assert!(
        repaired.is_none(),
        "the rewrite leaves nothing for the group repair pass"
    );
    assert_eq!(dataset.version_id(), version + 2);
}

/// Normal maintenance on a grouped table keeps one file per group and leaves
/// the definitions, ids and bases unchanged. Append and update publish one
/// version each; compaction's rewrite publishes the fragment-id reservation
/// version and the rewrite version (asserted below).
#[tokio::test]
async fn grouped_maintenance_keeps_groups_with_expected_version_accounting() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = create_grouped(
        uri,
        vec![
            spec(Some("left"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("right"), Some("v1"), &["col_2", "col_3"], None),
        ],
        2,
        None,
    )
    .await;
    let definitions = group_snapshot(&dataset);
    let schema = flat_schema(4);

    // Append.
    let version = dataset.version_id();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(flat_batch(&schema, 10_000))], schema.clone()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), version + 1);
    assert_eq!(group_snapshot(&dataset), definitions);
    assert_grouped_placement(&dataset);

    // Update only the first fragment so three fragments remain for compaction.
    let version = dataset.version_id();
    let updated = update_builder(&dataset, "col_0 < 8")
        .set("col_3", "col_3 + 1")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;
    dataset = unwrap_dataset(updated);
    assert_eq!(
        dataset.version_id(),
        version + 1,
        "a grouped update must not commit a repair version"
    );
    assert_eq!(group_snapshot(&dataset), definitions);
    assert_grouped_placement(&dataset);

    // Compaction.
    let version = dataset.version_id();
    let fragments_before = dataset.manifest().fragments.clone();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: ROWS * 100,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let compact_versions = dataset.version_id() - version;
    assert_eq!(
        compact_versions, 2,
        "compaction publishes the fragment-id reservation and the rewrite"
    );
    assert_eq!(
        version_operations(&dataset, version, dataset.version_id()).await,
        vec!["ReserveFragments", "Rewrite"],
        "the repair pass adds no version: the rewrite writes per-group files"
    );
    let reserved = dataset.checkout_version(version + 1).await.unwrap();
    assert_eq!(
        reserved.manifest().fragments,
        fragments_before,
        "the reservation version leaves the fragments untouched"
    );
    assert_eq!(group_snapshot(&reserved), definitions);
    assert_eq!(
        reserved.count_rows(None).await.unwrap(),
        3 * ROWS,
        "the reservation version stays readable"
    );
    assert_eq!(group_snapshot(&dataset), definitions);
    assert_grouped_placement(&dataset);
    let fragments = files_by_group(&dataset);
    assert_eq!(fragments.len(), 1, "compaction merges all fragments");
    assert_eq!(fragments[0].1.len(), 2, "one file per group");
    let previous = dataset.checkout_version(version).await.unwrap();
    assert_eq!(group_snapshot(&previous), definitions);
    assert_eq!(previous.count_rows(None).await.unwrap(), 3 * ROWS);
    // The rewrite already produced the group layout, so the repair pass has
    // nothing left to publish.
    let repaired = regroup_columns_preserving_groups(&mut dataset, &CompactionOptions::default())
        .await
        .unwrap();
    assert!(repaired.is_none(), "the repair pass is a no-op");
    assert_eq!(dataset.version_id(), version + 2);
}

// ---------------------------------------------------------------------------
// Repack / compaction output-base guards
// ---------------------------------------------------------------------------

/// A plain column repack keeps every group on its definition base: moving a
/// group to another base (or to the root, or an ungrouped field to a base) is
/// refused, while a same-base repack is allowed and keeps the layout. Compaction
/// with an explicit output base is refused on a grouped table too.
#[tokio::test]
async fn repack_and_compaction_output_bases_are_guarded_on_grouped_tables() {
    let dir = tempfile::tempdir().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1_uri = format!("file://{}", base1.path().display());
    let base2_uri = format!("file://{}", base2.path().display());
    let mut dataset = create_grouped(
        uri,
        vec![
            spec(Some("fast"), Some("v1"), &["col_0", "col_1"], Some(1)),
            spec(Some("slow"), Some("v1"), &["col_2", "col_3"], None),
        ],
        2,
        Some(vec![
            BasePath::new(1, base1_uri, Some("fast".into()), false),
            BasePath::new(2, base2_uri, Some("slow".into()), false),
        ]),
    )
    .await;
    let definitions = group_snapshot(&dataset);
    let fast_id = definitions
        .iter()
        .find(|(_, _, base)| base.is_some())
        .map(|(id, _, _)| *id)
        .unwrap();
    let fast_members = definitions
        .iter()
        .find(|(id, _, _)| *id == fast_id)
        .map(|(_, members, _)| members.clone())
        .unwrap();
    let fast_base = definitions
        .iter()
        .find(|(id, _, _)| *id == fast_id)
        .unwrap()
        .2
        .unwrap();
    let other_base = definitions
        .iter()
        .find(|(id, _, _)| *id != fast_id)
        .and_then(|(_, _, base)| *base);
    // Register both bases; `other_base` may be the root.
    let mut base_ids: Vec<u32> = dataset.manifest().base_paths.keys().copied().collect();
    base_ids.sort_unstable();
    let target_base = base_ids
        .iter()
        .copied()
        .find(|base| *base != fast_base)
        .expect("a second registered base");
    let fragment_id = dataset.manifest().fragments[0].id;
    let version = dataset.version_id();

    // Cross-base repack: moving the fast group's fields to another base.
    let error = plan_repack_columns_with_output_bases(
        &dataset,
        vec![RepackFragmentRequest {
            fragment_id,
            files: vec![RepackFileSpec {
                columns: fast_members.clone(),
                output_base_id: Some(target_base),
            }],
        }],
        CompactionOptions::default(),
    )
    .expect_err("a repack cannot move a group to another base");
    assert!(
        matches!(error, Error::InvalidInput { .. }),
        "unexpected error: {error}"
    );
    assert!(
        error.to_string().contains("definition base")
            || error.to_string().contains("move_column_group"),
        "{error}"
    );

    // The same group repacked to the root is also a base change.
    let error = plan_repack_columns_with_output_bases(
        &dataset,
        vec![RepackFragmentRequest {
            fragment_id,
            files: vec![RepackFileSpec {
                columns: fast_members.clone(),
                output_base_id: None,
            }],
        }],
        CompactionOptions::default(),
    )
    .expect_err("a repack cannot move a false-base group to the root");
    assert!(error.to_string().contains("move_column_group"), "{error}");

    // A root group's fields cannot be moved to a false base.
    let slow_members = definitions
        .iter()
        .find(|(id, _, _)| *id != fast_id)
        .map(|(_, members, _)| members.clone())
        .unwrap();
    if other_base.is_none() {
        let error = plan_repack_columns_with_output_bases(
            &dataset,
            vec![RepackFragmentRequest {
                fragment_id,
                files: vec![RepackFileSpec {
                    columns: slow_members.clone(),
                    output_base_id: Some(fast_base),
                }],
            }],
            CompactionOptions::default(),
        )
        .expect_err("a repack cannot move a root group to a false base");
        assert!(error.to_string().contains("move_column_group"), "{error}");
    }

    assert_eq!(dataset.version_id(), version);
    assert_eq!(group_snapshot(&dataset), definitions);

    // Compaction with an explicit output base is refused on a grouped table.
    let group = CompactionGroup {
        fragments: dataset.fragments().as_ref().clone(),
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let error = DefaultCompactionPlanner::new(CompactionOptions::default())
        .unwrap()
        .plan_groups_with_output_bases(&dataset, vec![(group, Some(fast_base))])
        .await
        .expect_err("compaction cannot change a group's base");
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    assert!(
        error.to_string().contains("column-group table")
            || error.to_string().contains("move_column_group"),
        "{error}"
    );
    assert_eq!(dataset.version_id(), version);

    // A same-base repack is allowed and keeps the group's layout.
    let plan = plan_repack_columns_with_output_bases(
        &dataset,
        vec![RepackFragmentRequest {
            fragment_id,
            files: vec![RepackFileSpec {
                columns: fast_members.clone(),
                output_base_id: Some(fast_base),
            }],
        }],
        CompactionOptions::default(),
    )
    .unwrap();
    let version = dataset.version_id();
    execute_repack_plan_with_output_bases(&mut dataset, plan)
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), version + 1);
    assert_eq!(group_snapshot(&dataset), definitions);
    assert_grouped_placement(&dataset);
    let fast_definition = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.group_id == fast_id)
        .unwrap();
    assert_eq!(fast_definition.base_id, Some(fast_base));
    for fragment in dataset.manifest().fragments.iter() {
        for file in &fragment.files {
            if file.fields.iter().any(|field| fast_members.contains(field)) {
                assert_eq!(file.base_id, Some(fast_base));
            }
        }
    }
}

/// Commit a flag-only empty B layout on top of the current manifest.
///
/// M7 removed every implicit L0→B conversion, so a test that needs "this
/// lineage was grouped before" commits the sticky state directly: the paired
/// layout flag plus a group-id high-water mark, with no definitions or
/// references. This is a test fixture for the restore/append paths, not a
/// production write path.
async fn commit_flag_only_b_layout(dataset: &Dataset, uri: &str) -> Dataset {
    let mut manifest = dataset.manifest().clone();
    manifest.version = dataset.version_id() + 1;
    manifest.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
    manifest.writer_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
    manifest.max_column_group_id = Some(0);
    let naming_scheme = dataset.table_state.manifest_location.naming_scheme;
    crate::dataset::write_manifest_file(
        dataset.table_state.storage.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        &mut manifest,
        None,
        &ManifestBuildConfig::default(),
        naming_scheme,
        None,
        false,
    )
    .await
    .expect("a flag-only empty B layout is a valid manifest");
    Dataset::open(uri).await.unwrap()
}
