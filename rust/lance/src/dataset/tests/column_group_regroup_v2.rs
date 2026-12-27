// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: The Lance Authors

//! Explicit column-group regroup (3A) tests: split, merge, rename/anonymize,
//! rebase, the high-water allocator, validation failures, index pre-checks,
//! false-base drops, legacy V1/blob rejection and writes after a regroup.
//!
//! These pin the explicit plan API: every result group is stated by the
//! caller, nothing is inferred, the whole plan commits as one V2 composite, and
//! a rejected plan publishes nothing.

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use futures::TryStreamExt;
use lance_core::Error;
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_table::format::{BasePath, ColumnManifest, DataFile};
use lance_table::io::column_manifest::read_column_manifest_checked;

use crate::Dataset;
use crate::dataset::blob::test_util::complete_blob_v2_field;
use crate::dataset::optimize::{CompactionOptions, RegroupMetrics, compact_files};
use crate::dataset::{
    ColumnGroupMode, CreateColumnGroupSpec, NewColumnTransform, RegroupColumnGroupsRequest,
    RegroupGroup, UpdateBuilder, WriteDestination, WriteMode, WriteParams,
};
use crate::index::DatasetIndexExt;

const ROWS: usize = 8;

fn flat_schema(columns: usize) -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(
        (0..columns)
            .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
            .collect::<Vec<_>>(),
    ))
}

fn flat_batches(
    schema: &Arc<ArrowSchema>,
    columns: usize,
    fragments: usize,
    offset: i32,
) -> Vec<RecordBatch> {
    (0..fragments)
        .map(|fragment| {
            let arrays = (0..columns)
                .map(|column| {
                    Arc::new(Int32Array::from_iter_values(
                        (0..ROWS).map(|row| offset + (fragment * 100 + column * 10 + row) as i32),
                    )) as ArrayRef
                })
                .collect::<Vec<_>>();
            RecordBatch::try_new(schema.clone(), arrays).unwrap()
        })
        .collect()
}

fn expected_values(offset: i32, fragments: usize, column: usize) -> Vec<i32> {
    (0..fragments)
        .flat_map(|fragment| {
            (0..ROWS).map(move |row| offset + (fragment * 100 + column * 10 + row) as i32)
        })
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
    columns: usize,
    fragments: usize,
    specs: Vec<CreateColumnGroupSpec>,
    initial_bases: Option<Vec<BasePath>>,
) -> Dataset {
    let schema = flat_schema(columns);
    let batches = flat_batches(&schema, columns, fragments, 0);
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_group_specs: specs,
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

fn column_ids(dataset: &Dataset, columns: &[&str]) -> Vec<i32> {
    columns
        .iter()
        .map(|column| dataset.schema().field(column).unwrap().id)
        .collect()
}

fn group_ids(dataset: &Dataset) -> Vec<u32> {
    dataset
        .manifest()
        .column_groups
        .iter()
        .map(|definition| definition.group_id)
        .collect()
}

fn group_by_name(dataset: &Dataset, name: &str) -> Option<u32> {
    dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.name == name)
        .map(|definition| definition.group_id)
}

fn group_by_column(dataset: &Dataset, column: &str) -> u32 {
    let field_id = dataset.schema().field(column).unwrap().id;
    dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.field_ids.contains(&field_id))
        .unwrap_or_else(|| panic!("no column group owns `{column}`"))
        .group_id
}

fn members_of(dataset: &Dataset, group_id: u32) -> Vec<i32> {
    dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.group_id == group_id)
        .unwrap_or_else(|| panic!("no column group {group_id}"))
        .field_ids
        .clone()
}

/// The physical file shape: for every fragment, each file's field ids (sorted).
fn fragments_shape(dataset: &Dataset) -> Vec<(u64, Vec<Vec<i32>>)> {
    let mut shape = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| {
            let mut files = fragment
                .files
                .iter()
                .map(|file| {
                    let mut fields = file.fields.to_vec();
                    fields.sort_unstable();
                    fields
                })
                .collect::<Vec<_>>();
            files.sort();
            (fragment.id, files)
        })
        .collect::<Vec<_>>();
    shape.sort();
    shape
}

async fn read_group_object(dataset: &Dataset, group_id: u32) -> ColumnManifest {
    let reference = dataset
        .manifest()
        .column_manifests
        .iter()
        .find(|reference| reference.group_id == group_id)
        .expect("every definition has a reference");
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

async fn expect_regroup_error(
    dataset: &mut Dataset,
    request: RegroupColumnGroupsRequest,
    needle: &str,
) {
    let version = dataset.version_id();
    let definitions = dataset.manifest().column_groups.clone();
    let refs = dataset.manifest().column_manifests.clone();
    let error = dataset
        .regroup_column_groups(request)
        .await
        .expect_err("the plan must be rejected");
    assert!(
        error.to_string().contains(needle),
        "expected `{needle}` in error, got: {error}"
    );
    assert_eq!(
        dataset.version_id(),
        version,
        "a rejected plan must not publish a version"
    );
    assert_eq!(dataset.manifest().column_groups, definitions);
    assert_eq!(dataset.manifest().column_manifests, refs);
}

/// Renaming or anonymizing groups changes only definitions: no data file is
/// rewritten, ids are kept, the old version keeps the old keys, and the
/// identity plan is a no-op that publishes nothing.
#[tokio::test]
async fn regroup_renames_and_anonymizes_without_rewriting_files() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = create_grouped(
        uri,
        4,
        2,
        vec![
            spec(Some("left"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("right"), Some("v1"), &["col_2", "col_3"], None),
        ],
        None,
    )
    .await;
    let left_id = group_by_name(&dataset, "left").unwrap();
    let right_id = group_by_name(&dataset, "right").unwrap();
    let version_before = dataset.version_id();
    let shape_before = fragments_shape(&dataset);
    let values = column_values(&dataset, "col_3").await;

    // Identity plan: nothing changes, nothing is committed.
    let identity = RegroupColumnGroupsRequest {
        source_groups: vec![left_id, right_id],
        groups: vec![
            RegroupGroup::retain(left_id, ["col_0", "col_1"]),
            RegroupGroup::retain(right_id, ["col_2", "col_3"]),
        ],
    };
    assert!(
        dataset
            .regroup_column_groups(identity)
            .await
            .unwrap()
            .is_none(),
        "the identity plan must return None without a version"
    );
    assert_eq!(dataset.version_id(), version_before);

    // Rename one group and anonymize the other in one commit.
    let request = RegroupColumnGroupsRequest {
        source_groups: vec![left_id, right_id],
        groups: vec![
            RegroupGroup::retain(left_id, ["col_0", "col_1"]).with_key("renamed", "v2"),
            RegroupGroup::retain(right_id, ["col_2", "col_3"]).with_key("", ""),
        ],
    };
    let metrics = dataset
        .regroup_column_groups(request)
        .await
        .unwrap()
        .expect("a rename commits");
    assert_eq!(metrics, RegroupMetrics::default());
    assert_eq!(dataset.version_id(), version_before + 1);
    assert_eq!(group_ids(&dataset), vec![left_id, right_id]);
    assert_eq!(
        members_of(&dataset, left_id),
        column_ids(&dataset, &["col_0", "col_1"])
    );
    assert_eq!(
        members_of(&dataset, right_id),
        column_ids(&dataset, &["col_2", "col_3"])
    );
    let definitions = &dataset.manifest().column_groups;
    let left = definitions
        .iter()
        .find(|definition| definition.group_id == left_id)
        .unwrap();
    assert_eq!(
        (left.name.as_str(), left.version.as_str()),
        ("renamed", "v2")
    );
    let right = definitions
        .iter()
        .find(|definition| definition.group_id == right_id)
        .unwrap();
    assert!(right.is_anonymous(), "Some(\"\")/Some(\"\") anonymizes");
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(left_id.max(right_id)),
        "renaming allocates no new group id"
    );
    assert_eq!(
        fragments_shape(&dataset),
        shape_before,
        "a definition-only regroup must not rewrite data files"
    );
    assert_eq!(column_values(&dataset, "col_3").await, values);

    // The previous version keeps the old keys and the same data.
    let previous = dataset.checkout_version(version_before).await.unwrap();
    let old_left = previous
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.group_id == left_id)
        .unwrap();
    assert_eq!(
        (old_left.name.as_str(), old_left.version.as_str()),
        ("left", "v1")
    );
    assert_eq!(column_values(&previous, "col_3").await, values);

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(column_values(&reopened, "col_3").await, values);
}

/// Split: the retained half keeps the source id/key, the new halves take ids
/// above the high-water mark (not their smallest field id), old versions stay
/// readable, and appends, updates and compaction keep the new layout. Collapsing
/// and splitting again never reuses a dropped id.
#[tokio::test]
async fn regroup_splits_and_reuses_the_high_water_allocator() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = create_grouped(
        uri,
        6,
        2,
        vec![spec(
            Some("all"),
            Some("v1"),
            &["col_0", "col_1", "col_2", "col_3", "col_4", "col_5"],
            None,
        )],
        None,
    )
    .await;
    let all_id = group_by_name(&dataset, "all").unwrap();
    let old_high_water = dataset.manifest().max_column_group_id.unwrap();
    let version_before = dataset.version_id();
    assert_eq!(old_high_water, all_id);
    let expected_col_5 = expected_values(0, 2, 5);

    let request = RegroupColumnGroupsRequest {
        source_groups: vec![all_id],
        groups: vec![
            RegroupGroup::retain(all_id, ["col_0", "col_1"]),
            RegroupGroup::new(["col_2", "col_3"]),
            RegroupGroup::new(["col_4", "col_5"]).with_key("tail", "v1"),
        ],
    };
    let metrics = dataset
        .regroup_column_groups(request)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(metrics.fragments, 2);
    assert_eq!(metrics.files_added, 6, "three result files per fragment");
    assert_eq!(metrics.files_removed, 2, "one all-column file per fragment");
    assert_eq!(dataset.version_id(), version_before + 1);
    assert_eq!(dataset.manifest().max_column_group_id, Some(2));

    let anon_id = group_ids(&dataset)[1];
    let tail_id = group_by_name(&dataset, "tail").unwrap();
    assert_eq!(group_ids(&dataset), vec![all_id, anon_id, tail_id]);
    assert_eq!(anon_id, old_high_water + 1);
    assert_eq!(tail_id, old_high_water + 2);
    assert_ne!(
        anon_id,
        column_ids(&dataset, &["col_2"])[0] as u32,
        "the new id is allocated from the high-water mark, not min(field_ids)"
    );
    assert_ne!(
        tail_id,
        column_ids(&dataset, &["col_4"])[0] as u32,
        "the new id is allocated from the high-water mark, not min(field_ids)"
    );
    assert_eq!(
        members_of(&dataset, all_id),
        column_ids(&dataset, &["col_0", "col_1"])
    );
    assert_eq!(
        members_of(&dataset, anon_id),
        column_ids(&dataset, &["col_2", "col_3"])
    );
    assert_eq!(
        members_of(&dataset, tail_id),
        column_ids(&dataset, &["col_4", "col_5"])
    );
    let definitions = &dataset.manifest().column_groups;
    assert_eq!(
        definitions
            .iter()
            .find(|definition| definition.group_id == all_id)
            .map(|definition| (definition.name.as_str(), definition.version.as_str())),
        Some(("all", "v1")),
        "the retained half keeps the source key"
    );
    assert!(
        definitions
            .iter()
            .find(|definition| definition.group_id == anon_id)
            .unwrap()
            .is_anonymous()
    );
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .all(|fragment| fragment.files.len() == 3),
        "one file per result group per fragment"
    );
    for group_id in [all_id, anon_id, tail_id] {
        let object = read_group_object(&dataset, group_id).await;
        assert_eq!(object.fragments.len(), 2);
    }

    // Every column still reads the same values, and the previous version keeps
    // its single 6-column group.
    for column in 0..6 {
        assert_eq!(
            column_values(&dataset, &format!("col_{column}")).await,
            expected_values(0, 2, column)
        );
    }
    let previous = dataset.checkout_version(version_before).await.unwrap();
    assert_eq!(previous.manifest().column_groups.len(), 1);
    assert_eq!(
        members_of(&previous, all_id).len(),
        6,
        "the old version keeps the pre-split group"
    );
    assert_eq!(column_values(&previous, "col_5").await, expected_col_5);

    // Append after the regroup: the grouped writer writes one file per group.
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let batches = flat_batches(&schema, 6, 1, 1000);
    let batch = batches.into_iter().next().unwrap();
    dataset
        .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
        .await
        .unwrap();
    let last = dataset.manifest().fragments.last().unwrap();
    assert_eq!(last.files.len(), 3, "one file per persisted group");
    assert_eq!(
        column_values(&dataset, "col_5").await,
        expected_values(0, 2, 5)
            .into_iter()
            .chain(expected_values(1000, 1, 5))
            .collect::<Vec<_>>()
    );

    // Update after the regroup keeps the definitions and ids unchanged.
    let version_before_update = dataset.version_id();
    let updated = UpdateBuilder::new(Arc::new(dataset.clone()))
        .update_where("col_0 >= 0")
        .unwrap()
        .set("col_5", "col_5 + 1")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;
    dataset = Arc::try_unwrap(updated).unwrap_or_else(|dataset| dataset.as_ref().clone());
    assert_eq!(dataset.version_id(), version_before_update + 1);
    assert_eq!(group_ids(&dataset), vec![all_id, anon_id, tail_id]);
    assert_eq!(
        members_of(&dataset, tail_id),
        column_ids(&dataset, &["col_4", "col_5"])
    );

    // Append again so the table has two fragments for compaction to merge.
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let batches = flat_batches(&schema, 6, 1, 2000);
    let batch = batches.into_iter().next().unwrap();
    dataset
        .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
        .await
        .unwrap();
    assert_eq!(dataset.manifest().fragments.len(), 2);

    // Compaction keeps the groups: no automatic split or merge, ids and bases
    // unchanged.
    let expected_before_compact: Vec<i32> = expected_values(0, 2, 5)
        .into_iter()
        .chain(expected_values(1000, 1, 5))
        .map(|value| value + 1)
        .chain(expected_values(2000, 1, 5))
        .collect();
    let version_before_compact = dataset.version_id();
    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert!(
        dataset.version_id() > version_before_compact,
        "compaction publishes at least its rewrite version"
    );
    assert!(
        dataset.version_id() <= version_before_compact + 2,
        "at most the rewrite and a per-group repair/repack commit"
    );
    assert_eq!(
        dataset.manifest().fragments.len(),
        1,
        "compaction merges both fragments"
    );
    assert_eq!(
        group_ids(&dataset),
        vec![all_id, anon_id, tail_id],
        "compaction must not split or merge groups"
    );
    assert_eq!(
        members_of(&dataset, all_id),
        column_ids(&dataset, &["col_0", "col_1"])
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        column_values(&reopened, "col_5").await,
        expected_before_compact
    );

    // Collapse every group back into `all` (explicit base for the multi-source
    // merge), then split again: the new id must continue above the high-water
    // mark, never reusing the dropped ids.
    let collapse = RegroupColumnGroupsRequest {
        source_groups: vec![all_id, anon_id, tail_id],
        groups: vec![
            RegroupGroup::retain(
                all_id,
                ["col_0", "col_1", "col_2", "col_3", "col_4", "col_5"],
            )
            .clearing_base(),
        ],
    };
    let metrics = dataset
        .regroup_column_groups(collapse)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(metrics.fragments, dataset.manifest().fragments.len());
    assert_eq!(group_ids(&dataset), vec![all_id]);
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(old_high_water + 2),
        "dropping groups keeps the high-water mark"
    );

    let resplit = RegroupColumnGroupsRequest {
        source_groups: vec![all_id],
        groups: vec![
            RegroupGroup::retain(all_id, ["col_0", "col_1", "col_2"]),
            RegroupGroup::new(["col_3", "col_4", "col_5"]),
        ],
    };
    dataset
        .regroup_column_groups(resplit)
        .await
        .unwrap()
        .unwrap();
    let fresh = group_ids(&dataset)
        .into_iter()
        .find(|group_id| *group_id != all_id)
        .unwrap();
    assert_eq!(
        fresh,
        old_high_water + 3,
        "a dropped id is never reused; the next group id continues the high-water mark"
    );
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(old_high_water + 3)
    );
    assert!(![anon_id, tail_id].contains(&fresh));
}

/// Merge across bases, drop committed false-base groups (their data is moved
/// in the same operation), and move retained groups between the root and false
/// bases.
#[tokio::test]
async fn regroup_merges_across_false_bases_and_moves_groups() {
    let dir = tempfile::tempdir().unwrap();
    let base1_dir = tempfile::tempdir().unwrap();
    let base2_dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let initial_bases = Some(vec![
        BasePath::new(
            1,
            format!("file://{}", base1_dir.path().display()),
            Some("base1".into()),
            false,
        ),
        BasePath::new(
            2,
            format!("file://{}", base2_dir.path().display()),
            Some("base2".into()),
            false,
        ),
    ]);
    let mut dataset = create_grouped(
        uri,
        6,
        2,
        vec![
            spec(Some("a"), Some("v1"), &["col_0", "col_1"], Some(1)),
            spec(Some("b"), Some("v1"), &["col_2", "col_3"], None),
            spec(Some("c"), Some("v1"), &["col_4", "col_5"], Some(2)),
        ],
        initial_bases,
    )
    .await;
    let a_id = group_by_name(&dataset, "a").unwrap();
    let b_id = group_by_name(&dataset, "b").unwrap();
    let c_id = group_by_name(&dataset, "c").unwrap();
    assert_eq!(
        dataset
            .manifest()
            .column_groups
            .iter()
            .find(|d| d.group_id == a_id)
            .unwrap()
            .base_id,
        Some(1)
    );
    assert_eq!(
        dataset
            .manifest()
            .column_groups
            .iter()
            .find(|d| d.group_id == b_id)
            .unwrap()
            .base_id,
        None
    );
    assert_eq!(
        dataset
            .manifest()
            .column_groups
            .iter()
            .find(|d| d.group_id == c_id)
            .unwrap()
            .base_id,
        Some(2)
    );
    let v1 = dataset.version_id();
    let expected: Vec<Vec<i32>> = (0..6).map(|column| expected_values(0, 2, column)).collect();

    // Merge the root group `b` into `a` on base 1 (explicit base because the
    // result merges two sources). `b` is dropped after its root files are
    // tombstoned and its fields re-bound into `a`'s base-1 file.
    let merge_b = RegroupColumnGroupsRequest {
        source_groups: vec![a_id, b_id],
        groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_1", "col_2", "col_3"]).with_base(1)],
    };
    let metrics = dataset
        .regroup_column_groups(merge_b)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(metrics.fragments, 2);
    assert_eq!(dataset.version_id(), v1 + 1);
    assert_eq!(group_ids(&dataset), vec![a_id, c_id]);
    assert_eq!(
        members_of(&dataset, a_id),
        column_ids(&dataset, &["col_0", "col_1", "col_2", "col_3"])
    );
    assert_eq!(dataset.manifest().max_column_group_id, Some(c_id));
    for fragment in dataset.manifest().fragments.iter() {
        assert_eq!(fragment.files.len(), 2, "one file for a, one for c");
        let on_base1: Vec<_> = fragment
            .files
            .iter()
            .filter(|file| file.base_id == Some(1))
            .collect();
        let on_base2: Vec<_> = fragment
            .files
            .iter()
            .filter(|file| file.base_id == Some(2))
            .collect();
        assert_eq!(on_base1.len(), 1, "a's merged data lives on base 1");
        assert_eq!(on_base2.len(), 1, "c's data stays on base 2");
        assert_eq!(
            on_base1[0].fields.len(),
            4,
            "a's file holds all four merged columns"
        );
    }

    // Merge the committed false-base group `c` into `a` on base 1: `c` is
    // dropped, which the complete-manifest drop check allows once its data was
    // tombstoned in this same operation.
    let merge_c = RegroupColumnGroupsRequest {
        source_groups: vec![a_id, c_id],
        groups: vec![
            RegroupGroup::retain(a_id, ["col_0", "col_1", "col_2", "col_3", "col_4", "col_5"])
                .with_base(1),
        ],
    };
    let metrics = dataset
        .regroup_column_groups(merge_c)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(metrics.fragments, 2);
    assert_eq!(dataset.version_id(), v1 + 2);
    assert_eq!(group_ids(&dataset), vec![a_id]);
    assert_eq!(members_of(&dataset, a_id).len(), 6);
    for fragment in dataset.manifest().fragments.iter() {
        assert_eq!(fragment.files.len(), 1);
        assert_eq!(
            fragment.files[0].base_id,
            Some(1),
            "all merged data moved to base 1"
        );
    }
    for (column, values) in expected.iter().enumerate() {
        assert_eq!(
            column_values(&dataset, &format!("col_{column}")).await,
            *values
        );
    }

    // Previous versions still read their original layout: `a`+`b` merged at
    // v1+1 and the untouched three-group layout at v1.
    let mid = dataset.checkout_version(v1 + 1).await.unwrap();
    assert_eq!(group_ids(&mid), vec![a_id, c_id]);
    assert_eq!(column_values(&mid, "col_5").await, expected[5]);
    let original = Dataset::open(uri).await.unwrap();
    let original = original.checkout_version(v1).await.unwrap();
    assert_eq!(group_ids(&original), vec![a_id, b_id, c_id]);
    assert_eq!(column_values(&original, "col_5").await, expected[5]);

    // Move the retained group from base 1 back to the root (`clear_base`).
    let to_root = RegroupColumnGroupsRequest {
        source_groups: vec![a_id],
        groups: vec![
            RegroupGroup::retain(a_id, ["col_0", "col_1", "col_2", "col_3", "col_4", "col_5"])
                .clearing_base(),
        ],
    };
    let metrics = dataset
        .regroup_column_groups(to_root)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(metrics.fragments, 2);
    assert_eq!(dataset.manifest().column_groups[0].base_id, None);
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .all(|fragment| fragment.files.len() == 1 && fragment.files[0].base_id.is_none())
    );
    assert_eq!(column_values(&dataset, "col_0").await, expected[0]);

    // Move it from the root to base 2.
    let to_base2 = RegroupColumnGroupsRequest {
        source_groups: vec![a_id],
        groups: vec![
            RegroupGroup::retain(a_id, ["col_0", "col_1", "col_2", "col_3", "col_4", "col_5"])
                .with_base(2),
        ],
    };
    let metrics = dataset
        .regroup_column_groups(to_base2)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(metrics.fragments, 2);
    assert_eq!(dataset.manifest().column_groups[0].base_id, Some(2));
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .all(|fragment| fragment.files.len() == 1 && fragment.files[0].base_id == Some(2))
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(column_values(&reopened, "col_5").await, expected[5]);
}

/// Group-owned indices keep their owner, dependency fields and base: a split
/// that leaves every dependency in the retained group succeeds, while moving a
/// dependency out, dropping the owner or changing the owner's base is refused.
/// Root/global indices are not touched by a regroup.
#[tokio::test]
async fn regroup_preserves_or_refuses_group_owned_indices() {
    let dir = tempfile::tempdir().unwrap();
    let base1_dir = tempfile::tempdir().unwrap();
    let base2_dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = create_grouped(
        uri,
        4,
        2,
        vec![
            spec(Some("a"), Some("v1"), &["col_0", "col_1"], Some(1)),
            spec(Some("b"), Some("v1"), &["col_2", "col_3"], Some(2)),
        ],
        Some(vec![
            BasePath::new(
                1,
                format!("file://{}", base1_dir.path().display()),
                Some("base1".into()),
                false,
            ),
            BasePath::new(
                2,
                format!("file://{}", base2_dir.path().display()),
                Some("base2".into()),
                false,
            ),
        ]),
    )
    .await;
    let a_id = group_by_name(&dataset, "a").unwrap();
    let b_id = group_by_name(&dataset, "b").unwrap();
    let metadata = dataset
        .create_index_on_base(
            &["col_0"],
            IndexType::BTree,
            Some("a_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    assert_eq!(
        metadata.column_group_id,
        Some(a_id),
        "an index built on base 1 for a's column is owned by group a"
    );
    let index_uuid = metadata.uuid;
    let version_before = dataset.version_id();

    // Moving a dependency out of the owner is refused before anything is written.
    let move_dependency = RegroupColumnGroupsRequest {
        source_groups: vec![a_id],
        groups: vec![
            RegroupGroup::retain(a_id, ["col_1"]),
            RegroupGroup::new(["col_0"]),
        ],
    };
    expect_regroup_error(&mut dataset, move_dependency, "owns index").await;

    // Dropping the owner group is refused.
    let drop_owner = RegroupColumnGroupsRequest {
        source_groups: vec![a_id],
        groups: vec![RegroupGroup::new(["col_0"]), RegroupGroup::new(["col_1"])],
    };
    expect_regroup_error(&mut dataset, drop_owner, "drops the group").await;

    // Changing the owner's base is refused (v1 has no index relocation).
    let move_owner_base = RegroupColumnGroupsRequest {
        source_groups: vec![a_id],
        groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_1"]).with_base(2)],
    };
    expect_regroup_error(&mut dataset, move_owner_base, "changes its base").await;
    assert_eq!(dataset.version_id(), version_before);

    // Renaming the owner changes no dependency, base or data: allowed.
    let rename_owner = RegroupColumnGroupsRequest {
        source_groups: vec![a_id],
        groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_1"]).with_key("left", "v1")],
    };
    dataset
        .regroup_column_groups(rename_owner)
        .await
        .unwrap()
        .unwrap();
    let loaded = dataset.load_indices_by_name("a_idx").await.unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].uuid, index_uuid);
    assert_eq!(loaded[0].column_group_id, Some(a_id));
    assert_eq!(loaded[0].base_id, Some(1));
    assert_eq!(group_by_name(&dataset, "left"), Some(a_id));

    // Splitting off a non-dependency column keeps the index on the retained
    // group (same owner, base and UUID).
    let split_non_dependency = RegroupColumnGroupsRequest {
        source_groups: vec![a_id],
        groups: vec![
            RegroupGroup::retain(a_id, ["col_0"]),
            RegroupGroup::new(["col_1"]),
        ],
    };
    let metrics = dataset
        .regroup_column_groups(split_non_dependency)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(metrics.fragments, 2);
    let loaded = dataset.load_indices_by_name("a_idx").await.unwrap();
    assert_eq!(loaded[0].uuid, index_uuid);
    assert_eq!(loaded[0].column_group_id, Some(a_id));
    assert_eq!(loaded[0].base_id, Some(1));
    assert_eq!(members_of(&dataset, a_id), column_ids(&dataset, &["col_0"]));

    // Merging `b` (on base 2) into the retained `a` keeps a's index and drops
    // the committed false-base group b after moving its data.
    let merge_b = RegroupColumnGroupsRequest {
        source_groups: vec![a_id, b_id],
        groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_2", "col_3"]).with_base(1)],
    };
    let metrics = dataset
        .regroup_column_groups(merge_b)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(metrics.fragments, 2);
    assert_eq!(
        group_ids(&dataset),
        vec![a_id, group_by_column(&dataset, "col_1")]
    );
    let loaded = dataset.load_indices_by_name("a_idx").await.unwrap();
    assert_eq!(loaded[0].uuid, index_uuid);
    assert_eq!(loaded[0].column_group_id, Some(a_id));
    assert_eq!(loaded[0].base_id, Some(1));
    let mut reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        column_values(&reopened, "col_3").await,
        expected_values(0, 2, 3)
    );

    // A root/global index is not touched by a regroup: split the merged group
    // while moving its non-dependency columns to a new group on base 1.
    let global = reopened
        .create_index(
            &["col_2"],
            IndexType::BTree,
            Some("global_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(
        global.column_group_id, None,
        "a root/global index has no group owner"
    );
    let mut dataset = Dataset::open(uri).await.unwrap();
    let split_around_global = RegroupColumnGroupsRequest {
        source_groups: vec![a_id],
        groups: vec![
            RegroupGroup::retain(a_id, ["col_0"]),
            RegroupGroup::new(["col_2"]).with_base(1),
            RegroupGroup::new(["col_3"]).with_base(1),
        ],
    };
    dataset
        .regroup_column_groups(split_around_global)
        .await
        .unwrap()
        .unwrap();
    let loaded = dataset.load_indices_by_name("a_idx").await.unwrap();
    assert_eq!(loaded[0].uuid, index_uuid);
    assert_eq!(loaded[0].column_group_id, Some(a_id));
    let global = dataset.load_indices_by_name("global_idx").await.unwrap();
    assert_eq!(global.len(), 1);
    assert_eq!(global[0].column_group_id, None);
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        column_values(&reopened, "col_2").await,
        expected_values(0, 2, 2)
    );
    let filtered = reopened
        .scan()
        .filter("col_0 = 0")
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert!(filtered.iter().map(RecordBatch::num_rows).sum::<usize>() > 0);
}

/// Every validation rule rejects the plan before writing anything: the version,
/// definitions and references stay untouched.
#[tokio::test]
async fn regroup_rejects_invalid_plans_without_writing() {
    let dir = tempfile::tempdir().unwrap();
    let false_base = tempfile::tempdir().unwrap();
    let true_base = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = create_grouped(
        uri,
        6,
        1,
        vec![
            spec(Some("a"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("b"), Some("v1"), &["col_2", "col_3"], None),
            spec(Some("c"), Some("v1"), &["col_4", "col_5"], None),
        ],
        Some(vec![
            BasePath::new(
                1,
                format!("file://{}", false_base.path().display()),
                Some("false".into()),
                false,
            ),
            BasePath::new(
                2,
                format!("file://{}", true_base.path().display()),
                Some("true".into()),
                true,
            ),
        ]),
    )
    .await;
    let a_id = group_by_name(&dataset, "a").unwrap();
    let b_id = group_by_name(&dataset, "b").unwrap();
    let c_id = group_by_name(&dataset, "c").unwrap();

    // Source list rules.
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: Vec::new(),
            groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_1"])],
        },
        "at least one source group",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id, a_id],
            groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_1"])],
        },
        "more than once",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![99],
            groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_1"])],
        },
        "does not exist",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: Vec::new(),
        },
        "at least one result group",
    )
    .await;

    // Column partition rules.
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![RegroupGroup::retain(a_id, Vec::<String>::new())],
        },
        "lists no columns",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_0"])],
        },
        "more than once",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_2"])],
        },
        "not a member of any source group",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![RegroupGroup::retain(a_id, ["col_0", "missing"])],
        },
        "not a top-level column",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id, b_id],
            groups: vec![
                RegroupGroup::retain(a_id, ["col_0", "col_1", "col_2"]).clearing_base(),
                RegroupGroup::new(["col_2", "col_3"]),
            ],
        },
        "more than one result group",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![RegroupGroup::retain(a_id, ["col_0"])],
        },
        "do not cover every field",
    )
    .await;

    // Retention rules.
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![RegroupGroup::retain(99, ["col_0", "col_1"])],
        },
        "not one of source_groups",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id, b_id],
            groups: vec![
                RegroupGroup::retain(a_id, ["col_0"]),
                RegroupGroup::retain(a_id, ["col_1"]),
                RegroupGroup::retain(b_id, ["col_2", "col_3"]),
            ],
        },
        "at most once",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id, b_id],
            groups: vec![
                RegroupGroup::retain(a_id, ["col_2", "col_3"]),
                RegroupGroup::new(["col_0", "col_1"]),
            ],
        },
        "keeps none of its fields",
    )
    .await;

    // Key rules.
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![
                RegroupGroup::retain(a_id, ["col_0"]),
                RegroupGroup {
                    name: Some("only_name".into()),
                    ..RegroupGroup::new(["col_1"])
                },
            ],
        },
        "without a version",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![
                RegroupGroup::retain(a_id, ["col_0"]),
                RegroupGroup::new(["col_1"]).with_key("only_name", ""),
            ],
        },
        "sets column-group name",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![RegroupGroup {
                name: Some("only_name".into()),
                ..RegroupGroup::retain(a_id, ["col_0", "col_1"])
            }],
        },
        "without a version",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_1"]).with_key("b", "v1")],
        },
        "unique",
    )
    .await;

    // Base rules.
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id, b_id],
            groups: vec![RegroupGroup::retain(
                a_id,
                ["col_0", "col_1", "col_2", "col_3"],
            )],
        },
        "does not state a base",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id, b_id],
            groups: vec![RegroupGroup::new(["col_0", "col_1", "col_2", "col_3"])],
        },
        "does not state a base",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![RegroupGroup::new(["col_0", "col_1"]).clearing_base()],
        },
        "clear_base without retain",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![RegroupGroup {
                base_id: Some(1),
                clear_base: true,
                ..RegroupGroup::retain(a_id, ["col_0", "col_1"])
            }],
        },
        "both base_id",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_1"]).with_base(2)],
        },
        "is_dataset_root=true",
    )
    .await;
    expect_regroup_error(
        &mut dataset,
        RegroupColumnGroupsRequest {
            source_groups: vec![a_id],
            groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_1"]).with_base(99)],
        },
        "not registered",
    )
    .await;

    // A rejected plan leaves every existing group and its data intact.
    assert_eq!(group_ids(&dataset), vec![a_id, b_id, c_id]);
    assert_eq!(
        column_values(&dataset, "col_5").await,
        expected_values(0, 1, 5)
    );
}

/// A file mixing source-group fields with fields outside the source groups is
/// refused by plan validation: an explicit regroup only rewrites files that
/// belong entirely to the source groups.
#[tokio::test]
async fn regroup_refuses_mixed_group_files() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = create_grouped(
        uri,
        4,
        1,
        vec![
            spec(Some("a"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("b"), Some("v1"), &["col_2", "col_3"], None),
        ],
        None,
    )
    .await;
    let a_id = group_by_name(&dataset, "a").unwrap();

    // Inject a file mixing a source-group field (col_0 of `a`) with a field
    // outside the source groups (col_2 of `b`) into a manifest snapshot. The
    // plan only has to see the layout; the file is never opened.
    let mut manifest = dataset.manifest().clone();
    let mut fragment = manifest.fragments[0].clone();
    fragment.files.push(DataFile::new(
        "data/mixed.lance",
        vec![0, 2],
        vec![0, 1],
        ConcreteFileVersion::V2_0,
        None,
        None,
    ));
    manifest.fragments = Arc::new(vec![fragment]);

    let request = RegroupColumnGroupsRequest {
        source_groups: vec![a_id],
        groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_1"])],
    };
    let error =
        crate::dataset::regroup_plan::plan_regroup(&manifest, dataset.schema(), &[], &request)
            .expect_err("a mixed group file must be refused");
    assert!(error.to_string().contains("mixes fields"), "{error}");
    assert!(error.to_string().contains("data/mixed.lance"), "{error}");
}

/// A blob column stays at the dataset root: plan validation refuses to place a
/// group containing a blob field on a false base before any data is written.
#[tokio::test]
async fn regroup_rejects_blob_column_on_a_false_base() {
    let dir = tempfile::tempdir().unwrap();
    let base_dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = create_grouped(
        uri,
        2,
        1,
        vec![
            spec(Some("a"), Some("v1"), &["col_0"], None),
            spec(Some("b"), Some("v1"), &["col_1"], None),
        ],
        Some(vec![BasePath::new(
            5,
            format!("file://{}", base_dir.path().display()),
            Some("blob_base".into()),
            false,
        )]),
    )
    .await;
    let b_id = group_by_name(&dataset, "b").unwrap();
    let version = dataset.version_id();
    let definitions = dataset.manifest().column_groups.clone();

    // A schema with the same top-level field ids where `b`'s member (field 1)
    // is a blob v2 column. Planning only inspects the schema and the manifest,
    // so no blob data has to be written.
    let arrow_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("col_0", DataType::Int32, true),
        complete_blob_v2_field("col_1", true),
    ]));
    let blob_schema = lance_core::datatypes::Schema::try_from(arrow_schema.as_ref()).unwrap();
    let move_blob = RegroupColumnGroupsRequest {
        source_groups: vec![b_id],
        groups: vec![RegroupGroup::retain(b_id, ["col_1"]).with_base(1)],
    };
    let error = crate::dataset::regroup_plan::plan_regroup(
        dataset.manifest(),
        &blob_schema,
        &[],
        &move_blob,
    )
    .expect_err("a blob group cannot move to a false base");
    assert!(error.to_string().contains("blob"), "{error}");
    assert!(error.to_string().contains("root"), "{error}");

    // The real dataset is untouched (planning writes nothing).
    assert_eq!(dataset.version_id(), version);
    assert_eq!(dataset.manifest().column_groups, definitions);
}

/// Legacy V1 data files cannot be rewritten by an explicit regroup (a rename
/// that leaves them in place is still allowed).
#[tokio::test]
async fn regroup_refuses_to_rewrite_legacy_v1_files() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = flat_schema(2);
    let batches = flat_batches(&schema, 2, 1, 0);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            max_rows_per_file: ROWS,
            // Create-time layout: the legacy V1 all-column file spans the one
            // explicit group and moves into it; the new column opens a second
            // group.
            column_groups: ColumnGroupMode::Fixed(2),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // Add one more column/group.
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("label_v1".into(), "col_0".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    assert!(dataset.manifest().has_column_groups());
    let v1_group = dataset
        .list_column_groups()
        .unwrap()
        .into_iter()
        .find(|group| group.field_ids.len() == 2)
        .expect("the anchored V1 file forms one group");
    let version = dataset.version_id();
    let definitions = dataset.manifest().column_groups.clone();

    let split = RegroupColumnGroupsRequest {
        source_groups: vec![v1_group.group_id],
        groups: vec![
            RegroupGroup::retain(v1_group.group_id, ["col_0"]),
            RegroupGroup::new(["col_1"]),
        ],
    };
    let error = dataset
        .regroup_column_groups(split)
        .await
        .expect_err("legacy V1 files cannot be repacked");
    assert!(
        error.to_string().contains("V1") || error.to_string().contains("V2"),
        "unexpected error: {error}"
    );
    assert_eq!(dataset.version_id(), version);
    assert_eq!(dataset.manifest().column_groups, definitions);

    // A rename leaves the V1 files in place, so it needs no data rewrite.
    let rename = RegroupColumnGroupsRequest {
        source_groups: vec![v1_group.group_id],
        groups: vec![
            RegroupGroup::retain(v1_group.group_id, ["col_0", "col_1"]).with_key("legacy", "v1"),
        ],
    };
    dataset
        .regroup_column_groups(rename)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(group_by_name(&dataset, "legacy"), Some(v1_group.group_id));
    assert_eq!(
        column_values(&dataset, "col_1").await,
        expected_values(0, 1, 1)
    );
}

/// Empty (S2) groups carry no data: renaming them rewrites nothing, and a
/// committed empty group on a false base can be dropped by merging it into a
/// retained group (the complete-manifest drop check allows it once no data
/// file remains).
#[tokio::test]
async fn regroup_renames_empty_groups_and_drops_an_empty_false_base_group() {
    let dir = tempfile::tempdir().unwrap();
    let base_dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = create_grouped(
        uri,
        1,
        1,
        vec![spec(Some("a"), Some("v1"), &["col_0"], None)],
        Some(vec![BasePath::new(
            7,
            format!("file://{}", base_dir.path().display()),
            Some("unused".into()),
            false,
        )]),
    )
    .await;
    assert_eq!(
        dataset
            .manifest()
            .base_paths
            .keys()
            .copied()
            .collect::<Vec<_>>(),
        vec![1]
    );

    // Zero-row overwrite: `a` keeps col_0 at the root and `empty_b` holds
    // col_1 on base 1 with an empty (S2) group object.
    let schema = flat_schema(2);
    let empty = RecordBatch::new_empty(schema.clone());
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(empty)], schema),
        WriteDestination::Dataset(Arc::new(dataset)),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            max_rows_per_file: ROWS,
            column_group_specs: vec![
                spec(Some("a_kept"), Some("v1"), &["col_0"], None),
                spec(None, None, &["col_1"], Some(1)),
            ],
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let a_id = group_by_name(&dataset, "a_kept").unwrap();
    assert_eq!(
        a_id, 1,
        "overwrite mints ids above the retained high-water mark"
    );
    let b_id = group_by_column(&dataset, "col_1");
    assert_eq!(b_id, 2);
    assert_eq!(
        dataset
            .manifest()
            .column_groups
            .iter()
            .find(|d| d.group_id == b_id)
            .unwrap()
            .base_id,
        Some(1)
    );
    assert!(dataset.manifest().fragments.is_empty());
    assert!(read_group_object(&dataset, b_id).await.fragments.is_empty());
    let version = dataset.version_id();

    // Rename both empty groups: no data action, no file rewrite.
    let rename = RegroupColumnGroupsRequest {
        source_groups: vec![a_id, b_id],
        groups: vec![
            RegroupGroup::retain(a_id, ["col_0"]).with_key("left", "v1"),
            RegroupGroup::retain(b_id, ["col_1"]).with_key("", ""),
        ],
    };
    let metrics = dataset
        .regroup_column_groups(rename)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(metrics, RegroupMetrics::default());
    assert_eq!(dataset.version_id(), version + 1);
    assert_eq!(group_ids(&dataset), vec![a_id, b_id]);
    assert_eq!(group_by_name(&dataset, "left"), Some(a_id));
    assert!(
        dataset
            .manifest()
            .column_groups
            .iter()
            .find(|d| d.group_id == b_id)
            .unwrap()
            .is_anonymous()
    );

    // Merge the empty committed false-base group into `left` at the root
    // (explicit clear_base because the result merges two sources). The old
    // group object is empty, so the relaxed drop check allows dropping it.
    let merge = RegroupColumnGroupsRequest {
        source_groups: vec![a_id, b_id],
        groups: vec![RegroupGroup::retain(a_id, ["col_0", "col_1"]).clearing_base()],
    };
    let metrics = dataset.regroup_column_groups(merge).await.unwrap().unwrap();
    assert_eq!(metrics, RegroupMetrics::default());
    assert_eq!(dataset.version_id(), version + 2);
    assert_eq!(group_ids(&dataset), vec![a_id]);
    assert_eq!(members_of(&dataset, a_id).len(), 2);
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(b_id),
        "dropping a group keeps the high-water mark"
    );
    let previous = dataset.checkout_version(version + 1).await.unwrap();
    assert_eq!(
        previous
            .manifest()
            .column_groups
            .iter()
            .find(|d| d.group_id == b_id)
            .unwrap()
            .base_id,
        Some(1),
        "the old version keeps the false-base group"
    );

    // Appending rows afterwards writes to the retained root group.
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let batches = flat_batches(&schema, 2, 1, 500);
    let batch = batches.into_iter().next().unwrap();
    dataset
        .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
        .await
        .unwrap();
    assert_eq!(
        column_values(&dataset, "col_1").await,
        expected_values(500, 1, 1)
    );
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .all(|fragment| fragment.files.len() == 1 && fragment.files[0].base_id.is_none())
    );
}

/// A group rename/regroup conflict is rejected atomically (no partial group
/// state, no new version from the stale plan); retrying against the current
/// version allocates a fresh id without colliding with the concurrent commit.
#[tokio::test]
async fn regroup_conflict_is_atomic_and_retry_allocates_a_fresh_id() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut stale = create_grouped(
        uri,
        2,
        1,
        vec![spec(Some("a"), Some("v1"), &["col_0", "col_1"], None)],
        None,
    )
    .await;
    let a_id = group_by_name(&stale, "a").unwrap();
    let version_before = stale.version_id();
    let expected_col_1 = expected_values(0, 1, 1);

    // Another writer renames the same group concurrently.
    let mut other = Dataset::open(uri).await.unwrap();
    other.name_column_group(a_id, "left", "v1").await.unwrap();
    let concurrent_version = other.version_id();
    assert_eq!(concurrent_version, version_before + 1);

    // The stale handle's regroup conflicts with the concurrent group change and
    // publishes nothing.
    let request = RegroupColumnGroupsRequest {
        source_groups: vec![a_id],
        groups: vec![
            RegroupGroup::retain(a_id, ["col_0"]),
            RegroupGroup::new(["col_1"]),
        ],
    };
    let error = stale
        .regroup_column_groups(request)
        .await
        .expect_err("a stale regroup must conflict with the concurrent group change");
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "unexpected error: {error}"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.version_id(),
        concurrent_version,
        "the rejected plan must not publish a version"
    );
    assert_eq!(reopened.manifest().column_groups.len(), 1);
    assert_eq!(reopened.manifest().column_groups[0].name, "left");
    assert_eq!(reopened.manifest().column_groups[0].field_ids.len(), 2);
    assert_eq!(column_values(&reopened, "col_1").await, expected_col_1);

    // Retrying the same plan against the current version succeeds, keeps the
    // retained id and allocates the new id above the high-water mark.
    let mut current = reopened;
    let request = RegroupColumnGroupsRequest {
        source_groups: vec![a_id],
        groups: vec![
            RegroupGroup::retain(a_id, ["col_0"]),
            RegroupGroup::new(["col_1"]),
        ],
    };
    let metrics = current
        .regroup_column_groups(request)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(metrics.fragments, 1);
    assert_eq!(current.manifest().max_column_group_id, Some(a_id + 1));
    assert_eq!(group_ids(&current), vec![a_id, a_id + 1]);
    assert_eq!(
        current
            .manifest()
            .column_groups
            .iter()
            .find(|d| d.group_id == a_id)
            .unwrap()
            .name,
        "left",
        "the retry lands on top of the concurrent rename"
    );
    assert_eq!(column_values(&current, "col_1").await, expected_col_1);
}
