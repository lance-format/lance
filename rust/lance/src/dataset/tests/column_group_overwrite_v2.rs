// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Grouped overwrite (scheme B, V2 composite with `ResetTable`).
//!
//! Overwriting a dataset that carries column-group state (including an empty
//! B layout) requires an explicit `WriteParams::column_group_specs` list. The
//! commit resets the table and rebuilds fields, per-group files and
//! definitions from the specs under new ids, while keeping the group-id
//! high-water mark, the paired sticky layout flag, config, table metadata, base
//! paths and clustering. Old group definitions, refs and indices are cleared
//! rather than migrated. These tests pin the rejection without specs, explicit
//! rebuilds (multi-base, empty layouts, nested/empty/all-null data), cleared
//! old indices, stable row ids, sharding, invalid specs and the L0 fallback.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StructArray};
use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
use lance_core::{Error, ROW_ID};
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_table::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
use lance_table::format::{BasePath, ColumnGroupDefinition, ColumnManifest, ManifestBuildConfig};
use lance_table::io::column_manifest::read_column_manifest_checked;

use crate::Dataset;
use crate::dataset::blob::test_util::{complete_blob_v2_array, complete_blob_v2_field};
use crate::dataset::{
    ColumnGroupMode, CreateColumnGroupSpec, NewColumnTransform, WriteMode, WriteParams,
};
use crate::index::DatasetIndexExt;
use lance_file::version::LanceFileVersion;

const ROWS: usize = 8;

fn flat_schema(columns: usize) -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(
        (0..columns)
            .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
            .collect::<Vec<_>>(),
    ))
}

/// `fragments` record batches over `columns` flat Int32 columns. Every value
/// carries `offset` so an overwrite can be distinguished from the old data.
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

fn grouped_params() -> WriteParams {
    WriteParams {
        max_rows_per_file: ROWS,
        skip_auto_cleanup: true,
        ..Default::default()
    }
}

fn overwrite_params(specs: Vec<CreateColumnGroupSpec>) -> WriteParams {
    WriteParams {
        mode: WriteMode::Overwrite,
        // One fragment per input batch, as the create helpers do.
        max_rows_per_file: ROWS,
        column_group_specs: specs,
        skip_auto_cleanup: true,
        ..Default::default()
    }
}

async fn create_flat(uri: &str, columns: usize, fragments: usize, params: WriteParams) -> Dataset {
    let schema = flat_schema(columns);
    let batches = flat_batches(&schema, columns, fragments, 0);
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(params),
    )
    .await
    .unwrap()
}

async fn overwrite_flat_with_params(
    uri: &str,
    columns: usize,
    fragments: usize,
    offset: i32,
    params: WriteParams,
) -> Result<Dataset, Error> {
    let schema = flat_schema(columns);
    let batches = flat_batches(&schema, columns, fragments, offset);
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(params),
    )
    .await
}

async fn overwrite_flat(
    uri: &str,
    columns: usize,
    specs: Vec<CreateColumnGroupSpec>,
) -> Result<Dataset, Error> {
    overwrite_flat_with_params(uri, columns, 1, 0, overwrite_params(specs)).await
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
        &dataset.manifest,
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

fn definition_members(dataset: &Dataset) -> Vec<Vec<i32>> {
    dataset
        .manifest()
        .column_groups
        .iter()
        .map(|definition| definition.field_ids.clone())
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

fn refs_by_group(dataset: &Dataset) -> HashMap<u32, (String, Option<u64>)> {
    dataset
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| {
            (
                reference.group_id,
                (reference.manifest_path.clone(), reference.manifest_size),
            )
        })
        .collect()
}

/// A grouped table cannot be overwritten without stating the new layout: no
/// `ColumnGroupMode`, default mode or regroup flag may clear or rebuild groups
/// implicitly.
#[tokio::test]
async fn overwrite_of_a_grouped_table_without_specs_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut params = grouped_params();
    params.column_groups = ColumnGroupMode::Fixed(2);
    let dataset = create_flat(uri, 4, 2, params).await;
    let version = dataset.version_id();
    let definitions = dataset.manifest().column_groups.clone();
    let expected = column_values(&dataset, "col_1").await;
    drop(dataset);

    for case in 0..4 {
        let mut params = overwrite_params(Vec::new());
        match case {
            0 => {}
            1 => params.column_groups = ColumnGroupMode::Fixed(2),
            2 => params.column_groups = ColumnGroupMode::Auto,
            _ => params.regroup_column_groups = true,
        }
        let error = overwrite_flat_with_params(uri, 4, 1, 0, params)
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "case {case}: unexpected error: {error}"
        );
        assert!(
            error.to_string().contains("column_group_specs"),
            "case {case}: {error}"
        );

        let reopened = Dataset::open(uri).await.unwrap();
        assert_eq!(reopened.version_id(), version, "case {case}");
        assert_eq!(
            reopened.manifest().column_groups,
            definitions,
            "case {case}"
        );
        assert_eq!(
            column_values(&reopened, "col_1").await,
            expected,
            "case {case}"
        );
    }
}

/// A table whose groups were all dropped (or whose grouped state was restored
/// onto a pre-group snapshot) is still a B table: an overwrite without specs is
/// refused, and an explicit rebuild gets ids above the retained high-water mark.
#[tokio::test]
async fn overwrite_of_an_empty_b_layout_requires_specs_and_keeps_the_high_water() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    // Version 1: a plain (L0) table.
    let dataset = create_flat(uri, 2, 1, grouped_params()).await;
    let l0_version = dataset.version_id();
    assert!(!dataset.manifest().has_column_groups());

    // M7 removed the implicit L0→B conversion, so a lineage that was grouped
    // after a legacy version is constructed as a test fixture: commit the
    // sticky B state (layout flag + high-water mark, no definitions) on top of
    // the L0 version, then restore to the pre-group snapshot. The restore keeps
    // the B layout sticky: empty definitions, no refs, high-water mark and
    // flags.
    let grouped = commit_flag_only_b_layout(&dataset, uri).await;
    let high_water = grouped
        .manifest()
        .max_column_group_id
        .expect("a grouped layout has a high-water mark");
    let mut old = grouped.checkout_version(l0_version).await.unwrap();
    old.restore().await.unwrap();

    let restored = Dataset::open(uri).await.unwrap();
    let restored_version = restored.version_id();
    let manifest = restored.manifest();
    assert!(manifest.has_column_groups());
    assert!(manifest.column_groups.is_empty());
    assert!(manifest.column_manifests.is_empty());
    assert_eq!(manifest.max_column_group_id, Some(high_water));
    assert_ne!(manifest.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
    assert_ne!(manifest.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
    let restored_values = column_values(&restored, "col_0").await;
    drop(grouped);
    drop(dataset);

    // An empty B layout still requires explicit specs; it must not silently
    // publish root-only data or drop the high-water mark.
    let error = overwrite_flat(uri, 2, Vec::new()).await.unwrap_err();
    assert!(
        matches!(error, Error::InvalidInput { .. }),
        "unexpected error: {error}"
    );
    assert!(error.to_string().contains("column_group_specs"), "{error}");
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), restored_version);
    assert!(reopened.manifest().column_groups.is_empty());

    // Explicit specs rebuild the layout under ids above the retained mark.
    let dataset = overwrite_flat_with_params(
        uri,
        2,
        2,
        3000,
        overwrite_params(vec![
            spec(Some("left"), Some("v1"), &["col_0"], None),
            spec(Some("right"), Some("v1"), &["col_1"], None),
        ]),
    )
    .await
    .unwrap();
    let definitions = &dataset.manifest().column_groups;
    assert_eq!(definitions.len(), 2);
    assert_eq!(
        definitions
            .iter()
            .map(|definition| definition.group_id)
            .collect::<Vec<_>>(),
        vec![high_water + 1, high_water + 2]
    );
    assert_eq!(dataset.manifest().max_column_group_id, Some(high_water + 2));
    let top: Vec<i32> = dataset
        .schema()
        .fields
        .iter()
        .map(|field| field.id)
        .collect();
    assert_eq!(
        definition_members(&dataset),
        vec![vec![top[0]], vec![top[1]]]
    );
    assert!(dataset.manifest().column_manifests.len() == 2);
    assert!(
        dataset
            .manifest()
            .column_manifests
            .iter()
            .all(|reference| !reference.manifest_path.is_empty())
    );
    assert_eq!(
        dataset.manifest().reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
        FLAG_COLUMN_GROUP_LAYOUT
    );
    assert_eq!(
        dataset.manifest().writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
        FLAG_COLUMN_GROUP_LAYOUT
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        column_values(&reopened, "col_1").await,
        expected_values(3000, 2, 1)
    );
    let group_object = read_group_object(&reopened, high_water + 1).await;
    assert_eq!(group_object.fragments.len(), 2);

    // The restored pre-group snapshot stays readable at its own version.
    let historical = Dataset::open(uri)
        .await
        .unwrap()
        .checkout_version(restored_version)
        .await
        .unwrap();
    assert_eq!(column_values(&historical, "col_0").await, restored_values);
}

/// An overwrite rebuilds named groups with new ids called from the retained
/// high-water mark and never revives the old definitions or object references.
#[tokio::test]
async fn overwrite_with_explicit_specs_rebuilds_groups_with_new_ids() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut params = grouped_params();
    params.column_group_specs = vec![
        spec(Some("old_left"), Some("v1"), &["col_0", "col_1"], None),
        spec(Some("old_right"), Some("v1"), &["col_2", "col_3"], None),
    ];
    let dataset = create_flat(uri, 4, 2, params).await;
    let old_definitions = dataset.manifest().column_groups.clone();
    let old_high_water = dataset.manifest().max_column_group_id.unwrap();
    let old_version = dataset.version_id();
    let old_refs = refs_by_group(&dataset);
    let old_values = column_values(&dataset, "col_1").await;
    drop(dataset);

    let dataset = overwrite_flat_with_params(
        uri,
        4,
        2,
        5000,
        overwrite_params(vec![
            spec(Some("new_left"), Some("v2"), &["col_0", "col_1"], None),
            spec(None, None, &["col_2", "col_3"], None),
        ]),
    )
    .await
    .unwrap();

    let definitions = &dataset.manifest().column_groups;
    assert_eq!(definitions.len(), 2);
    assert_eq!(
        definitions
            .iter()
            .map(|definition| definition.group_id)
            .collect::<Vec<_>>(),
        vec![old_high_water + 1, old_high_water + 2]
    );
    for new in definitions {
        assert!(
            !old_definitions
                .iter()
                .any(|old| old.group_id == new.group_id),
            "an overwritten group must not reuse old id {}",
            new.group_id
        );
        assert_eq!(new.base_id, None);
    }
    assert_eq!(definitions[0].name, "new_left");
    assert_eq!(definitions[0].version, "v2");
    assert!(definitions[1].name.is_empty() && definitions[1].version.is_empty());
    let top: Vec<i32> = dataset
        .schema()
        .fields
        .iter()
        .map(|field| field.id)
        .collect();
    assert_eq!(
        definition_members(&dataset),
        vec![vec![top[0], top[1]], vec![top[2], top[3]]]
    );
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(old_high_water + 2)
    );

    // New objects replaced the old references; old ids are not referenced.
    let refs = refs_by_group(&dataset);
    assert_eq!(refs.len(), 2);
    for old in &old_definitions {
        assert!(!refs.contains_key(&old.group_id));
    }
    for (group_id, (path, size)) in &refs {
        assert!(!path.is_empty());
        assert!(size.is_some());
        assert_ne!(old_refs.get(group_id), Some(&(path.clone(), *size)));
    }
    assert_eq!(dataset.manifest().fragments.len(), 2);
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .all(|fragment| fragment.files.len() == 2)
    );
    for group_id in group_ids(&dataset) {
        let object = read_group_object(&dataset, group_id).await;
        assert_eq!(object.group_id, group_id);
        assert_eq!(object.fragments.len(), 2);
    }

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        column_values(&reopened, "col_1").await,
        expected_values(5000, 2, 1)
    );
    assert_eq!(
        column_values(&reopened, "col_3").await,
        expected_values(5000, 2, 3)
    );

    // The old version keeps its own definitions, refs, objects and data.
    let historical = Dataset::open(uri)
        .await
        .unwrap()
        .checkout_version(old_version)
        .await
        .unwrap();
    assert_eq!(historical.manifest().column_groups, old_definitions);
    assert_eq!(
        historical.manifest().max_column_group_id,
        Some(old_high_water)
    );
    assert_eq!(refs_by_group(&historical), old_refs);
    assert_eq!(column_values(&historical, "col_1").await, old_values);
    for old in &old_definitions {
        let object = read_group_object(&historical, old.group_id).await;
        assert_eq!(object.fragments.len(), 2);
    }
}

/// A grouped overwrite clears every old index (group-owned and root/global) and
/// places the new groups on their explicit bases: registered false bases or the
/// dataset root. The old version keeps its indices and data.
#[tokio::test]
async fn overwrite_clears_old_indices_and_places_groups_on_registered_bases() {
    let dir = tempfile::tempdir().unwrap();
    let base_dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base_uri = format!("file://{}", base_dir.path().display());

    let mut params = grouped_params();
    params.initial_bases = Some(vec![BasePath::new(
        1,
        base_uri.clone(),
        Some("b1".into()),
        false,
    )]);
    params.column_group_specs = vec![
        spec(Some("left"), Some("v1"), &["col_0", "col_1"], Some(1)),
        spec(Some("right"), Some("v1"), &["col_2", "col_3"], None),
    ];
    let mut dataset = create_flat(uri, 4, 2, params).await;
    assert_eq!(
        dataset
            .manifest()
            .base_paths
            .keys()
            .copied()
            .collect::<Vec<_>>(),
        vec![1]
    );
    let old_definitions = dataset.manifest().column_groups.clone();
    let old_high_water = dataset.manifest().max_column_group_id.unwrap();
    let old_values = column_values(&dataset, "col_1").await;

    // One group-owned index on base 1 and one root/global index at the root.
    let group_index = dataset
        .create_index_on_base(
            &["col_0"],
            IndexType::BTree,
            Some("left_idx".into()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    assert_eq!(
        group_index.column_group_id,
        Some(old_definitions[0].group_id)
    );
    assert_eq!(group_index.base_id, Some(1));
    let root_index = dataset
        .create_index(
            &["col_2"],
            IndexType::BTree,
            Some("right_root_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(root_index.column_group_id, None);
    assert_eq!(root_index.base_id, None);
    assert_eq!(dataset.load_indices().await.unwrap().len(), 2);
    let indexed_version = dataset.version_id();
    drop(dataset);

    // Explicit specs rebuild the layout on the registered base and the root;
    // no index is carried over.
    let dataset = overwrite_flat_with_params(
        uri,
        4,
        2,
        5000,
        overwrite_params(vec![
            spec(Some("left"), Some("v2"), &["col_0", "col_1"], Some(1)),
            spec(Some("right"), Some("v2"), &["col_2", "col_3"], None),
        ]),
    )
    .await
    .unwrap();
    let definitions = dataset.manifest().column_groups.clone();
    assert_eq!(definitions.len(), 2);
    assert_eq!(definitions[0].group_id, old_high_water + 1);
    assert_eq!(definitions[1].group_id, old_high_water + 2);
    assert_eq!(definitions[0].name, "left");
    assert_eq!(definitions[0].version, "v2");
    assert_eq!(definitions[0].base_id, Some(1));
    assert_eq!(definitions[1].base_id, None);
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(old_high_water + 2)
    );
    assert!(dataset.load_indices().await.unwrap().is_empty());

    let reopened = Dataset::open(uri).await.unwrap();
    assert!(
        reopened.load_indices().await.unwrap().is_empty(),
        "old indices must not be migrated by an overwrite"
    );
    assert!(reopened.describe_indices(None).await.unwrap().is_empty());

    // New data is readable from both groups and every file sits on its group's
    // base (base 1 for `left`, the dataset root for `right`).
    assert_eq!(
        column_values(&reopened, "col_1").await,
        expected_values(5000, 2, 1)
    );
    assert_eq!(
        column_values(&reopened, "col_3").await,
        expected_values(5000, 2, 3)
    );
    let top: Vec<i32> = reopened
        .schema()
        .fields
        .iter()
        .map(|field| field.id)
        .collect();
    assert_eq!(
        definition_members(&reopened),
        vec![vec![top[0], top[1]], vec![top[2], top[3]]]
    );
    let file_base_for = |field_id: i32| -> HashSet<Option<u32>> {
        reopened
            .manifest()
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .filter(|file| file.fields.contains(&field_id))
            .map(|file| file.base_id)
            .collect()
    };
    assert_eq!(file_base_for(top[0]), HashSet::from([Some(1)]));
    assert_eq!(file_base_for(top[2]), HashSet::from([None]));
    let left_object = read_group_object(&reopened, definitions[0].group_id).await;
    assert_eq!(left_object.fragments.len(), 2);
    assert!(
        left_object
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .all(|file| file.base_id == Some(1))
    );
    let right_object = read_group_object(&reopened, definitions[1].group_id).await;
    assert_eq!(right_object.fragments.len(), 2);
    assert!(
        right_object
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .all(|file| file.base_id.is_none())
    );

    // The old version still reads its old definitions, data and both indices.
    let historical = Dataset::open(uri)
        .await
        .unwrap()
        .checkout_version(indexed_version)
        .await
        .unwrap();
    assert_eq!(historical.manifest().column_groups, old_definitions);
    assert_eq!(
        historical.manifest().max_column_group_id,
        Some(old_high_water)
    );
    assert_eq!(historical.load_indices().await.unwrap().len(), 2);
    assert_eq!(column_values(&historical, "col_1").await, old_values);
}

/// Invalid explicit specs are rejected before any data file or manifest is
/// written, leaving the grouped table untouched.
#[tokio::test]
async fn overwrite_validates_explicit_specs_before_writing() {
    let dir = tempfile::tempdir().unwrap();
    let false_base = tempfile::tempdir().unwrap();
    let true_base = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut params = grouped_params();
    params.initial_bases = Some(vec![
        BasePath::new(
            1,
            format!("file://{}", false_base.path().display()),
            Some("false_base".into()),
            false,
        ),
        BasePath::new(
            2,
            format!("file://{}", true_base.path().display()),
            Some("true_base".into()),
            true,
        ),
    ]);
    params.column_group_specs = vec![
        spec(Some("a"), Some("v1"), &["col_0", "col_1"], None),
        spec(Some("b"), Some("v1"), &["col_2", "col_3"], None),
    ];
    let dataset = create_flat(uri, 4, 1, params).await;
    let version = dataset.version_id();
    let definitions = dataset.manifest().column_groups.clone();
    let values = column_values(&dataset, "col_0").await;
    assert!(dataset.manifest().base_paths[&2].is_dataset_root);
    assert!(!dataset.manifest().base_paths[&1].is_dataset_root);
    drop(dataset);

    async fn expect_invalid(uri: &str, params: WriteParams, needle: &str) {
        let error = overwrite_flat_with_params(uri, 4, 1, 5000, params)
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "expected invalid_input containing {needle:?}, got: {error}"
        );
        assert!(
            error.to_string().contains(needle),
            "expected {needle:?} in: {error}"
        );
    }
    async fn expect_unchanged(
        uri: &str,
        version: u64,
        definitions: &[ColumnGroupDefinition],
        values: &[i32],
    ) {
        let reopened = Dataset::open(uri).await.unwrap();
        assert_eq!(reopened.version_id(), version);
        assert_eq!(reopened.manifest().column_groups, definitions);
        assert_eq!(column_values(&reopened, "col_0").await, values);
    }

    // Uncovered top-level column.
    expect_invalid(
        uri,
        overwrite_params(vec![spec(None, None, &["col_0", "col_1"], None)]),
        "uncovered",
    )
    .await;
    expect_unchanged(uri, version, &definitions, &values).await;

    // Column listed twice across groups.
    expect_invalid(
        uri,
        overwrite_params(vec![
            spec(None, None, &["col_0", "col_1", "col_2"], None),
            spec(None, None, &["col_2", "col_3"], None),
        ]),
        "more than one column group",
    )
    .await;
    expect_unchanged(uri, version, &definitions, &values).await;

    // Unknown column.
    expect_invalid(
        uri,
        overwrite_params(vec![spec(
            None,
            None,
            &["col_0", "col_1", "nope", "col_2", "col_3"],
            None,
        )]),
        "not a top-level column",
    )
    .await;
    expect_unchanged(uri, version, &definitions, &values).await;

    // Empty column list.
    expect_invalid(
        uri,
        overwrite_params(vec![spec(None, None, &[], None)]),
        "at least one top-level column",
    )
    .await;
    expect_unchanged(uri, version, &definitions, &values).await;

    // Name without version.
    expect_invalid(
        uri,
        overwrite_params(vec![spec(
            Some("keyed"),
            None,
            &["col_0", "col_1", "col_2", "col_3"],
            None,
        )]),
        "both name and version",
    )
    .await;
    expect_unchanged(uri, version, &definitions, &values).await;

    // Duplicate named key.
    expect_invalid(
        uri,
        overwrite_params(vec![
            spec(Some("dup"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("dup"), Some("v1"), &["col_2", "col_3"], None),
        ]),
        "more than once",
    )
    .await;
    expect_unchanged(uri, version, &definitions, &values).await;

    // Base id 0 is reserved for primary storage.
    expect_invalid(
        uri,
        overwrite_params(vec![
            spec(Some("a"), Some("v1"), &["col_0", "col_1"], Some(0)),
            spec(Some("b"), Some("v1"), &["col_2", "col_3"], None),
        ]),
        "non-zero base id",
    )
    .await;
    expect_unchanged(uri, version, &definitions, &values).await;

    // Unregistered base id.
    expect_invalid(
        uri,
        overwrite_params(vec![
            spec(Some("a"), Some("v1"), &["col_0", "col_1"], Some(9)),
            spec(Some("b"), Some("v1"), &["col_2", "col_3"], None),
        ]),
        "not a registered base_path",
    )
    .await;
    expect_unchanged(uri, version, &definitions, &values).await;

    // A dataset-root-layout (is_dataset_root=true) base cannot hold a group.
    expect_invalid(
        uri,
        overwrite_params(vec![
            spec(Some("a"), Some("v1"), &["col_0", "col_1"], Some(2)),
            spec(Some("b"), Some("v1"), &["col_2", "col_3"], None),
        ]),
        "is_dataset_root=true",
    )
    .await;
    expect_unchanged(uri, version, &definitions, &values).await;

    // An overwrite cannot register new bases.
    let mut with_initial_bases = overwrite_params(vec![
        spec(Some("a"), Some("v1"), &["col_0", "col_1"], None),
        spec(Some("b"), Some("v1"), &["col_2", "col_3"], None),
    ]);
    with_initial_bases.initial_bases = Some(vec![BasePath::new(
        10,
        format!("file://{}", false_base.path().display()),
        Some("new_base".into()),
        false,
    )]);
    expect_invalid(uri, with_initial_bases, "cannot register new bases").await;
    expect_unchanged(uri, version, &definitions, &values).await;

    // Round-robin target bases cannot express per-group placement.
    let mut with_target_bases = overwrite_params(vec![
        spec(Some("a"), Some("v1"), &["col_0", "col_1"], None),
        spec(Some("b"), Some("v1"), &["col_2", "col_3"], None),
    ]);
    with_target_bases.target_bases = Some(vec![1]);
    expect_invalid(uri, with_target_bases, "target_bases").await;
    expect_unchanged(uri, version, &definitions, &values).await;

    // Automatic regrouping is not supported on a grouped overwrite.
    let mut with_regroup = overwrite_params(vec![
        spec(Some("a"), Some("v1"), &["col_0", "col_1"], None),
        spec(Some("b"), Some("v1"), &["col_2", "col_3"], None),
    ]);
    with_regroup.regroup_column_groups = true;
    let error = overwrite_flat_with_params(uri, 4, 1, 5000, with_regroup)
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    assert!(
        error.to_string().contains("automatic regrouping"),
        "{error}"
    );
    expect_unchanged(uri, version, &definitions, &values).await;
}

/// A blob field stays at the dataset root and cannot be named by an overwrite
/// spec; the rejected write leaves the grouped table untouched.
#[tokio::test]
async fn overwrite_rejects_blob_fields_in_specs() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("col_0", DataType::Int32, true),
        complete_blob_v2_field("blob", true),
    ]));
    let ints = Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef;
    let blob = complete_blob_v2_array(
        (0..ROWS).map(|_| Some(b"hello".to_vec())).collect(),
        vec![None; ROWS],
        vec![None; ROWS],
        vec![None; ROWS],
        None,
    );
    let batch = RecordBatch::try_new(schema.clone(), vec![ints, blob]).unwrap();
    let mut params = grouped_params();
    params.data_storage_version = Some(LanceFileVersion::V2_2);
    params.column_groups = ColumnGroupMode::Fixed(1);
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema.clone()),
        uri,
        Some(params),
    )
    .await
    .unwrap();
    let version = dataset.version_id();
    let definitions = dataset.manifest().column_groups.clone();
    let values = column_values(&dataset, "col_0").await;
    drop(dataset);

    let ints = Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef;
    let blob = complete_blob_v2_array(
        (0..ROWS).map(|_| Some(b"hello".to_vec())).collect(),
        vec![None; ROWS],
        vec![None; ROWS],
        vec![None; ROWS],
        None,
    );
    let batch = RecordBatch::try_new(schema.clone(), vec![ints, blob]).unwrap();
    let mut params = overwrite_params(vec![spec(None, None, &["col_0", "blob"], None)]);
    params.data_storage_version = Some(LanceFileVersion::V2_2);
    let error = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(params),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error, Error::InvalidInput { .. }),
        "unexpected error: {error}"
    );
    assert!(error.to_string().contains("blob"), "{error}");

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), version);
    assert_eq!(reopened.manifest().column_groups, definitions);
    assert_eq!(column_values(&reopened, "col_0").await, values);
}

/// Overwriting a single-root-group table with an ungrouped blob keeps a real
/// group file and a separate root blob file instead of leaving the only group
/// empty behind one mixed root file.
#[tokio::test]
async fn overwrite_single_root_group_with_blob_keeps_group_file() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("col_0", DataType::Int32, true),
        complete_blob_v2_field("blob", true),
    ]));
    let make_batch = |offset: i32, payload: &[u8]| {
        let ints = Arc::new(Int32Array::from_iter_values(
            (0..ROWS as i32).map(|row| offset + row),
        )) as ArrayRef;
        let blob = complete_blob_v2_array(
            (0..ROWS).map(|_| Some(payload.to_vec())).collect(),
            vec![None; ROWS],
            vec![None; ROWS],
            vec![None; ROWS],
            None,
        );
        RecordBatch::try_new(schema.clone(), vec![ints, blob]).unwrap()
    };
    let mut params = grouped_params();
    params.data_storage_version = Some(LanceFileVersion::V2_2);
    params.column_groups = ColumnGroupMode::Fixed(1);
    Dataset::write(
        RecordBatchIterator::new([Ok(make_batch(0, b"old"))], schema.clone()),
        uri,
        Some(params),
    )
    .await
    .unwrap();

    let mut params = overwrite_params(vec![spec(None, None, &["col_0"], None)]);
    params.data_storage_version = Some(LanceFileVersion::V2_2);
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(make_batch(100, b"new"))], schema),
        uri,
        Some(params),
    )
    .await
    .unwrap();

    assert_eq!(dataset.manifest().column_groups.len(), 1);
    let blob_id = dataset.schema().field("blob").unwrap().id;
    let col_0_id = dataset.schema().field("col_0").unwrap().id;
    let definition = &dataset.manifest().column_groups[0];
    let group_object = read_group_object(&dataset, definition.group_id).await;
    let group_files: Vec<_> = group_object
        .fragments
        .iter()
        .flat_map(|fragment| fragment.files.iter())
        .collect();
    assert!(
        group_files
            .iter()
            .any(|file| file.fields.contains(&col_0_id)),
        "the single root group must own its data file after overwrite"
    );
    assert!(
        group_files
            .iter()
            .all(|file| !file.fields.contains(&blob_id)),
        "the blob file must stay outside the group"
    );
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .any(|file| file.base_id.is_none() && file.fields.contains(&blob_id)),
        "the blob file stays at the dataset root"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.count_rows(None).await.unwrap(), ROWS);
    assert_eq!(
        column_values(&reopened, "col_0").await,
        (100..100 + ROWS as i32).collect::<Vec<_>>()
    );
}

/// A zero-row overwrite still publishes the explicit definitions and empty
/// (S2) group objects, and drops the old fragments.
#[tokio::test]
async fn overwrite_with_no_rows_publishes_empty_groups() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut params = grouped_params();
    params.column_groups = ColumnGroupMode::Fixed(2);
    let dataset = create_flat(uri, 4, 2, params).await;
    let old_high_water = dataset.manifest().max_column_group_id.unwrap();
    let old_version = dataset.version_id();
    let old_values = column_values(&dataset, "col_0").await;
    assert_eq!(dataset.manifest().fragments.len(), 2);
    drop(dataset);

    let schema = flat_schema(4);
    let empty = RecordBatch::new_empty(schema.clone());
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(empty)], schema),
        uri,
        Some(overwrite_params(vec![
            spec(Some("left"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("right"), Some("v1"), &["col_2", "col_3"], None),
        ])),
    )
    .await
    .unwrap();

    assert!(dataset.manifest().fragments.is_empty());
    assert_eq!(
        group_ids(&dataset),
        vec![old_high_water + 1, old_high_water + 2]
    );
    assert_eq!(dataset.manifest().column_manifests.len(), 2);
    for group_id in group_ids(&dataset) {
        let object = read_group_object(&dataset, group_id).await;
        assert_eq!(object.group_id, group_id);
        assert!(object.fragments.is_empty());
    }
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.count_rows(None).await.unwrap(), 0);
    assert!(reopened.load_indices().await.unwrap().is_empty());

    // The previous version still holds its data.
    let historical = Dataset::open(uri)
        .await
        .unwrap()
        .checkout_version(old_version)
        .await
        .unwrap();
    assert_eq!(historical.manifest().fragments.len(), 2);
    assert_eq!(column_values(&historical, "col_0").await, old_values);
}

/// All-null columns keep their group, base and rows; an overwrite that turns
/// previously populated columns into nulls reads them back as null.
#[tokio::test]
async fn overwrite_with_all_null_columns_keeps_the_groups() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut params = grouped_params();
    params.column_groups = ColumnGroupMode::Fixed(2);
    let dataset = create_flat(uri, 4, 1, params).await;
    let old_high_water = dataset.manifest().max_column_group_id.unwrap();
    drop(dataset);

    let schema = flat_schema(4);
    let nulls = Arc::new(Int32Array::from(vec![None; ROWS])) as ArrayRef;
    let values = Arc::new(Int32Array::from_iter_values(
        (0..ROWS as i32).map(|row| 700 + row),
    )) as ArrayRef;
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![nulls.clone(), nulls, values.clone(), values],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(overwrite_params(vec![
            spec(None, None, &["col_0", "col_1"], None),
            spec(None, None, &["col_2", "col_3"], None),
        ])),
    )
    .await
    .unwrap();
    assert_eq!(
        group_ids(&dataset),
        vec![old_high_water + 1, old_high_water + 2]
    );
    assert_eq!(dataset.manifest().fragments.len(), 1);
    assert_eq!(dataset.manifest().fragments[0].files.len(), 2);

    let reopened = Dataset::open(uri).await.unwrap();
    let batch = reopened
        .scan()
        .project(&["col_0", "col_1", "col_2", "col_3"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), ROWS);
    for column in 0..2 {
        assert_eq!(
            batch
                .column(column)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .null_count(),
            ROWS
        );
    }
    assert_eq!(
        column_values(&reopened, "col_2").await,
        (0..ROWS as i32).map(|row| 700 + row).collect::<Vec<_>>()
    );
}

/// Nested columns follow their top-level parent through an overwrite: group
/// membership stays at the top level and the struct data survives in its group.
#[tokio::test]
async fn overwrite_keeps_nested_columns_in_their_parents_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let nested_fields = Fields::from(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
    ]);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("s", DataType::Struct(nested_fields.clone()), true),
    ]));
    let make_batch = |offset: i32| {
        let id = Arc::new(Int32Array::from_iter_values(
            (0..ROWS as i32).map(|row| offset + row),
        )) as ArrayRef;
        let a = Arc::new(Int32Array::from_iter_values(
            (0..ROWS as i32).map(|row| offset + row * 2),
        )) as ArrayRef;
        let b = Arc::new(Int32Array::from_iter_values(
            (0..ROWS as i32).map(|row| offset + row * 3),
        )) as ArrayRef;
        let s = Arc::new(StructArray::new(nested_fields.clone(), vec![a, b], None)) as ArrayRef;
        RecordBatch::try_new(schema.clone(), vec![id, s]).unwrap()
    };
    let mut params = grouped_params();
    params.column_group_specs = vec![
        spec(Some("ids"), Some("v1"), &["id"], None),
        spec(Some("structs"), Some("v1"), &["s"], None),
    ];
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(make_batch(0))], schema.clone()),
        uri,
        Some(params),
    )
    .await
    .unwrap();
    let old_high_water = dataset.manifest().max_column_group_id.unwrap();
    drop(dataset);

    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(make_batch(100))], schema.clone()),
        uri,
        Some(overwrite_params(vec![
            spec(Some("ids"), Some("v2"), &["id"], None),
            spec(Some("structs"), Some("v2"), &["s"], None),
        ])),
    )
    .await
    .unwrap();
    let top = dataset.schema().fields.clone();
    assert_eq!(top.len(), 2);
    assert_eq!(top[1].children.len(), 2);
    assert_eq!(
        definition_members(&dataset),
        vec![vec![top[0].id], vec![top[1].id]]
    );
    assert_eq!(
        group_ids(&dataset),
        vec![old_high_water + 1, old_high_water + 2]
    );
    let object = read_group_object(&dataset, old_high_water + 2).await;
    assert_eq!(object.field_ids, vec![top[1].id]);
    assert_eq!(object.fragments.len(), 1);

    let reopened = Dataset::open(uri).await.unwrap();
    let batch = reopened
        .scan()
        .project(&["id", "s"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values(),
        &(0..ROWS as i32).map(|row| 100 + row).collect::<Vec<_>>()[..]
    );
    let s = batch
        .column(1)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(
        s.column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values(),
        &(0..ROWS as i32)
            .map(|row| 100 + row * 3)
            .collect::<Vec<_>>()[..]
    );
}

/// An overwrite on a sharded grouped table keeps sharding enabled and rewrites
/// the root directory and group objects from the new definitions.
#[tokio::test]
async fn overwrite_roundtrips_on_a_sharded_grouped_table() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut params = grouped_params();
    params.column_groups = ColumnGroupMode::Fixed(2);
    let mut dataset = create_flat(uri, 4, 2, params).await;
    let old_high_water = dataset.manifest().max_column_group_id.unwrap();
    dataset
        .update_config([("lance.column_groups.shard_schema", "true")])
        .await
        .unwrap();
    drop(dataset);

    let dataset = overwrite_flat_with_params(
        uri,
        4,
        2,
        7000,
        overwrite_params(vec![
            spec(Some("left"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("right"), Some("v1"), &["col_2", "col_3"], None),
        ]),
    )
    .await
    .unwrap();
    assert_eq!(
        group_ids(&dataset),
        vec![old_high_water + 1, old_high_water + 2]
    );
    // The sharding config survived the reset.
    assert_eq!(
        dataset
            .manifest()
            .config
            .get("lance.column_groups.shard_schema"),
        Some(&"true".to_string())
    );

    let reopened = Dataset::open(uri).await.unwrap();
    let manifest = reopened.manifest();
    assert_eq!(manifest.column_groups.len(), 2);
    assert_eq!(manifest.column_manifests.len(), 2);
    assert_eq!(
        manifest.schema_directory.len(),
        reopened.schema().fields.len(),
        "the sharded root carries one directory entry per top-level field"
    );
    let expected_fields: HashSet<i32> = manifest
        .column_groups
        .iter()
        .flat_map(|definition| definition.field_ids.iter().copied())
        .collect();
    let schema_fields: HashSet<i32> = manifest
        .schema
        .fields
        .iter()
        .map(|field| field.id)
        .collect();
    assert_eq!(expected_fields, schema_fields);
    for group_id in group_ids(&reopened) {
        let object = read_group_object(&reopened, group_id).await;
        assert_eq!(object.fragments.len(), 2);
    }
    assert_eq!(
        column_values(&reopened, "col_1").await,
        expected_values(7000, 2, 1)
    );
    assert_eq!(
        column_values(&reopened, "col_3").await,
        expected_values(7000, 2, 3)
    );
}

/// A stable-row-id table keeps the feature through a grouped overwrite and
/// gives the rebuilt rows fresh row ids from the retained counter.
#[tokio::test]
async fn overwrite_with_stable_row_ids_continues_row_ids() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut params = grouped_params();
    params.column_groups = ColumnGroupMode::Fixed(2);
    params.enable_stable_row_ids = true;
    let dataset = create_flat(uri, 4, 1, params).await;
    assert!(dataset.manifest().uses_stable_row_ids());
    let old_high_water = dataset.manifest().max_column_group_id.unwrap();
    let old_version = dataset.version_id();
    assert_eq!(dataset.manifest().next_row_id, ROWS as u64);
    drop(dataset);

    let dataset = overwrite_flat_with_params(
        uri,
        4,
        1,
        9000,
        overwrite_params(vec![
            spec(None, None, &["col_0", "col_1"], None),
            spec(None, None, &["col_2", "col_3"], None),
        ]),
    )
    .await
    .unwrap();
    assert!(dataset.manifest().uses_stable_row_ids());
    assert_eq!(dataset.manifest().next_row_id, 2 * ROWS as u64);
    assert_eq!(
        group_ids(&dataset),
        vec![old_high_water + 1, old_high_water + 2]
    );

    let reopened = Dataset::open(uri).await.unwrap();
    let batch = reopened
        .scan()
        .project(&["col_0"])
        .unwrap()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let row_ids: Vec<u64> = batch[ROW_ID]
        .as_any()
        .downcast_ref::<arrow_array::UInt64Array>()
        .unwrap()
        .values()
        .to_vec();
    assert_eq!(
        row_ids,
        (ROWS as u64..2 * ROWS as u64).collect::<Vec<_>>(),
        "rebuilt rows continue past the old row-id counter"
    );
    assert_eq!(
        column_values(&reopened, "col_0").await,
        expected_values(9000, 1, 0)
    );

    // The old version keeps its own row ids.
    let historical = Dataset::open(uri)
        .await
        .unwrap()
        .checkout_version(old_version)
        .await
        .unwrap();
    assert_eq!(historical.manifest().next_row_id, ROWS as u64);

    // The table still accepts writes after the overwrite.
    let mut dataset = Dataset::open(uri).await.unwrap();
    let schema = flat_schema(4);
    let batch = flat_batches(&schema, 4, 1, 12000)
        .into_iter()
        .next()
        .unwrap();
    dataset
        .append(RecordBatchIterator::new([Ok(batch)], schema), None)
        .await
        .unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2 * ROWS);
    assert_eq!(dataset.manifest().next_row_id, 3 * ROWS as u64);
}

/// A plain (L0) overwrite keeps the upstream path: `ColumnGroupMode` is not
/// consulted, no groups are created, and the data is replaced.
#[tokio::test]
async fn l0_overwrite_keeps_the_upstream_path() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = create_flat(uri, 4, 2, grouped_params()).await;
    assert!(!dataset.manifest().has_column_groups());
    let old_values = column_values(&dataset, "col_1").await;
    drop(dataset);

    // A column-group mode on a plain overwrite is ignored: the table stays L0.
    let mut params = overwrite_params(Vec::new());
    params.column_groups = ColumnGroupMode::Fixed(2);
    let dataset = overwrite_flat_with_params(uri, 4, 2, 4000, params)
        .await
        .unwrap();
    assert!(!dataset.manifest().has_column_groups());
    assert!(dataset.manifest().column_groups.is_empty());
    assert!(dataset.manifest().column_manifests.is_empty());
    assert!(dataset.manifest().max_column_group_id.is_none());
    assert!(
        !dataset
            .manifest()
            .config
            .contains_key("lance.column_groups.pack_size")
    );
    assert!(!dataset.manifest().fragments.is_empty());
    assert_eq!(
        column_values(&dataset, "col_1").await,
        expected_values(4000, 2, 1)
    );

    // The old version still reads the previous data.
    let historical = Dataset::open(uri)
        .await
        .unwrap()
        .checkout_version(1)
        .await
        .unwrap();
    assert_eq!(column_values(&historical, "col_1").await, old_values);
}

/// A plain (L0) overwrite keeps the upstream path and ignores the legacy
/// `regroup_column_groups` flag: automatic regrouping is gone, so the table
/// stays plain (a B-layout table rejects the flag or requires explicit specs).
#[tokio::test]
async fn l0_overwrite_with_regroup_flag_stays_plain_without_a_width() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = create_flat(uri, 4, 1, grouped_params()).await;
    assert!(!dataset.manifest().has_column_groups());
    drop(dataset);

    let mut params = overwrite_params(Vec::new());
    params.regroup_column_groups = true;
    let dataset = overwrite_flat_with_params(uri, 4, 1, 4000, params)
        .await
        .unwrap();
    assert!(
        !dataset.manifest().has_column_groups(),
        "a plain overwrite with the legacy flag and no width stays a plain table"
    );
    assert!(dataset.manifest().column_groups.is_empty());
    assert!(dataset.manifest().max_column_group_id.is_none());
    assert_eq!(
        column_values(&dataset, "col_2").await,
        expected_values(4000, 1, 2)
    );
}

/// `add_columns` after a grouped overwrite routes new columns into new groups
/// from the high-water mark the overwrite advanced.
#[tokio::test]
async fn overwrite_advances_the_high_water_for_later_add_columns() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut params = grouped_params();
    params.column_groups = ColumnGroupMode::Fixed(2);
    let dataset = create_flat(uri, 4, 1, params).await;
    let old_high_water = dataset.manifest().max_column_group_id.unwrap();
    let expected = column_values(&dataset, "col_0").await;
    drop(dataset);

    let mut dataset = overwrite_flat(
        uri,
        4,
        vec![
            spec(None, None, &["col_0", "col_1"], None),
            spec(None, None, &["col_2", "col_3"], None),
        ],
    )
    .await
    .unwrap();
    let after_overwrite = dataset.manifest().max_column_group_id.unwrap();
    assert_eq!(after_overwrite, old_high_water + 2);
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("extra".into(), "col_0".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    let extra = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.field_ids.len() == 1 && definition.group_id > after_overwrite)
        .expect("plain add opens a new anonymous group");
    assert_eq!(extra.group_id, after_overwrite + 1);
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(after_overwrite + 1)
    );
    assert_eq!(column_values(&dataset, "extra").await, expected);
}

/// Commit a flag-only empty B layout on top of the current manifest.
///
/// M7 removed every implicit L0→B conversion, so a test that needs "this
/// lineage was grouped before" commits the sticky state directly: the paired
/// layout flag plus a group-id high-water mark, with no definitions or
/// references. This is a test fixture for the overwrite/restore paths, not a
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
