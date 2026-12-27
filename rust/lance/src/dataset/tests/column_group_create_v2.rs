// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Create-time column-group layout (scheme B, V2 composite create).
//!
//! A grouped create commits one atomic V2 composite: `AddBase` mints the
//! initial bases, `AddField` mints the schema, `AddColumnGroup` mints the
//! initial definitions, and `AddFragment`/`AddDataFile` attach the per-group
//! files the writer placed directly. These tests pin the Auto/Fixed/explicit
//! layouts, base placement, empty and null data, nested columns, the L0
//! (`Disabled`) fallback, spec validation, and the group-id high-water mark.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StructArray};
use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
use lance_core::Error;
use lance_table::format::{BasePath, ColumnManifest};
use lance_table::io::column_manifest::read_column_manifest_checked;

use crate::Dataset;
use crate::dataset::blob::test_util::{complete_blob_v2_array, complete_blob_v2_field};
use crate::dataset::{
    ColumnGroupMode, CreateColumnGroupSpec, NewColumnTransform, WriteMode, WriteParams,
};
use lance_file::version::LanceFileVersion;

const ROWS: usize = 8;

fn flat_schema(columns: usize) -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(
        (0..columns)
            .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
            .collect::<Vec<_>>(),
    ))
}

/// `fragments` record batches over `columns` flat Int32 columns.
fn flat_batches(schema: &Arc<ArrowSchema>, columns: usize, fragments: usize) -> Vec<RecordBatch> {
    (0..fragments)
        .map(|fragment| {
            let arrays = (0..columns)
                .map(|column| {
                    Arc::new(Int32Array::from_iter_values(
                        (0..ROWS).map(|row| (fragment * 100 + column * 10 + row) as i32),
                    )) as ArrayRef
                })
                .collect::<Vec<_>>();
            RecordBatch::try_new(schema.clone(), arrays).unwrap()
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

async fn create_flat(uri: &str, columns: usize, fragments: usize, params: WriteParams) -> Dataset {
    let schema = flat_schema(columns);
    let batches = flat_batches(&schema, columns, fragments);
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(params),
    )
    .await
    .unwrap()
}

fn grouped_params() -> WriteParams {
    WriteParams {
        max_rows_per_file: ROWS,
        skip_auto_cleanup: true,
        ..Default::default()
    }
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

fn has_lance_file(root: &std::path::Path) -> bool {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "lance") {
                return true;
            }
        }
    }
    false
}

/// `Fixed(N)` splits the top-level columns into N-wide anonymous root groups at
/// create time: one file per group, one version, ids from the allocator.
#[tokio::test]
async fn fixed_create_writes_groups_and_files_atomically() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(4),
        ..grouped_params()
    };
    let dataset = create_flat(uri, 10, 3, params).await;

    // 10 columns / width 4 -> groups of 4, 4 and 2.
    let members = definition_members(&dataset);
    assert_eq!(
        members.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![4, 4, 2]
    );
    let definitions = &dataset.manifest().column_groups;
    assert_eq!(
        definitions
            .iter()
            .map(|definition| definition.group_id)
            .collect::<Vec<_>>(),
        vec![0, 1, 2],
        "create mints group ids from the allocator, not from min(field_ids)"
    );
    assert_eq!(dataset.manifest().max_column_group_id, Some(2));
    for definition in definitions {
        assert!(definition.name.is_empty() && definition.version.is_empty());
        assert_eq!(definition.base_id, None);
    }

    // The create commit is the only version: no tail regroup ran.
    assert_eq!(dataset.versions().await.unwrap().len(), 1);
    assert_eq!(
        dataset
            .manifest()
            .config
            .get("lance.column_groups.pack_size"),
        Some(&"4".to_string()),
        "the create persists the routing pack size"
    );
    for fragment in dataset.manifest().fragments.iter() {
        assert_eq!(fragment.files.len(), 3, "one file per group");
        let mut covered: Vec<Vec<i32>> = fragment
            .files
            .iter()
            .map(|file| {
                let mut fields = file.fields.to_vec();
                fields.sort_unstable();
                fields
            })
            .collect();
        covered.sort();
        let mut expected = members.clone();
        expected.sort();
        assert_eq!(covered, expected);
        assert!(fragment.files.iter().all(|file| file.base_id.is_none()));
    }

    for (group_id, fields) in members.iter().enumerate() {
        let object = read_group_object(&dataset, group_id as u32).await;
        assert_eq!(&object.field_ids, fields);
        assert_eq!(object.fragments.len(), 3);
    }

    let reopened = Dataset::open(uri).await.unwrap();
    for column in 0..10 {
        assert_eq!(
            column_values(&reopened, &format!("col_{column}")).await,
            column_values(&dataset, &format!("col_{column}")).await
        );
    }
    let listed = reopened.list_column_groups().unwrap();
    assert_eq!(listed.len(), 3);
    assert_eq!(
        listed
            .iter()
            .map(|group| group.group_id)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
}

/// `Auto` derives the default pack size from the schema and persists it.
#[tokio::test]
async fn auto_create_uses_the_default_pack_size() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let params = WriteParams {
        column_groups: ColumnGroupMode::Auto,
        ..grouped_params()
    };
    let dataset = create_flat(uri, 100, 2, params).await;

    // 100 flat columns: the default pack size is 8 (100/16 rounded to the
    // nearest power of two), giving 13 groups (12 * 8 + 4).
    let members = definition_members(&dataset);
    assert_eq!(members.len(), 13);
    assert!(
        members
            .iter()
            .all(|group| group.len() == 8 || group.len() == 4)
    );
    assert_eq!(
        dataset
            .manifest()
            .config
            .get("lance.column_groups.pack_size"),
        Some(&"8".to_string())
    );
    assert_eq!(dataset.manifest().max_column_group_id, Some(12));
    for fragment in dataset.manifest().fragments.iter() {
        assert_eq!(fragment.files.len(), 13);
    }
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        column_values(&reopened, "col_99").await,
        column_values(&dataset, "col_99").await
    );
}

/// Explicit specs decide named and anonymous groups, in the order given.
#[tokio::test]
async fn explicit_specs_create_named_and_anonymous_groups() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut params = grouped_params();
    params.column_group_specs = vec![
        spec(Some("labels"), Some("v1"), &["col_0", "col_1"], None),
        spec(None, None, &["col_2", "col_3"], None),
        spec(Some("extra"), Some("v2"), &["col_4", "col_5"], None),
    ];
    // Explicit specs alone keep no routing pack size.
    params.column_groups = ColumnGroupMode::Disabled;
    let dataset = create_flat(uri, 6, 2, params).await;

    let definitions = &dataset.manifest().column_groups;
    assert_eq!(definitions.len(), 3);
    assert_eq!(
        definitions
            .iter()
            .map(|definition| (
                definition.group_id,
                definition.name.as_str(),
                definition.version.as_str(),
                definition.base_id
            ))
            .collect::<Vec<_>>(),
        vec![
            (0, "labels", "v1", None),
            (1, "", "", None),
            (2, "extra", "v2", None),
        ]
    );
    assert!(
        !dataset
            .manifest()
            .config
            .contains_key("lance.column_groups.pack_size"),
        "an explicit-spec-only create persists no routing pack size"
    );
    assert_eq!(dataset.manifest().max_column_group_id, Some(2));
    for fragment in dataset.manifest().fragments.iter() {
        assert_eq!(fragment.files.len(), 3, "one file per explicit group");
    }

    let listed = dataset.list_column_groups().unwrap();
    assert_eq!(listed.len(), 3);
    assert_eq!(
        listed
            .iter()
            .map(|group| (
                group.name.clone(),
                group.version.clone(),
                group.field_ids.len()
            ))
            .collect::<Vec<_>>(),
        vec![
            (Some("labels".to_string()), Some("v1".to_string()), 2),
            (None, None, 2),
            (Some("extra".to_string()), Some("v2".to_string()), 2),
        ]
    );

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        column_values(&reopened, "col_5").await,
        column_values(&dataset, "col_5").await
    );
}

/// Explicit specs can place groups on data-only (`is_dataset_root=false`)
/// bases from `initial_bases`. `AddBase` mints ids in list order (the first
/// base is 1), so caller ids are remapped: caller 7 and 8 become minted 1 and 2.
#[tokio::test]
async fn explicit_specs_place_groups_on_initial_bases() {
    let dir = tempfile::tempdir().unwrap();
    let base_a = tempfile::tempdir().unwrap();
    let base_b = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base_a_uri = format!("file://{}", base_a.path().display());
    let base_b_uri = format!("file://{}", base_b.path().display());

    let mut params = grouped_params();
    params.initial_bases = Some(vec![
        BasePath::new(7, base_a_uri, Some("a".into()), false),
        BasePath::new(8, base_b_uri, Some("b".into()), false),
    ]);
    params.column_group_specs = vec![
        spec(Some("on_a"), Some("v1"), &["col_0", "col_1"], Some(7)),
        spec(Some("on_b"), Some("v1"), &["col_2", "col_3"], Some(8)),
    ];
    let dataset = create_flat(uri, 4, 2, params).await;

    // Bases are minted 1 and 2 in `initial_bases` order; caller ids are gone.
    let mut base_ids: Vec<u32> = dataset.manifest().base_paths.keys().copied().collect();
    base_ids.sort_unstable();
    assert_eq!(base_ids, vec![1, 2]);
    assert_eq!(
        dataset.manifest().base_paths[&1].path,
        format!("file://{}", base_a.path().display())
    );
    let definitions = &dataset.manifest().column_groups;
    assert_eq!(definitions.len(), 2);
    assert_eq!(definitions[0].base_id, Some(1));
    assert_eq!(definitions[1].base_id, Some(2));
    assert_eq!(dataset.manifest().max_column_group_id, Some(1));

    // Each group's files live on its own base, never at the dataset root.
    let mut on_base: HashMap<u32, usize> = HashMap::new();
    for fragment in dataset.manifest().fragments.iter() {
        for file in &fragment.files {
            let base = file
                .base_id
                .expect("a false-base group writes its file on that base");
            *on_base.entry(base).or_default() += 1;
        }
    }
    assert_eq!(on_base.get(&1), Some(&2));
    assert_eq!(on_base.get(&2), Some(&2));
    assert!(
        !has_lance_file(&dir.path().join("data")),
        "no group data at root"
    );
    assert!(
        has_lance_file(base_a.path()),
        "group data written to base 1"
    );
    assert!(
        has_lance_file(base_b.path()),
        "group data written to base 2"
    );

    for group_id in 0..2 {
        let object = read_group_object(&dataset, group_id).await;
        assert_eq!(object.fragments.len(), 2);
        assert!(
            object
                .fragments
                .iter()
                .flat_map(|fragment| fragment.files.iter())
                .all(|file| file.base_id
                    == dataset.manifest().column_groups[group_id as usize].base_id)
        );
    }

    let reopened = Dataset::open(uri).await.unwrap();
    for column in 0..4 {
        assert_eq!(
            column_values(&reopened, &format!("col_{column}")).await,
            column_values(&dataset, &format!("col_{column}")).await
        );
    }
}

/// `initial_bases` on a root-only grouped create register the bases (minted at
/// 1..n) without moving any files onto them.
#[tokio::test]
async fn initial_bases_register_without_being_used() {
    let dir = tempfile::tempdir().unwrap();
    let base = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut params = grouped_params();
    params.column_groups = ColumnGroupMode::Fixed(2);
    params.initial_bases = Some(vec![BasePath::new(
        7,
        format!("file://{}", base.path().display()),
        Some("unused".into()),
        false,
    )]);
    let dataset = create_flat(uri, 4, 2, params).await;

    assert_eq!(
        dataset
            .manifest()
            .base_paths
            .keys()
            .copied()
            .collect::<Vec<_>>(),
        vec![1]
    );
    assert!(
        dataset
            .manifest()
            .column_groups
            .iter()
            .all(|definition| definition.base_id.is_none())
    );
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .all(|file| file.base_id.is_none())
    );
    assert!(!has_lance_file(base.path()));
}

/// A zero-row create still mints the definitions and empty (S2) group objects.
#[tokio::test]
async fn empty_table_create_builds_empty_groups() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = flat_schema(4);
    let empty = RecordBatch::new_empty(schema.clone());
    let params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(2),
        ..grouped_params()
    };
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(empty)], schema),
        uri,
        Some(params),
    )
    .await
    .unwrap();

    let members = definition_members(&dataset);
    assert_eq!(members.len(), 2);
    assert_eq!(
        dataset
            .manifest()
            .column_groups
            .iter()
            .map(|definition| definition.group_id)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(dataset.manifest().max_column_group_id, Some(1));
    assert!(dataset.manifest().fragments.is_empty());
    assert_eq!(dataset.manifest().column_manifests.len(), 2);
    for group_id in 0..2 {
        let object = read_group_object(&dataset, group_id as u32).await;
        assert_eq!(&object.field_ids, &members[group_id as usize]);
        assert!(object.fragments.is_empty());
    }
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.count_rows(None).await.unwrap(), 0);
    assert_eq!(reopened.list_column_groups().unwrap().len(), 2);
}

/// A group whose data is all null still exists, keeps its rows and reopens.
#[tokio::test]
async fn all_null_columns_stay_in_their_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("maybe_a", DataType::Int32, true),
        ArrowField::new("maybe_b", DataType::Int32, true),
        ArrowField::new("value", DataType::Int32, true),
    ]));
    let id = Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef;
    let nulls = Arc::new(Int32Array::from(vec![None; ROWS])) as ArrayRef;
    let value = Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef;
    let batch =
        RecordBatch::try_new(schema.clone(), vec![id, nulls.clone(), nulls, value]).unwrap();
    let params = WriteParams {
        column_group_specs: vec![
            spec(None, None, &["id", "maybe_a", "maybe_b"], None),
            spec(Some("value_group"), Some("v1"), &["value"], None),
        ],
        ..grouped_params()
    };
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(params),
    )
    .await
    .unwrap();

    let members = definition_members(&dataset);
    assert_eq!(members.len(), 2);
    assert_eq!(members[0].len(), 3);
    assert_eq!(members[1].len(), 1);
    let object = read_group_object(&dataset, 0).await;
    assert_eq!(object.field_ids, members[0]);
    assert_eq!(object.fragments.len(), 1);
    assert_eq!(dataset.manifest().fragments[0].files.len(), 2);

    let reopened = Dataset::open(uri).await.unwrap();
    let batch = reopened
        .scan()
        .project(&["id", "maybe_a", "value"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), ROWS);
    let maybe = batch
        .column(1)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert!(maybe.null_count() == ROWS);
    assert_eq!(
        batch
            .column(2)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values(),
        &(0..ROWS as i32).collect::<Vec<_>>()[..]
    );
}

/// Nested columns follow their top-level parent: the struct's children are
/// stored in its group and listed in the group object's field definitions.
#[tokio::test]
async fn nested_columns_follow_their_top_level_parent() {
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
    let id = Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef;
    let a = Arc::new(Int32Array::from_iter_values(
        (0..ROWS as i32).map(|row| row * 2),
    )) as ArrayRef;
    let b = Arc::new(Int32Array::from_iter_values(
        (0..ROWS as i32).map(|row| row * 3),
    )) as ArrayRef;
    let s = Arc::new(StructArray::new(nested_fields, vec![a, b], None)) as ArrayRef;
    let batch = RecordBatch::try_new(schema.clone(), vec![id, s]).unwrap();
    let params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(1),
        ..grouped_params()
    };
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(params),
    )
    .await
    .unwrap();

    let top = dataset.schema().fields.clone();
    assert_eq!(top.len(), 2);
    assert!(top[1].children.len() == 2);
    let members = definition_members(&dataset);
    assert_eq!(members.len(), 2);
    assert_eq!(members[0], vec![top[0].id]);
    assert_eq!(members[1], vec![top[1].id], "the struct's top-level id");
    let object = read_group_object(&dataset, 1).await;
    assert_eq!(object.field_ids, vec![top[1].id]);
    assert_eq!(object.fragments.len(), 1);
    assert_eq!(dataset.manifest().fragments[0].files.len(), 2);

    let reopened = Dataset::open(uri).await.unwrap();
    let batch = reopened
        .scan()
        .project(&["id", "s"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), ROWS);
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
        &(0..ROWS as i32).map(|row| row * 3).collect::<Vec<_>>()[..]
    );
}

/// A single nested leaf projection must read real values on both eager and
/// projection-scoped/lazy entries of a grouped table. The projected assembly
/// resolves the leaf id against the group's top-level member id.
#[tokio::test]
async fn nested_leaf_projection_on_grouped_table() {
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
    let id = Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef;
    let a = Arc::new(Int32Array::from_iter_values(
        (0..ROWS as i32).map(|row| row * 2),
    )) as ArrayRef;
    let b = Arc::new(Int32Array::from_iter_values(
        (0..ROWS as i32).map(|row| row * 3),
    )) as ArrayRef;
    let s = Arc::new(StructArray::new(nested_fields, vec![a, b], None)) as ArrayRef;
    let batch = RecordBatch::try_new(schema.clone(), vec![id, s]).unwrap();
    let params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(1),
        ..grouped_params()
    };
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(params),
    )
    .await
    .unwrap();
    let expected: Vec<i32> = (0..ROWS as i32).map(|row| row * 2).collect();

    // Eager expression projection.
    let reopened = Dataset::open(uri).await.unwrap();
    let leaf = reopened
        .scan()
        .project(&["s.a"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        leaf.column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values(),
        &expected[..]
    );

    // Eager partial-schema projection of the struct child.
    let projection = reopened.schema().project(&["s.a"]).unwrap();
    let nested = reopened
        .scan()
        .project_with_schema(&projection)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let structs = nested
        .column(0)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(
        structs
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values(),
        &expected[..]
    );

    // Projection-scoped open: only the groups serving `s.a` are loaded.
    let projected = crate::dataset::ProjectedDataset::open(uri, &["s.a"])
        .await
        .unwrap();
    let via_projected = projected
        .scan(&["s.a"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let values = via_projected
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(
        values.values(),
        &expected[..],
        "ProjectedDataset returned nulls for s.a"
    );
    assert_eq!(values.null_count(), 0);

    // Lazy open: group objects are loaded per scan projection.
    let lazy = crate::dataset::LazyDataset::open(uri).await.unwrap();
    let via_lazy = lazy
        .scan(&["s.a"])
        .await
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let values = via_lazy
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(
        values.values(),
        &expected[..],
        "LazyDataset returned nulls for s.a"
    );
    assert_eq!(values.null_count(), 0);

    // A grouped table's projected assembly must also expose the nested leaf
    // without a registered schema to resolve ids against: the owner mapping
    // in `assemble_projected_manifest` handles the unsharded root, and the
    // eager reads above pin the data itself.
    let _ = dataset;
}

/// Blob columns stay ungrouped at the root; specs cannot name them.
#[tokio::test]
async fn blob_columns_stay_at_the_root_and_are_rejected_in_specs() {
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
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        column_groups: ColumnGroupMode::Fixed(1),
        ..grouped_params()
    };
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(params),
    )
    .await
    .unwrap();

    let members = definition_members(&dataset);
    let blob_id = dataset.schema().field("blob").unwrap().id;
    let col_0_id = dataset.schema().field("col_0").unwrap().id;
    assert!(
        members.iter().any(|group| group == &vec![col_0_id]),
        "the non-blob column owns its planned group: {:?}",
        dataset.manifest().column_groups
    );
    // The create plan leaves blob fields out of every group. The single root
    // group must still get its own group file: the all-column shortcut would
    // leave the only group empty because the publish split keeps blob files at
    // the root.
    assert!(
        dataset
            .manifest()
            .column_groups
            .iter()
            .all(|definition| definition.base_id.is_none()),
        "blob must keep every group at the dataset root: {:?}",
        dataset.manifest().column_groups
    );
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
        "the single root group must own the group's data file"
    );
    assert!(
        group_files
            .iter()
            .all(|file| !file.fields.contains(&blob_id)),
        "a blob must never be moved into a group file"
    );
    let root_files: Vec<_> = dataset
        .manifest()
        .fragments
        .iter()
        .flat_map(|fragment| fragment.files.iter())
        .collect();
    assert!(
        root_files
            .iter()
            .any(|file| file.base_id.is_none() && file.fields.contains(&blob_id)),
        "the blob file stays at the dataset root"
    );
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .any(|file| { file.base_id.is_none() && file.fields.contains(&blob_id) })
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.count_rows(None).await.unwrap(),
        ROWS,
        "a grouped table with a root blob reads back"
    );
    assert_eq!(
        column_values(&reopened, "col_0").await,
        (0..ROWS as i32).collect::<Vec<_>>()
    );

    // Naming a blob column in a spec is rejected before any write.
    let reject_dir = tempfile::tempdir().unwrap();
    let reject_uri = reject_dir.path().to_str().unwrap();
    let schema2 = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("col_0", DataType::Int32, true),
        complete_blob_v2_field("blob", true),
    ]));
    let ints2 = Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef;
    let blob2 = complete_blob_v2_array(
        (0..ROWS).map(|_| Some(b"hello".to_vec())).collect(),
        vec![None; ROWS],
        vec![None; ROWS],
        vec![None; ROWS],
        None,
    );
    let batch2 = RecordBatch::try_new(schema2.clone(), vec![ints2, blob2]).unwrap();
    let error = Dataset::write(
        RecordBatchIterator::new([Ok(batch2)], schema2),
        reject_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            column_group_specs: vec![spec(None, None, &["col_0", "blob"], None)],
            ..grouped_params()
        }),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error, Error::InvalidInput { .. }),
        "unexpected error: {error}"
    );
    assert!(error.to_string().contains("blob"), "{error}");
}

/// The L0 fallback: `Disabled` with no specs creates an un-grouped table (no
/// definitions, no layout flag, no pack-size config, no group files).
#[tokio::test]
async fn disabled_create_stays_l0() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = create_flat(uri, 6, 2, grouped_params()).await;

    assert!(!dataset.manifest().has_column_groups());
    assert!(dataset.manifest().column_groups.is_empty());
    assert!(dataset.manifest().column_manifests.is_empty());
    assert_eq!(dataset.manifest().max_column_group_id, None);
    assert!(dataset.manifest().base_paths.is_empty());
    assert!(
        !dataset
            .manifest()
            .config
            .contains_key("lance.column_groups.pack_size")
    );
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .all(|fragment| fragment.files.len() == 1)
    );

    // A plain add on the L0 table keeps the legacy path and creates no groups.
    let mut dataset = dataset;
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("extra".into(), "col_0".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    assert!(!dataset.manifest().has_column_groups());
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        column_values(&reopened, "extra").await,
        column_values(&dataset, "extra").await
    );
}

/// Spec validation rejects every layout that is not a full, disjoint cover of
/// the groupable top-level columns, and every bad base.
#[tokio::test]
async fn invalid_create_specs_are_rejected() {
    async fn expect_reject(uri: &str, params: WriteParams, needle: &str) {
        let schema = flat_schema(4);
        let batches = flat_batches(&schema, 4, 1);
        let error = Dataset::write(
            RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
            uri,
            Some(params),
        )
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
    fn with_specs(specs: Vec<CreateColumnGroupSpec>) -> WriteParams {
        let mut params = grouped_params();
        params.column_group_specs = specs;
        params
    }

    let dir = tempfile::tempdir().unwrap();
    let base = tempfile::tempdir().unwrap();
    let base_uri = format!("file://{}", base.path().display());
    let dir_uri = format!("file://{}", dir.path().display());
    let mut counter = 0;
    let mut next_uri = || {
        counter += 1;
        let path = dir.path().join(format!("case_{counter}"));
        path.to_str().unwrap().to_string()
    };

    // Uncovered top-level column (omitted).
    expect_reject(
        &next_uri(),
        with_specs(vec![spec(None, None, &["col_0", "col_1"], None)]),
        "uncovered",
    )
    .await;
    // Column listed twice (cross-group).
    expect_reject(
        &next_uri(),
        with_specs(vec![
            spec(None, None, &["col_0", "col_1", "col_2"], None),
            spec(None, None, &["col_2", "col_3"], None),
        ]),
        "more than one column group",
    )
    .await;
    // Column listed twice in one spec.
    expect_reject(
        &next_uri(),
        with_specs(vec![spec(
            None,
            None,
            &["col_0", "col_0", "col_1", "col_2", "col_3"],
            None,
        )]),
        "more than one column group",
    )
    .await;
    // Unknown column.
    expect_reject(
        &next_uri(),
        with_specs(vec![spec(
            None,
            None,
            &["col_0", "col_1", "nope", "col_2", "col_3"],
            None,
        )]),
        "not a top-level column",
    )
    .await;
    // Empty columns.
    expect_reject(
        &next_uri(),
        with_specs(vec![spec(None, None, &[], None)]),
        "at least one top-level column",
    )
    .await;
    // Name without version.
    expect_reject(
        &next_uri(),
        with_specs(vec![spec(
            Some("keyed"),
            None,
            &["col_0", "col_1", "col_2", "col_3"],
            None,
        )]),
        "both name and version",
    )
    .await;
    // Duplicate named key.
    expect_reject(
        &next_uri(),
        with_specs(vec![
            spec(Some("dup"), Some("v1"), &["col_0", "col_1"], None),
            spec(Some("dup"), Some("v1"), &["col_2", "col_3"], None),
        ]),
        "more than once",
    )
    .await;
    // Base not registered in initial_bases.
    expect_reject(
        &next_uri(),
        with_specs(vec![
            spec(Some("a"), Some("v1"), &["col_0", "col_1"], Some(9)),
            spec(Some("b"), Some("v1"), &["col_2", "col_3"], None),
        ]),
        "not in initial_bases",
    )
    .await;
    // Base id 0 is not a valid spec base.
    expect_reject(
        &next_uri(),
        with_specs(vec![
            spec(Some("a"), Some("v1"), &["col_0", "col_1"], Some(0)),
            spec(Some("b"), Some("v1"), &["col_2", "col_3"], None),
        ]),
        "explicit non-zero base id",
    )
    .await;
    // A dataset-root-layout (is_dataset_root=true) base cannot hold a group.
    let true_base = WriteParams {
        initial_bases: Some(vec![BasePath::new(3, dir_uri, None, true)]),
        column_group_specs: vec![
            spec(Some("a"), Some("v1"), &["col_0", "col_1"], Some(3)),
            spec(Some("b"), Some("v1"), &["col_2", "col_3"], Some(3)),
        ],
        ..grouped_params()
    };
    expect_reject(&next_uri(), true_base, "is_dataset_root=true").await;
    // A valid false base with initial_bases succeeds (control case).
    let good = WriteParams {
        initial_bases: Some(vec![BasePath::new(3, base_uri, None, false)]),
        column_group_specs: vec![
            spec(Some("a"), Some("v1"), &["col_0", "col_1"], Some(3)),
            spec(Some("b"), Some("v1"), &["col_2", "col_3"], Some(3)),
        ],
        ..grouped_params()
    };
    let schema = flat_schema(4);
    let batches = flat_batches(&schema, 4, 1);
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        &next_uri(),
        Some(good),
    )
    .await
    .unwrap();
    assert_eq!(dataset.manifest().column_groups.len(), 2);
}

/// `target_bases` round-robin cannot express per-group bases and is rejected.
#[tokio::test]
async fn create_with_target_bases_and_groups_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let base = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(2),
        initial_bases: Some(vec![BasePath::new(
            1,
            format!("file://{}", base.path().display()),
            None,
            false,
        )]),
        target_bases: Some(vec![1]),
        ..grouped_params()
    };
    let schema = flat_schema(4);
    let batches = flat_batches(&schema, 4, 1);
    let error = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(params),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error, Error::InvalidInput { .. }),
        "unexpected error: {error}"
    );
    assert!(error.to_string().contains("target_bases"), "{error}");
}

/// Explicit specs are for a create and for a grouped overwrite. A plain (L0)
/// table overwrites without groups, so specs on it are refused instead of
/// silently dropping the requested layout.
#[tokio::test]
async fn overwrite_on_l0_with_specs_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let _dataset = create_flat(uri, 4, 1, grouped_params()).await;

    let schema = flat_schema(4);
    let batches = flat_batches(&schema, 4, 1);
    let params = WriteParams {
        mode: WriteMode::Overwrite,
        column_group_specs: vec![spec(
            Some("labels"),
            Some("v1"),
            &["col_0", "col_1", "col_2", "col_3"],
            None,
        )],
        ..grouped_params()
    };
    let error = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(params),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    assert!(error.to_string().contains("column_group_specs"), "{error}");

    // The existing dataset is untouched.
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.versions().await.unwrap().len(), 1);
    assert!(!reopened.manifest().has_column_groups());
}

/// Group ids come from the high-water mark and later V2 adds continue from it.
#[tokio::test]
async fn group_ids_advance_from_the_high_water_mark() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut params = grouped_params();
    params.column_groups = ColumnGroupMode::Fixed(2);
    let mut dataset = create_flat(uri, 4, 2, params).await;
    assert_eq!(
        dataset
            .manifest()
            .column_groups
            .iter()
            .map(|definition| definition.group_id)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(dataset.manifest().max_column_group_id, Some(1));

    // A plain add opens one new anonymous root group at the next id.
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("extra".into(), "col_0".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    let extra_id = dataset.schema().field("extra").unwrap().id;
    let extra = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.field_ids.contains(&extra_id))
        .expect("plain add creates a group");
    assert_eq!(extra.group_id, 2);
    assert!(extra.name.is_empty() && extra.version.is_empty());
    assert_eq!(extra.base_id, None);
    assert_eq!(dataset.manifest().max_column_group_id, Some(2));
    assert_eq!(dataset.manifest().column_groups.len(), 3);

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        column_values(&reopened, "extra").await,
        column_values(&dataset, "extra").await
    );
    let listed = reopened.list_column_groups().unwrap();
    assert_eq!(
        listed
            .iter()
            .map(|group| group.group_id)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
}

/// Create-time grouping composes with stable row ids and auto cleanup, and the
/// feature flags match a plain create with the same options.
#[tokio::test]
async fn create_with_stable_row_ids_and_auto_cleanup() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut params = grouped_params();
    params.column_groups = ColumnGroupMode::Fixed(2);
    params.enable_stable_row_ids = true;
    params.auto_cleanup = Some(crate::dataset::AutoCleanupParams {
        interval: 5,
        older_than: chrono::TimeDelta::days(3),
    });
    let dataset = create_flat(uri, 4, 2, params).await;

    assert!(dataset.manifest().uses_stable_row_ids());
    assert_eq!(
        dataset.manifest().config.get("lance.auto_cleanup.interval"),
        Some(&"5".to_string())
    );
    assert_eq!(
        dataset
            .manifest()
            .config
            .get("lance.auto_cleanup.older_than"),
        Some(&"3days".to_string())
    );
    assert_eq!(
        dataset
            .manifest()
            .config
            .get("lance.column_groups.pack_size"),
        Some(&"2".to_string())
    );
    assert_eq!(dataset.manifest().column_groups.len(), 2);
    let reopened = Dataset::open(uri).await.unwrap();
    assert!(reopened.manifest().uses_stable_row_ids());
    assert_eq!(
        column_values(&reopened, "col_3").await,
        column_values(&dataset, "col_3").await
    );
}

/// A grouped create under schema sharding keeps definitions, the sharded
/// schema directory and the group objects consistent.
#[tokio::test]
async fn sharded_create_roundtrips() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut params = grouped_params();
    params.column_group_specs = vec![
        spec(Some("left"), Some("v1"), &["col_0", "col_1"], None),
        spec(Some("right"), Some("v1"), &["col_2", "col_3"], None),
    ];
    let mut dataset = create_flat(uri, 4, 2, params).await;
    let created_groups = dataset.manifest().column_groups.clone();
    dataset
        .update_config([("lance.column_groups.shard_schema", "true")])
        .await
        .unwrap();
    assert_eq!(dataset.manifest().column_groups, created_groups);
    assert_eq!(dataset.manifest().column_manifests.len(), 2);

    let reopened = Dataset::open(uri).await.unwrap();
    let mut expected_fields = HashSet::new();
    for definition in &reopened.manifest().column_groups {
        for field_id in &definition.field_ids {
            expected_fields.insert(*field_id);
        }
    }
    let schema_fields: HashSet<i32> = reopened
        .manifest()
        .schema
        .fields
        .iter()
        .map(|field| field.id)
        .collect();
    assert_eq!(
        expected_fields, schema_fields,
        "sharding covers every field"
    );
    for group_id in 0..2 {
        let object = read_group_object(&reopened, group_id).await;
        assert_eq!(
            object.field_ids,
            created_groups[group_id as usize].field_ids
        );
        assert_eq!(object.fragments.len(), 2);
    }
    for column in 0..4 {
        assert_eq!(
            column_values(&reopened, &format!("col_{column}")).await,
            column_values(&dataset, &format!("col_{column}")).await
        );
    }
}
