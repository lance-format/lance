// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! `add_columns` on a table carrying column-group state (scheme B).
//!
//! These tests pin the V2 composite behavior: plain auto/fixed routing, the
//! explicit `NewGeneration`/`Append`/`Ensure` specs, bases, sharding,
//! all-null (S2) groups, empty calls and concurrent retries. They assert on
//! definitions, ids, high-water marks and group objects rather than on field
//! metadata, which is no longer the authority.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};

use lance_core::Error;
use lance_table::format::{BasePath, ColumnManifest};
use lance_table::io::column_manifest::read_column_manifest_checked;
use lance_table::transaction::action::{Action, FieldRef, Ref};

use crate::Dataset;
use crate::dataset::transaction::Operation;
use crate::dataset::{
    ColumnGroupKey, ColumnGroupMode, ColumnGroupSpec, ColumnGroupWriteMode, NewColumnTransform,
    WriteParams,
};

const ROWS: usize = 16;

fn base_columns(columns: usize) -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(
        (0..columns)
            .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
            .collect::<Vec<_>>(),
    ))
}

async fn write_grouped(uri: &str, columns: usize, fragments: usize) -> Dataset {
    write_grouped_with_bases(uri, columns, fragments, Vec::new()).await
}

async fn write_grouped_with_bases(
    uri: &str,
    columns: usize,
    fragments: usize,
    bases: Vec<BasePath>,
) -> Dataset {
    let schema = base_columns(columns);
    let batches = (0..fragments)
        .map(|fragment| {
            let arrays = (0..columns)
                .map(|column| {
                    Arc::new(Int32Array::from_iter_values(
                        (0..ROWS).map(|row| (fragment * 100 + column * 10 + row) as i32),
                    )) as ArrayRef
                })
                .collect::<Vec<_>>();
            Ok(RecordBatch::try_new(schema.clone(), arrays).unwrap())
        })
        .collect::<Vec<_>>();
    Dataset::write(
        RecordBatchIterator::new(batches, schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(8),
            initial_bases: (!bases.is_empty()).then_some(bases),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

/// Read a group object from the storage layout at the group's definition base.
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

fn spec(
    name: &str,
    version: &str,
    mode: ColumnGroupWriteMode,
    columns: &[&str],
    base_id: Option<u32>,
) -> ColumnGroupSpec {
    ColumnGroupSpec {
        key: ColumnGroupKey {
            name: name.to_string(),
            version: version.to_string(),
        },
        mode,
        columns: columns.iter().map(|column| column.to_string()).collect(),
        base_id,
    }
}

fn exprs(columns: &[&str]) -> NewColumnTransform {
    NewColumnTransform::SqlExpressions(
        columns
            .iter()
            .map(|column| (column.to_string(), "col_0".to_string()))
            .collect(),
    )
}

fn field_id(dataset: &Dataset, column: &str) -> i32 {
    dataset
        .schema()
        .field(column)
        .unwrap_or_else(|| panic!("missing column {column}"))
        .id
}

/// Every fragment's files for the groups that are new in this commit: the
/// files must be exactly the group's fields and live on the group's base.
fn assert_group_files(dataset: &Dataset, definition: &lance_table::format::ColumnGroupDefinition) {
    let group_fields: HashSet<i32> = definition.field_ids.iter().copied().collect();
    for fragment in dataset.manifest().fragments.iter() {
        let matching: Vec<_> = fragment
            .files
            .iter()
            .filter(|file| {
                let fields: HashSet<i32> = file.fields.iter().copied().collect();
                !fields.is_empty() && fields.is_subset(&group_fields)
            })
            .collect();
        assert!(
            !matching.is_empty(),
            "fragment {} should hold a file for group {}",
            fragment.id,
            definition.group_id
        );
        for file in matching {
            assert_eq!(
                file.base_id, definition.base_id,
                "group {} file '{}' must live on its base",
                definition.group_id, file.path
            );
        }
    }
}

/// Plain `add_columns` on a grouped table mints one anonymous dataset-root
/// group per call, leaves existing groups untouched, and never bakes ids into
/// the transaction (local tokens re-allocate on retry).
#[tokio::test]
async fn plain_auto_add_creates_anonymous_root_group_without_filling_existing() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write_grouped(uri, 16, 2).await;
    assert!(dataset.manifest().has_column_groups());
    let definitions_before = dataset.manifest().column_groups.clone();
    let refs_before: HashMap<u32, String> = dataset
        .manifest()
        .column_manifests
        .iter()
        .map(|reference| (reference.group_id, reference.manifest_path.clone()))
        .collect();
    let files_before: Vec<Vec<String>> = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| {
            fragment
                .files
                .iter()
                .map(|file| file.path.clone())
                .collect()
        })
        .collect();
    let high_water_before = dataset.manifest().max_column_group_id;
    let version_before = dataset.version_id();

    let expected = column_values(&dataset, "col_0").await;
    dataset
        .add_columns(exprs(&["plain_a", "plain_b"]), None, None)
        .await
        .unwrap();

    assert_eq!(dataset.version_id(), version_before + 1);
    let definitions = dataset.manifest().column_groups.clone();
    assert_eq!(definitions.len(), definitions_before.len() + 1);
    for old in &definitions_before {
        let new = definitions
            .iter()
            .find(|definition| definition.group_id == old.group_id)
            .unwrap_or_else(|| panic!("existing definition {old:?} disappeared"));
        assert_eq!(old, new, "existing definition {old:?} changed");
    }
    let expected_fields = vec![field_id(&dataset, "plain_a"), field_id(&dataset, "plain_b")];
    let new_definition = definitions
        .iter()
        .find(|definition| !definitions_before.contains(definition))
        .expect("plain add must mint a group");
    assert!(new_definition.name.is_empty());
    assert!(new_definition.version.is_empty());
    assert_eq!(new_definition.base_id, None, "auto groups live at the root");
    assert_eq!(new_definition.field_ids, expected_fields);
    let high_water = high_water_before.unwrap_or(0);
    assert_eq!(new_definition.group_id, high_water + 1);
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(new_definition.group_id)
    );

    // Existing groups keep their object paths; the new group gets its own.
    for reference in &dataset.manifest().column_manifests {
        if reference.group_id == new_definition.group_id {
            assert!(!reference.manifest_path.is_empty());
            continue;
        }
        assert_eq!(
            refs_before.get(&reference.group_id).map(String::as_str),
            Some(reference.manifest_path.as_str()),
            "existing group {} changed object",
            reference.group_id
        );
    }
    let object = read_group_object(&dataset, new_definition.group_id).await;
    assert_eq!(object.field_ids, expected_fields);
    assert_eq!(object.fragments.len(), 2, "one file per fragment");

    // Each fragment gained exactly one file, covering only the new fields.
    for (fragment, old_files) in dataset.manifest().fragments.iter().zip(&files_before) {
        assert_eq!(fragment.files.len(), old_files.len() + 1);
        for file in &fragment.files {
            if old_files.contains(&file.path) {
                continue;
            }
            assert_eq!(file.fields.as_ref(), expected_fields.as_slice());
            assert_eq!(file.base_id, None);
        }
    }

    // The committed transaction names new fields, groups and files by local
    // tokens; no freshly allocated id is baked into it.
    let transaction = dataset
        .read_transaction_by_version(dataset.version_id())
        .await
        .unwrap()
        .expect("the add transaction is readable");
    let Operation::CompositeOperation(composite) = &transaction.operation else {
        panic!(
            "expected a composite operation, got {:?}",
            transaction.operation
        );
    };
    let actions: Vec<&Action> = composite.iter_actions().collect();
    let mut add_group_count = 0usize;
    for action in &actions {
        match *action {
            Action::AddColumnGroup(group) => {
                add_group_count += 1;
                assert_eq!(group.name(), "");
                assert_eq!(group.version(), "");
                assert_eq!(group.base(), None);
                assert!(
                    group
                        .field_ids()
                        .iter()
                        .all(|field| matches!(field, FieldRef::Local(_)))
                );
            }
            Action::UpdateColumnGroup(update) => {
                // Append targets an existing group by its committed id.
                assert!(matches!(update.group(), Ref::Committed(_)));
            }
            Action::AddField(field) => {
                assert_eq!(field.parent(), None);
            }
            Action::AddDataFile(file) => {
                assert!(matches!(file.fragment(), Ref::Committed(_)));
                assert!(
                    file.field_ids()
                        .iter()
                        .all(|field| matches!(field, FieldRef::Local(_)))
                );
                assert_eq!(file.base(), None);
            }
            other => panic!("unexpected action in a plain add: {other:?}"),
        }
    }
    assert_eq!(add_group_count, 1, "one new group per plain add");

    assert_eq!(column_values(&dataset, "plain_a").await, expected);
    assert_eq!(column_values(&dataset, "plain_b").await, expected);
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.manifest().column_groups,
        dataset.manifest().column_groups
    );
    assert_eq!(
        read_group_object(&reopened, new_definition.group_id)
            .await
            .field_ids,
        expected_fields
    );
    assert_eq!(column_values(&reopened, "plain_b").await, expected);
}

/// `Fixed(n)` splits the call's new top-level columns into anonymous root
/// groups of at most `n`, each with its own file per fragment.
#[tokio::test]
async fn plain_fixed_splits_new_columns_into_anonymous_root_groups() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write_grouped(uri, 8, 2).await;
    let definitions_before = dataset.manifest().column_groups.clone();
    let high_water = dataset.manifest().max_column_group_id.unwrap_or(0);
    let files_before = dataset.manifest().fragments[0].files.len();

    let names: Vec<String> = (0..16).map(|index| format!("batch_{index:02}")).collect();
    let expressions = names
        .iter()
        .map(|name| (name.clone(), "col_0".to_string()))
        .collect::<Vec<_>>();
    dataset
        .add_columns_with_group_mode(
            NewColumnTransform::SqlExpressions(expressions),
            None,
            None,
            ColumnGroupMode::Fixed(8),
        )
        .await
        .unwrap();

    let definitions = dataset.manifest().column_groups.clone();
    assert_eq!(definitions.len(), definitions_before.len() + 2);
    for old in &definitions_before {
        assert!(
            definitions.iter().any(|definition| definition == old),
            "existing definition {old:?} changed"
        );
    }
    let new_definitions: Vec<_> = definitions
        .iter()
        .filter(|definition| !definitions_before.contains(definition))
        .collect();
    assert_eq!(new_definitions.len(), 2);
    for (offset, definition) in new_definitions.iter().enumerate() {
        let expected_fields: Vec<i32> = names[offset * 8..(offset + 1) * 8]
            .iter()
            .map(|name| field_id(&dataset, name))
            .collect();
        assert_eq!(definition.field_ids, expected_fields);
        assert_eq!(definition.group_id, high_water + 1 + offset as u32);
        assert!(definition.name.is_empty() && definition.version.is_empty());
        assert_eq!(definition.base_id, None);
        assert_group_files(&dataset, definition);
    }
    assert_eq!(dataset.manifest().max_column_group_id, Some(high_water + 2));
    for fragment in dataset.manifest().fragments.iter() {
        assert_eq!(fragment.files.len(), files_before + 2);
        for file in &fragment.files {
            if file.fields.iter().any(|id| {
                dataset
                    .schema()
                    .field_by_id(*id)
                    .is_some_and(|field| field.name.starts_with("batch_"))
            }) {
                // Each batch file covers exactly one of the two groups.
                let owners = new_definitions
                    .iter()
                    .filter(|definition| {
                        file.fields
                            .iter()
                            .all(|field| definition.field_ids.contains(field))
                    })
                    .count();
                assert_eq!(owners, 1, "a file may not span new groups");
            }
        }
    }
    let expected = column_values(&dataset, "col_0").await;
    assert_eq!(column_values(&dataset, "batch_00").await, expected);
    assert_eq!(column_values(&dataset, "batch_15").await, expected);

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.manifest().column_groups.len(), 3);
    assert_eq!(
        reopened.manifest().max_column_group_id,
        Some(high_water + 2)
    );
}

/// Even an existing anonymous group with room is never filled by plain add.
#[tokio::test]
async fn plain_auto_never_fills_an_existing_anonymous_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    // Eight-column width, four columns: the anchor group has room to spare.
    let mut dataset = write_grouped(uri, 4, 2).await;
    let before = dataset.manifest().column_groups.clone();
    assert_eq!(before.len(), 1);
    assert_eq!(before[0].field_ids.len(), 4);
    let high_water = dataset.manifest().max_column_group_id.unwrap_or(0);

    dataset
        .add_columns(exprs(&["extra"]), None, None)
        .await
        .unwrap();

    let after = dataset.manifest().column_groups.clone();
    assert_eq!(after.len(), 2);
    assert_eq!(after[0], before[0], "plain add must not fill the old group");
    assert_eq!(after[1].field_ids, vec![field_id(&dataset, "extra")]);
    assert_eq!(after[1].group_id, high_water + 1);
    assert_eq!(after[1].base_id, None);
    assert!(after[1].name.is_empty() && after[1].version.is_empty());
}

/// `Disabled` is refused on a grouped table until ungrouped root columns are
/// supported. The call leaves the table untouched.
#[tokio::test]
async fn plain_disabled_is_not_supported_on_grouped_table() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write_grouped(uri, 8, 2).await;
    let version_before = dataset.version_id();
    let definitions_before = dataset.manifest().column_groups.clone();
    let files_before = dataset.manifest().fragments[0].files.len();

    let error = dataset
        .add_columns_with_group_mode(exprs(&["ungrouped"]), None, None, ColumnGroupMode::Disabled)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(error.to_string().contains("Disabled"), "{error}");
    assert_eq!(dataset.version_id(), version_before);
    assert_eq!(dataset.manifest().column_groups, definitions_before);
    assert_eq!(dataset.manifest().fragments[0].files.len(), files_before);
    assert!(dataset.schema().field("ungrouped").is_none());

    // `Fixed(0)` is likewise rejected before anything is written.
    let error = dataset
        .add_columns_with_group_mode(exprs(&["zero"]), None, None, ColumnGroupMode::Fixed(0))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("at least 1"), "{error}");
    assert_eq!(dataset.version_id(), version_before);
    assert!(dataset.schema().field("zero").is_none());
}

/// L0 tables keep the legacy `Merge`/`MergeDelta` path: no groups are created
/// and the grouping mode is not consulted.
#[tokio::test]
async fn l0_plain_add_keeps_legacy_path() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = base_columns(4);
    let arrays = (0..4)
        .map(|column| {
            Arc::new(Int32Array::from_iter_values(
                (0..ROWS).map(|row| (column * 10 + row) as i32),
            )) as ArrayRef
        })
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(!dataset.manifest().has_column_groups());

    let expected = column_values(&dataset, "col_0").await;
    dataset
        .add_columns_with_group_mode(legacy_exprs(), None, None, ColumnGroupMode::Fixed(1))
        .await
        .unwrap();
    assert!(
        !dataset.manifest().has_column_groups(),
        "the L0 path must not create column groups"
    );
    assert!(dataset.manifest().column_groups.is_empty());
    assert!(dataset.manifest().column_manifests.is_empty());
    assert_eq!(
        dataset.manifest().fragments[0].files.len(),
        2,
        "the legacy path writes one new file per fragment"
    );
    assert_eq!(column_values(&dataset, "legacy_a").await, expected);
    assert_eq!(column_values(&dataset, "legacy_b").await, expected);

    let reopened = Dataset::open(uri).await.unwrap();
    assert!(!reopened.manifest().has_column_groups());
}

fn legacy_exprs() -> NewColumnTransform {
    NewColumnTransform::SqlExpressions(vec![
        ("legacy_a".to_string(), "col_0".to_string()),
        ("legacy_b".to_string(), "col_0".to_string()),
    ])
}

/// An all-null plain add creates its anonymous S2 definition (empty group
/// object) and no data files; the high-water mark still advances.
#[tokio::test]
async fn all_null_plain_add_creates_s2_definition_without_files() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write_grouped(uri, 8, 2).await;
    let high_water = dataset.manifest().max_column_group_id.unwrap_or(0);
    let files_before: Vec<usize> = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.files.len())
        .collect();

    let null_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("nn_a", DataType::Int32, true),
        ArrowField::new("nn_b", DataType::Int32, true),
    ]));
    dataset
        .add_columns(NewColumnTransform::AllNulls(null_schema), None, None)
        .await
        .unwrap();

    let definitions = dataset.manifest().column_groups.clone();
    assert_eq!(definitions.len(), 2);
    let s2 = definitions
        .iter()
        .find(|definition| !definition.field_ids.contains(&field_id(&dataset, "col_0")))
        .expect("the all-null columns own a group");
    assert_eq!(
        s2.field_ids,
        vec![field_id(&dataset, "nn_a"), field_id(&dataset, "nn_b")]
    );
    assert!(s2.name.is_empty() && s2.version.is_empty());
    assert_eq!(s2.base_id, None);
    assert_eq!(s2.group_id, high_water + 1);
    assert_eq!(dataset.manifest().max_column_group_id, Some(s2.group_id));

    // S2: definition, reference and empty object exist; no data file was added.
    let object = read_group_object(&dataset, s2.group_id).await;
    assert!(object.fragments.is_empty(), "an all-null group is empty");
    assert_eq!(object.field_ids, s2.field_ids);
    let files_after: Vec<usize> = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.files.len())
        .collect();
    assert_eq!(files_after, files_before);

    let reopened = Dataset::open(uri).await.unwrap();
    let total = reopened.count_rows(None).await.unwrap();
    for column in ["nn_a", "nn_b"] {
        let batch = reopened
            .scan()
            .project(&[column])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(batch.column(0).null_count(), total);
    }
    assert_eq!(
        read_group_object(&reopened, s2.group_id)
            .await
            .fragments
            .len(),
        0
    );
}

fn assert_error_unchanged(
    dataset: &Dataset,
    version: u64,
    definitions: &[lance_table::format::ColumnGroupDefinition],
) {
    assert_eq!(dataset.version_id(), version);
    assert_eq!(dataset.manifest().column_groups, definitions);
}

/// `NewGeneration` mints a named group, `Append` grows it without allocating an
/// id, and an omitted base inherits the group's base while a different base is
/// rejected.
#[tokio::test]
async fn new_generation_and_append_follow_base_rules() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let bases = vec![
        BasePath::new(
            1,
            format!("file://{}", base1.path().display()),
            Some("data-a".into()),
            false,
        ),
        BasePath::new(
            2,
            format!("file://{}", base2.path().display()),
            Some("data-b".into()),
            false,
        ),
    ];
    let mut dataset = write_grouped_with_bases(uri, 8, 2, bases).await;
    let definitions_before = dataset.manifest().column_groups.clone();
    let high_water = dataset.manifest().max_column_group_id.unwrap_or(0);
    let expected = column_values(&dataset, "col_0").await;

    dataset
        .add_columns_with_groups(
            exprs(&["tl_red", "tl_yellow"]),
            None,
            None,
            spec(
                "traffic_light",
                "v1",
                ColumnGroupWriteMode::NewGeneration,
                &["tl_red", "tl_yellow"],
                Some(1),
            ),
        )
        .await
        .unwrap();
    let created = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.name == "traffic_light")
        .expect("NewGeneration must create the group")
        .clone();
    assert_eq!(created.version, "v1");
    assert_eq!(created.base_id, Some(1));
    assert_eq!(created.group_id, high_water + 1);
    assert_eq!(
        created.field_ids,
        vec![
            field_id(&dataset, "tl_red"),
            field_id(&dataset, "tl_yellow")
        ]
    );
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(created.group_id)
    );
    assert_group_files(&dataset, &created);
    let object = read_group_object(&dataset, created.group_id).await;
    assert_eq!(object.field_ids, created.field_ids);
    assert_eq!(object.fragments.len(), 2);
    for fragment in &object.fragments {
        assert_eq!(fragment.files.len(), 1);
        assert!(
            fragment.files.iter().all(|file| file.base_id == Some(1)),
            "group data files must live on base 1"
        );
    }

    // Append with an omitted base inherits base 1, keeps the id/key/base and
    // does not advance the high-water mark.
    dataset
        .add_columns_with_groups(
            exprs(&["tl_green"]),
            None,
            None,
            spec(
                "traffic_light",
                "v1",
                ColumnGroupWriteMode::Append,
                &["tl_green"],
                None,
            ),
        )
        .await
        .unwrap();
    let appended = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.name == "traffic_light")
        .unwrap()
        .clone();
    assert_eq!(appended.group_id, created.group_id);
    assert_eq!(appended.base_id, Some(1));
    assert_eq!(appended.version, "v1");
    assert_eq!(
        appended.field_ids,
        vec![
            field_id(&dataset, "tl_red"),
            field_id(&dataset, "tl_yellow"),
            field_id(&dataset, "tl_green"),
        ]
    );
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(created.group_id),
        "Append must not advance the high-water mark"
    );
    assert_group_files(&dataset, &appended);
    for old in &definitions_before {
        let new = dataset
            .manifest()
            .column_groups
            .iter()
            .find(|definition| definition.group_id == old.group_id)
            .unwrap();
        assert_eq!(old, new, "unrelated group {old:?} changed");
    }

    // An explicit base that agrees with the group is accepted.
    dataset
        .add_columns_with_groups(
            exprs(&["tl_blue"]),
            None,
            None,
            spec(
                "traffic_light",
                "v1",
                ColumnGroupWriteMode::Append,
                &["tl_blue"],
                Some(1),
            ),
        )
        .await
        .unwrap();
    let appended = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.name == "traffic_light")
        .unwrap()
        .clone();
    assert_eq!(appended.field_ids.len(), 4);
    assert_eq!(appended.base_id, Some(1));

    // A different base cannot be reached through Append.
    let version = dataset.version_id();
    let definitions = dataset.manifest().column_groups.clone();
    let files_before: Vec<usize> = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.files.len())
        .collect();
    let error = dataset
        .add_columns_with_groups(
            exprs(&["tl_bad"]),
            None,
            None,
            spec(
                "traffic_light",
                "v1",
                ColumnGroupWriteMode::Append,
                &["tl_bad"],
                Some(2),
            ),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("lives on base"), "{error}");
    assert_error_unchanged(&dataset, version, &definitions);
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .zip(&files_before)
            .all(|(fragment, before)| fragment.files.len() == *before),
        "a rejected append must not write data files"
    );
    for column in ["tl_red", "tl_yellow", "tl_green", "tl_blue"] {
        assert_eq!(column_values(&dataset, column).await, expected);
    }

    // An all-null group may still use an explicit false base: S2 with base 1.
    let null_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "tl_null",
        DataType::Int32,
        true,
    )]));
    dataset
        .add_columns_with_groups(
            NewColumnTransform::AllNulls(null_schema),
            None,
            None,
            spec(
                "traffic_light",
                "v2",
                ColumnGroupWriteMode::Ensure,
                &[],
                Some(1),
            ),
        )
        .await
        .unwrap();
    let null_group = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.version == "v2")
        .expect("Ensure must create the v2 group");
    assert_eq!(null_group.base_id, Some(1));
    let object = read_group_object(&dataset, null_group.group_id).await;
    assert!(object.fragments.is_empty());
    assert_eq!(object.field_ids, null_group.field_ids);
}

/// `Ensure` creates a missing key and appends to an existing one, and
/// malformed Append/NewGeneration/Ensure requests fail before writing.
#[tokio::test]
async fn ensure_and_keyed_mode_validation() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write_grouped(uri, 8, 2).await;
    let high_water = dataset.manifest().max_column_group_id.unwrap_or(0);

    // Ensure on a missing key creates a named root group.
    dataset
        .add_columns_with_groups(
            exprs(&["weather_a"]),
            None,
            None,
            spec("weather", "v1", ColumnGroupWriteMode::Ensure, &[], None),
        )
        .await
        .unwrap();
    let created = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.name == "weather")
        .expect("Ensure must create the group")
        .clone();
    assert_eq!(created.base_id, None);
    assert_eq!(created.group_id, high_water + 1);
    assert_eq!(created.field_ids, vec![field_id(&dataset, "weather_a")]);

    // Ensure on the existing key appends without minting an id.
    dataset
        .add_columns_with_groups(
            exprs(&["weather_b"]),
            None,
            None,
            spec("weather", "v1", ColumnGroupWriteMode::Ensure, &[], None),
        )
        .await
        .unwrap();
    let appended = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.name == "weather")
        .unwrap()
        .clone();
    assert_eq!(appended.group_id, created.group_id);
    assert_eq!(
        appended.field_ids,
        vec![
            field_id(&dataset, "weather_a"),
            field_id(&dataset, "weather_b")
        ]
    );
    assert_eq!(
        dataset.manifest().max_column_group_id,
        Some(created.group_id)
    );

    let version = dataset.version_id();
    let definitions = dataset.manifest().column_groups.clone();

    // Append to a missing key.
    let error = dataset
        .add_columns_with_groups(
            exprs(&["missing_a"]),
            None,
            None,
            spec(
                "missing",
                "v1",
                ColumnGroupWriteMode::Append,
                &["missing_a"],
                None,
            ),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("does not exist"), "{error}");
    assert_error_unchanged(&dataset, version, &definitions);

    // NewGeneration over an existing key.
    let error = dataset
        .add_columns_with_groups(
            exprs(&["again_a"]),
            None,
            None,
            spec(
                "weather",
                "v1",
                ColumnGroupWriteMode::NewGeneration,
                &["again_a"],
                None,
            ),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("already exists"), "{error}");
    assert_error_unchanged(&dataset, version, &definitions);

    // Keyed modes require a non-empty name and version.
    let error = dataset
        .add_columns_with_groups(
            exprs(&["anon_a"]),
            None,
            None,
            spec("", "", ColumnGroupWriteMode::Ensure, &["anon_a"], None),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("must not be empty"), "{error}");
    assert_error_unchanged(&dataset, version, &definitions);
    assert!(dataset.schema().field("missing_a").is_none());
    assert!(dataset.schema().field("again_a").is_none());
    assert!(dataset.schema().field("anon_a").is_none());
}

/// Explicit specs must cover every new top-level column exactly once, and
/// multi-spec calls must list each group's columns.
#[tokio::test]
async fn explicit_specs_require_exact_coverage() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write_grouped(uri, 8, 2).await;
    let version = dataset.version_id();
    let definitions = dataset.manifest().column_groups.clone();

    // Two new columns, only one assigned.
    let error = dataset
        .add_columns_with_groups(
            exprs(&["a", "b"]),
            None,
            None,
            spec(
                "only_a",
                "v1",
                ColumnGroupWriteMode::NewGeneration,
                &["a"],
                None,
            ),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("not assigned"), "{error}");
    assert_error_unchanged(&dataset, version, &definitions);

    // A column named twice.
    let error = dataset
        .add_columns_with_group_specs(
            exprs(&["a", "b"]),
            None,
            None,
            vec![
                spec(
                    "g1",
                    "v1",
                    ColumnGroupWriteMode::NewGeneration,
                    &["a", "b"],
                    None,
                ),
                spec(
                    "g2",
                    "v1",
                    ColumnGroupWriteMode::NewGeneration,
                    &["b"],
                    None,
                ),
            ],
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("more than one column group"),
        "{error}"
    );
    assert_error_unchanged(&dataset, version, &definitions);

    // A column that this call does not add.
    let error = dataset
        .add_columns_with_groups(
            exprs(&["a"]),
            None,
            None,
            spec(
                "typo",
                "v1",
                ColumnGroupWriteMode::NewGeneration,
                &["not_added"],
                None,
            ),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("was not added"), "{error}");
    assert_error_unchanged(&dataset, version, &definitions);

    // A multi-spec call with an empty column list cannot infer the split.
    let error = dataset
        .add_columns_with_group_specs(
            exprs(&["a", "b"]),
            None,
            None,
            vec![
                spec("g1", "v1", ColumnGroupWriteMode::NewGeneration, &[], None),
                spec(
                    "g2",
                    "v1",
                    ColumnGroupWriteMode::NewGeneration,
                    &["b"],
                    None,
                ),
            ],
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("must list its columns"),
        "{error}"
    );
    assert_error_unchanged(&dataset, version, &definitions);

    // Duplicate keys in one request.
    let error = dataset
        .add_columns_with_group_specs(
            exprs(&["a", "b"]),
            None,
            None,
            vec![
                spec(
                    "g1",
                    "v1",
                    ColumnGroupWriteMode::NewGeneration,
                    &["a"],
                    None,
                ),
                spec(
                    "g1",
                    "v1",
                    ColumnGroupWriteMode::NewGeneration,
                    &["b"],
                    None,
                ),
            ],
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("requested more than once"),
        "{error}"
    );
    assert_error_unchanged(&dataset, version, &definitions);
    assert!(dataset.schema().field("a").is_none());
}

/// Multi-group specs and their data files commit atomically; a failure leaves
/// no partial group or file behind.
#[tokio::test]
async fn multi_group_specs_commit_atomically() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let bases = vec![
        BasePath::new(
            1,
            format!("file://{}", base1.path().display()),
            Some("multi-a".into()),
            false,
        ),
        BasePath::new(
            2,
            format!("file://{}", base2.path().display()),
            Some("multi-b".into()),
            false,
        ),
    ];
    let mut dataset = write_grouped_with_bases(uri, 8, 2, bases).await;
    let version_before = dataset.version_id();
    let definitions_before = dataset.manifest().column_groups.clone();
    let high_water = dataset.manifest().max_column_group_id.unwrap_or(0);

    dataset
        .add_columns_with_group_specs(
            exprs(&["tl_red", "rain", "tl_yellow"]),
            None,
            None,
            vec![
                spec(
                    "traffic_light",
                    "v1",
                    ColumnGroupWriteMode::NewGeneration,
                    &["tl_red", "tl_yellow"],
                    Some(1),
                ),
                spec(
                    "weather",
                    "v1",
                    ColumnGroupWriteMode::NewGeneration,
                    &["rain"],
                    Some(2),
                ),
            ],
        )
        .await
        .unwrap();

    assert_eq!(dataset.version_id(), version_before + 1);
    let definitions = dataset.manifest().column_groups.clone();
    assert_eq!(definitions.len(), definitions_before.len() + 2);
    for old in &definitions_before {
        assert!(
            definitions.iter().any(|definition| definition == old),
            "existing definition {old:?} changed"
        );
    }
    let traffic = definitions
        .iter()
        .find(|definition| definition.name == "traffic_light")
        .unwrap()
        .clone();
    let weather = definitions
        .iter()
        .find(|definition| definition.name == "weather")
        .unwrap()
        .clone();
    let mut new_ids = vec![traffic.group_id, weather.group_id];
    new_ids.sort_unstable();
    assert_eq!(new_ids, vec![high_water + 1, high_water + 2]);
    assert_eq!(dataset.manifest().max_column_group_id, Some(high_water + 2));
    assert_eq!(traffic.base_id, Some(1));
    assert_eq!(weather.base_id, Some(2));
    assert_eq!(
        traffic.field_ids,
        vec![
            field_id(&dataset, "tl_red"),
            field_id(&dataset, "tl_yellow")
        ]
    );
    assert_eq!(weather.field_ids, vec![field_id(&dataset, "rain")]);
    assert_group_files(&dataset, &traffic);
    assert_group_files(&dataset, &weather);
    let expected = column_values(&dataset, "col_0").await;
    for column in ["tl_red", "tl_yellow", "rain"] {
        assert_eq!(column_values(&dataset, column).await, expected);
    }

    // A mixed multi-spec call appends to an existing group and mints a second
    // generation in the same atomic commit: Append keeps the id/base, the new
    // generation allocates the next id from the high-water mark.
    let version = dataset.version_id();
    dataset
        .add_columns_with_group_specs(
            exprs(&["tl_extra", "weather_extra"]),
            None,
            None,
            vec![
                spec(
                    "traffic_light",
                    "v1",
                    ColumnGroupWriteMode::Append,
                    &["tl_extra"],
                    None,
                ),
                spec(
                    "weather",
                    "v2",
                    ColumnGroupWriteMode::NewGeneration,
                    &["weather_extra"],
                    Some(2),
                ),
            ],
        )
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), version + 1);
    let traffic_after = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.name == "traffic_light")
        .unwrap()
        .clone();
    assert_eq!(traffic_after.group_id, traffic.group_id);
    assert_eq!(traffic_after.base_id, Some(1));
    assert_eq!(
        traffic_after.field_ids,
        vec![
            field_id(&dataset, "tl_red"),
            field_id(&dataset, "tl_yellow"),
            field_id(&dataset, "tl_extra"),
        ]
    );
    let weather_v2 = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.name == "weather" && definition.version == "v2")
        .expect("NewGeneration must create weather v2")
        .clone();
    assert_eq!(weather_v2.group_id, high_water + 3);
    assert_eq!(weather_v2.base_id, Some(2));
    assert_eq!(
        weather_v2.field_ids,
        vec![field_id(&dataset, "weather_extra")]
    );
    assert_eq!(dataset.manifest().max_column_group_id, Some(high_water + 3));
    let expected = column_values(&dataset, "col_0").await;
    for column in ["tl_extra", "weather_extra"] {
        assert_eq!(column_values(&dataset, column).await, expected);
    }

    // A mixed call whose second spec fails validates before writing anything:
    // no version, no group, no schema change and no data file.
    let version = dataset.version_id();
    let definitions = dataset.manifest().column_groups.clone();
    let files_before: Vec<usize> = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.files.len())
        .collect();
    let error = dataset
        .add_columns_with_group_specs(
            exprs(&["good_new", "bad_new"]),
            None,
            None,
            vec![
                spec(
                    "good",
                    "v1",
                    ColumnGroupWriteMode::NewGeneration,
                    &["good_new"],
                    None,
                ),
                spec(
                    "bad",
                    "v1",
                    ColumnGroupWriteMode::NewGeneration,
                    &["bad_new"],
                    Some(9),
                ),
            ],
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("not registered"), "{error}");
    assert_error_unchanged(&dataset, version, &definitions);
    assert!(
        dataset
            .manifest()
            .fragments
            .iter()
            .zip(&files_before)
            .all(|(fragment, before)| fragment.files.len() == *before),
        "an atomic failure must not write data files"
    );
    assert!(dataset.schema().field("good_new").is_none());
    assert!(dataset.schema().field("bad_new").is_none());

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.manifest().column_groups.len(), definitions.len());
    for column in ["tl_red", "tl_yellow", "rain", "tl_extra", "weather_extra"] {
        assert_eq!(column_values(&reopened, column).await, expected);
    }
}

/// A group target must be a registered `is_dataset_root=false` base; a true
/// base and an unregistered base are rejected before anything is written there.
#[tokio::test]
async fn true_base_and_unregistered_base_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let data_base = tempfile::tempdir().unwrap();
    let true_base = tempfile::tempdir().unwrap();
    let bases = vec![
        BasePath::new(
            1,
            format!("file://{}", data_base.path().display()),
            Some("data-only".into()),
            false,
        ),
        BasePath::new(
            2,
            format!("file://{}", true_base.path().display()),
            Some("other-root".into()),
            true,
        ),
    ];
    let mut dataset = write_grouped_with_bases(uri, 8, 2, bases).await;
    assert!(dataset.manifest().base_paths[&2].is_dataset_root);
    let true_base_empty = || std::fs::read_dir(true_base.path()).unwrap().count() == 0;
    assert!(true_base_empty());
    let version = dataset.version_id();
    let definitions = dataset.manifest().column_groups.clone();

    // NewGeneration onto the true base.
    let error = dataset
        .add_columns_with_groups(
            exprs(&["tl_true"]),
            None,
            None,
            spec(
                "traffic_light",
                "v1",
                ColumnGroupWriteMode::NewGeneration,
                &["tl_true"],
                Some(2),
            ),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("is_dataset_root=true"),
        "{error}"
    );
    assert!(
        true_base_empty(),
        "no data or group object may reach the true base"
    );
    assert_error_unchanged(&dataset, version, &definitions);

    // Ensure onto the true base.
    let error = dataset
        .add_columns_with_groups(
            exprs(&["tl_true"]),
            None,
            None,
            spec(
                "traffic_light",
                "v1",
                ColumnGroupWriteMode::Ensure,
                &[],
                Some(2),
            ),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("is_dataset_root=true"),
        "{error}"
    );
    assert!(true_base_empty());
    assert_error_unchanged(&dataset, version, &definitions);

    // An unregistered base id.
    let error = dataset
        .add_columns_with_groups(
            exprs(&["tl_unknown"]),
            None,
            None,
            spec(
                "traffic_light",
                "v1",
                ColumnGroupWriteMode::NewGeneration,
                &["tl_unknown"],
                Some(99),
            ),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("not registered"), "{error}");
    assert_error_unchanged(&dataset, version, &definitions);

    // A supported false base still works.
    dataset
        .add_columns_with_groups(
            exprs(&["tl_ok"]),
            None,
            None,
            spec(
                "traffic_light",
                "v1",
                ColumnGroupWriteMode::NewGeneration,
                &["tl_ok"],
                Some(1),
            ),
        )
        .await
        .unwrap();
    let group = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.name == "traffic_light")
        .expect("the supported base accepts the group")
        .clone();
    assert_eq!(group.base_id, Some(1));
    assert_eq!(
        group.group_id,
        dataset.manifest().max_column_group_id.unwrap()
    );
}

/// Sharding requires every top-level field to belong to a group; plain adds
/// group all new columns, all-null columns included.
#[tokio::test]
async fn sharded_plain_add_groups_new_and_null_columns() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write_grouped(uri, 8, 2).await;
    dataset
        .update_config([("lance.column_groups.shard_schema", "true")])
        .await
        .unwrap();

    let expected = column_values(&dataset, "col_0").await;
    dataset
        .add_columns(exprs(&["shard_a", "shard_b"]), None, None)
        .await
        .unwrap();
    let reopened = Dataset::open(uri).await.unwrap();
    let manifest = reopened.manifest();
    let grouped: HashSet<i32> = manifest
        .column_groups
        .iter()
        .flat_map(|definition| definition.field_ids.iter().copied())
        .collect();
    let top_level: HashSet<i32> = reopened
        .schema()
        .fields
        .iter()
        .map(|field| field.id)
        .collect();
    assert_eq!(grouped, top_level, "sharding requires full coverage");
    for column in ["shard_a", "shard_b"] {
        assert!(
            manifest
                .schema_directory
                .iter()
                .any(|(name, id)| name == column && *id == field_id(&reopened, column)),
            "schema_directory must list {column}"
        );
    }
    assert_eq!(column_values(&reopened, "shard_a").await, expected);
    assert_eq!(column_values(&reopened, "shard_b").await, expected);

    // An all-null column on the sharded table still gets a group entry and a
    // directory entry; the group is S2 and the column reads as nulls.
    let mut reopened = reopened;
    let null_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "shard_null",
        DataType::Int32,
        true,
    )]));
    reopened
        .add_columns(NewColumnTransform::AllNulls(null_schema), None, None)
        .await
        .unwrap();
    let reopened = Dataset::open(uri).await.unwrap();
    let manifest = reopened.manifest();
    let null_id = field_id(&reopened, "shard_null");
    assert!(
        manifest
            .column_groups
            .iter()
            .any(|definition| definition.field_ids == vec![null_id]),
        "the all-null column must own a group"
    );
    assert!(
        manifest
            .schema_directory
            .iter()
            .any(|(name, id)| name == "shard_null" && *id == null_id)
    );
    let batch = reopened
        .scan()
        .project(&["shard_null"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        batch.column(0).null_count(),
        reopened.count_rows(None).await.unwrap()
    );
}

/// A plain add of an empty schema is a no-op: no version, no group, no file.
/// An explicit spec on an empty call is refused.
#[tokio::test]
async fn empty_add_and_empty_spec_are_handled() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write_grouped(uri, 8, 2).await;
    let version = dataset.version_id();
    let definitions = dataset.manifest().column_groups.clone();
    let files_before: Vec<usize> = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.files.len())
        .collect();

    dataset
        .add_columns(
            NewColumnTransform::AllNulls(Arc::new(ArrowSchema::empty())),
            None,
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), version, "an empty add is a no-op");
    assert_eq!(dataset.manifest().column_groups, definitions);

    // An explicit spec cannot cover zero new top-level columns.
    let error = dataset
        .add_columns_with_groups(
            NewColumnTransform::AllNulls(Arc::new(ArrowSchema::empty())),
            None,
            None,
            spec("empty", "v1", ColumnGroupWriteMode::Ensure, &[], None),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("at least one new top-level column"),
        "{error}"
    );
    assert_error_unchanged(&dataset, version, &definitions);
    assert_eq!(
        dataset
            .manifest()
            .fragments
            .iter()
            .map(|fragment| fragment.files.len())
            .collect::<Vec<_>>(),
        files_before
    );
}

/// Concurrent plain adds allocate group ids from the same high-water lineage;
/// after the loser retries, both columns survive with distinct groups.
#[tokio::test]
async fn concurrent_add_columns_retry_reallocates_group_ids() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    write_grouped(uri, 16, 2).await;
    let baseline = Dataset::open(uri).await.unwrap();
    let groups_before = baseline.manifest().column_groups.len();
    let high_water_before = baseline.manifest().max_column_group_id.unwrap_or(0);
    let expected = column_values(&baseline, "col_0").await;

    let mut left = Dataset::open(uri).await.unwrap();
    let mut right = Dataset::open(uri).await.unwrap();
    let left_add = left.add_columns(exprs(&["race_left"]), None, None);
    let right_add = right.add_columns(exprs(&["race_right"]), None, None);
    let (left_result, right_result) = tokio::join!(left_add, right_add);
    assert!(
        left_result.is_ok() || right_result.is_ok(),
        "at least one concurrent add must commit: {left_result:?} / {right_result:?}"
    );

    // The loser retries against the latest version (a client retry).
    let mut latest = Dataset::open(uri).await.unwrap();
    for column in ["race_left", "race_right"] {
        if latest.schema().field(column).is_none() {
            latest
                .add_columns(exprs(&[column]), None, None)
                .await
                .unwrap();
        }
    }

    let reopened = Dataset::open(uri).await.unwrap();
    let definitions = &reopened.manifest().column_groups;
    assert_eq!(definitions.len(), groups_before + 2);
    let mut ids: Vec<u32> = definitions
        .iter()
        .map(|definition| definition.group_id)
        .collect();
    ids.sort_unstable();
    let mut unique = ids.clone();
    unique.dedup();
    assert_eq!(unique.len(), ids.len(), "group ids must not collide");
    assert_eq!(
        reopened.manifest().max_column_group_id,
        ids.last().copied(),
        "the high-water mark is the largest allocated id"
    );
    for column in ["race_left", "race_right"] {
        let id = field_id(&reopened, column);
        let definition = definitions
            .iter()
            .find(|definition| definition.field_ids.contains(&id))
            .unwrap_or_else(|| panic!("{column} must be owned by a group"));
        assert_eq!(definition.field_ids, vec![id]);
        assert!(definition.name.is_empty() && definition.version.is_empty());
        assert_eq!(definition.base_id, None);
        assert!(definition.group_id > high_water_before);
        assert_eq!(
            read_group_object(&reopened, definition.group_id)
                .await
                .field_ids,
            definition.field_ids
        );
    }
    assert_eq!(column_values(&reopened, "race_left").await, expected);
    assert_eq!(column_values(&reopened, "race_right").await, expected);
}

/// A new nested child under an existing grouped top-level struct inherits that
/// struct's group: no new group is minted, the definition is unchanged and the
/// group object reflects the new child.
#[tokio::test]
async fn nested_child_inherits_the_parent_group() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("c0", DataType::Int32, true),
        ArrowField::new("c1", DataType::Int32, true),
        ArrowField::new(
            "s",
            DataType::Struct(
                vec![
                    ArrowField::new("a", DataType::Int32, true),
                    ArrowField::new("b", DataType::Int32, true),
                ]
                .into(),
            ),
            true,
        ),
    ]));
    let rows = ROWS;
    let c0 = Int32Array::from_iter_values(0..rows as i32);
    let c1 = Int32Array::from_iter_values((0..rows as i32).map(|v| v * 10));
    let a = Int32Array::from_iter_values((0..rows as i32).map(|v| v * 2));
    let b = Int32Array::from_iter_values((0..rows as i32).map(|v| v * 3));
    let s = arrow_array::StructArray::new(
        vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
        ]
        .into(),
        vec![Arc::new(a) as ArrayRef, Arc::new(b) as ArrayRef],
        None,
    );
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(c0) as ArrayRef,
            Arc::new(c1) as ArrayRef,
            Arc::new(s) as ArrayRef,
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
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
    let definitions_before = dataset.manifest().column_groups.clone();
    let high_water = dataset.manifest().max_column_group_id;
    let s_id = field_id(&dataset, "s");
    let s_definition_before = definitions_before
        .iter()
        .find(|definition| definition.field_ids.contains(&s_id))
        .expect("the struct column belongs to a group")
        .clone();
    let expected_a = {
        let batch = dataset
            .scan()
            .project(&["s"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let structs = batch
            .column(0)
            .as_any()
            .downcast_ref::<arrow_array::StructArray>()
            .unwrap();
        structs
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec()
    };

    // Add a new nullable child `c` under the existing struct via AllNulls. The
    // transform names only the new subfield; merging extends the existing
    // struct with it.
    let null_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "s",
        DataType::Struct(vec![ArrowField::new("c", DataType::Int32, true)].into()),
        true,
    )]));
    dataset
        .add_columns(NewColumnTransform::AllNulls(null_schema), None, None)
        .await
        .unwrap();

    // No new top-level column: group membership and ids are unchanged.
    assert_eq!(
        dataset.manifest().column_groups.len(),
        definitions_before.len()
    );
    assert_eq!(dataset.manifest().max_column_group_id, high_water);
    let s_definition_after = dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.field_ids.contains(&s_id))
        .unwrap()
        .clone();
    assert_eq!(s_definition_after, s_definition_before);

    let reopened = Dataset::open(uri).await.unwrap();
    let struct_field = reopened.schema().field("s").expect("struct column");
    assert_eq!(struct_field.children.len(), 3);
    let batch = reopened
        .scan()
        .project(&["s"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let structs = batch
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::StructArray>()
        .unwrap();
    assert_eq!(structs.num_columns(), 3);
    let actual_a: Vec<i32> = structs
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec();
    assert_eq!(actual_a, expected_a);
    assert_eq!(structs.column(2).null_count(), ROWS);
    // The group object carries the updated struct definition.
    let object = read_group_object(&reopened, s_definition_after.group_id).await;
    let carried = object
        .fields
        .iter()
        .find(|field| field.id == s_id)
        .expect("the group object carries the nested field definition");
    assert_eq!(carried.children.len(), 3);
}
