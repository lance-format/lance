// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The schema changes a table with a MemWAL attached cannot take, refused as
//! the manifest is built: a commit planned before the MemWAL was attached and
//! replayed onto a version with one is refused too, whatever planned it.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_core::datatypes::{Field, LANCE_UNENFORCED_PRIMARY_KEY, Schema};
use lance_core::{Error, FieldId};
use rstest::rstest;

use crate::format::{DataStorageFormat, IndexMetadata, Manifest};
use crate::system_index::mem_wal::{
    MemWalIndexDetails, ShardingField, ShardingSpec, load_mem_wal_index_details,
    new_mem_wal_index_meta,
};
use crate::transaction::action::{
    Action, AddField, AddIndexSegment, AlterField, CompositeOperation, DropField, FieldRef,
    RemoveIndexSegment, UserStep,
};
use crate::transaction::test_support::default_build_config;
use crate::transaction::{Operation, ReadVersionState, Transaction};

const K: i32 = 0;
const X: i32 = 1;

/// A primary key `k` and a nullable column `x`, at version 1.
fn table() -> Manifest {
    let schema = ArrowSchema::new(vec![
        ArrowField::new("k", DataType::Int64, false).with_metadata(HashMap::from([(
            LANCE_UNENFORCED_PRIMARY_KEY.to_string(),
            "true".to_string(),
        )])),
        ArrowField::new("x", DataType::Int64, true),
    ]);
    let mut manifest = Manifest::new(
        Schema::try_from(&schema).unwrap(),
        Arc::new(vec![]),
        DataStorageFormat::default(),
        HashMap::new(),
    );
    manifest.version = 1;
    manifest
}

fn mem_wal() -> Vec<IndexMetadata> {
    vec![new_mem_wal_index_meta(1, MemWalIndexDetails::default()).unwrap()]
}

fn set(actions: Vec<Action>) -> Operation {
    Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
        "step", actions,
    )]))
}

/// `table()`'s schema changed by `change`, installed by a legacy operation
/// as `alter_columns` and `drop_columns` do: a merge when it adds a field, a
/// projection otherwise.
fn legacy(change: impl FnOnce(&mut Schema)) -> Operation {
    let read = table().schema;
    let mut schema = read.clone();
    change(&mut schema);
    let adds = schema
        .fields_pre_order()
        .any(|field| read.field_by_id(field.id).is_none());
    if adds {
        Operation::Merge {
            fragments: vec![],
            schema,
            preserves_nullability: false,
        }
    } else {
        Operation::Project {
            schema,
            preserves_nullability: false,
        }
    }
}

fn field_mut(schema: &mut Schema, id: i32) -> &mut Field {
    schema.mut_field_by_id(id).unwrap()
}

fn drop_field(schema: &mut Schema, id: i32) {
    schema.fields.retain(|field| field.id != FieldId::from(id));
}

/// `x` replaced by a new field of another type, named `name`.
fn cast_x(schema: &mut Schema, name: &str) {
    drop_field(schema, X);
    let mut cast = Field::try_from(ArrowField::new(name, DataType::Int32, true)).unwrap();
    cast.id = FieldId::from(X + 1);
    schema.fields.push(cast);
}

fn legacy_cast_x() -> Operation {
    legacy(|schema| cast_x(schema, "x"))
}

fn action_cast_x() -> Operation {
    set(vec![
        Action::DropField(DropField::new(FieldRef::Committed(FieldId::from(X)))),
        Action::AddField(AddField::new(
            0,
            Field::try_from(ArrowField::new("x", DataType::Int32, true)).unwrap(),
        )),
    ])
}

fn alter(field: i32, alter: impl FnOnce(AlterField) -> AlterField) -> Operation {
    set(vec![Action::AlterField(alter(AlterField::new(
        FieldRef::Committed(FieldId::from(field)),
    )))])
}

fn action_drop(field: i32) -> Operation {
    set(vec![Action::DropField(DropField::new(
        FieldRef::Committed(FieldId::from(field)),
    ))])
}

fn build(operation: Operation, indices: Vec<IndexMetadata>) -> lance_core::Result<Manifest> {
    let current = table();
    Transaction::new(current.version, operation, None)
        .build_manifest(Some(&current), indices, "tx.txn", &default_build_config())
        .map(|(manifest, _)| manifest)
}

#[rstest]
#[case::a_legacy_cast(legacy_cast_x(), "change a column's type")]
#[case::a_legacy_cast_and_rename(legacy(|schema| cast_x(schema, "y")), "change a column's type")]
#[case::an_action_cast(action_cast_x(), "change a column's type")]
#[case::a_legacy_tightening(
    legacy(|schema| field_mut(schema, X).nullable = false),
    "make a column non-nullable"
)]
#[case::an_action_tightening(alter(X, |alter| alter.with_nullable(false)), "make a column non-nullable")]
#[case::a_legacy_key_rename(
    legacy(|schema| field_mut(schema, K).name = "key".into()),
    "rename a primary key column"
)]
#[case::an_action_key_rename(alter(K, |alter| alter.with_name("key")), "rename a primary key column")]
#[case::a_legacy_key_drop(legacy(|schema| drop_field(schema, K)), "drop a primary key column")]
#[case::an_action_key_drop(action_drop(K), "drop a primary key column")]
fn test_a_schema_change_a_mem_wal_cannot_take(#[case] change: Operation, #[case] refused: &str) {
    build(change.clone(), vec![]).unwrap();
    let error = build(change, mem_wal()).unwrap_err();
    assert!(
        error.to_string().contains(&format!("cannot {refused}")),
        "{error}"
    );
}

#[rstest]
#[case::a_legacy_drop(legacy(|schema| drop_field(schema, X)))]
#[case::an_action_drop(action_drop(X))]
#[case::a_legacy_rename(legacy(|schema| field_mut(schema, X).name = "y".into()))]
#[case::an_action_rename(alter(X, |alter| alter.with_name("y")))]
#[case::a_legacy_add(legacy(|schema| {
    let mut added = Field::try_from(ArrowField::new("y", DataType::Int32, true)).unwrap();
    added.id = FieldId::from(X + 1);
    schema.fields.push(added);
}))]
#[case::an_action_add(set(vec![Action::AddField(AddField::new(
    0,
    Field::try_from(ArrowField::new("y", DataType::Int32, true)).unwrap(),
))]))]
fn test_a_schema_change_a_mem_wal_takes(#[case] change: Operation) {
    build(change, mem_wal()).unwrap();
}

fn sharded_by_x(version: u64) -> IndexMetadata {
    let details = MemWalIndexDetails {
        sharding_specs: vec![ShardingSpec {
            spec_id: 1,
            fields: vec![ShardingField {
                field_id: "shard".into(),
                source_ids: vec![FieldId::from(X)],
                transform: Some("identity".into()),
                expression: None,
                result_type: "int64".into(),
                parameters: HashMap::new(),
            }],
        }],
        ..Default::default()
    };
    new_mem_wal_index_meta(version, details).unwrap()
}

#[rstest]
#[case::legacy(|old, new| Operation::CreateIndex {
    new_indices: vec![new],
    removed_indices: vec![old],
})]
#[case::action(|old: IndexMetadata, new: IndexMetadata| set(vec![
    Action::RemoveIndexSegment(RemoveIndexSegment::try_new(old.uuid, old.name).unwrap()),
    Action::AddIndexSegment(AddIndexSegment::try_new_unchecked(new.try_into().unwrap()).unwrap()),
]))]
fn test_rewriting_a_mem_wal_with_a_previously_dropped_source(
    #[case] rewrite: fn(IndexMetadata, IndexMetadata) -> Operation,
) {
    // Older writers allowed dropping x while the MemWAL still referenced it.
    let index = sharded_by_x(table().version);
    let current = build(action_drop(X), vec![]).unwrap();
    let replace = |details| {
        let new = new_mem_wal_index_meta(current.version, details).unwrap();
        Transaction::new(current.version, rewrite(index.clone(), new), None).build_manifest(
            Some(&current),
            vec![index.clone()],
            "tx.txn",
            &default_build_config(),
        )
    };

    let mut details = load_mem_wal_index_details(index.clone()).unwrap();
    details.maintain_all_indexes = true;
    replace(details.clone()).unwrap();

    // A replacement cannot introduce a different invalid spec.
    details.sharding_specs[0].fields[0].source_ids = vec![FieldId::from(X + 1)];
    let error = replace(details).unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("missing field id 2"), "{error}");
}

fn replay_error(operation: Operation, current: &Manifest, indices: Vec<IndexMetadata>) -> Error {
    let read = table();
    let error = Transaction::new(read.version, operation, None)
        .build_manifest_with_read_version(
            Some(current),
            indices,
            "tx.txn",
            &default_build_config(),
            Some(ReadVersionState {
                manifest: &read,
                indices: &[],
            }),
        )
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    error
}

#[rstest]
#[case::same_commit(table(), vec![Action::DropField(DropField::new(FieldRef::Committed(FieldId::from(X))))])]
#[case::prior_commit(build(action_drop(X), vec![]).unwrap(), vec![])]
fn test_adding_a_mem_wal_whose_source_was_dropped(
    #[case] current: Manifest,
    #[case] remaining: Vec<Action>,
) {
    let index = sharded_by_x(table().version);
    let mut actions = vec![Action::AddIndexSegment(
        AddIndexSegment::try_new_unchecked(index.try_into().unwrap()).unwrap(),
    )];
    actions.extend(remaining);
    let error = replay_error(set(actions), &current, vec![]);
    assert!(
        error.to_string().contains("MemWAL sharding spec"),
        "{error}"
    );
}

/// A change planned against a version without a MemWAL, landing on one that
/// gained it since.
#[rstest]
#[case::legacy_cast(legacy_cast_x(), "change a column's type")]
#[case::action_cast(action_cast_x(), "change a column's type")]
#[case::legacy_drop(legacy(|schema| drop_field(schema, X)), "drop column 'x'")]
#[case::action_drop(action_drop(X), "drop column 'x'")]
fn test_schema_change_replayed_onto_a_mem_wal(#[case] change: Operation, #[case] refused: &str) {
    let mut current = table();
    current.version = 2;
    let error = replay_error(change, &current, vec![sharded_by_x(current.version)]);
    assert!(
        error.to_string().contains(&format!("cannot {refused}")),
        "{error}"
    );
}
