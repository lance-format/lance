// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The schema changes a table with a MemWAL attached cannot take, refused as
//! the manifest is built: a commit planned before the MemWAL was attached and
//! replayed onto a version with one is refused too, whatever planned it.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_core::datatypes::{Field, LANCE_UNENFORCED_PRIMARY_KEY, Schema};
use rstest::rstest;

use crate::format::{DataStorageFormat, IndexMetadata, Manifest};
use crate::system_index::mem_wal::{MemWalIndexDetails, new_mem_wal_index_meta};
use crate::transaction::action::{
    Action, AddField, AlterField, CompositeOperation, DropField, FieldRef, UserStep,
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
    schema.fields.retain(|field| field.id != id);
}

/// `x` replaced by a new field of another type, named `name`.
fn cast_x(schema: &mut Schema, name: &str) {
    drop_field(schema, X);
    let mut cast = Field::try_from(ArrowField::new(name, DataType::Int32, true)).unwrap();
    cast.id = X + 1;
    schema.fields.push(cast);
}

fn legacy_cast_x() -> Operation {
    legacy(|schema| cast_x(schema, "x"))
}

fn action_cast_x() -> Operation {
    set(vec![
        Action::DropField(DropField::new(FieldRef::Committed(X))),
        Action::AddField(AddField::new(
            0,
            Field::try_from(ArrowField::new("x", DataType::Int32, true)).unwrap(),
        )),
    ])
}

fn alter(field: i32, alter: impl FnOnce(AlterField) -> AlterField) -> Operation {
    set(vec![Action::AlterField(alter(AlterField::new(
        FieldRef::Committed(field),
    )))])
}

fn action_drop(field: i32) -> Operation {
    set(vec![Action::DropField(DropField::new(
        FieldRef::Committed(field),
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
    added.id = X + 1;
    schema.fields.push(added);
}))]
#[case::an_action_add(set(vec![Action::AddField(AddField::new(
    0,
    Field::try_from(ArrowField::new("y", DataType::Int32, true)).unwrap(),
))]))]
fn test_a_schema_change_a_mem_wal_takes(#[case] change: Operation) {
    build(change, mem_wal()).unwrap();
}

/// A cast planned against a version without a MemWAL, landing on one that
/// gained it since.
#[rstest]
#[case::legacy(legacy_cast_x())]
#[case::action_set(action_cast_x())]
fn test_a_cast_replayed_onto_a_mem_wal(#[case] cast: Operation) {
    let read = table();
    let mut current = table();
    current.version = 2;
    let error = Transaction::new(read.version, cast, None)
        .build_manifest_with_read_version(
            Some(&current),
            mem_wal(),
            "tx.txn",
            &default_build_config(),
            Some(ReadVersionState {
                manifest: &read,
                indices: &[],
            }),
        )
        .unwrap_err();
    assert!(
        error.to_string().contains("cannot change a column's type"),
        "{error}"
    );
}
