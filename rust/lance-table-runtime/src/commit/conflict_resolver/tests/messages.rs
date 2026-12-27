// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The wording of an action set's commit conflicts, from the structured
//! verdict alone.

use super::*;
use crate::commit::conflict_resolver::message::{
    named_conflict_message, replay_conflict_message, window_conflict_message,
};
use lance_table::transaction::action::{
    Collision, CompositeOperation, ConfigMap, Conflict, ConflictCause, Part, UserStep,
};

fn read_schema() -> lance_core::datatypes::Schema {
    lance_core::datatypes::Schema::try_from(&Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, true),
    ]))
    .unwrap()
}

fn steps(descriptions: &[&str]) -> CompositeOperation {
    CompositeOperation::new(
        descriptions
            .iter()
            .map(|description| UserStep::new(*description, vec![]))
            .collect(),
    )
}

fn delete() -> Transaction {
    Transaction::new_from_version(
        5,
        Operation::Delete {
            updated_fragments: vec![],
            deleted_fragment_ids: vec![12],
            predicate: "a > 5".into(),
        },
    )
}

fn action_set(description: &str) -> Transaction {
    Transaction::new_from_version(5, Operation::CompositeOperation(steps(&[description])))
}

#[rstest::rstest]
#[case::removed(Part::FieldExists(1), "field 'b' no longer exists")]
#[case::clustering_key(Part::FieldTypeIdentity(1), "the type identity of field 'b' changed")]
fn test_a_window_conflict_names_the_step_the_commit_and_the_field(
    #[case] part: Part,
    #[case] reason: &str,
) {
    let conflict = Conflict {
        steps: vec![0],
        other_steps: 0,
        cause: ConflictCause::Changed(part),
        committed: Some(1),
    };
    let append = action_set("load new rows");
    let delete = delete();

    let message = window_conflict_message(
        &conflict,
        &Operation::CompositeOperation(steps(&["add column 'embedding'"])),
        &read_schema(),
        &[(6, &append), (7, &delete)],
    );

    assert_eq!(
        message,
        format!(
            "Commit conflict with a concurrent Delete (version 7) in step \"add column 'embedding'\": \
         {reason}. Retry the operation."
        )
    );
}

#[rstest::rstest]
#[case::index_over_group_fields(
    Collision::IndexOverGroupFields,
    "an index was written over fields a column group is re-homing"
)]
#[case::group_fields_changed(
    Collision::GroupFieldsChanged,
    "a column group added, removed, or re-homed fields the index covers"
)]
fn test_a_window_conflict_names_a_group_shared_field_collision(
    #[case] collision: Collision,
    #[case] reason: &str,
) {
    let conflict = Conflict {
        steps: vec![0],
        other_steps: 0,
        cause: ConflictCause::Collision(collision),
        committed: Some(0),
    };
    let committed = action_set("index a");

    let message = window_conflict_message(
        &conflict,
        &Operation::CompositeOperation(steps(&["update group"])),
        &read_schema(),
        &[(6, &committed)],
    );

    assert_eq!(
        message,
        format!(
            "Commit conflict with a concurrent step \"index a\" (version 6) in step \"update \
             group\": {reason}. Retry the operation."
        )
    );
}

#[test]
fn test_a_window_conflict_names_a_concurrent_step() {
    let conflict = Conflict {
        steps: vec![0],
        other_steps: 0,
        cause: ConflictCause::Changed(Part::Deletions(12)),
        committed: Some(0),
    };
    let theirs = action_set("delete duplicates");

    let message = window_conflict_message(
        &conflict,
        &Operation::CompositeOperation(steps(&["compact"])),
        &read_schema(),
        &[(7, &theirs)],
    );

    assert_eq!(
        message,
        "Commit conflict with a concurrent step \"delete duplicates\" (version 7) in step \
         \"compact\": the deletion file of fragment 12 changed. Retry the operation."
    );
}

/// Several steps, one without a description, others conflicting for causes
/// not given, and a conflict no one commit can be blamed for.
#[test]
fn test_a_window_conflict_names_several_steps_and_a_range_of_commits() {
    let conflict = Conflict {
        steps: vec![0, 1, 3, 4, 5],
        other_steps: 2,
        cause: ConflictCause::Changed(Part::MapEntry {
            map: ConfigMap::Config,
            key: "owner".into(),
        }),
        committed: None,
    };
    let (six, seven, eight) = (delete(), delete(), delete());

    let message = window_conflict_message(
        &conflict,
        &Operation::CompositeOperation(steps(&[
            "add column 'a'",
            "",
            "x",
            "add column 'b'",
            "y",
            "z",
        ])),
        &read_schema(),
        &[(6, &six), (7, &seven), (8, &eight)],
    );

    assert_eq!(
        message,
        "Commit conflict with concurrent commits (versions 6–8) in step \"add column 'a'\", step \
         2, step \"add column 'b'\" and 2 more: config key 'owner' changed. 2 other steps also \
         conflict. Retry the operation."
    );
}

#[test]
fn test_a_replay_conflict_lists_a_few_of_the_commits() {
    let theirs = action_set("add column 'b'");
    let delete = delete();
    let commits: Vec<(u64, &Transaction)> = vec![
        (6, &delete),
        (7, &theirs),
        (8, &delete),
        (9, &delete),
        (10, &delete),
    ];

    let message = replay_conflict_message(
        Some(0),
        &steps(&["add column 'embedding'"]),
        &commits,
        &lance_core::Error::invalid_input("field 'b' no longer exists"),
    );

    assert_eq!(
        message,
        "Commit conflict with concurrent commits (version 6 Delete, version 7 step \"add column \
         'b'\", version 8 Delete and 2 more) in step \"add column 'embedding'\": field 'b' no \
         longer exists. Retry the operation."
    );
}

/// A named operation over an action set names the action set's step.
#[test]
fn test_a_named_operation_names_the_concurrent_step() {
    let theirs = action_set("add column 'b'");

    let message = named_conflict_message(&delete().operation, &theirs, 7);

    assert_eq!(
        message,
        "Commit conflict with a concurrent step \"add column 'b'\" (version 7) in this Delete. \
         Retry the operation."
    );
}

/// Which of a concurrent action set's steps collided is not known, so it is
/// named by its size rather than by guessing at its steps.
#[test]
fn test_a_named_operation_counts_the_steps_of_a_concurrent_action_set() {
    let theirs = Transaction::new_from_version(
        5,
        Operation::CompositeOperation(steps(&["add column 'b'", "", "c", "d"])),
    );

    let message = named_conflict_message(&delete().operation, &theirs, 7);

    assert_eq!(
        message,
        "Commit conflict with a concurrent operation of 4 steps (version 7) in this Delete. Retry \
         the operation."
    );
}

/// A conflict of the whole operation, such as a concurrent overwrite, names
/// the operation rather than its first steps.
#[test]
fn test_a_whole_operation_conflict_names_no_steps() {
    let conflict = Conflict {
        steps: vec![],
        other_steps: 0,
        cause: ConflictCause::TableReset,
        committed: Some(0),
    };
    let delete = delete();

    let message = window_conflict_message(
        &conflict,
        &Operation::CompositeOperation(steps(&["a", "b", "c", "d"])),
        &read_schema(),
        &[(7, &delete)],
    );

    assert_eq!(
        message,
        "Commit conflict with a concurrent Delete (version 7) in this operation: the table was \
         overwritten. Retry the operation."
    );
}

/// A named operation has no steps, so a conflict it meets over an action set
/// names the whole operation.
#[test]
fn test_a_named_operations_window_conflict_names_the_operation() {
    let conflict = Conflict {
        steps: vec![],
        other_steps: 0,
        cause: ConflictCause::Changed(Part::Deletions(12)),
        committed: Some(0),
    };
    let theirs = action_set("delete duplicates");

    let message = window_conflict_message(
        &conflict,
        &delete().operation,
        &read_schema(),
        &[(7, &theirs)],
    );

    assert_eq!(
        message,
        "Commit conflict with a concurrent step \"delete duplicates\" (version 7) in this \
         Delete: the deletion file of fragment 12 changed. Retry the operation."
    );
}

/// A rejection of the manifest the steps built together names no step.
#[test]
fn test_a_replay_conflict_without_a_step_names_the_operation() {
    let delete = delete();

    let message = replay_conflict_message(
        None,
        &steps(&["a", "b"]),
        &[(6, &delete)],
        &lance_core::Error::invalid_input("the primary key no longer holds"),
    );

    assert_eq!(
        message,
        "Commit conflict with concurrent commits (version 6 Delete) in this operation: the \
         primary key no longer holds. Retry the operation."
    );
}

/// A column-group conflict says which part of the group state changed, without
/// naming actions or footprint parts to the user.
#[rstest::rstest]
#[case::group_set(Part::ColumnGroupSet, "the column groups changed")]
#[case::group_name(Part::ColumnGroupName, "a column-group name or version changed")]
#[case::group_definition(Part::ColumnGroupDefinition(0), "column group 0 changed")]
#[case::group_data(
    Part::ColumnGroupData(0),
    "the data or index state of column group 0 changed"
)]
#[case::group_field_data(
    Part::ColumnGroupFieldData(1),
    "the data of field 'b' that is joining a column group changed"
)]
fn test_a_window_conflict_names_the_column_group_state_that_changed(
    #[case] part: Part,
    #[case] reason: &str,
) {
    let conflict = Conflict {
        steps: vec![0],
        other_steps: 0,
        cause: ConflictCause::Changed(part),
        committed: Some(0),
    };
    let theirs = action_set("define column group");
    let message = window_conflict_message(
        &conflict,
        &Operation::CompositeOperation(steps(&["add column group"])),
        &read_schema(),
        &[(7, &theirs)],
    );
    assert_eq!(
        message,
        format!(
            "Commit conflict with a concurrent step \"define column group\" (version 7) in step \
             \"add column group\": {reason}. Retry the operation."
        )
    );
}
