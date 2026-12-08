// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The wording of an action set's commit conflicts, from the structured
//! verdict alone.

use super::*;
use crate::commit::conflict_resolver::message::{
    named_conflict_message, replay_conflict_message, window_conflict_message,
};
use lance_table::transaction::action::{
    CompositeOperation, ConfigMap, Conflict, ConflictCause, Part, UserStep,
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

#[test]
fn test_a_window_conflict_names_the_step_the_commit_and_the_field() {
    let conflict = Conflict {
        steps: vec![0],
        more_steps: 0,
        cause: ConflictCause::Changed(Part::FieldExists(1)),
        committed: Some(1),
    };
    let append = action_set("load new rows");
    let delete = delete();

    let message = window_conflict_message(
        &conflict,
        &steps(&["add column 'embedding'"]),
        &read_schema(),
        &[(6, &append), (7, &delete)],
    );

    assert_eq!(
        message,
        "Commit conflict: step \"add column 'embedding'\" conflicts with a concurrent Delete \
         (version 7): field 'b' no longer exists. Retry the operation."
    );
}

#[test]
fn test_a_window_conflict_names_a_concurrent_step() {
    let conflict = Conflict {
        steps: vec![0],
        more_steps: 0,
        cause: ConflictCause::Changed(Part::Deletions(12)),
        committed: Some(0),
    };
    let theirs = action_set("delete duplicates");

    let message = window_conflict_message(
        &conflict,
        &steps(&["compact"]),
        &read_schema(),
        &[(7, &theirs)],
    );

    assert_eq!(
        message,
        "Commit conflict: step \"compact\" conflicts with a concurrent step \"delete duplicates\" \
         (version 7): rows were removed from fragment 12, which this step writes. Retry the \
         operation."
    );
}

/// Several steps, one without a description, and a conflict no one commit
/// can be blamed for.
#[test]
fn test_a_window_conflict_names_several_steps_and_a_range_of_commits() {
    let conflict = Conflict {
        steps: vec![0, 1, 3],
        more_steps: 2,
        cause: ConflictCause::Changed(Part::MapEntry {
            map: ConfigMap::Config,
            key: "owner".into(),
        }),
        committed: None,
    };
    let (six, seven, eight) = (delete(), delete(), delete());

    let message = window_conflict_message(
        &conflict,
        &steps(&["add column 'a'", "", "x", "add column 'b'", "y", "z"]),
        &read_schema(),
        &[(6, &six), (7, &seven), (8, &eight)],
    );

    assert_eq!(
        message,
        "Commit conflict: steps \"add column 'a'\", an unnamed step (2 of 6), \"add column 'b'\" \
         and 2 more conflict with concurrent commits in versions 6–8: config key 'owner' was \
         changed. Retry the operation."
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
        "field 'b' no longer exists",
    );

    assert_eq!(
        message,
        "Commit conflict: step \"add column 'embedding'\" no longer applies after concurrent \
         commits (version 6 Delete, version 7 \"add column 'b'\", version 8 Delete and 2 more): \
         field 'b' no longer exists. Retry the operation."
    );
}

/// A named operation over an action set names the action set's step.
#[test]
fn test_a_named_operation_names_the_concurrent_step() {
    let theirs = action_set("add column 'b'");

    let message = named_conflict_message(&delete().operation, &theirs, 7);

    assert_eq!(
        message,
        "Commit conflict: this Delete conflicts with a concurrent step \"add column 'b'\" \
         (version 7). Retry the operation."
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
        "Commit conflict: this Delete conflicts with a concurrent operation of 4 steps \
         (version 7). Retry the operation."
    );
}

/// A conflict of the whole operation, such as a concurrent overwrite, names
/// the operation rather than its first steps.
#[test]
fn test_a_whole_operation_conflict_names_no_steps() {
    let conflict = Conflict {
        steps: vec![],
        more_steps: 0,
        cause: ConflictCause::TableReset,
        committed: Some(0),
    };
    let delete = delete();

    let message = window_conflict_message(
        &conflict,
        &steps(&["a", "b", "c", "d"]),
        &read_schema(),
        &[(7, &delete)],
    );

    assert_eq!(
        message,
        "Commit conflict: this operation conflicts with a concurrent Delete (version 7): the \
         table was overwritten. Retry the operation."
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
        "the primary key no longer holds",
    );

    assert_eq!(
        message,
        "Commit conflict: this operation no longer applies after concurrent commits (version 6 \
         Delete): the primary key no longer holds. Retry the operation."
    );
}
