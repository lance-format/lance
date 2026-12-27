// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The wording of an action set's commit conflicts.
//!
//! These messages reach end users, who know the steps they took
//! ([`UserStep::description`](lance_table::transaction::action::UserStep))
//! but not the actions those steps became. So a message names steps, the
//! concurrent commit by its operation or step, and what collided in terms of
//! fields, fragments, and indices, never an action or a footprint part.
//!
//! A changed part is known only by comparing two manifests, so its wording
//! says what differs, not what event made it differ.

use lance_core::Error;
use lance_core::datatypes::Schema;
use lance_table::transaction::action::{
    Collision, CompositeOperation, ConfigMap, Conflict, ConflictCause, Part,
};
use lance_table::transaction::{Operation, Transaction};

/// How many concurrent commits a replay conflict lists before saying how
/// many more there were.
const LISTED_COMMITS: usize = 3;

/// How many conflicting steps a message names before saying how many more
/// there were.
const NAMED_STEPS: usize = 3;

/// The message for `conflict`, which `ours` met against `committed`, the
/// transactions committed since it read in version order. Field names come
/// from `read_schema`, the schema `ours` was written against.
pub fn window_conflict_message(
    conflict: &Conflict,
    ours: &Operation,
    read_schema: &Schema,
    committed: &[(u64, &Transaction)],
) -> String {
    let theirs = match conflict.committed.and_then(|index| committed.get(index)) {
        Some((version, transaction)) => {
            format!("a concurrent {} (version {version})", label(transaction))
        }
        None => match (committed.first(), committed.last()) {
            (Some((first, _)), Some((last, _))) => {
                format!("concurrent commits (versions {first}–{last})")
            }
            _ => "concurrent commits".to_string(),
        },
    };
    let others = match conflict.other_steps {
        0 => String::new(),
        1 => " 1 other step also conflicts.".to_string(),
        count => format!(" {count} other steps also conflict."),
    };
    let ours = match ours {
        Operation::CompositeOperation(ours) => steps(ours, &conflict.steps),
        named => format!("this {}", named.name()),
    };
    format!(
        "Commit conflict with {theirs} in {ours}: {}.{others} Retry the operation.",
        cause_clause(&conflict.cause, read_schema)
    )
}

/// The message for a named operation, `ours`, that conflicts with
/// `theirs`, an action set committed as `version`, without a cause to give:
/// what the named operation touches cannot be stated, or the pair was
/// checked without the window that would say what changed.
pub fn named_conflict_message(ours: &Operation, theirs: &Transaction, version: u64) -> String {
    format!(
        "Commit conflict with a concurrent {} (version {version}) in this {}. Retry the \
         operation.",
        label(theirs),
        ours.name()
    )
}

/// The message for an action set that applied to the version it read but
/// was `rejected` at the latest, after `commits` landed in between. `step` is
/// the one being applied, or `None` when the manifest the steps built
/// together was rejected.
pub fn replay_conflict_message(
    step: Option<usize>,
    ours: &CompositeOperation,
    commits: &[(u64, &Transaction)],
    rejected: &Error,
) -> String {
    // The variant's own prefix and location mean nothing to a user.
    let reason = match rejected {
        Error::InvalidInput { source, .. } => source.to_string(),
        Error::Schema { message, .. } => message.clone(),
        other => other.to_string(),
    };
    let mut listed = commits
        .iter()
        .take(LISTED_COMMITS)
        .map(|(version, transaction)| format!("version {version} {}", label(transaction)))
        .collect::<Vec<_>>()
        .join(", ");
    if commits.len() > LISTED_COMMITS {
        listed.push_str(&format!(" and {} more", commits.len() - LISTED_COMMITS));
    }
    format!(
        "Commit conflict with concurrent commits ({listed}) in {}: {}. Retry the operation.",
        steps(ours, step.as_slice()),
        reason.trim_end_matches('.')
    )
}

/// `indices` of `operation`'s steps, the first [`NAMED_STEPS`] named and the
/// rest counted. With no indices, the whole operation.
fn steps(operation: &CompositeOperation, indices: &[usize]) -> String {
    if indices.is_empty() {
        return "this operation".to_string();
    }
    let named = indices.len().min(NAMED_STEPS);
    let mut listed = indices[..named]
        .iter()
        .map(|index| step_label(operation, *index))
        .collect::<Vec<_>>()
        .join(", ");
    if indices.len() > named {
        listed.push_str(&format!(" and {} more", indices.len() - named));
    }
    listed
}

/// One step: `step "add column 'a'"`, or `step 2` when it has no description.
fn step_label(operation: &CompositeOperation, index: usize) -> String {
    match operation
        .steps
        .get(index)
        .map(|step| step.description.as_str())
        .filter(|description| !description.is_empty())
    {
        Some(description) => format!("step \"{description}\""),
        None => format!("step {}", index + 1),
    }
}

/// A committed transaction: its operation, its one step, or its size.
fn label(transaction: &Transaction) -> String {
    match &transaction.operation {
        Operation::CompositeOperation(operation) if operation.steps.len() == 1 => {
            step_label(operation, 0)
        }
        Operation::CompositeOperation(operation) => {
            format!("operation of {} steps", operation.steps.len())
        }
        operation => operation.name().to_string(),
    }
}

fn field(schema: &Schema, id: i32) -> String {
    match schema.field_path(id) {
        Ok(path) => format!("field '{path}'"),
        Err(_) => format!("field {id}"),
    }
}

fn map_name(schema: &Schema, map: &ConfigMap) -> String {
    match map {
        ConfigMap::Config => "config".to_string(),
        ConfigMap::TableMetadata => "table metadata".to_string(),
        ConfigMap::SchemaMetadata => "schema metadata".to_string(),
        ConfigMap::Field(id) => format!("metadata of {}", field(schema, *id)),
    }
}

/// What collided, as one clause.
fn cause_clause(cause: &ConflictCause, schema: &Schema) -> String {
    match cause {
        ConflictCause::Changed(part) => match part {
            Part::FragmentExists(fragment) => format!("fragment {fragment} was removed"),
            Part::DataFiles(fragment) => format!("the data files of fragment {fragment} changed"),
            Part::Overlays(fragment) => {
                format!("the overlay files of fragment {fragment} changed")
            }
            Part::RowVersions(fragment) => {
                format!("the row versions of fragment {fragment} changed")
            }
            Part::Deletions(fragment) => {
                format!("the deletion file of fragment {fragment} changed")
            }
            Part::FieldData {
                fragment,
                field: id,
            }
            | Part::Cells {
                fragment,
                field: id,
            } => format!(
                "the data of {} in fragment {fragment} changed",
                field(schema, *id)
            ),
            Part::IndexedFieldData {
                fragment,
                field: id,
            } => format!(
                "the data indexed for {} in fragment {fragment} changed",
                field(schema, *id)
            ),
            Part::FieldExists(id) => format!("{} no longer exists", field(schema, *id)),
            Part::FieldDefinition(id) => {
                format!("the definition of {} changed", field(schema, *id))
            }
            Part::FieldTypeIdentity(id) => {
                format!("the type identity of {} changed", field(schema, *id))
            }
            Part::NewRowSchema => "a field was added or made required".to_string(),
            Part::Schema => "the schema changed".to_string(),
            Part::Fragments => "the fragments changed".to_string(),
            Part::MapEntry {
                map: ConfigMap::Field(id),
                key,
            } => format!("metadata key '{key}' of {} changed", field(schema, *id)),
            Part::MapEntry { map, key } => {
                format!("{} key '{key}' changed", map_name(schema, map))
            }
            Part::Map(map) => format!("the {} changed", map_name(schema, map)),
            Part::BaseName(name) => format!("a base named '{name}' was added"),
            Part::BaseLocation(path) => format!("a base at '{path}' was added"),
            Part::ColumnGroupSet => "the column groups changed".to_string(),
            Part::ColumnGroupName => "a column-group name or version changed".to_string(),
            Part::ColumnGroupDefinition(group_id) => {
                format!("column group {group_id} changed")
            }
            Part::ColumnGroupData(group_id) => {
                format!("the data or index state of column group {group_id} changed")
            }
            Part::ColumnGroupFieldData(field_id) => {
                format!(
                    "the data of {} that is joining a column group changed",
                    field(schema, *field_id)
                )
            }
        },
        ConflictCause::Collision(collision) => match collision {
            Collision::SchemaChanged => {
                "the schema changed since clustering keys were read with reusable field IDs"
                    .to_string()
            }
            Collision::RowsInserted => "rows were inserted".to_string(),
            Collision::ValuesWritten(id) => {
                format!("values were written to {}", field(schema, *id))
            }
            Collision::KeysInserted(fields) => format!(
                "rows were inserted that may repeat a key in {}",
                fields
                    .iter()
                    .map(|id| field(schema, *id))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Collision::RowsMoved(fragment) => format!("rows were moved out of fragment {fragment}"),
            Collision::IndexCoverageAdded => {
                "an index was written that may cover the moved rows".to_string()
            }
            Collision::RowIdsReused => "rows were added with some of the same row ids".to_string(),
            Collision::IndexWritten(name) => format!("index '{name}' was changed"),
            Collision::IndexOverGroupFields => {
                "an index was written over fields a column group is re-homing".to_string()
            }
            Collision::GroupFieldsChanged => {
                "a column group added, removed, or re-homed fields the index covers".to_string()
            }
            Collision::IndexSegmentEdited(_) => "the same index segment was changed".to_string(),
            Collision::OverlaySuperseded {
                fragment,
                field: id,
            } => format!(
                "{} was rewritten in fragment {fragment}, discarding updates to it",
                field(schema, *id)
            ),
            Collision::FieldReplaced(id) => {
                format!("{} was replaced by a new field", field(schema, *id))
            }
            Collision::FieldsRedefined => "a column was dropped or altered".to_string(),
        },
        ConflictCause::Unstated => {
            "the changes of this step cannot be checked against concurrent commits".to_string()
        }
        ConflictCause::CommittedUnstated => {
            "the changes of the concurrent commit cannot be checked".to_string()
        }
        ConflictCause::TableReset => "the table was overwritten".to_string(),
    }
}
