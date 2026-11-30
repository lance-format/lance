// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The wording of an action set's commit conflicts.
//!
//! These messages reach end users, who know the steps they took
//! ([`UserStep::description`](lance_table::transaction::action::UserStep))
//! but not the actions those steps became. So a message names steps, the
//! concurrent commit by its operation or step, and what collided in terms of
//! fields, fragments, and indices, never an action or a footprint part.

use lance_core::datatypes::Schema;
use lance_table::transaction::action::{
    Collision, CompositeOperation, ConfigMap, Conflict, ConflictCause, Part,
};
use lance_table::transaction::{Operation, Transaction};

/// How many concurrent commits a replay conflict lists before saying how
/// many more there were.
const LISTED_COMMITS: usize = 3;

/// The message for `conflict`, which `ours` met against `committed`, the
/// transactions committed since it read in version order, the ones the
/// conflict's attribution indexes. Field names come from `read_schema`, the
/// schema `ours` was written against.
pub fn window_conflict_message(
    conflict: &Conflict,
    ours: &CompositeOperation,
    read_schema: &Schema,
    committed: &[(u64, &Transaction)],
) -> String {
    let steps = Steps::named(ours, &conflict.steps, conflict.more_steps);
    let attribution = conflict.committed.or_else(|| {
        (committed.len() == 1).then_some(lance_table::transaction::action::Attribution {
            index: 0,
            step: None,
        })
    });
    let theirs = match attribution.and_then(|theirs| Some((theirs, committed.get(theirs.index)?))) {
        Some((attribution, (version, transaction))) => format!(
            "{} (version {version})",
            concurrent(transaction, attribution.step)
        ),
        None => match (committed.first(), committed.last()) {
            (Some((first, _)), Some((last, _))) => format!("commits in versions {first}–{last}"),
            _ => "concurrent commits".to_string(),
        },
    };
    let verb = if steps.plural() {
        "conflict"
    } else {
        "conflicts"
    };
    format!(
        "Commit conflict: {steps} {verb} with {theirs}: {}. Retry the operation.",
        cause_sentence(&conflict.cause, read_schema, steps.subject())
    )
}

/// The message for a named operation, `ours`, that conflicts with
/// `theirs`, an action set committed as `version`. What the named operation
/// touched cannot be stated, so there is no cause to give.
pub fn named_conflict_message(ours: &Operation, theirs: &Transaction, version: u64) -> String {
    format!(
        "Commit conflict: this {} conflicts with {} (version {version}). Retry the operation.",
        ours.name(),
        concurrent(theirs, None)
    )
}

/// The message for an action set that applied to the version it read but
/// was rejected, with `reason`, at the latest, after `commits` landed in
/// between. `step` is the one being applied, or `None` when the manifest the
/// steps built together was rejected.
pub fn replay_conflict_message(
    step: Option<usize>,
    ours: &CompositeOperation,
    commits: &[(u64, &Transaction)],
    reason: &str,
) -> String {
    let steps = match step {
        Some(step) => Steps::named(ours, &[step], 0),
        None => Steps::named(ours, &[], 0),
    };
    let mut listed = commits
        .iter()
        .take(LISTED_COMMITS)
        .map(|(version, transaction)| format!("version {version} {}", commit_label(transaction)))
        .collect::<Vec<_>>()
        .join(", ");
    if commits.len() > LISTED_COMMITS {
        listed.push_str(&format!(" and {} more", commits.len() - LISTED_COMMITS));
    }
    let verb = if steps.plural() {
        "no longer apply"
    } else {
        "no longer applies"
    };
    format!(
        "Commit conflict: {steps} {verb} after concurrent commits ({listed}): {}. Retry the \
         operation.",
        reason.trim_end_matches('.')
    )
}

/// Some steps of an action set, as a message names them.
struct Steps<'a> {
    operation: &'a CompositeOperation,
    indices: Vec<usize>,
    more: usize,
}

impl<'a> Steps<'a> {
    /// `indices` of `operation`'s steps, and `more` besides. With no indices,
    /// the whole operation: its first steps, and how many more it has.
    fn named(operation: &'a CompositeOperation, indices: &[usize], more: usize) -> Self {
        if indices.is_empty() {
            let named = operation.steps.len().min(Conflict::MAX_STEPS);
            return Self {
                operation,
                indices: (0..named).collect(),
                more: operation.steps.len() - named,
            };
        }
        Self {
            operation,
            indices: indices.to_vec(),
            more,
        }
    }

    fn plural(&self) -> bool {
        self.indices.len() + self.more > 1
    }

    /// How a cause refers back to these steps.
    fn subject(&self) -> Subject {
        if self.plural() {
            Subject::Plural
        } else {
            Subject::Singular
        }
    }
}

impl std::fmt::Display for Steps<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if !self.plural() {
            return match self.indices.first() {
                Some(index) => write!(f, "{}", step_label(self.operation, *index)),
                None => write!(f, "this operation"),
            };
        }
        let labels: Vec<String> = self
            .indices
            .iter()
            .map(|index| match description(self.operation, *index) {
                Some(description) => format!("\"{description}\""),
                None => format!(
                    "an unnamed step ({} of {})",
                    index + 1,
                    self.operation.steps.len()
                ),
            })
            .collect();
        write!(f, "steps ")?;
        if self.more > 0 {
            write!(f, "{} and {} more", labels.join(", "), self.more)
        } else {
            match labels.split_last() {
                Some((last, [])) => write!(f, "{last}"),
                Some((last, rest)) => write!(f, "{} and {last}", rest.join(", ")),
                None => Ok(()),
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Subject {
    Singular,
    Plural,
}

impl Subject {
    fn noun(self) -> &'static str {
        match self {
            Self::Singular => "this step",
            Self::Plural => "these steps",
        }
    }

    /// `verb`, agreeing with the subject: `write` or `writes`.
    fn verb(self, verb: &str) -> String {
        match self {
            Self::Singular => format!("{verb}s"),
            Self::Plural => verb.to_string(),
        }
    }

    /// The subject followed by `verb`, agreeing with it.
    fn does(self, verb: &str) -> String {
        format!("{} {}", self.noun(), self.verb(verb))
    }
}

fn description(operation: &CompositeOperation, index: usize) -> Option<&str> {
    operation
        .steps
        .get(index)
        .map(|step| step.description.as_str())
        .filter(|description| !description.is_empty())
}

/// One step: `step "add column 'a'"`, or `step 2 of 5` when it has no
/// description.
fn step_label(operation: &CompositeOperation, index: usize) -> String {
    match description(operation, index) {
        Some(description) => format!("step \"{description}\""),
        None => format!("step {} of {}", index + 1, operation.steps.len()),
    }
}

/// A concurrent commit: an action set by the step that collided when that is
/// known, else by its steps; anything else by its operation.
fn concurrent(transaction: &Transaction, step: Option<usize>) -> String {
    match &transaction.operation {
        Operation::CompositeOperation(operation) => {
            let steps = match step {
                Some(step) => Steps::named(operation, &[step], 0),
                None => Steps::named(operation, &[], 0),
            };
            if steps.plural() {
                format!("concurrent {steps}")
            } else {
                format!("a concurrent {steps}")
            }
        }
        operation => format!("a concurrent {}", operation.name()),
    }
}

/// A commit in a list: its operation, or its step's description.
fn commit_label(transaction: &Transaction) -> String {
    match &transaction.operation {
        Operation::CompositeOperation(operation) if operation.steps.len() == 1 => {
            match description(operation, 0) {
                Some(description) => format!("\"{description}\""),
                None => "step 1 of 1".to_string(),
            }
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
fn cause_sentence(cause: &ConflictCause, schema: &Schema, subject: Subject) -> String {
    match cause {
        ConflictCause::Changed(part) => match part {
            Part::FragmentExists(fragment) => format!("fragment {fragment} was removed"),
            Part::DataFiles(fragment) => {
                format!("the data files of fragment {fragment} were replaced")
            }
            Part::Overlays(fragment) => format!("values in fragment {fragment} were updated"),
            Part::RowVersions(fragment) => {
                format!("the row versions of fragment {fragment} changed")
            }
            Part::Deletions(fragment) => format!(
                "rows were removed from fragment {fragment}, which {}",
                subject.does("write")
            ),
            Part::FieldData {
                fragment,
                field: id,
            } => format!(
                "{} was rewritten in fragment {fragment}",
                field(schema, *id)
            ),
            Part::IndexedFieldData {
                fragment,
                field: id,
            } => format!(
                "{}, which {}, was rewritten in fragment {fragment}",
                field(schema, *id),
                subject.does("index")
            ),
            Part::Cells {
                fragment,
                field: id,
            } => format!(
                "values of {} in fragment {fragment} changed",
                field(schema, *id)
            ),
            Part::FieldExists(id) => format!("{} no longer exists", field(schema, *id)),
            Part::FieldDefinition(id) => format!("{} was altered", field(schema, *id)),
            Part::NewRowSchema => "a field was added or made required".to_string(),
            Part::MapEntry {
                map: ConfigMap::Field(id),
                key,
            } => format!("metadata key '{key}' of {} was changed", field(schema, *id)),
            Part::MapEntry { map, key } => {
                format!("{} key '{key}' was changed", map_name(schema, map))
            }
            Part::Map(map) => format!("the {} was replaced", map_name(schema, map)),
            Part::BaseName(name) => format!("a base named '{name}' was added"),
            Part::BaseLocation(path) => format!("a base at '{path}' was added"),
        },
        ConflictCause::Collision(collision) => match collision {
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
            Collision::RowsMoved(fragment) => format!(
                "rows were moved out of fragment {fragment}, which {}",
                subject.does("write")
            ),
            Collision::RowIdsReused => "rows were added with some of the same row ids".to_string(),
            Collision::IndexWritten(name) => format!("index '{name}' was changed"),
            Collision::IndexSegmentEdited(_) => format!(
                "an index segment {} was also changed",
                subject.does("change")
            ),
            Collision::OverlaySuperseded {
                fragment,
                field: id,
            } => format!(
                "{} was rewritten in fragment {fragment}, which discards the values {}",
                field(schema, *id),
                subject.does("write")
            ),
        },
        ConflictCause::Unstated => format!(
            "what {} cannot be checked against concurrent commits",
            subject.does("change")
        ),
        ConflictCause::CommittedUnstated => {
            format!(
                "what it changed cannot be checked against {}",
                subject.noun()
            )
        }
        ConflictCause::TableReset => "the table was overwritten".to_string(),
    }
}
