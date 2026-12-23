// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Property test: rebasing a transaction over concurrent commits must do what
//! planning it again on the latest version would do.
//!
//! Each case has a *pending* transaction and 1 to 3 *committed* ones. All are
//! random lists of steps: append, delete, update, or change a column.
//!
//! ```text
//! base version --- committed transactions ---> latest version
//!      |                                            |
//!      | plan the pending steps                     | plan the same steps again
//!      v                                            v
//!   actions --- rebase: conflict check, apply --> compare with this result
//! ```
//!
//! - *Plan*: resolve the names in each step to fields of one version, and turn
//!   the steps into actions ([`StagedChanges`]).
//! - *Rebase*: what the commit loop does with those actions when the table has
//!   moved on. It checks them for conflicts ([`Footprint::check`]), then applies
//!   them to the latest version.
//! - The rebase *lands* if it gives a new version, and *conflicts* if either
//!   part rejects it.
//!
//! # What is checked
//!
//! 1. **If the rebase lands, planning again must give the same table.** If
//!    not, the commit lost or corrupted a change, and the test fails.
//!
//!    Example: the pending update moves all 100 rows of fragment 0 to a new
//!    fragment, and a committed delete removes one of them. Landing would give
//!    a new fragment of 100 rows, but planning again gives 99. The deleted row
//!    would come back, so the update must conflict.
//!
//! 2. **If the rebase conflicts, planning again must fail or resolve to
//!    different fields.** If not, the conflict was not needed: a *false
//!    conflict*. The test fails unless its cause is on the list in [`Outcome`].
//!
//!    Example of a needed conflict: a pending update of `a` copies `b`, `c` and
//!    `s` to the new fragment, and a commit drops `c`. Planning again copies
//!    only `b` and `s`.
//!
//!    Example of a false conflict: the pending transaction drops `b`, and a
//!    commit renames `b` to `e`. Planning again drops the same column.
//!
//! 3. **In both of the tables compared, a column has only values written for
//!    that column, and a required column has values in every fragment.**
//!
//! An append is the one exception to resolving to the same fields: it lands
//! without the columns that were dropped.
//!
//! [`Outcome`] also lists the known bugs, which break property 1.
//!
//! # How two tables are compared
//!
//! There is no real data. [`TableState`] lists what a reader would see: the
//! columns, and for each fragment its row count, its deletion file, and which
//! step wrote the values of each column. Two tables are the same if these are
//! equal. Field and fragment ids are not compared.
//!
//! # How a column is identified
//!
//! Lance identifies a column by its field id. That is not enough to check the
//! result here, because by default the id of a dropped column can be given to a
//! new one, and mistaking one for the other is a bug this test looks for. So
//! the test gives every column a *column tag*: a string in the field's metadata
//! that is set when the column is created, survives a rename, and is never
//! reused. Only the test reads it. The conflict check does not.
//!
//! For example, `c` has field id 5 and tag `c`. After a commit drops `c` and
//! adds a new column `c`, the new one also has field id 5, but its tag is
//! `commit0.1`: step 1 of committed transaction 0.
//!
//! # Not covered
//!
//! Merge insert, indices, type changes, steps that change values in place, and
//! steps that change nothing.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_core::datatypes::{Field, Schema};
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use proptest::prelude::*;
use proptest::sample::{select, subsequence};
use proptest::strategy::ValueTree;
use proptest::test_runner::TestRunner;
use rstest::rstest;

use super::{RowChangePlan, RowChanges, StagedChanges};
use crate::format::{
    ColumnAlteration, DataStorageFormat, DeletionFile, DeletionFileType, Fragment, Manifest,
    ManifestBuildConfig,
};
use crate::transaction::action::{
    Collision, ConflictCause, FieldRef, Footprint, Part, Ref, Verdict, Window,
};
use crate::transaction::{Operation, ReadVersionState, Transaction};

/// Metadata key holding a field's column tag (see the module docs).
const COLUMN_TAG: &str = "column_tag";
/// Rows in each fragment that is not written by an update.
const ROWS: usize = 100;

/// One step of a transaction. A generated step holds column names, which
/// [`Step::resolve`] replaces with column tags.
#[derive(Debug, Clone)]
enum Step {
    Append(Vec<String>),
    /// Deletes one row of a fragment, or all of them.
    Delete {
        filter: String,
        from: Ref,
        all: bool,
    },
    /// Moves one row of a fragment, or all of them, to a new fragment.
    Update {
        filter: String,
        set: String,
        from: Ref,
        all: bool,
    },
    Drop(String),
    Rename(String, &'static str),
    MakeNullable(String),
    AddNull(&'static str),
}

/// The steps of one transaction.
type Steps = Vec<Step>;

fn column_tag(field: &Field) -> &str {
    &field.metadata[COLUMN_TAG]
}

/// Whether a column is the struct `s` or a field in it.
fn in_struct(tag: &str) -> bool {
    tag == "s" || tag.starts_with("s.")
}

fn field_by_tag<'a>(schema: &'a Schema, tag: &str) -> Option<&'a Field> {
    schema
        .fields_pre_order()
        .find(|field| column_tag(field) == tag)
}

/// Column tags of the leaves in `field`.
fn leaves(field: &Field) -> Vec<String> {
    if field.children.is_empty() {
        return vec![column_tag(field).to_string()];
    }
    field.children.iter().flat_map(leaves).collect()
}

/// `a: 0, b: 1, s: 2 { x: 3, y: 4 }, c: 5` in two fragments, the second with
/// no data for `b`. Only `a` is required. `c` has the highest field id, so a column
/// added after `c` is dropped reuses that id.
fn base_table() -> Arc<Manifest> {
    let int = |name: &str, tag: &str, nullable| {
        ArrowField::new(name, DataType::Int32, nullable)
            .with_metadata(HashMap::from([(COLUMN_TAG.into(), tag.into())]))
    };
    let children = vec![int("x", "s.x", true), int("y", "s.y", true)];
    let mut schema = Schema::try_from(&ArrowSchema::new(vec![
        int("a", "a", false),
        int("b", "b", true),
        int("s", "s", true).with_data_type(DataType::Struct(children.into())),
        int("c", "c", true),
    ]))
    .unwrap();
    schema.set_field_id(None);
    let fragments = [&[0, 1, 3, 4, 5][..], &[0, 3, 4, 5]]
        .into_iter()
        .zip(0..)
        .map(|(leaf_ids, id)| Fragment {
            id,
            ..new_fragment("base", ROWS, &schema.project_by_ids(leaf_ids, false))
        })
        .collect();
    Arc::new(Manifest::new(
        schema,
        Arc::new(fragments),
        DataStorageFormat::new(ConcreteFileVersion::V2_0),
        HashMap::new(),
    ))
}

/// A fragment with one made-up data file, `<label>/<column tags>`. The path
/// records which step wrote it and which columns it has: `pending.0/a,b` was
/// written by step 0 of the pending transaction, with values for `a` and `b`.
fn new_fragment(label: &str, rows: usize, written: &Schema) -> Fragment {
    let fields: Vec<_> = written.fields_pre_order().collect();
    let tags: Vec<_> = fields.iter().map(|field| column_tag(field)).collect();
    let mut fragment = Fragment::new(0).with_file(
        format!("{label}/{}", tags.join(",")),
        fields.iter().map(|field| field.id).collect(),
        (0..fields.len() as i32).collect(),
        ConcreteFileVersion::V2_0,
        None,
    );
    fragment.physical_rows = Some(rows);
    fragment
}

fn lose_rows(label: &str, fragment: &Fragment, all: bool) -> RowChanges {
    if all {
        return RowChanges {
            removed_fragment_ids: vec![fragment.id],
            ..Default::default()
        };
    }
    let live_after = live_rows(fragment) - 1;
    let deletion_file = DeletionFile {
        read_version: 1,
        id: 0,
        file_type: DeletionFileType::Array,
        num_deleted_rows: Some(fragment.physical_rows.unwrap() - live_after),
        base_id: None,
        path: Some(format!("_deletions/{label}.arrow")),
        inline: None,
    };
    RowChanges {
        updated_fragments: vec![(fragment.id, Some(deletion_file))],
        ..Default::default()
    }
}

/// How many rows of `fragment` are not deleted.
fn live_rows(fragment: &Fragment) -> usize {
    let deleted = fragment.deletion_file.as_ref();
    fragment.physical_rows.unwrap() - deleted.map_or(0, |file| file.num_deleted_rows.unwrap())
}

fn live_fragments(changes: &mut StagedChanges) -> Vec<(Ref, Fragment)> {
    let fragments = changes.working_manifest().live_fragments().unwrap();
    // Never committed. Only a step can turn a fragment id into a `Ref`.
    let step = changes.step("look up fragments");
    fragments
        .into_iter()
        .filter(|fragment| live_rows(fragment) > 0)
        .map(|fragment| (step.fragment_ref(fragment.id), fragment))
        .collect()
}

fn delete(filter: &str, from: Ref, all: bool) -> Step {
    let filter = filter.into();
    Step::Delete { filter, from, all }
}

fn update(filter: &str, set: &str, from: Ref, all: bool) -> Step {
    let (filter, set) = (filter.into(), set.into());
    Step::Update {
        filter,
        set,
        from,
        all,
    }
}

impl Step {
    /// Turn names into column tags, once. `None` if the step names a column that
    /// does not exist.
    fn resolve(&self, schema: &Schema) -> Option<Self> {
        let resolve = |name: &mut String| {
            *name = column_tag(schema.field(name)?).to_string();
            Some(())
        };
        let mut step = self.clone();
        match &mut step {
            Self::Append(columns) => {
                let named = columns.iter().filter_map(|name| schema.field(name));
                let required = schema.fields.iter().filter(|field| !field.nullable);
                let written: BTreeSet<_> = named.chain(required).flat_map(leaves).collect();
                *columns = written.into_iter().collect();
            }
            Self::Update { filter, set, .. } => {
                resolve(filter)?;
                resolve(set)?;
            }
            Self::Delete { filter: column, .. }
            | Self::Drop(column)
            | Self::Rename(column, _)
            | Self::MakeNullable(column) => resolve(column)?,
            Self::AddNull(_) => {}
        }
        Some(step)
    }

    /// The fragment a delete or update takes rows from.
    fn target(&self) -> Option<Ref> {
        match self {
            Self::Delete { from, .. } | Self::Update { from, .. } => Some(*from),
            _ => None,
        }
    }

    /// Plan the step on top of what `changes` already staged, and stage it. The
    /// same `label` gives the same made-up files.
    fn stage(&self, label: &str, changes: &mut StagedChanges) -> Result<()> {
        let fragments = live_fragments(changes);
        let schema = changes.working_manifest().schema().clone();
        let path = |tag: &str| {
            let field = field_by_tag(&schema, tag)
                .ok_or_else(|| Error::invalid_input(format!("column {tag} is gone")))?;
            schema.field_path(field.id)
        };
        let fragment = |target: Ref| {
            let found = fragments.iter().find(|(id, _)| *id == target);
            found
                .map(|(_, fragment)| fragment)
                .ok_or_else(|| Error::invalid_input(format!("the rows in {target:?} are gone")))
        };
        match self {
            Self::Append(columns) => {
                // An append leaves out the columns that were dropped.
                let ids: Vec<_> = columns
                    .iter()
                    .filter_map(|column| Some(field_by_tag(&schema, column)?.id))
                    .collect();
                let written = schema.project_by_ids(&ids, false);
                changes.stage_append(&written, vec![new_fragment(label, ROWS, &written)])
            }
            Self::Delete { filter, from, all } => {
                let plan = RowChangePlan::delete(&schema, [path(filter)?.as_str()]);
                let change = lose_rows(label, fragment(*from)?, *all);
                changes.stage_row_changes(plan, vec![change])
            }
            Self::Update {
                filter,
                set,
                from,
                all,
            } => {
                let (filter, set_path, source) = (path(filter)?, path(set)?, fragment(*from)?);
                // The new value is computed from the filter's column.
                let read = filter.split('.').next().unwrap();
                let plan = RowChangePlan::update(&schema, [&*filter], [&*set_path], [read])?;
                // A column with no data in the source is null, so not copied.
                let assigned = leaves(field_by_tag(&schema, set).unwrap());
                let stored = source.files.iter().flat_map(|file| file.fields.iter());
                let written: Vec<_> = schema
                    .fields_pre_order()
                    .filter(|field| field.children.is_empty())
                    .filter(|field| {
                        assigned.iter().any(|leaf| leaf == column_tag(field))
                            || stored.clone().any(|id| *id == field.id)
                    })
                    .map(|field| field.id)
                    .collect();
                let rows = if *all { live_rows(source) } else { 1 };
                let mut change = lose_rows(label, source, *all);
                change.new_fragments = vec![new_fragment(
                    label,
                    rows,
                    &schema.project_by_ids(&written, false),
                )];
                changes.stage_row_changes(plan, vec![change])
            }
            Self::Drop(column) => changes.stage_drop_columns(&[&path(column)?]),
            Self::Rename(column, to) => {
                let rename = ColumnAlteration::new(path(column)?).rename(to.to_string());
                changes.stage_alter_columns(&[rename])
            }
            Self::MakeNullable(column) => {
                let relax = ColumnAlteration::new(path(column)?).set_nullable(true);
                changes.stage_alter_columns(&[relax])
            }
            Self::AddNull(name) => {
                let column = ArrowField::new(*name, DataType::Int32, true)
                    .with_metadata(HashMap::from([(COLUMN_TAG.into(), label.into())]));
                changes.stage_add_null_column(Field::try_from(&column)?)
            }
        }
    }
}

fn staged_on(read: &Arc<Manifest>) -> StagedChanges {
    StagedChanges::new(read.clone(), Vec::new(), &ManifestBuildConfig::default()).unwrap()
}

/// Resolve `steps` on `read`, leaving out those that cannot be planned there.
/// `writer` is `pending`, or `commit0` for the first committed transaction.
fn plan(steps: &Steps, writer: &str, read: &Arc<Manifest>) -> Steps {
    let mut changes = staged_on(read);
    let mut planned = Vec::new();
    for step in steps {
        let Some(step) = step.resolve(changes.working_manifest().schema()) else {
            continue;
        };
        let label = format!("{writer}.{}", planned.len());
        let staged_before = changes.steps().len();
        // NOT COVERED: a step that changes nothing, such as relaxing a column
        // that is already nullable. It stages no action, so no commit conflicts
        // with it, even one that drops the column it named.
        match step.stage(&label, &mut changes) {
            Ok(()) if changes.steps().len() > staged_before => planned.push(step),
            Ok(()) => {}
            Err(error) => {
                let expected = [
                    "Duplicate field name",
                    "unique among siblings",
                    "Cannot drop all columns",
                    "the rows in",
                ];
                let error = error.to_string();
                assert!(
                    expected.iter().any(|e| error.contains(e)),
                    "{step:?}: {error}"
                );
            }
        }
    }
    planned
}

/// Stage on `read` the `steps` that `writer` planned, here or on an older version.
fn stage_all(steps: &[Step], writer: &str, read: &Arc<Manifest>) -> Result<StagedChanges> {
    let mut changes = staged_on(read);
    for (index, step) in steps.iter().enumerate() {
        step.stage(&format!("{writer}.{index}"), &mut changes)?;
    }
    Ok(changes)
}

/// The fields each step resolved to ([`StepDecisions`](super::decisions::StepDecisions)),
/// by column tag. For example, `UPDATE SET a = b` gives `SetTarget a`, `Read b`,
/// and the columns it copies. Names are left out, because a rename does not
/// change which column a step uses.
fn decisions(changes: &StagedChanges, read: &Manifest) -> Vec<BTreeSet<String>> {
    let show = |field: &FieldRef| match field {
        FieldRef::Committed(id) => column_tag(read.schema.field_by_id(*id).unwrap()).to_string(),
        FieldRef::Local(token) => format!("new column {token}"),
    };
    let steps = changes.decisions().iter();
    steps
        .map(|step| {
            let named = step.named.iter().map(|((role, _), field)| {
                format!("{role:?} {}", field.as_ref().map_or("?".into(), &show))
            });
            // An update also copies columns added since, which are null.
            let unnamed = step.unnamed.iter().map(show);
            named
                .chain(unnamed.filter(|field| !field.starts_with("commit")))
                .collect()
        })
        .collect()
}

/// Whether planning again resolved to the same fields. An append may leave out
/// columns that were dropped, but an update that copies fewer columns differs.
fn same_decisions(steps: &[Step], before: &[BTreeSet<String>], after: &[BTreeSet<String>]) -> bool {
    let mut pairs = steps.iter().zip(before.iter().zip(after));
    pairs.all(|(step, (before, after))| match step {
        Step::Append(_) => after.is_subset(before),
        _ => after == before,
    })
}

/// What a reader of a table would see. Holds no ids, since a table planned again
/// may assign different ones.
#[derive(Debug, PartialEq)]
struct TableState {
    columns: Vec<ColumnState>,
    fragments: Vec<FragmentState>,
}

#[derive(Debug, PartialEq)]
struct ColumnState {
    path: String,
    nullable: bool,
    tag: String,
}

#[derive(Debug, PartialEq)]
struct FragmentState {
    physical_rows: Option<usize>,
    deletion_file: Option<DeletionFile>,
    /// For each column with values here, by tag, the step that wrote them. An
    /// update of `b` gives `{"a": "pending.0", "b": "pending.0"}`: it wrote the
    /// new values of `b` and copied `a`. A column that is not listed is null.
    values_written_by: BTreeMap<String, String>,
}

impl TableState {
    /// Panics if a column has another column's values, or a required column has
    /// none in some fragment.
    fn of(manifest: &Manifest) -> Self {
        let schema = &manifest.schema;
        let columns = schema.fields_pre_order().map(|field| ColumnState {
            path: schema.field_path(field.id).unwrap(),
            nullable: field.nullable,
            tag: column_tag(field).to_string(),
        });
        let fragments = manifest.fragments.iter().map(|fragment| FragmentState {
            physical_rows: fragment.physical_rows,
            deletion_file: fragment.deletion_file.clone(),
            values_written_by: values_written_by(schema, fragment),
        });
        Self {
            columns: columns.collect(),
            fragments: fragments.collect(),
        }
    }
}

/// See [`FragmentState::values_written_by`].
fn values_written_by(schema: &Schema, fragment: &Fragment) -> BTreeMap<String, String> {
    let mut written_by = BTreeMap::new();
    for file in fragment.files.iter() {
        let (step, tags) = file.path.split_once('/').unwrap();
        let tags: Vec<_> = tags.split(',').collect();
        for (id, index) in file.fields.iter().zip(file.column_indices.iter()) {
            let Some(field) = schema.field_by_id(*id) else {
                continue;
            };
            if field.children.is_empty() {
                let tag = tags[*index as usize];
                assert_eq!(column_tag(field), tag, "a column has another's values");
                written_by.insert(tag.to_string(), step.to_string());
            }
        }
    }
    for field in schema.fields.iter().filter(|field| !field.nullable) {
        let has_values = written_by.contains_key(column_tag(field));
        assert!(has_values, "null in required column {}", field.name);
    }
    written_by
}

/// Why the pending transaction did not land.
#[derive(Debug)]
enum Blocked {
    Pinned,
    Footprint(ConflictCause),
    Apply(#[expect(dead_code, reason = "shown when a test fails")] String),
}

/// Rebase `pending`, planned on the first of `versions`, over `committed` as the
/// commit loop does: check the version pin, check the footprints, then apply.
/// Each attempt finds `per_attempt` more commits.
fn rebase(
    pinned: bool,
    mut pending: Transaction,
    versions: &[Arc<Manifest>],
    committed: &[Transaction],
    per_attempt: usize,
) -> std::result::Result<Manifest, Blocked> {
    if pinned {
        return Err(Blocked::Pinned);
    }
    for (attempt, commits) in committed.chunks(per_attempt).enumerate() {
        let first = attempt * per_attempt;
        let (since, latest) = (&versions[first], &versions[first + commits.len()]);
        let footprints = commits.iter().map(|tx| Footprint::of(tx, since)).collect();
        let window = Window::new(since, latest, footprints);
        let dropped = match Footprint::of(&pending, since).check(&window) {
            Verdict::Compatible(rebase) => rebase.dropped_fields,
            Verdict::Conflict(conflict) => return Err(Blocked::Footprint(conflict.cause)),
        };
        if let Operation::CompositeOperation(operation) = &mut pending.operation {
            operation.forget_dropped_fields(&dropped);
        }
    }
    let (base, latest) = (&versions[0], &versions[committed.len()]);
    let read = ReadVersionState {
        manifest: base,
        indices: &[],
    };
    let config = ManifestBuildConfig::default();
    pending
        .build_manifest_with_read_version(Some(latest), Vec::new(), "tx", &config, Some(read))
        .map(|(manifest, _)| manifest)
        .map_err(|error| Blocked::Apply(error.to_string()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Outcome {
    // What the property allows.
    /// The pending transaction, or every committed one, changed nothing.
    Empty,
    /// Landed, and planning again gives the same table.
    Lands,
    /// Conflicted, and planning again fails or resolves to different fields.
    TrueConflict,

    // FIXME(#12643): known bugs. These land, but must conflict. Each matches one
    // kind of case, so any other wrong landing fails the test. Remove each with
    // its fix.
    /// An update whose WHERE or SET names an unpacked struct, or a field in
    /// one, lands over a drop of it. The guards leave unpacked structs out.
    UpdateNamesDroppedStruct,
    /// A delete or update of rows this transaction inserted lands over a drop
    /// of a column it names. Guards cover only fragments of the base version.
    OwnRowsNameDroppedColumn,
    /// Two transactions that each drop some of the columns drop all of them.
    NoColumnsLeft,

    // Known false conflicts: planning again resolves to the same fields. Each
    // matches one cause, so any other false conflict fails the test.
    /// Both transactions deleted rows of one fragment. The test does not know
    /// whether they were the same rows, so it cannot say if this was needed.
    /// Such deletes always conflict until #10479.
    DeletesInOneFragment,
    /// A cell guard cannot name an unpacked struct, so a delete that reads one,
    /// or a field in one, pins the base version and conflicts with every commit.
    PinnedByStructPredicate,
    /// A cell guard also covers the column's name and nullability, neither of
    /// which changes a value.
    GuardedColumnAltered,
    /// Dropping a column, renaming it or making it nullable conflicts with any other change to the
    /// field's name, nullability or children, even one it does not depend on.
    AlteredColumnAltered,
    /// A later commit reused a dropped field's id, so its old data looks live.
    FieldIdReused,
    /// A drop and an add in one transaction are taken for a cast, whatever
    /// their names, and a cast must see every inserted value.
    PendingDropAndAdd,
    /// The same, when the committed side dropped and added: an append with
    /// values for the dropped column conflicts instead of leaving it out.
    CommittedDropAndAdd,
}

fn known_false_conflict(
    blocked: &Blocked,
    pending: &[Step],
    window: &[Steps],
    base: &Manifest,
    latest: &Manifest,
) -> Option<Outcome> {
    use Outcome::*;
    // Dropping a struct drops its fields, and dropping a field may drop its struct.
    let covers = |column: &String, id: i32| {
        let is_column = |field: &Field| column_tag(field) == column;
        let ancestry = base.schema.field_ancestry_by_id(id).unwrap_or_default();
        ancestry.iter().any(|field| is_column(field))
            || ancestry
                .last()
                .is_some_and(|field| field.children.iter().any(is_column))
    };
    let drops_and_adds = |steps: &[Step], id: i32| {
        let adds = |step: &Step| matches!(step, Step::AddNull(_));
        let drops = |step: &Step| matches!(step, Step::Drop(column) if covers(column, id));
        steps.iter().any(adds) && steps.iter().any(drops)
    };
    match blocked {
        Blocked::Pinned => pending
            .iter()
            .any(|step| {
                matches!(step, Step::Delete { filter, from: Ref::Committed(_), .. }
                    if in_struct(filter))
            })
            .then_some(PinnedByStructPredicate),
        Blocked::Footprint(ConflictCause::Changed(Part::FieldDefinition(id))) => {
            let was = base.schema.field_by_id(*id)?;
            let now = field_by_tag(&latest.schema, column_tag(was))?;
            if (&was.name, was.nullable, leaves(was)) == (&now.name, now.nullable, leaves(now)) {
                return None;
            }
            pending.iter().find_map(|step| {
                let (blocked, known) = match step {
                    Step::Drop(column) => (covers(column, *id), AlteredColumnAltered),
                    Step::Rename(column, _) | Step::MakeNullable(column) => {
                        (column == column_tag(was), AlteredColumnAltered)
                    }
                    Step::Delete {
                        filter,
                        from: Ref::Committed(_),
                        ..
                    } => (filter == column_tag(was), GuardedColumnAltered),
                    // An update guards every top-level column but structs.
                    Step::Update {
                        from: Ref::Committed(_),
                        ..
                    } => (
                        was.children.is_empty() && was.parent_id < 0,
                        GuardedColumnAltered,
                    ),
                    _ => return None,
                };
                blocked.then_some(known)
            })
        }
        Blocked::Footprint(ConflictCause::Changed(Part::Deletions(id))) => {
            let deletions =
                |manifest: &Manifest| manifest.fragment_by_id(*id)?.deletion_file.clone();
            let target = Some(Ref::Committed(*id));
            let both_deleted = deletions(base) != deletions(latest)
                && pending.iter().any(|step| step.target() == target);
            both_deleted.then_some(DeletesInOneFragment)
        }
        Blocked::Footprint(ConflictCause::Changed(Part::DataFiles(_))) => base
            .schema
            .fields_pre_order()
            .any(|was| {
                let now = latest.schema.field_by_id(was.id);
                now.is_some_and(|now| column_tag(now) != column_tag(was))
            })
            .then_some(FieldIdReused),
        Blocked::Footprint(ConflictCause::Collision(Collision::ValuesWritten(id))) => {
            let inserted = window
                .iter()
                .flatten()
                .any(|step| matches!(step, Step::Append(_) | Step::Update { .. }));
            (inserted && drops_and_adds(pending, *id)).then_some(PendingDropAndAdd)
        }
        Blocked::Footprint(ConflictCause::Collision(Collision::FieldReplaced(id))) => window
            .iter()
            .any(|steps| drops_and_adds(steps, *id))
            .then_some(CommittedDropAndAdd),
        _ => None,
    }
}

/// Plan `pending` on the base version, commit each transaction in `window`, then
/// rebase `pending` over them and compare with planning it again. Panics if a
/// property in the module docs does not hold.
fn check_case(pending: &Steps, window: &[Steps]) -> Outcome {
    let base = base_table();
    let mut versions = vec![base.clone()];
    let (mut committed, mut committed_steps) = (Vec::new(), Vec::new());
    for (index, steps) in window.iter().enumerate() {
        let latest = &versions[versions.len() - 1];
        let writer = format!("commit{index}");
        let steps = plan(steps, &writer, latest);
        let changes = stage_all(&steps, &writer, latest).unwrap();
        if let Some(tx) = changes.into_transaction("commit", None, None) {
            let config = ManifestBuildConfig::default();
            let built = tx.build_manifest(Some(latest), Vec::new(), "tx", &config);
            versions.push(Arc::new(built.unwrap().0));
            committed.push(tx);
            committed_steps.push(steps);
        }
    }

    let steps = plan(pending, "pending", &base);
    let changes = stage_all(&steps, "pending", &base).unwrap();
    let planned = decisions(&changes, &base);
    let pinned = changes.requires_original_version();
    let Some(tx) = changes.into_transaction("pending", None, None) else {
        return Outcome::Empty;
    };
    if committed.is_empty() {
        return Outcome::Empty;
    }

    let latest = &versions[committed.len()];
    let landed = rebase(pinned, tx.clone(), &versions, &committed, committed.len());
    let one_at_a_time = rebase(pinned, tx, &versions, &committed, 1);
    let replanned = stage_all(&steps, "pending", latest).and_then(|mut changes| {
        let same = same_decisions(&steps, &planned, &decisions(&changes, latest));
        Ok((TableState::of(&changes.built_manifest()?.0), same))
    });
    let check_landed = |landed: &Manifest| match &replanned {
        Ok((expected, _)) => {
            assert_eq!(
                &TableState::of(landed),
                expected,
                "landed, but planning again gives another table"
            );
            Outcome::Lands
        }
        Err(error) => known_bug(&steps, latest, landed)
            .unwrap_or_else(|| panic!("landed, but planning again fails: {error}")),
    };
    // The commit loop may also rebase over one commit at a time. That may
    // conflict where rebasing over all of them lands, because it sees a change
    // that a later commit undid, so it is checked only if it lands.
    if let Ok(landed) = &one_at_a_time {
        check_landed(landed);
    }
    match (landed, &replanned) {
        (Ok(landed), _) => check_landed(&landed),
        (Err(_), Err(_)) | (Err(_), Ok((_, false))) => Outcome::TrueConflict,
        (Err(blocked), Ok(_)) => {
            known_false_conflict(&blocked, &steps, &committed_steps, &base, latest)
                .unwrap_or_else(|| panic!("false conflict: {blocked:?}"))
        }
    }
}

fn known_bug(pending: &[Step], latest: &Manifest, landed: &Manifest) -> Option<Outcome> {
    if landed.schema.fields.is_empty() {
        return Some(Outcome::NoColumnsLeft);
    }
    let gone = |column: &String| {
        !column.starts_with("pending") && field_by_tag(&latest.schema, column).is_none()
    };
    pending.iter().find_map(|step| {
        let (named, updates) = match step {
            Step::Delete { filter, .. } => (vec![filter], false),
            Step::Update { filter, set, .. } => (vec![filter, set], true),
            _ => return None,
        };
        let mut dropped = named.into_iter().filter(|column| gone(column));
        if step.target()?.committed().is_none() {
            dropped.next().map(|_| Outcome::OwnRowsNameDroppedColumn)
        } else {
            dropped
                .find(|column| updates && in_struct(column))
                .map(|_| Outcome::UpdateNamesDroppedStruct)
        }
    })
}

fn random_steps() -> impl Strategy<Value = Steps> {
    // `c` comes up more often, so that its id gets reused.
    let column =
        || select(vec!["a", "b", "c", "c", "c", "s", "s.x", "s.y", "d"]).prop_map(String::from);
    let appended = subsequence(vec!["b", "c", "s", "s.x", "d"], 0..=5);
    // Fragment 2 is one that an earlier commit added.
    let from = || {
        prop_oneof![
            6 => (0..2u64).prop_map(Ref::Committed),
            1 => Just(Ref::Committed(2)),
            1 => Just(Ref::Local(0)),
        ]
    };
    let all = any::<bool>;
    let step = prop_oneof![
        appended.prop_map(|columns| Step::Append(columns.into_iter().map(String::from).collect())),
        (column(), from(), all()).prop_map(|(filter, from, all)| delete(&filter, from, all)),
        (column(), column(), from(), all())
            .prop_map(|(filter, set, from, all)| update(&filter, &set, from, all)),
        column().prop_map(Step::Drop),
        (column(), select(vec!["d", "e", "c"])).prop_map(|(column, to)| Step::Rename(column, to)),
        Just(Step::MakeNullable("a".into())),
        select(vec!["d", "c"]).prop_map(Step::AddNull),
    ];
    prop::collection::vec(step, 1..=3)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]
    #[test]
    fn test_rebase_matches_planning_again(
        pending in random_steps(),
        window in prop::collection::vec(random_steps(), 1..=3),
    ) {
        check_case(&pending, &window);
    }
}

#[rstest]
#[case::dropped_column_replaced(
    vec![Step::Drop("c".into())],
    vec![vec![Step::Drop("c".into())], vec![Step::AddNull("c")]],
    Outcome::TrueConflict
)]
#[case::copied_column_dropped(
    vec![update("a", "a", Ref::Committed(0), false)],
    vec![vec![Step::Drop("c".into())]],
    Outcome::TrueConflict
)]
#[case::copied_struct_field_dropped(
    vec![update("a", "a", Ref::Committed(0), false)],
    vec![vec![Step::Drop("s.y".into())]],
    Outcome::Lands
)]
#[case::sibling_field_dropped(
    vec![Step::Rename("s.x".into(), "e")],
    vec![vec![Step::Drop("s.y".into())]],
    Outcome::Lands
)]
#[case::pinned(
    vec![delete("s.x", Ref::Committed(0), false)],
    vec![vec![Step::AddNull("e")]],
    Outcome::PinnedByStructPredicate
)]
#[case::guarded_column_renamed(
    vec![update("a", "a", Ref::Committed(0), false)],
    vec![vec![Step::Rename("b".into(), "e")]],
    Outcome::GuardedColumnAltered
)]
#[case::dropped_column_renamed(
    vec![Step::Drop("b".into())],
    vec![vec![Step::Rename("b".into(), "e")]],
    Outcome::AlteredColumnAltered
)]
#[case::field_id_reused(
    vec![delete("b", Ref::Committed(0), true)],
    vec![vec![Step::Drop("c".into())], vec![Step::AddNull("e")]],
    Outcome::FieldIdReused
)]
#[case::pending_drop_and_add(
    vec![Step::Drop("b".into()), Step::AddNull("e")],
    vec![vec![Step::Append(vec![])]],
    Outcome::PendingDropAndAdd
)]
#[case::committed_drop_and_add(
    vec![Step::Append(vec!["b".into()])],
    vec![vec![Step::Drop("b".into()), Step::AddNull("e")]],
    Outcome::CommittedDropAndAdd
)]
#[case::deletes_in_one_fragment(
    vec![delete("a", Ref::Committed(0), false)],
    vec![vec![delete("a", Ref::Committed(0), false)]],
    Outcome::DeletesInOneFragment
)]
#[case::update_moves_a_deleted_row(
    vec![update("a", "a", Ref::Committed(0), true)],
    vec![vec![delete("a", Ref::Committed(0), false)]],
    Outcome::DeletesInOneFragment
)]
#[case::update_names_dropped_struct(
    vec![update("a", "s.x", Ref::Committed(0), false)],
    vec![vec![Step::Drop("s".into())]],
    Outcome::UpdateNamesDroppedStruct
)]
#[case::own_rows_name_dropped_column(
    vec![Step::Append(vec!["b".into()]), delete("b", Ref::Local(0), false)],
    vec![vec![Step::Drop("b".into())]],
    Outcome::OwnRowsNameDroppedColumn
)]
#[case::no_columns_left(
    vec![Step::Drop("a".into()), Step::Drop("b".into())],
    vec![vec![Step::Drop("c".into()), Step::Drop("s".into())]],
    Outcome::NoColumnsLeft
)]
fn test_minimal_example_of_each_outcome(
    #[case] pending: Steps,
    #[case] window: Vec<Steps>,
    #[case] expected: Outcome,
) {
    assert_eq!(check_case(&pending, &window), expected);
}

/// Guards against a generator that mostly makes cases that check nothing.
#[test]
fn test_generator_reaches_both_verdicts() {
    let mut runner = TestRunner::deterministic();
    let cases = (random_steps(), prop::collection::vec(random_steps(), 1..=3));
    let mut counts = BTreeMap::new();
    for _ in 0..500 {
        let (pending, window) = cases.new_tree(&mut runner).unwrap().current();
        *counts.entry(check_case(&pending, &window)).or_insert(0) += 1;
    }
    let count = |outcome| counts.get(&outcome).copied().unwrap_or(0);
    assert!(count(Outcome::Lands) > 150, "{counts:?}");
    assert!(count(Outcome::TrueConflict) > 75, "{counts:?}");
    assert!(count(Outcome::DeletesInOneFragment) < 50, "{counts:?}");
}
