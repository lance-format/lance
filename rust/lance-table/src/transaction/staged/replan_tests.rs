// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Property test of conflict resolution: a transaction may land over commits it
//! did not see exactly when planning it again on the latest version would do
//! the same thing.
//!
//! ```text
//! base ---- 1 to 3 committed scripts ----> latest
//!   |                                        |
//!   | plan the pending script                | plan the same steps again
//!   v                                        v
//! actions -- pin, footprint, apply -->  same table?   (it landed)
//!                                       same choices? (it conflicted)
//! ```
//!
//! The expected answer never looks at footprints. It follows columns by their
//! *origin*, a label each field carries in its metadata from the step that
//! created it, so a reused field id or name cannot pass for the original. Data
//! files are fake: a file's path lists the origins of the columns in it.
//!
//! NOT COVERED: no step changes values in place, so a guard that only such a
//! write can break is not tested.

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
    ColumnAlteration, DataFile, DataStorageFormat, DeletionFile, DeletionFileType, Fragment,
    Manifest, ManifestBuildConfig,
};
use crate::transaction::action::{
    Collision, ConflictCause, FieldRef, Footprint, Part, Ref, Verdict, Window,
};
use crate::transaction::{Operation, ReadVersionState, Transaction};

/// Metadata key holding a field's origin.
const ORIGIN: &str = "origin";
/// Rows in each fragment that is not written by an update.
const ROWS: usize = 100;

/// One step of a script. As generated it holds column names, which
/// [`Step::resolve`] replaces with origins.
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

type Script = Vec<Step>;

fn origin(field: &Field) -> &str {
    &field.metadata[ORIGIN]
}

/// Whether a column is the struct `s` or a field in it.
fn in_struct(origin: &str) -> bool {
    origin == "s" || origin.starts_with("s.")
}

fn find_origin<'a>(schema: &'a Schema, wanted: &str) -> Option<&'a Field> {
    schema
        .fields_pre_order()
        .find(|field| origin(field) == wanted)
}

/// Origins of the leaves in `field`.
fn leaves(field: &Field) -> Vec<String> {
    if field.children.is_empty() {
        return vec![origin(field).to_string()];
    }
    field.children.iter().flat_map(leaves).collect()
}

/// `a: 0, b: 1, s: 2 { x: 3, y: 4 }, c: 5` in two fragments, the second with
/// no data for `b`. Only `a` is required. `c` has the highest field id, so a column
/// added after `c` is dropped reuses that id.
fn base_table() -> Arc<Manifest> {
    let int = |name: &str, origin: &str, nullable| {
        ArrowField::new(name, DataType::Int32, nullable)
            .with_metadata(HashMap::from([(ORIGIN.into(), origin.into())]))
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

fn new_fragment(label: &str, rows: usize, written: &Schema) -> Fragment {
    let fields: Vec<_> = written.fields_pre_order().collect();
    let origins: Vec<_> = fields.iter().map(|field| origin(field)).collect();
    let mut fragment = Fragment::new(0).with_file(
        format!("{label}/{}", origins.join(",")),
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
    /// Turn names into origins, once. `None` if the step names a column that
    /// does not exist.
    fn resolve(&self, schema: &Schema) -> Option<Self> {
        let resolve = |name: &mut String| {
            *name = origin(schema.field(name)?).to_string();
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
        let path = |origin: &str| {
            let field = find_origin(&schema, origin)
                .ok_or_else(|| Error::invalid_input(format!("column {origin} is gone")))?;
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
                    .filter_map(|column| Some(find_origin(&schema, column)?.id))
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
                let assigned = leaves(find_origin(&schema, set).unwrap());
                let stored = source.files.iter().flat_map(|file| file.fields.iter());
                let written: Vec<_> = schema
                    .fields_pre_order()
                    .filter(|field| field.children.is_empty())
                    .filter(|field| {
                        assigned.iter().any(|leaf| leaf == origin(field))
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
                    .with_metadata(HashMap::from([(ORIGIN.into(), label.into())]));
                changes.stage_add_null_column(Field::try_from(&column)?)
            }
        }
    }
}

fn staged_on(read: &Arc<Manifest>) -> StagedChanges {
    StagedChanges::new(read.clone(), Vec::new(), &ManifestBuildConfig::default()).unwrap()
}

/// Plan `script` on `read`, leaving out the steps that cannot be planned there.
fn plan(script: &Script, writer: &str, read: &Arc<Manifest>) -> Script {
    let mut changes = staged_on(read);
    let mut planned = Vec::new();
    for step in script {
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

/// Stage on `read` the steps that `writer` planned, on whatever version.
fn stage_all(steps: &[Step], writer: &str, read: &Arc<Manifest>) -> Result<StagedChanges> {
    let mut changes = staged_on(read);
    for (index, step) in steps.iter().enumerate() {
        step.stage(&format!("{writer}.{index}"), &mut changes)?;
    }
    Ok(changes)
}

/// What each step resolved, by origin. Names are left out, because a rename
/// changes no decision.
fn decisions(changes: &StagedChanges, read: &Manifest) -> Vec<BTreeSet<String>> {
    let show = |field: &FieldRef| match field {
        FieldRef::Committed(id) => origin(read.schema.field_by_id(*id).unwrap()).to_string(),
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

/// Whether planning again chose the same fields. An append may lose columns
/// that were dropped, but an update that copies fewer columns chose differently.
fn same_decisions(steps: &[Step], before: &[BTreeSet<String>], after: &[BTreeSet<String>]) -> bool {
    let mut pairs = steps.iter().zip(before.iter().zip(after));
    pairs.all(|(step, (before, after))| match step {
        Step::Append(_) => after.is_subset(before),
        _ => after == before,
    })
}

/// What a reader sees, without the ids: a line for each column, then for each
/// fragment. Checks what must hold for every table: a column shows only data
/// written for it, and a required column has data everywhere.
fn contents(manifest: &Manifest) -> Vec<String> {
    let schema = &manifest.schema;
    let columns = schema.fields_pre_order().map(|field| {
        let path = schema.field_path(field.id).unwrap();
        format!(
            "{path}: nullable {}, origin {}",
            field.nullable,
            origin(field)
        )
    });
    let leaf = |id: &i32| {
        let field = schema.field_by_id(*id)?;
        field.children.is_empty().then_some(field)
    };
    let read_file = |file: &DataFile| -> Vec<(String, String)> {
        let (label, written) = file.path.split_once('/').unwrap();
        let written: Vec<_> = written.split(',').collect();
        let bound = file.fields.iter().zip(file.column_indices.iter());
        bound
            .filter_map(|(id, index)| Some((leaf(id)?, written[*index as usize])))
            .map(|(field, written)| {
                assert_eq!(origin(field), written, "a column shows another's data");
                (written.to_string(), label.to_string())
            })
            .collect()
    };
    let read_fragment = |fragment: &Fragment| {
        let written_by: BTreeMap<_, _> = fragment.files.iter().flat_map(read_file).collect();
        for field in schema.fields.iter().filter(|field| !field.nullable) {
            let has_data = written_by.contains_key(origin(field));
            assert!(has_data, "null in required {}", field.name);
        }
        let (rows, deleted) = (fragment.physical_rows, &fragment.deletion_file);
        format!("{rows:?} rows, deleted {deleted:?}, written by {written_by:?}")
    };
    let fragments = manifest.fragments.iter().map(read_fragment);
    columns.chain(fragments).collect()
}

/// Why the pending transaction did not land.
#[derive(Debug)]
enum Blocked {
    Pinned,
    Footprint(ConflictCause),
    Apply(#[expect(dead_code, reason = "shown when a test fails")] String),
}

/// Commit `pending`, planned on the first of `versions`, the way the commit loop
/// does when each attempt finds `per_attempt` more of the `committed`.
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
    /// The pending script or every committed one staged nothing.
    Empty,
    Lands,
    TrueConflict,

    // FIXME(#12643): known bugs. These land, but must conflict. Each matches one
    // shape, so any other wrong landing fails the test. Remove each with its fix.
    /// An update whose WHERE or SET names an unpacked struct, or a field in
    /// one, lands over a drop of it. The guards leave unpacked structs out.
    UpdateNamesDroppedStruct,
    /// A delete or update of rows this transaction inserted lands over a drop
    /// of a column it names. Guards cover only fragments of the base version.
    OwnRowsNameDroppedColumn,
    /// Two transactions that each drop some of the columns drop all of them.
    NoColumnsLeft,

    // Conflicts that planning again shows were not needed. Each matches one
    // cause, so any other false conflict fails the test.
    /// Both sides deleted rows of one fragment. Whether they were the same rows
    /// is not modeled until such deletes can merge (#10479).
    DeletesInOneFragment,
    /// A cell guard cannot name an unpacked struct, so a delete that reads one,
    /// or a field in one, pins the base version and conflicts with every commit.
    PinnedByStructPredicate,
    /// A cell guard also covers the column's name and nullability, neither of
    /// which changes a value.
    GuardedColumnAltered,
    /// A drop, rename or relaxation conflicts with any other change to the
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
    window: &[Script],
    base: &Manifest,
    latest: &Manifest,
) -> Option<Outcome> {
    use Outcome::*;
    // Dropping a struct drops its fields, and dropping a field may drop its struct.
    let covers = |column: &String, id: i32| {
        let is_column = |field: &Field| origin(field) == column;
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
            let now = find_origin(&latest.schema, origin(was))?;
            if (&was.name, was.nullable, leaves(was)) == (&now.name, now.nullable, leaves(now)) {
                return None;
            }
            pending.iter().find_map(|step| {
                let (blocked, known) = match step {
                    Step::Drop(column) => (covers(column, *id), AlteredColumnAltered),
                    Step::Rename(column, _) | Step::MakeNullable(column) => {
                        (column == origin(was), AlteredColumnAltered)
                    }
                    Step::Delete {
                        filter,
                        from: Ref::Committed(_),
                        ..
                    } => (filter == origin(was), GuardedColumnAltered),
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
                now.is_some_and(|now| origin(now) != origin(was))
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

/// Commit `window`, then land `pending`, planned before it, and judge the
/// verdict. Panics on a wrong landing or an unknown false conflict.
fn judge(pending: &Script, window: &[Script]) -> Outcome {
    let base = base_table();
    let mut versions = vec![base.clone()];
    let (mut committed, mut committed_steps) = (Vec::new(), Vec::new());
    for (index, script) in window.iter().enumerate() {
        let latest = &versions[versions.len() - 1];
        let writer = format!("commit{index}");
        let steps = plan(script, &writer, latest);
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
    let retried = rebase(pinned, tx, &versions, &committed, 1);
    let replanned = stage_all(&steps, "pending", latest).and_then(|mut changes| {
        let same = same_decisions(&steps, &planned, &decisions(&changes, latest));
        Ok((contents(&changes.built_manifest()?.0), same))
    });
    let judge_landing = |landed: &Manifest| match &replanned {
        Ok((expected, _)) => {
            assert_eq!(&contents(landed), expected, "wrong landing");
            Outcome::Lands
        }
        Err(error) => known_bug(&steps, latest, landed)
            .unwrap_or_else(|| panic!("wrong landing, planning again fails: {error}")),
    };
    // Only a landing of the retry is judged. It may conflict where one attempt
    // lands, because it sees a change that a later commit undid.
    if let Ok(retried) = &retried {
        judge_landing(retried);
    }
    match (landed, &replanned) {
        (Ok(landed), _) => judge_landing(&landed),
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
        !column.starts_with("pending") && find_origin(&latest.schema, column).is_none()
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

fn script() -> impl Strategy<Value = Script> {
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
    fn test_rebasing_agrees_with_planning_again(
        pending in script(),
        window in prop::collection::vec(script(), 1..=3),
    ) {
        judge(&pending, &window);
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
    #[case] pending: Script,
    #[case] window: Vec<Script>,
    #[case] expected: Outcome,
) {
    assert_eq!(judge(&pending, &window), expected);
}

/// Guards against a generator that mostly makes scripts the oracle cannot judge.
#[test]
fn test_generator_reaches_both_verdicts() {
    let mut runner = TestRunner::deterministic();
    let cases = (script(), prop::collection::vec(script(), 1..=3));
    let mut counts = BTreeMap::new();
    for _ in 0..500 {
        let (pending, window) = cases.new_tree(&mut runner).unwrap().current();
        *counts.entry(judge(&pending, &window)).or_insert(0) += 1;
    }
    let count = |outcome| counts.get(&outcome).copied().unwrap_or(0);
    assert!(count(Outcome::Lands) > 150, "{counts:?}");
    assert!(count(Outcome::TrueConflict) > 75, "{counts:?}");
    assert!(count(Outcome::DeletesInOneFragment) < 50, "{counts:?}");
}
