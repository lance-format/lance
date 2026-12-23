// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The ordered-pair matrix, the runner that executes one cell, and the cells
//! deliberately left out of it.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock};

use arrow_array::{Int32Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use futures::future::BoxFuture;
use lance_core::ROW_ADDR;
use lance_core::utils::address::RowAddress;
use lance_select::RowAddrTreeMap;
use rstest::rstest;

use super::invariants;
use super::oracle;
use super::scenarios::{
    OVERLAY_VALUE, Placement, Scenario, Staged, as_action_set, fixture, fixture_for,
    stage_data_overlay, stage_delete_row, stage_update_row,
};
use super::{Isolation, Outcome};
use crate::dataset::transaction::{Operation, Transaction};
use crate::dataset::{
    CommitBuilder, DeleteBuilder, MergeInsertBuilder, WhenMatched, WhenNotMatched,
    WhenNotMatchedBySource,
};
use crate::{Dataset, Error};

/// What each ordered pair does today, observed rather than derived, stated
/// under [`Isolation::Legacy`].
///
/// Rows are `ours` — the transaction that has to rebase. Columns are `theirs`,
/// the one that landed underneath it, keyed by [`Scenario::code`]. Cells are
/// `L` lands, `R` retryable, `X` incompatible, `!` excluded because what
/// the code does today is wrong (see [`KNOWN_BUGS`]), and `-` not applicable,
/// because one side cannot run on the table the other needs (see
/// [`Scenario::applicable`]).
///
/// The `action_*` rows and `v*` columns hold Transaction V2 action sets to
/// legacy parity: each cell must be at least as permissive as the strictest
/// cell among its legacy analogues' pairs (see [`Scenario::analogues`] and
/// [`legacy_bar`]). A cell suffixed `*` is a known parity gap, stricter than
/// that bar, and must have a reason in [`PARITY_GAPS`]; the suffix is checked,
/// so closing a gap means dropping it. The safety direction is the mirror
/// image: a cell suffixed `+` lands where no pair of its legacy analogues does
/// (see [`legacy_ceiling`]), and must have a reason in [`LOOSER_THAN_LEGACY`]
/// saying why landing there is sound, or flagging it as a suspected bug. That
/// suffix is checked the same way. A pair involving an action set is settled
/// by checking what the pending side read and writes against the
/// manifests either side of the commit, plus the committed side's facts.
///
/// This grid is the expectation table, not a rendering of one: it is parsed at
/// run time, so there is a single place to read and a single place to change.
/// A row landing here also opts that pair into the invariant battery, so a cell
/// is a claim about the resulting manifest as much as about the verdict.
///
/// Regenerate with the `discover` test below after a deliberate behaviour
/// change; do not hand-edit a cell to make a failing test pass. When isolation
/// levels become configurable this grows a grid per level.
const MATRIX: &str = "\
                             | ap dl df ur uc ov dr pj pa mg ma ct ci rw ow rs cf wa wu va vc v+ vn vr vm vi vj vd vf vu vw vl vt
append                       | L  L  L  L  L  L  L  L  R  R  R  R  L  L  X  X  L  L  X  L  L  L  L+ L  L  L  L  L  L  L  L  L  L+
delete                       | L  L  R  L  R  L  R  L  L  R  R  R  L  R  X  X  L  L  X  L  L  L  R  R  L  L  L  R* R  L  R  L  L+
delete_whole_fragment        | L  R  R  R  R  R  R  L  L  R  R  R  L  R  X  X  L  L  X  L  L  L  R  R  L  L  L  R  R  R  R  L  L+
update_rewrite_rows          | L  L  R  R  R  R  R  L  R  R  R  R  L  R  X  X  L  L  L  L  L  L  R  R  L  L  L  L  R  R  R  L  L
update_rewrite_columns       | L  R  R  R  R  R  R  R  R  R  R  R  L  R  X  X  L  L  L  L  L  L  R  R  L+ L  L  R  R  R  R  L  L
data_overlay                 | L  L  R  R  L  L  L  R  R  R  R  R  L  R  X  X  L  L  X  L  L  L  L+ R* L+ L  L  L  R  R  R  L  L+
data_replacement             | L  L  X  R  R  L  R  X  R  R  R  R  L  R  X  X  L  L  X  L  L  L  L+ R  L+ L  L  L  R  R  R  L  L+
project                      | L  L  L  L  L  L  L  R  R  R  R  R  L  L  X  X  R  L  X  L  R  R  R  L  R  L  L  L  L  L  L  L  L+
project_alter_nullability    | R  L  L  R  R  R  R  R  R  R  R  R  L  L  X  X  R  L  X  L+ R  R  R  L+ R  L  L  L  L  L+ L  L  L+
merge                        | R  R  R  R  R  R  R  X  X  R  R  R  L  R  X  X  R  R  X  R  R  R  R  R  R  L  R  R  R  R  R  L+ L+
merge_alter_nullability      | R  R  R  R  R  R  R  X  X  R  R  R  L  R  X  X  R  R  X  R  R  R  R  R  R  L  R  R  R  R  R  L+ L+
cast                         | R  R  R  R  R  R  R  X  X  R  R  R  L  R  X  X  R  R  -  R  R  R  R  R  R  L  R  R  R  R  R  -  -
create_index                 | L  L  L  L  L  L  L  L  L  L  L  L  R  R  X  X  L  L  X  L  L  L  L  L  L  R  R  L  L  L  L+ L  L+
rewrite                      | L  R  R  R  R  R  R  L  L  R  R  R  R  R  X  X  L  R  L  L  L  L  R  R  L  R  R  R  R  R  R  R  L
overwrite                    | L  L  L  L  L  L  L  L  L  L  L  L  L  L  R  L  L  L  X  L  L  L  L  L  L  L  L  L  L  L  L  R* R
restore                      | L  L  L  L  L  L  L  L  L  L  L  L  L  L  L  L  X  -  -  L  R  R  L  L  L  L  L  L  L  L  L  -  -
update_config                | L  L  L  L  L  L  L  R  R  R  R  R  L  L  X  X  X  L  L  L  R  R  L+ L  L+ L  L  L  L  L  L  L  L
mem_wal_attach               | L  L  L  L  L  L  L  L  L  R  R  R  L  R  X  X  L  R  -  L  L  L  L+ L  R* L  L  L  L  L  L+ R  -
mem_wal_advance              | X  X  X  L  L  X  X  X  X  X  X  -  L  L  X  -  L  -  L  R  R* R  R  R  R  R* R  R  R  R* R* -  R*
action_append                | L  L  L  L  L  L  L  L  L+ L+ L+ R  L  L  R  R  L  L  R  L  L  L  L+ L  L  L  L  L  L  L  L  L  L+
action_update_config         | L  L  L  L  L  L  L  L+ L+ L+ L+ L+ L  L  R  R  R  L  R* L  R  R  L+ L  L+ L  L  L  L  L  L  L  L
action_append_and_config     | L  L  L  L  L  L  L  L  L+ L+ L+ R  L  L  R  R  R  L  R  L  R  R  L+ L  L  L  L  L  L  L  L  L  L
action_add_column            | L+ L+ R  R  L+ L+ L+ L+ L+ L+ L+ L+ L  R  R  R  L+ L+ R  L+ L+ L+ R  L+ L+ L  L  L+ R  R  R  L+ L+
action_replace_column        | L  L  R  R  R  R* R  R  R  R  R  R  L  R  R  R  L  L  R  L  L  L  L+ R  L+ L  L  L  R  R  R  L  L+
action_rename_column         | L  L  L  L  L  L  L  R  R  R  R  R  L  L  R  R  L+ L  R  L  L+ L  L+ L  R  L  L  L  L  L  L  L  L+
action_create_index          | L  L  L  L  L  L  L  L  L  L  L  L  R  R  R  R  L  L  R  L  L  L  L  L  L  R  R  L  L  L  L+ L  L+
action_append_and_index      | L  L  L  L  L  L  L  L  L  L  L  R  R  R  R  R  L  L  R  L  L  L  L  L  L  R  R  L  L  L  L  L  L+
action_delete                | L  R* R  R* L+ L  L+ L  L  L+ L+ L+ L  R  R  R  L  L  R  L  L  L  L+ L+ L  L  L  R* R  R* R  L  L+
action_delete_whole_fragment | L  R  R  R  R  L+ R  L  L  L+ L+ R  L  R  R  R  L  L  R  L  L  L  R  R  L  L  L  R  R  R  R  L  L+
action_update                | L  L  R  R  R  R  R  L  L+ L+ L+ R  L  R  R  R  L  L  R* L  L  L  R  R  L  L  L  L  R  R  R  L  L
action_rewrite               | L  R  R  R  R  R  R  L  L  R  R  R  L+ R  R  R  L  L+ R* L  L  L  R  R  L  L+ L  R  R  R  R  L+ L
action_mem_wal_attach        | L  L  L  L  L  L  L  R* R* R  R  R  L  L+ R  R  L  R  -  L  L  L  L+ L  R* L  L  L  L  L  L+ R  -
action_mem_wal_advance       | L+ L+ L+ L  L  L+ L+ R  R  R  R  -  L  L  R  -  L  -  R* L+ L  L  L+ L+ R  L  L  L+ L+ L  L  -  R*
";

/// The level [`MATRIX`] was observed under.
const MATRIX_ISOLATION: Isolation = Isolation::Legacy;

/// One asserted cell of [`MATRIX`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Expected {
    outcome: Outcome,
    /// Marked `*`: stricter than [`legacy_bar`] allows, as a known gap.
    parity_gap: bool,
    /// Marked `+`: more permissive than [`legacy_ceiling`], with a reason in
    /// [`LOOSER_THAN_LEGACY`].
    looser: bool,
}

/// One cell of [`MATRIX`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cell {
    Expected(Expected),
    /// `!`: excluded as a known bug.
    KnownBug,
    /// `-`: the pair cannot run.
    NotApplicable,
}

impl Cell {
    fn expected(self) -> Option<Expected> {
        match self {
            Self::Expected(expected) => Some(expected),
            Self::KnownBug | Self::NotApplicable => None,
        }
    }
}

/// Parsed form of [`MATRIX`].
static MATRIX_CELLS: LazyLock<HashMap<(Scenario, Scenario), Cell>> = LazyLock::new(parse_matrix);

fn parse_matrix() -> HashMap<(Scenario, Scenario), Cell> {
    let scenario_by = |field: fn(Scenario) -> &'static str, value: &str| {
        Scenario::ALL
            .into_iter()
            .find(|s| field(*s) == value)
            .unwrap_or_else(|| panic!("matrix names an unknown scenario {value:?}"))
    };

    let mut lines = MATRIX.lines().filter(|line| !line.trim().is_empty());
    let header = lines.next().expect("the matrix has a header row");
    let columns: Vec<Scenario> = header
        .split_once('|')
        .expect("the header row is delimited by `|`")
        .1
        .split_whitespace()
        .map(|code| scenario_by(Scenario::code, code))
        .collect();
    assert_eq!(
        columns.len(),
        Scenario::ALL.len(),
        "the matrix header has {} columns but there are {} scenarios",
        columns.len(),
        Scenario::ALL.len(),
    );

    let mut cells = HashMap::new();
    for line in lines {
        let (label, rest) = line
            .split_once('|')
            .expect("a matrix row is delimited by `|`");
        let ours = scenario_by(Scenario::name, label.trim());
        let symbols: Vec<&str> = rest.split_whitespace().collect();
        assert_eq!(
            symbols.len(),
            columns.len(),
            "matrix row {} has {} cells but there are {} columns",
            ours.name(),
            symbols.len(),
            columns.len(),
        );
        for (theirs, symbol) in columns.iter().zip(symbols) {
            let cell = match symbol {
                "!" => Cell::KnownBug,
                "-" => Cell::NotApplicable,
                _ => {
                    let (outcome, parity_gap, looser) =
                        match (symbol.strip_suffix('*'), symbol.strip_suffix('+')) {
                            (Some(outcome), _) => (outcome, true, false),
                            (_, Some(outcome)) => (outcome, false, true),
                            _ => (symbol, false, false),
                        };
                    Cell::Expected(Expected {
                        outcome: Outcome::from_symbol(outcome),
                        parity_gap,
                        looser,
                    })
                }
            };
            assert!(
                cells.insert((ours, *theirs), cell).is_none(),
                "the matrix has two rows for {}",
                ours.name(),
            );
        }
    }
    cells
}

/// Render a grid in [`MATRIX`]'s format, for the `discover` tool.
fn render_matrix(cell: impl Fn(Scenario, Scenario) -> String) -> String {
    let width = Scenario::ALL
        .into_iter()
        .map(|s| s.name().len())
        .max()
        .expect("there is at least one scenario")
        + 1;
    let mut out = format!("{:width$}| ", "");
    for theirs in Scenario::ALL {
        out.push_str(theirs.code());
        out.push(' ');
    }
    for ours in Scenario::ALL {
        out = out.trim_end().to_string();
        out.push('\n');
        out.push_str(&format!("{:width$}| ", ours.name()));
        for theirs in Scenario::ALL {
            out.push_str(&format!("{:<3}", cell(ours, theirs)));
        }
    }
    out.trim_end().to_string()
}

/// Ordered pairs this suite deliberately leaves out of [`MATRIX`],
/// because what the code does with them today is wrong.
///
/// Each is written up below as a `#[ignore]`d test asserting the *correct*
/// behaviour, against the issue named here. Recording the broken behaviour as
/// an expectation instead would make the matrix assert that the bug is still
/// present, and the fix would then have to edit this table to land.
///
/// When a fix lands, remove the pair from here, un-`#[ignore]` its test, which
/// stays as a regression test, and re-run `discover` to pick the cell back up.
const KNOWN_BUGS: &[(Scenario, Scenario, &str)] = &[];

pub(super) fn known_bug(ours: Scenario, theirs: Scenario) -> Option<&'static str> {
    KNOWN_BUGS
        .iter()
        .find(|(o, t, _)| *o == ours && *t == theirs)
        .map(|(_, _, reason)| *reason)
}

/// Why the `*` cells in [`MATRIX`] fall short of [`legacy_bar`], keyed by a
/// scenario on either side of the pair.
///
/// Keyed by scenario rather than by cell because a gap comes from how the
/// resolver treats a kind of operation, not from one particular pairing. When
/// the last `*` cell involving a scenario is closed, its entry goes too.
const PARITY_GAPS: &[(Scenario, &str)] = &[
    (Scenario::ActionReplaceColumn, REWRITE_DROPS_NEWER_OVERLAY),
    (Scenario::ActionDelete, FOOTPRINT_OMITS_MOVED_ROWS),
    (Scenario::Overwrite, OVERWRITE_CLAIMS_THE_MEM_WAL),
    (Scenario::MemWalAttach, ATTACH_FORBIDS_A_REDEFINED_FIELD),
    (
        Scenario::ActionMemWalAttach,
        ATTACH_FORBIDS_A_REDEFINED_FIELD,
    ),
    (Scenario::MemWalAdvance, LEGACY_MEM_WAL_PROGRESS_IS_OPAQUE),
    (
        Scenario::ActionMemWalAdvance,
        MEM_WAL_PROGRESS_REWRITES_THE_WHOLE_ENTRY,
    ),
];

const ATTACH_FORBIDS_A_REDEFINED_FIELD: &str = "a MemWAL attach checked by footprint \
     matches the rows its WAL holds to fields by id and definition as it read them, so it \
     retries over a field dropped or renamed since (`Forbid::FieldsRedefined`, #10474); legacy \
     CreateIndex of the MemWAL over a legacy projection is not checked for this and lands";

const OVERWRITE_CLAIMS_THE_MEM_WAL: &str = "an overwrite claims the MemWAL index, since unlike an \
     ordinary index its compaction progress cannot be rebuilt, so it retries over an action \
     attach; legacy Overwrite over the attach's CreateIndex lands";

const LEGACY_MEM_WAL_PROGRESS_IS_OPAQUE: &str = "legacy UpdateMemWalState has an opaque \
     footprint, since what it compacted is not described by any part, so it retries against \
     every action set on either side; legacy against legacy lands where the arms allow";

const MEM_WAL_PROGRESS_REWRITES_THE_WHOLE_ENTRY: &str = "UpdateCompactedSsTables rewrites the \
     whole MemWAL index entry, so two advances conflict even when they record different \
     shards; legacy lands two UpdateMemWalState commits of different shards";

const REWRITE_DROPS_NEWER_OVERLAY: &str = "an action column replacement's AddDataFile tombstones \
     every overlay on the column, including one committed after it read, so it is kept from \
     commuting with an overlay; legacy DataReplacement keeps the newer overlay and lands";

const FOOTPRINT_OMITS_MOVED_ROWS: &str = "an action set's footprint does not record which rows \
     moved, so an action delete, which asserts the predicate column it read, conflicts with any \
     rows moving out of the fragment, and a delete of a row an action set also deleted conflicts \
     in case the row moved; legacy compares the moved rows with the deleted ones and lands";

/// Why each `+` cell in [`MATRIX`] lands where every legacy analogue pair is
/// stricter: each reason with the cells it explains.
///
/// Lists cells rather than scenarios, unlike [`PARITY_GAPS`]: a looser cell
/// is a soundness claim about one pairing, and a scenario-wide reason would
/// silently vouch for the next pairing that loosens. A reason starting with
/// "suspected bug:" is a cell nobody has shown to be sound; it is recorded so
/// the grid stays honest, not because the behaviour is intended.
const LOOSER_THAN_LEGACY: &[(&str, &[(Scenario, Scenario)])] = &[
    (
        ACTION_DELETE_ONLY_ADDS_A_DELETION_FILE,
        &[
            (Scenario::ActionDelete, Scenario::UpdateRewriteColumns),
            (Scenario::ActionDelete, Scenario::DataReplacement),
            (Scenario::ActionDelete, Scenario::Merge),
            (Scenario::ActionDelete, Scenario::MergeAlterNullability),
            (Scenario::ActionDelete, Scenario::Cast),
            (Scenario::ActionDelete, Scenario::ActionAddColumn),
            (Scenario::ActionDelete, Scenario::ActionReplaceColumn),
        ],
    ),
    (
        WHOLE_FRAGMENT_DELETE_CHECKS_ITS_COLUMN,
        &[
            (Scenario::ActionDeleteWholeFragment, Scenario::DataOverlay),
            (Scenario::ActionDeleteWholeFragment, Scenario::Merge),
            (
                Scenario::ActionDeleteWholeFragment,
                Scenario::MergeAlterNullability,
            ),
        ],
    ),
    (
        TIGHTENING_IS_CHECKED,
        &[
            (Scenario::ProjectAlterNullability, Scenario::ActionAppend),
            (
                Scenario::ProjectAlterNullability,
                Scenario::ActionReplaceColumn,
            ),
            (Scenario::ProjectAlterNullability, Scenario::ActionUpdate),
            (Scenario::ActionAppend, Scenario::ProjectAlterNullability),
            (
                Scenario::ActionAppendAndConfig,
                Scenario::ProjectAlterNullability,
            ),
            (Scenario::ActionUpdate, Scenario::ProjectAlterNullability),
        ],
    ),
    (
        APPEND_ADAPTS_TO_A_DROP,
        &[
            (Scenario::ActionAppend, Scenario::Merge),
            (Scenario::ActionAppend, Scenario::MergeAlterNullability),
            (Scenario::ActionAppendAndConfig, Scenario::Merge),
            (
                Scenario::ActionAppendAndConfig,
                Scenario::MergeAlterNullability,
            ),
            (Scenario::ActionUpdate, Scenario::Merge),
            (Scenario::ActionUpdate, Scenario::MergeAlterNullability),
        ],
    ),
    (
        NULLABLE_ADD_COMMUTES_WITH_APPEND,
        &[
            (Scenario::Append, Scenario::ActionAddColumn),
            (Scenario::ActionAppend, Scenario::ActionAddColumn),
            (Scenario::ActionAppendAndConfig, Scenario::ActionAddColumn),
            (Scenario::ActionAddColumn, Scenario::Append),
            (Scenario::ActionAddColumn, Scenario::ActionAppend),
            (Scenario::ActionAddColumn, Scenario::ActionAppendAndConfig),
        ],
    ),
    (
        SCHEMA_METADATA_COMMUTES_WITH_FIELDS,
        &[
            (Scenario::UpdateConfig, Scenario::ActionAddColumn),
            (Scenario::UpdateConfig, Scenario::ActionRenameColumn),
            (Scenario::ActionUpdateConfig, Scenario::Project),
            (
                Scenario::ActionUpdateConfig,
                Scenario::ProjectAlterNullability,
            ),
            (Scenario::ActionUpdateConfig, Scenario::Merge),
            (
                Scenario::ActionUpdateConfig,
                Scenario::MergeAlterNullability,
            ),
            (Scenario::ActionUpdateConfig, Scenario::Cast),
            (Scenario::ActionUpdateConfig, Scenario::ActionAddColumn),
            (Scenario::ActionUpdateConfig, Scenario::ActionRenameColumn),
            (Scenario::ActionAddColumn, Scenario::UpdateConfig),
            (Scenario::ActionAddColumn, Scenario::ActionUpdateConfig),
            (Scenario::ActionRenameColumn, Scenario::UpdateConfig),
            (Scenario::ActionRenameColumn, Scenario::ActionUpdateConfig),
        ],
    ),
    (
        NEW_FIELD_WRITES_ONLY_ITS_OWN_FILE,
        &[
            (Scenario::ActionAddColumn, Scenario::Delete),
            (Scenario::ActionAddColumn, Scenario::UpdateRewriteColumns),
            (Scenario::ActionAddColumn, Scenario::DataOverlay),
            (Scenario::ActionAddColumn, Scenario::DataReplacement),
            (Scenario::ActionAddColumn, Scenario::Project),
            (Scenario::ActionAddColumn, Scenario::ProjectAlterNullability),
            (Scenario::ActionAddColumn, Scenario::Merge),
            (Scenario::ActionAddColumn, Scenario::MergeAlterNullability),
            (Scenario::ActionAddColumn, Scenario::Cast),
            (Scenario::ActionAddColumn, Scenario::ActionReplaceColumn),
            (Scenario::ActionAddColumn, Scenario::ActionRenameColumn),
            (Scenario::ActionAddColumn, Scenario::ActionDelete),
        ],
    ),
    (
        FIELD_ID_SCOPED_WRITE_KEEPS_ITS_FIELD,
        &[
            (Scenario::UpdateRewriteColumns, Scenario::ActionRenameColumn),
            (Scenario::DataOverlay, Scenario::ActionAddColumn),
            (Scenario::DataOverlay, Scenario::ActionRenameColumn),
            (Scenario::DataReplacement, Scenario::ActionAddColumn),
            (Scenario::DataReplacement, Scenario::ActionRenameColumn),
            (Scenario::ActionReplaceColumn, Scenario::ActionAddColumn),
            (Scenario::ActionReplaceColumn, Scenario::ActionRenameColumn),
            (Scenario::ActionRenameColumn, Scenario::ActionAddColumn),
        ],
    ),
    (
        COMPACTION_COMMUTES_WITH_AN_INDEX_BUILD,
        &[
            (Scenario::CreateIndex, Scenario::ActionRewrite),
            (Scenario::MemWalAttach, Scenario::ActionRewrite),
            (Scenario::ActionCreateIndex, Scenario::ActionRewrite),
            (Scenario::ActionRewrite, Scenario::CreateIndex),
            (Scenario::ActionRewrite, Scenario::MemWalAttach),
            (Scenario::ActionRewrite, Scenario::ActionCreateIndex),
            (Scenario::ActionRewrite, Scenario::ActionMemWalAttach),
        ],
    ),
    (
        MEM_WAL_INDEX_COVERS_NO_DATA,
        &[
            (Scenario::MemWalAttach, Scenario::ActionAddColumn),
            (Scenario::ActionAddColumn, Scenario::MemWalAttach),
            (Scenario::ActionAddColumn, Scenario::ActionMemWalAttach),
            (Scenario::ActionMemWalAttach, Scenario::Rewrite),
            (Scenario::ActionMemWalAttach, Scenario::ActionAddColumn),
            (Scenario::ActionMemWalAttach, Scenario::ActionRewrite),
        ],
    ),
    (
        MEM_WAL_PROGRESS_CLAIMS_ONLY_ITS_INDEX,
        &[
            (Scenario::Append, Scenario::ActionMemWalAdvance),
            (Scenario::Delete, Scenario::ActionMemWalAdvance),
            (Scenario::DeleteWholeFragment, Scenario::ActionMemWalAdvance),
            (Scenario::DataOverlay, Scenario::ActionMemWalAdvance),
            (Scenario::DataReplacement, Scenario::ActionMemWalAdvance),
            (Scenario::CreateIndex, Scenario::ActionMemWalAdvance),
            (Scenario::ActionAppend, Scenario::ActionMemWalAdvance),
            (Scenario::ActionAddColumn, Scenario::ActionMemWalAdvance),
            (Scenario::ActionReplaceColumn, Scenario::ActionMemWalAdvance),
            (Scenario::ActionCreateIndex, Scenario::ActionMemWalAdvance),
            (
                Scenario::ActionAppendAndIndex,
                Scenario::ActionMemWalAdvance,
            ),
            (Scenario::ActionDelete, Scenario::ActionMemWalAdvance),
            (
                Scenario::ActionDeleteWholeFragment,
                Scenario::ActionMemWalAdvance,
            ),
            (Scenario::ActionMemWalAdvance, Scenario::Append),
            (Scenario::ActionMemWalAdvance, Scenario::Delete),
            (Scenario::ActionMemWalAdvance, Scenario::DeleteWholeFragment),
            (Scenario::ActionMemWalAdvance, Scenario::DataOverlay),
            (Scenario::ActionMemWalAdvance, Scenario::DataReplacement),
            (Scenario::ActionMemWalAdvance, Scenario::ActionAppend),
            (Scenario::ActionMemWalAdvance, Scenario::ActionAddColumn),
            (Scenario::ActionMemWalAdvance, Scenario::ActionReplaceColumn),
            (Scenario::ActionMemWalAdvance, Scenario::ActionDelete),
            (
                Scenario::ActionMemWalAdvance,
                Scenario::ActionDeleteWholeFragment,
            ),
        ],
    ),
    (
        MEM_WAL_TAKES_A_NON_KEY_CHANGE,
        &[
            (Scenario::Project, Scenario::ActionMemWalAdvance),
            (
                Scenario::ProjectAlterNullability,
                Scenario::ActionMemWalAdvance,
            ),
            (Scenario::Merge, Scenario::ActionMemWalAttach),
            (Scenario::Merge, Scenario::ActionMemWalAdvance),
            (
                Scenario::MergeAlterNullability,
                Scenario::ActionMemWalAttach,
            ),
            (
                Scenario::MergeAlterNullability,
                Scenario::ActionMemWalAdvance,
            ),
            (Scenario::ActionRenameColumn, Scenario::ActionMemWalAdvance),
        ],
    ),
];

const ACTION_DELETE_ONLY_ADDS_A_DELETION_FILE: &str = "an action delete adds a deletion file \
     and asserts the column its predicate read, so a concurrent rewrite of another column, or \
     a schema change that leaves that column's values alone, commutes with it; legacy Delete \
     conflicts with them by operation kind (#10479)";

const WHOLE_FRAGMENT_DELETE_CHECKS_ITS_COLUMN: &str = "an action whole-fragment delete asserts \
     only the column its predicate read, so a write or drop of another column commutes with it; \
     legacy Delete removing the fragment conflicts by operation kind (#10479)";

const TIGHTENING_IS_CHECKED: &str = "a nullability tightening is checked against the values \
     written since it read (`Footprint::tightenings`), not assumed broken by every write; \
     a write of other fields or of non-null values commutes with it (#10474, #10479)";

const APPEND_ADAPTS_TO_A_DROP: &str = "rows minted over a committed drop leave the dropped field \
     out of their files (`forget_dropped_fields`), as legacy Append over Project does (#10474)";

const NULLABLE_ADD_COMMUTES_WITH_APPEND: &str = "a nullable column added beside a concurrent \
     append reads null for the appended rows, which is what an add over those rows would \
     write; the oracle exempts exactly that difference (#10474)";

const SCHEMA_METADATA_COMMUTES_WITH_FIELDS: &str = "a schema metadata edit and a change to \
     fields touch disjoint parts of the schema, so they commute (#10474 footprint test \
     \"a projection and a schema metadata edit\")";

const NEW_FIELD_WRITES_ONLY_ITS_OWN_FILE: &str = "an added field writes a file binding only its \
     freshly minted id, which nothing concurrent can reference, so it commutes with writes and \
     schema changes to other fields (#10474, `add_field.rs`)";

const FIELD_ID_SCOPED_WRITE_KEEPS_ITS_FIELD: &str = "the write names its field by id, and a \
     concurrent rename or nullable add keeps that id and its values, so the write still lands \
     on the field it read; legacy pending operations are resolved through footprints here \
     (#10474)";

const COMPACTION_COMMUTES_WITH_AN_INDEX_BUILD: &str = "an action compaction and an index build \
     land over each other in either order; the index keeps naming the compacted fragments, \
     which readers drop, unless a reuse index records the move (#10486)";

const MEM_WAL_INDEX_COVERS_NO_DATA: &str = "the MemWAL index entry binds no field and covers no \
     fragment (`AddIndexSegment` lets it alone omit coverage), so a compaction or a nullable \
     add commutes with attaching it (#10474 `test_a_memwal_over_a_schema_change`: over an \
     add lands)";

const MEM_WAL_PROGRESS_CLAIMS_ONLY_ITS_INDEX: &str = "`UpdateCompactedSsTables` claims only the \
     MemWAL index entry it rewrites, so a write that leaves that entry alone and redefines no \
     field commutes with it; legacy treats `UpdateMemWalState` as opaque, since what it \
     compacted is not described by any footprint part";

const MEM_WAL_TAKES_A_NON_KEY_CHANGE: &str = "a drop or rename of a non-key field leaves every \
     surviving field's id and type alone, which a MemWAL can take; #10474 refuses only a cast, \
     a tightening, and a key rename or drop when building the manifest";

fn looser_reason(ours: Scenario, theirs: Scenario) -> Option<&'static str> {
    LOOSER_THAN_LEGACY
        .iter()
        .find(|(_, cells)| cells.contains(&(ours, theirs)))
        .map(|(reason, _)| *reason)
}

fn parity_gap_reason(ours: Scenario, theirs: Scenario) -> Option<&'static str> {
    [ours, theirs].into_iter().find_map(|scenario| {
        PARITY_GAPS
            .iter()
            .find(|(gap, _)| *gap == scenario)
            .map(|(_, reason)| *reason)
    })
}

fn expectation(ours: Scenario, theirs: Scenario) -> Option<Outcome> {
    MATRIX_CELLS
        .get(&(ours, theirs))
        .and_then(|cell| cell.expected())
        .map(|cell| cell.outcome)
}

/// The least permissive outcome a pair may have and still be at legacy parity:
/// the strictest outcome among the pairs of its legacy analogues.
///
/// For a pair of legacy scenarios this is just its own outcome. `None` when an
/// analogue pair is excluded as a known bug, since there is then no legacy
/// behaviour to hold it to.
fn legacy_bar(
    ours: Scenario,
    theirs: Scenario,
    outcome: impl Fn(Scenario, Scenario) -> Option<Outcome>,
) -> Option<Outcome> {
    let mut bar: Option<Outcome> = None;
    for ours in ours.analogues() {
        for theirs in theirs.analogues() {
            let analogue = outcome(ours, theirs)?;
            if bar.is_none_or(|bar| analogue.permissiveness() < bar.permissiveness()) {
                bar = Some(analogue);
            }
        }
    }
    bar
}

/// Whether `outcome` falls short of `ours` over `theirs`'s [`legacy_bar`].
fn stricter_than_legacy(
    ours: Scenario,
    theirs: Scenario,
    outcome: Outcome,
    legacy: impl Fn(Scenario, Scenario) -> Option<Outcome>,
) -> bool {
    legacy_bar(ours, theirs, legacy)
        .is_some_and(|bar| outcome.permissiveness() < bar.permissiveness())
}

/// The most permissive outcome among the pairs of a cell's legacy analogues:
/// the mirror of [`legacy_bar`].
///
/// A cell above this lands, or retries, where no legacy commit sequence that
/// does the same work would, so whatever made legacy refuse is no longer being
/// checked. `None` when an analogue pair is excluded as a known bug.
fn legacy_ceiling(
    ours: Scenario,
    theirs: Scenario,
    outcome: impl Fn(Scenario, Scenario) -> Option<Outcome>,
) -> Option<Outcome> {
    let mut ceiling: Option<Outcome> = None;
    for ours in ours.analogues() {
        for theirs in theirs.analogues() {
            let analogue = outcome(ours, theirs)?;
            if ceiling.is_none_or(|ceiling| analogue.permissiveness() > ceiling.permissiveness()) {
                ceiling = Some(analogue);
            }
        }
    }
    ceiling
}

/// Whether `ours` lands over `theirs` where its [`legacy_ceiling`] does not.
///
/// Only landing counts. A retryable conflict where legacy is incompatible
/// changes how a writer is told no, not what ends up in the table: a retry
/// rebuilds against the new version, so it cannot commit anything unsound.
fn looser_than_legacy(
    ours: Scenario,
    theirs: Scenario,
    outcome: Outcome,
    legacy: impl Fn(Scenario, Scenario) -> Option<Outcome>,
) -> bool {
    outcome == Outcome::Lands
        && legacy_ceiling(ours, theirs, legacy).is_some_and(|ceiling| ceiling != Outcome::Lands)
}

/// What one cell produces: the verdict, and — when `ours` landed — the dataset
/// `theirs` committed alongside the one `ours` committed.
type Landing = (Outcome, Option<(Arc<Dataset>, Dataset)>);

/// Run one ordered pair: stage `ours` against the fixture, land `theirs`
/// underneath it, then commit `ours` so it has to rebase over `theirs`.
///
/// `ours` always works on fragment 0; `placement` says which fragment `theirs`
/// touches, which is what the `placement` module varies.
///
/// Returns the observed outcome and, when it landed, the dataset `theirs`
/// produced alongside the one `ours` produced.
///
/// Boxed rather than a plain `async fn`: three commit sequences over a
/// four-column fixture make the future large enough to trip
/// `clippy::large_futures` at every caller, and boxing once here is one comment
/// instead of four.
pub(super) fn run(
    ours: Scenario,
    theirs: Scenario,
    placement: Placement,
) -> BoxFuture<'static, Landing> {
    Box::pin(async move {
        let base = fixture_for([ours, theirs]).await;

        let staged: Staged = ours
            .stage(&base)
            .await
            .unwrap_or_else(|e| panic!("staging {} failed: {e}", ours.name()));

        let concurrent = theirs
            .stage_with(&base, placement)
            .await
            .unwrap_or_else(|e| panic!("staging {} failed: {e}", theirs.name()));
        let after_theirs = Arc::new(
            concurrent
                .commit(&base)
                .await
                .unwrap_or_else(|e| panic!("{} could not land uncontended: {e}", theirs.name())),
        );

        let result = staged.commit(&base).await;
        let outcome = Outcome::of(&result);
        let landed = result.ok().map(|dataset| (after_theirs, dataset));
        (outcome, landed)
    })
}

/// Every ordered pair in one row of the matrix, plus the invariant battery on
/// each landing.
///
/// One test per row rather than per cell: a row is twelve commits against a
/// six-row in-memory dataset, which stays well inside the per-test budget while
/// keeping a failure pinned to a named row.
#[rstest]
#[case::append(Scenario::Append)]
#[case::delete(Scenario::Delete)]
#[case::delete_whole_fragment(Scenario::DeleteWholeFragment)]
#[case::update_rewrite_rows(Scenario::UpdateRewriteRows)]
#[case::update_rewrite_columns(Scenario::UpdateRewriteColumns)]
#[case::data_overlay(Scenario::DataOverlay)]
#[case::data_replacement(Scenario::DataReplacement)]
#[case::project(Scenario::Project)]
#[case::project_alter_nullability(Scenario::ProjectAlterNullability)]
#[case::merge(Scenario::Merge)]
#[case::merge_alter_nullability(Scenario::MergeAlterNullability)]
#[case::cast(Scenario::Cast)]
#[case::create_index(Scenario::CreateIndex)]
#[case::rewrite(Scenario::Rewrite)]
#[case::overwrite(Scenario::Overwrite)]
#[case::restore(Scenario::Restore)]
#[case::update_config(Scenario::UpdateConfig)]
#[case::mem_wal_attach(Scenario::MemWalAttach)]
#[case::mem_wal_advance(Scenario::MemWalAdvance)]
#[case::action_append(Scenario::ActionAppend)]
#[case::action_update_config(Scenario::ActionUpdateConfig)]
#[case::action_append_and_config(Scenario::ActionAppendAndConfig)]
#[case::action_add_column(Scenario::ActionAddColumn)]
#[case::action_replace_column(Scenario::ActionReplaceColumn)]
#[case::action_rename_column(Scenario::ActionRenameColumn)]
#[case::action_create_index(Scenario::ActionCreateIndex)]
#[case::action_append_and_index(Scenario::ActionAppendAndIndex)]
#[case::action_delete(Scenario::ActionDelete)]
#[case::action_delete_whole_fragment(Scenario::ActionDeleteWholeFragment)]
#[case::action_update(Scenario::ActionUpdate)]
#[case::action_rewrite(Scenario::ActionRewrite)]
#[case::action_mem_wal_attach(Scenario::ActionMemWalAttach)]
#[case::action_mem_wal_advance(Scenario::ActionMemWalAdvance)]
#[tokio::test]
async fn matrix_row(#[case] ours: Scenario) {
    for theirs in Scenario::ALL {
        if known_bug(ours, theirs).is_some() || !Scenario::applicable(ours, theirs) {
            continue;
        }
        let expected = expectation(ours, theirs).unwrap_or_else(|| {
            panic!(
                "({}, {}) is neither in EXPECTATIONS nor in KNOWN_BUGS; re-run `discover`",
                ours.name(),
                theirs.name(),
            )
        });
        let context = format!("({} over {})", ours.name(), theirs.name());
        let (outcome, landed) = run(ours, theirs, Placement::Same).await;
        let gap = MATRIX_CELLS[&(ours, theirs)]
            .expected()
            .filter(|cell| cell.parity_gap)
            .and_then(|_| parity_gap_reason(ours, theirs))
            .map(|reason| format!(" (a known parity gap: {reason})"))
            .unwrap_or_default();
        assert_eq!(
            outcome, expected,
            "{context}: expected {expected:?}{gap} but observed {outcome:?}",
        );
        if let Some((before, after)) = landed {
            invariants::check_all(&before, &after, ours, &context).await;
            // Boxed: the oracle runs a whole second commit sequence, so its
            // future is large enough to trip `clippy::large_futures` inline.
            Box::pin(oracle::check(
                MATRIX_ISOLATION,
                ours,
                theirs,
                Placement::Same,
                &after,
                &context,
            ))
            .await;
        }
    }
}

/// Every scenario must land and read back correctly with nothing to rebase
/// over.
///
/// This is the harness's own precondition: a matrix cell that fails is only
/// evidence about conflict resolution if the operation is sound on its own.
#[rstest]
#[case::append(Scenario::Append)]
#[case::delete(Scenario::Delete)]
#[case::delete_whole_fragment(Scenario::DeleteWholeFragment)]
#[case::update_rewrite_rows(Scenario::UpdateRewriteRows)]
#[case::update_rewrite_columns(Scenario::UpdateRewriteColumns)]
#[case::data_overlay(Scenario::DataOverlay)]
#[case::data_replacement(Scenario::DataReplacement)]
#[case::project(Scenario::Project)]
#[case::project_alter_nullability(Scenario::ProjectAlterNullability)]
#[case::merge(Scenario::Merge)]
#[case::merge_alter_nullability(Scenario::MergeAlterNullability)]
#[case::cast(Scenario::Cast)]
#[case::create_index(Scenario::CreateIndex)]
#[case::rewrite(Scenario::Rewrite)]
#[case::overwrite(Scenario::Overwrite)]
#[case::restore(Scenario::Restore)]
#[case::update_config(Scenario::UpdateConfig)]
#[case::mem_wal_attach(Scenario::MemWalAttach)]
#[case::mem_wal_advance(Scenario::MemWalAdvance)]
#[case::action_append(Scenario::ActionAppend)]
#[case::action_update_config(Scenario::ActionUpdateConfig)]
#[case::action_append_and_config(Scenario::ActionAppendAndConfig)]
#[case::action_add_column(Scenario::ActionAddColumn)]
#[case::action_replace_column(Scenario::ActionReplaceColumn)]
#[case::action_rename_column(Scenario::ActionRenameColumn)]
#[case::action_create_index(Scenario::ActionCreateIndex)]
#[case::action_append_and_index(Scenario::ActionAppendAndIndex)]
#[case::action_delete(Scenario::ActionDelete)]
#[case::action_delete_whole_fragment(Scenario::ActionDeleteWholeFragment)]
#[case::action_update(Scenario::ActionUpdate)]
#[case::action_rewrite(Scenario::ActionRewrite)]
#[case::action_mem_wal_attach(Scenario::ActionMemWalAttach)]
#[case::action_mem_wal_advance(Scenario::ActionMemWalAdvance)]
#[tokio::test]
async fn scenario_lands_uncontended(#[case] scenario: Scenario) {
    let base = fixture_for([scenario, scenario]).await;
    let staged = scenario
        .stage(&base)
        .await
        .unwrap_or_else(|e| panic!("staging {} failed: {e}", scenario.name()));
    let committed = staged
        .commit(&base)
        .await
        .unwrap_or_else(|e| panic!("{} could not land uncontended: {e}", scenario.name()));
    let context = format!("({} uncontended)", scenario.name());
    invariants::check_all(&base, &committed, scenario, &context).await;
}

/// The matrix must cover the whole grid, and its exclusions must be exactly the
/// pairs [`KNOWN_BUGS`] documents.
///
/// The grid and the bug list are separate on purpose — the grid says which cells
/// are excluded, the list says why and against which issue — so they have to be
/// held to agreeing.
#[test]
fn matrix_is_total() {
    assert_eq!(
        MATRIX_CELLS.len(),
        Scenario::ALL.len() * Scenario::ALL.len(),
        "the matrix does not cover every ordered pair",
    );
    for ours in Scenario::ALL {
        for theirs in Scenario::ALL {
            let cell = MATRIX_CELLS.get(&(ours, theirs)).unwrap_or_else(|| {
                panic!(
                    "({}, {}) is missing from the matrix; re-run `discover`",
                    ours.name(),
                    theirs.name()
                )
            });
            let bug = known_bug(ours, theirs);
            assert_eq!(
                *cell == Cell::KnownBug,
                bug.is_some(),
                "({}, {}) is {:?} in the matrix but {} in KNOWN_BUGS",
                ours.name(),
                theirs.name(),
                cell,
                if bug.is_some() { "listed" } else { "absent" },
            );
            assert_eq!(
                *cell == Cell::NotApplicable,
                !Scenario::applicable(ours, theirs),
                "({}, {}) is {:?} in the matrix, but Scenario::applicable says {}",
                ours.name(),
                theirs.name(),
                cell,
                Scenario::applicable(ours, theirs),
            );
        }
    }
}

/// Every cell must be at least as permissive as its [`legacy_bar`], unless it
/// is marked `*` as a known gap with a reason in [`PARITY_GAPS`], and every `*`
/// must still be a gap.
///
/// Reads the grid rather than running anything: `matrix_row` already holds each
/// cell to what the code does.
#[test]
fn matrix_is_at_legacy_parity() {
    let mut explained = HashSet::new();
    for ours in Scenario::ALL {
        for theirs in Scenario::ALL {
            let Some(cell) = MATRIX_CELLS[&(ours, theirs)].expected() else {
                continue;
            };
            if cell.parity_gap {
                assert!(
                    parity_gap_reason(ours, theirs).is_some(),
                    "({} over {}) is marked `*` but neither side has a reason in PARITY_GAPS",
                    ours.name(),
                    theirs.name(),
                );
                explained.extend([ours, theirs]);
            }
            let stricter = stricter_than_legacy(ours, theirs, cell.outcome, expectation);
            let bar = legacy_bar(ours, theirs, expectation);
            assert!(
                !stricter || cell.parity_gap,
                "({} over {}) is {:?}, stricter than its legacy analogues' {bar:?}. Make it at \
                 least as permissive, or mark the cell `*` as a known gap",
                ours.name(),
                theirs.name(),
                cell.outcome,
            );
            assert!(
                stricter || !cell.parity_gap,
                "({} over {}) is marked `*` but {:?} is no stricter than its legacy analogues' \
                 {bar:?}; drop the marker",
                ours.name(),
                theirs.name(),
                cell.outcome,
            );
        }
    }
    for (scenario, _) in PARITY_GAPS {
        assert!(
            explained.contains(scenario),
            "PARITY_GAPS explains {} but no `*` cell involves it any more; drop the entry",
            scenario.name(),
        );
    }
}

/// No cell may land where its [`legacy_ceiling`] does not, unless it is marked
/// `+` with a reason in [`LOOSER_THAN_LEGACY`], and every `+` cell and entry
/// must still be looser.
///
/// The safety half of [`matrix_is_at_legacy_parity`]: that test stops an action
/// set from conflicting where legacy lands, this one stops it from landing
/// where legacy conflicts without someone having said why that is sound.
#[test]
fn matrix_is_no_looser_than_legacy() {
    for ours in Scenario::ALL {
        for theirs in Scenario::ALL {
            let Some(cell) = MATRIX_CELLS[&(ours, theirs)].expected() else {
                continue;
            };
            let looser = looser_than_legacy(ours, theirs, cell.outcome, expectation);
            let ceiling = legacy_ceiling(ours, theirs, expectation);
            assert!(
                !looser || cell.looser,
                "({} over {}) is {:?}, but its legacy analogues are at most {ceiling:?}. Make it \
                 conflict, or mark the cell `+` with a reason in LOOSER_THAN_LEGACY",
                ours.name(),
                theirs.name(),
                cell.outcome,
            );
            assert!(
                looser || !cell.looser,
                "({} over {}) is marked `+` but {:?} is no looser than its legacy analogues' \
                 {ceiling:?}; drop the marker and its LOOSER_THAN_LEGACY entry",
                ours.name(),
                theirs.name(),
                cell.outcome,
            );
            assert_eq!(
                cell.looser,
                looser_reason(ours, theirs).is_some(),
                "({} over {}) is {} `+` but {} in LOOSER_THAN_LEGACY",
                ours.name(),
                theirs.name(),
                if cell.looser { "marked" } else { "not marked" },
                if cell.looser {
                    "has no reason"
                } else {
                    "has a stale entry"
                },
            );
        }
    }
    for (_, cells) in LOOSER_THAN_LEGACY {
        for (ours, theirs) in *cells {
            assert!(
                MATRIX_CELLS[&(*ours, *theirs)].expected().is_some(),
                "LOOSER_THAN_LEGACY explains ({} over {}), which the matrix no longer asserts; \
                 drop the entry",
                ours.name(),
                theirs.name(),
            );
        }
    }
}

/// A `Delete` must not drop an overlay that landed concurrently.
///
/// Regression test for <https://github.com/lance-format/lance/issues/9216>.
/// `Operation::Delete`'s apply replaced the fragment entry wholesale from a
/// post-image built at the read version, and — unlike `Operation::Update`'s arm
/// — did not carry `overlays` forward. `check_delete_txn` explicitly permits a
/// concurrent `DataOverlay`, so the pair landed and the overlay was silently
/// lost. Ordering-dependent: overlay-after-delete was fine.
///
/// The loss was observable from a plain scan, not just from the manifest: the
/// overlaid cell reverts to its base value.
#[tokio::test]
async fn delete_must_not_drop_a_concurrent_overlay() {
    let base = fixture().await;
    let staged = Scenario::Delete.stage(&base).await.unwrap();

    let overlay = Scenario::DataOverlay.stage(&base).await.unwrap();
    let after_overlay = overlay.commit(&base).await.unwrap();
    let overlaid = after_overlay.scan().try_into_batch().await.unwrap();
    assert!(
        int_column(&overlaid, "c").contains(&OVERLAY_VALUE),
        "precondition: the overlay is visible before the delete",
    );

    let committed = staged.commit(&base).await.unwrap();
    let after = committed.scan().try_into_batch().await.unwrap();
    assert!(
        int_column(&after, "c").contains(&OVERLAY_VALUE),
        "the delete dropped the concurrently committed overlay: `c` reads back as {:?}, \
         with the overlaid value {OVERLAY_VALUE} gone",
        int_column(&after, "c"),
    );
}

/// A stale `Delete` must not remove a row a concurrent `DataOverlay` moved out
/// of its predicate.
///
/// Regression test for <https://github.com/lance-format/lance/issues/12291>.
/// The delete picks its rows by reading values at its read version, and
/// `check_delete_txn` let it commit over any concurrent overlay, including one
/// that changed exactly those values. It now conflicts when the overlay covers
/// a row it deletes, and the retry re-evaluates the predicate.
#[tokio::test]
async fn stale_delete_must_not_remove_a_row_an_overlay_moved_out_of_its_predicate() {
    let stale = fixture().await;
    // `c` is `a + 100`; the overlay sets it to `OVERLAY_VALUE` on `a = 2`.
    let overlay = Scenario::DataOverlay.stage(&stale).await.unwrap();
    overlay.commit(&stale).await.unwrap();

    // At the stale read version this matches every row but `a = 0`.
    let deleted = DeleteBuilder::new(stale.clone(), "c >= 101")
        .execute()
        .await
        .unwrap();

    let after = deleted.new_dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(
        int_column(&after, "a"),
        vec![0, 2],
        "the stale delete removed `a = 2`, whose `c` the overlay had already moved out of \
         the predicate",
    );
    assert_eq!(int_column(&after, "c"), vec![100, OVERLAY_VALUE]);
    assert_eq!(deleted.num_deleted_rows, 4);
}

async fn commit_single_cell_overlay(
    dataset: &Arc<Dataset>,
    fragment_id: usize,
    offset: u32,
    column: &str,
    value: i32,
) -> Dataset {
    let fragment = dataset.get_fragment(fragment_id).unwrap();
    let overlay_schema = dataset.schema().project(&[column]).unwrap();
    let mut writer = fragment.write_overlay(&overlay_schema).await.unwrap();
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new(ROW_ADDR, DataType::UInt64, false),
            ArrowField::new(column, DataType::Int32, column != "a"),
        ])),
        vec![
            Arc::new(UInt64Array::from(vec![u64::from(
                RowAddress::new_from_parts(fragment_id as u32, offset),
            )])),
            Arc::new(Int32Array::from(vec![value])),
        ],
    )
    .unwrap();
    writer.write_batch(&batch).await.unwrap();
    let group = writer
        .finish()
        .await
        .unwrap()
        .expect("single-cell overlay must produce a group");
    let txn = Transaction::new_from_version(
        dataset.manifest.version,
        Operation::DataOverlay {
            groups: vec![group],
        },
    );
    CommitBuilder::new(dataset.clone())
        .execute(txn)
        .await
        .unwrap()
}

fn key_only_batch(keys: Vec<i32>) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Int32,
            false,
        )])),
        vec![Arc::new(Int32Array::from(keys))],
    )
    .unwrap()
}

fn full_fixture_batch(keys: Vec<i32>) -> RecordBatch {
    let b: Vec<i32> = keys.iter().map(|a| a * 10).collect();
    let c: Vec<i32> = keys.iter().map(|a| a + 100).collect();
    let d: Vec<i32> = keys.iter().map(|a| a + 200).collect();
    RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, true),
            ArrowField::new("c", DataType::Int32, true),
            ArrowField::new("d", DataType::Int32, true),
        ])),
        vec![
            Arc::new(Int32Array::from(keys)),
            Arc::new(Int32Array::from(b)),
            Arc::new(Int32Array::from(c)),
            Arc::new(Int32Array::from(d)),
        ],
    )
    .unwrap()
}

#[derive(Debug, Clone, Copy)]
enum DeleteOnlyMergeCase {
    WhenMatchedDelete,
    WhenNotMatchedBySourceDelete,
    WhenMatchedDeleteWithZeroInserts,
    WholeFragmentFullSelection,
    WholeFragmentNoAffectedRows,
    ControlOverlayOnKeptRow,
}

/// A stale delete-only `merge_insert` (`Operation::Update` with empty
/// `new_fragments`) must retry when a concurrent `DataOverlay` covers a row it
/// removes, and must stay compatible when the overlay only covers rows it keeps.
#[rstest]
#[case::when_matched_delete(DeleteOnlyMergeCase::WhenMatchedDelete)]
#[case::when_not_matched_by_source_delete(DeleteOnlyMergeCase::WhenNotMatchedBySourceDelete)]
#[case::when_matched_delete_zero_inserts(DeleteOnlyMergeCase::WhenMatchedDeleteWithZeroInserts)]
#[case::whole_fragment_full_selection(DeleteOnlyMergeCase::WholeFragmentFullSelection)]
#[case::whole_fragment_no_affected_rows(DeleteOnlyMergeCase::WholeFragmentNoAffectedRows)]
#[case::control_overlay_on_kept_row(DeleteOnlyMergeCase::ControlOverlayOnKeptRow)]
#[tokio::test]
async fn stale_delete_only_merge_insert_conflicts_with_concurrent_data_overlay(
    #[case] kind: DeleteOnlyMergeCase,
) {
    let stale = fixture().await;

    let build_job = |dataset: Arc<Dataset>| -> (crate::dataset::MergeInsertJob, RecordBatch) {
        match kind {
            DeleteOnlyMergeCase::WhenMatchedDelete => {
                let mut builder = MergeInsertBuilder::try_new(dataset, vec!["a".into()]).unwrap();
                builder
                    .when_matched(WhenMatched::Delete)
                    .when_not_matched(WhenNotMatched::DoNothing);
                (builder.try_build().unwrap(), key_only_batch(vec![1, 2]))
            }
            DeleteOnlyMergeCase::WhenNotMatchedBySourceDelete => {
                let delete_if =
                    WhenNotMatchedBySource::delete_if(dataset.as_ref(), "c >= 101").unwrap();
                let mut builder = MergeInsertBuilder::try_new(dataset, vec!["a".into()]).unwrap();
                builder
                    .when_matched(WhenMatched::DoNothing)
                    .when_not_matched(WhenNotMatched::DoNothing)
                    .when_not_matched_by_source(delete_if);
                (builder.try_build().unwrap(), key_only_batch(vec![0]))
            }
            DeleteOnlyMergeCase::WhenMatchedDeleteWithZeroInserts => {
                let mut builder = MergeInsertBuilder::try_new(dataset, vec!["a".into()]).unwrap();
                builder
                    .when_matched(WhenMatched::Delete)
                    .when_not_matched(WhenNotMatched::InsertAll);
                (builder.try_build().unwrap(), full_fixture_batch(vec![1, 2]))
            }
            DeleteOnlyMergeCase::WholeFragmentFullSelection
            | DeleteOnlyMergeCase::WholeFragmentNoAffectedRows => {
                let mut builder = MergeInsertBuilder::try_new(dataset, vec!["a".into()]).unwrap();
                builder
                    .when_matched(WhenMatched::Delete)
                    .when_not_matched(WhenNotMatched::DoNothing);
                (builder.try_build().unwrap(), key_only_batch(vec![0, 1, 2]))
            }
            DeleteOnlyMergeCase::ControlOverlayOnKeptRow => {
                let mut builder = MergeInsertBuilder::try_new(dataset, vec!["a".into()]).unwrap();
                builder
                    .when_matched(WhenMatched::Delete)
                    .when_not_matched(WhenNotMatched::DoNothing);
                (builder.try_build().unwrap(), key_only_batch(vec![1]))
            }
        }
    };

    // Stage the delete-only merge_insert at the stale read version.
    let (staged_job, staged_source) = build_job(stale.clone());
    let staged = staged_job
        .execute_uncommitted_batches(vec![staged_source])
        .await
        .unwrap();
    let Operation::Update {
        removed_fragment_ids,
        updated_fragments,
        new_fragments,
        ..
    } = &staged.transaction.operation
    else {
        panic!(
            "expected delete-only merge_insert to stage Operation::Update, got {:?}",
            staged.transaction.operation
        );
    };
    assert!(
        new_fragments.is_empty(),
        "test requires a delete-only Update with empty new_fragments"
    );
    if matches!(
        kind,
        DeleteOnlyMergeCase::WholeFragmentFullSelection
            | DeleteOnlyMergeCase::WholeFragmentNoAffectedRows
    ) {
        assert_eq!(removed_fragment_ids, &vec![0]);
        assert!(updated_fragments.is_empty());
    }

    // Commit a concurrent DataOverlay on fragment 0, offset 2 (originally a=2, c=102).
    match kind {
        DeleteOnlyMergeCase::WhenNotMatchedBySourceDelete
        | DeleteOnlyMergeCase::ControlOverlayOnKeptRow => {
            commit_single_cell_overlay(&stale, 0, 2, "c", OVERLAY_VALUE).await;
        }
        DeleteOnlyMergeCase::WhenMatchedDelete
        | DeleteOnlyMergeCase::WhenMatchedDeleteWithZeroInserts
        | DeleteOnlyMergeCase::WholeFragmentFullSelection
        | DeleteOnlyMergeCase::WholeFragmentNoAffectedRows => {
            commit_single_cell_overlay(&stale, 0, 2, "a", 99).await;
        }
    }

    // Committing the staged transaction directly must conflict on overlaid
    // removed rows and land without conflict when the overlay only covers kept rows.
    let mut commit_builder = CommitBuilder::new(stale.clone()).with_max_retries(0);
    match kind {
        DeleteOnlyMergeCase::WholeFragmentFullSelection => {
            let mut full = RowAddrTreeMap::new();
            full.insert_fragment(0);
            commit_builder = commit_builder.with_affected_rows(full);
        }
        DeleteOnlyMergeCase::WholeFragmentNoAffectedRows => {}
        _ => {
            commit_builder =
                commit_builder.with_affected_rows(staged.affected_rows.clone().unwrap());
        }
    }
    let staged_commit = commit_builder.execute(staged.transaction).await;

    if matches!(kind, DeleteOnlyMergeCase::ControlOverlayOnKeptRow) {
        let committed = staged_commit
            .expect("delete-only merge_insert must land over an overlay on a kept row");
        let after = committed.scan().try_into_batch().await.unwrap();
        assert_eq!(int_column(&after, "a"), vec![0, 2, 3, 4, 5]);
        assert_eq!(
            int_column(&after, "c"),
            vec![100, OVERLAY_VALUE, 103, 104, 105]
        );
        return;
    }

    let err = staged_commit.expect_err(
        "stale delete-only merge_insert must conflict instead of deleting an overlaid row",
    );
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. }),
        "expected RetryableCommitConflict, got {err:?}"
    );
    assert!(err.to_string().contains("DataOverlay"), "{err}");

    // Now run the same merge_insert end to end from the stale handle: it must
    // retry against the overlaid version and preserve the overlaid row.
    let (retry_job, retry_source) = build_job(stale.clone());
    let (merged, stats) = retry_job.execute_batches(vec![retry_source]).await.unwrap();
    assert!(
        stats.num_attempts >= 2,
        "expected merge_insert to retry on conflict, got {} attempt(s)",
        stats.num_attempts
    );
    let after = merged.scan().try_into_batch().await.unwrap();
    let mut keys = int_column(&after, "a");
    keys.sort_unstable();
    match kind {
        DeleteOnlyMergeCase::WhenMatchedDelete => {
            assert_eq!(keys, vec![0, 3, 4, 5, 99]);
            assert_eq!(stats.num_deleted_rows, 1);
        }
        DeleteOnlyMergeCase::WhenNotMatchedBySourceDelete => {
            assert_eq!(int_column(&after, "a"), vec![0, 2]);
            assert_eq!(int_column(&after, "c"), vec![100, OVERLAY_VALUE]);
            assert_eq!(stats.num_deleted_rows, 4);
        }
        DeleteOnlyMergeCase::WhenMatchedDeleteWithZeroInserts => {
            assert_eq!(keys, vec![0, 2, 3, 4, 5, 99]);
            assert_eq!(stats.num_deleted_rows, 1);
            assert_eq!(stats.num_inserted_rows, 1);
        }
        DeleteOnlyMergeCase::WholeFragmentFullSelection
        | DeleteOnlyMergeCase::WholeFragmentNoAffectedRows => {
            assert_eq!(keys, vec![3, 4, 5, 99]);
            assert_eq!(stats.num_deleted_rows, 2);
        }
        DeleteOnlyMergeCase::ControlOverlayOnKeptRow => unreachable!(),
    }
}

/// A `Delete` must not reinstate a data file a concurrent `Project` pruned.
///
/// Regression test for <https://github.com/lance-format/lance/issues/9217>.
/// Same mechanism as the overlay bug: the post-image was built before the
/// `Project` landed, so a file the projection dropped whole came back. The
/// resulting manifest had a data file none of whose fields are in the schema,
/// which also pushed `Manifest::max_field_id` back up over a field id the
/// projection had retired — so a later write can mint an id that is already in
/// a data file.
#[tokio::test]
async fn delete_must_not_reinstate_a_pruned_data_file() {
    let base = fixture().await;
    let staged = Scenario::Delete.stage(&base).await.unwrap();

    let project = Scenario::Project.stage(&base).await.unwrap();
    let after_project = project.commit(&base).await.unwrap();
    assert_eq!(
        after_project.fragments()[0].files.len(),
        2,
        "precondition: the projection pruned `c`'s data file, leaving `a`/`b`'s and `d`'s",
    );
    let watermark = after_project.manifest.max_field_id();
    let file_fields = |dataset: &Dataset| {
        dataset.fragments()[0]
            .files
            .iter()
            .map(|f| f.fields.clone())
            .collect::<Vec<_>>()
    };

    let committed = staged.commit(&base).await.unwrap();
    assert_eq!(
        file_fields(&committed),
        file_fields(&after_project),
        "the delete reinstated the data file the projection pruned",
    );
    assert!(
        committed.manifest.max_field_id() <= watermark,
        "the field-id watermark went back up from {watermark} to {} across the delete",
        committed.manifest.max_field_id(),
    );
}

/// An `Update` must not reinstate a data file a concurrent `Project` pruned.
///
/// The same defect as [`delete_must_not_reinstate_a_pruned_data_file`], reached
/// through `Operation::Update`'s apply instead of `Operation::Delete`'s: both
/// installed a post-image of the fragment built at the read version. Recorded
/// separately because fixing one arm does not fix the other.
#[tokio::test]
async fn update_must_not_reinstate_a_pruned_data_file() {
    let base = fixture().await;
    let staged = Scenario::UpdateRewriteRows.stage(&base).await.unwrap();

    let project = Scenario::Project.stage(&base).await.unwrap();
    let after_project = project.commit(&base).await.unwrap();
    assert_eq!(
        after_project.fragments()[0].files.len(),
        2,
        "precondition: the projection pruned `c`'s data file, leaving `a`/`b`'s and `d`'s",
    );

    let committed = staged.commit(&base).await.unwrap();
    let live: Vec<i32> = committed
        .manifest
        .schema
        .fields_pre_order()
        .map(|field| field.id)
        .collect();
    for fragment in committed.fragments().iter() {
        for file in fragment.files.iter() {
            assert!(
                file.fields.iter().any(|id| live.contains(id)),
                "the update reinstated a data file the projection pruned: fragment {} carries \
                 fields {:?}, none of which are in the schema {live:?}",
                fragment.id,
                file.fields,
            );
        }
    }
}

/// A `Project` must drop the overlays of the columns it drops.
///
/// Regression test for <https://github.com/lance-format/lance/issues/9313>.
/// `Operation::Project`'s apply computed the surviving field ids and pruned the
/// data files none of whose fields survive, but applied the same rule to
/// `fragment.overlays` nowhere. An overlay supplying only dropped fields was
/// left on the fragment, where nothing would read it and `cleanup` had no
/// reason to believe it was dead.
///
/// Not a conflict-resolution defect — it reproduced with no concurrency, as
/// written here — but it made the two `data_overlay`/`project` cells
/// unassertable, so it is recorded with the rest.
#[tokio::test]
async fn project_must_drop_the_overlays_of_dropped_columns() {
    let base = fixture().await;
    let after_overlay = Arc::new(
        Scenario::DataOverlay
            .stage(&base)
            .await
            .unwrap()
            .commit(&base)
            .await
            .unwrap(),
    );
    assert!(
        !after_overlay.fragments()[0].overlays.is_empty(),
        "precondition: the overlay landed on fragment 0",
    );

    let committed = Scenario::Project
        .stage(&after_overlay)
        .await
        .unwrap()
        .commit(&after_overlay)
        .await
        .unwrap();
    let live: Vec<i32> = committed
        .manifest
        .schema
        .fields_pre_order()
        .map(|field| field.id)
        .collect();
    for fragment in committed.fragments().iter() {
        for overlay in fragment.overlays.iter() {
            assert!(
                overlay.data_file.fields.iter().any(|id| live.contains(id)),
                "the projection left behind an overlay for a column it dropped: fragment {} \
                 carries an overlay supplying fields {:?}, none of which are in the schema \
                 {live:?}",
                fragment.id,
                overlay.data_file.fields,
            );
        }
    }
}

/// A `DataOverlay` must not keep a column a concurrent `Project` dropped.
///
/// The `Project` and `Merge` apply arms prune overlays for the fields they
/// drop, but the `DataOverlay` arm does not check that its own fields survive a
/// schema change it was rebased over. So an overlay staged before the `Project`
/// lands supplying only a dropped field. Either outcome is correct: a retryable
/// conflict, or a commit without that overlay.
#[tokio::test]
async fn overlay_must_not_keep_a_concurrently_dropped_column() {
    let base = fixture().await;
    let staged = Scenario::DataOverlay.stage(&base).await.unwrap();
    Scenario::Project
        .stage(&base)
        .await
        .unwrap()
        .commit(&base)
        .await
        .unwrap();

    let committed = match staged.commit(&base).await {
        Err(Error::RetryableCommitConflict { .. }) => return,
        result => result.unwrap(),
    };
    let live: Vec<i32> = committed
        .manifest
        .schema
        .fields_pre_order()
        .map(|field| field.id)
        .collect();
    for fragment in committed.fragments().iter() {
        for overlay in fragment.overlays.iter() {
            assert!(
                overlay.data_file.fields.iter().any(|id| live.contains(id)),
                "the overlay landed supplying fields {:?} on fragment {}, none of which are in \
                 the schema {live:?} left by the concurrent projection",
                overlay.data_file.fields,
                fragment.id,
            );
        }
    }
}

/// A change that deletes one row of fragment 0, by the row's `a`, which in the
/// fixture is also its offset.
#[derive(Debug, Clone, Copy)]
enum RowChange {
    Delete(i32),
    /// Moves the row out to a new fragment with `b = a * 10`.
    Update(i32),
}

impl RowChange {
    async fn stage(self, base: &Arc<Dataset>, as_actions: bool) -> Staged {
        let staged = match self {
            Self::Delete(row) => stage_delete_row(base, row).await,
            Self::Update(row) => stage_update_row(base, row).await,
        }
        .unwrap();
        if as_actions {
            as_action_set(base, staged).unwrap()
        } else {
            staged
        }
    }

    fn row(self) -> i32 {
        match self {
            Self::Delete(row) | Self::Update(row) => row,
        }
    }
}

/// A delete picks its rows by reading `a`, so an overlay that changed `a` on a
/// row it deletes makes it retry, whether it is a legacy operation or an action
/// set asserting that read.
#[rstest]
#[tokio::test]
async fn a_delete_retries_over_an_overlay_of_its_predicate_column(
    #[values(false, true)] as_actions: bool,
) {
    let base = fixture().await;
    // The overlay covers the fragment's last row, `a = 2`.
    let staged = RowChange::Delete(2).stage(&base, as_actions).await;
    stage_data_overlay(&base, 0, "a")
        .await
        .unwrap()
        .commit(&base)
        .await
        .unwrap();

    let result = staged.commit(&base).await;
    assert!(
        matches!(result, Err(Error::RetryableCommitConflict { .. })),
        "{result:?}"
    );
}

/// Two changes that delete different rows of one fragment both land, whether
/// each side is a legacy operation or an action set, and the fragment's
/// deletion vector ends up holding both sides' rows. The one exception, an
/// action delete over a row-moving update, is the parity gap
/// [`FOOTPRINT_OMITS_MOVED_ROWS`].
#[rstest]
#[tokio::test]
async fn deletions_of_different_rows_merge(
    #[values(false, true)] ours_as_actions: bool,
    #[values(false, true)] theirs_as_actions: bool,
    #[values(
        (RowChange::Delete(0), RowChange::Delete(1)),
        (RowChange::Delete(0), RowChange::Update(2)),
        (RowChange::Update(2), RowChange::Delete(0))
    )]
    changes: (RowChange, RowChange),
) {
    let (ours, theirs) = changes;
    let base = fixture().await;
    let staged = ours.stage(&base, ours_as_actions).await;
    theirs
        .stage(&base, theirs_as_actions)
        .await
        .commit(&base)
        .await
        .unwrap();

    if ours_as_actions && matches!((ours, theirs), (RowChange::Delete(_), RowChange::Update(_))) {
        let result = staged.commit(&base).await;
        assert!(
            matches!(result, Err(Error::RetryableCommitConflict { .. })),
            "{result:?}"
        );
        return;
    }
    let committed = staged.commit(&base).await.unwrap();

    let deleted = committed
        .get_fragment(0)
        .unwrap()
        .get_deletion_vector()
        .await
        .unwrap()
        .expect("both sides deleted rows from fragment 0");
    let deleted: Vec<u32> = roaring::RoaringBitmap::from(deleted.as_ref())
        .into_iter()
        .collect();
    let mut expected = vec![ours.row() as u32, theirs.row() as u32];
    expected.sort_unstable();
    assert_eq!(deleted, expected);

    let rows = committed.scan().try_into_batch().await.unwrap();
    let mut a_and_b: Vec<(i32, i32)> = int_column(&rows, "a")
        .into_iter()
        .zip(int_column(&rows, "b"))
        .collect();
    a_and_b.sort_unstable();
    let wanted: Vec<(i32, i32)> = (0..6)
        .filter_map(
            |a| match [ours, theirs].into_iter().find(|change| change.row() == a) {
                Some(RowChange::Delete(_)) => None,
                Some(RowChange::Update(_)) => Some((a, a * 10)),
                None => Some((a, 0)),
            },
        )
        .collect();
    assert_eq!(a_and_b, wanted);
}

/// Two changes that delete the same row conflict, whatever form each takes,
/// except two legacy deletes, whose deletions union. A delete in either form
/// against an action delete is the parity gap [`FOOTPRINT_OMITS_MOVED_ROWS`].
#[rstest]
#[tokio::test]
async fn deletions_of_the_same_row_conflict(
    #[values(false, true)] ours_as_actions: bool,
    #[values(false, true)] theirs_as_actions: bool,
    #[values(
        (RowChange::Delete(0), RowChange::Delete(0)),
        (RowChange::Delete(2), RowChange::Update(2)),
        (RowChange::Update(2), RowChange::Delete(2))
    )]
    changes: (RowChange, RowChange),
) {
    let (ours, theirs) = changes;
    let base = fixture().await;
    let staged = ours.stage(&base, ours_as_actions).await;
    theirs
        .stage(&base, theirs_as_actions)
        .await
        .commit(&base)
        .await
        .unwrap();

    let result = staged.commit(&base).await;
    if !ours_as_actions
        && !theirs_as_actions
        && matches!((ours, theirs), (RowChange::Delete(_), RowChange::Delete(_)))
    {
        assert_eq!(result.unwrap().count_rows(None).await.unwrap(), 5);
        return;
    }
    assert!(
        matches!(result, Err(Error::RetryableCommitConflict { .. })),
        "{result:?}"
    );
}

fn int_column(batch: &arrow_array::RecordBatch, name: &str) -> Vec<i32> {
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    batch[name]
        .as_primitive::<Int32Type>()
        .iter()
        .flatten()
        .collect()
}

/// Print the observed outcome for every ordered pair, as a grid.
///
/// Not an assertion — this is the tool that regenerates [`MATRIX`]. Run it with:
///
/// ```text
/// cargo test -p lance --lib conflict_matrix::cases::discover -- --ignored --nocapture
/// ```
///
/// Cells that are excluded in the current matrix are re-emitted as `!` rather
/// than as whatever they do, so regenerating never silently turns a known bug
/// back into an expectation. Cells stricter than their [`legacy_bar`] are
/// emitted with the `*` gap marker, and cells looser than their
/// [`legacy_ceiling`] with the `+` marker.
#[tokio::test]
#[ignore = "discovery tool, not an assertion; regenerates the MATRIX grid"]
// Stdout is the output format here: this test's job is to emit a grid to paste
// back into `MATRIX`, so a logging framework would be the wrong sink.
#[allow(clippy::print_stdout)]
async fn discover() {
    let mut observed = HashMap::new();
    for ours in Scenario::ALL {
        for theirs in Scenario::ALL {
            let outcome =
                if known_bug(ours, theirs).is_some() || !Scenario::applicable(ours, theirs) {
                    None
                } else {
                    Some(run(ours, theirs, Placement::Same).await.0)
                };
            observed.insert((ours, theirs), outcome);
        }
    }
    let observed_outcome = |ours, theirs| observed[&(ours, theirs)];
    println!(
        "{}",
        render_matrix(|ours, theirs| match observed_outcome(ours, theirs) {
            None if !Scenario::applicable(ours, theirs) => "-".to_string(),
            None => "!".to_string(),
            Some(outcome) if stricter_than_legacy(ours, theirs, outcome, observed_outcome) => {
                format!("{}*", outcome.symbol())
            }
            Some(outcome) if looser_than_legacy(ours, theirs, outcome, observed_outcome) => {
                format!("{}+", outcome.symbol())
            }
            Some(outcome) => outcome.symbol().to_string(),
        })
    );
}
