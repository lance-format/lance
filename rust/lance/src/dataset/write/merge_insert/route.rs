// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Resolves how one merge insert attempt runs, as a plain value.
//!
//! A merge runs on one of two engines. The plan engine builds a DataFusion
//! plan that joins source and target and hands the joined rows to one of the
//! write execs (`FullSchemaMergeInsertExec`, `InPlaceMergeInsertExec`,
//! `DeleteOnlyMergeInsertExec`). The legacy engine probes the scalar index on
//! the join keys, or joins the whole table, and writes through `Merger`.
//!
//! [`resolve_route`] decides the engine, the join and the write strategy from
//! the merge parameters, the source schema and [`TargetFacts`] gathered once
//! per attempt. It does no I/O, so every caller (execution, `explain_plan`,
//! the `analyze_*` reports, and the plan's logical node) reads the same
//! decision instead of re-deriving it.

use arrow_schema::{DataType, Schema};
use datafusion::logical_expr::JoinType;
use lance_core::datatypes::{NullabilityComparison, SchemaCompareOptions};
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_file::version::ConcreteFileVersion;
use lance_table_runtime::blob::prepared_to_logical_blob_schema;
use lance_table_runtime::write::blob_write_comparison_schemas;

use super::{
    MERGE_ACTION_COLUMN, MERGE_SOURCE_SENTINEL, MergeInsertParams, MergeInsertWriteMode,
    MergeInsertWriteStrategy, WhenMatched, WhenNotMatchedBySource, check_source_schema,
};
use crate::dataset::versions;

/// What a route needs to know about the target table.
pub(super) struct TargetFacts<'a> {
    /// The dataset schema.
    pub schema: &'a lance_core::datatypes::Schema,
    /// The file version the merge writes, which decides how blob columns compare.
    pub write_version: ConcreteFileVersion,
    /// Join keys that have a scalar index supporting exact equality.
    ///
    /// Only looked up when [`may_probe_index`] holds; empty otherwise, which
    /// routes the same way since no index probe is possible then.
    pub indexed_keys: Vec<String>,
}

/// How the source schema relates to the target schema, for the plan engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SourceShape {
    /// Every dataset column, matched by name in any order.
    Full,
    /// A proper subset of the top-level dataset columns, each with the
    /// dataset's type (a legacy blob input matches a Blob v2 column).
    Subset {
        /// Top-level dataset columns the source does not carry.
        missing: Vec<String>,
    },
    /// Carries every join key, but other columns do not match the dataset.
    /// Enough for a merge that neither updates nor inserts, which reads only
    /// the keys.
    KeysUsable,
    /// None of the above, e.g. a partially supplied struct. Only the legacy
    /// engine takes it, which validates it on its own terms.
    Unplannable,
}

/// A merge the legacy engine cannot express. Only reachable for a
/// [`SourceShape::Unplannable`] source; the plan engine runs these merges for
/// the other shapes.
///
/// Kept as a value, not an error from [`resolve_route`], so each entry point
/// keeps its own error: `explain_plan` and `analyze_plan` reject any legacy
/// route themselves, and the structured report records this one as a failed
/// execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rejection {
    /// `when_matched(Delete)` with inserts from a partial-schema source.
    PartialDeleteWithInsert,
    /// Deleting unmatched target rows while patching a partial-schema source.
    PartialDeleteBySource,
}

impl Rejection {
    fn into_error(self) -> Error {
        match self {
            Self::PartialDeleteWithInsert => Error::not_supported_source(
                "Combining when_matched(Delete) with inserts from a partial-schema source is not supported; provide the full target schema in the source".into(),
            ),
            Self::PartialDeleteBySource => Error::not_supported_source(
                "Deleting rows from the target table when there is no match in the source table is not supported when the source data has a different schema than the target data".into(),
            ),
        }
    }
}

/// The resolved route of one merge insert attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct MergeRoute {
    pub shape: SourceShape,
    pub engine: EngineRoute,
}

/// The engine a merge runs on, with what that engine needs to run it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EngineRoute {
    Plan(PlanRoute),
    Legacy(LegacyRoute),
}

/// How the plan engine finds matching rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PlanJoinStrategy {
    /// Let DataFusion choose the physical join algorithm.
    Default,
    /// Probe the loaded scalar index with the budget available at routing time.
    Index { max_uncovered_map_bytes: u64 },
}

/// How the plan engine runs a merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PlanRoute {
    /// The type of `source JOIN target`. The physical planner may still swap
    /// the sides or pick another algorithm.
    pub join_type: JoinType,
    pub join_strategy: PlanJoinStrategy,
    pub write: MergeInsertWriteStrategy,
}

/// How the legacy engine runs a merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LegacyRoute {
    pub join: LegacyJoin,
    /// `RewriteColumns` under [`MergeInsertWriteMode::Auto`] may still rewrite
    /// rows once the matched fragments have been priced.
    pub write: MergeInsertWriteStrategy,
    /// Set when the engine cannot express the merge.
    pub rejection: Option<Rejection>,
}

/// How the legacy engine brings source and target rows together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LegacyJoin {
    /// Take the matched target rows through the scalar index on every join key.
    IndexProbe,
    /// Join the source against a scan of the whole target.
    FullTable,
}

impl LegacyRoute {
    /// Errors if the legacy engine cannot express the merge.
    pub fn check_supported(&self) -> Result<()> {
        match self.rejection {
            Some(rejection) => Err(rejection.into_error()),
            None => Ok(()),
        }
    }
}

/// Whether the parameters allow probing a scalar index on the join keys, and
/// so whether [`TargetFacts::indexed_keys`] needs to be looked up.
pub(super) fn may_probe_index(params: &MergeInsertParams) -> bool {
    params.use_index
        && matches!(
            params.delete_not_matched_by_source,
            WhenNotMatchedBySource::Keep
        )
}

/// Only an unconditional, full-schema merge can restrict the target scan
/// to a single key and row locators. Other indexed merges keep the legacy probe.
pub(super) fn may_join_index(
    params: &MergeInsertParams,
    shape: &SourceShape,
    target: &TargetFacts,
) -> bool {
    params.use_index_join
        && *shape == SourceShape::Full
        && params.on.len() == 1
        && may_probe_index(params)
        && target.indexed_keys.contains(&params.on[0])
        // The plan adds these columns with DataFrame::with_column, which replaces
        // an existing key or payload of the same name. Keep the legacy probe.
        && top_level(target.schema, MERGE_SOURCE_SENTINEL).is_none()
        && top_level(target.schema, MERGE_ACTION_COLUMN).is_none()
        && !matches!(
            params.when_matched,
            WhenMatched::UpdateIf(_) | WhenMatched::UpdateIfExpr(_)
        )
}

/// Resolve the engine, join and write strategy of a merge.
///
/// Uses the shape from [`classify_source`]. Legacy column rewrites also
/// require [`validate_source`] before execution.
pub(super) fn resolve_route(
    params: &MergeInsertParams,
    source: &Schema,
    target: &TargetFacts,
    shape: SourceShape,
    join_strategy: PlanJoinStrategy,
) -> Result<MergeRoute> {
    // Inserted rows get NULL for every column the source omits, which a
    // non-nullable column cannot hold. Reject early with a descriptive error
    // instead of failing later in the writer.
    if let SourceShape::Subset { missing } = &shape
        && params.insert_not_matched
    {
        let non_nullable_missing: Vec<&str> = target
            .schema
            .fields
            .iter()
            .filter(|field| !field.nullable && missing.contains(&field.name))
            .map(|field| field.name.as_str())
            .collect();
        if !non_nullable_missing.is_empty() {
            return Err(Error::invalid_input(format!(
                "Cannot insert rows with a partial-schema source: target column(s) \
                 {:?} are non-nullable and not provided by the source. Either add \
                 them to the source or set when_not_matched to DoNothing.",
                non_nullable_missing
            )));
        }
    }

    let is_subset = matches!(shape, SourceShape::Subset { .. });
    // The indexed path cannot fold a matched delete into a partial write, so
    // a partial-schema source that deletes matched rows and inserts others
    // stays on the plan, which handles delete + insert directly.
    let is_partial_delete_with_insert = is_subset
        && params.insert_not_matched
        && matches!(params.when_matched, WhenMatched::Delete);
    // For a partial-schema update the indexed path patches columns, rewriting
    // rows only where `Auto` prices that as cheaper. So an explicit
    // `RewriteRows` can only be honored by the plan, giving up the index probe:
    // the write strategy decides how many bytes are written, the probe only how
    // the matched rows are found. Merges that write nothing (no
    // matched update) or write whole rows either way (a full-schema source)
    // keep the index. A source carrying a blob column needs whole rows too:
    // patching cannot write blobs (see `rewrite_columns_blockers`).
    let write_mode_needs_plan = (params.write_mode == MergeInsertWriteMode::RewriteRows
        || source_carries_blob(source, target.schema))
        && is_subset
        && updates_matched(params);
    // Only when EVERY join column is indexed: the probe cannot resolve a
    // partially indexed composite key and would under-match (e.g. a delete
    // silently no-ops), so those take the full path.
    let probes_index = may_probe_index(params)
        && !is_partial_delete_with_insert
        && !write_mode_needs_plan
        && params
            .on
            .iter()
            .all(|key| target.indexed_keys.contains(key));

    if (!probes_index || matches!(join_strategy, PlanJoinStrategy::Index { .. }))
        && shape != SourceShape::Unplannable
    {
        return Ok(MergeRoute {
            shape,
            engine: EngineRoute::Plan(PlanRoute {
                join_type: plan_join_type(params),
                join_strategy,
                write: plan_write(params, source, target.schema)?,
            }),
        });
    }

    // The legacy writer follows what the merge does to matched rows: a pure
    // matched delete writes only deletion files, whatever the source width; a
    // partial-schema source patches columns in place; a full one rewrites rows.
    // Unlike `plan_write`, a matched delete here ignores
    // `delete_not_matched_by_source`: it is only ever not `Keep` when the source
    // lacks a join key, and such a merge fails anyway.
    let is_full = shape == SourceShape::Full;
    let deletes_matched_only =
        matches!(params.when_matched, WhenMatched::Delete) && !params.insert_not_matched;
    let write = if params.write_mode == MergeInsertWriteMode::DataOverlay {
        MergeInsertWriteStrategy::DataOverlay
    } else if deletes_matched_only {
        MergeInsertWriteStrategy::DeleteOnly
    } else if is_full {
        MergeInsertWriteStrategy::RewriteRows
    } else {
        MergeInsertWriteStrategy::RewriteColumns
    };
    let rejection = if !is_full
        && matches!(params.when_matched, WhenMatched::Delete)
        && params.insert_not_matched
    {
        // The column patch rejects subschema rows up front, and the delete
        // cannot be folded into it.
        Some(Rejection::PartialDeleteWithInsert)
    } else if write == MergeInsertWriteStrategy::RewriteColumns
        && !matches!(
            params.delete_not_matched_by_source,
            WhenNotMatchedBySource::Keep
        )
    {
        Some(Rejection::PartialDeleteBySource)
    } else {
        None
    };
    Ok(MergeRoute {
        shape,
        engine: EngineRoute::Legacy(LegacyRoute {
            join: if probes_index {
                LegacyJoin::IndexProbe
            } else {
                LegacyJoin::FullTable
            },
            write,
            rejection,
        }),
    })
}

/// Overlays may omit top-level columns, but each supplied column must match
/// the entire logical field tree. The writer projects children by name.
fn classify_overlay_source(
    source: &Schema,
    target: &lance_core::datatypes::Schema,
) -> Result<SourceShape> {
    let source = lance_core::datatypes::Schema::try_from(source)?;
    let options = SchemaCompareOptions {
        ignore_field_order: true,
        compare_nullability: NullabilityComparison::Ignore,
        allow_subschema: false,
        ..Default::default()
    };
    for field in &source.fields {
        if subtree_has_blob(field) {
            return Err(Error::invalid_input(format!(
                "DataOverlay does not support Blob values in source column '{}'",
                field.name
            )));
        }
        let expected = top_level(target, &field.name).ok_or_else(|| {
            Error::invalid_input(format!(
                "DataOverlay source column '{}' is not a top-level target column",
                field.name
            ))
        })?;
        if !field.compare_with_options(expected, &options) {
            return Err(Error::invalid_input(format!(
                "DataOverlay requires complete, compatible columns: {}",
                field
                    .explain_difference(expected, &options)
                    .unwrap_or_else(|| field.name.clone())
            )));
        }
    }
    if source.fields.len() == target.fields.len() {
        return Ok(SourceShape::Full);
    }
    let missing = target
        .fields
        .iter()
        .filter(|field| top_level(&source, &field.name).is_none())
        .map(|field| field.name.clone())
        .collect();
    Ok(SourceShape::Subset { missing })
}

/// Classify the source before choosing a join. Columns are matched by name.
pub(super) fn classify_source(
    params: &MergeInsertParams,
    source: &Schema,
    target: &TargetFacts,
) -> Result<SourceShape> {
    if params.write_mode == MergeInsertWriteMode::DataOverlay {
        check_write_mode(params, source, target.schema)?;
        return classify_overlay_source(source, target.schema);
    }

    // Prepared blobs compare as the logical columns they write.
    let lance_schema =
        prepared_to_logical_blob_schema(&lance_core::datatypes::Schema::try_from(source)?)?;
    let target_schema = target.schema;
    let version = target.write_version;
    let options = SchemaCompareOptions {
        compare_metadata: false,
        // Allow nullable source fields for non-nullable targets.
        compare_nullability: NullabilityComparison::Ignore,
        // Allow columns to be in a different order; they are matched by name.
        ignore_field_order: true,
        ..Default::default()
    };
    if check_source_schema(&lance_schema, target_schema, &options, version).is_ok() {
        return Ok(SourceShape::Full);
    }

    // A subset: every source field is a top-level target column with a
    // compatible type (legacy blob input matches Blob v2, as in
    // `check_source_schema`). The plan fills the missing columns from the
    // target side of the join.
    let mismatches: Vec<_> = lance_schema
        .fields
        .iter()
        .filter(|source| {
            top_level(target_schema, &source.name).is_none_or(|target| {
                target.data_type() != source.data_type()
                    && !(target.is_blob_v2() && source.is_blob() && !source.is_blob_v2())
            })
        })
        .collect();
    let is_subset = if mismatches.is_empty() {
        true
    } else if versions::writes_blob_v2(version)
        && mismatches.iter().any(|field| subtree_has_blob(field))
    {
        let (source, target) =
            blob_write_comparison_schemas(&lance_schema, target_schema, version)?;
        mismatches.into_iter().all(|field| {
            let (source, target) = if subtree_has_blob(field) {
                (
                    top_level(&source, &field.name),
                    top_level(&target, &field.name),
                )
            } else {
                (Some(field), top_level(target_schema, &field.name))
            };
            source
                .zip(target)
                .is_some_and(|(source, target)| source.compare_with_options(target, &options))
        })
    } else {
        false
    };
    if is_subset {
        let missing = target_schema
            .fields
            .iter()
            .filter(|field| top_level(&lance_schema, &field.name).is_none())
            .map(|field| field.name.clone())
            .collect();
        return Ok(SourceShape::Subset { missing });
    }

    // A merge that neither updates nor inserts reads only the join keys.
    let no_upsert = matches!(
        params.when_matched,
        WhenMatched::Delete | WhenMatched::DoNothing
    ) && !params.insert_not_matched;
    let has_keys = params
        .on
        .iter()
        .all(|key| source.fields().iter().any(|field| field.name() == key));
    Ok(if no_upsert && has_keys {
        SourceShape::KeysUsable
    } else {
        SourceShape::Unplannable
    })
}

/// Join type for `source JOIN target` on the plan engine.
fn plan_join_type(params: &MergeInsertParams) -> JoinType {
    if params.deletes_only_unmatched_targets() {
        return JoinType::RightAnti;
    }
    let keep_unmatched_source_rows = params.insert_not_matched;
    let keep_unmatched_target_rows = !matches!(
        params.delete_not_matched_by_source,
        WhenNotMatchedBySource::Keep
    );
    match (keep_unmatched_source_rows, keep_unmatched_target_rows) {
        (false, false) => JoinType::Inner,
        (true, false) => JoinType::Left,
        (false, true) => JoinType::Right,
        (true, true) => JoinType::Full,
    }
}

/// The write strategy the plan engine uses for this merge.
///
/// `DeleteOnly` covers the two merges its exec supports: deleting every
/// unmatched target row and nothing else, or deleting matched rows and keeping
/// the unmatched ones. Other merges that only delete, such as doing both or a
/// `DeleteIf`, go through `RewriteRows`. Otherwise the caller's
/// [`MergeInsertWriteMode`] decides, and `Auto` still rewrites rows, as every
/// merge did before column patching.
///
/// Errors if `RewriteColumns` is asked for and cannot express the merge
/// (see [`rewrite_columns_blockers`]).
fn plan_write(
    params: &MergeInsertParams,
    source: &Schema,
    target_schema: &lance_core::datatypes::Schema,
) -> Result<MergeInsertWriteStrategy> {
    if params.write_mode == MergeInsertWriteMode::DataOverlay {
        // Already validated by `classify_source`.
        return Ok(MergeInsertWriteStrategy::DataOverlay);
    }
    check_write_mode(params, source, target_schema)?;
    let deletes_only = params.deletes_only_unmatched_targets()
        || matches!(params.when_matched, WhenMatched::Delete)
            && !params.insert_not_matched
            && matches!(
                params.delete_not_matched_by_source,
                WhenNotMatchedBySource::Keep
            );
    Ok(if deletes_only {
        MergeInsertWriteStrategy::DeleteOnly
    } else if params.write_mode == MergeInsertWriteMode::RewriteColumns {
        MergeInsertWriteStrategy::RewriteColumns
    } else {
        MergeInsertWriteStrategy::RewriteRows
    })
}

/// Validate the source before either engine writes anything. When rows are
/// written from it, every column must match a target column and any list it
/// supplies must be complete. Legacy column rewrites are checked here.
/// Overlay eligibility is checked once in [`classify_source`] for both engines.
pub(super) fn validate_source(
    params: &MergeInsertParams,
    source: &Schema,
    target_schema: &lance_core::datatypes::Schema,
    write_version: ConcreteFileVersion,
) -> Result<()> {
    if params.write_mode == MergeInsertWriteMode::DataOverlay {
        return Ok(());
    }
    if params.insert_not_matched || updates_matched(params) {
        classify_legacy_source(source, target_schema, write_version)?;
    }
    if params.write_mode == MergeInsertWriteMode::RewriteColumns {
        check_write_mode(params, source, target_schema)?;
    }
    Ok(())
}

/// Rejects an explicit [`MergeInsertWriteMode::RewriteColumns`] or
/// [`MergeInsertWriteMode::DataOverlay`] that cannot express the merge.
///
/// Asking for it on an operation it cannot express is an error rather than a
/// silent fallback: the fallback would write orders of magnitude more bytes
/// than the caller asked for, with no signal.
fn check_write_mode(
    params: &MergeInsertParams,
    source: &Schema,
    target_schema: &lance_core::datatypes::Schema,
) -> Result<()> {
    let blockers = match params.write_mode {
        MergeInsertWriteMode::Auto | MergeInsertWriteMode::RewriteRows => return Ok(()),
        MergeInsertWriteMode::RewriteColumns => {
            rewrite_columns_blockers(params, source, target_schema)
        }
        MergeInsertWriteMode::DataOverlay => {
            // Projection would discard a data column sharing a control column's name.
            for field in source.fields() {
                let name = field.name().as_str();
                if matches!(
                    name,
                    ROW_ADDR | ROW_ID | MERGE_ACTION_COLUMN | MERGE_SOURCE_SENTINEL
                ) {
                    return Err(Error::invalid_input(format!(
                        "DataOverlay source column '{name}' is reserved"
                    )));
                }
            }
            if params.on.iter().any(|key| source.index_of(key).is_err()) {
                return Err(Error::invalid_input(
                    "MergeInsertWriteMode::DataOverlay source must carry every join key",
                ));
            }
            in_place_blockers(params, source, target_schema)
        }
    };
    if blockers.is_empty() {
        return Ok(());
    }
    Err(Error::invalid_input(format!(
        "MergeInsertWriteMode::{:?} cannot express this merge insert: {}. \
         Use MergeInsertWriteMode::Auto or RewriteRows instead.",
        params.write_mode,
        blockers.join("; ")
    )))
}

/// Replacing a column file only saves work when some columns can be skipped.
fn rewrite_columns_blockers(
    params: &MergeInsertParams,
    source: &Schema,
    target_schema: &lance_core::datatypes::Schema,
) -> Vec<&'static str> {
    let mut blockers = in_place_blockers(params, source, target_schema);
    // A struct the source names only some fields of leaves the others stored
    // where they are, so it skips data just as an omitted column does. A join
    // key is matched, not written.
    let mut omits_column = false;
    let mut omission = Omission::Nothing;
    for field in &target_schema.fields {
        match source.column_with_name(&field.name) {
            None => omits_column = true,
            Some(_) if params.on.contains(&field.name) => {}
            Some((_, supplied)) => {
                omission = omission.max(omitted(supplied.data_type(), field));
            }
        }
    }
    if !omits_column && omission != Omission::StructField {
        blockers.push("the source covers every dataset column, so there is nothing to skip");
    }
    blockers
}

/// Neither in-place mode can add or remove rows or update blob descriptors.
fn in_place_blockers(
    params: &MergeInsertParams,
    source: &Schema,
    target_schema: &lance_core::datatypes::Schema,
) -> Vec<&'static str> {
    let mut blockers = Vec::new();
    // A source of nothing but the join key has no new column values to
    // write, so there is no column patch to perform.
    if !source
        .fields()
        .iter()
        .any(|field| !params.on.iter().any(|key| key == field.name()))
    {
        blockers.push("the source carries no column besides the join key");
    }
    if !updates_matched(params) {
        blockers.push("when_matched must update rather than delete or do nothing");
    }
    if params.insert_not_matched {
        blockers.push("inserting unmatched source rows adds rows, which patching cannot do");
    }
    if !matches!(
        params.delete_not_matched_by_source,
        WhenNotMatchedBySource::Keep
    ) {
        blockers.push("deleting target rows unmatched by the source removes rows");
    }
    // Patching a blob column would have to go through the fragment updater,
    // which reads blobs in their stored descriptor form rather than the
    // logical one the source provides. Leave those to row rewrites, which
    // already convert between the two representations.
    if source_carries_blob(source, target_schema) {
        blockers.push(
            "the source carries a blob column, whose stored form differs from the one it provides",
        );
    }
    blockers
}

/// What a source leaves out of a dataset column that it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Omission {
    Nothing,
    /// A field of a struct that is stored one column per field. A column patch
    /// leaves that field in place.
    StructField,
    /// Part of something stored whole: a packed struct, a blob, a list or a
    /// map. A column patch cannot leave part of it in place, so such a source
    /// is left to the top-level rule.
    PartOfWhole,
}

/// The widest omission of `source` under `target`, at any depth.
fn omitted(source: &DataType, target: &lance_core::datatypes::Field) -> Omission {
    let stored_per_field = target.logical_type.is_struct()
        && !target.is_blob()
        && !target.is_blob_v2()
        && !target.is_packed_struct();
    match source {
        DataType::Struct(source_children) if stored_per_field => target
            .children
            .iter()
            .map(|child| {
                source_children
                    .find(&child.name)
                    .map_or(Omission::StructField, |(_, source_child)| {
                        omitted(source_child.data_type(), child)
                    })
            })
            .max()
            .unwrap_or(Omission::Nothing),
        _ if names_every_field(source, &target.data_type()) => Omission::Nothing,
        _ => Omission::PartOfWhole,
    }
}

/// Whether `source` names every nested field of `target`, in the stored order,
/// at any depth.
///
/// A packed struct is written by position, so a source that gives its fields
/// in another order is not a copy of it that a column patch can write.
fn names_every_field(source: &DataType, target: &DataType) -> bool {
    match (source, target) {
        (DataType::Struct(source_children), DataType::Struct(target_children)) => {
            source_children.len() == target_children.len()
                && source_children.iter().zip(target_children.iter()).all(
                    |(source_child, child)| {
                        source_child.name() == child.name()
                            && names_every_field(source_child.data_type(), child.data_type())
                    },
                )
        }
        (
            DataType::List(source_item)
            | DataType::LargeList(source_item)
            | DataType::FixedSizeList(source_item, _)
            | DataType::Map(source_item, _),
            DataType::List(target_item)
            | DataType::LargeList(target_item)
            | DataType::FixedSizeList(target_item, _)
            | DataType::Map(target_item, _),
        ) => names_every_field(source_item.data_type(), target_item.data_type()),
        _ => true,
    }
}

fn updates_matched(params: &MergeInsertParams) -> bool {
    matches!(
        params.when_matched,
        WhenMatched::UpdateAll | WhenMatched::UpdateIf(_) | WhenMatched::UpdateIfExpr(_)
    )
}

/// Whether the source provides a dataset column with a blob anywhere in it.
///
/// The source can only name top-level columns, so the check is rooted at the
/// top-level fields it carries and then descends: a blob nested anywhere under
/// one of them (struct member, list item, map value) still has to be written
/// with that whole top-level column.
fn source_carries_blob(source: &Schema, target_schema: &lance_core::datatypes::Schema) -> bool {
    target_schema
        .fields
        .iter()
        .filter(|field| source.column_with_name(&field.name).is_some())
        .any(subtree_has_blob)
}

/// Whether `field` is a blob or has one anywhere beneath it.
///
/// `Field::children` is populated for structs, lists, and maps alike, so this
/// covers a blob reached through any nesting — not just a direct struct member.
fn subtree_has_blob(field: &lance_core::datatypes::Field) -> bool {
    field.is_blob() || field.children.iter().any(subtree_has_blob)
}

/// `Schema::field` parses a field path, so match top-level names literally.
fn top_level<'a>(
    schema: &'a lance_core::datatypes::Schema,
    name: &str,
) -> Option<&'a lance_core::datatypes::Field> {
    schema.fields.iter().find(|field| field.name == name)
}

/// How the legacy engine sees the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SchemaComparison {
    FullCompatible,
    Subschema,
}

/// Classify the source as the legacy engine and [`validate_source`] do.
///
/// Unlike [`SourceShape`], this compares with the write version's options,
/// accepts nested subschemas such as a partially supplied struct, and errors
/// for a source that is neither.
///
/// On V1 those options compare dictionaries, which rejects every source with a
/// dictionary column, since an Arrow schema carries no dictionary values. That
/// must stay an error: V1 files store only indices into the dataset's one
/// dictionary, so rows from another dictionary would read back as wrong values.
pub(super) fn classify_legacy_source(
    source: &Schema,
    target_schema: &lance_core::datatypes::Schema,
    version: ConcreteFileVersion,
) -> Result<SchemaComparison> {
    let lance_schema =
        prepared_to_logical_blob_schema(&lance_core::datatypes::Schema::try_from(source)?)?;

    let mut options = versions::schema_compare_options(version);
    options.compare_nullability = NullabilityComparison::Ignore;
    // Merge columns are matched by name, so a complete source remains a
    // full-schema merge even when the caller orders its fields differently.
    options.ignore_field_order = true;

    if check_source_schema(&lance_schema, target_schema, &options, version).is_ok() {
        return Ok(SchemaComparison::FullCompatible);
    }

    options.allow_subschema = true;
    check_source_schema(&lance_schema, target_schema, &options, version)?;
    options.allow_subschema = false;
    let (lance_schema, target_schema) =
        blob_write_comparison_schemas(&lance_schema, target_schema, version)?;
    for source_field in &lance_schema.fields {
        if let Some(target_field) = top_level(&target_schema, &source_field.name) {
            check_complete_list_fields(source_field, target_field, &source_field.name, &options)?;
        }
    }
    Ok(SchemaComparison::Subschema)
}

/// List children share offsets and validity, so they must be replaced together.
fn check_complete_list_fields(
    source: &lance_core::datatypes::Field,
    target: &lance_core::datatypes::Field,
    path: &str,
    options: &SchemaCompareOptions,
) -> Result<()> {
    if (source.logical_type.is_list()
        || source.logical_type.is_large_list()
        || source.logical_type.is_fixed_size_list_struct())
        && !source.compare_with_options(target, options)
    {
        return Err(Error::invalid_input(format!(
            "merge_insert source partially supplies list field '{path}'. \
             Supply all item fields to replace the list; partial list updates \
             can produce inconsistent offsets or validity."
        )));
    }
    for source_child in &source.children {
        if let Some(target_child) = target.child(&source_child.name) {
            check_complete_list_fields(
                source_child,
                target_child,
                &format!("{path}.{}", source_child.name),
                options,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use arrow_schema::{DataType, Field, Fields};
    use rstest::rstest;

    use super::super::SourceDedupeBehavior;
    use super::*;

    /// `key` and `key2` join, `a` is a plain column, `s` a struct.
    fn target_schema() -> lance_core::datatypes::Schema {
        lance_core::datatypes::Schema::try_from(&Schema::new(vec![
            Field::new("key", DataType::UInt32, false),
            Field::new("key2", DataType::UInt32, true),
            Field::new("a", DataType::Int64, true),
            Field::new("s", DataType::Struct(struct_fields(&["x", "y"])), true),
        ]))
        .unwrap()
    }

    fn struct_fields(names: &[&str]) -> Fields {
        names
            .iter()
            .map(|name| Field::new(*name, DataType::Int32, true))
            .collect()
    }

    /// A source carrying the named target columns, as the target types them.
    fn source(columns: &[&str]) -> Schema {
        let target = Schema::from(&target_schema());
        Schema::new(
            columns
                .iter()
                .map(|name| target.field_with_name(name).unwrap().clone())
                .collect::<Vec<_>>(),
        )
    }

    fn full_source() -> Schema {
        source(&["key", "key2", "a", "s"])
    }

    fn params(
        when_matched: WhenMatched,
        insert_not_matched: bool,
        delete_not_matched_by_source: WhenNotMatchedBySource,
    ) -> MergeInsertParams {
        MergeInsertParams {
            on: vec!["key".to_string()],
            when_matched,
            insert_not_matched,
            delete_not_matched_by_source,
            conflict_retries: 10,
            spill_for_retry: true,
            retry_timeout: Duration::from_secs(30),
            compacted_sstables: Vec::new(),
            mem_wal_dir_id: None,
            skip_auto_cleanup: false,
            use_index: true,
            use_index_join: true,
            write_mode: MergeInsertWriteMode::Auto,
            source_dedupe_behavior: SourceDedupeBehavior::Fail,
            commit_retries: None,
            target_bases: None,
            target_base_names_or_paths: None,
            target_all_bases: None,
            data_storage_version: None,
        }
    }

    fn upsert() -> MergeInsertParams {
        params(WhenMatched::UpdateAll, true, WhenNotMatchedBySource::Keep)
    }

    fn update() -> MergeInsertParams {
        params(WhenMatched::UpdateAll, false, WhenNotMatchedBySource::Keep)
    }

    fn resolve(
        params: &MergeInsertParams,
        source: &Schema,
        target_schema: &lance_core::datatypes::Schema,
        indexed_keys: &[&str],
    ) -> Result<MergeRoute> {
        let facts = TargetFacts {
            schema: target_schema,
            write_version: ConcreteFileVersion::V2_1,
            indexed_keys: indexed_keys.iter().map(|key| key.to_string()).collect(),
        };
        let shape = classify_source(params, source, &facts)?;
        resolve_route(params, source, &facts, shape, PlanJoinStrategy::Default)
    }

    fn plan(join_type: JoinType, write: MergeInsertWriteStrategy) -> EngineRoute {
        EngineRoute::Plan(PlanRoute {
            join_type,
            write,
            join_strategy: PlanJoinStrategy::Default,
        })
    }

    fn legacy(join: LegacyJoin, write: MergeInsertWriteStrategy) -> EngineRoute {
        EngineRoute::Legacy(LegacyRoute {
            join,
            write,
            rejection: None,
        })
    }

    /// Every when_matched x when_not_matched x when_not_matched_by_source
    /// combination with a full source and no index runs on the plan. Not every
    /// merge that only deletes is `DeleteOnly`: see `delete_delete` and
    /// `nothing_delete_if`.
    #[rstest]
    #[case::update_insert_keep(
        WhenMatched::UpdateAll,
        true,
        WhenNotMatchedBySource::Keep,
        JoinType::Left,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::update_insert_delete(
        WhenMatched::UpdateAll,
        true,
        WhenNotMatchedBySource::Delete,
        JoinType::Full,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::update_keep(
        WhenMatched::UpdateAll,
        false,
        WhenNotMatchedBySource::Keep,
        JoinType::Inner,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::update_delete(
        WhenMatched::UpdateAll,
        false,
        WhenNotMatchedBySource::Delete,
        JoinType::Right,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::nothing_insert_keep(
        WhenMatched::DoNothing,
        true,
        WhenNotMatchedBySource::Keep,
        JoinType::Left,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::nothing_insert_delete(
        WhenMatched::DoNothing,
        true,
        WhenNotMatchedBySource::Delete,
        JoinType::Full,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::nothing_delete(
        WhenMatched::DoNothing,
        false,
        WhenNotMatchedBySource::Delete,
        JoinType::RightAnti,
        MergeInsertWriteStrategy::DeleteOnly
    )]
    #[case::fail_insert_keep(
        WhenMatched::Fail,
        true,
        WhenNotMatchedBySource::Keep,
        JoinType::Left,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::fail_insert_delete(
        WhenMatched::Fail,
        true,
        WhenNotMatchedBySource::Delete,
        JoinType::Full,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::fail_delete(
        WhenMatched::Fail,
        false,
        WhenNotMatchedBySource::Delete,
        JoinType::Right,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::delete_insert_keep(
        WhenMatched::Delete,
        true,
        WhenNotMatchedBySource::Keep,
        JoinType::Left,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::delete_insert_delete(
        WhenMatched::Delete,
        true,
        WhenNotMatchedBySource::Delete,
        JoinType::Full,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::delete_keep(
        WhenMatched::Delete,
        false,
        WhenNotMatchedBySource::Keep,
        JoinType::Inner,
        MergeInsertWriteStrategy::DeleteOnly
    )]
    #[case::delete_delete(
        WhenMatched::Delete,
        false,
        WhenNotMatchedBySource::Delete,
        JoinType::Right,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::delete_insert_delete_if(
        WhenMatched::Delete,
        true,
        WhenNotMatchedBySource::DeleteIf(datafusion::prelude::lit(true)),
        JoinType::Full,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::nothing_delete_if(
        WhenMatched::DoNothing,
        false,
        WhenNotMatchedBySource::DeleteIf(datafusion::prelude::lit(true)),
        JoinType::Right,
        MergeInsertWriteStrategy::RewriteRows
    )]
    fn test_plan_route_matrix(
        #[case] when_matched: WhenMatched,
        #[case] insert_not_matched: bool,
        #[case] by_source: WhenNotMatchedBySource,
        #[case] join_type: JoinType,
        #[case] write: MergeInsertWriteStrategy,
    ) {
        let params = params(when_matched, insert_not_matched, by_source);
        let route = resolve(&params, &full_source(), &target_schema(), &[]).unwrap();
        assert_eq!(
            route,
            MergeRoute {
                shape: SourceShape::Full,
                engine: plan(join_type, write),
            }
        );
    }

    #[rstest]
    #[case::full(update(), full_source(), SourceShape::Full)]
    #[case::reordered(update(), source(&["s", "a", "key2", "key"]), SourceShape::Full)]
    #[case::subset(update(), source(&["key", "a"]), SourceShape::Subset { missing: vec!["key2".into(), "s".into()] })]
    #[case::only_keys(params(WhenMatched::Delete, false, WhenNotMatchedBySource::Keep), source(&["key"]), SourceShape::Subset { missing: vec!["key2".into(), "a".into(), "s".into()] })]
    #[case::keys_and_unknown_column(params(WhenMatched::Delete, false, WhenNotMatchedBySource::Keep), Schema::new(vec![Field::new("key", DataType::UInt32, false), Field::new("unknown", DataType::Utf8, true)]), SourceShape::KeysUsable)]
    #[case::unknown_column_without_key(params(WhenMatched::Delete, false, WhenNotMatchedBySource::Keep), Schema::new(vec![Field::new("unknown", DataType::Utf8, true)]), SourceShape::Unplannable)]
    #[case::extra_column_update(update(), Schema::new(vec![Field::new("key", DataType::UInt32, false), Field::new("unknown", DataType::Utf8, true)]), SourceShape::Unplannable)]
    #[case::retyped_column(update(), Schema::new(vec![Field::new("key", DataType::UInt32, false), Field::new("a", DataType::Utf8, true)]), SourceShape::Unplannable)]
    #[case::partial_struct(update(), Schema::new(vec![Field::new("key", DataType::UInt32, false), Field::new("s", DataType::Struct(struct_fields(&["x"])), true)]), SourceShape::Unplannable)]
    fn test_source_shape(
        #[case] params: MergeInsertParams,
        #[case] source: Schema,
        #[case] shape: SourceShape,
    ) {
        let route = resolve(&params, &source, &target_schema(), &[]).unwrap();
        assert_eq!(route.shape, shape);
        assert_eq!(
            matches!(route.engine, EngineRoute::Plan(_)),
            shape != SourceShape::Unplannable
        );
    }

    fn with_keys(mut params: MergeInsertParams, on: &[&str]) -> MergeInsertParams {
        params.on = on.iter().map(|key| key.to_string()).collect();
        params
    }

    fn with_write_mode(
        mut params: MergeInsertParams,
        mode: MergeInsertWriteMode,
    ) -> MergeInsertParams {
        params.write_mode = mode;
        params
    }

    fn without_index(mut params: MergeInsertParams) -> MergeInsertParams {
        params.use_index = false;
        params
    }

    fn partial_struct() -> Schema {
        Schema::new(vec![
            Field::new("key", DataType::UInt32, false),
            Field::new("s", DataType::Struct(struct_fields(&["x"])), true),
        ])
    }

    #[rstest]
    #[case::indexed_upsert(upsert(), full_source(), &["key"], legacy(LegacyJoin::IndexProbe, MergeInsertWriteStrategy::RewriteRows))]
    #[case::use_index_false(without_index(upsert()), full_source(), &["key"], plan(JoinType::Left, MergeInsertWriteStrategy::RewriteRows))]
    #[case::unindexed_key(upsert(), full_source(), &["key2"], plan(JoinType::Left, MergeInsertWriteStrategy::RewriteRows))]
    #[case::delete_by_source(params(WhenMatched::UpdateAll, true, WhenNotMatchedBySource::Delete), full_source(), &["key"], plan(JoinType::Full, MergeInsertWriteStrategy::RewriteRows))]
    #[case::composite_partially_indexed(with_keys(upsert(), &["key", "key2"]), full_source(), &["key"], plan(JoinType::Left, MergeInsertWriteStrategy::RewriteRows))]
    #[case::composite_fully_indexed(with_keys(upsert(), &["key", "key2"]), full_source(), &["key2", "key"], legacy(LegacyJoin::IndexProbe, MergeInsertWriteStrategy::RewriteRows))]
    #[case::indexed_matched_delete(params(WhenMatched::Delete, false, WhenNotMatchedBySource::Keep), source(&["key"]), &["key"], legacy(LegacyJoin::IndexProbe, MergeInsertWriteStrategy::DeleteOnly))]
    #[case::indexed_partial_update(update(), source(&["key", "a"]), &["key"], legacy(LegacyJoin::IndexProbe, MergeInsertWriteStrategy::RewriteColumns))]
    #[case::indexed_partial_upsert(upsert(), source(&["key", "a"]), &["key"], legacy(LegacyJoin::IndexProbe, MergeInsertWriteStrategy::RewriteColumns))]
    // An explicit RewriteRows gives up the probe: the indexed path cannot be told
    // to rewrite a partial source's rows.
    #[case::indexed_partial_update_rewrite_rows(with_write_mode(update(), MergeInsertWriteMode::RewriteRows), source(&["key", "a"]), &["key"], plan(JoinType::Inner, MergeInsertWriteStrategy::RewriteRows))]
    #[case::indexed_full_update_rewrite_rows(with_write_mode(update(), MergeInsertWriteMode::RewriteRows), full_source(), &["key"], legacy(LegacyJoin::IndexProbe, MergeInsertWriteStrategy::RewriteRows))]
    #[case::indexed_partial_delete_with_insert(params(WhenMatched::Delete, true, WhenNotMatchedBySource::Keep), source(&["key", "a"]), &["key"], plan(JoinType::Left, MergeInsertWriteStrategy::RewriteRows))]
    #[case::partial_struct_update(update(), partial_struct(), &[], legacy(LegacyJoin::FullTable, MergeInsertWriteStrategy::RewriteColumns))]
    #[case::partial_struct_indexed(update(), partial_struct(), &["key"], legacy(LegacyJoin::IndexProbe, MergeInsertWriteStrategy::RewriteColumns))]
    #[case::overlay_full(with_write_mode(update(), MergeInsertWriteMode::DataOverlay), full_source(), &[], plan(JoinType::Inner, MergeInsertWriteStrategy::DataOverlay))]
    #[case::overlay_indexed_full(with_write_mode(update(), MergeInsertWriteMode::DataOverlay), full_source(), &["key"], legacy(LegacyJoin::IndexProbe, MergeInsertWriteStrategy::DataOverlay))]
    #[case::overlay_indexed_conditional(with_write_mode(params(WhenMatched::UpdateIf("source.a > 0".into()), false, WhenNotMatchedBySource::Keep), MergeInsertWriteMode::DataOverlay), source(&["key", "a"]), &["key"], legacy(LegacyJoin::IndexProbe, MergeInsertWriteStrategy::DataOverlay))]
    fn test_join_and_write(
        #[case] params: MergeInsertParams,
        #[case] source: Schema,
        #[case] indexed_keys: &[&str],
        #[case] engine: EngineRoute,
    ) {
        let route = resolve(&params, &source, &target_schema(), indexed_keys).unwrap();
        assert_eq!(route.engine, engine);
        if let EngineRoute::Legacy(route) = route.engine {
            route.check_supported().unwrap();
        }
    }

    #[test]
    fn test_index_join_route() {
        let params = upsert();
        let source = full_source();
        let target = TargetFacts {
            schema: &target_schema(),
            write_version: ConcreteFileVersion::V2_1,
            indexed_keys: vec!["key".into()],
        };
        let shape = classify_source(&params, &source, &target).unwrap();
        assert!(may_join_index(&params, &shape, &target));
        let join_strategy = PlanJoinStrategy::Index {
            max_uncovered_map_bytes: 1024,
        };
        let route = resolve_route(&params, &source, &target, shape, join_strategy).unwrap();
        assert_eq!(
            route.engine,
            EngineRoute::Plan(PlanRoute {
                join_type: JoinType::Left,
                write: MergeInsertWriteStrategy::RewriteRows,
                join_strategy,
            })
        );
    }

    #[test]
    fn test_index_lookup_gate() {
        assert!(may_probe_index(&upsert()));
        assert!(!may_probe_index(&without_index(upsert())));
        assert!(!may_probe_index(&params(
            WhenMatched::UpdateAll,
            true,
            WhenNotMatchedBySource::Delete
        )));
    }

    #[rstest]
    #[case::delete_with_insert(
        params(WhenMatched::Delete, true, WhenNotMatchedBySource::Keep),
        Rejection::PartialDeleteWithInsert,
        "Combining when_matched(Delete) with inserts"
    )]
    #[case::delete_by_source(
        params(WhenMatched::UpdateAll, false, WhenNotMatchedBySource::Delete),
        Rejection::PartialDeleteBySource,
        "Deleting rows from the target table when there is no match"
    )]
    fn test_legacy_rejection(
        #[case] params: MergeInsertParams,
        #[case] rejection: Rejection,
        #[case] message: &str,
    ) {
        let route = resolve(&params, &partial_struct(), &target_schema(), &[]).unwrap();
        let EngineRoute::Legacy(route) = route.engine else {
            panic!("expected a legacy route, got {route:?}");
        };
        assert_eq!(route.join, LegacyJoin::FullTable);
        assert_eq!(route.rejection, Some(rejection));
        let error = route.check_supported().unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
        assert!(error.to_string().contains(message), "{error}");
    }

    #[rstest]
    #[case::auto(MergeInsertWriteMode::Auto, MergeInsertWriteStrategy::RewriteRows)]
    #[case::rewrite_rows(
        MergeInsertWriteMode::RewriteRows,
        MergeInsertWriteStrategy::RewriteRows
    )]
    #[case::rewrite_columns(
        MergeInsertWriteMode::RewriteColumns,
        MergeInsertWriteStrategy::RewriteColumns
    )]
    #[case::data_overlay(
        MergeInsertWriteMode::DataOverlay,
        MergeInsertWriteStrategy::DataOverlay
    )]
    fn test_write_mode(
        #[case] mode: MergeInsertWriteMode,
        #[case] write: MergeInsertWriteStrategy,
    ) {
        let params = with_write_mode(update(), mode);
        let route = resolve(&params, &source(&["key", "a"]), &target_schema(), &[]).unwrap();
        assert_eq!(route.engine, plan(JoinType::Inner, write));
    }

    #[rstest]
    #[case::partial_struct(partial_struct(), "missing=[s.y]")]
    #[case::duplicate(source(&["key", "a", "a"]), "Duplicate field name")]
    #[case::control(Schema::new(vec![Field::new("key", DataType::UInt32, false), Field::new(MERGE_ACTION_COLUMN, DataType::UInt8, true)]), "reserved")]
    #[case::missing_key(source(&["a"]), "every join key")]
    fn test_overlay_invalid_source(#[case] source: Schema, #[case] message: &str) {
        let params = with_write_mode(update(), MergeInsertWriteMode::DataOverlay);
        let err = resolve(&params, &source, &target_schema(), &["key"]).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. } | Error::Schema { .. }),
            "{err}"
        );
        assert!(err.to_string().contains(message), "{err}");
        assert!(!err.to_string().contains("RewriteRows instead"), "{err}");
    }

    #[rstest]
    #[case::full_source(update(), full_source(), "the source covers every dataset column")]
    #[case::keys_only(update(), source(&["key"]), "the source carries no column besides the join key")]
    #[case::matched_delete(params(WhenMatched::Delete, false, WhenNotMatchedBySource::Keep), source(&["key", "a"]), "when_matched must update")]
    #[case::insert(upsert(), source(&["key", "a"]), "inserting unmatched source rows")]
    #[case::delete_by_source(params(WhenMatched::UpdateAll, false, WhenNotMatchedBySource::Delete), source(&["key", "a"]), "deleting target rows unmatched by the source")]
    fn test_rewrite_columns_blockers(
        #[case] params: MergeInsertParams,
        #[case] source: Schema,
        #[case] blocker: &str,
    ) {
        let target = target_schema();
        if source != full_source() {
            let overlay = with_write_mode(params.clone(), MergeInsertWriteMode::DataOverlay);
            let err = resolve(&overlay, &source, &target, &["key"]).unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains(blocker), "{err}");
        }
        let params = with_write_mode(params, MergeInsertWriteMode::RewriteColumns);
        for error in [
            resolve(&params, &source, &target, &[]).unwrap_err(),
            validate_source(&params, &source, &target, ConcreteFileVersion::V2_1).unwrap_err(),
        ] {
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            let message = error.to_string();
            assert!(
                message.contains("MergeInsertWriteMode::RewriteColumns cannot express")
                    && message.contains(blocker),
                "{message}"
            );
        }
    }

    /// A source that names every column but only some fields of a struct still
    /// leaves data in place, at any depth.
    #[rstest]
    #[case::struct_field(DataType::Struct(struct_fields(&["x"])))]
    #[case::nested_struct_field(DataType::Struct(Fields::from(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("y", DataType::Struct(struct_fields(&["p"])), true),
    ])))]
    fn test_rewrite_columns_with_partial_struct(#[case] partial: DataType) {
        let target = lance_core::datatypes::Schema::try_from(&Schema::new(vec![
            Field::new("key", DataType::UInt32, false),
            Field::new(
                "s",
                DataType::Struct(Fields::from(vec![
                    Field::new("x", DataType::Int32, true),
                    Field::new("y", DataType::Struct(struct_fields(&["p", "q"])), true),
                ])),
                true,
            ),
        ]))
        .unwrap();
        let source = Schema::new(vec![
            Field::new("key", DataType::UInt32, false),
            Field::new("s", partial, true),
        ]);
        let update = with_write_mode(update(), MergeInsertWriteMode::RewriteColumns);
        validate_source(&update, &source, &target, ConcreteFileVersion::V2_1).unwrap();
        let route = resolve(&update, &source, &target, &[]).unwrap();
        assert_eq!(
            route.engine,
            legacy(
                LegacyJoin::FullTable,
                MergeInsertWriteStrategy::RewriteColumns
            )
        );

        // Another blocker is still reported, without the claim that the source
        // covers everything.
        let delete = with_write_mode(
            params(WhenMatched::Delete, false, WhenNotMatchedBySource::Keep),
            MergeInsertWriteMode::RewriteColumns,
        );
        let message = validate_source(&delete, &source, &target, ConcreteFileVersion::V2_1)
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("when_matched must update")
                && !message.contains("covers every dataset column"),
            "{message}"
        );
    }

    fn pair(name: &str) -> Field {
        Field::new(name, DataType::Struct(struct_fields(&["x", "y"])), true)
    }

    fn half(name: &str) -> Field {
        Field::new(name, DataType::Struct(struct_fields(&["x"])), true)
    }

    fn packed(name: &str) -> Field {
        pair(name).with_metadata(std::collections::HashMap::from([(
            "lance-encoding:packed".to_string(),
            "true".to_string(),
        )]))
    }

    fn map_of(name: &str, value: Field) -> Field {
        let entries = Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("key", DataType::Utf8, false),
                value,
            ])),
            false,
        );
        Field::new(
            name,
            DataType::Map(std::sync::Arc::new(entries), false),
            true,
        )
    }

    /// A packed struct and a map are each written whole, so a column patch
    /// cannot leave part of one in place. A source that names only some of
    /// its fields, or names them in another order, is left to the top-level
    /// rule, whatever else it leaves out.
    ///
    /// The schema check refuses most of these sources before the write mode
    /// is looked at, so this asks the rule itself.
    #[rstest]
    #[case::packed_alone(vec![packed("s")], vec![half("s")])]
    #[case::packed_beside_partial_struct(vec![packed("s"), pair("t")], vec![half("s"), half("t")])]
    #[case::packed_in_another_order_beside_partial_struct(
        vec![packed("s"), pair("t")],
        vec![Field::new("s", DataType::Struct(struct_fields(&["y", "x"])), true), half("t")]
    )]
    #[case::map_value_beside_partial_struct(
        vec![map_of("m", pair("value")), pair("t")],
        vec![map_of("m", half("value")), half("t")]
    )]
    #[case::packed_nested_beside_omitted_field(
        vec![Field::new(
            "o",
            DataType::Struct(Fields::from(vec![packed("p"), Field::new("q", DataType::Int32, true)])),
            true,
        )],
        vec![Field::new("o", DataType::Struct(Fields::from(vec![half("p")])), true)]
    )]
    fn test_rewrite_columns_with_part_of_a_whole_field(
        #[case] target: Vec<Field>,
        #[case] source: Vec<Field>,
    ) {
        let key = Field::new("key", DataType::UInt32, false);
        let target = lance_core::datatypes::Schema::try_from(&Schema::new(
            [vec![key.clone()], target].concat(),
        ))
        .unwrap();
        let source = Schema::new([vec![key], source].concat());
        assert_eq!(
            rewrite_columns_blockers(&update(), &source, &target),
            ["the source covers every dataset column, so there is nothing to skip"]
        );
    }

    #[rstest]
    #[case::insert(true, Some("[\"req\"]"))]
    #[case::update_only(false, None)]
    fn test_non_nullable_missing_column(#[case] insert: bool, #[case] error: Option<&str>) {
        let target = lance_core::datatypes::Schema::try_from(&Schema::new(vec![
            Field::new("key", DataType::UInt32, false),
            Field::new("a", DataType::Int64, true),
            Field::new("req", DataType::Int64, false),
        ]))
        .unwrap();
        let source = Schema::new(vec![
            Field::new("key", DataType::UInt32, false),
            Field::new("a", DataType::Int64, true),
        ]);
        let params = params(WhenMatched::UpdateAll, insert, WhenNotMatchedBySource::Keep);
        let result = resolve(&params, &source, &target, &[]);
        match error {
            Some(columns) => {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
                let message = error.to_string();
                assert!(
                    message.contains("Cannot insert rows with a partial-schema source")
                        && message.contains(columns),
                    "{message}"
                );
            }
            None => assert_eq!(
                result.unwrap().shape,
                SourceShape::Subset {
                    missing: vec!["req".into()]
                }
            ),
        }
    }

    #[rstest]
    #[case::update_with_unknown_column(update(), false)]
    #[case::delete_with_unknown_column(
        params(WhenMatched::Delete, false, WhenNotMatchedBySource::Keep),
        true
    )]
    fn test_validate_source(#[case] params: MergeInsertParams, #[case] is_valid: bool) {
        let source = Schema::new(vec![
            Field::new("key", DataType::UInt32, false),
            Field::new("unknown", DataType::Utf8, true),
        ]);
        let result = validate_source(
            &params,
            &source,
            &target_schema(),
            ConcreteFileVersion::V2_1,
        );
        assert_eq!(result.is_ok(), is_valid, "{result:?}");
    }

    #[rstest]
    #[case::full(full_source(), SchemaComparison::FullCompatible)]
    #[case::subset(source(&["key", "a"]), SchemaComparison::Subschema)]
    #[case::partial_struct(partial_struct(), SchemaComparison::Subschema)]
    fn test_classify_legacy_source(#[case] source: Schema, #[case] comparison: SchemaComparison) {
        assert_eq!(
            classify_legacy_source(&source, &target_schema(), ConcreteFileVersion::V2_1).unwrap(),
            comparison
        );
    }
}
