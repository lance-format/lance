// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The merge insert operation merges a batch of new data into an existing batch of old data.  This can be
//! used to implement a bulk update-or-insert (upsert), bulk delete or find-or-create operation.  It can also be used to
//! replace a specified region of data with new data (e.g. replace the data for the month of January)
//!
//! The terminology for this operation can be slightly confusing.  We try and stick with the terminology from
//! SQL.  The "target table" is the OLD data that already exists.  The "source table" is the NEW data which is
//! being inserted into the dataset.
//!
//! In order for this operation to work we need to be able to match rows from the source table with rows in the
//! target table.  For example, given a row we need to know if this is a brand-new row or matches an existing row.
//!
//! This match condition is currently limited to a key-match.  This means we consider a row to be a match if the
//! key columns are identical in both the source and the target.  This means that you will need some kind of
//! meaningful key column to be able to perform a merge insert.
//!
//! On stable-row-id V2 tables that opt into `lance.row_lineage.spill`, the V2
//! row-rewrite plan spills carried row ids and creation versions above the
//! table's inline budget. Updated and inserted rows are written to separate
//! fragments so inserts retain commit-assigned lineage through conflict retries.
//! Spilling is disabled by default and does not rewrite existing fragments.

// Internal column name for the merge action. Using "__action" to avoid collisions with user columns.
const MERGE_ACTION_COLUMN: &str = "__action";
// ## NULL-safe source row detection via sentinel column
//
// The merge join uses standard SQL equality for ON columns, which means NULL != NULL.
// After an outer join we need to know for each output row whether it came from the
// source side, the target side, or both.  The naive approach — checking whether an ON
// column IS NOT NULL — is wrong: a source row whose ON column is legitimately NULL is
// indistinguishable from a NULL introduced by the outer join on the target side.
//
// Solution: inject a `lit(true)` sentinel into every source row *before* the join.
// After the join:
//   - source rows (matched or unmatched)  → sentinel = true   (never NULL)
//   - target-only rows                    → sentinel = NULL   (outer-join fill)
//
// `assign_action` then uses `sentinel IS NOT NULL` instead of key-column IS NOT NULL
// to determine which side each row came from.  The sentinel is stripped by
// `prepare_stream_schema` and never written to the dataset.
pub(super) const MERGE_SOURCE_SENTINEL: &str = "__merge_source_sentinel";

pub mod inserted_rows;

use inserted_rows::KeyExistenceFilter;

use super::{
    TargetBaseInfo, WriteMode, WriteParams, validate_and_resolve_target_bases_with_primary,
};
use crate::dataset::utils::trim_source_dictionaries;
use crate::{
    Dataset, dataset::blob::BlobPayloadInventory, dataset::rowids::inline_row_lineage_max_bytes,
    dataset::transaction::Transaction, io::exec::Planner,
};
use arrow_array::{BooleanArray, RecordBatch};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{Column as DFColumn, Statistics, TableReference};
use datafusion::error::DataFusionError;
use datafusion::{
    catalog::{Session, TableProvider, streaming::StreamingTable},
    execution::{TaskContext, context::SessionContext, runtime_env::RuntimeEnv},
    logical_expr::{self, Expr, JoinType, TableType},
    physical_expr::{EquivalenceProperties, PhysicalExpr},
    physical_plan::{
        ChildStats, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
        SendableRecordBatchStream, StatisticsArgs,
        joins::{HashJoinExec, PartitionMode, SortMergeJoinExec},
        stream::RecordBatchStreamAdapter,
        streaming::PartitionStream,
    },
    prelude::DataFrame,
    scalar::ScalarValue,
};
use futures::{
    StreamExt, TryStreamExt,
    stream::{self},
};
use lance_core::{
    Error, ROW_ID, Result,
    datatypes::SchemaCompareOptions,
    error::{InvalidInputSnafu, box_error},
};
use lance_datafusion::exec::{ExecutionAnalysis, LanceExecutionOptions, OneShotPartitionStream};
use lance_derive::async_trait;
use lance_file::version::ConcreteFileVersion;
use lance_index::mem_wal::CompactedSsTable;
use lance_select::RowAddrTreeMap;
#[cfg(test)]
use lance_table::format::Fragment;
use lance_table_runtime::blob::{blob_v2_layout, prepared_to_logical_blob_schema};
use lance_table_runtime::write::representation::TableRepresentation;
use snafu::ResultExt;
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use uuid::Uuid;

mod adaptive;
pub(crate) mod analysis;
pub use analysis::{MergeOperatorSpills, MergeSubplan};
mod assign_action;
mod builder;
pub(in crate::dataset) mod exec;
mod job;
mod logical_plan;
mod merger;
mod route;
mod row_ids;
mod update_fragments;

/// Check a merge source against the target schema. As on append, a legacy
/// blob input matches a Blob v2 target column, and a writer-prepared one is
/// compared as the logical columns it writes; the writer converts both.
fn check_source_schema(
    source: &lance_core::datatypes::Schema,
    target: &lance_core::datatypes::Schema,
    options: &SchemaCompareOptions,
    version: ConcreteFileVersion,
) -> Result<()> {
    let source = prepared_to_logical_blob_schema(source)?;
    source.check_compatible(target, options).or_else(|err| {
        let (source, target) =
            lance_table_runtime::write::blob_write_comparison_schemas(&source, target, version)?;
        source.check_compatible(&target, options).map_err(|_| err)
    })
}

/// Build a source schema in target field order while preserving the source's
/// logical leaf types. The latter matters for extension columns such as Arrow
/// JSON, whose write input is Utf8 while the dataset's physical type is binary.
pub(crate) fn canonical_source_schema(
    source: &Schema,
    target: &Schema,
) -> std::result::Result<Schema, ArrowError> {
    fn canonical_field(source: &Field, target: &Field) -> std::result::Result<Field, ArrowError> {
        // A blob carries what the writer needs beyond the target's columns: a
        // prepared blob's reference, a logical blob's byte range.
        if blob_v2_layout(source).is_some() {
            return Ok(source.clone());
        }
        let data_type = match (source.data_type(), target.data_type()) {
            (DataType::Struct(source_fields), DataType::Struct(target_fields)) => {
                let fields = target_fields
                    .iter()
                    .map(|target_field| {
                        let source_field = source_fields
                            .iter()
                            .find(|field| field.name() == target_field.name())
                            .ok_or_else(|| {
                                ArrowError::SchemaError(format!(
                                    "field {} does not exist in source struct {}",
                                    target_field.name(),
                                    source.name()
                                ))
                            })?;
                        canonical_field(source_field, target_field).map(Arc::new)
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                DataType::Struct(fields.into())
            }
            (DataType::List(source_item), DataType::List(target_item)) => {
                DataType::List(Arc::new(canonical_field(source_item, target_item)?))
            }
            (DataType::LargeList(source_item), DataType::LargeList(target_item)) => {
                DataType::LargeList(Arc::new(canonical_field(source_item, target_item)?))
            }
            (
                DataType::FixedSizeList(source_item, size),
                DataType::FixedSizeList(target_item, _),
            ) => {
                DataType::FixedSizeList(Arc::new(canonical_field(source_item, target_item)?), *size)
            }
            (DataType::Map(source_entries, sorted), DataType::Map(target_entries, _)) => {
                DataType::Map(
                    Arc::new(canonical_field(source_entries, target_entries)?),
                    *sorted,
                )
            }
            _ => source.data_type().clone(),
        };
        Ok(source.clone().with_data_type(data_type))
    }

    let fields = target
        .fields()
        .iter()
        .map(|target_field| {
            let source_field = source.field_with_name(target_field.name()).map_err(|_| {
                ArrowError::SchemaError(format!(
                    "field {} does not exist in source schema",
                    target_field.name()
                ))
            })?;
            canonical_field(source_field, target_field).map(Arc::new)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(Schema::new_with_metadata(fields, source.metadata().clone()))
}

/// Format key values for error messages via extracting "on" column values from the given RecordBatch.
pub fn format_key_values_on_columns(
    batch: &RecordBatch,
    row_idx: usize,
    on_columns: &[String],
) -> String {
    let mut on_values = Vec::new();

    for col_name in on_columns {
        if let Some(col_idx) = batch.schema().column_with_name(col_name) {
            let column = batch.column(col_idx.0);
            let value_str = if column.is_null(row_idx) {
                "NULL".to_string()
            } else {
                // Convert the value to string representation
                match ScalarValue::try_from_array(column, row_idx) {
                    Ok(scalar_value) => match &scalar_value {
                        ScalarValue::Utf8(Some(s)) | ScalarValue::LargeUtf8(Some(s)) => {
                            format!("\"{}\"", s)
                        }
                        _ => scalar_value.to_string(),
                    },
                    Err(_) => format!("<{:?}>", column.data_type()),
                }
            };
            on_values.push(format!("{} = {}", col_name, value_str));
        }
    }

    if on_values.is_empty() {
        "<unable to extract on column values>".to_string()
    } else {
        on_values.join(", ")
    }
}

/// Create duplicate rows error via extracting "on" column values from the given RecordBatch.
pub fn create_duplicate_row_error(
    batch: &RecordBatch,
    row_idx: usize,
    on_columns: &[String],
) -> DataFusionError {
    DataFusionError::External(Box::new(Error::invalid_input(format!(
        "Ambiguous merge inserts are prohibited: multiple source rows match the same target row on ({}). \
                    Please ensure each target row is matched by at most one source row.",
        format_key_values_on_columns(batch, row_idx, on_columns)
    ))))
}

/// Error for a source row that matched a target row under `WhenMatched::Fail`.
fn create_matched_row_error(
    batch: &RecordBatch,
    row_idx: usize,
    on_columns: &[String],
) -> DataFusionError {
    DataFusionError::Execution(format!(
        "Merge insert failed: found matching row with key values: {}",
        format_key_values_on_columns(batch, row_idx, on_columns)
    ))
}

/// Canonicalize top-level signed float zeros (`-0.0 -> +0.0`) to match
/// DataFusion's `JoinKeyComparator`, without recursing into dictionaries.
fn normalize_join_key_scalar(value: ScalarValue) -> ScalarValue {
    type Float16Native =
        <arrow_array::types::Float16Type as arrow_array::ArrowPrimitiveType>::Native;
    match value {
        ScalarValue::Float16(Some(v)) if v == Float16Native::ZERO => {
            ScalarValue::Float16(Some(Float16Native::ZERO))
        }
        ScalarValue::Float32(Some(0.0)) => ScalarValue::Float32(Some(0.0)),
        ScalarValue::Float64(Some(0.0)) => ScalarValue::Float64(Some(0.0)),
        other => other,
    }
}

/// Extracts a normalized non-null join key for `row_idx`, returning `Ok(None)`
/// if any key column is NULL (since NULL != NULL under SQL equality).
fn extract_normalized_join_key(
    batch: &RecordBatch,
    row_idx: usize,
    on_columns: &[String],
) -> datafusion::common::Result<Option<Vec<ScalarValue>>> {
    let mut key = Vec::with_capacity(on_columns.len());
    for column_name in on_columns {
        let column = batch.column_by_name(column_name).ok_or_else(|| {
            DataFusionError::Internal(format!(
                "merge insert key column '{}' not found in source batch",
                column_name
            ))
        })?;
        let value = ScalarValue::try_from_array(column, row_idx)?;
        if value.is_null() {
            return Ok(None);
        }
        key.push(normalize_join_key_scalar(value));
    }
    Ok(Some(key))
}

/// Atomically adds `delta` to a skipped-duplicate counter, failing on `u64` overflow.
fn add_skipped_duplicates_atomic(
    counter: &AtomicU64,
    delta: u64,
) -> datafusion::common::Result<()> {
    if delta == 0 {
        return Ok(());
    }
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        let updated = current.checked_add(delta).ok_or_else(|| {
            DataFusionError::Execution(format!(
                "source duplicate count overflow at {} with batch count {}",
                current, delta
            ))
        })?;
        match counter.compare_exchange_weak(current, updated, Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => return Ok(()),
            Err(actual) => current = actual,
        }
    }
}

/// Tracks non-null join keys for source rows that will be inserted.
///
/// NULL join keys are deliberately not tracked because merge insert uses SQL
/// equality, where a key containing NULL does not equal another such key.
#[derive(Debug, Default)]
struct InsertedKeyTracker {
    keys: HashSet<Vec<ScalarValue>>,
}

impl InsertedKeyTracker {
    /// Returns true when the row has a new key or a key containing NULL.
    fn insert(
        &mut self,
        batch: &RecordBatch,
        row_idx: usize,
        on_columns: &[String],
    ) -> datafusion::common::Result<bool> {
        let Some(key) = extract_normalized_join_key(batch, row_idx, on_columns)? else {
            return Ok(true);
        };
        Ok(self.keys.insert(key))
    }
}

/// How a merge insert writes the merged rows to disk.
///
/// A partial-schema update (the source omits some dataset columns) can be
/// written two ways, and which one writes fewer bytes depends on the fraction of
/// each fragment's rows the source matches, which is only known once the join
/// has run. So the mode is chosen by the caller rather than guessed here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MergeInsertWriteMode {
    /// Let the engine choose.
    ///
    /// Currently always rewrites whole rows, except on the one path that
    /// predates this enum: a partial-schema update. That path prices both ways
    /// from the stored column sizes of the matched fragments and uses whichever
    /// writes fewer bytes in total: patching columns, as it always has, or
    /// rewriting the matched rows. Ties, merges that insert rows, tables with
    /// stable row ids or blob columns, partially supplied structs, and V1 files
    /// patch.
    ///
    /// Rewriting the matched rows gives up index coverage of them, as
    /// [`MergeInsertWriteMode::RewriteRows`] does.
    #[default]
    Auto,
    /// Delete the matched rows and write whole rows into new fragments.
    ///
    /// Cost scales with the number of matched rows, so this is the cheaper mode
    /// when few rows match or when most columns are being replaced anyway.
    ///
    /// For a partial-schema update this gives up the scalar-index probe on the
    /// join key if there is one, because the indexed path only ever patches
    /// columns.
    RewriteRows,
    /// Attach new data files holding the source columns to the fragments that
    /// already hold the matched rows, and tombstone the old versions of those
    /// columns.
    ///
    /// The columns the source omits are neither read nor written, so this is the
    /// cheaper mode for a narrow update of a wide table. The replacement column
    /// file covers every row of each fragment it touches, so the bytes written
    /// barely fall as fewer rows match.
    ///
    /// Errors if the merge cannot be expressed this way: it must update matched
    /// rows only (no inserts, no matched deletes, no delete-by-source) with a
    /// source that omits at least one dataset column or struct field, carries
    /// at least one column besides the join key, and carries no blob column.
    RewriteColumns,
}

/// Describes how rows should be handled when there is no matching row in the source table
///
/// These are old rows which do not match any new data
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Hash)]
pub enum WhenNotMatchedBySource {
    /// Do not delete rows from the target table
    ///
    /// This can be used for a find-or-create or an upsert operation
    Keep,
    /// Delete all rows from target table that don't match a row in the source table
    Delete,
    /// Delete rows from the target table if there is no match AND the expression evaluates to true
    ///
    /// This can be used to replace a region of data with new data
    DeleteIf(Expr),
}

impl WhenNotMatchedBySource {
    /// Create an instance of WhenNotMatchedBySource::DeleteIf from
    /// an SQL filter string
    ///
    /// This will parse the filter string (using the schema of the provided
    /// dataset) and simplify the resulting expression
    pub fn delete_if(dataset: &Dataset, expr: &str) -> Result<Self> {
        let planner = Planner::new(Arc::new(dataset.schema().into()));
        let expr = planner
            .parse_filter(expr)
            .map_err(box_error)
            .context(InvalidInputSnafu {})?;
        let expr = planner
            .optimize_expr(expr)
            .map_err(box_error)
            .context(InvalidInputSnafu {})?;
        Ok(Self::DeleteIf(expr))
    }
}

/// Describes how rows should be handled when there is a match between the target table and source table
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Hash)]
pub enum WhenMatched {
    /// The row is deleted from the target table and a new row is inserted based on the source table
    ///
    /// This can be used to achieve upsert behavior
    UpdateAll,
    /// The row is kept unchanged
    ///
    /// This can be used to achieve find-or-create behavior
    DoNothing,
    /// The row is updated (similar to UpdateAll) only for rows where the expression evaluates to
    /// true
    ///
    /// Columns are qualified with `source.` or `target.`. An unqualified column refers to the
    /// target when the source does not carry it, and is rejected as ambiguous when it does.
    UpdateIf(String),
    /// The row is updated (similar to UpdateAll) only for rows where the expression evaluates to
    /// true
    ///
    /// Columns are qualified with the `source` or `target` relation. An unqualified column refers
    /// to the target when the source does not carry it, and is rejected as ambiguous when it does.
    UpdateIfExpr(Expr),
    /// Fail the operation if a match is found
    ///
    /// This can be used to ensure that no existing rows are overwritten or modified after inserted.
    Fail,
    /// The matching row is deleted from the target table
    ///
    /// This can be used for bulk deletion by matching on key columns.
    /// Unlike UpdateAll, no new row is inserted - the matched row is simply removed.
    Delete,
}

impl WhenMatched {
    pub fn update_if(_dataset: &Dataset, expr: &str) -> Result<Self> {
        // Store the expression string and defer parsing until we know which path to take
        Ok(Self::UpdateIf(expr.to_string()))
    }

    pub fn update_if_expr(expr: Expr) -> Self {
        Self::UpdateIfExpr(expr)
    }
}

/// Describes how rows should be handled when there is no matching row in the target table
///
/// These are new rows which do not match any old data
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WhenNotMatched {
    /// The new row is inserted into the target table
    ///
    /// This is used in both find-or-create and upsert operations
    InsertAll,
    /// The new row is ignored
    DoNothing,
}

/// Describes how to handle duplicate source rows.
///
/// If the source contains duplicates and `FirstSeen` behavior doesn't match your needs,
/// sort the source data before passing it to the merge insert operation.
/// Rows whose join keys contain NULL are not duplicates because merge insert uses SQL
/// equality, where NULL does not equal NULL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum SourceDedupeBehavior {
    /// Fail if multiple source rows match the same target row (default)
    #[default]
    Fail,
    /// Keep the first row for each join key and skip subsequent rows
    ///
    /// This applies both to rows that match a target row and to unmatched rows that
    /// would otherwise insert the same non-null join key more than once.
    FirstSeen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PlanFileVersion(ConcreteFileVersion);

impl PartialOrd for PlanFileVersion {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        // DataFusion requires extension-node parameters to have a deterministic
        // structural order. This is only plan identity; operation capability
        // decisions always match on ConcreteFileVersion directly.
        self.0
            .to_data_file_numbers()
            .partial_cmp(&other.0.to_data_file_numbers())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Hash)]
pub(in crate::dataset) struct MergeInsertParams {
    // The column(s) to join on
    pub(in crate::dataset) on: Vec<String>,
    // If true, then update all columns of the old data to the new data when there is a match
    when_matched: WhenMatched,
    // If true, then insert all columns of the new data when there is no match in the old data
    insert_not_matched: bool,
    // Controls whether data that is not matched by the source is deleted or not
    pub(in crate::dataset) delete_not_matched_by_source: WhenNotMatchedBySource,
    conflict_retries: u32,
    // When the source is a one-shot stream and `conflict_retries > 0`, the source
    // is spilled (memory, then disk) so it can be replayed on each retry. Set to
    // false to fail fast on contention instead of buffering the stream. Has no
    // effect on re-scannable sources; arbitrary providers may still use bounded
    // replay within an indexed attempt to preserve one logical snapshot.
    spill_for_retry: bool,
    retry_timeout: Duration,
    // MemWAL SSTables to mark as compacted when this commit succeeds.
    compacted_sstables: Vec<CompactedSsTable>,
    // The `dir_id` of the MemWAL `compacted_sstables` belongs to.
    mem_wal_dir_id: Option<String>,
    // If true, skip auto cleanup during commits. This should be set to true
    // for high frequency writes to improve performance. This is also useful
    // if the writer does not have delete permissions and the clean up would
    // just try and log a failure anyway.
    skip_auto_cleanup: bool,
    // Controls whether to use indices for the merge operation. Default is true.
    // Setting to false forces a full table scan even if an index exists.
    use_index: bool,
    // Allow IndexJoin for eligible indexed merges. Independent of legacy index probes.
    use_index_join: bool,
    // How the merged rows are written to disk. Default is `Auto`, which today
    // always rewrites whole rows.
    write_mode: MergeInsertWriteMode,
    // Controls how to handle duplicate source rows that match the same target row.
    source_dedupe_behavior: SourceDedupeBehavior,
    // Number of inner commit retries for manifest version conflicts. Default is 20.
    commit_retries: Option<u32>,
    // Target base IDs for routing new fragments, mirroring WriteParams::target_bases.
    target_bases: Option<Vec<u32>>,
    // Target base names or path URIs (unresolved), mirroring
    // WriteParams::target_base_names_or_paths. Resolved at execution time.
    target_base_names_or_paths: Option<Vec<String>>,
    // Target all registered bases, mirroring WriteParams::target_all_bases.
    // Some(include_primary); resolved at execution time.
    target_all_bases: Option<bool>,
    // Exact output data file version. The manifest default is used when absent.
    data_storage_version: Option<PlanFileVersion>,
}

/// Resolve a top-level column identifier (which may be a literal `field.name` containing dots or
/// backticks, or a quoted `field_path`) to its field ID without dropping special characters.
pub(in crate::dataset) fn resolve_top_level_field_id(
    schema: &lance_core::datatypes::Schema,
    name: &str,
) -> Option<i32> {
    schema
        .fields
        .iter()
        .find(|f| f.name == name)
        .or_else(|| {
            schema
                .fields
                .iter()
                .find(|f| f.name.eq_ignore_ascii_case(name))
        })
        .map(|f| f.id)
        .or_else(|| {
            schema
                .resolve_case_insensitive(name)
                .and_then(|path| path.first().map(|f| f.id))
        })
}

impl MergeInsertParams {
    /// Whether new data files are routed to registered bases rather than the
    /// dataset's primary storage.
    fn routes_to_target_bases(&self) -> bool {
        self.target_bases.is_some()
            || self.target_base_names_or_paths.is_some()
            || self.target_all_bases.is_some()
    }

    fn deletes_only_unmatched_targets(&self) -> bool {
        !self.insert_not_matched
            && matches!(self.when_matched, WhenMatched::DoNothing)
            && matches!(
                self.delete_not_matched_by_source,
                WhenNotMatchedBySource::Delete
            )
    }

    /// Return ON field IDs only when they match the declared primary key.
    pub(in crate::dataset) fn primary_key_field_ids(
        &self,
        schema: &lance_core::datatypes::Schema,
    ) -> Option<Vec<i32>> {
        let field_ids: Vec<i32> = self
            .on
            .iter()
            .filter_map(|name| schema.fields.iter().find(|field| &field.name == name))
            .map(|field| field.id)
            .collect();
        let pk_field_ids: Vec<i32> = schema
            .unenforced_primary_key()
            .iter()
            .map(|field| field.id)
            .collect();
        (!pk_field_ids.is_empty() && field_ids == pk_field_ids).then_some(field_ids)
    }

    pub(in crate::dataset) fn write_version(&self, dataset: &Dataset) -> ConcreteFileVersion {
        self.data_storage_version
            .map(|version| version.0)
            .unwrap_or_else(|| dataset.manifest.data_storage_format.lance_file_format())
    }

    fn carried_lineage_spill_budget(&self, dataset: &Dataset) -> Result<Option<usize>> {
        if dataset.manifest.uses_stable_row_ids()
            && self.write_version(dataset) != ConcreteFileVersion::V1
            && matches!(
                self.when_matched,
                WhenMatched::UpdateAll | WhenMatched::UpdateIf(_) | WhenMatched::UpdateIfExpr(_)
            )
        {
            inline_row_lineage_max_bytes(dataset)
        } else {
            Ok(None)
        }
    }
}

/// Staged-transaction execution overrides for [`MergeInsertJob`].
#[derive(Debug, Clone)]
pub(in crate::dataset) struct StagedWriteContext {
    pub(in crate::dataset) deletion_write_options: lance_table_runtime::write::DeletionWriteOptions,
    pub(in crate::dataset) preserve_row_lineage_below: Option<u64>,
}

/// A MergeInsertJob inserts new rows, deletes old rows, and updates existing rows all as
/// part of a single transaction.
pub struct MergeInsertJob {
    // The column to merge the new data into
    dataset: Arc<Dataset>,
    // The parameters controlling how to merge the two streams
    params: MergeInsertParams,
    // The caller's parameters for the data files this job writes. Kept out of
    // `MergeInsertParams`, which the logical plan compares and hashes.
    write_params: Arc<WriteParams>,
    // Transaction properties stored on the committed or staged merge-insert transaction.
    // Kept out of `MergeInsertParams` so `MergeInsertParams` stays `PartialOrd + Hash`.
    transaction_properties: Option<Arc<HashMap<String, String>>>,
    // Shared by the replay and write stages, including across commit retries.
    spill_session_context: SessionContext,
    spill_execution_options: LanceExecutionOptions,
    uses_caller_runtime: bool,
    // Overrides applied when running inside a StagedTransaction.
    staged_context: Option<StagedWriteContext>,
    // Active only during a committed attempt when `overlap_data_manifest_write`
    // is enabled and the merge is eligible for deferred single-PUT uploads.
    pending_data_uploads: Option<lance_io::object_writer::PendingSinglePutCollector>,
    // The lookup index on a single merge key, loaded by routing only for a
    // merge it may send to the index join, and handed to the index join rule
    // so both decide from the same state. Cleared when a retry replaces the dataset.
    key_lookup_index:
        tokio::sync::OnceCell<Option<Arc<crate::datafusion::lookup_index::LookupIndex>>>,
}

/// Build a merge insert operation.
///
/// This operation is similar to SQL's MERGE statement. It allows you to merge
/// new data with existing data.
///
/// Use the [MergeInsertBuilder] to construct an merge insert job.
///
/// If the `on` parameter is empty, the builder will fall back to the
/// schema's unenforced primary key (if configured). If neither `on` nor a
/// primary key is available, this constructor returns an error.
/// For example:
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::dataset::{MergeInsertBuilder, WhenNotMatched, WhenNotMatchedBySource};
/// # use datafusion::physical_plan::SendableRecordBatchStream;
/// # use datafusion::prelude::Expr;
/// # use std::sync::Arc;
/// # async fn example(dataset: Arc<Dataset>, new_data1: SendableRecordBatchStream, new_data2: SendableRecordBatchStream, new_data3: SendableRecordBatchStream, month_eq_jan: Expr) -> Result<()> {
/// // find-or-create, insert new rows only
/// let (updated_dataset, _stats) = MergeInsertBuilder::try_new(dataset.clone(), vec!["my_key".to_string()])?
///     .try_build()?
///     .execute(new_data1)
///     .await?;
///
/// // upsert, insert or update
/// let (updated_dataset, _stats) = MergeInsertBuilder::try_new(dataset.clone(), vec!["my_key".to_string()])?
///     .when_not_matched(WhenNotMatched::InsertAll)
///     .try_build()?
///     .execute(new_data2)
///     .await?;
///
/// // replace data for month=january
/// let (updated_dataset, _stats) = MergeInsertBuilder::try_new(dataset.clone(), vec!["my_key".to_string()])?
///     .when_not_matched(WhenNotMatched::InsertAll)
///     .when_not_matched_by_source(WhenNotMatchedBySource::DeleteIf(month_eq_jan))
///     .try_build()?
///     .execute(new_data3)
///     .await?;
/// # Ok(())
/// # }
/// ```
///
#[derive(Debug, Clone)]
pub struct MergeInsertBuilder {
    dataset: Arc<Dataset>,
    params: MergeInsertParams,
    write_params: Arc<WriteParams>,
    transaction_properties: Option<Arc<HashMap<String, String>>>,
    runtime_env: Option<Arc<RuntimeEnv>>,
}

/// Resolve the merge insert target bases against the base paths registered in
/// the dataset manifest. Returns `None` when no target bases were requested.
/// Base id [`super::PRIMARY_BASE_ID`] and the dataset's URI refer to the
/// dataset's primary storage.
///
/// Resolution runs once per execution attempt so retries validate against the
/// manifest version they are writing to.
async fn resolve_target_bases(
    dataset: &Dataset,
    params: &MergeInsertParams,
) -> Result<Option<Vec<TargetBaseInfo>>> {
    if !params.routes_to_target_bases() {
        return Ok(None);
    }
    // Reuse the normal write path resolution (validation, name/path lookup,
    // and per-base credential handling) through a parameter shim.
    let mut write_params = WriteParams {
        mode: WriteMode::Append,
        target_bases: params.target_bases.clone(),
        target_base_names_or_paths: params.target_base_names_or_paths.clone(),
        target_all_bases: params.target_all_bases,
        session: Some(dataset.session.clone()),
        store_params: dataset.table_state.store_params.as_deref().cloned(),
        base_store_params: dataset.table_state.base_store_params.as_deref().cloned(),
        ..Default::default()
    };
    validate_and_resolve_target_bases_with_primary(
        &mut write_params,
        Some(&dataset.manifest.base_paths),
        &dataset.table_state.storage,
        &dataset.table_state.base,
        dataset.uri(),
    )
    .await
}

/// Wrap a one-shot stream in a non-replayable [`StreamingTable`] provider.
///
/// The provider can only be scanned once (its single partition hands out the
/// underlying stream), so it must not be used where retries may re-scan it.
fn one_shot_provider(stream: SendableRecordBatchStream) -> Result<Arc<dyn TableProvider>> {
    let schema = stream.schema();
    // Not a wrapper around the provider: planning tells sources apart by their provider type.
    let stream = trim_source_dictionaries(stream);
    let partition = Arc::new(OneShotPartitionStream::new(stream));
    Ok(Arc::new(StreamingTable::try_new(schema, vec![partition])?))
}

/// Present a merge source with its string and binary columns in the target
/// table's representations, and its Arrow JSON text as the stored JSON,
/// converted as each scan reads them.
///
/// Returns the provider unchanged when no column needs converting, so a
/// source that already matches keeps its statistics and filter pushdown.
fn source_in_table_representation(
    provider: Arc<dyn TableProvider>,
    target: &lance_core::datatypes::Schema,
    version: ConcreteFileVersion,
) -> Result<Arc<dyn TableProvider>> {
    let Some(representation) =
        TableRepresentation::try_new_with_json(provider.schema().as_ref(), target, version)
    else {
        return Ok(provider);
    };
    Ok(Arc::new(TableRepresentationProvider {
        provider,
        target: Arc::new(target.clone()),
        version,
        schema: representation.schema().clone(),
    }))
}

/// A merge source whose scans convert each batch to the target table's
/// representations, partition by partition, so the order in which each
/// partition's rows are read is the source's own.
///
/// The JSON encoding matters for more than storage: the source is joined
/// against the table, whose JSON columns are read in the stored form, so a
/// JSON key given as text has to be encoded before that join or it never
/// compares equal to a stored document.
#[derive(Debug)]
struct TableRepresentationProvider {
    provider: Arc<dyn TableProvider>,
    target: Arc<lance_core::datatypes::Schema>,
    version: ConcreteFileVersion,
    schema: Arc<Schema>,
}

#[async_trait]
impl TableProvider for TableRepresentationProvider {
    fn schema(&self) -> Arc<Schema> {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        self.provider.table_type()
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        limit: Option<usize>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        // Filters stay above this scan: they are written against the
        // converted types, which the source does not have.
        let input = self.provider.scan(state, projection, &[], limit).await?;
        match TableRepresentation::try_new_with_json(
            input.schema().as_ref(),
            &self.target,
            self.version,
        ) {
            Some(representation) => Ok(Arc::new(TableRepresentationExec::new(
                input,
                representation,
            ))),
            None => Ok(input),
        }
    }
}

/// Converts each batch of every input partition to the target table's
/// representations, keeping the input's partitioning and row order.
#[derive(Debug)]
struct TableRepresentationExec {
    input: Arc<dyn ExecutionPlan>,
    representation: TableRepresentation,
    properties: Arc<PlanProperties>,
}

impl TableRepresentationExec {
    fn new(input: Arc<dyn ExecutionPlan>, representation: TableRepresentation) -> Self {
        let input_properties = input.properties();
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(representation.schema().clone()),
            input_properties.output_partitioning().clone(),
            input_properties.emission_type,
            input_properties.boundedness,
        ));
        Self {
            input,
            representation,
            properties,
        }
    }
}

impl DisplayAs for TableRepresentationExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "TableRepresentationExec")
    }
}

impl ExecutionPlan for TableRepresentationExec {
    fn name(&self) -> &str {
        "TableRepresentationExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion::common::Result<TreeNodeRecursion>,
    ) -> datafusion::common::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self::new(
            children[0].clone(),
            self.representation.clone(),
        )))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> datafusion::common::Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let representation = self.representation.clone();
        let converted = input.map(move |batch| {
            batch.and_then(|batch| {
                representation
                    .convert_batch(&batch)
                    .map_err(DataFusionError::from)
            })
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.representation.schema().clone(),
            converted,
        )))
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
}

/// Scans source partitions sequentially and removes duplicate non-null keys.
///
/// Deduplicating before the join fixes the `FirstSeen` winner at the source
/// boundary, before DataFusion can reorder rows. The tracker retains only keys,
/// so this stays streaming without buffering source batches.
#[derive(Debug)]
struct DeduplicatingSourcePartitionStream {
    input: Arc<dyn ExecutionPlan>,
    schema: Arc<Schema>,
    on_columns: Vec<String>,
    skipped_duplicates: Arc<AtomicU64>,
}

impl DeduplicatingSourcePartitionStream {
    fn new(
        input: Arc<dyn ExecutionPlan>,
        on_columns: Vec<String>,
        skipped_duplicates: Arc<AtomicU64>,
    ) -> Self {
        let schema = input.schema();
        Self {
            input,
            schema,
            on_columns,
            skipped_duplicates,
        }
    }
}

impl PartitionStream for DeduplicatingSourcePartitionStream {
    fn schema(&self) -> &Arc<Schema> {
        &self.schema
    }

    fn execute(
        &self,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> SendableRecordBatchStream {
        let input = self.input.clone();
        let partition_count = input.properties().output_partitioning().partition_count();
        let partition_streams = stream::iter(0..partition_count)
            .map(move |partition| input.execute(partition, context.clone()))
            .try_flatten();

        let mut tracker = InsertedKeyTracker::default();
        let on_columns = self.on_columns.clone();
        let skipped_duplicates = self.skipped_duplicates.clone();
        skipped_duplicates.store(0, Ordering::Relaxed);
        let deduplicated = partition_streams.map(move |batch| {
            let batch = batch?;
            let mut keep = Vec::with_capacity(batch.num_rows());
            let mut num_skipped = 0_u64;
            for row_idx in 0..batch.num_rows() {
                let is_first = tracker.insert(&batch, row_idx, &on_columns)?;
                keep.push(is_first);
                if !is_first {
                    num_skipped = num_skipped.checked_add(1).ok_or_else(|| {
                        DataFusionError::Execution(
                            "source duplicate count overflowed u64".to_string(),
                        )
                    })?;
                }
            }

            add_skipped_duplicates_atomic(&skipped_duplicates, num_skipped)?;

            if num_skipped == 0 {
                Ok(batch)
            } else {
                arrow::compute::filter_record_batch(&batch, &BooleanArray::from(keep))
                    .map_err(DataFusionError::from)
            }
        });

        Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            deduplicated,
        ))
    }
}

/// Reject `_rowid` join keys with null values before the join.
///
/// `_rowid` is nullable in Lance's own `with_row_id()` output because its
/// validity bitmap doubles as a selection vector, so the source schema cannot
/// express this constraint. A null key never matches a target row and would be
/// silently skipped by the join, hiding a caller mistake.
///
/// The source is wrapped rather than replaced with a streaming table: the
/// merge sizes materialized sources from `MemTable` and uses the scan's
/// statistics to choose the hash-join build side. Both must survive validation.
#[derive(Debug)]
pub(super) struct RowIdValidatingProvider {
    pub(super) provider: Arc<dyn TableProvider>,
}

impl RowIdValidatingProvider {
    pub(super) fn new(provider: Arc<dyn TableProvider>) -> Self {
        Self { provider }
    }
}

#[async_trait]
impl TableProvider for RowIdValidatingProvider {
    fn schema(&self) -> Arc<Schema> {
        self.provider.schema()
    }

    fn table_type(&self) -> TableType {
        self.provider.table_type()
    }

    fn statistics(&self) -> Option<Statistics> {
        self.provider.statistics()
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        let input = self
            .provider
            .scan(state, projection, filters, limit)
            .await?;
        let row_id_col = input.schema().index_of(ROW_ID).map_err(|_| {
            DataFusionError::External(Box::new(Error::invalid_input(format!(
                "Merge insert source is missing the '{ROW_ID}' join key"
            ))))
        })?;
        Ok(Arc::new(RowIdValidatingExec::new(input, row_id_col)))
    }
}

/// Checks every batch of every partition without changing the source's
/// partitioning, ordering or statistics as seen by the physical optimizer.
#[derive(Debug)]
struct RowIdValidatingExec {
    input: Arc<dyn ExecutionPlan>,
    properties: Arc<PlanProperties>,
    row_id_col: usize,
}

impl RowIdValidatingExec {
    fn new(input: Arc<dyn ExecutionPlan>, row_id_col: usize) -> Self {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(input.schema()),
            input.properties().output_partitioning().clone(),
            input.properties().emission_type,
            input.properties().boundedness,
        ));
        Self {
            input,
            properties,
            row_id_col,
        }
    }
}

impl DisplayAs for RowIdValidatingExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "RowIdValidatingExec")
    }
}

impl ExecutionPlan for RowIdValidatingExec {
    fn name(&self) -> &str {
        "RowIdValidatingExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion::common::Result<TreeNodeRecursion>,
    ) -> datafusion::common::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self::new(children[0].clone(), self.row_id_col)))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> datafusion::common::Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let row_id_col = self.row_id_col;
        let validated = input.map(move |batch| {
            let batch = batch?;
            let null_count = batch.column(row_id_col).null_count();
            if null_count > 0 {
                return Err(DataFusionError::External(Box::new(Error::invalid_input(
                    format!(
                        "Merge insert source column '{ROW_ID}' contains {null_count} null value(s); row IDs cannot be null"
                    ),
                ))));
            }
            Ok(batch)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.input.schema(),
            validated,
        )))
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> datafusion::common::Result<Arc<Statistics>> {
        Ok(input_stats[0].clone())
    }
}

/// Re-expose every dataset column the source does not carry under its bare
/// dataset field name, taking the value from the `target` side of the join.
///
/// `df` is the target-joined-source plan, whose target columns are qualified
/// `target` and whose source columns are qualified `source`. For matched rows a
/// filled column carries the existing target value (preserving non-source
/// columns on update); for unmatched source rows the outer join leaves the
/// target side NULL, so inserts get NULL. The unqualified name matches the
/// dataset field and makes it a normal data column from the write exec's
/// perspective.
///
/// A column `from_target` rejects is filled with a NULL of the target column's
/// type instead, which keeps it out of the target scan. That is only correct
/// when no row that reaches the write needs its stored value.
///
/// A filled column replaces `target.X` in place rather than being appended, so
/// the output is the join schema with some columns unqualified, in the same
/// order, and the same width. Appending instead would leave both `target.X` and
/// a bare `X` in scope, which downstream column references read as ambiguous.
fn fill_missing_target_columns(
    df: DataFrame,
    dataset_schema: &Schema,
    source_field_names: &HashSet<String>,
    from_target: impl Fn(&str) -> bool,
) -> Result<DataFrame> {
    let missing_from_source: HashSet<&str> = dataset_schema
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .filter(|name| !source_field_names.contains(*name))
        .collect();
    if missing_from_source.is_empty() {
        return Ok(df);
    }

    // Keep this a single projection. `DataFrame::with_column` would express the
    // fill one field at a time and read better, but each call re-lists every
    // column in a fresh `Projection`, so a per-field loop nests N of them and
    // the optimizer's recursive walk overflows the stack on wide tables (#9504).
    let target_qualifier = TableReference::bare("target");
    let projection = df
        .schema()
        .iter()
        .map(|(qualifier, field)| {
            let expr = logical_expr::col(DFColumn::from((qualifier, field)));
            if qualifier == Some(&target_qualifier)
                && missing_from_source.contains(field.name().as_str())
            {
                // Same type and metadata as the target column, so the write
                // handles both alike.
                let expr = match from_target(field.name()) {
                    true => expr,
                    false => logical_expr::lit_with_metadata(
                        ScalarValue::try_from(field.data_type())?,
                        Some(field.as_ref().into()),
                    ),
                };
                // An alias is unqualified, which is what drops the `target.`
                // prefix and makes this a plain data column.
                Ok(expr.alias(field.name()))
            } else {
                Ok(expr)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(df.select(projection)?)
}

/// How the merge plan reads the target's blob columns: legacy blobs as binary,
/// Blob v2 as descriptors. The target scan and the deferred take of
/// `MergeConditionExec` must agree, or a condition sees different types.
fn target_blob_handling(dataset: &Dataset) -> lance_core::datatypes::BlobHandling {
    lance_core::datatypes::BlobHandling::SomeBlobsBinary(
        dataset
            .schema()
            .fields_pre_order()
            .filter(|field| field.is_blob() && !field.is_blob_v2())
            .map(|field| field.id as u32)
            .collect(),
    )
}

/// Merger will store these statistics as it runs (for each batch)
#[derive(Debug, Default, Clone)]
pub struct MergeStats {
    /// Number of inserted rows (for user statistics)
    pub num_inserted_rows: u64,
    /// Number of updated rows (for user statistics)
    pub num_updated_rows: u64,
    /// Number of deleted rows (for user statistics)
    /// Note: This is different from internal references to 'deleted_rows', since we technically "delete" updated rows during processing.
    /// However those rows are not shared with the user.
    pub num_deleted_rows: u64,
    /// Number of attempts performed.
    ///
    /// See [`MergeInsertBuilder::conflict_retries`] for more information.
    pub num_attempts: u32,
    /// Total bytes written to storage. This currently only includes data files.
    pub bytes_written: u64,
    /// Number of data files written. This currently only includes data files.
    pub num_files_written: u64,
    /// Number of duplicate source rows skipped (when SourceDedupeBehavior::FirstSeen)
    pub num_skipped_duplicates: u64,
}

pub struct UncommittedMergeInsert {
    pub transaction: Transaction,
    /// Physical row addresses removed by this merge. Pass these to
    /// [`CommitBuilder::with_affected_rows`](crate::dataset::CommitBuilder::with_affected_rows) when committing the staged transaction
    /// to distinguish disjoint row updates within the same fragment.
    pub affected_rows: Option<RowAddrTreeMap>,
    /// Staging statistics. Pass the observed insert count to
    /// [`CommitBuilder::with_inserted_row_count`](crate::dataset::CommitBuilder::with_inserted_row_count)
    /// when committing the same transaction.
    pub stats: MergeStats,
    pub inserted_rows_filter: Option<KeyExistenceFilter>,
}

#[cfg(test)]
mod tests;

/// Row cap for indexed external-sort output batches; payload rows may be wide.
const INDEXED_JOIN_BATCH_ROWS: usize = 128;

/// Working limits shared by the indexed join and the downstream fragment sort.
struct MergeInsertBudget {
    batch_bytes: usize,
    sorted_source_bytes: usize,
    fragment_partitions: usize,
}

impl MergeInsertBudget {
    const MAX_BATCH_BYTES: usize = 25 * 1024 * 1024;

    fn new(options: &LanceExecutionOptions) -> Self {
        let pool = options.mem_pool_size();
        let sorted_source_bytes = pool as usize / 8;
        // A sort accounts for both the input and its sorted copy. Keep capped batches
        // within a fair share of the pool and avoid very large copies in larger pools.
        let batch_bytes = sorted_source_bytes.clamp(1, Self::MAX_BATCH_BYTES);
        // Each fragment partition needs one merge reservation and two working batches.
        let partition_bytes =
            options.sort_spill_reservation_bytes().max(1) + 2 * Self::MAX_BATCH_BYTES;
        let fragment_partitions =
            usize::try_from((pool / partition_bytes as u64).max(1)).unwrap_or(usize::MAX);
        Self {
            batch_bytes,
            sorted_source_bytes,
            fragment_partitions,
        }
    }
}

/// The managed blob payloads a merge insert write node created.
///
/// Only the full-schema node can create any. The in-place node refuses a source
/// that carries a blob column and never inserts rows, and the delete-only node
/// writes no data.
fn created_blob_payloads(plan: &dyn ExecutionPlan) -> Option<&BlobPayloadInventory> {
    plan.downcast_ref::<exec::FullSchemaMergeInsertExec>()
        .map(|full_exec| full_exec.created_blob_payloads())
}

/// Diagnostics from an uncommitted merge execution.
///
/// Join operators and stage times are available in `execution.operators`, with
/// their identity, partition, and metric kind preserved. Index segment counts
/// and logical rows read are absent unless their producers expose them there.
///
/// When a source build exhausts the memory pool and the merge retries with the
/// target, the report describes only the retry. The failed attempt appears in
/// no field except `replay_spills`, which covers the whole operation.
#[derive(Clone, Debug)]
pub struct MergeInsertAnalysis {
    /// Identifier shared with the analysis tracing span, never used as a process metric label.
    pub operation_id: Uuid,
    /// Formatted plan, execution outcome, independent wall time, and detailed metrics.
    pub execution: ExecutionAnalysis,
    /// Join strategy, type, and operator path from the physical plan that ran.
    pub joins: Vec<MergeInsertJoin>,
    /// Actual physical write strategy, including the delete-only sink. An
    /// insert-only merge reports [`MergeInsertWriteStrategy::RewriteRows`].
    pub write_mode: MergeInsertWriteStrategy,
    /// Complete logical change counts and data-file bytes, or `None` on failure.
    /// Bytes exclude deletion files, blob payloads, and scratch/replay/operator spills.
    /// Analysis deletes these data files rather than committing them.
    pub stats: Option<MergeStats>,
    /// Existing fragments modified or removed; excludes newly inserted fragments.
    /// `None` means the write sink did not produce a complete transaction.
    pub fragments_touched: Option<usize>,
    /// Separately executed plans. Paths within each plan are local to its unique id.
    pub subplans: Vec<MergeSubplan>,
    /// Operator spills across root and subplans, counted once per physical producer.
    pub operator_spills: MergeOperatorSpills,
    /// Operation-owned replay traffic across every attempt, including zero when
    /// all replay remains buffered.
    pub replay_spills: lance_datafusion::spill::ReplaySpillUsage,
    /// Scratch measurements, absent when this route uses no diagnostic scratch owner.
    /// Persistent row-lineage files and DataFusion/replay spills are not scratch files.
    pub scratch_spills: Option<lance_io::spill::SpillUsage>,
    /// Logical target read visits reported by scan producers, excluding deleted rows.
    /// Repeated reads count again; absent when the selected reader does not measure them.
    pub target_rows_read: Option<usize>,
    /// Fragment read visits reported by scanners, not unique fragment ids. Absent if unmeasured.
    pub fragments_read: Option<usize>,
    /// Whether an index probe executed. False identifies a measured non-indexed join.
    pub index_used: Option<bool>,
    /// Number of selected join-index segments, absent when probes do not report selection.
    /// A non-indexed join reports Some(0), regardless of unrelated dataset index metadata.
    pub join_index_segments: Option<usize>,
    /// Actual join-node time, overlapping the inclusive merge write time.
    pub join_duration: Option<Duration>,
    /// Inclusive sink/orchestration time, overlapping join time; absent when unmeasured.
    pub merge_write_duration: Option<Duration>,
    /// Rows emitted by join nodes before merge actions; not distinct target addresses.
    pub joined_rows: Option<usize>,
    /// Distinct target addresses from the index probe, excluding uncovered rows.
    /// Multiple source rows can match a single address.
    pub mapped_target_rows: Option<usize>,
}

/// Resolved physical write behavior, distinct from the caller's rewrite policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MergeInsertWriteStrategy {
    /// Write whole rows, replacing matched rows or appending unmatched inserts.
    /// An insert-only merge also reports this strategy, even though it only appends.
    RewriteRows,
    /// Attach replacement column files to existing fragments.
    RewriteColumns,
    /// Write deletion files without writing replacement data rows.
    DeleteOnly,
}

/// Join algorithm chosen by physical planning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MergeInsertJoinStrategy {
    /// Hash join, including whether its build side is collected or partitioned.
    Hash(PartitionMode),
    /// Merge of sorted inputs, which can spill while sorting.
    SortMerge,
    /// Scalar index lookups with an in-memory map for uncovered rows.
    Index,
}

/// A join in the analyzed physical plan, identified without parsing formatted text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeInsertJoin {
    /// Owning subplan id; zero identifies the root execution.
    pub subplan_id: usize,
    /// Child indices from the plan root, matching the detailed operator metrics.
    pub path: Vec<usize>,
    /// Physical join algorithm.
    pub strategy: MergeInsertJoinStrategy,
    /// Physical join type after source/target side selection and optimization.
    pub join_type: JoinType,
}

fn collect_merge_joins(plan: &dyn ExecutionPlan) -> Vec<MergeInsertJoin> {
    fn visit(plan: &dyn ExecutionPlan, path: Vec<usize>, output: &mut Vec<MergeInsertJoin>) {
        let join = if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
            Some((
                MergeInsertJoinStrategy::Hash(*join.partition_mode()),
                *join.join_type(),
            ))
        } else if let Some(join) = plan.downcast_ref::<crate::io::exec::index_join::IndexJoinExec>()
        {
            Some((MergeInsertJoinStrategy::Index, join.join_type()))
        } else {
            plan.downcast_ref::<SortMergeJoinExec>()
                .map(|join| (MergeInsertJoinStrategy::SortMerge, join.join_type()))
        };
        if let Some((strategy, join_type)) = join {
            output.push(MergeInsertJoin {
                subplan_id: 0,
                path: path.clone(),
                strategy,
                join_type,
            });
        }
        for (index, child) in plan.children().into_iter().enumerate() {
            let mut child_path = path.clone();
            child_path.push(index);
            visit(child.as_ref(), child_path, output);
        }
    }
    let mut joins = Vec::new();
    visit(plan, Vec::new(), &mut joins);
    joins
}
