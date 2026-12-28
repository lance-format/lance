// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::assign_action::{
    bind_struct_columns, condition_target_columns, null_fields_of_null_structs,
    struct_target_nested_fields,
};
use super::inserted_rows::{KeyExistenceFilterBuilder, extract_key_value_from_batch};
use super::update_fragments::PartialStruct;
use super::{
    InsertedKeyTracker, MergeInsertParams, MergeStats, SourceDedupeBehavior, WhenMatched,
    WhenNotMatchedBySource, create_duplicate_row_error, create_matched_row_error,
};
use crate::dataset::utils::CapturedRowIds;
use crate::io::exec::Planner;
use arrow_array::{
    Array, BooleanArray, RecordBatch, StructArray, UInt32Array, UInt64Array, cast::AsArray,
    types::UInt64Type,
};
use arrow_schema::{DataType, Field, Fields, Schema};
use arrow_select::take::take_record_batch;
use datafusion::error::DataFusionError;
use datafusion::logical_expr::Expr;
use datafusion::{
    physical_plan::{ColumnarValue, PhysicalExpr},
    scalar::ScalarValue,
};
use futures::{
    Stream,
    stream::{self},
};
use lance_arrow::SchemaExt;
use lance_core::datatypes::format_field_path;
use lance_core::{Error, ROW_ADDR, ROW_ADDR_FIELD, ROW_ID, ROW_ID_FIELD, Result};
use lance_datafusion::logical_expr::{coerce_filter_type_to_boolean, resolve_expr};
use roaring::RoaringTreemap;
use std::sync::{Arc, Mutex};

// "update if" expressions typically compare fields from the source table to the target table.
// These tables have the same schema and so filter expressions need to differentiate.  To do that
// we wrap the left side and the right side in a struct and make a single "combined schema"
fn combined_schema(source: &Schema, target: &Schema) -> Schema {
    let nullable = |schema: &Schema| -> Fields {
        schema
            .fields
            .iter()
            .map(|f| f.as_ref().clone().with_nullable(true))
            .collect()
    };
    Schema::new(vec![
        Field::new("source", DataType::Struct(nullable(source)), false),
        Field::new("target", DataType::Struct(nullable(target)), false),
    ])
}

/// The schema an "update if" SQL condition is parsed against: the
/// [`combined_schema`] of `source` and `target`, plus each `target` column
/// as a top-level field, so that an unqualified dataset column resolves with
/// its type wherever it appears, including in function arguments, before
/// [`bind_struct_columns`] binds it to the `target` struct. A column named
/// `source` or `target` is left out, since that name refers to the struct.
fn condition_parse_schema(source: &Schema, target: &Schema) -> Schema {
    let combined = combined_schema(source, target);
    let unqualified = target
        .fields
        .iter()
        .filter(|f| f.name() != "source" && f.name() != "target")
        .map(|f| Arc::new(f.as_ref().clone().with_nullable(true)));
    Schema::new(
        combined
            .fields
            .iter()
            .cloned()
            .chain(unqualified)
            .collect::<Fields>(),
    )
}

// This takes a double-wide table (e.g. the result of the outer join below) and takes the left
// half, puts it into a struct, then takes the right half, and puts that into a struct.  This
// makes the table match the "combined schema" so we can apply an "update if" expression
fn unzip_batch(batch: &RecordBatch, combined: &Schema) -> Result<RecordBatch> {
    let missing =
        |name: &str| Error::internal(format!("merge insert join is missing column '{name}'"));
    let struct_fields = |idx: usize| -> Result<Fields> {
        match combined.field(idx).data_type() {
            DataType::Struct(fields) => Ok(fields.clone()),
            other => Err(Error::internal(format!(
                "merge insert condition schema holds {other} where a struct was expected"
            ))),
        }
    };

    let source_fields = struct_fields(0)?;
    let width = source_fields.len();
    let source_arrays = source_fields
        .iter()
        .map(|f| {
            batch
                .column_by_name(f.name())
                .cloned()
                .ok_or_else(|| missing(f.name()))
        })
        .collect::<Result<Vec<_>>>()?;
    let source = StructArray::try_new(source_fields, source_arrays, None)?;

    let target_fields = struct_fields(1)?;
    let target_arrays = target_fields
        .iter()
        .map(|f| {
            target_column_index(batch.schema_ref(), f.name(), width)
                .map(|i| batch.column(i).clone())
                .ok_or_else(|| missing(&format!("target_{}", f.name())))
        })
        .collect::<Result<Vec<_>>>()?;
    let target = StructArray::try_new(target_fields, target_arrays, None)?;

    Ok(RecordBatch::try_new(
        Arc::new(combined.clone()),
        vec![Arc::new(source), Arc::new(target)],
    )?)
}

// A sync-safe structure that is shared by all of the "process batch" tasks.
//
// Note: we are not currently using parallelism but this still needs to be sync because it is
//       held across an await boundary (and we might use parallelism someday)
#[derive(Debug, Clone)]
pub(super) struct Merger {
    // As the merger runs it will update the list of deleted rows
    pub(super) deleted_rows: Arc<Mutex<Vec<u64>>>,
    // Shared collection to capture row ids that need to be updated
    pub(super) updating_row_ids: Arc<Mutex<CapturedRowIds>>,
    // Physical delete expression, only set if params.delete_not_matched_by_source is DeleteIf
    delete_expr: Option<Arc<dyn PhysicalExpr>>,
    // User statistics for merging
    pub(super) merge_stats: Arc<Mutex<MergeStats>>,
    // Only set if params.when_matched is UpdateIf
    match_filter: Option<MatchFilter>,
    // The parameters controlling the merge
    params: MergeInsertParams,
    /// Carry row IDs until full-schema upsert output is ordered for writing.
    pub(super) with_row_id: bool,
    /// Number of source columns leading each joined batch.
    num_source_columns: usize,
    /// Column of the target row id in each joined batch.
    row_id_col: usize,
    /// Emit target `_rowaddr` on output batches (partial-schema in-place updates).
    emit_row_addr: bool,
    /// Column of the target row address in each joined batch, if carried.
    row_addr_col: Option<usize>,
    /// The output schema of the stream.
    output_schema: Arc<Schema>,
    /// Whether to enable stable row ids
    enable_stable_row_ids: bool,
    /// When set, matched rows with `row_id >= threshold` are rewritten without
    /// preserving row IDs or `created_at` versions.
    preserve_row_lineage_below: Option<u64>,
    /// Set to track processed row IDs to detect duplicates
    processed_row_ids: Arc<Mutex<RoaringTreemap>>,
    /// Target rows whose first source row was already seen, before the update
    /// condition is applied. Only used by FirstSeen mode with a condition.
    seen_row_ids: Arc<Mutex<RoaringTreemap>>,
    /// Set to track non-null keys of rows inserted by FirstSeen mode
    processed_insert_keys: Arc<Mutex<InsertedKeyTracker>>,
    /// Inserted keys for declared primary-key conflict detection; absent otherwise.
    pub(super) inserted_rows_filter: Arc<Mutex<Option<KeyExistenceFilterBuilder>>>,
    /// Source structs that omit a non-nullable target field, each with the
    /// column of its target struct in the joined batches.
    target_struct_checks: Arc<[(usize, PartialStruct)]>,
}

impl Merger {
    // Creates a new merger with an empty set of deleted rows, compiles expressions, if present
    #[allow(
        clippy::too_many_arguments,
        reason = "The merger is built once from the route's schemas, flags, filters and struct checks"
    )]
    pub(super) fn try_new(
        params: MergeInsertParams,
        update_condition: Option<MergerCondition>,
        schema: Arc<Schema>,
        joined_schema: &Schema,
        emit_row_addr: bool,
        enable_stable_row_ids: bool,
        preserve_row_lineage_below: Option<u64>,
        inserted_rows_filter: Option<KeyExistenceFilterBuilder>,
        partial_structs: Vec<PartialStruct>,
    ) -> Result<Self> {
        let delete_expr = if let WhenNotMatchedBySource::DeleteIf(expr) =
            &params.delete_not_matched_by_source
        {
            let planner = Planner::new(schema.clone());
            let expr = planner.optimize_expr(expr.clone())?;
            let physical_expr = planner.create_physical_expr(&expr)?;
            let data_type = physical_expr.data_type(&schema)?;
            if data_type != DataType::Boolean {
                return Err(Error::invalid_input(format!(
                    "Merge insert conditions must be expressions that return a boolean value, received expression ({}) which has data type {}",
                    expr, data_type
                )));
            }
            Some(physical_expr)
        } else {
            None
        };
        let match_filter = match update_condition {
            Some(MergerCondition {
                expr,
                target_columns,
                ..
            }) => {
                let target_schema = target_schema_for(&schema, &target_columns, joined_schema)?;
                let combined_schema = Arc::new(combined_schema(&schema, &target_schema));
                let planner = Planner::new(combined_schema.clone());
                let expr = planner.optimize_expr(expr)?;
                let match_expr = planner.create_physical_expr(&expr)?;
                let data_type = match_expr.data_type(combined_schema.as_ref())?;
                if data_type != DataType::Boolean {
                    return Err(Error::invalid_input(format!(
                        "Merge insert conditions must be expressions that return a boolean value, received a 'when matched update if' expression ({}) which has data type {}",
                        expr, data_type
                    )));
                }
                Some(MatchFilter {
                    schema: combined_schema,
                    expr: match_expr,
                })
            }
            None => None,
        };
        let num_source_columns = schema.fields.len();
        // The joined batches hold the source columns, then the target columns
        // (the source's, then those the condition reads), then the target's
        // row id and, for a partial-schema source, its row address.
        let column_index = |name: &str| {
            target_column_index(joined_schema, name, num_source_columns).ok_or_else(|| {
                Error::internal(format!(
                    "merge insert join is missing column 'target_{name}'"
                ))
            })
        };
        let target_struct_checks: Vec<(usize, PartialStruct)> = partial_structs
            .into_iter()
            .filter(PartialStruct::omits_required)
            .map(|partial| Ok((column_index(partial.name())?, partial)))
            .collect::<Result<_>>()?;
        let has_row_addr = emit_row_addr || enable_stable_row_ids;
        let row_id_col = column_index(ROW_ID)?;
        let row_addr_col = has_row_addr.then(|| column_index(ROW_ADDR)).transpose()?;
        let expected_row_id_col = joined_schema.fields().len() - 1 - usize::from(has_row_addr);
        let target_needs_only_join_keys = !matches!(
            params.when_matched,
            WhenMatched::UpdateIf(_) | WhenMatched::UpdateIfExpr(_)
        ) && !matches!(
            params.delete_not_matched_by_source,
            WhenNotMatchedBySource::DeleteIf(_)
        ) && match_filter.is_none();
        let min_target_columns = if target_needs_only_join_keys {
            params.on.len() + target_struct_checks.len()
        } else {
            num_source_columns
        };
        if row_id_col != expected_row_id_col
            || row_addr_col.is_some_and(|col| col != row_id_col + 1)
            || row_id_col < num_source_columns + min_target_columns
        {
            return Err(Error::internal(format!(
                "merge insert join schema does not match the merger layout: {joined_schema:?}"
            )));
        }
        let with_row_id = enable_stable_row_ids
            && !emit_row_addr
            && (params.insert_not_matched || preserve_row_lineage_below.is_some())
            && matches!(
                params.when_matched,
                WhenMatched::UpdateAll | WhenMatched::UpdateIf(_) | WhenMatched::UpdateIfExpr(_)
            );
        let output_schema = if emit_row_addr {
            Arc::new(schema.try_with_column(ROW_ADDR_FIELD.clone())?)
        } else if with_row_id {
            Arc::new(schema.try_with_column(ROW_ID_FIELD.clone())?)
        } else {
            schema
        };

        Ok(Self {
            deleted_rows: Arc::new(Mutex::new(Vec::new())),
            updating_row_ids: Arc::new(Mutex::new(CapturedRowIds::new(enable_stable_row_ids))),
            delete_expr,
            merge_stats: Arc::new(Mutex::new(MergeStats::default())),
            match_filter,
            params,
            with_row_id,
            num_source_columns,
            row_id_col,
            emit_row_addr,
            row_addr_col,
            output_schema,
            enable_stable_row_ids,
            preserve_row_lineage_below,
            processed_row_ids: Arc::new(Mutex::new(RoaringTreemap::new())),
            seen_row_ids: Arc::new(Mutex::new(RoaringTreemap::new())),
            processed_insert_keys: Arc::new(Mutex::new(InsertedKeyTracker::default())),
            inserted_rows_filter: Arc::new(Mutex::new(inserted_rows_filter)),
            target_struct_checks: target_struct_checks.into(),
        })
    }

    /// Rejects a row whose target struct is null where the source omits a
    /// non-nullable field of it.
    ///
    /// `matched` holds the joined rows about to be written. The join already
    /// carries the target of every source column, so nothing more is read.
    fn check_target_structs(
        checks: &[(usize, PartialStruct)],
        matched: &RecordBatch,
    ) -> Result<()> {
        for (target_col, partial) in checks {
            partial.validate_target(matched.column(*target_col), None)?;
        }
        Ok(())
    }

    pub(super) fn output_schema(&self) -> &Arc<Schema> {
        &self.output_schema
    }

    // Retrieves a bitmap of rows where at least one of the given columns is
    // not null.
    fn not_all_null(batch: &RecordBatch, cols: &[usize]) -> Result<BooleanArray> {
        // For our purposes we know there is always at least 1 on key
        debug_assert!(!cols.is_empty());
        let mut at_least_one_valid = arrow::compute::is_not_null(batch.column(cols[0]))?;
        for &idx in &cols[1..] {
            let is_valid = arrow::compute::is_not_null(batch.column(idx))?;
            at_least_one_valid = arrow::compute::or(&at_least_one_valid, &is_valid)?;
        }
        Ok(at_least_one_valid)
    }

    // Returns selection bitmaps for source-only, matched, and target-only rows.
    fn extract_selections(
        &self,
        combined_batch: &RecordBatch,
        row_id_col: usize,
    ) -> Result<(BooleanArray, BooleanArray, BooleanArray)> {
        // Locate source keys by name: a reordered partial-schema source can put
        // an all-null payload before its keys (lancedb/lancedb#3515).
        let combined_schema = combined_batch.schema();
        let source_key_cols = self
            .params
            .on
            .iter()
            .map(|key| {
                combined_schema.index_of(key).map_err(|_| {
                    Error::internal(format!(
                        "merge insert key column '{}' not found in joined batch",
                        key
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        // Every target row has a row id, even when its keys are NULL. A NULL
        // target row id therefore identifies a source-only row regardless of
        // its key values. With SQL equality, matched rows have non-null source
        // keys; target-only rows have NULL-padded source keys.
        let has_source_key = Self::not_all_null(combined_batch, &source_key_cols)?;
        let in_right = arrow::compute::is_not_null(combined_batch.column(row_id_col))?;
        let left_only = arrow::compute::not(&in_right)?;
        let in_both = arrow::compute::and(&has_source_key, &in_right)?;
        let right_only = arrow::compute::and(&arrow::compute::not(&has_source_key)?, &in_right)?;
        Ok((left_only, in_both, right_only))
    }

    // Given a batch of outer join data, split it into three different batches
    //
    // Process each sub-batch according to the merge insert params
    //
    // Returns 0, 1, or 2 batches
    // Potentially updates (as a side-effect) the deleted rows vec
    pub(super) async fn execute_batch(
        self,
        batch: RecordBatch,
    ) -> datafusion::common::Result<impl Stream<Item = datafusion::common::Result<RecordBatch>>>
    {
        let mut merge_statistics = self.merge_stats.lock().unwrap();
        let num_fields = batch.schema().fields.len();
        // See `try_new` for the layout of the joined batches.
        let right_offset = self.num_source_columns;
        let (row_id_col, row_addr_col) = (self.row_id_col, self.row_addr_col);
        if num_fields != row_addr_col.unwrap_or(row_id_col) + 1 {
            return Err(DataFusionError::Internal(format!(
                "merge insert joined batch has {num_fields} columns, expected {}",
                row_addr_col.unwrap_or(row_id_col) + 1
            )));
        }

        let output_row_col = if self.emit_row_addr {
            row_addr_col
        } else if self.with_row_id {
            Some(row_id_col)
        } else {
            None
        };
        let deleted_row_col = row_addr_col.unwrap_or(row_id_col);
        let output_cols = (0..right_offset).chain(output_row_col).collect::<Vec<_>>();
        let right_cols_with_id = Vec::from_iter(right_offset..num_fields);

        let mut batches = Vec::with_capacity(2);
        let (left_only, in_both, right_only) = self.extract_selections(&batch, row_id_col)?;

        // There is no contention on this mutex.  We're only using it to bypass the rust
        // borrow checker (the stream needs to be `sync` since it crosses an await point)
        let mut deleted_row_addrs = self.deleted_rows.lock().unwrap();

        // Each `WhenMatched` variant handles the matched rows (`in_both`)
        // differently.
        let match_filter = self.match_filter;
        match &self.params.when_matched {
            WhenMatched::DoNothing => {}
            WhenMatched::Delete => {
                // Matched rows are removed, not rewritten: record their physical
                // row addresses for the commit to delete and emit no replacement
                // batch. A source with duplicate keys matches the same target
                // row more than once; apply the same `source_dedupe_behavior`
                // policy as updates so a duplicate either aborts (`Fail`) or is
                // skipped and counted once (`FirstSeen`) — the commit deletes
                // the row a single time regardless.
                let matched = arrow::compute::filter_record_batch(&batch, &in_both)?;
                let row_ids = matched.column(row_id_col).as_primitive::<UInt64Type>();
                let row_addrs = matched.column(deleted_row_col).as_primitive::<UInt64Type>();

                let mut processed_row_ids = self.processed_row_ids.lock().unwrap();
                for (row_idx, &row_id) in row_ids.values().iter().enumerate() {
                    if processed_row_ids.insert(row_id) {
                        merge_statistics.num_deleted_rows += 1;
                        deleted_row_addrs.push(row_addrs.value(row_idx));
                    } else {
                        match self.params.source_dedupe_behavior {
                            SourceDedupeBehavior::Fail => {
                                return Err(create_duplicate_row_error(
                                    &matched,
                                    row_idx,
                                    &self.params.on,
                                ));
                            }
                            SourceDedupeBehavior::FirstSeen => {
                                merge_statistics.num_skipped_duplicates += 1;
                            }
                        }
                    }
                }
            }
            WhenMatched::Fail => {
                // Any matched row aborts the whole operation.
                if let Some(row_idx) = (0..in_both.len()).find(|&i| in_both.value(i)) {
                    return Err(create_matched_row_error(&batch, row_idx, &self.params.on));
                }
            }
            WhenMatched::UpdateAll | WhenMatched::UpdateIf(_) | WhenMatched::UpdateIfExpr(_) => {
                let mut matched = arrow::compute::filter_record_batch(&batch, &in_both)?;

                // `FirstSeen` keeps the first source row of each key whether or
                // not it passes the condition, so drop the later ones before the
                // condition could let one of them through. `Fail` only rejects
                // duplicates that would both update the row, so it checks after.
                if match_filter.is_some()
                    && self.params.source_dedupe_behavior == SourceDedupeBehavior::FirstSeen
                {
                    let row_ids = matched.column(row_id_col).as_primitive::<UInt64Type>();
                    let mut seen_row_ids = self.seen_row_ids.lock().unwrap();
                    let is_first = BooleanArray::from_iter(
                        row_ids
                            .values()
                            .iter()
                            .map(|&row_id| Some(seen_row_ids.insert(row_id))),
                    );
                    drop(seen_row_ids);
                    merge_statistics.num_skipped_duplicates += is_first.false_count() as u64;
                    matched = arrow::compute::filter_record_batch(&matched, &is_first)?;
                }

                if let Some(match_filter) = match_filter {
                    let unzipped = unzip_batch(&matched, &match_filter.schema)?;
                    let filtered = match_filter.expr.evaluate(&unzipped)?;
                    match filtered {
                        ColumnarValue::Array(mask) => {
                            // Some rows matched, filter down and replace those rows
                            matched =
                                arrow::compute::filter_record_batch(&matched, mask.as_boolean())?;
                        }
                        ColumnarValue::Scalar(scalar) => {
                            if let ScalarValue::Boolean(Some(true)) = scalar {
                                // All rows matched, go ahead and replace the whole batch
                            } else {
                                // Nothing matched, replace nothing
                                matched = RecordBatch::new_empty(matched.schema());
                            }
                        }
                    }
                }

                merge_statistics.num_updated_rows += matched.num_rows() as u64;

                // If the filter eliminated all rows then its important we don't try and write
                // the batch at all.  Writing an empty batch currently panics
                if matched.num_rows() > 0 {
                    let row_ids = matched.column(row_id_col).as_primitive::<UInt64Type>();

                    let mut processed_row_ids = self.processed_row_ids.lock().unwrap();
                    let mut keep_indices: Vec<u32> = Vec::with_capacity(matched.num_rows());
                    for (row_idx, &row_id) in row_ids.values().iter().enumerate() {
                        if processed_row_ids.insert(row_id) {
                            keep_indices.push(row_idx as u32);
                        } else {
                            match self.params.source_dedupe_behavior {
                                SourceDedupeBehavior::Fail => {
                                    return Err(create_duplicate_row_error(
                                        &matched,
                                        row_idx,
                                        &self.params.on,
                                    ));
                                }
                                SourceDedupeBehavior::FirstSeen => {
                                    // Skip this duplicate row (don't add to keep_indices)
                                }
                            }
                        }
                    }
                    drop(processed_row_ids);

                    // Filter out duplicate rows if any were skipped
                    let num_skipped = matched.num_rows() - keep_indices.len();
                    if num_skipped > 0 {
                        merge_statistics.num_skipped_duplicates += num_skipped as u64;
                        merge_statistics.num_updated_rows -= num_skipped as u64;

                        let indices = UInt32Array::from(keep_indices);
                        matched = take_record_batch(&matched, &indices)?;
                    }

                    // Only process and write if there are remaining rows after filtering duplicates
                    if matched.num_rows() > 0 {
                        Self::check_target_structs(&self.target_struct_checks, &matched)?;
                        // Record physical addresses for deletion and stable IDs for carried lineage.
                        let row_addrs =
                            matched.column(deleted_row_col).as_primitive::<UInt64Type>();
                        deleted_row_addrs.extend(row_addrs.values());
                        if self.enable_stable_row_ids {
                            let row_ids = matched.column(row_id_col).as_primitive::<UInt64Type>();
                            let preserved: Vec<u64> = match self.preserve_row_lineage_below {
                                Some(limit) => row_ids
                                    .values()
                                    .iter()
                                    .copied()
                                    .filter(|&id| id < limit)
                                    .collect(),
                                None => row_ids.values().to_vec(),
                            };
                            if !preserved.is_empty() {
                                self.updating_row_ids.lock().unwrap().capture(&preserved)?;
                            }
                        }

                        let mut matched_columns = Vec::from_iter(
                            matched.project(&output_cols)?.columns().iter().cloned(),
                        );
                        if self.with_row_id
                            && let Some(limit) = self.preserve_row_lineage_below
                            && let Some(row_id_arr) = matched_columns
                                .last()
                                .and_then(|c| c.as_primitive_opt::<UInt64Type>())
                            && row_id_arr.values().iter().any(|&id| id >= limit)
                        {
                            let masked = UInt64Array::from_iter((0..row_id_arr.len()).map(|i| {
                                (!row_id_arr.is_null(i) && row_id_arr.value(i) < limit)
                                    .then(|| row_id_arr.value(i))
                            }));
                            *matched_columns.last_mut().unwrap() = Arc::new(masked);
                        }
                        // The payload columns of an outer join are always nullable.  We need to restore
                        // non-nullable to columns that were originally non-nullable.  This should be safe
                        // since the not_matched rows should all be valid on the right_cols
                        //
                        // Sadly we can't use with_schema because it doesn't let you toggle nullability
                        let matched =
                            RecordBatch::try_new(self.output_schema.clone(), matched_columns)?;
                        batches.push(Ok(matched));
                    }
                }
            }
        }
        if self.params.insert_not_matched {
            let mut not_matched = arrow::compute::filter_record_batch(&batch, &left_only)?;
            if self.params.source_dedupe_behavior == SourceDedupeBehavior::FirstSeen {
                let mut processed_insert_keys = self.processed_insert_keys.lock().unwrap();
                let mut keep_indices = Vec::with_capacity(not_matched.num_rows());
                for row_idx in 0..not_matched.num_rows() {
                    if processed_insert_keys.insert(&not_matched, row_idx, &self.params.on)? {
                        keep_indices.push(row_idx as u32);
                    } else {
                        merge_statistics.num_skipped_duplicates += 1;
                    }
                }
                drop(processed_insert_keys);

                if keep_indices.len() != not_matched.num_rows() {
                    not_matched =
                        take_record_batch(&not_matched, &UInt32Array::from(keep_indices))?;
                }
            }
            // Track only rows that will actually be inserted, after source deduplication.
            if let Some(filter) = self
                .inserted_rows_filter
                .lock()
                .map_err(|_| Error::internal("Merge insert key filter lock poisoned"))?
                .as_mut()
            {
                for row_idx in 0..not_matched.num_rows() {
                    if let Some(key) =
                        extract_key_value_from_batch(&not_matched, row_idx, &self.params.on)
                    {
                        filter.insert(key)?;
                    }
                }
            }
            let not_matched = not_matched.project(&output_cols)?;
            // See comment above explaining this schema replacement
            let not_matched = RecordBatch::try_new(
                self.output_schema.clone(),
                Vec::from_iter(not_matched.columns().iter().cloned()),
            )?;

            merge_statistics.num_inserted_rows += not_matched.num_rows() as u64;
            batches.push(Ok(not_matched));
        }
        match self.params.delete_not_matched_by_source {
            WhenNotMatchedBySource::Delete => {
                let unmatched = arrow::compute::filter(batch.column(deleted_row_col), &right_only)?;
                merge_statistics.num_deleted_rows += unmatched.len() as u64;
                let row_addrs = unmatched.as_primitive::<UInt64Type>();
                deleted_row_addrs.extend(row_addrs.values());
            }
            WhenNotMatchedBySource::DeleteIf(_) => {
                let target_data = batch.project(&right_cols_with_id)?;
                let unmatched = arrow::compute::filter_record_batch(&target_data, &right_only)?;
                // `deleted_row_col` is always the final column in `right_cols_with_id`
                // (`_rowaddr` when carried, otherwise `_rowid`).
                let del_col = unmatched.num_columns() - 1;
                let to_delete = self.delete_expr.unwrap().evaluate(&unmatched)?;

                match to_delete {
                    ColumnarValue::Array(mask) => {
                        let row_addrs =
                            arrow::compute::filter(unmatched.column(del_col), mask.as_boolean())?;
                        let row_addrs = row_addrs.as_primitive::<UInt64Type>();
                        merge_statistics.num_deleted_rows += row_addrs.len() as u64;
                        deleted_row_addrs.extend(row_addrs.values());
                    }
                    ColumnarValue::Scalar(scalar) => {
                        if let ScalarValue::Boolean(Some(true)) = scalar {
                            let row_addrs = unmatched.column(del_col).as_primitive::<UInt64Type>();
                            merge_statistics.num_deleted_rows += row_addrs.len() as u64;
                            deleted_row_addrs.extend(row_addrs.values());
                        }
                    }
                }
            }
            WhenNotMatchedBySource::Keep => {}
        }

        Ok(stream::iter(batches))
    }
}

/// Index of the target-side column `target_<name>` in a joined schema; the source
/// columns come first, so the search starts after them.
fn target_column_index(joined: &Schema, name: &str, num_source_columns: usize) -> Option<usize> {
    let target_name = format!("target_{name}");
    joined
        .fields()
        .iter()
        .skip(num_source_columns)
        .position(|f| f.name() == &target_name)
        .map(|i| num_source_columns + i)
}

/// The target side of an "update if" condition: each source column's `target_<name>`
/// field as the join emits it (the indexed take projects nested children to the source's
/// subset plus the nested fields the condition reads), renamed and in source order,
/// followed by the other target columns the condition reads. A name the join does not
/// emit is left out, so planning the condition reports it as unknown.
fn target_schema_for(
    source: &Schema,
    condition_columns: &[String],
    joined: &Schema,
) -> Result<Schema> {
    let width = source.fields.len();
    let mut fields = source
        .fields
        .iter()
        .map(|f| {
            target_column_index(joined, f.name(), width)
                .map(|i| joined.field(i).as_ref().clone().with_name(f.name()))
                .ok_or_else(|| {
                    Error::internal(format!(
                        "merge insert join is missing column 'target_{}'",
                        f.name()
                    ))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    for name in condition_columns {
        if source.column_with_name(name).is_none()
            && let Some(i) = target_column_index(joined, name, width)
        {
            fields.push(joined.field(i).as_ref().clone().with_name(name));
        }
    }
    Ok(Schema::new(fields))
}

/// Whether `fields` carry the field at `path`. A path that continues into a
/// field that is not a struct, such as a map key, is carried with that field.
fn carries_path(fields: &Fields, path: &[String]) -> bool {
    let Some((name, rest)) = path.split_first() else {
        return true;
    };
    fields
        .find(name)
        .is_some_and(|(_, field)| match field.data_type() {
            DataType::Struct(children) => carries_path(children, rest),
            _ => true,
        })
}

/// A "when matched update if" condition in the form the merger evaluates it:
/// over a `source` struct of the source columns and a `target` struct of the
/// target columns the join carries (see [`combined_schema`]).
#[derive(Debug, Clone)]
pub(super) struct MergerCondition {
    /// The condition with each column reference bound to a struct field.
    expr: Expr,
    /// Top-level `target` fields the condition reads, in order of first reference.
    pub(super) target_columns: Vec<String>,
    /// Dataset columns among `target_columns` that the source does not carry,
    /// which the join must take from the target as well.
    pub(super) target_only_columns: Vec<String>,
    /// Field paths of the nested fields the condition reads and the source
    /// omits, inside dataset columns the source carries. The indexed take
    /// projects such a column to the source's fields, so it must take these as
    /// well. A nested struct the source carries in part is not listed: the
    /// condition compares the fields the source has, as for a whole column.
    pub(super) target_nested_fields: Vec<String>,
}

impl MergerCondition {
    /// Plan the "update if" condition of `params`, if any, for a merge of
    /// `source` into a dataset of `dataset_schema`.
    ///
    /// A SQL condition is parsed against [`condition_parse_schema`]: `source`
    /// and `target` structs (the `target` struct holds every dataset column),
    /// so nested fields, functions and lambdas over them resolve as fields of
    /// the structs, and each dataset column at the top level, so an
    /// unqualified one resolves with its type. Column references, and the
    /// qualified columns of a DataFusion expression, are then bound to the
    /// structs by [`bind_struct_columns`].
    pub(super) fn try_new(
        params: &MergeInsertParams,
        dataset_schema: &lance_core::datatypes::Schema,
        source: &Schema,
    ) -> Result<Option<Self>> {
        let expr = match &params.when_matched {
            WhenMatched::UpdateIf(condition) => {
                let parse_schema = condition_parse_schema(source, &Schema::from(dataset_schema));
                // The outer join makes every field nullable, which a primary key
                // does not allow, so primary keys are not validated here.
                let parse_schema_lance =
                    lance_core::datatypes::Schema::try_from_arrow_without_primary_key_validation(
                        &parse_schema,
                    )?;
                let expr = Planner::new(Arc::new(parse_schema))
                    .parse_filter_with_schema(condition, &parse_schema_lance)?;
                let expr = bind_struct_columns(expr, dataset_schema, source)?;
                // Binding turns a column into a `target` field access, which is
                // resolved again so that `target.x` written out and `x` coerce the same.
                coerce_filter_type_to_boolean(resolve_expr(&expr, &parse_schema_lance)?)
            }
            WhenMatched::UpdateIfExpr(condition) => {
                bind_struct_columns(condition.clone(), dataset_schema, source)?
            }
            _ => return Ok(None),
        };
        let target_columns = condition_target_columns(&expr, dataset_schema);
        let target_nested_fields = struct_target_nested_fields(&expr)?
            .iter()
            .filter(|path| {
                source.column_with_name(&path[0]).is_some() && !carries_path(&source.fields, path)
            })
            .map(|path| format_field_path(&path.iter().map(String::as_str).collect::<Vec<_>>()))
            .collect();
        let expr = null_fields_of_null_structs(expr)?;
        let target_only_columns = target_columns
            .iter()
            .filter(|name| {
                source.column_with_name(name).is_none()
                    && dataset_schema
                        .fields
                        .iter()
                        .any(|f| f.name.as_str() == name.as_str())
            })
            .cloned()
            .collect();
        Ok(Some(Self {
            expr,
            target_columns,
            target_only_columns,
            target_nested_fields,
        }))
    }
}

/// Physical "when matched update if" condition with the schema it evaluates against.
#[derive(Debug, Clone)]
struct MatchFilter {
    schema: Arc<Schema>,
    expr: Arc<dyn PhysicalExpr>,
}
