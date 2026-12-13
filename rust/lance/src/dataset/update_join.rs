// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded-memory implementation of fragment column updates.

pub(super) mod late_materialize;
pub(super) mod skip_null;

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, LargeListArray, ListArray, RecordBatch, RecordBatchIterator,
    RecordBatchReader, StructArray, UInt32Array, UInt64Array, new_null_array,
};
use arrow_buffer::BooleanBuffer;
use arrow_row::{OwnedRow, RowConverter, SortField};
use arrow_schema::{
    ArrowError, DataType, Field as ArrowField, FieldRef, Schema as ArrowSchema, SchemaRef,
    SortOptions,
};
use arrow_select::filter::filter_record_batch;
use datafusion::common::{JoinType, NullEquality, config::ConfigNonZeroUsize};
use datafusion::error::DataFusionError;
use datafusion::execution::context::SessionContext;
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricValue};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::{PhysicalExpr, PhysicalSortExpr};
use datafusion_physical_plan::joins::SortMergeJoinExec;
use futures::{StreamExt, stream};
use lance_arrow::memory::MemoryAccumulator;
use lance_arrow::{FieldExt, SchemaExt, interleave_batches};
use lance_core::datatypes::{
    BlobHandling, BlobV2Layout, OnMissing, OnTypeMismatch, Schema, format_field_path_minimal,
};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_datafusion::exec::{
    ExecutionStatsCallback, ExecutionSummaryCounts, HardCapBatchSizeExec, LanceExecutionOptions,
    OneShotExec, collect_execution_metrics, new_session_context,
};
use lance_datafusion::spill::{materialize_replayable_stream, materialize_stream};
use lance_datafusion::utils::reader_to_stream;
use lance_table::format::Fragment;
use roaring::RoaringBitmap;

use super::fragment::{FileFragment, FragmentUpdateColumnsResult};
use super::hash_joiner::HashJoiner;
use super::utils::SchemaAdapter;
use super::{UpdateJoinOptions, UpdateJoinStrategy, WriteParams, blob};
use late_materialize::{
    enumerate_stream, materialize_payloads, project_stream, unique_column_name,
};
use skip_null::{interleave_skipping_nulls, null_mask};

/// Row count used by scans, DataFusion operators, and the physical updater.
const EXECUTION_BATCH_SIZE: usize = 256;
/// Default DataFusion memory pool per external-update execution partition.
const DEFAULT_EXTERNAL_MEMORY_POOL_SIZE_PER_PARTITION: u64 = 256 * 1024 * 1024;
/// Upper bound for each sort's spill-merge reservation.
const MAX_SORT_MERGE_RESERVATION: usize = 10 * 1024 * 1024;
/// Upper bound for a batch entering an external sort.
const MAX_INPUT_BATCH_BYTES: usize = 25 * 1024 * 1024;
/// Fraction of the external pool available to one input batch.
const INPUT_BATCH_POOL_FRACTION: usize = 8;
/// Fraction of the external pool used to retain one materialized pipeline stage in memory.
const MATERIALIZATION_POOL_FRACTION: usize = 8;
/// Number of partitions used by the current external update plan.
///
/// TODO: Parallelize the key sorts and sort-merge join, then merge their output into the
/// single globally row-address-ordered patch stream required by [`SortedPatchCursor`].
const EXTERNAL_UPDATE_PARTITIONS: usize = 1;
/// Base name for the synthetic ordinal used to recover RHS payloads after narrow-key sorts.
const RHS_ROW_ID_BASE: &str = "__lance_update_rhs_row_id";

#[derive(Clone)]
pub(super) struct UpdateColumnsOptions {
    pub(super) execution_options: LanceExecutionOptions,
    pub(super) strategy: UpdateJoinStrategy,
    pub(super) max_hash_rows: usize,
    pub(super) max_hash_bytes: usize,
    pub(super) execution_batch_size: usize,
    pub(super) sort_spill_reservation_bytes: Option<usize>,
    pub(super) skip_null: bool,
    #[cfg(test)]
    pub(super) session_context: Option<SessionContext>,
}

impl Default for UpdateColumnsOptions {
    fn default() -> Self {
        Self::from_public(UpdateJoinOptions::default())
    }
}

impl UpdateColumnsOptions {
    fn from_public(options: UpdateJoinOptions) -> Self {
        let mut execution_options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: options.external_memory_pool_bytes(),
            max_temp_directory_size: options.max_temp_directory_bytes(),
            target_partition: Some(EXTERNAL_UPDATE_PARTITIONS),
            batch_size: Some(EXECUTION_BATCH_SIZE),
            ..Default::default()
        };
        let resolved_pool_size = execution_options
            .mem_pool_size_with_default(DEFAULT_EXTERNAL_MEMORY_POOL_SIZE_PER_PARTITION);
        execution_options.mem_pool_size = Some(resolved_pool_size);
        Self {
            execution_options,
            strategy: options.strategy(),
            max_hash_rows: options.max_hash_rows(),
            max_hash_bytes: options.max_hash_bytes(),
            execution_batch_size: EXECUTION_BATCH_SIZE,
            sort_spill_reservation_bytes: None,
            skip_null: options.skip_null(),
            #[cfg(test)]
            session_context: None,
        }
    }

    fn validate(&self) -> Result<()> {
        if self.execution_options.mem_pool_size == Some(0) {
            return Err(Error::invalid_input(
                "UpdateJoinOptions.external_memory_pool_bytes must be greater than zero, got 0"
                    .to_string(),
            ));
        }
        if self.execution_options.max_temp_directory_size == Some(0) {
            return Err(Error::invalid_input(
                "UpdateJoinOptions.max_temp_directory_bytes must be greater than zero, got 0"
                    .to_string(),
            ));
        }
        if self.execution_batch_size == 0 {
            return Err(Error::invalid_input(
                "UpdateColumnsOptions.execution_batch_size must be greater than zero, got 0"
                    .to_string(),
            ));
        }
        if self.sort_spill_reservation_bytes == Some(0) {
            return Err(Error::invalid_input(
                "UpdateColumnsOptions.sort_spill_reservation_bytes must be greater than zero, got 0"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

impl From<UpdateJoinOptions> for UpdateColumnsOptions {
    fn from(options: UpdateJoinOptions) -> Self {
        Self::from_public(options)
    }
}

enum PreparedRhs {
    Empty(RhsPreparationStats),
    InMemory(Vec<RecordBatch>, RhsPreparationStats),
    External(SendableRecordBatchStream, RhsPreparationStats),
}

#[derive(Clone, Copy)]
struct RhsPreparationStats {
    rows_at_selection: usize,
    estimated_bytes_at_selection: usize,
}

struct ExternalUpdateOptions {
    execution_options: LanceExecutionOptions,
    execution_batch_size: usize,
    sort_spill_reservation_bytes: Option<usize>,
    skip_null: bool,
    session_context: Option<SessionContext>,
    preparation_stats: RhsPreparationStats,
}

/// Normalize valid minimal Blob v2 values to the complete logical shape used
/// when existing descriptors are materialized for update fallback.
fn canonical_blob_field(field: &ArrowField) -> Result<ArrowField> {
    if field.is_blob_v2() {
        let DataType::Struct(children) = field.data_type() else {
            return Err(Error::invalid_input(format!(
                "Blob v2 field '{}' must be a struct, got {}",
                field.name(),
                field.data_type()
            )));
        };
        if BlobV2Layout::classify(children) != Some(BlobV2Layout::Logical) {
            return Err(Error::invalid_input(format!(
                "Blob v2 update field '{}' must use a logical layout, got {}",
                field.name(),
                field.data_type()
            )));
        }
        return Ok(blob::logical_blob_field(field));
    }

    let data_type = match field.data_type() {
        DataType::Struct(children) => DataType::Struct(
            children
                .iter()
                .map(|child| canonical_blob_field(child))
                .collect::<Result<Vec<_>>>()?
                .into(),
        ),
        DataType::List(child) => DataType::List(Arc::new(canonical_blob_field(child)?)),
        DataType::LargeList(child) => DataType::LargeList(Arc::new(canonical_blob_field(child)?)),
        _ => return Ok(field.clone()),
    };
    Ok(
        ArrowField::new(field.name(), data_type, field.is_nullable())
            .with_metadata(field.metadata().clone()),
    )
}

fn canonical_blob_array(
    source_field: &ArrowField,
    target_field: &ArrowField,
    array: ArrayRef,
) -> std::result::Result<ArrayRef, ArrowError> {
    if source_field.data_type() == target_field.data_type() {
        return Ok(array);
    }

    if source_field.is_blob_v2() {
        let source = array
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!(
                    "Blob v2 field '{}' has non-struct array type {}",
                    source_field.name(),
                    array.data_type()
                ))
            })?;
        let DataType::Struct(target_children) = target_field.data_type() else {
            return Err(ArrowError::InvalidArgumentError(format!(
                "Canonical Blob v2 field '{}' has non-struct type {}",
                target_field.name(),
                target_field.data_type()
            )));
        };
        if !matches!(source.num_columns(), 2 | 4) || target_children.len() != 4 {
            return Err(ArrowError::InvalidArgumentError(format!(
                "Cannot normalize Blob v2 field '{}' from {} to {} children",
                source_field.name(),
                source.num_columns(),
                target_children.len()
            )));
        }
        let mut columns = source.columns().to_vec();
        if source.num_columns() == 2 {
            columns.push(new_null_array(&DataType::UInt64, source.len()));
            columns.push(new_null_array(&DataType::UInt64, source.len()));
        }
        return Ok(Arc::new(StructArray::try_new(
            target_children.clone(),
            columns,
            source.nulls().cloned(),
        )?));
    }

    match (source_field.data_type(), target_field.data_type()) {
        (DataType::Struct(source_children), DataType::Struct(target_children)) => {
            let source = array
                .as_any()
                .downcast_ref::<StructArray>()
                .ok_or_else(|| {
                    ArrowError::InvalidArgumentError(format!(
                        "Field '{}' has non-struct array type {}",
                        source_field.name(),
                        array.data_type()
                    ))
                })?;
            let columns = source_children
                .iter()
                .zip(target_children.iter())
                .zip(source.columns())
                .map(|((source_child, target_child), column)| {
                    canonical_blob_array(source_child, target_child, column.clone())
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(Arc::new(StructArray::try_new(
                target_children.clone(),
                columns,
                source.nulls().cloned(),
            )?))
        }
        (DataType::List(source_child), DataType::List(target_child)) => {
            let source = array.as_any().downcast_ref::<ListArray>().ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!(
                    "Field '{}' has non-list array type {}",
                    source_field.name(),
                    array.data_type()
                ))
            })?;
            let values = canonical_blob_array(source_child, target_child, source.values().clone())?;
            Ok(Arc::new(ListArray::try_new(
                target_child.clone(),
                source.offsets().clone(),
                values,
                source.nulls().cloned(),
            )?))
        }
        (DataType::LargeList(source_child), DataType::LargeList(target_child)) => {
            let source = array
                .as_any()
                .downcast_ref::<LargeListArray>()
                .ok_or_else(|| {
                    ArrowError::InvalidArgumentError(format!(
                        "Field '{}' has non-large-list array type {}",
                        source_field.name(),
                        array.data_type()
                    ))
                })?;
            let values = canonical_blob_array(source_child, target_child, source.values().clone())?;
            Ok(Arc::new(LargeListArray::try_new(
                target_child.clone(),
                source.offsets().clone(),
                values,
                source.nulls().cloned(),
            )?))
        }
        _ => Err(ArrowError::InvalidArgumentError(format!(
            "Cannot normalize update field '{}' from {} to {}",
            source_field.name(),
            source_field.data_type(),
            target_field.data_type()
        ))),
    }
}

fn canonicalize_blob_reader(
    reader: Box<dyn RecordBatchReader + Send>,
) -> Result<Box<dyn RecordBatchReader + Send>> {
    let source_schema = reader.schema();
    let target_fields = source_schema
        .fields()
        .iter()
        .map(|field| canonical_blob_field(field))
        .collect::<Result<Vec<_>>>()?;
    let target_schema = Arc::new(ArrowSchema::new_with_metadata(
        target_fields,
        source_schema.metadata().clone(),
    ));
    if source_schema.fields() == target_schema.fields() {
        return Ok(reader);
    }

    let output_schema = target_schema.clone();
    let converted = reader.map(move |batch| {
        let batch = batch?;
        let columns = batch
            .schema()
            .fields()
            .iter()
            .zip(output_schema.fields())
            .zip(batch.columns())
            .map(|((source_field, target_field), column)| {
                canonical_blob_array(source_field, target_field, column.clone())
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        RecordBatch::try_new(output_schema.clone(), columns)
    });
    Ok(Box::new(RecordBatchIterator::new(converted, target_schema)))
}

struct BlobUpdateContext {
    dataset: Arc<super::Dataset>,
    has_blob_v2: bool,
    blob_handling: Option<BlobHandling>,
    external_base_resolver: Option<Arc<blob::ExternalBaseResolver>>,
}

impl BlobUpdateContext {
    async fn try_new(
        fragment: &FileFragment,
        read_columns: &[String],
        write_schema: &Schema,
    ) -> Result<Self> {
        let selected_field_ids = read_columns
            .iter()
            .filter_map(|column| fragment.schema().field(column))
            .map(|field| field.id)
            .collect::<Vec<_>>();
        let descriptor_blob_ids = fragment
            .schema()
            .project_by_ids(&selected_field_ids, true)
            .fields_pre_order()
            .filter(|field| field.is_blob_v2())
            .filter_map(|field| u32::try_from(field.id).ok())
            .collect::<HashSet<_>>();
        let has_blob_v2 = !descriptor_blob_ids.is_empty();
        let blob_handling = has_blob_v2.then(|| {
            let materialized_blob_ids = fragment
                .schema()
                .fields_pre_order()
                .filter(|field| field.is_blob())
                .filter_map(|field| u32::try_from(field.id).ok())
                .filter(|field_id| !descriptor_blob_ids.contains(field_id))
                .collect();
            BlobHandling::SomeBlobsBinary(materialized_blob_ids)
        });
        let external_base_resolver = if has_blob_v2 {
            super::write::blob_v2_external_base_resolver(
                Some(fragment.dataset()),
                &WriteParams::default(),
                write_schema,
            )
            .await?
        } else {
            None
        };
        Ok(Self {
            dataset: Arc::new(fragment.dataset().clone()),
            has_blob_v2,
            blob_handling,
            external_base_resolver,
        })
    }

    async fn transform_input(
        &self,
        fragment: &FileFragment,
        batch: &RecordBatch,
    ) -> Result<RecordBatch> {
        if self.has_blob_v2 {
            super::blob::transform_blob_v2_batch(
                &self.dataset,
                fragment.schema(),
                batch.clone(),
                true,
            )
            .await
        } else {
            Ok(batch.clone())
        }
    }

    /// Validates the blob references supplied by the update stream.
    ///
    /// `updated_rows_each_column` narrows `matched_rows` per column when nulls are skipped: a
    /// matched row keeps its stored reference where the incoming cell is null, and that reference
    /// must not be validated as a replacement. `None` means every matched row is updated in every
    /// column.
    async fn validate_updates(
        &self,
        batch: &RecordBatch,
        matched_rows: &[bool],
        updated_rows_each_column: Option<&[Option<Vec<bool>>]>,
    ) -> Result<()> {
        let Some(resolver) = self.external_base_resolver.as_deref() else {
            return Ok(());
        };
        let updated_rows = (0..batch.num_columns())
            .map(|column_i| {
                updated_rows_each_column
                    .and_then(|columns| columns[column_i].as_deref())
                    .unwrap_or(matched_rows)
            })
            .collect::<Vec<_>>();
        blob::validate_updated_external_blob_references(resolver, batch, &updated_rows).await
    }
}

/// Drops update rows whose columns other than `right_on` are all null.
///
/// With `skip_null`, such a row would keep every existing value, so dropping it up front makes
/// the row unmatched (its version metadata is left alone) for every join strategy.
fn drop_all_null_rows(
    reader: Box<dyn RecordBatchReader + Send>,
    right_on: &str,
) -> Result<Box<dyn RecordBatchReader + Send>> {
    let schema = reader.schema();
    let key_index = schema.index_of(right_on)?;
    let batches = reader.map(move |batch| {
        let batch = batch?;
        let mut has_value: Option<BooleanBuffer> = None;
        for (column_i, column) in batch.columns().iter().enumerate() {
            if column_i == key_index {
                continue;
            }
            let Some(nulls) = null_mask(column.as_ref()) else {
                // A column without nulls gives every row a value.
                return Ok(batch);
            };
            has_value = Some(match has_value {
                Some(has_value) => &has_value | nulls.inner(),
                None => nulls.inner().clone(),
            });
        }
        match has_value {
            Some(has_value) if has_value.count_set_bits() < batch.num_rows() => {
                filter_record_batch(&batch, &BooleanArray::new(has_value, None))
            }
            _ => Ok(batch),
        }
    });
    Ok(Box::new(RecordBatchIterator::new(batches, schema)))
}

async fn prepare_rhs(
    reader: Box<dyn RecordBatchReader + Send>,
    right_on: &str,
    options: &UpdateColumnsOptions,
) -> Result<PreparedRhs> {
    let schema = reader.schema();
    let key_index = schema.index_of(right_on)?;
    let resolved_pool_size = options.execution_options.mem_pool_size();
    let hash_byte_budget = options.max_hash_bytes;

    let mut unread = reader_to_stream(reader);
    let mut prefetched = Vec::new();
    let mut all_buffers = MemoryAccumulator::default();
    let mut key_buffers = MemoryAccumulator::default();
    let mut row_count = 0usize;

    while let Some(batch) = unread.next().await {
        let batch = batch?;
        if batch.num_rows() == 0 {
            continue;
        }
        all_buffers.record_batch(&batch);
        key_buffers.record_array(batch.column(key_index).as_ref());
        let next_row_count = row_count.checked_add(batch.num_rows());
        let estimated_bytes = next_row_count.and_then(|rows| {
            key_buffers
                .total()
                .checked_mul(2)
                .and_then(|key_bytes| all_buffers.total().checked_add(key_bytes))
                .and_then(|buffer_bytes| {
                    rows.checked_mul(64)
                        .and_then(|row_bytes| buffer_bytes.checked_add(row_bytes))
                })
        });
        prefetched.push(batch);

        let is_within_limits = match options.strategy {
            UpdateJoinStrategy::Auto => next_row_count
                .zip(estimated_bytes)
                .map(|(rows, bytes)| rows <= options.max_hash_rows && bytes <= hash_byte_budget)
                .unwrap_or(false),
            UpdateJoinStrategy::Hash => true,
            UpdateJoinStrategy::SortMerge => false,
        };
        row_count = next_row_count.unwrap_or(usize::MAX);

        if !is_within_limits {
            tracing::debug!(
                strategy = "external",
                estimated_bytes = estimated_bytes.unwrap_or(u64::MAX as usize),
                rows = row_count,
                hash_byte_budget,
                resolved_pool_size,
                "selected update-columns join strategy"
            );
            let replay =
                stream::iter(prefetched.into_iter().map(Ok::<_, DataFusionError>)).chain(unread);
            return Ok(PreparedRhs::External(
                Box::pin(RecordBatchStreamAdapter::new(schema, replay)),
                RhsPreparationStats {
                    rows_at_selection: row_count,
                    estimated_bytes_at_selection: estimated_bytes.unwrap_or(usize::MAX),
                },
            ));
        }
    }

    if row_count == 0 {
        tracing::debug!(strategy = "empty", "selected update-columns join strategy");
        return Ok(PreparedRhs::Empty(RhsPreparationStats {
            rows_at_selection: 0,
            estimated_bytes_at_selection: 0,
        }));
    }

    let estimated_bytes = key_buffers
        .total()
        .checked_mul(2)
        .and_then(|key_bytes| all_buffers.total().checked_add(key_bytes))
        .and_then(|buffer_bytes| {
            row_count
                .checked_mul(64)
                .and_then(|row_bytes| buffer_bytes.checked_add(row_bytes))
        })
        .unwrap_or(usize::MAX);
    tracing::debug!(
        strategy = "hash",
        estimated_bytes,
        rows = row_count,
        hash_byte_budget,
        resolved_pool_size,
        "selected update-columns join strategy"
    );
    Ok(PreparedRhs::InMemory(
        prefetched,
        RhsPreparationStats {
            rows_at_selection: row_count,
            estimated_bytes_at_selection: estimated_bytes,
        },
    ))
}

pub(super) async fn update_columns(
    fragment: &mut FileFragment,
    right_reader: Box<dyn RecordBatchReader + Send>,
    left_on: &str,
    right_on: &str,
    options: UpdateJoinOptions,
) -> Result<FragmentUpdateColumnsResult> {
    options.validate()?;
    update_columns_with_options(fragment, right_reader, left_on, right_on, options.into()).await
}

pub(super) async fn update_columns_with_options(
    fragment: &mut FileFragment,
    right_reader: Box<dyn RecordBatchReader + Send>,
    left_on: &str,
    right_on: &str,
    options: UpdateColumnsOptions,
) -> Result<FragmentUpdateColumnsResult> {
    options.validate()?;
    // Join keys are column names, matched literally like `right_on` below.
    let left_exists = fragment.schema().fields.iter().any(|f| f.name == left_on);
    if !left_exists && left_on != ROW_ID && left_on != ROW_ADDR {
        return Err(Error::invalid_input(format!(
            "Column {} does not exist in the left side fragment",
            left_on
        )));
    }

    let original_right_schema = right_reader.schema();
    if original_right_schema.field_with_name(right_on).is_err() {
        return Err(Error::invalid_input(format!(
            "Column {} does not exist in the right side fragment",
            right_on
        )));
    }
    let requested_write_schema = original_right_schema.as_ref().without_column(right_on);
    if requested_write_schema.fields().is_empty() {
        return Err(Error::invalid_input(format!(
            "The right side has no columns besides the join key '{right_on}', so there is nothing to update"
        )));
    }
    for field in requested_write_schema.fields() {
        if field.name() == ROW_ID || field.name() == ROW_ADDR {
            return Err(Error::invalid_input(format!(
                "Column {} is a reserved metadata column and cannot be updated",
                field.name()
            )));
        }
        if !fragment
            .schema()
            .fields
            .iter()
            .any(|f| f.name == *field.name())
        {
            return Err(Error::invalid_input(format!(
                "Column {} in right side fragment does not exist in left side fragment",
                field.name()
            )));
        }
    }
    let write_schema = fragment.schema().project_by_schema(
        &requested_write_schema,
        OnMissing::Error,
        OnTypeMismatch::Error,
    )?;

    // Match the physical representation returned by fragment scans (for example,
    // JSONB and offset-based string/binary arrays).
    let right_reader = SchemaAdapter::new(original_right_schema).to_physical_reader(right_reader);
    let right_reader = canonicalize_blob_reader(right_reader)?;
    let right_schema = right_reader.schema();
    validate_key_types(fragment, left_on, &right_schema, right_on)?;
    let right_reader = if options.skip_null {
        drop_all_null_rows(right_reader, right_on)?
    } else {
        right_reader
    };

    match prepare_rhs(right_reader, right_on, &options).await? {
        PreparedRhs::Empty(stats) => {
            report_strategy_selection(
                options.execution_options.execution_stats_callback.as_ref(),
                "empty",
                stats,
            );
            Ok(FragmentUpdateColumnsResult {
                fragment: fragment.metadata().clone(),
                fields_modified: Vec::new(),
                matched_offsets: RoaringBitmap::new(),
            })
        }
        PreparedRhs::InMemory(batches, stats) => {
            let result = run_hash_update(
                fragment,
                batches,
                right_schema,
                left_on,
                right_on,
                write_schema,
                options.skip_null,
            )
            .await;
            if result.is_ok() {
                report_strategy_selection(
                    options.execution_options.execution_stats_callback.as_ref(),
                    "hash",
                    stats,
                );
            }
            result
        }
        PreparedRhs::External(stream, stats) => {
            if !options.execution_options.use_spilling() {
                return Err(Error::not_supported(
                    "A large fragment update requires DataFusion spill support, but spilling is disabled"
                        .to_string(),
                ));
            }
            #[cfg(test)]
            let session_context = options.session_context;
            #[cfg(not(test))]
            let session_context = None;
            run_external_update(
                fragment,
                stream,
                left_on,
                right_on,
                write_schema,
                ExternalUpdateOptions {
                    execution_options: options.execution_options,
                    execution_batch_size: options.execution_batch_size,
                    sort_spill_reservation_bytes: options.sort_spill_reservation_bytes,
                    skip_null: options.skip_null,
                    session_context,
                    preparation_stats: stats,
                },
            )
            .await
        }
    }
}

fn validate_key_types(
    fragment: &FileFragment,
    left_on: &str,
    right_schema: &ArrowSchema,
    right_on: &str,
) -> Result<()> {
    let left_type = match left_on {
        ROW_ID | ROW_ADDR => DataType::UInt64,
        _ => fragment
            .schema()
            .fields
            .iter()
            .find(|f| f.name == left_on)
            .ok_or_else(|| Error::invalid_input(format!("Column {} does not exist", left_on)))?
            .data_type(),
    };
    let right_type = right_schema.field_with_name(right_on)?.data_type();
    if &left_type != right_type {
        return Err(Error::invalid_input(format!(
            "Join key type mismatch: left key '{}' has type {}, but right key '{}' has type {}",
            left_on, left_type, right_on, right_type
        )));
    }
    Ok(())
}

async fn run_hash_update(
    fragment: &FileFragment,
    batches: Vec<RecordBatch>,
    right_schema: SchemaRef,
    left_on: &str,
    right_on: &str,
    write_schema: Schema,
    skip_null: bool,
) -> Result<FragmentUpdateColumnsResult> {
    let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
        batches.into_iter().map(Ok),
        right_schema,
    ));
    let joiner = Arc::new(
        HashJoiner::try_new_allow_duplicates(reader, right_on)
            .await?
            .with_skip_null(skip_null),
    );

    // The updater takes field paths, so quote names that contain a backtick.
    let mut read_columns = write_schema
        .fields
        .iter()
        .map(|field| format_field_path_minimal(&[&field.name]))
        .collect::<Vec<_>>();
    let left_path = format_field_path_minimal(&[left_on]);
    if !read_columns.contains(&left_path) {
        read_columns.push(left_path);
    }
    if !read_columns.iter().any(|name| name == ROW_ADDR) {
        read_columns.push(ROW_ADDR.to_string());
    }
    let blob_context = BlobUpdateContext::try_new(fragment, &read_columns, &write_schema).await?;
    let mut updater = fragment
        .updater(
            Some(&read_columns),
            Some((write_schema.clone(), fragment.schema().clone())),
            None,
            blob_context.blob_handling.clone(),
        )
        .await?;
    if blob_context.has_blob_v2 {
        updater.allow_external_blob_outside_bases();
    }
    let fragment_id = fragment_id(fragment)?;
    let mut matched_offsets = RoaringBitmap::new();

    while let Some(batch) = updater.next().await? {
        let batch = blob_context.transform_input(fragment, batch).await?;
        let index_column = batch
            .column_by_name(left_on)
            .ok_or_else(|| Error::internal(format!("Updater did not return join key '{left_on}'")))?
            .clone();
        let matched_rows = joiner.matched_join_rows(index_column.clone())?;
        if let Some(addresses) = batch
            .column_by_name(ROW_ADDR)
            .and_then(|array| array.as_any().downcast_ref::<UInt64Array>())
        {
            for (row_index, is_matched) in matched_rows.iter().copied().enumerate() {
                if !is_matched || addresses.is_null(row_index) {
                    continue;
                }
                let address = RowAddress::from(addresses.value(row_index));
                if address.fragment_id() == fragment_id {
                    matched_offsets.insert(address.row_offset());
                }
            }
        }
        let (updated_batch, updated_rows_each_column) = joiner
            .collect_with_fallback(&batch, index_column, fragment.dataset())
            .await?;
        blob_context
            .validate_updates(
                &updated_batch,
                &matched_rows,
                updated_rows_each_column.as_deref(),
            )
            .await?;
        updater.update(updated_batch).await?;
    }

    let updated_fragment = updater.finish().await?;
    finalize_update(updated_fragment, matched_offsets, &write_schema)
}

async fn run_external_update(
    fragment: &FileFragment,
    right_stream: SendableRecordBatchStream,
    left_on: &str,
    right_on: &str,
    write_schema: Schema,
    options: ExternalUpdateOptions,
) -> Result<FragmentUpdateColumnsResult> {
    let ExternalUpdateOptions {
        mut execution_options,
        execution_batch_size,
        sort_spill_reservation_bytes,
        skip_null,
        session_context,
        preparation_stats,
    } = options;
    execution_options.batch_size = Some(execution_batch_size);
    execution_options.target_partition = Some(EXTERNAL_UPDATE_PARTITIONS);
    let pool_size = usize::try_from(execution_options.mem_pool_size()).unwrap_or(usize::MAX);
    let sort_spill_reservation_bytes = sort_spill_reservation_bytes
        .unwrap_or_else(|| MAX_SORT_MERGE_RESERVATION.min(pool_size / 8).max(1));
    if sort_spill_reservation_bytes >= pool_size {
        return Err(Error::invalid_input(format!(
            "UpdateColumnsOptions.sort_spill_reservation_bytes must be smaller than the external \
             memory pool: reservation={sort_spill_reservation_bytes}, pool_size={pool_size}"
        )));
    }
    let input_batch_cap = external_input_batch_cap(pool_size);
    let materialization_memory_limit = pool_size / MATERIALIZATION_POOL_FRACTION;

    let session = session_context.unwrap_or_else(|| new_session_context(&execution_options));
    let mut state = session.state();
    state
        .config_mut()
        .options_mut()
        .execution
        .sort_spill_reservation_bytes = sort_spill_reservation_bytes;
    state.config_mut().options_mut().execution.batch_size =
        ConfigNonZeroUsize::try_new(execution_batch_size).map_err(|_| {
            Error::invalid_input(format!(
                "UpdateColumnsOptions.execution_batch_size must be greater than zero, got {execution_batch_size}"
            ))
        })?;
    let task_context = state.task_ctx();

    let right_schema = right_stream.schema();
    let rhs_row_id_name = unique_column_name(&right_schema, RHS_ROW_ID_BASE);
    let numbered_right = enumerate_stream(right_stream, rhs_row_id_name.clone());
    let capped_numbered_right = Arc::new(HardCapBatchSizeExec::new(
        Arc::new(OneShotExec::new(numbered_right)),
        input_batch_cap,
    )) as Arc<dyn ExecutionPlan>;
    let numbered_right_stream = capped_numbered_right.execute(0, task_context.clone())?;
    let numbered_right_schema = capped_numbered_right.schema();
    let right_key_index = numbered_right_schema.index_of(right_on)?;
    let right_row_id_index = numbered_right_schema.index_of(&rhs_row_id_name)?;
    let (right_payloads, rhs_payload_materialization_metrics) = materialize_replayable_stream(
        numbered_right_stream,
        task_context.runtime_env(),
        materialization_memory_limit,
        "materializing update RHS payloads",
    )
    .await?;
    let narrow_right = project_stream(
        right_payloads.read()?,
        vec![right_key_index, right_row_id_index],
    )?;
    let narrow_right_schema = narrow_right.schema();

    let mut scanner = fragment.scan();
    // Keep the literal key as the output name; `project` would read a name
    // such as `` `c` `` as the path `c`.
    let mut left_projection = vec![(left_on.to_string(), format_field_path_minimal(&[left_on]))];
    if left_on != ROW_ADDR {
        left_projection.push((ROW_ADDR.to_string(), ROW_ADDR.to_string()));
    }
    scanner
        .project_with_transform(&left_projection)?
        .batch_size(execution_batch_size)
        .batch_size_bytes(u64::try_from(input_batch_cap).unwrap_or(u64::MAX));
    let left_stream = scanner.try_into_dfstream(execution_options.clone()).await?;

    let left_source = Arc::new(OneShotExec::new(left_stream)) as Arc<dyn ExecutionPlan>;
    let right_source = Arc::new(OneShotExec::new(narrow_right)) as Arc<dyn ExecutionPlan>;
    let sorted_left = sort_by_column(left_source, left_on, input_batch_cap)?;
    let sorted_right = sort_by_column(right_source, right_on, input_batch_cap)?;

    let sorted_right_stream = sorted_right.execute(0, task_context.clone())?;
    let deduplicated_right = deduplicate_sorted_stream(sorted_right_stream, right_on)?;
    let (deduplicated_right, right_materialization_metrics) = materialize_stream(
        deduplicated_right,
        task_context.runtime_env(),
        materialization_memory_limit,
        "materializing sorted update RHS",
    )
    .await?;
    let deduplicated_right = Arc::new(OneShotExec::new(deduplicated_right));

    let left_key_index = sorted_left.schema().index_of(left_on)?;
    let right_key_index = narrow_right_schema.index_of(right_on)?;
    let join = Arc::new(SortMergeJoinExec::try_new(
        sorted_left.clone(),
        deduplicated_right,
        vec![(
            Arc::new(Column::new(left_on, left_key_index)) as Arc<dyn PhysicalExpr>,
            Arc::new(Column::new(right_on, right_key_index)) as Arc<dyn PhysicalExpr>,
        )],
        None,
        JoinType::Inner,
        vec![SortOptions {
            descending: false,
            nulls_first: true,
        }],
        NullEquality::NullEqualsNull,
    )?);

    let left_column_count = sorted_left.schema().fields().len();
    let left_address_index = sorted_left.schema().index_of(ROW_ADDR)?;
    let right_row_id_index = narrow_right_schema.index_of(&rhs_row_id_name)?;
    let patch_mapping_projection = vec![
        (
            Arc::new(Column::new(ROW_ADDR, left_address_index)) as Arc<dyn PhysicalExpr>,
            ROW_ADDR.to_string(),
        ),
        (
            Arc::new(Column::new(
                &rhs_row_id_name,
                left_column_count + right_row_id_index,
            )) as Arc<dyn PhysicalExpr>,
            rhs_row_id_name.clone(),
        ),
    ];
    let projected_patch_mappings =
        Arc::new(ProjectionExec::try_new(patch_mapping_projection, join)?)
            as Arc<dyn ExecutionPlan>;
    let capped_patch_mappings = Arc::new(HardCapBatchSizeExec::new(
        projected_patch_mappings,
        input_batch_cap,
    )) as Arc<dyn ExecutionPlan>;
    let unsorted_patch_mappings = capped_patch_mappings.execute(0, task_context.clone())?;
    let (unsorted_patch_mappings, patch_materialization_metrics) = materialize_stream(
        unsorted_patch_mappings,
        task_context.runtime_env(),
        materialization_memory_limit,
        "materializing unsorted update patch mappings",
    )
    .await?;
    let unsorted_patch_mappings =
        Arc::new(OneShotExec::new(unsorted_patch_mappings)) as Arc<dyn ExecutionPlan>;
    // Payload materialization retains every source batch referenced by one mapping batch.
    // Keep the mapping batches capped so a large in-memory sort output cannot retain a wide
    // fraction of the RHS while it is interleaved.
    let sorted_patch_mappings =
        sort_by_column(unsorted_patch_mappings, &rhs_row_id_name, input_batch_cap)?;
    let sorted_patch_mapping_stream = sorted_patch_mappings.execute(0, task_context.clone())?;
    let (sorted_patch_mapping_stream, patch_mapping_materialization_metrics) = materialize_stream(
        sorted_patch_mapping_stream,
        task_context.runtime_env(),
        materialization_memory_limit,
        "materializing RHS-row-ordered update patch mappings",
    )
    .await?;

    let payload_indices = write_schema
        .fields
        .iter()
        .map(|field| right_schema.index_of(&field.name))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let payload_schema = Arc::new(right_schema.project(&payload_indices)?);
    let patches = materialize_payloads(
        sorted_patch_mapping_stream,
        right_payloads.read()?,
        &rhs_row_id_name,
        payload_schema,
        materialization_memory_limit,
    )?;
    let unsorted_patches = Arc::new(OneShotExec::new(patches)) as Arc<dyn ExecutionPlan>;
    let sorted_patches = sort_by_column(unsorted_patches, ROW_ADDR, input_batch_cap)?;
    let patch_stream = sorted_patches.execute(0, task_context)?;

    let fragment_id = fragment_id(fragment)?;
    let mut patch_cursor = SortedPatchCursor::try_new(patch_stream, fragment_id, skip_null).await?;
    let mut update_projection = write_schema
        .fields
        .iter()
        .map(|field| format_field_path_minimal(&[&field.name]))
        .collect::<Vec<_>>();
    if !update_projection.iter().any(|name| name == ROW_ADDR) {
        update_projection.push(ROW_ADDR.to_string());
    }
    let blob_context =
        BlobUpdateContext::try_new(fragment, &update_projection, &write_schema).await?;
    let mut updater = fragment
        .updater(
            Some(&update_projection),
            Some((write_schema.clone(), fragment.schema().clone())),
            Some(u32::try_from(execution_batch_size).map_err(|_| {
                Error::invalid_input(format!(
                    "UpdateColumnsOptions.execution_batch_size exceeds u32: {execution_batch_size}"
                ))
            })?),
            blob_context.blob_handling.clone(),
        )
        .await?;
    if blob_context.has_blob_v2 {
        updater.allow_external_blob_outside_bases();
    }
    let mut matched_offsets = RoaringBitmap::new();

    while let Some(batch) = updater.next().await? {
        let batch = blob_context.transform_input(fragment, batch).await?;
        let (updated_batch, matched_rows, updated_rows_each_column) = patch_cursor
            .merge_batch(&batch, &mut matched_offsets)
            .await?;
        for (field, column) in updated_batch
            .schema()
            .fields()
            .iter()
            .zip(updated_batch.columns())
        {
            HashJoiner::check_lance_support_null(field.name(), column, fragment.dataset())?;
        }
        blob_context
            .validate_updates(
                &updated_batch,
                &matched_rows,
                updated_rows_each_column.as_deref(),
            )
            .await?;
        updater.update(updated_batch).await?;
    }
    patch_cursor.ensure_exhausted()?;

    if let Some(callback) = execution_options.execution_stats_callback.as_ref() {
        let mut counts = ExecutionSummaryCounts::default();
        record_strategy_selection(&mut counts, "sort_merge", preparation_stats);
        collect_execution_metrics(capped_numbered_right.as_ref(), &mut counts);
        collect_metric_set(
            &rhs_payload_materialization_metrics,
            &mut counts,
            "rhs_payload_materialization",
        );
        collect_execution_metrics(sorted_right.as_ref(), &mut counts);
        collect_spill_metrics(sorted_right.as_ref(), &mut counts, "rhs_sort");
        collect_metric_set(
            &right_materialization_metrics,
            &mut counts,
            "rhs_materialization",
        );
        collect_execution_metrics(capped_patch_mappings.as_ref(), &mut counts);
        collect_spill_metrics(capped_patch_mappings.as_ref(), &mut counts, "join_pipeline");
        collect_metric_set(
            &patch_materialization_metrics,
            &mut counts,
            "patch_materialization",
        );
        collect_execution_metrics(sorted_patch_mappings.as_ref(), &mut counts);
        collect_spill_metrics(
            sorted_patch_mappings.as_ref(),
            &mut counts,
            "patch_mapping_sort",
        );
        collect_metric_set(
            &patch_mapping_materialization_metrics,
            &mut counts,
            "patch_mapping_materialization",
        );
        collect_execution_metrics(sorted_patches.as_ref(), &mut counts);
        collect_spill_metrics(sorted_patches.as_ref(), &mut counts, "patch_sort");
        callback(&counts);
    }

    let updated_fragment = updater.finish().await?;
    finalize_update(updated_fragment, matched_offsets, &write_schema)
}

fn external_input_batch_cap(pool_size: usize) -> usize {
    MAX_INPUT_BATCH_BYTES
        .min(pool_size / INPUT_BATCH_POOL_FRACTION)
        .max(1)
}

fn report_strategy_selection(
    callback: Option<&ExecutionStatsCallback>,
    strategy: &str,
    stats: RhsPreparationStats,
) {
    if let Some(callback) = callback {
        let mut counts = ExecutionSummaryCounts::default();
        record_strategy_selection(&mut counts, strategy, stats);
        callback(&counts);
    }
}

fn record_strategy_selection(
    counts: &mut ExecutionSummaryCounts,
    strategy: &str,
    stats: RhsPreparationStats,
) {
    counts
        .all_counts
        .insert(format!("update_join_strategy_{strategy}"), 1);
    counts.all_counts.insert(
        "update_join_rhs_rows_at_selection".to_string(),
        stats.rows_at_selection,
    );
    counts.all_counts.insert(
        "update_join_rhs_estimated_bytes_at_selection".to_string(),
        stats.estimated_bytes_at_selection,
    );
}

fn sort_by_column(
    input: Arc<dyn ExecutionPlan>,
    column_name: &str,
    input_batch_cap: usize,
) -> Result<Arc<dyn ExecutionPlan>> {
    let capped = Arc::new(HardCapBatchSizeExec::new(input, input_batch_cap));
    sort_by_column_without_cap(capped, column_name)
}

fn sort_by_column_without_cap(
    input: Arc<dyn ExecutionPlan>,
    column_name: &str,
) -> Result<Arc<dyn ExecutionPlan>> {
    let column_index = input.schema().index_of(column_name)?;
    let sort_expression = PhysicalSortExpr {
        expr: Arc::new(Column::new(column_name, column_index)),
        options: SortOptions {
            descending: false,
            nulls_first: true,
        },
    };
    Ok(Arc::new(SortExec::new([sort_expression].into(), input)))
}

fn collect_spill_metrics(
    plan: &dyn ExecutionPlan,
    counts: &mut ExecutionSummaryCounts,
    stage: &str,
) {
    if let Some(metrics) = plan.metrics() {
        for metric in metrics.iter() {
            let (name, value) = match metric.value() {
                MetricValue::SpillCount(value) => ("spill_count", value.value()),
                MetricValue::SpilledBytes(value) => ("spilled_bytes", value.value()),
                MetricValue::SpilledRows(value) => ("spilled_rows", value.value()),
                _ => continue,
            };
            record_spill_metric(counts, stage, name, value);
        }
    }
    for child in plan.children() {
        collect_spill_metrics(child.as_ref(), counts, stage);
    }
}

fn collect_metric_set(
    metrics: &ExecutionPlanMetricsSet,
    counts: &mut ExecutionSummaryCounts,
    stage: &str,
) {
    for metric in metrics.clone_inner().iter() {
        let (name, value) = match metric.value() {
            MetricValue::SpillCount(value) => ("spill_count", value.value()),
            MetricValue::SpilledBytes(value) => ("spilled_bytes", value.value()),
            MetricValue::SpilledRows(value) => ("spilled_rows", value.value()),
            _ => continue,
        };
        record_spill_metric(counts, stage, name, value);
    }
}

fn record_spill_metric(counts: &mut ExecutionSummaryCounts, stage: &str, name: &str, value: usize) {
    *counts.all_counts.entry(name.to_string()).or_default() += value;
    *counts
        .all_counts
        .entry(format!("update_join_{stage}_{name}"))
        .or_default() += value;
}

struct DedupState {
    input: SendableRecordBatchStream,
    converter: RowConverter,
    key_index: usize,
    previous_key: Option<OwnedRow>,
}

fn deduplicate_sorted_stream(
    input: SendableRecordBatchStream,
    key_name: &str,
) -> Result<SendableRecordBatchStream> {
    let schema = input.schema();
    let key_index = schema.index_of(key_name)?;
    let converter = RowConverter::new(vec![SortField::new(
        schema.field(key_index).data_type().clone(),
    )])?;
    let state = DedupState {
        input,
        converter,
        key_index,
        previous_key: None,
    };
    let output = stream::try_unfold(state, |mut state| async move {
        loop {
            let Some(batch) = state.input.next().await else {
                return Ok(None);
            };
            let batch = batch?;
            let keys = state
                .converter
                .convert_columns(&[batch.column(state.key_index).clone()])?;
            let mut keep = Vec::with_capacity(batch.num_rows());
            for (row_index, key) in keys.iter().enumerate() {
                let owned_key = key.owned();
                if state.previous_key.as_ref() != Some(&owned_key) {
                    keep.push(u32::try_from(row_index).map_err(|_| {
                        DataFusionError::External(Box::new(Error::invalid_input(format!(
                            "RHS update batch row index {row_index} does not fit in UInt32"
                        ))))
                    })?);
                    state.previous_key = Some(owned_key);
                }
            }
            if keep.is_empty() {
                continue;
            }
            let batch = arrow_select::take::take_record_batch(&batch, &UInt32Array::from(keep))?;
            return Ok(Some((batch, state)));
        }
    });
    Ok(Box::pin(RecordBatchStreamAdapter::new(schema, output)))
}

struct SortedPatchCursor {
    input: SendableRecordBatchStream,
    payload_schema: SchemaRef,
    fragment_id: u32,
    /// Keep the original value wherever a matched patch value is null.
    skip_null: bool,
    current_batch: Option<RecordBatch>,
    current_position: usize,
    current_batch_id: u64,
    last_patch_address: Option<u64>,
    last_original_address: Option<u64>,
}

impl SortedPatchCursor {
    async fn try_new(
        input: SendableRecordBatchStream,
        fragment_id: u32,
        skip_null: bool,
    ) -> Result<Self> {
        let input_schema = input.schema();
        let address_index = input_schema.index_of(ROW_ADDR)?;
        if address_index != 0 {
            return Err(Error::internal(format!(
                "Sorted patch address column must be at position 0, got {address_index}"
            )));
        }
        let payload_fields: Vec<FieldRef> = input_schema.fields().iter().skip(1).cloned().collect();
        let payload_schema = Arc::new(ArrowSchema::new_with_metadata(
            payload_fields,
            input_schema.metadata().clone(),
        ));
        let mut cursor = Self {
            input,
            payload_schema,
            fragment_id,
            skip_null,
            current_batch: None,
            current_position: 0,
            current_batch_id: 0,
            last_patch_address: None,
            last_original_address: None,
        };
        cursor.load_next_batch().await?;
        Ok(cursor)
    }

    async fn load_next_batch(&mut self) -> Result<()> {
        loop {
            let Some(batch) = self.input.next().await else {
                self.current_batch = None;
                self.current_position = 0;
                return Ok(());
            };
            let batch = batch?;
            if batch.num_rows() == 0 {
                continue;
            }
            let addresses = batch
                .column_by_name(ROW_ADDR)
                .and_then(|array| array.as_any().downcast_ref::<UInt64Array>())
                .ok_or_else(|| {
                    Error::internal(format!(
                        "Sorted patch column '{ROW_ADDR}' must be a UInt64 array"
                    ))
                })?;
            for row_index in 0..addresses.len() {
                if addresses.is_null(row_index) {
                    return Err(Error::internal(format!(
                        "Sorted patch address is null at row {row_index}"
                    )));
                }
                let value = addresses.value(row_index);
                let address = RowAddress::from(value);
                if address.fragment_id() != self.fragment_id {
                    return Err(Error::internal(format!(
                        "Sorted patch address {address} belongs to fragment {}, expected fragment {}",
                        address.fragment_id(),
                        self.fragment_id
                    )));
                }
                if let Some(previous) = self.last_patch_address {
                    if value == previous {
                        return Err(Error::internal(format!(
                            "Sorted patch stream contains duplicate address {address}"
                        )));
                    }
                    if value < previous {
                        return Err(Error::internal(format!(
                            "Sorted patch addresses are out of order: {value} follows {previous}"
                        )));
                    }
                }
                self.last_patch_address = Some(value);
            }
            self.current_batch_id = self.current_batch_id.checked_add(1).ok_or_else(|| {
                Error::internal("Sorted patch batch identifier overflowed".to_string())
            })?;
            self.current_batch = Some(batch);
            self.current_position = 0;
            return Ok(());
        }
    }

    async fn merge_batch(
        &mut self,
        original: &RecordBatch,
        matched_offsets: &mut RoaringBitmap,
    ) -> Result<(RecordBatch, Vec<bool>, Option<Vec<Option<Vec<bool>>>>)> {
        let original_addresses = original
            .column_by_name(ROW_ADDR)
            .and_then(|array| array.as_any().downcast_ref::<UInt64Array>())
            .ok_or_else(|| {
                Error::internal(format!(
                    "Updater column '{ROW_ADDR}' must be a UInt64 array"
                ))
            })?;
        let original_columns = self
            .payload_schema
            .fields()
            .iter()
            .map(|field| {
                original
                    .column_by_name(field.name())
                    .cloned()
                    .ok_or_else(|| {
                        Error::internal(format!(
                            "Updater did not return update column '{}'",
                            field.name()
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let original_payload = RecordBatch::try_new(self.payload_schema.clone(), original_columns)?;
        let mut source_batches = vec![original_payload];
        let mut indices = Vec::with_capacity(original.num_rows());
        let mut matched_rows = Vec::with_capacity(original.num_rows());
        let mut local_patch_source = None;

        for row_index in 0..original.num_rows() {
            if original_addresses.is_null(row_index) {
                return Err(Error::internal(format!(
                    "Updater address is null at row {row_index}"
                )));
            }
            let original_value = original_addresses.value(row_index);
            let original_address = RowAddress::from(original_value);
            if original_address.fragment_id() != self.fragment_id {
                return Err(Error::internal(format!(
                    "Updater address {original_address} belongs to fragment {}, expected fragment {}",
                    original_address.fragment_id(),
                    self.fragment_id
                )));
            }
            if let Some(previous) = self.last_original_address
                && original_value <= previous
            {
                return Err(Error::internal(format!(
                    "Updater addresses must be strictly increasing: {original_value} follows {previous}"
                )));
            }
            self.last_original_address = Some(original_value);

            let Some(patch_batch) = self.current_batch.as_ref() else {
                indices.push((0, row_index));
                matched_rows.push(false);
                continue;
            };
            let patch_addresses = patch_batch
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| {
                    Error::internal(format!(
                        "Sorted patch column '{ROW_ADDR}' must be a UInt64 array"
                    ))
                })?;
            let patch_value = patch_addresses.value(self.current_position);
            if patch_value < original_value {
                return Err(Error::internal(format!(
                    "Sorted patch address {} precedes the current live fragment row {}",
                    RowAddress::from(patch_value),
                    original_address
                )));
            }
            if patch_value > original_value {
                indices.push((0, row_index));
                matched_rows.push(false);
                continue;
            }

            let source_index = match local_patch_source {
                Some((batch_id, source_index)) if batch_id == self.current_batch_id => source_index,
                _ => {
                    let payload_indices = (1..patch_batch.num_columns()).collect::<Vec<_>>();
                    let payload = patch_batch.project(&payload_indices)?;
                    source_batches.push(payload);
                    let source_index = source_batches.len() - 1;
                    local_patch_source = Some((self.current_batch_id, source_index));
                    source_index
                }
            };
            indices.push((source_index, self.current_position));
            matched_rows.push(true);
            matched_offsets.insert(original_address.row_offset());
            self.current_position += 1;
            if self.current_position == patch_batch.num_rows() {
                self.load_next_batch().await?;
                local_patch_source = None;
            }
        }

        let (merged, updated_rows_each_column) = if self.skip_null {
            let (merged, updated_rows_each_column) =
                interleave_skipping_nulls(&source_batches, &indices)?;
            (merged, Some(updated_rows_each_column))
        } else {
            (interleave_batches(&source_batches, &indices)?, None)
        };
        Ok((merged, matched_rows, updated_rows_each_column))
    }

    fn ensure_exhausted(&self) -> Result<()> {
        if let Some(batch) = self.current_batch.as_ref() {
            let addresses = batch
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| {
                    Error::internal(format!(
                        "Sorted patch column '{ROW_ADDR}' must be a UInt64 array"
                    ))
                })?;
            let address = RowAddress::from(addresses.value(self.current_position));
            return Err(Error::internal(format!(
                "Sorted patch stream still contains address {address} after the updater was exhausted"
            )));
        }
        Ok(())
    }
}

fn fragment_id(fragment: &FileFragment) -> Result<u32> {
    u32::try_from(fragment.metadata().id).map_err(|_| {
        Error::invalid_input(format!(
            "Fragment id {} does not fit RowAddress fragment id",
            fragment.metadata().id
        ))
    })
}

fn finalize_update(
    mut updated_fragment: Fragment,
    matched_offsets: RoaringBitmap,
    write_schema: &Schema,
) -> Result<FragmentUpdateColumnsResult> {
    let updated_fields = updated_fragment
        .files
        .last()
        .ok_or_else(|| Error::internal("Updated fragment has no data files".to_string()))?
        .fields
        .clone();
    for data_file in updated_fragment.files.iter_mut().rev().skip(1) {
        data_file.fields = data_file
            .fields
            .iter()
            .map(|field| {
                if updated_fields.contains(field) {
                    -2
                } else {
                    *field
                }
            })
            .collect::<Vec<_>>()
            .into();
    }
    updated_fragment
        .files
        .retain(|data_file| data_file.fields.iter().any(|field| *field != -2));
    // An index can target a logical parent (such as a geometry or list) that is
    // absent from the physical file's field IDs. Report the full write schema so
    // commit conflict resolution invalidates those indices too.
    let fields_modified = write_schema
        .fields_pre_order()
        .filter_map(|field| u32::try_from(field.id).ok())
        .collect();
    Ok(FragmentUpdateColumnsResult {
        fragment: updated_fragment,
        fields_modified,
        matched_offsets,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io;
    use std::sync::Mutex;

    use arrow_array::cast::AsArray;
    use arrow_array::types::{Int32Type, UInt64Type};
    use arrow_array::{
        ArrayRef, Int32Array, Int64Array, LargeBinaryArray, ListArray, StringArray, record_batch,
    };
    use arrow_schema::{ArrowError, Field, Fields};
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use futures::TryStreamExt;
    use lance_arrow::ARROW_EXT_NAME_KEY;
    use lance_arrow::json::ARROW_JSON_EXT_NAME;
    use lance_core::ROW_LAST_UPDATED_AT_VERSION;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_file::version::LanceFileVersion;
    use lance_table::format::RowIdMeta;
    use lance_table::rowids::{RowIdSequence, write_row_ids};
    use rstest::rstest;

    use super::*;
    use crate::{BlobArrayBuilder, Dataset, blob_field, dataset::WriteParams};

    fn reader(
        schema: SchemaRef,
        batches: Vec<std::result::Result<RecordBatch, ArrowError>>,
    ) -> Box<dyn RecordBatchReader + Send> {
        Box::new(RecordBatchIterator::new(batches, schema))
    }

    fn stream_from_batches(
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
    ) -> SendableRecordBatchStream {
        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(batches.into_iter().map(Ok)),
        ))
    }

    fn options(max_hash_rows: usize, max_hash_bytes: usize) -> UpdateColumnsOptions {
        UpdateColumnsOptions {
            max_hash_rows,
            max_hash_bytes,
            ..Default::default()
        }
    }

    fn update_batch<const N: usize>(keys: [i32; N], values: [Option<i32>; N]) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                Field::new("key", DataType::Int32, true),
                Field::new("value", DataType::Int32, true),
            ])),
            vec![
                Arc::new(Int32Array::from(keys.to_vec())),
                Arc::new(Int32Array::from(values.to_vec())),
            ],
        )
        .unwrap()
    }

    fn list_batch(keys: Vec<i32>, is_update: bool) -> RecordBatch {
        const VALUES_PER_ROW: usize = 128;
        let lists = ListArray::from_iter_primitive::<Int32Type, _, _>(keys.iter().map(|key| {
            let value = if is_update { *key } else { -1 };
            Some((0..VALUES_PER_ROW).map(|_| Some(value)).collect::<Vec<_>>())
        }));
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("key", DataType::Int32, false),
            Field::new("payload", lists.data_type().clone(), true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(keys)) as ArrayRef,
                Arc::new(lists),
            ],
        )
        .unwrap()
    }

    #[tokio::test]
    async fn test_prepare_rhs_limits_and_empty_batches() {
        let defaults = UpdateColumnsOptions::default();
        assert_eq!(defaults.max_hash_rows, 250_000);
        assert_eq!(defaults.max_hash_bytes, 1024 * 1024 * 1024);

        let batch = record_batch!(("key", Int32, [1, 2]), ("value", Int32, [10, 20])).unwrap();
        let schema = batch.schema();

        let prepared = prepare_rhs(
            reader(schema.clone(), vec![Ok(batch.clone())]),
            "key",
            &options(2, usize::MAX),
        )
        .await
        .unwrap();
        assert!(matches!(
            prepared,
            PreparedRhs::InMemory(batches, stats)
                if batches.len() == 1
                    && stats.rows_at_selection == 2
                    && stats.estimated_bytes_at_selection > 0
        ));

        let prepared = prepare_rhs(
            reader(schema.clone(), vec![Ok(batch.clone())]),
            "key",
            &options(1, usize::MAX),
        )
        .await
        .unwrap();
        assert!(matches!(
            prepared,
            PreparedRhs::External(_, stats)
                if stats.rows_at_selection == 2
                    && stats.estimated_bytes_at_selection > 0
        ));

        let prepared = prepare_rhs(
            reader(schema.clone(), vec![Ok(batch)]),
            "key",
            &options(usize::MAX, 1),
        )
        .await
        .unwrap();
        assert!(matches!(
            prepared,
            PreparedRhs::External(_, stats)
                if stats.rows_at_selection == 2
                    && stats.estimated_bytes_at_selection > 1
        ));

        let prepared = prepare_rhs(reader(schema.clone(), vec![]), "key", &options(1, 1))
            .await
            .unwrap();
        assert!(matches!(
            prepared,
            PreparedRhs::Empty(RhsPreparationStats {
                rows_at_selection: 0,
                estimated_bytes_at_selection: 0
            })
        ));

        let empty = RecordBatch::new_empty(schema.clone());
        let prepared = prepare_rhs(
            reader(schema, vec![Ok(empty)]),
            "key",
            &options(1, usize::MAX),
        )
        .await
        .unwrap();
        assert!(matches!(
            prepared,
            PreparedRhs::Empty(RhsPreparationStats {
                rows_at_selection: 0,
                estimated_bytes_at_selection: 0
            })
        ));
    }

    #[test]
    fn test_record_strategy_selection() {
        let mut counts = ExecutionSummaryCounts::default();
        record_strategy_selection(
            &mut counts,
            "sort_merge",
            RhsPreparationStats {
                rows_at_selection: 1_003_520,
                estimated_bytes_at_selection: 96_337_920,
            },
        );

        assert_eq!(counts.all_counts["update_join_strategy_sort_merge"], 1);
        assert_eq!(
            counts.all_counts["update_join_rhs_rows_at_selection"],
            1_003_520
        );
        assert_eq!(
            counts.all_counts["update_join_rhs_estimated_bytes_at_selection"],
            96_337_920
        );
    }

    #[test]
    fn test_external_input_batch_cap_tracks_pool_size() {
        const MIB: usize = 1024 * 1024;

        assert_eq!(external_input_batch_cap(150 * MIB), 150 * MIB / 8);
        assert_eq!(external_input_batch_cap(200 * MIB), 25 * MIB);
        assert_eq!(external_input_batch_cap(0), 1);
    }

    #[test]
    fn test_external_execution_defaults_and_explicit_pool() {
        const MIB: u64 = 1024 * 1024;

        let defaults = UpdateColumnsOptions::from_public(
            UpdateJoinOptions::default().with_strategy(UpdateJoinStrategy::SortMerge),
        );
        assert_eq!(defaults.execution_batch_size, 256);
        assert_eq!(defaults.execution_options.batch_size, Some(256));
        assert_eq!(defaults.execution_options.mem_pool_size, Some(256 * MIB));

        let configured = UpdateColumnsOptions::from_public(
            UpdateJoinOptions::default()
                .with_strategy(UpdateJoinStrategy::SortMerge)
                .with_external_memory_pool_bytes(384 * MIB),
        );
        assert_eq!(configured.execution_options.mem_pool_size, Some(384 * MIB));
    }

    #[tokio::test]
    async fn test_explicit_strategy_overrides_auto_thresholds() {
        let batch = record_batch!(("key", Int32, [1, 2]), ("value", Int32, [10, 20])).unwrap();
        let schema = batch.schema();

        let mut force_hash = options(0, 0);
        force_hash.strategy = UpdateJoinStrategy::Hash;
        let prepared = prepare_rhs(
            reader(schema.clone(), vec![Ok(batch.clone())]),
            "key",
            &force_hash,
        )
        .await
        .unwrap();
        assert!(matches!(prepared, PreparedRhs::InMemory(_, _)));

        let mut force_sort_merge = options(usize::MAX, usize::MAX);
        force_sort_merge.strategy = UpdateJoinStrategy::SortMerge;
        let prepared = prepare_rhs(reader(schema, vec![Ok(batch)]), "key", &force_sort_merge)
            .await
            .unwrap();
        assert!(matches!(prepared, PreparedRhs::External(_, _)));
    }

    #[rstest]
    #[case::no_batches(Vec::new(), false)]
    #[case::zero_row_batches(vec![RecordBatch::new_empty(update_batch([], []).schema())], false)]
    #[case::all_null_rows_with_skip_null(vec![update_batch([1, 2], [None, None])], true)]
    #[tokio::test]
    async fn test_empty_rhs_is_noop(
        #[case] update_batches: Vec<RecordBatch>,
        #[case] skip_null: bool,
    ) {
        let test_dir = TempStrDir::default();
        let input = record_batch!(("key", Int32, [1, 2]), ("value", Int32, [10, 20])).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
            test_dir.as_ref(),
            None,
        )
        .await
        .unwrap();
        let update_schema = input.schema();
        let mut fragment = dataset.get_fragment(0).unwrap();
        let original_fragment = fragment.metadata().clone();

        let result = update_columns_with_options(
            &mut fragment,
            reader(update_schema, update_batches.into_iter().map(Ok).collect()),
            "key",
            "key",
            UpdateColumnsOptions {
                skip_null,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(result.fragment, original_fragment);
        assert!(result.fields_modified.is_empty());
        assert!(result.matched_offsets.is_empty());
    }

    #[tokio::test]
    async fn test_external_rhs_replays_prefetch_before_remainder_error() {
        let batch = record_batch!(("key", Int32, [1]), ("value", Int32, [10])).unwrap();
        let schema = batch.schema();
        let error = ArrowError::ExternalError(Box::new(io::Error::other("remaining input failed")));
        let prepared = prepare_rhs(
            reader(schema, vec![Ok(batch.clone()), Err(error)]),
            "key",
            &options(0, usize::MAX),
        )
        .await
        .unwrap();
        let PreparedRhs::External(mut replayed, _) = prepared else {
            panic!("row limit should select external preparation");
        };
        assert_eq!(replayed.next().await.unwrap().unwrap(), batch);
        let error = replayed.next().await.unwrap().unwrap_err();
        assert!(error.to_string().contains("remaining input failed"));
    }

    #[tokio::test]
    async fn test_deduplicate_across_batches_with_null_payloads() {
        let first = record_batch!(
            ("key", Int32, [None, None, Some(1), Some(1)]),
            ("value", Int32, [Some(10), None, None, Some(11)])
        )
        .unwrap();
        let second = record_batch!(
            ("key", Int32, [Some(1), Some(2), Some(2)]),
            ("value", Int32, [Some(12), Some(20), Some(21)])
        )
        .unwrap();
        let schema = first.schema();
        let deduplicated = deduplicate_sorted_stream(
            stream_from_batches(schema.clone(), vec![first, second]),
            "key",
        )
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
        let result = arrow::compute::concat_batches(&schema, &deduplicated).unwrap();
        assert_eq!(
            result.column_by_name("key").unwrap().as_ref(),
            &Int32Array::from(vec![None, Some(1), Some(2)])
        );
        assert_eq!(
            result.column_by_name("value").unwrap().as_ref(),
            &Int32Array::from(vec![Some(10), None, Some(20)])
        );
    }

    #[tokio::test]
    async fn test_patch_cursor_merges_across_batch_boundaries() {
        let address = |offset| u64::from(RowAddress::new_from_parts(7, offset));
        let first_patch = record_batch!(
            (ROW_ADDR, UInt64, [address(1), address(3)]),
            ("value", Int32, [101, 103])
        )
        .unwrap();
        let second_patch =
            record_batch!((ROW_ADDR, UInt64, [address(4)]), ("value", Int32, [104])).unwrap();
        let patch_schema = first_patch.schema();
        let mut cursor = SortedPatchCursor::try_new(
            stream_from_batches(patch_schema, vec![first_patch, second_patch]),
            7,
            false,
        )
        .await
        .unwrap();
        let first_original = record_batch!(
            ("value", Int32, [10, 11, 12]),
            (ROW_ADDR, UInt64, [address(0), address(1), address(2)])
        )
        .unwrap();
        let second_original = record_batch!(
            ("value", Int32, [13, 14, 15]),
            (ROW_ADDR, UInt64, [address(3), address(4), address(5)])
        )
        .unwrap();
        let mut matched = RoaringBitmap::new();
        let (first, first_matched, _) = cursor
            .merge_batch(&first_original, &mut matched)
            .await
            .unwrap();
        let (second, second_matched, _) = cursor
            .merge_batch(&second_original, &mut matched)
            .await
            .unwrap();
        cursor.ensure_exhausted().unwrap();
        assert_eq!(first_matched, vec![false, true, false]);
        assert_eq!(second_matched, vec![true, true, false]);
        assert_eq!(
            first.column_by_name("value").unwrap().as_ref(),
            &Int32Array::from(vec![10, 101, 12])
        );
        assert_eq!(
            second.column_by_name("value").unwrap().as_ref(),
            &Int32Array::from(vec![103, 104, 15])
        );
        assert_eq!(matched.iter().collect::<Vec<_>>(), vec![1, 3, 4]);
    }

    #[tokio::test]
    async fn test_patch_cursor_rejects_invalid_addresses() {
        let address =
            |fragment_id, offset| u64::from(RowAddress::new_from_parts(fragment_id, offset));
        let duplicate = record_batch!(
            (ROW_ADDR, UInt64, [address(7, 1), address(7, 1)]),
            ("value", Int32, [10, 11])
        )
        .unwrap();
        let Err(error) = SortedPatchCursor::try_new(
            stream_from_batches(duplicate.schema(), vec![duplicate]),
            7,
            false,
        )
        .await
        else {
            panic!("duplicate patch addresses should fail");
        };
        assert!(error.to_string().contains("duplicate address"));

        let wrong_fragment =
            record_batch!((ROW_ADDR, UInt64, [address(8, 1)]), ("value", Int32, [10])).unwrap();
        let Err(error) = SortedPatchCursor::try_new(
            stream_from_batches(wrong_fragment.schema(), vec![wrong_fragment]),
            7,
            false,
        )
        .await
        else {
            panic!("wrong-fragment patch addresses should fail");
        };
        assert!(error.to_string().contains("expected fragment 7"));

        let nullable_schema = Arc::new(ArrowSchema::new(vec![
            Field::new(ROW_ADDR, DataType::UInt64, true),
            Field::new("value", DataType::Int32, true),
        ]));
        let null_address = RecordBatch::try_new(
            nullable_schema.clone(),
            vec![
                Arc::new(UInt64Array::from(vec![None])),
                Arc::new(Int32Array::from(vec![10])),
            ],
        )
        .unwrap();
        let Err(error) = SortedPatchCursor::try_new(
            stream_from_batches(nullable_schema, vec![null_address]),
            7,
            false,
        )
        .await
        else {
            panic!("null patch addresses should fail");
        };
        assert!(error.to_string().contains("address is null"));

        let out_of_order = record_batch!(
            (ROW_ADDR, UInt64, [address(7, 2), address(7, 1)]),
            ("value", Int32, [20, 10])
        )
        .unwrap();
        let Err(error) = SortedPatchCursor::try_new(
            stream_from_batches(out_of_order.schema(), vec![out_of_order]),
            7,
            false,
        )
        .await
        else {
            panic!("out-of-order patch addresses should fail");
        };
        assert!(error.to_string().contains("out of order"));
    }

    #[tokio::test]
    async fn test_patch_cursor_rejects_preceding_and_leftover_patches() {
        let address = |offset| u64::from(RowAddress::new_from_parts(7, offset));
        let patch = record_batch!(
            (ROW_ADDR, UInt64, [address(0), address(2)]),
            ("value", Int32, [100, 102])
        )
        .unwrap();
        let mut cursor =
            SortedPatchCursor::try_new(stream_from_batches(patch.schema(), vec![patch]), 7, false)
                .await
                .unwrap();
        let original =
            record_batch!(("value", Int32, [11]), (ROW_ADDR, UInt64, [address(1)])).unwrap();
        let error = cursor
            .merge_batch(&original, &mut RoaringBitmap::new())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("precedes the current live"));

        let patch =
            record_batch!((ROW_ADDR, UInt64, [address(2)]), ("value", Int32, [102])).unwrap();
        let cursor =
            SortedPatchCursor::try_new(stream_from_batches(patch.schema(), vec![patch]), 7, false)
                .await
                .unwrap();
        let error = cursor.ensure_exhausted().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("after the updater was exhausted")
        );
    }

    #[rstest]
    #[case::legacy(LanceFileVersion::Legacy)]
    #[case::current(LanceFileVersion::Stable)]
    #[tokio::test]
    async fn test_hash_and_external_updates_match_for_unsorted_keys(
        #[case] file_version: LanceFileVersion,
    ) {
        let test_dir = TempStrDir::default();
        let input = record_batch!(
            ("key", Int32, [4, 1, 3, 1, 2]),
            ("value", Int32, [40, 10, 30, 11, 20])
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
            test_dir.as_ref(),
            Some(WriteParams {
                data_storage_version: Some(file_version),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let first_update =
            record_batch!(("rhs_key", Int32, [3, 1]), ("value", Int32, [300, 100])).unwrap();
        let second_update =
            record_batch!(("rhs_key", Int32, [4, 2]), ("value", Int32, [400, 200])).unwrap();
        let update_schema = first_update.schema();

        let run = |mut fragment: FileFragment, options| {
            let update_schema = update_schema.clone();
            let first_update = first_update.clone();
            let second_update = second_update.clone();
            async move {
                update_columns_with_options(
                    &mut fragment,
                    reader(update_schema, vec![Ok(first_update), Ok(second_update)]),
                    "key",
                    "rhs_key",
                    options,
                )
                .await
                .unwrap()
            }
        };
        let hash_result = run(
            dataset.get_fragment(0).unwrap(),
            options(usize::MAX, usize::MAX),
        )
        .await;
        let external_result = run(dataset.get_fragment(0).unwrap(), options(0, usize::MAX)).await;
        assert_eq!(
            hash_result.matched_offsets.iter().collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );
        assert_eq!(hash_result.matched_offsets, external_result.matched_offsets);

        let hash_fragment = FileFragment::new(Arc::new(dataset.clone()), hash_result.fragment);
        let external_fragment =
            FileFragment::new(Arc::new(dataset.clone()), external_result.fragment);
        let hash_batch = hash_fragment.scan().try_into_batch().await.unwrap();
        let external_batch = external_fragment.scan().try_into_batch().await.unwrap();
        assert_eq!(hash_batch, external_batch);
        assert_eq!(
            external_batch.column_by_name("value").unwrap().as_ref(),
            &Int32Array::from(vec![400, 100, 300, 100, 200])
        );
    }

    #[rstest]
    #[case::hash(false)]
    #[case::external(true)]
    #[tokio::test]
    async fn test_update_preserves_blob_v2_fallback_values(#[case] is_external: bool) {
        let test_dir = TempStrDir::default();
        let mut original_blobs = BlobArrayBuilder::new(3);
        original_blobs.push_bytes(b"one").unwrap();
        original_blobs.push_bytes(b"two").unwrap();
        original_blobs.push_null().unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("key", DataType::Int32, false),
            blob_field("payload", true),
        ]));
        let input = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                original_blobs.finish().unwrap(),
            ],
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input)], schema),
            test_dir.as_ref(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let mut updated_blob = BlobArrayBuilder::new(1);
        updated_blob.push_bytes(b"NEW").unwrap();
        let update_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("key", DataType::Int32, false),
            blob_field("payload", true),
        ]));
        let update = RecordBatch::try_new(
            update_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![2])),
                updated_blob.finish().unwrap(),
            ],
        )
        .unwrap();
        let mut fragment = dataset.get_fragment(0).unwrap();
        let result = update_columns_with_options(
            &mut fragment,
            reader(update_schema, vec![Ok(update)]),
            "key",
            "key",
            if is_external {
                options(0, usize::MAX)
            } else {
                options(usize::MAX, usize::MAX)
            },
        )
        .await
        .unwrap();
        assert_eq!(result.matched_offsets.iter().collect::<Vec<_>>(), vec![1]);
        let fragment_id = result.fragment.id;
        let updated_dataset = Dataset::commit(
            test_dir.as_ref(),
            crate::dataset::transaction::Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![result.fragment],
                new_fragments: vec![],
                fields_modified: result.fields_modified,
                compacted_sstables: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(crate::dataset::transaction::UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                mem_wal_dir_id: None,
                updated_fragment_offsets: Some(
                    crate::dataset::transaction::UpdatedFragmentOffsets(HashMap::from([(
                        fragment_id,
                        result.matched_offsets,
                    )])),
                ),
            },
            Some(dataset.version().version),
            None,
            None,
            Default::default(),
            true,
        )
        .await
        .unwrap();
        let mut scanner = updated_dataset.scan();
        scanner.blob_handling(BlobHandling::AllBinary);
        let batch = scanner.try_into_batch().await.unwrap();
        let payload = batch
            .column_by_name("payload")
            .unwrap()
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .unwrap();
        assert_eq!(payload.value(0), b"one");
        assert_eq!(payload.value(1), b"NEW");
        assert!(payload.is_null(2));
    }

    #[rstest]
    #[case::hash(false)]
    #[case::external(true)]
    #[tokio::test]
    async fn test_duplicate_rhs_keys_are_applied_consistently(#[case] is_external: bool) {
        let test_dir = TempStrDir::default();
        let input = record_batch!(
            ("key", Int32, [2, 1, 2, 1]),
            ("value", Int32, [-1, -1, -1, -1])
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
            test_dir.as_ref(),
            None,
        )
        .await
        .unwrap();
        let first_update =
            record_batch!(("rhs_key", Int32, [1, 2]), ("value", Int32, [100, 200])).unwrap();
        let second_update =
            record_batch!(("rhs_key", Int32, [2, 1]), ("value", Int32, [201, 101])).unwrap();
        let mut fragment = dataset.get_fragment(0).unwrap();
        let result = update_columns_with_options(
            &mut fragment,
            reader(
                first_update.schema(),
                vec![Ok(first_update), Ok(second_update)],
            ),
            "key",
            "rhs_key",
            if is_external {
                options(0, usize::MAX)
            } else {
                options(usize::MAX, usize::MAX)
            },
        )
        .await
        .unwrap();
        assert_eq!(
            result.matched_offsets.iter().collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );

        let updated_fragment = FileFragment::new(Arc::new(dataset), result.fragment);
        let batch = updated_fragment.scan().try_into_batch().await.unwrap();
        let values = batch
            .column_by_name("value")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(values.value(0), values.value(2));
        assert_eq!(values.value(1), values.value(3));
        assert!([200, 201].contains(&values.value(0)));
        assert!([100, 101].contains(&values.value(1)));
    }

    #[rstest]
    #[case::hash(false)]
    #[case::external(true)]
    #[tokio::test]
    async fn test_join_key_can_also_be_an_updated_column(#[case] is_external: bool) {
        let test_dir = TempStrDir::default();
        let input = record_batch!(("key", Int32, [1, 2]), ("value", Int32, [10, 20])).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
            test_dir.as_ref(),
            None,
        )
        .await
        .unwrap();
        let update = record_batch!(
            ("rhs_key", Int32, [2, 1]),
            ("key", Int32, [22, 11]),
            ("value", Int32, [200, 100])
        )
        .unwrap();
        let mut fragment = dataset.get_fragment(0).unwrap();
        let result = update_columns_with_options(
            &mut fragment,
            reader(update.schema(), vec![Ok(update)]),
            "key",
            "rhs_key",
            if is_external {
                options(0, usize::MAX)
            } else {
                options(usize::MAX, usize::MAX)
            },
        )
        .await
        .unwrap();
        let updated_fragment = FileFragment::new(Arc::new(dataset), result.fragment);
        let batch = updated_fragment.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch.column_by_name("key").unwrap().as_ref(),
            &Int32Array::from(vec![11, 22])
        );
        assert_eq!(
            batch.column_by_name("value").unwrap().as_ref(),
            &Int32Array::from(vec![100, 200])
        );
    }

    fn point_fields() -> Fields {
        Fields::from(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Int32, true),
        ])
    }

    fn points(xs: Vec<Option<i32>>, ys: Vec<Option<i32>>, validity: Vec<bool>) -> ArrayRef {
        Arc::new(StructArray::new(
            point_fields(),
            vec![
                Arc::new(Int32Array::from(xs)),
                Arc::new(Int32Array::from(ys)),
            ],
            Some(validity.into()),
        ))
    }

    async fn row_last_updated_versions(dataset: &Dataset) -> Vec<u64> {
        let mut scanner = dataset.scan();
        scanner.project(&[ROW_LAST_UPDATED_AT_VERSION]).unwrap();
        let batch = scanner.try_into_batch().await.unwrap();
        batch[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec()
    }

    #[rstest]
    #[tokio::test]
    async fn test_update_skip_null(
        #[values(false, true)] is_external: bool,
        #[values(false, true)] skip_null: bool,
    ) {
        let test_dir = TempStrDir::default();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("key", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
            Field::new("point", DataType::Struct(point_fields()), true),
        ]));
        // Fragment 0 holds keys 0..4 and fragment 1 keys 4..8; only fragment 0 is updated.
        let input = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..8)),
                Arc::new(StringArray::from_iter_values(
                    (0..8).map(|i| format!("old{i}")),
                )),
                points(
                    (0..8).map(Some).collect(),
                    (0..8).map(Some).collect(),
                    vec![true; 8],
                ),
            ],
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input)], schema.clone()),
            test_dir.as_ref(),
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let original_versions = row_last_updated_versions(&dataset).await;

        // Key 0: null name, non-null point with a null child. Key 1: new name, top-level null
        // point. Key 2 (second batch): every updated column is null. Key 3 is not in the stream.
        let first_update = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 0])),
                Arc::new(StringArray::from(vec![Some("new1"), None])),
                points(vec![None, Some(10)], vec![None, None], vec![false, true]),
            ],
        )
        .unwrap();
        let second_update = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![2])),
                Arc::new(StringArray::from(vec![None::<&str>])),
                points(vec![None], vec![None], vec![false]),
            ],
        )
        .unwrap();
        let mut fragment = dataset.get_fragment(0).unwrap();
        let result = update_columns_with_options(
            &mut fragment,
            reader(schema, vec![Ok(first_update), Ok(second_update)]),
            "key",
            "key",
            UpdateColumnsOptions {
                skip_null,
                ..if is_external {
                    options(0, usize::MAX)
                } else {
                    options(usize::MAX, usize::MAX)
                }
            },
        )
        .await
        .unwrap();
        let expected_matched: &[u32] = if skip_null { &[0, 1] } else { &[0, 1, 2] };
        assert_eq!(
            result.matched_offsets.iter().collect::<Vec<_>>(),
            expected_matched
        );

        let fragment_id = result.fragment.id;
        let dataset = Dataset::commit(
            test_dir.as_ref(),
            crate::dataset::transaction::Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![result.fragment],
                new_fragments: vec![],
                fields_modified: result.fields_modified,
                compacted_sstables: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(crate::dataset::transaction::UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                mem_wal_dir_id: None,
                updated_fragment_offsets: Some(
                    crate::dataset::transaction::UpdatedFragmentOffsets(HashMap::from([(
                        fragment_id,
                        result.matched_offsets,
                    )])),
                ),
            },
            Some(dataset.version().version),
            None,
            None,
            Default::default(),
            true,
        )
        .await
        .unwrap();

        let mut expected_versions = original_versions;
        for &offset in expected_matched {
            expected_versions[offset as usize] = dataset.version().version;
        }
        assert_eq!(row_last_updated_versions(&dataset).await, expected_versions);

        let batch = dataset.scan().try_into_batch().await.unwrap();
        let (name_0, name_2) = if skip_null {
            (Some("old0"), Some("old2"))
        } else {
            (None, None)
        };
        assert_eq!(
            batch["name"].as_ref(),
            &StringArray::from(vec![
                name_0,
                Some("new1"),
                name_2,
                Some("old3"),
                Some("old4"),
                Some("old5"),
                Some("old6"),
                Some("old7"),
            ])
        );
        // A non-null struct replaces the old one as a whole, null children included.
        let tail = (3..8).map(Some);
        let expected_point = if skip_null {
            points(
                [Some(10), Some(1), Some(2)]
                    .into_iter()
                    .chain(tail.clone())
                    .collect(),
                [None, Some(1), Some(2)].into_iter().chain(tail).collect(),
                vec![true; 8],
            )
        } else {
            let mut validity = vec![true; 8];
            validity[1] = false;
            validity[2] = false;
            points(
                [Some(10), None, None]
                    .into_iter()
                    .chain(tail.clone())
                    .collect(),
                [None, None, None].into_iter().chain(tail).collect(),
                validity,
            )
        };
        assert_eq!(batch["point"].as_ref(), expected_point.as_ref());
    }

    #[rstest]
    #[tokio::test]
    async fn test_skip_null_validates_only_updated_blob_references(
        #[values(false, true)] is_external: bool,
    ) {
        let test_dir = TempStrDir::default();
        let external_dir = TempStrDir::default();
        let outside_uri = |name: &str| {
            let path = std::path::Path::new(external_dir.as_ref()).join(name);
            std::fs::write(&path, name.as_bytes()).unwrap();
            format!("file://{}", path.display())
        };
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("key", DataType::Int32, false),
            Field::new("value", DataType::Int32, true),
            blob_field("payload", true),
        ]));
        // Row 0 references a file outside the registered bases, admitted when it was written.
        let mut original_blobs = BlobArrayBuilder::new(2);
        original_blobs.push_uri(outside_uri("admitted")).unwrap();
        original_blobs.push_bytes(b"inline").unwrap();
        let input = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                Arc::new(Int32Array::from(vec![0, 1])),
                original_blobs.finish().unwrap(),
            ],
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input)], schema.clone()),
            test_dir.as_ref(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                allow_external_blob_outside_bases: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let dataset = crate::dataset::blob::test_util::with_legacy_blob_reads(&dataset).await;
        let update_options = || UpdateColumnsOptions {
            skip_null: true,
            ..if is_external {
                options(0, usize::MAX)
            } else {
                options(usize::MAX, usize::MAX)
            }
        };

        // A scalar change with a null blob keeps the admitted reference without validating it.
        let mut retained_blobs = BlobArrayBuilder::new(1);
        retained_blobs.push_null().unwrap();
        let retain = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0])),
                Arc::new(Int32Array::from(vec![10])),
                retained_blobs.finish().unwrap(),
            ],
        )
        .unwrap();
        let mut fragment = dataset.get_fragment(0).unwrap();
        let result = update_columns_with_options(
            &mut fragment,
            reader(schema.clone(), vec![Ok(retain)]),
            "key",
            "key",
            update_options(),
        )
        .await
        .unwrap();
        assert_eq!(result.matched_offsets.iter().collect::<Vec<_>>(), vec![0]);
        let dataset = Dataset::commit(
            test_dir.as_ref(),
            crate::dataset::transaction::Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![result.fragment],
                new_fragments: vec![],
                fields_modified: result.fields_modified,
                compacted_sstables: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(crate::dataset::transaction::UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                mem_wal_dir_id: None,
                updated_fragment_offsets: None,
            },
            Some(dataset.version().version),
            None,
            None,
            Default::default(),
            true,
        )
        .await
        .unwrap();
        let legacy_reader = crate::dataset::blob::test_util::with_legacy_blob_reads(&dataset).await;
        let mut scanner = legacy_reader.scan();
        scanner.blob_handling(BlobHandling::AllBinary);
        let batch = scanner.try_into_batch().await.unwrap();
        assert_eq!(
            batch.column_by_name("value").unwrap().as_ref(),
            &Int32Array::from(vec![10, 1])
        );
        let payload = batch.column_by_name("payload").unwrap().as_binary::<i64>();
        assert_eq!(payload.value(0), b"admitted");
        assert_eq!(payload.value(1), b"inline");

        // A newly supplied reference outside the registered bases is still rejected.
        let mut replacement_blobs = BlobArrayBuilder::new(1);
        replacement_blobs
            .push_uri(outside_uri("replacement"))
            .unwrap();
        let replace = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0])),
                Arc::new(Int32Array::from(vec![20])),
                replacement_blobs.finish().unwrap(),
            ],
        )
        .unwrap();
        let mut fragment = dataset.get_fragment(0).unwrap();
        let err = update_columns_with_options(
            &mut fragment,
            reader(schema, vec![Ok(replace)]),
            "key",
            "key",
            update_options(),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("is outside registered external bases"),
            "{err}"
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_skip_null_validates_blob_references_per_column(
        #[values(false, true)] is_external: bool,
    ) {
        let test_dir = TempStrDir::default();
        let external_dir = TempStrDir::default();
        let outside_uri = |name: &str| {
            let path = std::path::Path::new(external_dir.as_ref()).join(name);
            std::fs::write(&path, name.as_bytes()).unwrap();
            format!("file://{}", path.display())
        };
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("key", DataType::Int32, false),
            blob_field("a", true),
            blob_field("b", true),
        ]));
        let blobs = |values: [Blob; 2]| {
            let mut builder = BlobArrayBuilder::new(2);
            for value in values {
                match value {
                    Blob::Null => builder.push_null().unwrap(),
                    Blob::Bytes(bytes) => builder.push_bytes(bytes).unwrap(),
                    Blob::Uri(uri) => builder.push_uri(uri).unwrap(),
                }
            }
            builder.finish().unwrap()
        };
        // Every stored reference lies outside the registered bases, admitted when it was written.
        let input = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                blobs([Blob::Uri(outside_uri("a0")), Blob::Uri(outside_uri("a1"))]),
                blobs([Blob::Uri(outside_uri("b0")), Blob::Uri(outside_uri("b1"))]),
            ],
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input)], schema.clone()),
            test_dir.as_ref(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                allow_external_blob_outside_bases: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let dataset = crate::dataset::blob::test_util::with_legacy_blob_reads(&dataset).await;
        let update = |a: [Blob; 2], b: [Blob; 2]| {
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(vec![0, 1])), blobs(a), blobs(b)],
            )
            .unwrap();
            let mut fragment = dataset.get_fragment(0).unwrap();
            let schema = schema.clone();
            async move {
                update_columns_with_options(
                    &mut fragment,
                    reader(schema, vec![Ok(batch)]),
                    "key",
                    "key",
                    UpdateColumnsOptions {
                        skip_null: true,
                        ..if is_external {
                            options(0, usize::MAX)
                        } else {
                            options(usize::MAX, usize::MAX)
                        }
                    },
                )
                .await
            }
        };

        // Nulls alternate between the columns, so each column keeps a different stored reference.
        let result = update(
            [Blob::Null, Blob::Bytes(b"a1-new")],
            [Blob::Bytes(b"b0-new"), Blob::Null],
        )
        .await
        .unwrap();
        assert_eq!(
            result.matched_offsets.iter().collect::<Vec<_>>(),
            vec![0, 1]
        );
        let updated = Dataset::commit(
            test_dir.as_ref(),
            crate::dataset::transaction::Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![result.fragment],
                new_fragments: vec![],
                fields_modified: result.fields_modified,
                compacted_sstables: vec![],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(crate::dataset::transaction::UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                mem_wal_dir_id: None,
                updated_fragment_offsets: None,
            },
            Some(dataset.version().version),
            None,
            None,
            Default::default(),
            true,
        )
        .await
        .unwrap();
        let legacy_reader = crate::dataset::blob::test_util::with_legacy_blob_reads(&updated).await;
        let mut scanner = legacy_reader.scan();
        scanner.blob_handling(BlobHandling::AllBinary);
        let batch = scanner.try_into_batch().await.unwrap();
        let a = batch.column_by_name("a").unwrap().as_binary::<i64>();
        let b = batch.column_by_name("b").unwrap().as_binary::<i64>();
        assert_eq!((a.value(0), a.value(1)), (&b"a0"[..], &b"a1-new"[..]));
        assert_eq!((b.value(0), b.value(1)), (&b"b0-new"[..], &b"b1"[..]));

        // In the same column, a retained reference passes while a new one outside the registered
        // bases is still rejected.
        let err = update(
            [Blob::Null, Blob::Uri(outside_uri("a1-replacement"))],
            [Blob::Bytes(b"b0-new"), Blob::Null],
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("is outside registered external bases"),
            "{err}"
        );
    }

    enum Blob {
        Null,
        Bytes(&'static [u8]),
        Uri(String),
    }

    #[tokio::test]
    async fn test_external_update_offsets_are_fragment_local() {
        let test_dir = TempStrDir::default();
        let input = record_batch!(
            ("key", Int32, [0, 1, 2, 3, 4, 5]),
            ("value", Int32, [10, 11, 12, 13, 14, 15])
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
            test_dir.as_ref(),
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 3);

        let update = record_batch!(
            ("key", Int32, [5, 3, 2, 0]),
            ("value", Int32, [500, 300, 200, 100])
        )
        .unwrap();
        let mut fragment = dataset.get_fragment(1).unwrap();
        let original_fragment_id = fragment.metadata().id;
        let result = update_columns_with_options(
            &mut fragment,
            reader(update.schema(), vec![Ok(update)]),
            "key",
            "key",
            options(0, usize::MAX),
        )
        .await
        .unwrap();
        assert_eq!(result.fragment.id, original_fragment_id);
        assert_eq!(
            result.matched_offsets.iter().collect::<Vec<_>>(),
            vec![0, 1]
        );
        let updated_fragment = FileFragment::new(Arc::new(dataset), result.fragment);
        let batch = updated_fragment.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch.column_by_name("value").unwrap().as_ref(),
            &Int32Array::from(vec![200, 300])
        );
    }

    #[tokio::test]
    async fn test_external_update_nulls_deletions_and_row_address() {
        let test_dir = TempStrDir::default();
        let input = record_batch!(
            ("key", Int32, [Some(4), None, Some(3), Some(1), Some(2)]),
            (
                "value",
                Int32,
                [Some(40), Some(10), Some(30), Some(11), Some(20)]
            )
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
            test_dir.as_ref(),
            None,
        )
        .await
        .unwrap();
        dataset.delete("key = 3").await.unwrap();

        let update = record_batch!(
            ("rhs_key", Int32, [None, Some(2), Some(3), Some(9)]),
            ("value", Int32, [Some(100), None, Some(300), Some(900)])
        )
        .unwrap();
        let mut fragment = dataset.get_fragment(0).unwrap();
        let result = update_columns_with_options(
            &mut fragment,
            reader(update.schema(), vec![Ok(update)]),
            "key",
            "rhs_key",
            options(0, usize::MAX),
        )
        .await
        .unwrap();
        assert_eq!(
            result.matched_offsets.iter().collect::<Vec<_>>(),
            vec![1, 4]
        );
        let updated_fragment = FileFragment::new(Arc::new(dataset.clone()), result.fragment);
        let batch = updated_fragment.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch.column_by_name("value").unwrap().as_ref(),
            &Int32Array::from(vec![Some(40), Some(100), Some(11), None])
        );

        let row_address_update = record_batch!(
            (
                ROW_ADDR,
                UInt64,
                [
                    u64::from(RowAddress::new_from_parts(0, 3)),
                    u64::from(RowAddress::new_from_parts(0, 0))
                ]
            ),
            ("value", Int32, [Some(333), Some(444)])
        )
        .unwrap();
        let mut fragment = dataset.get_fragment(0).unwrap();
        let result = update_columns_with_options(
            &mut fragment,
            reader(row_address_update.schema(), vec![Ok(row_address_update)]),
            ROW_ADDR,
            ROW_ADDR,
            options(0, usize::MAX),
        )
        .await
        .unwrap();
        assert_eq!(
            result.matched_offsets.iter().collect::<Vec<_>>(),
            vec![0, 3]
        );
    }

    #[tokio::test]
    async fn test_external_update_requires_spilling_and_valid_key_types() {
        let test_dir = TempStrDir::default();
        let input = record_batch!(("key", Int32, [1]), ("value", Int32, [10])).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
            test_dir.as_ref(),
            None,
        )
        .await
        .unwrap();
        let update = record_batch!(("key", Int32, [1]), ("value", Int32, [20])).unwrap();
        let mut no_spill = options(0, usize::MAX);
        no_spill.execution_options.use_spilling = false;
        let error = update_columns_with_options(
            &mut dataset.get_fragment(0).unwrap(),
            reader(update.schema(), vec![Ok(update)]),
            "key",
            "key",
            no_spill,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(
            error
                .to_string()
                .contains("requires DataFusion spill support")
        );

        let mismatched = record_batch!(("other_key", UInt64, [1]), ("value", Int32, [20])).unwrap();
        let error = update_columns_with_options(
            &mut dataset.get_fragment(0).unwrap(),
            reader(mismatched.schema(), vec![Ok(mismatched)]),
            "key",
            "other_key",
            options(0, usize::MAX),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("left key 'key' has type Int32"));
        assert!(
            error
                .to_string()
                .contains("right key 'other_key' has type UInt64")
        );
    }

    #[tokio::test]
    async fn test_external_update_non_monotonic_stable_row_ids() {
        let test_dir = TempStrDir::default();
        let input = record_batch!(("value", Int32, [0, 1, 2, 3, 4])).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
            test_dir.as_ref(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let stable_row_ids = [50, 10, 40, 20, 30];
        let sequence = RowIdSequence::from(stable_row_ids.as_slice());
        let mut metadata = dataset.get_fragment(0).unwrap().metadata().clone();
        metadata.row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&sequence).into()));
        let mut fragment = FileFragment::new(Arc::new(dataset.clone()), metadata);

        let update = record_batch!(
            (ROW_ID, UInt64, [20, 50, 30]),
            ("value", Int32, [200, 500, 300])
        )
        .unwrap();
        let result = update_columns_with_options(
            &mut fragment,
            reader(update.schema(), vec![Ok(update)]),
            ROW_ID,
            ROW_ID,
            options(0, usize::MAX),
        )
        .await
        .unwrap();
        assert_eq!(
            result.matched_offsets.iter().collect::<Vec<_>>(),
            vec![0, 3, 4]
        );
        let updated_fragment = FileFragment::new(Arc::new(dataset), result.fragment);
        let batch = updated_fragment.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch.column_by_name("value").unwrap().as_ref(),
            &Int32Array::from(vec![500, 1, 2, 200, 300])
        );
    }

    #[tokio::test]
    async fn test_external_update_arrow_json_payload() {
        let test_dir = TempStrDir::default();
        let mut json_metadata = HashMap::new();
        json_metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("key", DataType::Int64, false),
            Field::new("meta", DataType::Utf8, true).with_metadata(json_metadata.clone()),
        ]));
        let input = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![2, 1, 3])),
                Arc::new(StringArray::from(vec![
                    r#"{"old":2}"#,
                    r#"{"old":1}"#,
                    r#"{"old":3}"#,
                ])),
            ],
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input)], schema),
            test_dir.as_ref(),
            None,
        )
        .await
        .unwrap();
        let update_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("rhs_key", DataType::Int64, false),
            Field::new("meta", DataType::Utf8, true).with_metadata(json_metadata),
        ]));
        let update = RecordBatch::try_new(
            update_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![3, 1])),
                Arc::new(StringArray::from(vec![
                    r#"{"updated":3}"#,
                    r#"{"updated":1}"#,
                ])),
            ],
        )
        .unwrap();
        let mut fragment = dataset.get_fragment(0).unwrap();
        let result = update_columns_with_options(
            &mut fragment,
            reader(update_schema, vec![Ok(update)]),
            "key",
            "rhs_key",
            options(0, usize::MAX),
        )
        .await
        .unwrap();
        let updated_fragment = FileFragment::new(Arc::new(dataset), result.fragment);
        let batch = updated_fragment.scan().try_into_batch().await.unwrap();
        let meta = batch
            .column_by_name("meta")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(meta.value(0), r#"{"old":2}"#);
        assert_eq!(meta.value(1), r#"{"updated":1}"#);
        assert_eq!(meta.value(2), r#"{"updated":3}"#);
    }

    #[tokio::test]
    async fn test_external_update_spills_and_cleans_up() {
        const ROWS: i32 = 65_536;
        const MATCHED_ROWS: i32 = 512;
        const ROWS_PER_BATCH: i32 = 1_024;
        const MIB: u64 = 1024 * 1024;

        let input_batches = (0..MATCHED_ROWS)
            .step_by(ROWS_PER_BATCH as usize)
            .map(|start| {
                list_batch(
                    (start..(start + ROWS_PER_BATCH).min(MATCHED_ROWS)).collect(),
                    false,
                )
            })
            .collect::<Vec<_>>();
        let input_schema = input_batches[0].schema();
        let test_dir = TempStrDir::default();
        let dataset = Dataset::write(
            RecordBatchIterator::new(input_batches.into_iter().map(Ok), input_schema),
            test_dir.as_ref(),
            None,
        )
        .await
        .unwrap();
        let update_batches = (0..ROWS)
            .step_by(ROWS_PER_BATCH as usize)
            .map(|start| list_batch((start..start + ROWS_PER_BATCH).rev().collect(), true))
            .collect::<Vec<_>>();
        let update_schema = update_batches[0].schema();

        let reported_spills = Arc::new(Mutex::new((0usize, 0usize, 0usize, 0usize, 0usize)));
        let callback_spills = reported_spills.clone();
        let execution_options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(8 * MIB),
            max_temp_directory_size: Some(1024 * MIB),
            batch_size: Some(EXECUTION_BATCH_SIZE),
            target_partition: Some(1),
            execution_stats_callback: Some(Arc::new(move |counts| {
                let mut reported = callback_spills.lock().unwrap();
                reported.0 += counts.all_counts.get("spill_count").copied().unwrap_or(0);
                reported.1 += counts.all_counts.get("spilled_bytes").copied().unwrap_or(0);
                reported.2 += [
                    "update_join_rhs_payload_materialization_spilled_bytes",
                    "update_join_rhs_sort_spilled_bytes",
                    "update_join_rhs_materialization_spilled_bytes",
                    "update_join_join_pipeline_spilled_bytes",
                    "update_join_patch_materialization_spilled_bytes",
                    "update_join_patch_mapping_sort_spilled_bytes",
                    "update_join_patch_mapping_materialization_spilled_bytes",
                    "update_join_patch_sort_spilled_bytes",
                ]
                .iter()
                .filter_map(|name| counts.all_counts.get(*name))
                .sum::<usize>();
                reported.3 += counts
                    .all_counts
                    .get("update_join_rhs_payload_materialization_spilled_bytes")
                    .copied()
                    .unwrap_or(0);
                reported.4 += counts
                    .all_counts
                    .get("update_join_rhs_sort_spilled_bytes")
                    .copied()
                    .unwrap_or(0);
            })),
            skip_logging: true,
        };
        let session = new_session_context(&execution_options);
        let mut fragment = dataset.get_fragment(0).unwrap();
        let result = update_columns_with_options(
            &mut fragment,
            reader(
                update_schema.clone(),
                update_batches.iter().cloned().map(Ok).collect(),
            ),
            "key",
            "key",
            UpdateColumnsOptions {
                execution_options,
                strategy: UpdateJoinStrategy::SortMerge,
                session_context: Some(session.clone()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let reported_spills = *reported_spills.lock().unwrap();
        assert!(reported_spills.0 > 0, "no sort spill files were reported");
        assert!(reported_spills.1 > 0, "no spilled bytes were reported");
        assert_eq!(
            reported_spills.1, reported_spills.2,
            "stage-labelled spill bytes did not sum to the total"
        );
        assert!(
            reported_spills.3 > 0,
            "wide RHS payload materialization did not spill"
        );
        assert!(
            reported_spills.4 < reported_spills.3,
            "narrow RHS sort spilled {} bytes, expected less than the {}-byte wide payload",
            reported_spills.4,
            reported_spills.3
        );

        let updated_fragment = FileFragment::new(Arc::new(dataset.clone()), result.fragment);
        let batch = updated_fragment.scan().try_into_batch().await.unwrap();
        assert_eq!(batch.num_rows(), MATCHED_ROWS as usize);
        let payload = batch
            .column_by_name("payload")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        let first = payload.value(0);
        let first = first.as_any().downcast_ref::<Int32Array>().unwrap();
        let last = payload.value(MATCHED_ROWS as usize - 1);
        let last = last.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(first.value(0), 0);
        assert_eq!(last.value(0), MATCHED_ROWS - 1);

        let progress = session.runtime_env().disk_manager.spilling_progress();
        assert_eq!(progress.active_files_count, 0);
        assert_eq!(progress.current_bytes, 0);

        let low_disk_options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(8 * MIB),
            max_temp_directory_size: Some(1),
            batch_size: Some(EXECUTION_BATCH_SIZE),
            target_partition: Some(1),
            ..Default::default()
        };
        let low_disk_session = new_session_context(&low_disk_options);
        let mut fragment = dataset.get_fragment(0).unwrap();
        let original_metadata = fragment.metadata().clone();
        let error = update_columns_with_options(
            &mut fragment,
            reader(update_schema, update_batches.into_iter().map(Ok).collect()),
            "key",
            "key",
            UpdateColumnsOptions {
                execution_options: low_disk_options,
                strategy: UpdateJoinStrategy::SortMerge,
                session_context: Some(low_disk_session.clone()),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert!(
            matches!(error, Error::Arrow { .. }),
            "unexpected low-disk error: {error:?}"
        );
        assert!(error.to_string().contains("exceeded the allowable limit"));
        assert_eq!(fragment.metadata(), &original_metadata);
        let progress = low_disk_session
            .runtime_env()
            .disk_manager
            .spilling_progress();
        assert_eq!(progress.active_files_count, 0);
        assert_eq!(progress.current_bytes, 0);
    }

    #[tokio::test]
    async fn test_external_update_small_input_accepts_low_temp_limit() {
        const MIB: u64 = 1024 * 1024;

        let input = record_batch!(("key", Int32, [1, 2]), ("value", Int32, [10, 20])).unwrap();
        let test_dir = TempStrDir::default();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
            test_dir.as_ref(),
            None,
        )
        .await
        .unwrap();
        let update = record_batch!(("key", Int32, [1]), ("value", Int32, [100])).unwrap();
        let execution_options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(8 * MIB),
            max_temp_directory_size: Some(1),
            batch_size: Some(EXECUTION_BATCH_SIZE),
            target_partition: Some(1),
            ..Default::default()
        };
        let session = new_session_context(&execution_options);
        let mut fragment = dataset.get_fragment(0).unwrap();
        let result = update_columns_with_options(
            &mut fragment,
            reader(update.schema(), vec![Ok(update)]),
            "key",
            "key",
            UpdateColumnsOptions {
                execution_options,
                strategy: UpdateJoinStrategy::SortMerge,
                session_context: Some(session.clone()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(result.matched_offsets.iter().collect::<Vec<_>>(), vec![0]);
        let updated_fragment = FileFragment::new(Arc::new(dataset), result.fragment);
        let batch = updated_fragment.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch.column_by_name("value").unwrap().as_ref(),
            &Int32Array::from(vec![100, 20])
        );
        let progress = session.runtime_env().disk_manager.spilling_progress();
        assert_eq!(progress.active_files_count, 0);
        assert_eq!(progress.current_bytes, 0);
    }
}
