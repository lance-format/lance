// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded-memory implementation of fragment column updates.

mod budgeted_pool;
pub(super) mod late_materialize;
pub(super) mod skip_null;

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use arrow_array::{
    Array, ArrayRef, BooleanArray, LargeListArray, ListArray, RecordBatch, RecordBatchIterator,
    RecordBatchReader, StructArray, UInt32Array, UInt64Array, new_null_array,
};
use arrow_buffer::{BooleanBuffer, NullBuffer};
use arrow_row::{OwnedRow, RowConverter, SortField};
use arrow_schema::{
    ArrowError, DataType, Field as ArrowField, FieldRef, Schema as ArrowSchema, SchemaRef,
    SortOptions,
};
use arrow_select::filter::filter_record_batch;
use datafusion::common::{JoinType, NullEquality, config::ConfigNonZeroUsize};
use datafusion::error::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::execution::context::SessionContext;
use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryConsumer, MemoryLimit, MemoryReservation,
};
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::execution::{SessionState, SessionStateBuilder};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricValue};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::{PhysicalExpr, PhysicalSortExpr};
use datafusion_physical_plan::joins::SortMergeJoinExec;
use futures::{StreamExt, TryStreamExt, stream};
use lance_arrow::deepcopy::deep_copy_batch;
use lance_arrow::dictionary::trim_batch_dictionaries;
use lance_arrow::memory::{RetainedBatchMemory, batch_reference_bytes};
use lance_arrow::{FieldExt, SchemaExt, interleave_batches};
use lance_core::datatypes::{
    BlobHandling, BlobV2Layout, OnMissing, OnTypeMismatch, Schema, format_field_path_minimal,
};
use lance_core::memory::cgroup_memory_limit_bytes;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_datafusion::exec::{
    ExecutionStatsCallback, ExecutionSummaryCounts, HardCapBatchSizeExec, LanceExecutionOptions,
    OneShotExec, collect_execution_metrics, new_session_context, new_session_context_with_runtime,
};
use lance_datafusion::spill::{
    materialize_stream, materialize_stream_with_reservation, reserved_batch_stream,
};
use lance_datafusion::utils::reader_to_stream;
use lance_table::format::Fragment;
use roaring::RoaringBitmap;

use super::fragment::{FileFragment, FragReadConfig, FragmentUpdateColumnsResult};
use super::hash_joiner::HashJoiner;
use super::join_representation::to_table_representation;
use super::merge_join::accounting::{expanded_key_bytes, merged_output_row_bytes};
use super::merge_join::spill::{
    build_stage6_runtime_env, maybe_trim_allocator_after_wide_chunk,
    release_new_fragment_data_files_page_cache, should_sync_dirty_page_cache,
};
use super::merge_join::{
    HASH_JOINER_ROW_OVERHEAD_BYTES, SplitRhsResult, cgroup_default_pool_size, encode_key_column,
    materialize_split_rhs_stream,
};
use super::updater::Updater;
use super::utils::SchemaAdapter;
use super::{UpdateJoinOptions, UpdateJoinStrategy, WriteParams, blob};
use budgeted_pool::BudgetedMemoryPool;
use late_materialize::{materialize_payloads_allowing_oversized_row, unique_column_name};
use skip_null::{interleave_skipping_nulls, null_mask, null_mask_allocation_bytes};

/// Row count used by scans, DataFusion operators, and the physical updater.
const EXECUTION_BATCH_SIZE: usize = 256;
/// Upper bound for the default merge reservation before adjusting for wide payloads.
const MAX_SORT_MERGE_RESERVATION: usize = 10 * 1024 * 1024;
/// Target byte limit for sort inputs. A single oversized row can exceed it.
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
/// Base name for the canonical `RowConverter`-encoded join key column.
const KEY_ROW_BASE: &str = "__lance_update_key_row";
/// Tracks the estimated hash build size and any prefetched batches replayed after fallback.
const HASH_UPDATE_MEMORY_CONSUMER: &str = "UpdateJoinHashTable";
/// Charges buffered stages and the join's upfront reservation to the caller's pool.
const MATERIALIZATION_MEMORY_CONSUMER: &str = "UpdateJoinMaterialization";

#[derive(Clone)]
pub(super) struct UpdateColumnsOptions {
    pub(super) execution_options: LanceExecutionOptions,
    pub(super) strategy: UpdateJoinStrategy,
    pub(super) max_hash_rows: usize,
    pub(super) max_hash_bytes: usize,
    pub(super) execution_batch_size: usize,
    pub(super) sort_spill_reservation_bytes: Option<usize>,
    pub(super) skip_null: bool,
    /// With no caller runtime, only the external plan creates a pool from `execution_options`.
    pub(super) runtime_env: Option<Arc<RuntimeEnv>>,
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
        Self::from_public_with_cgroup_limit(options, cgroup_memory_limit_bytes())
    }

    fn from_public_with_cgroup_limit(
        options: UpdateJoinOptions,
        cgroup_limit: Option<u64>,
    ) -> Self {
        let mut execution_options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: options.external_memory_pool_bytes(),
            max_temp_directory_size: options.max_temp_directory_bytes(),
            target_partition: Some(EXTERNAL_UPDATE_PARTITIONS),
            batch_size: Some(EXECUTION_BATCH_SIZE),
            ..Default::default()
        };
        let runtime_env = options.runtime_env().map(|runtime| {
            let Some(budget) = options.external_memory_pool_bytes() else {
                return Arc::clone(runtime);
            };
            let mut budgeted = runtime.as_ref().clone();
            budgeted.memory_pool = Arc::new(BudgetedMemoryPool::new(
                Arc::clone(&runtime.memory_pool),
                usize::try_from(budget).unwrap_or(usize::MAX),
            ));
            Arc::new(budgeted)
        });
        if let Some(runtime) = &runtime_env {
            execution_options.use_spilling = runtime.disk_manager.tmp_files_enabled();
            if let MemoryLimit::Finite(limit) = runtime.memory_pool.memory_limit() {
                execution_options.mem_pool_size = Some(limit as u64);
            }
        }
        let default_per_partition = cgroup_default_pool_size(cgroup_limit);
        let resolved_pool_size =
            execution_options.mem_pool_size_with_default(default_per_partition);
        execution_options.mem_pool_size = Some(resolved_pool_size);

        let max_hash_bytes = if options.has_explicit_hash_thresholds() {
            options.max_hash_bytes()
        } else if let Some(limit) = cgroup_limit {
            options
                .max_hash_bytes()
                .min(usize::try_from(limit / 4).unwrap_or(usize::MAX))
        } else {
            options.max_hash_bytes()
        };

        Self {
            execution_options,
            strategy: options.strategy(),
            max_hash_rows: options.max_hash_rows(),
            max_hash_bytes,
            execution_batch_size: EXECUTION_BATCH_SIZE,
            sort_spill_reservation_bytes: None,
            skip_null: options.skip_null(),
            runtime_env,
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
    /// A caller runtime reserves the estimated size of the batches and hash table.
    InMemory(
        Vec<RecordBatch>,
        RhsPreparationStats,
        Option<MemoryReservation>,
    ),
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
    /// Buffered stages and the join share this consumer when the caller supplies a pool.
    materialization_reservation: Option<MemoryReservation>,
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
    let mut prefetched_memory = RetainedBatchMemory::default();
    let mut projection_bytes = 0usize;
    let mut expanded_key_total = 0usize;
    let mut row_count = 0usize;
    let hash_reservation = options
        .runtime_env
        .as_ref()
        .filter(|_| options.strategy != UpdateJoinStrategy::SortMerge)
        .map(|runtime| {
            MemoryConsumer::new(HASH_UPDATE_MEMORY_CONSUMER).register(&runtime.memory_pool)
        });

    while let Some(batch) = unread.next().await {
        let batch = batch?;
        if batch.num_rows() == 0 {
            continue;
        }
        prefetched_memory.record_batch(&batch);
        // Estimate the joiner's projection and optional null masks using the full column count.
        projection_bytes += batch_reference_bytes(&batch);
        if options.skip_null {
            projection_bytes += batch.num_columns() * size_of::<Option<NullBuffer>>();
            projection_bytes += batch
                .columns()
                .iter()
                .map(|column| null_mask_allocation_bytes(column.as_ref()))
                .sum::<usize>();
        }
        expanded_key_total =
            expanded_key_total.saturating_add(expanded_key_bytes(batch.column(key_index).as_ref()));
        let next_row_count = row_count.checked_add(batch.num_rows());
        let estimated_bytes = next_row_count.and_then(|rows| {
            expanded_key_total
                .checked_mul(2)
                .and_then(|key_bytes| prefetched_memory.buffer_bytes().checked_add(key_bytes))
                .and_then(|buffer_bytes| {
                    rows.checked_mul(HASH_JOINER_ROW_OVERHEAD_BYTES)
                        .and_then(|row_bytes| buffer_bytes.checked_add(row_bytes))
                })
        });
        prefetched.push(batch);

        let mut is_within_limits = match options.strategy {
            UpdateJoinStrategy::Auto => next_row_count
                .zip(estimated_bytes)
                .map(|(rows, bytes)| rows <= options.max_hash_rows && bytes <= hash_byte_budget)
                .unwrap_or(false),
            UpdateJoinStrategy::Hash => true,
            UpdateJoinStrategy::SortMerge => false,
        };
        if is_within_limits && let Some(reservation) = &hash_reservation {
            let structure_bytes = prefetched_memory.total() - prefetched_memory.buffer_bytes();
            let hash_bytes = estimated_bytes
                .unwrap_or(usize::MAX)
                .saturating_add(structure_bytes)
                .saturating_add(projection_bytes);
            if let Err(error) = reservation.try_resize(hash_bytes) {
                if options.strategy == UpdateJoinStrategy::Hash {
                    return Err(error.into());
                }
                is_within_limits = false;
            }
        }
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
            let prefetched: SendableRecordBatchStream = match hash_reservation {
                Some(reservation) => {
                    // Replay keeps the previous grant if the full batch reservation fails.
                    let _ = reservation.try_resize(prefetched_memory.total());
                    reserved_batch_stream(schema.clone(), prefetched, reservation)
                }
                None => Box::pin(RecordBatchStreamAdapter::new(
                    schema.clone(),
                    stream::iter(prefetched.into_iter().map(Ok)),
                )),
            };
            let replay = prefetched.chain(unread);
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

    let estimated_bytes = expanded_key_total
        .checked_mul(2)
        .and_then(|key_bytes| prefetched_memory.buffer_bytes().checked_add(key_bytes))
        .and_then(|buffer_bytes| {
            row_count
                .checked_mul(HASH_JOINER_ROW_OVERHEAD_BYTES)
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
        hash_reservation,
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

    if right_reader.schema().field_with_name(right_on).is_err() {
        return Err(Error::invalid_input(format!(
            "Column {} does not exist in the right side fragment",
            right_on
        )));
    }
    let version = fragment
        .dataset()
        .manifest
        .data_storage_format
        .lance_file_format();
    let right_reader =
        to_table_representation(right_reader, fragment.schema(), left_on, right_on, version);
    let original_right_schema = right_reader.schema();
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
    // Arrow panics on a dictionary with more entries than its keys address when the filter
    // or the join below rebuilds the rows.
    let right_reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
        right_reader.map(|batch| batch.map(trim_batch_dictionaries)),
        right_schema.clone(),
    ));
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
        PreparedRhs::InMemory(batches, stats, hash_reservation) => {
            let pool_size =
                usize::try_from(options.execution_options.mem_pool_size()).unwrap_or(usize::MAX);
            let result = run_hash_update(
                fragment,
                batches,
                right_schema,
                left_on,
                right_on,
                write_schema,
                options.skip_null,
                pool_size,
                hash_reservation.map(Arc::new),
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
            let materialization_reservation = options.runtime_env.as_ref().map(|runtime| {
                MemoryConsumer::new(MATERIALIZATION_MEMORY_CONSUMER).register(&runtime.memory_pool)
            });
            let session_context = session_context.or_else(|| {
                options.runtime_env.map(|runtime| {
                    new_session_context_with_runtime(&options.execution_options, runtime)
                })
            });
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
                    materialization_reservation,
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

fn update_batch_budgets(pool_size: usize, constrained_memory: bool) -> (usize, usize) {
    if constrained_memory {
        let output_batch_budget = (pool_size / MATERIALIZATION_POOL_FRACTION).max(1);
        let lhs_read_budget = (output_batch_budget / 2).max(1);
        (output_batch_budget, lhs_read_budget)
    } else {
        // Under ample memory (>= 2 GiB cgroup and >= 256 MiB pool), use larger
        // streaming chunks (64-128 MiB) so multi-column object-store reads avoid
        // excessive small-range RTTs while still keeping peak memory far below
        // unbudgeted full-page reads.
        let ample_budget = (pool_size / 2).clamp(64 * 1024 * 1024, 128 * 1024 * 1024);
        (ample_budget, ample_budget)
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_hash_update(
    fragment: &FileFragment,
    batches: Vec<RecordBatch>,
    right_schema: SchemaRef,
    left_on: &str,
    right_on: &str,
    write_schema: Schema,
    skip_null: bool,
    pool_size: usize,
    reservation: Option<Arc<MemoryReservation>>,
) -> Result<FragmentUpdateColumnsResult> {
    let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
        batches.into_iter().map(Ok),
        right_schema,
    ));
    let joiner = Arc::new(
        HashJoiner::try_new_allow_duplicates(reader, right_on, reservation)
            .await?
            .with_skip_null(skip_null),
    );

    let sync_dirty = should_sync_dirty_page_cache(Some(pool_size));
    let (output_batch_budget, lhs_read_budget) = update_batch_budgets(pool_size, sync_dirty);
    let write_version = fragment
        .dataset()
        .manifest
        .data_storage_format
        .lance_file_format();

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
        .updater_with_read_budget(
            Some(&read_columns),
            Some((write_schema.clone(), fragment.schema().clone())),
            None,
            blob_context.blob_handling.clone(),
            write_version,
            Some(lhs_read_budget as u64),
            Some(pool_size as u64),
            Some(pool_size as u64),
        )
        .await?;
    if blob_context.has_blob_v2 {
        updater.allow_external_blob_outside_bases();
    }
    let fragment_id = fragment_id(fragment)?;
    let mut matched_offsets = RoaringBitmap::new();
    let mut fragment_bytes_written = 0usize;

    let result: Result<Fragment> = async {
        let is_legacy_v1 = updater.is_legacy_v1();
        let out_schema = joiner.out_schema().clone();
        let mut cached_blank_row_bytes: Option<usize> = None;

        while let Some(batch) = updater.next().await? {
            let batch = blob_context.transform_input(fragment, batch).await?;
            let live_rows = batch.num_rows();
            if live_rows == 0 {
                if is_legacy_v1 {
                    updater
                        .update(RecordBatch::new_empty(out_schema.clone()))
                        .await?;
                } else {
                    updater
                        .write_batch_chunk_bounded(
                            RecordBatch::new_empty(out_schema.clone()),
                            output_batch_budget,
                        )
                        .await?;
                    updater.finish_batch_chunks(output_batch_budget).await?;
                }
                continue;
            }

            let index_column = batch
                .column_by_name(left_on)
                .ok_or_else(|| {
                    Error::internal(format!("Updater did not return join key '{left_on}'"))
                })?
                .clone();

            let lhs_out_col_indices: Vec<usize> = out_schema
                .fields()
                .iter()
                .map(|f| batch.schema().index_of(f.name()))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let rhs_out_col_indices: Vec<usize> = (0..out_schema.fields().len()).collect();

            if is_legacy_v1 {
                // Guard against a narrow V1 row group being widened by a large matched RHS
                // value (including opposite-side wide columns under `skip_null`) OR by V1
                // deletion restoration (`BlankPolicy::Take` copies the first live output row
                // into every deleted slot in the row group).
                let indices = joiner.lookup_indices(index_column.clone())?;
                let null_index = joiner.batches().len();
                let v1_deleted_rows = updater.peek_next_deleted_count(live_rows as u32)? as usize;
                let mut estimated_output_bytes = 0usize;
                for (row_idx, &(batch_i, row_i)) in indices.iter().enumerate().take(live_rows) {
                    let rhs_sel = (batch_i < null_index).then(|| {
                        (
                            &joiner.batches()[batch_i],
                            rhs_out_col_indices.as_slice(),
                            row_i,
                        )
                    });
                    let row_bytes = merged_output_row_bytes(
                        &batch,
                        &lhs_out_col_indices,
                        row_idx,
                        rhs_sel,
                        skip_null,
                    );
                    estimated_output_bytes = estimated_output_bytes.saturating_add(row_bytes);
                    if row_idx == 0 && v1_deleted_rows > 0 {
                        estimated_output_bytes = estimated_output_bytes
                            .saturating_add(row_bytes.saturating_mul(v1_deleted_rows));
                    }
                    if estimated_output_bytes > pool_size {
                        return Err(Error::not_supported(format!(
                            "Legacy V1 row group update output (~{estimated_output_bytes} bytes \
                             for {live_rows} live + {v1_deleted_rows} restored deleted rows) \
                             exceeds memory budget {pool_size} bytes. Migrate the dataset to \
                             Lance V2 format to stream wide updates."
                        )));
                    }
                }
                let matched_rows: Vec<bool> =
                    indices.iter().map(|&(bi, _)| bi < null_index).collect();
                record_matched_addresses(&batch, &matched_rows, fragment_id, &mut matched_offsets);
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
                fragment_bytes_written =
                    fragment_bytes_written.saturating_add(updated_batch.get_array_memory_size());
                updater.update(updated_batch).await?;
                continue;
            }

            let indices = joiner.lookup_indices(index_column.clone())?;
            let null_index = joiner.batches().len();
            let row_addrs = batch
                .column_by_name(ROW_ADDR)
                .and_then(|array| array.as_any().downcast_ref::<UInt64Array>());

            let mut chunk_start = 0usize;
            let mut chunk_live_bytes = 0usize;
            let mut chunk_inter_deleted = 0usize;
            let mut prev_offset: Option<u32> = None;

            for row_idx in 0..live_rows {
                let (batch_i, row_i) = indices[row_idx];
                let rhs_sel = (batch_i < null_index).then(|| {
                    (
                        &joiner.batches()[batch_i],
                        rhs_out_col_indices.as_slice(),
                        row_i,
                    )
                });
                let row_bytes = merged_output_row_bytes(
                    &batch,
                    &lhs_out_col_indices,
                    row_idx,
                    rhs_sel,
                    skip_null,
                );
                let cur_offset = row_addrs
                    .filter(|a| !a.is_null(row_idx))
                    .map(|a| RowAddress::from(a.value(row_idx)).row_offset());
                let gap = match (prev_offset, cur_offset) {
                    (Some(prev), Some(cur)) => cur.saturating_sub(prev.saturating_add(1)) as usize,
                    _ => 0,
                };
                let flush_for_unknown_gap = gap > 0 && cached_blank_row_bytes.is_none();
                let est_blank_bytes = cached_blank_row_bytes.unwrap_or(0);
                let next_inter_deleted = chunk_inter_deleted.saturating_add(gap);
                let next_live_bytes = chunk_live_bytes.saturating_add(row_bytes);
                let next_total_bytes = next_live_bytes
                    .saturating_add(next_inter_deleted.saturating_mul(est_blank_bytes));

                if row_idx > chunk_start
                    && (flush_for_unknown_gap || next_total_bytes > output_batch_budget)
                {
                    let len = row_idx - chunk_start;
                    let batch_slice = batch.slice(chunk_start, len);
                    let key_slice = index_column.slice(chunk_start, len);
                    let matched_rows: Vec<bool> = indices[chunk_start..row_idx]
                        .iter()
                        .map(|&(bi, _)| bi < null_index)
                        .collect();
                    record_matched_addresses(
                        &batch_slice,
                        &matched_rows,
                        fragment_id,
                        &mut matched_offsets,
                    );
                    let (updated_chunk, updated_rows_each_column) = joiner
                        .collect_with_fallback(&batch_slice, key_slice, fragment.dataset())
                        .await?;
                    blob_context
                        .validate_updates(
                            &updated_chunk,
                            &matched_rows,
                            updated_rows_each_column.as_deref(),
                        )
                        .await?;
                    let chunk_bytes = updated_chunk.get_array_memory_size();
                    fragment_bytes_written = fragment_bytes_written.saturating_add(chunk_bytes);
                    if cached_blank_row_bytes.is_none() {
                        cached_blank_row_bytes =
                            Some(updater.estimate_blank_row_bytes(&updated_chunk)?);
                    }
                    updater
                        .write_batch_chunk_bounded(updated_chunk, output_batch_budget)
                        .await?;
                    maybe_trim_allocator_after_wide_chunk(
                        chunk_bytes.max(chunk_live_bytes),
                        output_batch_budget,
                    );
                    chunk_start = row_idx;
                    chunk_live_bytes = row_bytes;
                    chunk_inter_deleted = 0;
                    prev_offset = cur_offset;
                } else {
                    chunk_live_bytes = next_live_bytes;
                    chunk_inter_deleted = next_inter_deleted;
                    prev_offset = cur_offset;
                }
            }

            if chunk_start < live_rows {
                let len = live_rows - chunk_start;
                let batch_slice = if chunk_start == 0 {
                    batch.clone()
                } else {
                    batch.slice(chunk_start, len)
                };
                let key_slice = if chunk_start == 0 {
                    index_column.clone()
                } else {
                    index_column.slice(chunk_start, len)
                };
                let matched_rows: Vec<bool> = indices[chunk_start..live_rows]
                    .iter()
                    .map(|&(bi, _)| bi < null_index)
                    .collect();
                record_matched_addresses(
                    &batch_slice,
                    &matched_rows,
                    fragment_id,
                    &mut matched_offsets,
                );
                let (updated_chunk, updated_rows_each_column) = joiner
                    .collect_with_fallback(&batch_slice, key_slice, fragment.dataset())
                    .await?;
                blob_context
                    .validate_updates(
                        &updated_chunk,
                        &matched_rows,
                        updated_rows_each_column.as_deref(),
                    )
                    .await?;
                let chunk_bytes = updated_chunk.get_array_memory_size();
                fragment_bytes_written = fragment_bytes_written.saturating_add(chunk_bytes);
                if cached_blank_row_bytes.is_none() {
                    cached_blank_row_bytes =
                        Some(updater.estimate_blank_row_bytes(&updated_chunk)?);
                }
                updater
                    .write_batch_chunk_bounded(updated_chunk, output_batch_budget)
                    .await?;
                maybe_trim_allocator_after_wide_chunk(
                    chunk_bytes.max(chunk_live_bytes),
                    output_batch_budget,
                );
            }
            updater.finish_batch_chunks(output_batch_budget).await?;
        }

        updater.finish().await
    }
    .await;

    match result {
        Ok(updated_fragment) => {
            release_new_fragment_data_files_page_cache(
                fragment.dataset(),
                fragment,
                &updated_fragment,
                fragment_bytes_written,
                sync_dirty,
            )
            .await;
            finalize_update(updated_fragment, matched_offsets, &write_schema)
        }
        Err(err) => {
            updater.cleanup_unfinished_writer().await;
            Err(err)
        }
    }
}

fn record_matched_addresses(
    batch: &RecordBatch,
    matched_rows: &[bool],
    fragment_id: u32,
    matched_offsets: &mut RoaringBitmap,
) {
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
}

async fn run_external_update(
    fragment: &FileFragment,
    right_stream: SendableRecordBatchStream,
    left_on: &str,
    right_on: &str,
    write_schema: Schema,
    options: ExternalUpdateOptions,
) -> Result<FragmentUpdateColumnsResult> {
    let pool_size =
        usize::try_from(options.execution_options.mem_pool_size()).unwrap_or(usize::MAX);
    if !should_sync_dirty_page_cache(Some(pool_size)) {
        // Keep the caller's Tokio runtime for parallel spill and object-store I/O.
        return run_external_update_inner(
            fragment,
            right_stream,
            left_on,
            right_on,
            write_schema,
            options,
        )
        .await;
    }

    let owned_fragment = fragment.clone();
    let left_on = left_on.to_string();
    let right_on = right_on.to_string();
    run_isolated(async move {
        run_external_update_inner(
            &owned_fragment,
            right_stream,
            &left_on,
            &right_on,
            write_schema,
            options,
        )
        .await
    })
    .await
}

/// Keeps the single-partition pipeline on one Tokio worker under memory pressure.
///
/// Dropping a blocking task's handle detaches it. The oneshot lets the worker cancel
/// the update even while a background reader is blocked.
async fn run_isolated<T: Send + 'static>(
    update: impl Future<Output = Result<T>> + Send + 'static,
) -> Result<T> {
    let (cancel_on_drop, cancelled) = tokio::sync::oneshot::channel::<()>();
    let result = tokio::task::spawn_blocking(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(2)
            .enable_all()
            .build()
            .map_err(|err| {
                Error::internal(format!(
                    "Failed to build single-thread external update runtime: {err}"
                ))
            })?;
        let mut update = Box::pin(update);
        let result = rt.block_on(async {
            tokio::select! {
                biased;
                _ = cancelled => Err(Error::internal("External update was cancelled".to_string())),
                result = &mut update => result,
            }
        });
        // Drop outside `block_on` so multipart aborts use the caller's runtime.
        drop(update);
        result
    })
    .await
    .map_err(|err| Error::internal(format!("External update runtime task failed: {err}")))?;
    drop(cancel_on_drop);
    result
}

async fn run_external_update_inner(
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
        materialization_reservation,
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
    let materialization_memory_limit = (pool_size / MATERIALIZATION_POOL_FRACTION).max(1);
    let sync_dirty = should_sync_dirty_page_cache(Some(pool_size));
    let (output_batch_budget, lhs_read_budget) = update_batch_budgets(pool_size, sync_dirty);

    // Strategy selection has already prefetched update batches. Reject oversized V1
    // row groups before materializing the update stream or scanning fragment payloads.
    let mut v1_check_cols = write_schema
        .fields
        .iter()
        .map(|field| field.name.clone())
        .collect::<Vec<_>>();
    if !v1_check_cols.iter().any(|name| name == left_on) {
        v1_check_cols.push(left_on.to_string());
    }
    fragment
        .check_legacy_v1_update_budget(&v1_check_cols, pool_size as u64)
        .await?;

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
    let right_key_index = right_schema.index_of(right_on)?;
    let rhs_row_id_name = unique_column_name(&right_schema, RHS_ROW_ID_BASE);
    let key_row_name = unique_column_name(&right_schema, KEY_ROW_BASE);
    let payload_indices = write_schema
        .fields
        .iter()
        .map(|field| right_schema.index_of(&field.name))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let payload_schema = Arc::new(right_schema.project(&payload_indices)?);

    // Stage 2: Single-pass lazy slicing & split RHS materialization into narrow canonical
    // `RowConverter` keys + rolling payload spill files (eliminating the full-RHS re-read).
    let SplitRhsResult {
        narrow_keys,
        payloads,
        max_payload_row_bytes,
        narrow_metrics,
        payload_metrics,
    } = materialize_split_rhs_stream(
        right_stream,
        right_key_index,
        &payload_indices,
        key_row_name.clone(),
        rhs_row_id_name.clone(),
        task_context.runtime_env(),
        input_batch_cap,
        materialization_memory_limit,
        sync_dirty,
        materialization_reservation.as_ref(),
    )
    .await?;

    let narrow_right = narrow_keys.into_stream()?;

    // Stage 3: Sort narrow RHS encoded keys & deduplicate.
    let right_source = Arc::new(OneShotExec::new(narrow_right)) as Arc<dyn ExecutionPlan>;
    let sorted_right = sort_by_column(right_source, &key_row_name, input_batch_cap)?;
    let sorted_right_stream = sorted_right.execute(0, task_context.clone())?;
    let deduplicated_right = deduplicate_sorted_stream(sorted_right_stream, &key_row_name)?;
    // The join can hold a batch and its lookahead even after deduplication.
    let deduplicated_right = HardCapBatchSizeExec::new(
        Arc::new(OneShotExec::new(deduplicated_right)),
        (input_batch_cap / 4).max(1),
    )
    .execute(0, task_context.clone())?;
    let (deduplicated_right, largest_buffered_bytes) =
        track_largest_buffered_bytes(deduplicated_right, &key_row_name)?;
    let (deduplicated_right, right_materialization_metrics) = materialize_stage(
        deduplicated_right,
        task_context.runtime_env(),
        materialization_memory_limit,
        "materializing sorted update RHS",
        materialization_reservation.as_ref(),
    )
    .await?;

    // Stage 4/5: Narrow LHS key scan + canonical key encoding + SortMergeJoin.
    let left_stream = scan_left_encoded_keys(
        fragment,
        left_on,
        &key_row_name,
        execution_batch_size,
        input_batch_cap,
        pool_size,
    )
    .await?;
    let left_source = Arc::new(OneShotExec::new(left_stream)) as Arc<dyn ExecutionPlan>;
    let sorted_left = sort_by_column(left_source, &key_row_name, input_batch_cap)?;

    let (join_left, join_right, join_context, join_reservation) = match &materialization_reservation
    {
        Some(reservation) => {
            let is_right_spilled = right_materialization_metrics
                .clone_inner()
                .spill_count()
                .is_some_and(|count| count > 0);
            let reserved = reserve_join(
                reservation.new_empty(),
                *largest_buffered_bytes.lock().unwrap(),
                deduplicated_right,
                is_right_spilled,
                &state,
            )?;
            // The left sort keeps using the caller's pool.
            let left = sorted_left.execute(0, task_context.clone())?;
            let left = Arc::new(OneShotExec::new(left)) as Arc<dyn ExecutionPlan>;
            (
                left,
                reserved.right,
                reserved.context,
                Some(reserved.reservation),
            )
        }
        None => (
            sorted_left.clone(),
            deduplicated_right,
            task_context.clone(),
            None,
        ),
    };
    let left_key_index = join_left.schema().index_of(&key_row_name)?;
    let right_key_index = join_right.schema().index_of(&key_row_name)?;
    let left_column_count = join_left.schema().fields().len();
    let left_address_index = join_left.schema().index_of(ROW_ADDR)?;
    let right_row_id_index = join_right.schema().index_of(&rhs_row_id_name)?;
    let join = Arc::new(SortMergeJoinExec::try_new(
        join_left,
        Arc::new(OneShotExec::new(join_right)),
        vec![(
            Arc::new(Column::new(&key_row_name, left_key_index)) as Arc<dyn PhysicalExpr>,
            Arc::new(Column::new(&key_row_name, right_key_index)) as Arc<dyn PhysicalExpr>,
        )],
        None,
        JoinType::Inner,
        vec![SortOptions {
            descending: false,
            nulls_first: true,
        }],
        NullEquality::NullEqualsNull,
    )?);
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
    let projected_patch_mappings = Arc::new(ProjectionExec::try_new(
        patch_mapping_projection,
        join.clone(),
    )?) as Arc<dyn ExecutionPlan>;
    let capped_patch_mappings =
        HardCapBatchSizeExec::new(projected_patch_mappings, input_batch_cap);
    let unsorted_patch_mappings = capped_patch_mappings.execute(0, join_context)?;
    let (unsorted_patch_mappings, patch_materialization_metrics) = materialize_stage(
        unsorted_patch_mappings,
        task_context.runtime_env(),
        materialization_memory_limit,
        "materializing unsorted update patch mappings",
        materialization_reservation.as_ref(),
    )
    .await?;
    if join_reservation.is_some() {
        debug_assert_eq!(
            join.metrics().and_then(|metrics| metrics.spill_count()),
            Some(0),
            "the join outgrew its reservation"
        );
    }
    drop(join_reservation);
    let unsorted_patch_mappings =
        Arc::new(OneShotExec::new(unsorted_patch_mappings)) as Arc<dyn ExecutionPlan>;
    let sorted_patch_mappings =
        sort_by_column(unsorted_patch_mappings, &rhs_row_id_name, input_batch_cap)?;
    let sorted_patch_mapping_stream = sorted_patch_mappings.execute(0, task_context.clone())?;
    let (sorted_patch_mapping_stream, patch_mapping_materialization_metrics) = materialize_stage(
        sorted_patch_mapping_stream,
        task_context.runtime_env(),
        materialization_memory_limit,
        "materializing RHS-row-ordered update patch mappings",
        materialization_reservation.as_ref(),
    )
    .await?;

    // Stage 6: Late payload materialization (allowing single rows wider than a slice) +
    // byte-derived ROW_ADDR sort with per-file page-cache eviction.
    let patches = materialize_payloads_allowing_oversized_row(
        sorted_patch_mapping_stream,
        payloads.into_stream()?,
        &rhs_row_id_name,
        payload_schema,
        materialization_memory_limit,
        materialization_reservation
            .as_ref()
            .map(MemoryReservation::new_empty),
    )?;

    let wide_sort_output_budget = (materialization_memory_limit / 2).max(1);
    let wide_sort_batch_size =
        (wide_sort_output_budget / max_payload_row_bytes.max(1)).clamp(1, execution_batch_size);
    let mut wide_sort_state = session.state();
    // A larger upfront request for wide rows can exceed a sort's share of a caller's pool.
    let wide_sort_reservation = sort_spill_reservation_bytes.max(
        if max_payload_row_bytes >= 64 * 1024 && materialization_reservation.is_none() {
            (pool_size / 2)
                .min(
                    pool_size
                        .saturating_sub(max_payload_row_bytes)
                        .max(pool_size / MATERIALIZATION_POOL_FRACTION),
                )
                .max(1)
        } else {
            sort_spill_reservation_bytes
        },
    );
    wide_sort_state
        .config_mut()
        .options_mut()
        .execution
        .sort_spill_reservation_bytes = wide_sort_reservation;
    wide_sort_state
        .config_mut()
        .options_mut()
        .execution
        .batch_size = ConfigNonZeroUsize::try_new(wide_sort_batch_size).map_err(|_| {
        Error::internal(format!(
            "Derived wide_sort_batch_size must be greater than zero, got {wide_sort_batch_size}"
        ))
    })?;
    let flush_interval_bytes =
        materialization_memory_limit.clamp(16 * 1024 * 1024, 32 * 1024 * 1024);
    let stage6_runtime = if sync_dirty {
        build_stage6_runtime_env(
            &task_context.runtime_env(),
            flush_interval_bytes,
            sync_dirty,
        )?
    } else {
        task_context.runtime_env()
    };
    let wide_sort_task_context = SessionStateBuilder::new_from_existing(wide_sort_state)
        .with_runtime_env(stage6_runtime)
        .build()
        .task_ctx();

    let unsorted_patches = Arc::new(OneShotExec::new(patches)) as Arc<dyn ExecutionPlan>;
    let sorted_patches = sort_by_column(unsorted_patches, ROW_ADDR, input_batch_cap)?;
    let patch_stream = sorted_patches.execute(0, wide_sort_task_context)?;

    // Stage 7: Bounded LHS Updater + streaming SortedPatchCursor merge.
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
    let write_version = fragment
        .dataset()
        .manifest
        .data_storage_format
        .lance_file_format();
    let blob_context =
        BlobUpdateContext::try_new(fragment, &update_projection, &write_schema).await?;
    let mut updater = fragment
        .updater_with_read_budget(
            Some(&update_projection),
            Some((write_schema.clone(), fragment.schema().clone())),
            Some(u32::try_from(execution_batch_size).map_err(|_| {
                Error::invalid_input(format!(
                    "UpdateColumnsOptions.execution_batch_size exceeds u32: {execution_batch_size}"
                ))
            })?),
            blob_context.blob_handling.clone(),
            write_version,
            Some(lhs_read_budget as u64),
            // The V1 row-group budget was checked before materialization.
            None,
            Some(pool_size as u64),
        )
        .await?;
    if blob_context.has_blob_v2 {
        updater.allow_external_blob_outside_bases();
    }
    let mut matched_offsets = RoaringBitmap::new();
    let mut fragment_bytes_written = 0usize;

    let write_result: Result<Fragment> = async {
        let is_legacy_v1 = updater.is_legacy_v1();
        let mut cached_blank_row_bytes: Option<usize> = None;

        while let Some(batch) = updater.next().await? {
            let batch = blob_context.transform_input(fragment, batch).await?;
            if is_legacy_v1 {
                let v1_deleted_rows =
                    updater.peek_next_deleted_count(batch.num_rows() as u32)? as usize;
                let (updated_batch, matched_rows, updated_rows_each_column) = patch_cursor
                    .merge_batch(&batch, &mut matched_offsets, pool_size, v1_deleted_rows)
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
                fragment_bytes_written =
                    fragment_bytes_written.saturating_add(updated_batch.get_array_memory_size());
                updater.update(updated_batch).await?;
            } else {
                patch_cursor
                    .stream_merge_batch_bounded(
                        &batch,
                        &mut matched_offsets,
                        &mut updater,
                        &blob_context,
                        fragment.dataset(),
                        output_batch_budget,
                        &mut cached_blank_row_bytes,
                        &mut fragment_bytes_written,
                    )
                    .await?;
            }
        }
        patch_cursor.ensure_exhausted()?;
        updater.finish().await
    }
    .await;

    let updated_fragment = match write_result {
        Ok(updated_fragment) => {
            release_new_fragment_data_files_page_cache(
                fragment.dataset(),
                fragment,
                &updated_fragment,
                fragment_bytes_written,
                sync_dirty,
            )
            .await;
            updated_fragment
        }
        Err(err) => {
            updater.cleanup_unfinished_writer().await;
            return Err(err);
        }
    };

    if let Some(callback) = execution_options.execution_stats_callback.as_ref() {
        let mut counts = ExecutionSummaryCounts::default();
        record_strategy_selection(&mut counts, "sort_merge", preparation_stats);
        // Report both halves of the RHS split under the same materialization stage.
        collect_metric_set(&narrow_metrics, &mut counts, "rhs_payload_materialization");
        collect_metric_set(&payload_metrics, &mut counts, "rhs_payload_materialization");
        collect_execution_metrics(sorted_right.as_ref(), &mut counts);
        collect_spill_metrics(sorted_right.as_ref(), &mut counts, "rhs_sort");
        collect_metric_set(
            &right_materialization_metrics,
            &mut counts,
            "rhs_materialization",
        );
        collect_execution_metrics(&capped_patch_mappings, &mut counts);
        collect_spill_metrics(&capped_patch_mappings, &mut counts, "join_pipeline");
        if materialization_reservation.is_some() {
            // The reserved join reads the left sort as a stream, so its plan omits the sort.
            collect_execution_metrics(sorted_left.as_ref(), &mut counts);
            collect_spill_metrics(sorted_left.as_ref(), &mut counts, "join_pipeline");
        }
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

    finalize_update(updated_fragment, matched_offsets, &write_schema)
}

/// Two largest RHS batch charges, including space for the join's lookahead.
type LargestBufferedBytes = [usize; 2];

struct ReservedJoin {
    right: SendableRecordBatchStream,
    context: Arc<TaskContext>,
    /// Must outlive the join's execution.
    reservation: MemoryReservation,
}

/// Reserves the estimated buffering cost in the caller's pool before starting the join.
///
/// After a refused allocation, `SortMergeJoinExec` can spill the batch and still
/// charge its keys with infallible `grow`. Isolate those charges in a private pool.
fn reserve_join(
    reservation: MemoryReservation,
    largest_buffered_bytes: LargestBufferedBytes,
    right: SendableRecordBatchStream,
    is_right_spilled: bool,
    state: &SessionState,
) -> Result<ReservedJoin> {
    // Two buffers for the key, counted twice, and one for the ordinal, each rounded up to 64 bytes.
    const MAX_COPY_PADDING: usize = 5 * 64;
    let (right, padding) = if is_right_spilled {
        // IPC buffers can share an allocation that the join counts once per buffer.
        let schema = right.schema();
        let copied = right.map(|batch| Ok(deep_copy_batch(&batch?)?));
        (
            Box::pin(RecordBatchStreamAdapter::new(schema, copied)) as SendableRecordBatchStream,
            MAX_COPY_PADDING,
        )
    } else {
        (right, 0)
    };
    let bytes = largest_buffered_bytes
        .iter()
        .filter(|bytes| **bytes > 0)
        .map(|bytes| bytes + padding)
        .sum();
    reservation.try_resize(bytes)?;
    // Rebuilding the runtime can overwrite concurrent changes to shared cache limits.
    let mut runtime = RuntimeEnv::clone(state.runtime_env());
    runtime.memory_pool = Arc::new(GreedyMemoryPool::new(bytes));
    let context = Arc::new(TaskContext::from(state).with_runtime(Arc::new(runtime)));
    Ok(ReservedJoin {
        right,
        context,
        reservation,
    })
}

/// Tracks the two largest estimated batch charges as materialization consumes the stream.
fn track_largest_buffered_bytes(
    input: SendableRecordBatchStream,
    key_name: &str,
) -> Result<(SendableRecordBatchStream, Arc<Mutex<LargestBufferedBytes>>)> {
    let largest = Arc::new(Mutex::new(LargestBufferedBytes::default()));
    let schema = input.schema();
    let key_index = schema.index_of(key_name)?;
    let tracked = input.inspect_ok({
        let largest = largest.clone();
        move |batch| {
            // DataFusion's BufferedBatch charges the batch, its keys again and per-row state.
            let bytes = batch.get_array_memory_size()
                + batch.column(key_index).get_array_memory_size()
                + batch.num_rows().next_power_of_two() * size_of::<usize>()
                + size_of::<std::ops::Range<usize>>()
                + size_of::<usize>();
            let mut largest = largest.lock().unwrap();
            let [first, second] = *largest;
            *largest = [first.max(bytes), second.max(bytes.min(first))];
        }
    });
    Ok((
        Box::pin(RecordBatchStreamAdapter::new(schema, tracked)),
        largest,
    ))
}

/// Materializes one stage, reserving its in-memory batches when `reservation` is present.
async fn materialize_stage(
    source: SendableRecordBatchStream,
    runtime: Arc<RuntimeEnv>,
    memory_limit: usize,
    description: &str,
    reservation: Option<&MemoryReservation>,
) -> Result<(SendableRecordBatchStream, ExecutionPlanMetricsSet)> {
    let materialized = match reservation {
        Some(reservation) => {
            materialize_stream_with_reservation(
                source,
                runtime,
                memory_limit,
                description,
                reservation.new_empty(),
            )
            .await?
        }
        None => materialize_stream(source, runtime, memory_limit, description).await?,
    };
    Ok(materialized)
}

async fn scan_left_encoded_keys(
    fragment: &FileFragment,
    left_on: &str,
    key_row_name: &str,
    execution_batch_size: usize,
    input_batch_cap: usize,
    pool_size: usize,
) -> Result<SendableRecordBatchStream> {
    let with_row_id = left_on == ROW_ID;
    let read_schema = if left_on == ROW_ADDR || with_row_id {
        Schema::default()
    } else {
        fragment
            .schema()
            .project(&[format_field_path_minimal(&[left_on])])?
    };
    let batch_size_bytes_cap = u64::try_from(input_batch_cap).unwrap_or(u64::MAX);
    let mut file_reader_options = fragment
        .dataset()
        .file_reader_options()
        .cloned()
        .unwrap_or_default();
    file_reader_options.batch_size_bytes = Some(
        file_reader_options
            .batch_size_bytes
            .map_or(batch_size_bytes_cap, |existing| {
                existing.min(batch_size_bytes_cap)
            }),
    );
    let read_config = FragReadConfig::default()
        .with_row_address(true)
        .with_row_id(with_row_id)
        .with_file_reader_options(file_reader_options);
    let reader = fragment
        .open_with_v20_codec_pool_budget(&read_schema, read_config, Some(pool_size as u64))
        .await?;
    let batch_size = u32::try_from(execution_batch_size).map_err(|_| {
        Error::invalid_input(format!(
            "UpdateColumnsOptions.execution_batch_size exceeds u32: {execution_batch_size}"
        ))
    })?;
    let left_stream = reader.read_all(batch_size).await?.buffered(1);
    let out_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new(key_row_name, DataType::LargeBinary, false),
        ArrowField::new(ROW_ADDR, DataType::UInt64, true),
    ]));
    let out_schema_clone = out_schema.clone();
    let left_on_owned = left_on.to_string();
    let mapped = left_stream.map(move |batch| {
        let batch = batch.map_err(|err| DataFusionError::External(Box::new(err)))?;
        let key_col = batch.column_by_name(&left_on_owned).ok_or_else(|| {
            DataFusionError::External(Box::new(Error::internal(format!(
                "Left key scan missing join column '{left_on_owned}'"
            ))))
        })?;
        let addr_col = batch.column_by_name(ROW_ADDR).ok_or_else(|| {
            DataFusionError::External(Box::new(Error::internal(format!(
                "Left key scan missing '{ROW_ADDR}'"
            ))))
        })?;
        let encoded =
            encode_key_column(key_col).map_err(|err| DataFusionError::External(Box::new(err)))?;
        Ok(RecordBatch::try_new(
            out_schema_clone.clone(),
            vec![encoded, addr_col.clone()],
        )?)
    });
    Ok(Box::pin(RecordBatchStreamAdapter::new(out_schema, mapped)))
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
        v1_output_budget: usize,
        v1_deleted_rows: usize,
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
        let payload_col_indices: Vec<usize> = (0..self.payload_schema.fields().len()).collect();
        let mut retained_source_bytes = original_payload.get_array_memory_size();
        let mut estimated_output_bytes = 0usize;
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

            let mut matched_source: Option<(usize, usize)> = None;
            if let Some(patch_batch) = self.current_batch.as_ref() {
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
                if patch_value == original_value {
                    let source_index = match local_patch_source {
                        Some((batch_id, source_index)) if batch_id == self.current_batch_id => {
                            source_index
                        }
                        _ => {
                            let payload_indices =
                                (1..patch_batch.num_columns()).collect::<Vec<_>>();
                            let payload = patch_batch.project(&payload_indices)?;
                            retained_source_bytes = retained_source_bytes
                                .saturating_add(payload.get_array_memory_size());
                            if retained_source_bytes > v1_output_budget {
                                return Err(Error::not_supported(format!(
                                    "Legacy V1 row group patch sources (~{retained_source_bytes} bytes) \
                                     exceed memory budget {v1_output_budget} bytes. Migrate the dataset to \
                                     Lance V2 format to stream wide updates."
                                )));
                            }
                            source_batches.push(payload);
                            let source_index = source_batches.len() - 1;
                            local_patch_source = Some((self.current_batch_id, source_index));
                            source_index
                        }
                    };
                    matched_source = Some((source_index, self.current_position));
                }
            }

            let out_row_bytes = merged_output_row_bytes(
                &source_batches[0],
                &payload_col_indices,
                row_index,
                matched_source
                    .map(|(si, pos)| (&source_batches[si], payload_col_indices.as_slice(), pos)),
                self.skip_null,
            );
            estimated_output_bytes = estimated_output_bytes.saturating_add(out_row_bytes);
            if row_index == 0 && v1_deleted_rows > 0 {
                // Legacy V1 deletion restoration (`BlankPolicy::Take`) copies live output
                // row 0 into every deleted slot in the row group.
                estimated_output_bytes = estimated_output_bytes
                    .saturating_add(out_row_bytes.saturating_mul(v1_deleted_rows));
            }
            if estimated_output_bytes > v1_output_budget {
                return Err(Error::not_supported(format!(
                    "Legacy V1 row group update output (~{estimated_output_bytes} bytes for {} \
                     live + {v1_deleted_rows} restored deleted rows) exceeds memory budget \
                     {v1_output_budget} bytes. Migrate the dataset to Lance V2 format to stream \
                     wide updates.",
                    original.num_rows()
                )));
            }

            if let Some((source_index, patch_pos)) = matched_source {
                indices.push((source_index, patch_pos));
                matched_rows.push(true);
                matched_offsets.insert(original_address.row_offset());
                self.current_position += 1;
                if self.current_position == self.current_batch.as_ref().unwrap().num_rows() {
                    self.load_next_batch().await?;
                    local_patch_source = None;
                }
            } else {
                indices.push((0, row_index));
                matched_rows.push(false);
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

    /// Streaming bounded-memory V2 merge of one LHS `Updater` batch against the sorted
    /// patch stream, emitting sub-chunks within `output_batch_budget` directly into
    /// `updater.write_batch_chunk_bounded` + `updater.finish_batch_chunks`.
    #[allow(clippy::too_many_arguments)]
    async fn stream_merge_batch_bounded(
        &mut self,
        original: &RecordBatch,
        matched_offsets: &mut RoaringBitmap,
        updater: &mut Updater,
        blob_context: &BlobUpdateContext,
        dataset: &super::Dataset,
        output_batch_budget: usize,
        cached_blank_row_bytes: &mut Option<usize>,
        fragment_bytes_written: &mut usize,
    ) -> Result<()> {
        let live_rows = original.num_rows();
        if live_rows == 0 {
            updater
                .write_batch_chunk_bounded(
                    RecordBatch::new_empty(self.payload_schema.clone()),
                    output_batch_budget,
                )
                .await?;
            updater.finish_batch_chunks(output_batch_budget).await?;
            return Ok(());
        }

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

        // Buffer per-chunk patch sources (source 0 is set to `original_payload.slice(chunk_start, len)`
        // right before flushing so `interleave_skipping_nulls` always gets a 0-based fallback batch
        // whose length matches `indices.len()`).
        let mut chunk_start = 0usize;
        let mut patch_sources: Vec<RecordBatch> = Vec::new();
        let mut indices: Vec<(usize, usize)> = Vec::new();
        let mut matched_rows: Vec<bool> = Vec::new();
        let mut local_patch_source: Option<(u64, usize)> = None;
        let mut chunk_live_bytes = 0usize;
        let mut chunk_inter_deleted = 0usize;
        let mut prev_offset: Option<u32> = None;

        macro_rules! flush_chunk {
            ($end_row:expr) => {{
                let chunk_len = $end_row - chunk_start;
                debug_assert_eq!(chunk_len, indices.len());
                let mut source_batches = Vec::with_capacity(patch_sources.len() + 1);
                source_batches.push(if chunk_start == 0 && chunk_len == live_rows {
                    original_payload.clone()
                } else {
                    original_payload.slice(chunk_start, chunk_len)
                });
                source_batches.extend(patch_sources.drain(..));
                let (merged, updated_rows_each_column) = if self.skip_null {
                    let (merged, updated_cols) =
                        interleave_skipping_nulls(&source_batches, &indices)?;
                    (merged, Some(updated_cols))
                } else {
                    (interleave_batches(&source_batches, &indices)?, None)
                };
                drop(source_batches);
                for (field, column) in merged.schema().fields().iter().zip(merged.columns()) {
                    HashJoiner::check_lance_support_null(field.name(), column, dataset)?;
                }
                blob_context
                    .validate_updates(&merged, &matched_rows, updated_rows_each_column.as_deref())
                    .await?;
                let chunk_bytes = merged.get_array_memory_size();
                *fragment_bytes_written = fragment_bytes_written.saturating_add(chunk_bytes);
                if cached_blank_row_bytes.is_none() {
                    *cached_blank_row_bytes = Some(updater.estimate_blank_row_bytes(&merged)?);
                }
                updater
                    .write_batch_chunk_bounded(merged, output_batch_budget)
                    .await?;
                maybe_trim_allocator_after_wide_chunk(
                    chunk_bytes.max(chunk_live_bytes),
                    output_batch_budget,
                );
                indices.clear();
                matched_rows.clear();
                local_patch_source = None;
                chunk_start = $end_row;
            }};
        }

        let lhs_col_indices: Vec<usize> = (0..original_payload.num_columns()).collect();
        let rhs_col_indices: Vec<usize> = (1..=original_payload.num_columns()).collect();

        for row_index in 0..live_rows {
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

            let cur_offset = original_address.row_offset();
            let gap = prev_offset
                .map(|prev| cur_offset.saturating_sub(prev.saturating_add(1)) as usize)
                .unwrap_or(0);

            // Check whether current patch matches this live row.
            let is_match = if let Some(patch_batch) = self.current_batch.as_ref() {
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
                patch_value == original_value
            } else {
                false
            };

            let row_bytes = merged_output_row_bytes(
                &original_payload,
                &lhs_col_indices,
                row_index,
                is_match.then(|| {
                    (
                        self.current_batch.as_ref().unwrap(),
                        rhs_col_indices.as_slice(),
                        self.current_position,
                    )
                }),
                self.skip_null,
            );

            let flush_for_unknown_gap = gap > 0 && cached_blank_row_bytes.is_none();
            let est_blank_bytes = cached_blank_row_bytes.unwrap_or(0);
            let next_inter_deleted = chunk_inter_deleted.saturating_add(gap);
            let next_live_bytes = chunk_live_bytes.saturating_add(row_bytes);
            let next_total_bytes =
                next_live_bytes.saturating_add(next_inter_deleted.saturating_mul(est_blank_bytes));

            if !indices.is_empty()
                && (flush_for_unknown_gap || next_total_bytes > output_batch_budget)
            {
                flush_chunk!(row_index);
                chunk_live_bytes = row_bytes;
                chunk_inter_deleted = 0;
            } else {
                chunk_live_bytes = next_live_bytes;
                chunk_inter_deleted = next_inter_deleted;
            }
            prev_offset = Some(cur_offset);

            if !is_match {
                indices.push((0, row_index - chunk_start));
                matched_rows.push(false);
            } else {
                let patch_batch = self.current_batch.as_ref().unwrap();
                let source_index = match local_patch_source {
                    Some((batch_id, source_index)) if batch_id == self.current_batch_id => {
                        source_index
                    }
                    _ => {
                        let payload_indices = (1..patch_batch.num_columns()).collect::<Vec<_>>();
                        let payload = patch_batch.project(&payload_indices)?;
                        patch_sources.push(payload);
                        // Offset by +1 because source 0 is `original_payload.slice(...)`.
                        let source_index = patch_sources.len();
                        local_patch_source = Some((self.current_batch_id, source_index));
                        source_index
                    }
                };
                indices.push((source_index, self.current_position));
                matched_rows.push(true);
                matched_offsets.insert(cur_offset);
                self.current_position += 1;
                if self.current_position == patch_batch.num_rows() {
                    self.load_next_batch().await?;
                    local_patch_source = None;
                }
            }
        }

        if !indices.is_empty() {
            flush_chunk!(live_rows);
            let _ = (&local_patch_source, chunk_start);
        }
        updater.finish_batch_chunks(output_batch_budget).await?;
        Ok(())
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
mod tests;
