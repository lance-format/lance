// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared crate-internal helpers for external sort-merge joins in
//! [`super::super::update_join`] and [`super`].

use std::sync::Arc;

use arrow_array::{Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema, SchemaRef, SortOptions};
use datafusion::common::{JoinType, NullEquality, config::ConfigNonZeroUsize};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::context::SessionContext;
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::execution::{SendableRecordBatchStream, SessionStateBuilder, TaskContext};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricValue};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{ExecutionPlan, Partitioning};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::{PhysicalExpr, PhysicalSortExpr};
use datafusion_physical_plan::joins::SortMergeJoinExec;
use futures::{Stream, StreamExt};
use lance_core::datatypes::Schema;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_datafusion::exec::{
    ExecutionStatsCallback, ExecutionSummaryCounts, HardCapBatchSizeExec,
};

use super::super::fragment::FileFragment;
use super::encode_key_column;
use super::spill::build_stage6_runtime_env;

/// Row count used by scans, DataFusion operators, and the fragment updater.
pub(in crate::dataset) const EXECUTION_BATCH_SIZE: usize = 256;
/// Upper bound for each sort's non-spillable merge reservation before wide-payload tuning.
pub(in crate::dataset) const MAX_SORT_MERGE_RESERVATION: usize = 10 * 1024 * 1024;
/// Target byte cap for lazily split RHS slices and narrow sort batches.
pub(in crate::dataset) const MAX_INPUT_BATCH_BYTES: usize = 25 * 1024 * 1024;
/// Fraction of the external pool allocated to one input slice, materialized stage, or output chunk.
pub(in crate::dataset) const POOL_SLICE_FRACTION: usize = 8;
/// Single partition keeps global `ROW_ADDR` ordering and predictable pool sizing.
pub(in crate::dataset) const EXTERNAL_JOIN_PARTITIONS: usize = 1;

/// Identifies which external join pipeline owns shared metrics and diagnostic messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::dataset) enum ExternalJoinKind {
    Update,
    Merge,
}

impl ExternalJoinKind {
    fn metric_prefix(self) -> &'static str {
        match self {
            Self::Update => "update_join",
            Self::Merge => "merge_join",
        }
    }

    fn runtime_label(self) -> &'static str {
        match self {
            Self::Update => "update",
            Self::Merge => "merge",
        }
    }

    fn patch_label(self) -> &'static str {
        match self {
            Self::Update => "Sorted patch",
            Self::Merge => "Sorted merge patch",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::dataset) struct RhsPreparationStats {
    pub(in crate::dataset) rows_at_selection: usize,
    pub(in crate::dataset) estimated_bytes_at_selection: usize,
}

pub(in crate::dataset) fn validate_key_types(
    left_schema: &Schema,
    left_on: &str,
    right_schema: &ArrowSchema,
    right_on: &str,
    kind: ExternalJoinKind,
) -> Result<()> {
    let right_type = right_schema.field_with_name(right_on)?.data_type();
    let left_type = match left_on {
        ROW_ID | ROW_ADDR => DataType::UInt64,
        _ => match kind {
            ExternalJoinKind::Update => left_schema
                .fields
                .iter()
                .find(|f| f.name == left_on)
                .ok_or_else(|| Error::invalid_input(format!("Column {left_on} does not exist")))?
                .data_type(),
            ExternalJoinKind::Merge => {
                let field = left_schema.field(left_on).ok_or_else(|| {
                    Error::invalid_input(format!("Column {left_on} does not exist"))
                })?;
                if field.is_blob() && right_type == &DataType::LargeBinary {
                    DataType::LargeBinary
                } else {
                    field.data_type()
                }
            }
        },
    };
    if &left_type != right_type {
        return Err(Error::invalid_input(match kind {
            ExternalJoinKind::Update => format!(
                "Join key type mismatch: left key '{left_on}' has type {left_type}, but right key '{right_on}' has type {right_type}"
            ),
            ExternalJoinKind::Merge => {
                format!("Index column type mismatch: expected {right_type}, got {left_type}")
            }
        }));
    }
    Ok(())
}

pub(in crate::dataset) fn external_input_batch_cap(pool_size: usize) -> usize {
    MAX_INPUT_BATCH_BYTES
        .min(pool_size / POOL_SLICE_FRACTION)
        .max(1)
}

pub(in crate::dataset) fn fragment_id(fragment: &FileFragment) -> Result<u32> {
    u32::try_from(fragment.metadata().id).map_err(|_| {
        Error::invalid_input(format!(
            "Fragment id {} does not fit RowAddress fragment id",
            fragment.metadata().id
        ))
    })
}

/// Builds an isolated single-thread Tokio runtime (at most 2 blocking threads) so external
/// sort-merge allocations remain concentrated in 1–2 allocator arenas.
///
/// Each caller preserves its own cancellation and cleanup lifecycle around this runtime.
pub(in crate::dataset) fn build_isolated_runtime(
    kind: ExternalJoinKind,
) -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(2)
        .enable_all()
        .build()
        .map_err(|err| {
            Error::internal(format!(
                "Failed to build single-thread external {} runtime: {err}",
                kind.runtime_label()
            ))
        })
}

/// Wraps a raw `(left_on, _rowaddr)` stream into canonical `RowConverter`-encoded keys paired
/// with `_rowaddr`.
pub(in crate::dataset) fn encode_left_key_stream<S>(
    raw_stream: S,
    left_on: &str,
    key_row_name: &str,
    addr_field: ArrowField,
) -> SendableRecordBatchStream
where
    S: Stream<Item = DataFusionResult<RecordBatch>> + Send + 'static,
{
    let out_schema: SchemaRef = Arc::new(ArrowSchema::new(vec![
        ArrowField::new(key_row_name, DataType::LargeBinary, false),
        addr_field,
    ]));
    let out_schema_clone = out_schema.clone();
    let left_on_owned = left_on.to_string();
    let mapped = raw_stream.map(move |batch| {
        let batch = batch?;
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
    Box::pin(RecordBatchStreamAdapter::new(out_schema, mapped))
}

pub(in crate::dataset) fn sort_by_column(
    input: Arc<dyn ExecutionPlan>,
    column_name: &str,
    input_batch_cap: usize,
    partitions: usize,
) -> Result<Arc<dyn ExecutionPlan>> {
    let capped = Arc::new(HardCapBatchSizeExec::new(
        input,
        (input_batch_cap / partitions).max(1),
    ));
    let column_index = capped.schema().index_of(column_name)?;
    let sort_expression = PhysicalSortExpr {
        expr: Arc::new(Column::new(column_name, column_index)),
        options: SortOptions {
            descending: false,
            nulls_first: true,
        },
    };
    if partitions == 1 {
        return Ok(Arc::new(SortExec::new([sort_expression].into(), capped)));
    }
    let repartition = Arc::new(RepartitionExec::try_new(
        capped,
        Partitioning::RoundRobinBatch(partitions),
    )?);
    // Repartitioning coalesces its input again; restore the per-sorter byte cap
    // before those batches reserve memory in the shared spill pool.
    let repartition = Arc::new(HardCapBatchSizeExec::new(
        repartition,
        (input_batch_cap / partitions).max(1),
    ));
    let sorted = Arc::new(
        SortExec::new([sort_expression.clone()].into(), repartition)
            .with_preserve_partitioning(true),
    );
    let merged = Arc::new(SortPreservingMergeExec::new(
        [sort_expression].into(),
        sorted,
    ));
    Ok(Arc::new(HardCapBatchSizeExec::new(merged, input_batch_cap)))
}

/// Builds the inner `SortMergeJoinExec` -> `(ROW_ADDR, rhs_row_id)` projection -> by-value
/// `HardCapBatchSizeExec` pipeline shared by external update and merge joins.
pub(in crate::dataset) fn build_patch_mapping_plan(
    join_left: Arc<dyn ExecutionPlan>,
    join_right: Arc<dyn ExecutionPlan>,
    key_row_name: &str,
    rhs_row_id_name: &str,
    input_batch_cap: usize,
) -> Result<(Arc<SortMergeJoinExec>, HardCapBatchSizeExec)> {
    let left_key_index = join_left.schema().index_of(key_row_name)?;
    let right_key_index = join_right.schema().index_of(key_row_name)?;
    let left_column_count = join_left.schema().fields().len();
    let left_address_index = join_left.schema().index_of(ROW_ADDR)?;
    let right_row_id_index = join_right.schema().index_of(rhs_row_id_name)?;
    let join = Arc::new(SortMergeJoinExec::try_new(
        join_left,
        join_right,
        vec![(
            Arc::new(Column::new(key_row_name, left_key_index)) as Arc<dyn PhysicalExpr>,
            Arc::new(Column::new(key_row_name, right_key_index)) as Arc<dyn PhysicalExpr>,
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
                rhs_row_id_name,
                left_column_count + right_row_id_index,
            )) as Arc<dyn PhysicalExpr>,
            rhs_row_id_name.to_string(),
        ),
    ];
    let projected_patch_mappings = Arc::new(ProjectionExec::try_new(
        patch_mapping_projection,
        join.clone(),
    )?) as Arc<dyn ExecutionPlan>;
    let capped_patch_mappings =
        HardCapBatchSizeExec::new(projected_patch_mappings, input_batch_cap);
    Ok((join, capped_patch_mappings))
}

/// Computes the Stage-6 sort merge reservation for wide payloads (`>= 64 KiB`).
pub(in crate::dataset) fn wide_payload_sort_reservation(
    pool_size: usize,
    max_payload_row_bytes: usize,
) -> usize {
    (pool_size / 2)
        .min(
            pool_size
                .saturating_sub(max_payload_row_bytes)
                .max(pool_size / POOL_SLICE_FRACTION),
        )
        .max(1)
}

pub(in crate::dataset) struct WideSortTaskContext {
    pub(in crate::dataset) task_context: Arc<TaskContext>,
    pub(in crate::dataset) batch_size: usize,
    pub(in crate::dataset) output_budget: usize,
}

/// Configures the Stage-6 byte-derived `ROW_ADDR` sort `TaskContext` with per-file page-cache
/// eviction when `sync_dirty` is enabled.
pub(in crate::dataset) fn build_wide_sort_task_context(
    session: &SessionContext,
    base_runtime: &Arc<RuntimeEnv>,
    materialization_memory_limit: usize,
    max_payload_row_bytes: usize,
    execution_batch_size: usize,
    wide_sort_reservation: usize,
    sync_dirty: bool,
) -> Result<WideSortTaskContext> {
    let output_budget = (materialization_memory_limit / 2).max(1);
    let batch_size = (output_budget / max_payload_row_bytes.max(1)).clamp(1, execution_batch_size);
    let mut wide_sort_state = session.state();
    wide_sort_state
        .config_mut()
        .options_mut()
        .execution
        .sort_spill_reservation_bytes = wide_sort_reservation;
    wide_sort_state
        .config_mut()
        .options_mut()
        .execution
        .batch_size = ConfigNonZeroUsize::try_new(batch_size).map_err(|_| {
        Error::internal(format!(
            "Derived wide_sort_batch_size must be greater than zero, got {batch_size}"
        ))
    })?;
    let flush_interval_bytes =
        materialization_memory_limit.clamp(16 * 1024 * 1024, 32 * 1024 * 1024);
    let stage6_runtime = build_stage6_runtime_env(base_runtime, flush_interval_bytes, sync_dirty)?;
    let task_context = SessionStateBuilder::new_from_existing(wide_sort_state)
        .with_runtime_env(stage6_runtime)
        .build()
        .task_ctx();
    Ok(WideSortTaskContext {
        task_context,
        batch_size,
        output_budget,
    })
}

pub(in crate::dataset) fn report_strategy_selection(
    callback: Option<&ExecutionStatsCallback>,
    kind: ExternalJoinKind,
    strategy: &str,
    stats: RhsPreparationStats,
) {
    if let Some(callback) = callback {
        let mut counts = ExecutionSummaryCounts::default();
        record_strategy_selection(&mut counts, kind, strategy, stats);
        callback(&counts);
    }
}

pub(in crate::dataset) fn record_strategy_selection(
    counts: &mut ExecutionSummaryCounts,
    kind: ExternalJoinKind,
    strategy: &str,
    stats: RhsPreparationStats,
) {
    let prefix = kind.metric_prefix();
    counts
        .all_counts
        .insert(format!("{prefix}_strategy_{strategy}"), 1);
    counts.all_counts.insert(
        format!("{prefix}_rhs_rows_at_selection"),
        stats.rows_at_selection,
    );
    counts.all_counts.insert(
        format!("{prefix}_rhs_estimated_bytes_at_selection"),
        stats.estimated_bytes_at_selection,
    );
}

pub(in crate::dataset) fn collect_spill_metrics(
    plan: &dyn ExecutionPlan,
    counts: &mut ExecutionSummaryCounts,
    kind: ExternalJoinKind,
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
            record_spill_metric(counts, kind, stage, name, value);
        }
    }
    for child in plan.children() {
        collect_spill_metrics(child.as_ref(), counts, kind, stage);
    }
}

pub(in crate::dataset) fn collect_metric_set(
    metrics: &ExecutionPlanMetricsSet,
    counts: &mut ExecutionSummaryCounts,
    kind: ExternalJoinKind,
    stage: &str,
) {
    for metric in metrics.clone_inner().iter() {
        let (name, value) = match metric.value() {
            MetricValue::SpillCount(value) => ("spill_count", value.value()),
            MetricValue::SpilledBytes(value) => ("spilled_bytes", value.value()),
            MetricValue::SpilledRows(value) => ("spilled_rows", value.value()),
            _ => continue,
        };
        record_spill_metric(counts, kind, stage, name, value);
    }
}

fn record_spill_metric(
    counts: &mut ExecutionSummaryCounts,
    kind: ExternalJoinKind,
    stage: &str,
    name: &str,
    value: usize,
) {
    let prefix = kind.metric_prefix();
    *counts.all_counts.entry(name.to_string()).or_default() += value;
    *counts
        .all_counts
        .entry(format!("{prefix}_{stage}_{name}"))
        .or_default() += value;
}

/// Core validated cursor over a strictly ascending `ROW_ADDR`-sorted patch stream.
///
/// Separates read-only pre-flush lookahead ([`Self::peek_exact_match`]) from state-mutating
/// address validation ([`Self::validate_original_address`]), match verification
/// ([`Self::check_patch_match`]), and consumption ([`Self::advance`]) so callers can break
/// chunks before consuming a matched row without corrupting monotonicity state.
pub(in crate::dataset) struct SortedPatchStream {
    input: SendableRecordBatchStream,
    kind: ExternalJoinKind,
    expected_fragment_id: Option<u32>,
    current_batch: Option<RecordBatch>,
    current_position: usize,
    current_batch_id: u64,
    last_patch_address: Option<u64>,
    last_original_address: Option<u64>,
}

impl SortedPatchStream {
    pub(in crate::dataset) async fn try_new(
        input: SendableRecordBatchStream,
        kind: ExternalJoinKind,
        expected_fragment_id: Option<u32>,
    ) -> Result<Self> {
        let input_schema = input.schema();
        let address_index = input_schema.index_of(ROW_ADDR)?;
        if address_index != 0 {
            return Err(Error::internal(format!(
                "{} address column must be at position 0, got {address_index}",
                kind.patch_label()
            )));
        }
        let mut cursor = Self {
            input,
            kind,
            expected_fragment_id,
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
        let label = self.kind.patch_label();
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
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| {
                    Error::internal(format!(
                        "{label} column '{ROW_ADDR}' must be a UInt64 array"
                    ))
                })?;
            for row_index in 0..addresses.len() {
                if addresses.is_null(row_index) {
                    return Err(Error::internal(format!(
                        "{label} address is null at row {row_index}"
                    )));
                }
                let value = addresses.value(row_index);
                let address = RowAddress::from(value);
                if let Some(expected_fragment_id) = self.expected_fragment_id
                    && address.fragment_id() != expected_fragment_id
                {
                    return Err(Error::internal(format!(
                        "{label} address {address} belongs to fragment {}, expected fragment {expected_fragment_id}",
                        address.fragment_id(),
                    )));
                }
                if let Some(previous) = self.last_patch_address {
                    if value == previous {
                        return Err(Error::internal(format!(
                            "{label} stream contains duplicate address {address}"
                        )));
                    }
                    if value < previous {
                        return Err(Error::internal(format!(
                            "{label} addresses are out of order: {value} follows {previous}"
                        )));
                    }
                }
                self.last_patch_address = Some(value);
            }
            self.current_batch_id = self
                .current_batch_id
                .checked_add(1)
                .ok_or_else(|| Error::internal(format!("{label} batch identifier overflowed")))?;
            self.current_batch = Some(batch);
            self.current_position = 0;
            return Ok(());
        }
    }

    /// Pure read-only lookahead returning `(patch_batch, batch_id, row_pos)` iff the current
    /// patch row matches `original_value`. Never mutates cursor state.
    pub(in crate::dataset) fn peek_exact_match(
        &self,
        original_value: u64,
    ) -> Option<(&RecordBatch, u64, usize)> {
        let patch_batch = self.current_batch.as_ref()?;
        let patch_addresses = patch_batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()?;
        if patch_addresses.value(self.current_position) != original_value {
            return None;
        }
        Some((patch_batch, self.current_batch_id, self.current_position))
    }

    /// Validates that an updater row address belongs to `expected_fragment_id` and strictly
    /// increases over the previous validated updater address.
    pub(in crate::dataset) fn validate_original_address(
        &mut self,
        expected_fragment_id: u32,
        original_value: u64,
    ) -> Result<RowAddress> {
        let original_address = RowAddress::from(original_value);
        if original_address.fragment_id() != expected_fragment_id {
            return Err(Error::internal(format!(
                "Updater address {original_address} belongs to fragment {}, expected fragment {expected_fragment_id}",
                original_address.fragment_id(),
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
        Ok(original_address)
    }

    /// Checks whether the current patch row matches `original_value`, returning an internal
    /// error if the patch stream lags behind `original_value`.
    pub(in crate::dataset) fn check_patch_match(
        &self,
        original_value: u64,
        original_address: RowAddress,
    ) -> Result<Option<(&RecordBatch, u64, usize)>> {
        let Some(patch_batch) = self.current_batch.as_ref() else {
            return Ok(None);
        };
        let label = self.kind.patch_label();
        let patch_addresses = patch_batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                Error::internal(format!(
                    "{label} column '{ROW_ADDR}' must be a UInt64 array"
                ))
            })?;
        let patch_value = patch_addresses.value(self.current_position);
        if patch_value < original_value {
            let patch_address = RowAddress::from(patch_value);
            return Err(Error::internal(match self.kind {
                ExternalJoinKind::Update => format!(
                    "Sorted patch address {patch_address} precedes the current live fragment row {original_address}"
                ),
                ExternalJoinKind::Merge => format!(
                    "Sorted merge patch address {patch_address} precedes current live row {original_address}"
                ),
            }));
        }
        if patch_value == original_value {
            Ok(Some((
                patch_batch,
                self.current_batch_id,
                self.current_position,
            )))
        } else {
            Ok(None)
        }
    }

    /// Advances past the current matched patch row. Returns `true` when the active batch was
    /// exhausted and replaced (signaling callers to clear any cached `local_patch_source`).
    pub(in crate::dataset) async fn advance(&mut self) -> Result<bool> {
        let batch_rows = self
            .current_batch
            .as_ref()
            .ok_or_else(|| {
                Error::internal(format!(
                    "{} cursor advanced with no active batch",
                    self.kind.patch_label()
                ))
            })?
            .num_rows();
        self.current_position += 1;
        if self.current_position == batch_rows {
            self.load_next_batch().await?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub(in crate::dataset) fn ensure_exhausted(&self) -> Result<()> {
        if let Some(batch) = self.current_batch.as_ref() {
            let label = self.kind.patch_label();
            let addresses = batch
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| {
                    Error::internal(format!(
                        "{label} column '{ROW_ADDR}' must be a UInt64 array"
                    ))
                })?;
            let address = RowAddress::from(addresses.value(self.current_position));
            return Err(Error::internal(match self.kind {
                ExternalJoinKind::Update => format!(
                    "Sorted patch stream still contains address {address} after the updater was exhausted"
                ),
                ExternalJoinKind::Merge => format!(
                    "Sorted merge patch stream still contains address {address} after all updaters were exhausted"
                ),
            }));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Int32Array;
    use futures::stream;

    fn patch_stream(batches: Vec<RecordBatch>) -> SendableRecordBatchStream {
        let schema = batches[0].schema();
        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(batches.into_iter().map(Ok)),
        ))
    }

    #[tokio::test]
    async fn test_sorted_patch_stream_peek_before_chunk_break_preserves_consumption() {
        let addr = |offset| u64::from(RowAddress::new_from_parts(3, offset));
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new(ROW_ADDR, DataType::UInt64, false),
            ArrowField::new("v", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from(vec![addr(1)])),
                Arc::new(Int32Array::from(vec![42])),
            ],
        )
        .unwrap();
        let mut cursor =
            SortedPatchStream::try_new(patch_stream(vec![batch]), ExternalJoinKind::Merge, None)
                .await
                .unwrap();

        // Simulate a chunk break right before matched row addr(1): peek does not mutate state.
        let (peeked, batch_id, pos) = cursor.peek_exact_match(addr(1)).unwrap();
        assert_eq!(batch_id, 1);
        assert_eq!(pos, 0);
        assert_eq!(
            peeked
                .column(1)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .value(0),
            42
        );

        // Next chunk retries addr(1): validation and match must succeed and consume exactly once.
        let orig = cursor.validate_original_address(3, addr(1)).unwrap();
        let matched = cursor.check_patch_match(addr(1), orig).unwrap();
        assert!(matched.is_some());
        assert!(cursor.advance().await.unwrap());
        cursor.ensure_exhausted().unwrap();
    }

    #[test]
    fn test_validate_key_types_preserves_update_and_merge_messages() {
        let left = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]))
        .unwrap();
        let right = ArrowSchema::new(vec![ArrowField::new("rk", DataType::Int64, false)]);

        let update_err =
            validate_key_types(&left, "id", &right, "rk", ExternalJoinKind::Update).unwrap_err();
        match update_err {
            Error::InvalidInput { source, .. } => assert_eq!(
                source.to_string(),
                "Join key type mismatch: left key 'id' has type Int32, but right key 'rk' has type Int64"
            ),
            other => panic!("expected InvalidInput for update mismatch, got {other:?}"),
        }

        let merge_err =
            validate_key_types(&left, "id", &right, "rk", ExternalJoinKind::Merge).unwrap_err();
        match merge_err {
            Error::InvalidInput { source, .. } => assert_eq!(
                source.to_string(),
                "Index column type mismatch: expected Int64, got Int32"
            ),
            other => panic!("expected InvalidInput for merge mismatch, got {other:?}"),
        }
    }

    #[test]
    fn test_strategy_and_spill_metric_prefixes_isolated() {
        let mut counts = ExecutionSummaryCounts::default();
        let stats = RhsPreparationStats {
            rows_at_selection: 7,
            estimated_bytes_at_selection: 128,
        };
        record_strategy_selection(&mut counts, ExternalJoinKind::Update, "hash", stats);
        record_strategy_selection(&mut counts, ExternalJoinKind::Merge, "sort_merge", stats);
        record_spill_metric(
            &mut counts,
            ExternalJoinKind::Update,
            "rhs_sort",
            "spilled_bytes",
            100,
        );
        record_spill_metric(
            &mut counts,
            ExternalJoinKind::Merge,
            "rhs_sort",
            "spilled_bytes",
            250,
        );

        assert_eq!(counts.all_counts["update_join_strategy_hash"], 1);
        assert_eq!(counts.all_counts["merge_join_strategy_sort_merge"], 1);
        assert_eq!(counts.all_counts["update_join_rhs_sort_spilled_bytes"], 100);
        assert_eq!(counts.all_counts["merge_join_rhs_sort_spilled_bytes"], 250);
        assert_eq!(counts.all_counts["spilled_bytes"], 350);
    }
}
