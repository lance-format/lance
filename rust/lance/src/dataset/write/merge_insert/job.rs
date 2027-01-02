// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::assign_action::{
    condition_reads_target, condition_target_columns, merge_insert_action, parse_delete_condition,
    parse_update_condition,
};
use super::inserted_rows::KeyExistenceFilterBuilder;

use super::exec::{
    MergeInsertOutput, MergeInsertWriteResult, all_preserving_field_ids, take_exec_output,
};
use super::merger::{Merger, MergerCondition};
use super::route::{
    self, EngineRoute, LegacyJoin, LegacyRoute, MergeRoute, PlanJoinStrategy, PlanRoute,
    SchemaComparison, SourceShape, TargetFacts,
};
use super::update_fragments::PartialStruct;
use super::{
    DeduplicatingSourcePartitionStream, INDEXED_JOIN_BATCH_ROWS, MERGE_ACTION_COLUMN,
    MERGE_SOURCE_SENTINEL, MergeInsertAnalysis, MergeInsertBudget, MergeInsertJob,
    MergeInsertWriteMode, MergeInsertWriteStrategy, MergeStats, RowIdValidatingProvider,
    SourceDedupeBehavior, UncommittedMergeInsert, WhenMatched, WhenNotMatchedBySource,
    add_skipped_duplicates_atomic, canonical_source_schema, collect_merge_joins,
    created_blob_payloads, extract_normalized_join_key, fill_missing_target_columns, logical_plan,
    one_shot_provider, resolve_target_bases, source_in_table_representation, target_blob_handling,
};
use super::{analysis, row_ids};
use crate::dataset::scanner::{BATCH_SIZE_FALLBACK, DEFAULT_IO_BUFFER_SIZE, bound_sort_input};
use crate::dataset::utils::trim_source_dictionaries;
use crate::dataset::write::cleanup_data_fragments;
use crate::dataset::write::retry::{RetryConfig, RetryExecutor, execute_with_retry};
use crate::dataset::write::{CommitArtifacts, CommitBuilder, write_fragments_internal_impl};
use crate::index::DatasetIndexExt;
use crate::index::visibility::IndexVisibility;
use crate::{
    Dataset,
    datafusion::dataframe::{LanceTableProvider, SessionContextExt},
    datafusion::index_join::{self, IndexJoinPlanner, IndexJoinRule, MAX_UNCOVERED_MAP_BYTES},
    datafusion::lookup_index::load_lookup_index,
    dataset::{versions, write::merge_insert::logical_plan::MergeInsertPlanner},
    index::loading::DatasetIndexInternalExt,
    io::exec::{
        RowAddrMaskFilterExec, column_width, project,
        scalar_index::{IndexLookup, MapIndexExec},
        utils::{estimated_projected_bytes_per_row, schema_fixes_width},
    },
};
use arrow_array::{BooleanArray, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema, SortOptions};
use datafusion::common::{
    NullEquality,
    tree_node::{Transformed, TreeNode, TreeNodeRecursion},
};
use datafusion::error::DataFusionError;
#[allow(deprecated)]
use datafusion::physical_plan::coalesce_batches::CoalesceBatchesExec;
use datafusion::{
    catalog::{TableProvider, streaming::StreamingTable},
    datasource::{MemTable, provider_as_source, source_as_provider},
    execution::{
        context::{SessionConfig, SessionContext},
        memory_pool::{MemoryLimit, PeakRecordingPool},
        runtime_env::RuntimeEnv,
        session_state::SessionStateBuilder,
    },
    logical_expr::{self, Expr, ExpressionPlacement, Extension, JoinType, LogicalPlan, Operator},
    optimizer::simplify_expressions::{ExprSimplifier, SimplifyContext},
    physical_plan::{
        ExecutionPlan, PhysicalExpr, SendableRecordBatchStream,
        coalesce_partitions::CoalescePartitionsExec, display::DisplayableExecutionPlan,
        execute_stream, joins::SortMergeJoinExec, projection::ProjectionExec,
        sorts::sort::SortExec, stream::RecordBatchStreamAdapter, streaming::PartitionStream,
        union::UnionExec,
    },
    physical_planner::{DefaultPhysicalPlanner, ExtensionPlanner, PhysicalPlanner},
    prelude::DataFrame,
    scalar::ScalarValue,
};
use datafusion_physical_expr::{
    LexOrdering, PhysicalSortExpr,
    expressions::{BinaryExpr, CaseExpr, Column, Literal},
};
use futures::{
    StreamExt, TryStreamExt,
    stream::{self},
};
use lance_arrow::dictionary::trim_batch_dictionaries;
use lance_arrow::{RecordBatchExt, SchemaExt};
use lance_core::memory::{ObservedOperation, OperationScope};
use lance_core::{
    Error, ROW_ADDR, ROW_ADDR_FIELD, ROW_ID, ROW_ID_FIELD, Result,
    datatypes::{OnMissing, format_field_path},
    utils::tokio::get_num_compute_intensive_cpus,
};
use lance_datafusion::{
    exec::{
        ExecutionAnalysis, ExecutionOutcome, LanceExecutionOptions, OneShotExec,
        analyze_plan_report_with_error, analyze_plan_with_context, new_session_context,
        new_session_context_with_memory_tracking, provider_to_stream,
    },
    planner::Planner,
    spill::materialize_stream,
    utils::{StreamingWriteSource, from_datafusion_stream},
};
use lance_file::version::ConcreteFileVersion;
use lance_index::IndexCriteria;
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::{Fragment, IndexMetadata, RowIdMeta};
use lance_table_runtime::write::representation::TableRepresentation;
use lance_table_runtime::write::{DeletionWriteOptions, write_deletions};
use log::info;
use roaring::RoaringTreemap;
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
    time::Duration,
};
use tracing::Instrument;
use uuid::Uuid;

mod source_stats;

const MIN_TARGET_ROWS_FOR_SOURCE_STATS: usize = 1_000_000;

/// A decoded projection this large can make even a sub-million-row target an
/// expensive hash build. Use the same bounded source probe as for large row counts.
const MIN_TARGET_BYTES_FOR_SOURCE_STATS: f64 = (512 * 1024 * 1024) as f64;

// Set only when an eligible attempt has probed its replay stream. A miss keeps
// subsequent attempts on the original replay provider.
type PreparedSource = OnceLock<Option<Arc<MemTable>>>;

struct MergeInsertAttemptData {
    uncommitted: UncommittedMergeInsert,
    artifacts: CommitArtifacts,
    pending_data_uploads: Option<lance_io::object_writer::PendingSinglePutCollector>,
}

/// Normalize top-level signed float zeros (`-0.0 -> +0.0`) for indexed sort
/// and sort-merge join keys, matching DataFusion's `JoinKeyComparator` without
/// modifying stored payload values or recursing into dictionaries.
fn normalize_float_zero_phys(
    expr: Arc<dyn PhysicalExpr>,
    schema: &Schema,
) -> Result<Arc<dyn PhysicalExpr>> {
    type Float16Native =
        <arrow_array::types::Float16Type as arrow_array::ArrowPrimitiveType>::Native;
    let zero = match expr.data_type(schema)? {
        DataType::Float16 => ScalarValue::Float16(Some(Float16Native::ZERO)),
        DataType::Float32 => ScalarValue::Float32(Some(0.0)),
        DataType::Float64 => ScalarValue::Float64(Some(0.0)),
        _ => return Ok(expr),
    };
    let zero_lit = Arc::new(Literal::new(zero)) as Arc<dyn PhysicalExpr>;
    let is_zero = Arc::new(BinaryExpr::new(
        expr.clone(),
        Operator::Eq,
        zero_lit.clone(),
    )) as Arc<dyn PhysicalExpr>;
    Ok(Arc::new(CaseExpr::try_new(
        None,
        vec![(is_zero, zero_lit)],
        Some(expr),
    )?))
}

/// Drops adjacent duplicate non-NULL join keys from an already key-sorted
/// source stream under `SourceDedupeBehavior::FirstSeen`, retaining O(1)
/// cross-batch key state relative to source row count and counting each skipped
/// source row once regardless of how many target rows share the key.
fn deduplicate_sorted_source_stream(
    input: SendableRecordBatchStream,
    on_columns: Vec<String>,
    skipped_duplicates: Arc<AtomicU64>,
) -> SendableRecordBatchStream {
    let schema = input.schema();
    let stream = stream::unfold(
        (input, None::<Vec<ScalarValue>>),
        move |(mut input, mut last_key)| {
            let on_columns = on_columns.clone();
            let skipped_duplicates = skipped_duplicates.clone();
            async move {
                loop {
                    let batch_result = input.next().await?;
                    let batch = match batch_result {
                        Ok(batch) => batch,
                        Err(err) => return Some((Err(err), (input, last_key))),
                    };
                    if batch.num_rows() == 0 {
                        continue;
                    }
                    let mut keep = Vec::with_capacity(batch.num_rows());
                    let mut num_skipped = 0_u64;
                    for row_idx in 0..batch.num_rows() {
                        match extract_normalized_join_key(&batch, row_idx, &on_columns) {
                            Ok(None) => {
                                // NULL never equals NULL under SQL equality; keep row
                                // without overwriting `last_key`.
                                keep.push(true);
                            }
                            Ok(Some(key)) => {
                                if last_key.as_ref() == Some(&key) {
                                    keep.push(false);
                                    let Some(next_skipped) = num_skipped.checked_add(1) else {
                                        return Some((
                                            Err(DataFusionError::Execution(
                                                "source duplicate count overflowed u64".to_string(),
                                            )),
                                            (input, last_key),
                                        ));
                                    };
                                    num_skipped = next_skipped;
                                } else {
                                    last_key = Some(key);
                                    keep.push(true);
                                }
                            }
                            Err(err) => return Some((Err(err), (input, last_key))),
                        }
                    }
                    if num_skipped == 0 {
                        return Some((Ok(batch), (input, last_key)));
                    }
                    if let Err(err) =
                        add_skipped_duplicates_atomic(&skipped_duplicates, num_skipped)
                    {
                        return Some((Err(err), (input, last_key)));
                    }
                    if num_skipped == batch.num_rows() as u64 {
                        continue;
                    }
                    let filtered =
                        arrow::compute::filter_record_batch(&batch, &BooleanArray::from(keep))
                            .map_err(DataFusionError::from);
                    return Some((filtered, (input, last_key)));
                }
            }
        },
    );
    Box::pin(RecordBatchStreamAdapter::new(schema, stream))
}

impl MergeInsertJob {
    /// Clone one execution attempt while preserving the spill manager owned by
    /// the surrounding retry loop.
    fn clone_for_retry(&self) -> Self {
        Self {
            dataset: self.dataset.clone(),
            params: self.params.clone(),
            write_params: self.write_params.clone(),
            transaction_properties: self.transaction_properties.clone(),
            spill_session_context: self.spill_session_context.clone(),
            spill_execution_options: self.spill_execution_options.clone(),
            uses_caller_runtime: self.uses_caller_runtime,
            staged_context: self.staged_context.clone(),
            pending_data_uploads: self.pending_data_uploads.clone(),
            key_lookup_index: self.key_lookup_index.clone(),
        }
    }

    fn should_overlap_data_manifest_write(&self) -> bool {
        self.write_params.overlap_data_manifest_write
            && self.params.target_bases.is_none()
            && self.params.target_base_names_or_paths.is_none()
            && self.params.target_all_bases.is_none()
            && self.params.mem_wal_dir_id.is_none()
            && self.params.compacted_sstables.is_empty()
            && !self
                .dataset
                .schema()
                .fields_pre_order()
                .any(|field| field.is_blob() || field.is_blob_v2())
    }

    pub async fn execute_reader(
        self,
        source: impl StreamingWriteSource,
    ) -> Result<(Arc<Dataset>, MergeStats)> {
        let stream = source.into_stream();
        self.execute(stream).await
    }

    /// The largest estimated map of unindexed rows the index join is planned
    /// with. The map cannot spill, so it must fit in the merge pool.
    fn uncovered_map_limit(&self) -> u64 {
        let pool = &self.spill_session_context.runtime_env().memory_pool;
        match pool.memory_limit() {
            MemoryLimit::Finite(bytes) => {
                MAX_UNCOVERED_MAP_BYTES.min(bytes.saturating_sub(pool.reserved()) as u64)
            }
            MemoryLimit::Infinite | MemoryLimit::Unknown => MAX_UNCOVERED_MAP_BYTES,
        }
    }

    /// Gather what the route needs to know about the target, then resolve it.
    ///
    /// Also returns the indexed join keys with their index metadata, which an
    /// index probe reads. They are looked up only when the parameters allow a
    /// probe ([`route::may_probe_index`]).
    async fn resolve_route(
        &self,
        source_schema: &Schema,
    ) -> Result<(MergeRoute, Vec<(String, IndexMetadata)>)> {
        let indexed_keys = if route::may_probe_index(&self.params) {
            self.indexed_join_keys().await?
        } else {
            Vec::new()
        };
        let facts = TargetFacts {
            schema: self.dataset.schema(),
            write_version: self.params.write_version(&self.dataset),
            indexed_keys: indexed_keys.iter().map(|(key, _)| key.clone()).collect(),
        };
        let shape = route::classify_source(&self.params, source_schema, &facts)?;
        let join_strategy = if route::may_join_index(&self.params, &shape, &facts)
            && let Ok(field) = source_schema.field_with_name(&self.params.on[0])
            && index_join::supports_key(field.data_type())
        {
            let lookup = self
                .key_lookup_index
                .get_or_try_init(|| async {
                    Ok::<_, Error>(
                        load_lookup_index(&self.dataset, &self.params.on[0])
                            .await?
                            .map(Arc::new),
                    )
                })
                .await?;
            // A previous explain or analysis can have seen a different pool reservation.
            let max_uncovered_map_bytes = self.uncovered_map_limit();
            if lookup
                .as_ref()
                .is_some_and(|key| index_join::serves_key(key, max_uncovered_map_bytes))
            {
                PlanJoinStrategy::Index {
                    max_uncovered_map_bytes,
                }
            } else {
                PlanJoinStrategy::Default
            }
        } else {
            PlanJoinStrategy::Default
        };
        let route =
            route::resolve_route(&self.params, source_schema, &facts, shape, join_strategy)?;
        if !indexed_keys.is_empty() {
            log::debug!(
                "Indexed merge: keys={:?}, use_index_join={}, stable_row_ids={}, route={:?}",
                self.params.on,
                self.params.use_index_join,
                self.dataset.manifest.uses_stable_row_ids(),
                route.engine
            );
        }
        Ok((route, indexed_keys))
    }

    /// See [`route::validate_source`].
    fn validate_source(&self, source_schema: &Schema) -> Result<()> {
        route::validate_source(
            &self.params,
            source_schema,
            self.dataset.schema(),
            self.params.write_version(&self.dataset),
        )
    }

    /// Collect every join column that has a scalar index supporting exact
    /// equality.
    ///
    /// For a single-column join this matches the previous behavior. For a
    /// multi-column (composite key) join, every indexed column contributes
    /// an additional `IsIn` probe inside one [`MapIndexExec`]: their AND
    /// yields the row addresses where every indexed column matches some
    /// source value. The downstream hash join still filters by the full
    /// composite key, so unindexed columns simply do not prune the
    /// candidate set — they are checked by the post-filter.
    ///
    /// Returns an empty vec when no join column has a usable scalar index;
    /// callers should then fall through to the full-scan path.
    async fn indexed_join_keys(&self) -> Result<Vec<(String, IndexMetadata)>> {
        let mut indexed = Vec::with_capacity(self.params.on.len());
        for col in &self.params.on {
            if let Some(idx) = self
                .dataset
                .load_scalar_index(
                    IndexCriteria::default()
                        .for_column(&format_field_path(&[col.as_str()]))
                        // Unclear if this would work if the index does not support exact equality
                        .supports_exact_equality(),
                )
                .await?
            {
                indexed.push((col.clone(), idx));
            }
        }
        Ok(indexed)
    }

    /// Fragments that cannot be reached by every index in `indexed_keys`
    /// and therefore must be scanned separately and unioned in alongside
    /// the indexed take.  A fragment is "reachable" by the composite probe
    /// only if it is in the intersection of all the indices' fragment
    /// bitmaps; everything else falls into the unindexed set.
    async fn unindexed_fragments_for_keys(
        &self,
        indexed_keys: &[(String, IndexMetadata)],
    ) -> Result<Vec<Fragment>> {
        let mut unindexed: HashMap<u64, Fragment> = HashMap::new();
        for (_, index) in indexed_keys {
            for frag in self.dataset.unindexed_fragments(&index.name).await? {
                unindexed.entry(frag.id).or_insert(frag);
            }
        }
        Ok(unindexed.into_values().collect())
    }

    /// Resolve stale join keys using the same segment policy as scalar filtering.
    async fn overlay_stale_rows_for_keys(
        &self,
        indexed_keys: &[(String, IndexMetadata)],
    ) -> Result<IndexVisibility> {
        let paths = indexed_keys
            .iter()
            .map(|(column, _)| format_field_path(&[column.as_str()]))
            .collect::<Vec<_>>();
        let fragments = self.dataset.load_all_fragments().await?;
        IndexVisibility::for_scalar_indices(
            self.dataset.clone(),
            &indexed_keys
                .iter()
                .zip(&paths)
                .map(|((_, index), path)| (path.as_str(), index.name.as_str()))
                .collect::<Vec<_>>(),
            fragments.as_slice(),
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn create_indexed_scan_joined_stream(
        &self,
        source_provider: Arc<dyn TableProvider>,
        source_mode: SourceProviderMode,
        indexed_keys: Vec<(String, IndexMetadata)>,
        source_projection: Option<Arc<Schema>>,
        source_comparison: SchemaComparison,
        update_condition: Option<&MergerCondition>,
        source_skipped_duplicates: Arc<AtomicU64>,
    ) -> Result<SendableRecordBatchStream> {
        // This relies on a few non-standard physical operators and so we cannot use the
        // datafusion dataframe API and need to construct the plan manually :'(
        debug_assert!(
            !indexed_keys.is_empty(),
            "create_indexed_scan_joined_stream requires at least one indexed key"
        );
        let schema = source_projection
            .clone()
            .unwrap_or_else(|| source_provider.schema());
        let add_row_addr = match source_comparison {
            SchemaComparison::FullCompatible => self.dataset.manifest.uses_stable_row_ids(),
            SchemaComparison::Subschema => true,
        };

        // The sort-merge join groups source rows by key. FirstSeen still needs
        // equal-key rows in their original encounter order, so add a temporary
        // ordinal before the source is replayed or sorted.
        let source_ordinal_column =
            (self.params.source_dedupe_behavior == SourceDedupeBehavior::FirstSeen).then(|| {
                let mut name = "__merge_source_ordinal".to_string();
                while schema.column_with_name(&name).is_some() {
                    name.push('_');
                }
                name
            });
        let execution_options = self.spill_execution_options.clone();
        let budget = MergeInsertBudget::new(&execution_options);
        let session_ctx = &self.spill_session_context;
        let ordinal_field = source_ordinal_column
            .as_ref()
            .map(|name| Field::new(name, DataType::UInt64, false));

        // Materialized providers guarantee that repeated scans observe the same
        // rows. Arbitrary providers do not, so normalize one scan per attempt
        // into a bounded replay before the index probe and final join diverge.
        let (source_input, index_input) = if source_mode.has_stable_snapshot() {
            let source_scan = SequentialSourcePartitionStream::from_provider_scan(
                &source_provider,
                session_ctx,
                ordinal_field.clone(),
                source_projection.clone(),
            )
            .await?;
            let index_scan = SequentialSourcePartitionStream::from_provider_scan(
                &source_provider,
                session_ctx,
                None,
                source_projection.clone(),
            )
            .await?;
            (
                source_scan
                    .scan(&session_ctx.state(), None, &[], None)
                    .await?,
                index_scan
                    .scan(&session_ctx.state(), None, &[], None)
                    .await?,
            )
        } else {
            let normalized_source = SequentialSourcePartitionStream::from_provider_scan(
                &source_provider,
                session_ctx,
                ordinal_field,
                source_projection.clone(),
            )
            .await?;
            let source = self.scan_source(normalized_source).await?;
            let replayable_source =
                analysis::replay(source, budget.batch_bytes, session_ctx).await?;
            (
                replayable_source
                    .scan(&session_ctx.state(), None, &[], None)
                    .await?,
                replayable_source
                    .scan(&session_ctx.state(), None, &[], None)
                    .await?,
            )
        };

        // 3 - Probe every indexed join column.  For composite keys this is
        //     the AND of one `IsIn` query per indexed column, which yields
        //     a tighter candidate set than probing a single column.  The
        //     downstream join still filters by the full composite key,
        //     so unindexed `on` columns simply do not prune the candidates.
        let target_needs_only_join_keys = !matches!(
            self.params.when_matched,
            WhenMatched::UpdateIf(_) | WhenMatched::UpdateIfExpr(_)
        ) && !matches!(
            self.params.delete_not_matched_by_source,
            WhenNotMatchedBySource::DeleteIf(_)
        ) && update_condition.is_none();
        let lookup_fields = indexed_keys
            .iter()
            .map(|(col, _)| Ok(schema.field_with_name(col)?.clone()))
            .collect::<Result<Vec<_>>>()?;
        let index_mapper_input: Arc<dyn ExecutionPlan> =
            Arc::new(project(index_input, &Schema::new(lookup_fields))?);
        const INDEX_PROBE_BATCH_SIZE: usize = 128;
        let index_mapper_input: Arc<dyn ExecutionPlan> = if indexed_keys.len() == 1 {
            // Coalesce small projected key batches before scalar-index probing
            // so streams yielding many tiny RecordBatches do not issue one
            // `IsIn` lookup per batch. Only the narrow key column is coalesced;
            // full source batches pass untouched to the downstream join, and
            // batches already >= INDEX_PROBE_BATCH_SIZE pass through without copy.
            #[allow(deprecated)]
            let coalesced = CoalesceBatchesExec::new(index_mapper_input, INDEX_PROBE_BATCH_SIZE);
            Arc::new(coalesced)
        } else {
            index_mapper_input
        };

        let lookups = indexed_keys
            .iter()
            .map(|(col, idx)| {
                IndexLookup::new(format_field_path(&[col.as_str()]), idx.name.clone())
            })
            .collect::<Vec<_>>();
        let storage_version = self
            .dataset
            .manifest()
            .data_storage_format
            .lance_file_format();
        let overlay_stale_rows = self.overlay_stale_rows_for_keys(&indexed_keys).await?;
        let index_mapper: Arc<dyn ExecutionPlan> = if matches!(
            storage_version,
            lance_file::version::ConcreteFileVersion::V1
        ) {
            let mut mapper: Arc<dyn ExecutionPlan> = Arc::new(MapIndexExec::new_multi(
                self.dataset.clone(),
                lookups,
                index_mapper_input,
            ));
            if !overlay_stale_rows.is_empty() {
                // The fallback scan below reads these rows using their current keys. Block
                // old index hits so a row cannot enter the target side of the join twice.
                let stale_row_ids = overlay_stale_rows.result_rows().await?.clone();
                mapper = Arc::new(RowAddrMaskFilterExec::new(
                    mapper,
                    Arc::new(RowAddrMask::from_block(stale_row_ids)),
                ));
            }
            mapper
        } else {
            // V2+ storage reads through FilteredReadExec, which consumes physical
            // `_rowaddr` directly without translating to `_rowid` and back.
            let mut mapper =
                MapIndexExec::new_multi(self.dataset.clone(), lookups, index_mapper_input)
                    .with_row_addr_output();
            if !overlay_stale_rows.is_empty() {
                mapper = mapper.with_overlay_block(RowAddrMask::from_block(
                    overlay_stale_rows.physical_selection(),
                ));
            }
            Arc::new(mapper)
        };

        // Finish the compact index probe before sorting wide source/target
        // rows. Otherwise its retained candidate set competes with both sorts
        // for the same pool. Replaying these row addresses is inexpensive and
        // spills when needed.
        let mapped_rows = analysis::execute(
            "index_probe",
            index_mapper,
            execution_options.clone(),
            session_ctx,
        )?;
        let mapped_rows = analysis::replay(mapped_rows, budget.batch_bytes, session_ctx).await?;
        let mut initial_scan = provider_to_stream(mapped_rows.clone()).await?;
        while initial_scan.try_next().await?.is_some() {}
        drop(initial_scan);
        let index_mapper = mapped_rows
            .scan(&session_ctx.state(), None, &[], None)
            .await?;

        // 4 - Take the mapped row ids (TakeExec stays for legacy storage:
        //     the v1 reader cannot serve a FilteredReadExec). An `update_if`
        //     condition may read target columns the source omits, and fields
        //     of a struct the source supplies in part. A nested path the
        //     dataset does not have is left for planning to reject.
        let (condition_columns, condition_nested_fields) = update_condition
            .map(|condition| {
                (
                    condition.target_only_columns.as_slice(),
                    condition.target_nested_fields.as_slice(),
                )
            })
            .unwrap_or_default();
        let target_key_schema = if target_needs_only_join_keys {
            let mut target_fields = self
                .params
                .on
                .iter()
                .map(|col| Ok(schema.field_with_name(col)?.clone()))
                .collect::<Result<Vec<_>>>()?;
            // Partial structs that omit a non-nullable target field still need
            // their target struct validity in `Merger` so updates against null
            // target structs are rejected. Project using the source's narrowed
            // struct field so omitted children and unrelated columns stay unread.
            for partial in PartialStruct::from_source(
                schema.fields(),
                &self.params.on,
                &self.dataset.schema().fields,
            )
            .into_iter()
            .filter(PartialStruct::omits_required)
            {
                target_fields.push(schema.field_with_name(partial.name())?.clone());
            }
            Some(Schema::new(target_fields))
        } else {
            None
        };
        let target_schema = target_key_schema.as_ref().unwrap_or(schema.as_ref());
        let projection = self
            .dataset
            .empty_projection()
            .union_arrow_schema(target_schema, OnMissing::Error)?
            .union_columns(
                condition_columns
                    .iter()
                    .map(|name| format_field_path(&[name.as_str()])),
                OnMissing::Error,
            )?
            .union_columns(condition_nested_fields, OnMissing::Ignore)?;
        let mut target = versions::merge_insert_indexed_take(
            self.dataset
                .manifest()
                .data_storage_format
                .lance_file_format(),
            self.dataset.clone(),
            index_mapper,
            projection.clone(),
            add_row_addr,
        )?;

        // 5 - Take puts the row id and row addr at the beginning.  A full scan (used when there is
        //     no scalar index) puts the row id and addr at the end.  We need to match these up so
        //     we reorder those columns at the end.
        let schema = target.schema();
        let mut columns = schema
            .fields()
            .iter()
            .filter(|f| f.name() != ROW_ID && f.name() != ROW_ADDR)
            .cloned()
            .collect::<Vec<_>>();
        columns.push(Arc::new(ROW_ID_FIELD.clone()));
        if add_row_addr {
            columns.push(Arc::new(ROW_ADDR_FIELD.clone()));
        }
        target = Arc::new(project(target, &Schema::new(columns))?);

        // 5a - Scan unindexed fragments and overlay-stale rows using current values.
        //      A row can be reached by the composite index probe only if it
        //      lives in a fragment covered by *every* chosen index, so the
        //      "unindexed" set is the union of fragments missing from any
        //      one of them.
        //      This scan is the whole table when the index covers nothing,
        //      so it gets the same I/O and batch budget as the plan path's scan.
        let unindexed_fragments = self.unindexed_fragments_for_keys(&indexed_keys).await?;
        if !unindexed_fragments.is_empty() || !overlay_stale_rows.is_empty() {
            let scan_budget = TargetScanBudget::new(self).await?;
            let mut builder = self.dataset.scan();
            if add_row_addr {
                builder.with_row_address();
            }
            if let Some(io_buffer_size) = scan_budget.io_bytes {
                builder.io_buffer_size(io_buffer_size);
            }
            if let Some(batch_rows) = scan_budget.batch_rows {
                builder.batch_size(batch_rows);
            }
            if overlay_stale_rows.is_empty() {
                builder.with_fragments(unindexed_fragments);
            } else {
                let mut fallback_rows = overlay_stale_rows.physical_selection();
                for fragment in unindexed_fragments {
                    fallback_rows.insert_fragment(fragment.id as u32);
                }
                builder.with_physical_row_addr_prefilter(fallback_rows);
            }
            // Must match the take's nested projection: `UnionExec` requires identical types.
            let fallback_data = builder
                .with_row_id()
                .project_with_schema(&projection.to_schema())?
                .create_plan()
                .await?;
            let unioned = UnionExec::try_new(vec![target, fallback_data])?;
            // Enforce only 1 partition. RepartitionExec would take a share of the fair pool
            // from the target sort, and until DataFusion 56 spilling from two inputs can
            // deadlock it (apache/datafusion#24883).
            target = Arc::new(CoalescePartitionsExec::new(unioned));
        }

        // We need to prefix the fields in the target with target_ so that we don't have any duplicate
        // field names (DF doesn't support this as of version 44)
        target = Self::prefix_columns_phys(target, "target_");

        // 6 - Join the source against the taken target rows on the full
        //     composite key.  Probing the index produces a super-set of the
        //     actual matches (when not every key column has an index, or
        //     even when they do — the per-column `IsIn` lists do not
        //     correlate values across the tuple), so this join is what
        //     trims candidates down to the exact composite-key matches.
        let on_keys = self
            .params
            .on
            .iter()
            .map(|col| {
                let source_key = Column::new_with_schema(col, source_input.schema().as_ref())?;
                let target_key =
                    Column::new_with_schema(&format!("target_{}", col), target.schema().as_ref())?;
                Ok::<_, Error>((
                    normalize_float_zero_phys(
                        Arc::new(source_key),
                        source_input.schema().as_ref(),
                    )?,
                    normalize_float_zero_phys(Arc::new(target_key), target.schema().as_ref())?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        // HashJoinExec cannot spill its build side. Sort both inputs instead,
        // capping oversized batches so the sorts and the join can spill within
        // the configured fair memory pool. Small batches are joined first: a sort
        // that spills merges one run per batch, and goes over all of them for
        // every batch it returns.
        let sort_options = vec![SortOptions::default(); on_keys.len()];
        let mut source_ordering = on_keys
            .iter()
            .zip(sort_options.iter())
            .map(|((source_key, _), options)| PhysicalSortExpr {
                expr: source_key.clone(),
                options: *options,
            })
            .collect::<Vec<_>>();
        if let Some(source_ordinal_column) = source_ordinal_column.as_ref() {
            source_ordering.push(PhysicalSortExpr {
                expr: Arc::new(Column::new_with_schema(
                    source_ordinal_column,
                    source_input.schema().as_ref(),
                )?),
                options: SortOptions::default(),
            });
        }
        let target_ordering = on_keys
            .iter()
            .zip(sort_options.iter())
            .map(|((_, target_key), options)| PhysicalSortExpr {
                expr: target_key.clone(),
                options: *options,
            })
            .collect::<Vec<_>>();
        let source_ordering = LexOrdering::new(source_ordering)
            .ok_or_else(|| Error::internal("merge-insert source join ordering is empty"))?;
        let target_ordering = LexOrdering::new(target_ordering)
            .ok_or_else(|| Error::internal("merge-insert target join ordering is empty"))?;
        let target_partition_count = target.properties().output_partitioning().partition_count();
        if target_partition_count != 1 {
            return Err(Error::internal(format!(
                "indexed merge-insert target must have exactly one partition before sorting, got {target_partition_count}"
            )));
        }
        let source_input = bound_sort_input(source_input, budget.batch_bytes);
        let target = bound_sort_input(target, budget.batch_bytes);
        // A sort spilled to several runs keeps a merge reservation until its output is read,
        // and that reservation grows with the number of runs, up to the whole pool. Finish
        // the source sort first, so that each sort has the pool to itself.
        let sorted_source = analysis::execute(
            "indexed_source_sort",
            Arc::new(SortExec::new(source_ordering, source_input)),
            execution_options.clone(),
            session_ctx,
        )?;
        let sorted_source = if self.params.source_dedupe_behavior == SourceDedupeBehavior::FirstSeen
        {
            deduplicate_sorted_source_stream(
                sorted_source,
                self.params.on.clone(),
                source_skipped_duplicates,
            )
        } else {
            sorted_source
        };
        let (sorted_source, materialization_metrics) = materialize_stream(
            sorted_source,
            session_ctx.runtime_env(),
            budget.sorted_source_bytes,
            "materializing sorted merge insert source",
        )
        .await?;
        if let Some(scope) = analysis::scope(session_ctx) {
            scope
                .materializations
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(materialization_metrics);
        }
        let source_input = Arc::new(OneShotExec::new(sorted_source));
        let target = Arc::new(SortExec::new(target_ordering, target));
        let joined: Arc<dyn ExecutionPlan> = Arc::new(SortMergeJoinExec::try_new(
            source_input,
            target,
            on_keys,
            None,
            JoinType::Full,
            sort_options,
            NullEquality::NullEqualsNothing,
        )?);
        let joined = if let Some(source_ordinal_column) = source_ordinal_column {
            let output_schema = joined
                .schema()
                .as_ref()
                .without_column(&source_ordinal_column);
            Arc::new(project(joined, &output_schema)?) as Arc<dyn ExecutionPlan>
        } else {
            joined
        };
        analysis::execute("indexed_join", joined, execution_options, session_ctx)
    }

    fn prefix_columns(df: DataFrame, prefix: &str) -> DataFrame {
        let schema = df.schema();
        let columns = schema
            .fields()
            .iter()
            .map(|f| {
                // `ident` keeps the name as it is: `col` would parse it as SQL
                logical_expr::ident(f.name()).alias(format!("{}{}", prefix, f.name()))
            })
            .collect::<Vec<_>>();
        df.select(columns).unwrap()
    }

    fn prefix_columns_phys(inp: Arc<dyn ExecutionPlan>, prefix: &str) -> Arc<dyn ExecutionPlan> {
        let schema = inp.schema();
        let exprs = schema
            .fields()
            .iter()
            .enumerate()
            .map(|(idx, f)| {
                let col = Arc::new(Column::new(f.name(), idx)) as Arc<dyn PhysicalExpr>;
                let new_name = format!("{}{}", prefix, f.name());
                (col, new_name)
            })
            .collect::<Vec<_>>();
        Arc::new(ProjectionExec::try_new(exprs, inp).unwrap())
    }

    // If the join keys are not indexed then we need to do a full scan of the table
    async fn create_full_table_joined_stream(
        &self,
        source_provider: Arc<dyn TableProvider>,
        source_projection: Option<Arc<Schema>>,
        source_comparison: SchemaComparison,
        condition_columns: &[String],
        source_skipped_duplicates: Arc<AtomicU64>,
    ) -> Result<SendableRecordBatchStream> {
        if !matches!(
            self.params.delete_not_matched_by_source,
            WhenNotMatchedBySource::Keep
        ) {
            info!(
                "The merge insert operation is configured to delete rows from the target table, this requires a potentially costly full table scan"
            );
        }

        // This join leaves the build side to DataFusion.
        let session_ctx = merge_session_context(self, Some(1), true);
        let source_provider =
            if self.params.source_dedupe_behavior == SourceDedupeBehavior::FirstSeen {
                let source_plan = source_provider
                    .scan(&session_ctx.state(), None, &[], None)
                    .await?;
                let deduplicated_partition = Arc::new(DeduplicatingSourcePartitionStream::new(
                    source_plan,
                    self.params.on.clone(),
                    source_skipped_duplicates,
                ));
                Arc::new(StreamingTable::try_new(
                    deduplicated_partition.schema().clone(),
                    vec![deduplicated_partition],
                )?) as Arc<dyn TableProvider>
            } else {
                source_provider
            };
        let source = self.scan_source(source_provider).await?;
        let source = if let Some(projection_schema) = source_projection {
            let output_schema = projection_schema.clone();
            let projected = source.map(move |batch| {
                batch.and_then(|batch| {
                    batch
                        .project_by_schema(projection_schema.as_ref())
                        .map_err(DataFusionError::from)
                })
            });
            Box::pin(RecordBatchStreamAdapter::new(output_schema, projected))
                as SendableRecordBatchStream
        } else {
            source
        };

        let schema = source.schema();
        let new_data = session_ctx.read_one_shot(source)?;
        // Wrap column names in double quotes to preserve case (DataFusion lowercases unquoted identifiers)
        let join_cols = self
            .params
            .on // columns to join on
            .iter()
            .map(|c| quoted_join_column(c))
            .collect::<Vec<_>>();
        let join_cols = join_cols.iter().map(|s| s.as_str()).collect::<Vec<_>>();
        let target_cols = self
            .params
            .on
            .iter()
            .map(|c| quoted_join_column(&format!("target_{c}")))
            .collect::<Vec<_>>();
        let target_cols = target_cols.iter().map(|s| s.as_str()).collect::<Vec<_>>();

        match source_comparison {
            SchemaComparison::FullCompatible => {
                let existing = session_ctx.read_lance(
                    self.dataset.clone(),
                    true,
                    self.dataset.manifest.uses_stable_row_ids(),
                )?;
                // We need to rename the columns from the target table so that they don't conflict with the source table
                let existing = Self::prefix_columns(existing, "target_");
                let joined =
                    new_data.join(existing, JoinType::Full, &join_cols, &target_cols, None)?; // full join
                Ok(joined.execute_stream().await?)
            }
            SchemaComparison::Subschema => {
                let existing = session_ctx.read_lance(self.dataset.clone(), true, true)?;
                let columns = schema
                    .field_names()
                    .into_iter()
                    .chain(condition_columns)
                    .map(|s| s.as_str())
                    .chain([ROW_ID, ROW_ADDR])
                    .collect::<Vec<_>>();
                let projected = existing.select_columns(&columns)?;
                // We need to rename the columns from the target table so that they don't conflict with the source table
                let projected = Self::prefix_columns(projected, "target_");
                // We aren't supporting inserts or deletes right now, so we can use inner join
                let join_type = if self.params.insert_not_matched {
                    JoinType::Left
                } else {
                    JoinType::Inner
                };
                let joined = new_data.join(projected, join_type, &join_cols, &target_cols, None)?;
                Ok(joined.execute_stream().await?)
            }
        }
    }

    /// Executes the merge insert job from a one-shot stream source.
    ///
    /// This will take in the source, merge it with the existing target data, and insert new
    /// rows, update existing rows, and delete existing rows.
    ///
    /// A stream can only be read once, so when `conflict_retries > 0` the stream is
    /// staged for replay on each retry. By default this uses memory before
    /// spilling to disk. With a caller runtime, it starts on disk. See
    /// [`super::MergeInsertBuilder::spill_for_retry`] to fail fast instead, and
    /// [`Self::execute_batches`] / [`Self::execute_provider`] for sources that can
    /// be scanned again on each retry.
    pub async fn execute(
        self,
        source: SendableRecordBatchStream,
    ) -> Result<(Arc<Dataset>, MergeStats)> {
        let scope = OperationScope::start(ObservedOperation::MergeInsert, || None)?;
        let (provider, source_mode) = self.stream_source_to_provider(source).await?;
        self.execute_inner(provider, source_mode, scope).await
    }

    /// Executes the merge insert job from a re-scannable [`TableProvider`].
    ///
    /// This is the canonical entry point: [`Self::execute`] and
    /// [`Self::execute_batches`] are thin wrappers that build a provider and call
    /// this method. Retries re-read the provider directly. Within each legacy
    /// indexed attempt, one scan is captured in a bounded replay so the index probe and
    /// final join cannot observe different source snapshots. The provider's
    /// reported statistics (e.g. from a [`MemTable`] or file source) also let
    /// DataFusion optimize non-indexed merge joins.
    ///
    /// The provider's batches are used as they are. If a dictionary in them holds
    /// more entries than its key type addresses (129 or more under `Int8`), the
    /// merge can panic in arrow. [`Self::execute`] and [`Self::execute_batches`]
    /// drop such entries, as does
    /// [`trim_batch_dictionaries`].
    ///
    /// [`MemTable`]: datafusion::datasource::MemTable
    pub async fn execute_provider(
        self,
        provider: Arc<dyn TableProvider>,
    ) -> Result<(Arc<Dataset>, MergeStats)> {
        let scope = OperationScope::start(ObservedOperation::MergeInsert, || None)?;
        // TableProvider supports repeated scans, but does not guarantee that
        // separate scans observe the same rows.
        self.execute_inner(provider, SourceProviderMode::Rescannable, scope)
            .await
    }

    fn dataset_source_provider(source: Arc<Dataset>) -> Arc<dyn TableProvider> {
        Arc::new(
            LanceTableProvider::new(source, false, false)
                .with_blob_handling(lance_core::datatypes::BlobHandling::default()),
        )
    }

    /// Executes the merge insert job from a native Lance dataset source.
    ///
    /// The dataset handle is scanned directly through [`LanceTableProvider`],
    /// including on conflict retries.
    ///
    /// # Examples
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::{MergeInsertBuilder, WhenMatched, WhenNotMatched};
    /// # use std::sync::Arc;
    /// # async fn example(source: Arc<Dataset>, target: Arc<Dataset>) -> Result<()> {
    /// let (merged, _stats) =
    ///     MergeInsertBuilder::try_new(target.clone(), vec!["id".to_string()])?
    ///         .when_matched(WhenMatched::UpdateAll)
    ///         .when_not_matched(WhenNotMatched::InsertAll)
    ///         .try_build()?
    ///         .execute_dataset(source.clone())
    ///         .await?;
    /// let _ = merged;
    ///
    /// let plan = MergeInsertBuilder::try_new(target, vec!["id".to_string()])?
    ///     .when_matched(WhenMatched::UpdateAll)
    ///     .when_not_matched(WhenNotMatched::InsertAll)
    ///     .try_build()?
    ///     .analyze_plan_dataset(source)
    ///     .await?;
    /// let _ = plan;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn execute_dataset(self, source: Arc<Dataset>) -> Result<(Arc<Dataset>, MergeStats)> {
        self.execute_provider(Self::dataset_source_provider(source))
            .await
    }

    /// Executes the merge insert job from materialized record batches.
    ///
    /// The batches are wrapped in an in-memory [`MemTable`], which is re-scannable
    /// (retries replay from memory, never spilling) and reports exact statistics to
    /// the merge join. This is the preferred entry point when the full source is
    /// already in memory.
    pub async fn execute_batches(
        self,
        batches: Vec<RecordBatch>,
    ) -> Result<(Arc<Dataset>, MergeStats)> {
        let scope = OperationScope::start(ObservedOperation::MergeInsert, || None)?;
        let provider = self.batches_to_provider(batches)?;
        self.execute_inner(provider, SourceProviderMode::StableSnapshot, scope)
            .await
    }

    /// Like [`Self::execute_batches`] but returns the uncommitted transaction.
    ///
    /// Use [`CommitBuilder`] to commit the returned transaction.
    pub async fn execute_uncommitted_batches(
        self,
        batches: Vec<RecordBatch>,
    ) -> Result<UncommittedMergeInsert> {
        let provider = self.batches_to_provider(batches)?;
        self.execute_uncommitted_observed(provider, SourceProviderMode::StableSnapshot)
            .await
    }

    /// Like [`Self::execute_uncommitted_batches`] for a native Lance dataset.
    ///
    /// # Examples
    ///
    /// ```
    /// # use datafusion::catalog::TableProvider;
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::{MergeInsertBuilder, WhenMatched, WhenNotMatched};
    /// # use std::sync::Arc;
    /// # async fn example(
    /// #     source: Arc<Dataset>,
    /// #     provider: Arc<dyn TableProvider>,
    /// #     target: Arc<Dataset>,
    /// # ) -> Result<()> {
    /// let dataset_result =
    ///     MergeInsertBuilder::try_new(target.clone(), vec!["id".to_string()])?
    ///         .when_matched(WhenMatched::UpdateAll)
    ///         .when_not_matched(WhenNotMatched::InsertAll)
    ///         .try_build()?
    ///         .execute_uncommitted_dataset(source)
    ///         .await?;
    ///
    /// let provider_result =
    ///     MergeInsertBuilder::try_new(target, vec!["id".to_string()])?
    ///         .when_matched(WhenMatched::UpdateAll)
    ///         .when_not_matched(WhenNotMatched::InsertAll)
    ///         .try_build()?
    ///         .execute_uncommitted_provider(provider)
    ///         .await?;
    /// let _ = (dataset_result, provider_result);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn execute_uncommitted_dataset(
        self,
        source: Arc<Dataset>,
    ) -> Result<UncommittedMergeInsert> {
        self.execute_uncommitted_observed(
            Self::dataset_source_provider(source),
            SourceProviderMode::Rescannable,
        )
        .await
    }

    /// Like [`Self::execute_uncommitted_batches`] for a re-scannable provider.
    ///
    /// See [`Self::execute_uncommitted_dataset`] for a compiling example, and
    /// [`Self::execute_provider`] for what the provider's dictionaries may hold.
    pub async fn execute_uncommitted_provider(
        self,
        provider: Arc<dyn TableProvider>,
    ) -> Result<UncommittedMergeInsert> {
        self.execute_uncommitted_observed(provider, SourceProviderMode::Rescannable)
            .await
    }

    /// Wrap materialized batches in a multi-partition in-memory [`MemTable`].
    fn batches_to_provider(&self, batches: Vec<RecordBatch>) -> Result<Arc<dyn TableProvider>> {
        let schema = batches
            .first()
            .map(|batch| batch.schema())
            .unwrap_or_else(|| Arc::new(Schema::from(self.dataset.schema())));
        let batches = batches
            .into_iter()
            .map(trim_batch_dictionaries)
            .collect::<Vec<_>>();
        // FirstSeen needs a defined encounter order. Keep materialized batches in
        // their caller-provided order; other modes retain parallel source scans.
        let partitions = if self.params.source_dedupe_behavior == SourceDedupeBehavior::FirstSeen {
            vec![batches]
        } else {
            Self::batches_into_partitions(batches)
        };
        Ok(Arc::new(MemTable::try_new(schema, partitions)?))
    }

    /// Distribute batches round-robin across up to `num_compute_intensive_cpus`
    /// partitions, so a [`MemTable`] built from them can be scanned in parallel.
    /// Always returns at least one (possibly empty) partition so an empty source
    /// still produces a valid provider.
    fn batches_into_partitions(batches: Vec<RecordBatch>) -> Vec<Vec<RecordBatch>> {
        let num_partitions = batches.len().min(get_num_compute_intensive_cpus()).max(1);
        let mut partitions = vec![Vec::new(); num_partitions];
        for (idx, batch) in batches.into_iter().enumerate() {
            partitions[idx % num_partitions].push(batch);
        }
        partitions
    }

    async fn scan_source(
        &self,
        provider: Arc<dyn TableProvider>,
    ) -> Result<SendableRecordBatchStream> {
        if self.uses_caller_runtime {
            let session = &self.spill_session_context;
            let plan = provider.scan(&session.state(), None, &[], None).await?;
            Ok(execute_stream(plan, session.task_ctx())?)
        } else {
            provider_to_stream(provider).await
        }
    }

    /// Wrap a one-shot stream source in a provider, returning whether it can be
    /// replayed across retries.
    ///
    /// With retries enabled and spilling allowed, the stream is drained into a
    /// replayable spill. Otherwise any conflict fails fast.
    async fn stream_source_to_provider(
        &self,
        source: SendableRecordBatchStream,
    ) -> Result<(Arc<dyn TableProvider>, SourceProviderMode)> {
        if self.stream_source_mode() == SourceProviderMode::RetryReplay {
            // Replay buffers live outside the DataFusion pool. When a caller
            // supplies the budget, spool from the first batch instead of keeping
            // the default in-memory allowance on top of it.
            let memory_limit = if self.uses_caller_runtime {
                0
            } else {
                100 * 1024 * 1024
            };
            let source = trim_source_dictionaries(source);
            let provider =
                analysis::replay(source, memory_limit, &self.spill_session_context).await?;
            Ok((provider, SourceProviderMode::RetryReplay))
        } else {
            Ok((one_shot_provider(source)?, SourceProviderMode::OneShot))
        }
    }

    /// Run the retry loop against a provider, re-scanning it on each attempt.
    ///
    /// `source_mode` indicates whether the provider can be scanned more than once
    /// and whether those scans share one materialized snapshot. One-shot sources
    /// disable retries; arbitrary providers are re-scanned once per attempt.
    /// Every attempt reports its stages into `scope`.
    async fn execute_inner(
        self,
        provider: Arc<dyn TableProvider>,
        source_mode: SourceProviderMode,
        scope: OperationScope,
    ) -> Result<(Arc<Dataset>, MergeStats)> {
        let provider = source_in_table_representation(
            provider,
            self.dataset.schema(),
            self.params.write_version(&self.dataset),
        )?;
        let dataset = self.dataset.clone();
        let config = RetryConfig {
            max_retries: if source_mode.supports_retries() {
                self.params.conflict_retries
            } else {
                0
            },
            retry_timeout: self.params.retry_timeout,
        };

        let wrapper = MergeInsertJobWithProvider {
            job: self,
            provider,
            source_mode,
            prepared_source: (source_mode == SourceProviderMode::RetryReplay)
                .then(|| Arc::new(PreparedSource::new())),
            attempt_count: Arc::new(AtomicU32::new(0)),
        };

        let result = Box::pin(execute_with_retry(
            wrapper,
            dataset,
            config,
            &scope.stages(),
        ))
        .await?;
        scope.finish();
        Ok(result)
    }

    /// Execute the merge insert job without committing the changes.
    ///
    /// Use [`CommitBuilder`] to commit the returned transaction.
    pub async fn execute_uncommitted(
        self,
        source: impl StreamingWriteSource,
    ) -> Result<UncommittedMergeInsert> {
        let stream = source.into_stream();
        self.execute_uncommitted_observed(one_shot_provider(stream)?, SourceProviderMode::OneShot)
            .await
    }

    pub(in crate::dataset) fn with_staged_context(
        mut self,
        context: super::StagedWriteContext,
    ) -> Self {
        self.staged_context = Some(context);
        self
    }

    pub(in crate::dataset) async fn execute_uncommitted_output(
        self,
        source: impl StreamingWriteSource,
    ) -> Result<MergeInsertOutput> {
        let stream = source.into_stream();
        self.execute_uncommitted_output_impl(
            one_shot_provider(stream)?,
            SourceProviderMode::OneShot,
            None,
        )
        .await
    }

    pub(in crate::dataset) async fn execute_uncommitted_output_batches(
        self,
        batches: Vec<RecordBatch>,
    ) -> Result<MergeInsertOutput> {
        let provider = self.batches_to_provider(batches)?;
        self.execute_uncommitted_output_impl(provider, SourceProviderMode::StableSnapshot, None)
            .await
    }

    /// [`Self::execute_uncommitted_impl`] as an observed operation of its own,
    /// for the entry points that do not commit.
    async fn execute_uncommitted_observed(
        self,
        provider: Arc<dyn TableProvider>,
        source_mode: SourceProviderMode,
    ) -> Result<UncommittedMergeInsert> {
        let scope = OperationScope::start(ObservedOperation::MergeInsert, || None)?;
        let stage = scope.stages().start("execute");
        let data = self
            .execute_uncommitted_impl(provider, source_mode, None)
            .await?;
        stage.complete();
        scope.finish();
        Ok(data.uncommitted)
    }

    /// How [`Self::stream_source_to_provider`] wraps a streamed source.
    fn stream_source_mode(&self) -> SourceProviderMode {
        if self.params.conflict_retries > 0 && self.params.spill_for_retry {
            SourceProviderMode::RetryReplay
        } else {
            SourceProviderMode::OneShot
        }
    }

    /// Plans the merge; execute the plan with the returned budget's task context.
    ///
    /// A hash join collects one side into a hash table and streams the other
    /// through it. [`choose_build_side`] picks that side from size estimates, so
    /// memory scales with the smaller input rather than always with the table.
    async fn create_plan_with_source(
        self,
        route: PlanRoute,
        provider: Arc<dyn TableProvider>,
        source_mode: SourceProviderMode,
        prepared_source: Option<&PreparedSource>,
        build_side: BuildSideChoice,
    ) -> Result<PlannedMerge> {
        // Goal: we shouldn't manually have to specify which columns to scan.
        //       DataFusion's optimizer should be able to automatically perform
        //       projection pushdown for us.
        // Goal: we shouldn't have to add new branches in this code to handle
        //       indexed vs non-indexed cases. That should be handled by optimizer rules.
        let dataset_schema: Schema = self.dataset.schema().into();
        // Parse conditions before probing a reader that can only be consumed once.
        let update_condition = parse_update_condition(&self.params, &dataset_schema)?;
        let delete_condition = parse_delete_condition(&self.params)?;
        let mut condition_target_cols = update_condition
            .as_ref()
            .map(|cond| condition_target_columns(cond, self.dataset.schema()))
            .unwrap_or_default();
        if let Some(cond) = delete_condition.as_ref() {
            condition_target_cols.extend(condition_target_columns(cond, self.dataset.schema()));
        }
        // Every source build keeps join reordering off; whether it may fall
        // back to the target does not change its budget.
        let source_budget = MergeBudget::new(
            &self,
            BuildPlan::Source {
                fallback_to_target: false,
            },
        )
        .await?;
        let use_index_join = matches!(route.join_strategy, PlanJoinStrategy::Index { .. });
        // External readers can hold the only read overdraft under another query
        // while the join waits for a cold index read or the uncovered scan.
        // Native scans share the join's task context. Preserve partition order
        // for FirstSeen when draining other providers.
        let provider = if use_index_join
            && !source_mode.has_stable_snapshot()
            && self.dataset.session.read_budget().is_some()
            && !provider.is::<LanceTableProvider>()
        {
            let session = &source_budget.session_ctx;
            let input = provider.scan(&session.state(), None, &[], None).await?;
            let source = SequentialSourcePartitionStream::try_new(input, None, None)?
                .execute(session.task_ctx());
            let memory_limit = if self.uses_caller_runtime {
                0
            } else {
                MergeInsertBudget::new(&self.spill_execution_options).batch_bytes
            };
            analysis::replay(source, memory_limit, &source_budget.session_ctx).await?
        } else {
            provider
        };
        let mut target_provider =
            crate::datafusion::dataframe::LanceTableProvider::new_with_ordering(
                self.dataset.clone(),
                true,
                true,
                false,
            )
            .with_blob_handling(target_blob_handling(&self.dataset));
        if let Some(io_buffer_size) = source_budget.scan.io_bytes {
            target_provider = target_provider.with_io_buffer_size(io_buffer_size);
        }
        if let Some(batch_rows) = source_budget.scan.batch_rows {
            target_provider = target_provider.with_batch_size(batch_rows);
        }
        if route.write != MergeInsertWriteStrategy::RewriteColumns
            && self
                .params
                .carried_lineage_spill_budget(&self.dataset)?
                .is_some()
        {
            target_provider = target_provider.with_row_created_at_version()?;
        }
        let target_provider: Arc<dyn TableProvider> = Arc::new(target_provider);
        // FirstSeen must observe the caller's source order even though the join can
        // reorder batches. Deduplicating source partitions sequentially before
        // the join fixes the winner at that contract boundary.
        // `_rowid` is nullable in Lance's own with_row_id() output, so null
        // keys must be rejected from the source batches rather than from the
        // schema. Wrapping the provider (instead of replacing it) keeps its
        // materialized size and scan statistics for build-side selection.
        let provider = if route::is_row_id_key(&self.params.on) {
            Arc::new(RowIdValidatingProvider::new(provider)) as Arc<dyn TableProvider>
        } else {
            provider
        };
        let source_skipped_duplicates = Arc::new(AtomicU64::new(0));
        let deduplicated_source: Option<Arc<dyn TableProvider>> =
            if self.params.source_dedupe_behavior == SourceDedupeBehavior::FirstSeen {
                let source_plan = provider
                    .scan(&source_budget.session_ctx.state(), None, &[], None)
                    .await?;
                let deduplicated_partition = Arc::new(DeduplicatingSourcePartitionStream::new(
                    source_plan,
                    self.params.on.clone(),
                    source_skipped_duplicates.clone(),
                ));
                Some(Arc::new(StreamingTable::try_new(
                    deduplicated_partition.schema().clone(),
                    vec![deduplicated_partition],
                )?))
            } else {
                None
            };
        let mut inputs = MergePlanInputs {
            source: provider,
            deduplicated_source,
            source_skipped_duplicates,
            target: target_provider,
            route,
            update_condition,
            delete_condition,
        };

        let (budget, logical_plan, build_plan) = match build_side {
            // Index probes stream the source without building a hash table on either side.
            _ if use_index_join => {
                let plan = self.merge_logical_plan(&inputs, &source_budget).await?;
                (
                    source_budget,
                    plan,
                    BuildPlan::Source {
                        fallback_to_target: false,
                    },
                )
            }
            BuildSideChoice::Target => {
                let build_plan = BuildPlan::Target { pinned: true };
                let budget = MergeBudget::new(&self, build_plan).await?;
                let logical_plan = self.merge_logical_plan(&inputs, &budget).await?;
                let logical_plan = self
                    .prepare_streaming_source(
                        logical_plan,
                        &mut inputs.source,
                        &inputs.target,
                        source_mode,
                        prepared_source,
                    )
                    .await?;
                (budget, logical_plan, build_plan)
            }
            BuildSideChoice::Auto => {
                let source_plan = self.merge_logical_plan(&inputs, &source_budget).await?;
                // Probe the source once, before sizing it. A target-build plan
                // below reuses the probed source, since a stream reads only once.
                let source_plan = self
                    .prepare_streaming_source(
                        source_plan,
                        &mut inputs.source,
                        &inputs.target,
                        source_mode,
                        prepared_source,
                    )
                    .await?;
                let target_bytes = self
                    .target_build_bytes(&source_plan, &inputs.target)
                    .await?;
                let source_bytes = in_memory_build_bytes(&inputs.source).await;
                let build_plan = choose_build_side(
                    target_bytes,
                    source_bytes,
                    source_budget.build_bytes,
                    source_mode.has_stable_snapshot(),
                );
                match build_plan {
                    BuildPlan::Source { .. } => (source_budget, source_plan, build_plan),
                    BuildPlan::Target { .. } => {
                        let budget = MergeBudget::new(&self, build_plan).await?;
                        let logical_plan = self.merge_logical_plan(&inputs, &budget).await?;
                        (budget, logical_plan, build_plan)
                    }
                }
            }
        };

        let mut planners: Vec<Arc<dyn ExtensionPlanner + Send + Sync>> =
            vec![Arc::new(MergeInsertPlanner {
                write_params: self.write_params.clone(),
                staged_context: self.staged_context.clone(),
                pending_data_uploads: self.pending_data_uploads.clone(),
            })];
        if use_index_join {
            planners.push(Arc::new(IndexJoinPlanner));
        }
        let planner = DefaultPhysicalPlanner::with_extension_planners(planners);
        // This method already does the optimization for us.
        let plan = planner
            .create_physical_plan(&logical_plan, &budget.session_ctx.state())
            .await?;

        Ok(PlannedMerge {
            plan,
            budget,
            build_plan,
            condition_target_columns: condition_target_cols,
        })
    }

    /// Builds and optimizes the merge's logical plan under `budget`, joining
    /// `source JOIN target` when the budget builds on the source and
    /// `target JOIN source` otherwise.
    async fn merge_logical_plan(
        &self,
        inputs: &MergePlanInputs,
        budget: &MergeBudget,
    ) -> Result<LogicalPlan> {
        let session_ctx = &budget.session_ctx;
        let PlanRoute {
            join_type, write, ..
        } = inputs.route;
        let scan = session_ctx.read_table(inputs.target.clone())?;
        let dataset_schema: Schema = self.dataset.schema().into();
        let provider = inputs.source.clone();
        // Wrap column names in double quotes to preserve case (DataFusion lowercases unquoted identifiers)
        let on_cols = self
            .params
            .on
            .iter()
            .map(|name| quoted_join_column(name))
            .collect::<Vec<_>>();
        let on_cols_refs = on_cols.iter().map(|s| s.as_str()).collect::<Vec<_>>();
        let source_skipped_duplicates = inputs.source_skipped_duplicates.clone();
        let source_df = match &inputs.deduplicated_source {
            Some(deduplicated) => session_ctx.read_table(deduplicated.clone())?,
            None => session_ctx.read_table(provider.clone())?,
        };
        // Capture the source field names *before* aliasing / joining so we
        // can tell which dataset columns are missing from the source and
        // need to be filled from the target side of the join below.
        let source_field_names: std::collections::HashSet<String> = source_df
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        let source_blob_columns = self
            .dataset
            .schema()
            .fields
            .iter()
            .filter(|field| {
                source_field_names.contains(&field.name)
                    && crate::dataset::blob::field_contains_blob_v2(field)
            })
            .map(|field| field.name.clone())
            .collect();
        // Inject a sentinel literal column so we can reliably determine, after the join,
        // whether the source side contributed a row.  This is NULL-safe: even when every
        // ON column is NULL the sentinel lets us distinguish a source-only row from a
        // target-only row (where the sentinel is filled with NULL by the outer join).
        let source_df = source_df
            .with_column(MERGE_SOURCE_SENTINEL, logical_expr::lit(true))
            .map_err(crate::Error::from)?;
        let source_df_aliased = source_df.alias("source")?;
        let scan_aliased = scan.alias("target")?;
        // Every `UpdateIf` / `UpdateIfExpr` condition is evaluated in
        // `MergeConditionExec` after matched-target duplicate detection so a
        // rejected match still claims its target row and discarded duplicates
        // never evaluate the guard. A `DeleteIf` condition that reads target
        // columns is also evaluated after the join so it does not pull them
        // into the target scan.
        let deferred_update_if = inputs.update_condition.clone();
        let (delete_condition, mut deferred_delete_if) = match inputs.delete_condition.clone() {
            Some(condition) if condition_reads_target(&condition, self.dataset.schema()) => {
                (None, Some(condition))
            }
            condition => (condition, None),
        };
        let delete_unmatched = join_type == JoinType::RightAnti;
        let mut df = if budget.build_side == BuildSide::Source {
            source_df_aliased.join(scan_aliased, join_type, &on_cols_refs, &on_cols_refs, None)?
        } else {
            scan_aliased.join(
                source_df_aliased,
                join_type.swap(),
                &on_cols_refs,
                &on_cols_refs,
                None,
            )?
        };
        df = if delete_unmatched {
            // An anti join emits each orphan once, regardless of duplicate source keys.
            // The deletion writer needs only its physical address, even with stable row IDs.
            df.select_columns(&[ROW_ADDR])?
        } else {
            // The session optimizer below simplifies any folded `DeleteIf`
            // condition without the steps Lance adds to keep a filter exact.
            // A condition it would change is evaluated after the join instead.
            // So is one on a struct field, which the optimizer turns into a
            // column before it simplifies the condition again.
            let (state, plan) = df.into_parts();
            let simplify_context = SimplifyContext::builder()
                .with_schema(plan.schema().clone())
                .with_config_options(state.config_options().clone())
                .with_query_execution_start_time(state.execution_props().query_execution_start_time)
                .build();
            let simplifier = ExprSimplifier::new(simplify_context.clone());
            let prepare =
                |condition: Option<Expr>, deferred: &mut Option<Expr>| -> Result<Option<Expr>> {
                    let Some(condition) = condition else {
                        return Ok(None);
                    };
                    let optimized = Planner::optimize_expr_with_context(
                        condition.clone(),
                        simplify_context.clone(),
                    )?;
                    let has_struct_field = optimized.exists(|expr| {
                        Ok(expr.placement() == ExpressionPlacement::MoveTowardsLeafNodes)
                    })?;
                    if !has_struct_field && simplifier.simplify(optimized.clone())? == optimized {
                        return Ok(Some(optimized));
                    }
                    *deferred = Some(condition);
                    Ok(None)
                };
            let action = merge_insert_action(
                &self.params,
                prepare(delete_condition, &mut deferred_delete_if)?,
            )?;
            DataFrame::new(state, plan).with_column(MERGE_ACTION_COLUMN, action)?
        };

        // Partial-schema upsert: fill the dataset columns the source does not
        // carry from the target side of the join.
        //
        // `RewriteColumns` patches the source columns into the fragments that
        // already hold the matched rows, so the missing columns keep their
        // stored values and must not be filled here. Skipping the fill is also
        // what keeps them out of the target scan's projection.
        //
        // Only an update writes back a row that already exists, so only it
        // needs the stored values. Every other row written is an insert, whose
        // target side the join leaves NULL, so without an update the columns are
        // filled with NULL and not scanned. A deferred `DeleteIf` reads its
        // columns through the fill (`MergeConditionExec`), so those are still
        // filled from the target.
        if write != MergeInsertWriteStrategy::RewriteColumns && !delete_unmatched {
            // Exhaustive, so a new variant has to decide whether it updates.
            let updates = match self.params.when_matched {
                WhenMatched::UpdateAll
                | WhenMatched::UpdateIf(_)
                | WhenMatched::UpdateIfExpr(_) => true,
                WhenMatched::DoNothing | WhenMatched::Fail | WhenMatched::Delete => false,
            };
            let delete_if_columns = deferred_delete_if
                .iter()
                .flat_map(|condition| condition.column_refs())
                .map(|column| column.name.as_str())
                .collect::<HashSet<_>>();
            df = fill_missing_target_columns(df, &dataset_schema, &source_field_names, |name| {
                updates || delete_if_columns.contains(name)
            })?;
        }

        let (session_state, logical_plan) = df.into_parts();

        let write_node = logical_plan::MergeInsertWriteNode::new(
            logical_plan,
            self.dataset.clone(),
            self.params.clone(),
            source_skipped_duplicates,
            write,
            self.spill_session_context.clone(),
            self.spill_execution_options.clone(),
            source_blob_columns,
            logical_plan::DeferredConditions {
                update_if: deferred_update_if,
                delete_if: deferred_delete_if,
            },
        );
        let logical_plan = LogicalPlan::Extension(Extension {
            node: Arc::new(write_node),
        });

        let session_state = if let PlanJoinStrategy::Index {
            max_uncovered_map_bytes,
        } = inputs.route.join_strategy
        {
            let Some(Some(key)) = self.key_lookup_index.get() else {
                return Err(Error::internal("Missing lookup index for index join"));
            };
            SessionStateBuilder::new_from_existing(session_state)
                .with_optimizer_rule(Arc::new(IndexJoinRule::new(
                    key.clone(),
                    max_uncovered_map_bytes,
                )))
                .build()
        } else {
            session_state
        };
        Ok(session_state.optimize(&logical_plan)?)
    }

    /// Estimated peak bytes of a hash-join build over the target, or `None`
    /// when the optimized `plan` projects a variable-width target column (or a
    /// fragment lacks a row count), whose size cannot be known before reading.
    async fn target_build_bytes(
        &self,
        plan: &LogicalPlan,
        target: &Arc<dyn TableProvider>,
    ) -> Result<Option<u64>> {
        let Some(projected) = projected_scan_schema(plan, target) else {
            return Ok(None);
        };
        let Some(row_bytes) = projected
            .fields()
            .iter()
            .map(|field| fixed_width_bytes(field.data_type()))
            .sum::<Option<u64>>()
        else {
            return Ok(None);
        };
        let fragments = self.dataset.load_all_fragments().await?;
        let Some(rows) = fragments
            .iter()
            .map(|fragment| fragment.num_rows().map(|rows| rows as u64))
            .sum::<Option<u64>>()
        else {
            return Ok(None);
        };
        Ok(Some(hash_join_build_bytes(
            rows,
            rows.saturating_mul(row_bytes),
        )))
    }

    /// Plans and runs one v2 attempt, retrying once with the target as the
    /// build side when the plan chose a stable source of unknown size and
    /// that build exhausted the memory pool (see
    /// [`Self::run_with_target_fallback`]). The retry replays the same source
    /// rows. A rescannable provider never takes this retry (see
    /// [`choose_build_side`]), so it is scanned once per attempt.
    async fn execute_uncommitted_v2(
        self,
        route: PlanRoute,
        provider: Arc<dyn TableProvider>,
        source_mode: SourceProviderMode,
        prepared_source: Option<&PreparedSource>,
    ) -> Result<MergeInsertOutput> {
        let (_, output) = self
            .run_with_target_fallback(
                route,
                provider,
                source_mode,
                prepared_source,
                Self::execute_planned,
                source_build_exhausted_pool,
                |_| std::future::ready(()),
            )
            .await?;
        output
    }

    /// Plans the merge with [`BuildSideChoice::Auto`] and runs the plan with
    /// `run`. If that plan lets the source build fall back to the target and
    /// `exhausted_pool` finds that the source's hash table exhausted the pool,
    /// calls `before_retry` with the failed plan, then plans with the target
    /// as the build side and runs that plan instead.
    ///
    /// Returns the plan that ran last and what `run` returned for it.
    ///
    /// `run` and `before_retry` take the plan by value and return futures
    /// that borrow nothing from it: a future borrowing its argument (an async
    /// closure over `&PlannedMerge`) is not provably `Send` for every
    /// lifetime, and callers such as the Python bindings spawn these merges.
    #[allow(
        clippy::too_many_arguments,
        reason = "The fallback is generic over how each plan runs and what a retry discards"
    )]
    async fn run_with_target_fallback<T, RunFuture, RetryFuture>(
        &self,
        route: PlanRoute,
        provider: Arc<dyn TableProvider>,
        source_mode: SourceProviderMode,
        prepared_source: Option<&PreparedSource>,
        mut run: impl FnMut(PlannedMerge) -> RunFuture,
        exhausted_pool: impl Fn(&T) -> bool,
        before_retry: impl FnOnce(PlannedMerge) -> RetryFuture,
    ) -> Result<(PlannedMerge, T)>
    where
        RunFuture: Future<Output = T>,
        RetryFuture: Future<Output = ()>,
    {
        let planned = self
            .clone_for_retry()
            .create_plan_with_source(
                route,
                provider.clone(),
                source_mode,
                prepared_source,
                BuildSideChoice::Auto,
            )
            .await?;
        let outcome = run(planned.clone()).await;
        if !(planned.build_plan.falls_back_to_target() && exhausted_pool(&outcome)) {
            return Ok((planned, outcome));
        }
        info!(
            "merge_insert source hash table exhausted the memory pool; retrying with the target as the build side"
        );
        // Only a source build falls back, and it is the build side of a
        // `CollectLeft` join, which emits no row until its build completes.
        // The failed attempt therefore passed nothing to the writer and wrote
        // no data files or blob payloads: the retry has nothing to clean up.
        before_retry(planned).await;
        let planned = self
            .clone_for_retry()
            .create_plan_with_source(
                route,
                provider,
                source_mode,
                prepared_source,
                BuildSideChoice::Target,
            )
            .await?;
        let outcome = run(planned.clone()).await;
        Ok((planned, outcome))
    }

    async fn execute_planned(planned: PlannedMerge) -> Result<MergeInsertOutput> {
        let PlannedMerge {
            plan,
            budget,
            condition_target_columns,
            ..
        } = planned;

        // Execute the plan
        // Assert that we have exactly one partition since we're designed for single-partition execution
        let partition_count = plan.properties().output_partitioning().partition_count();

        if partition_count != 1 {
            return Err(Error::invalid_input(format!(
                "Expected exactly 1 partition, got {}",
                partition_count
            )));
        }

        // Execute partition 0 (the only partition)
        let mut stream = plan.execute(0, budget.session_ctx.task_ctx())?;

        // Assert that the execution produces no output (this is a write operation)
        if let Some(batch) = stream.next().await {
            let batch = match batch {
                Ok(batch) => batch,
                Err(error) => {
                    if let Some(payloads) = created_blob_payloads(plan.as_ref()) {
                        payloads.delete_all().await;
                    }
                    return Err(error.into());
                }
            };
            if batch.num_rows() > 0 {
                if let Some(payloads) = created_blob_payloads(plan.as_ref()) {
                    payloads.delete_all().await;
                }
                return Err(Error::invalid_input(format!(
                    "Expected no output from write operation, got {} rows",
                    batch.num_rows()
                )));
            }
        }

        let mut output = take_exec_output(plan.as_ref()).ok_or_else(|| {
            Error::internal("Merge output not available - execution may not have completed")
        })?;
        output.condition_target_columns = condition_target_columns;
        Ok(output)
    }

    /// Whether the source is a merge-owned stream, including one wrapped for
    /// `_rowid` null-key validation. Probing such a source reads it through the
    /// validating scan, so the probed rows are already checked.
    fn is_streaming_provider(provider: &Arc<dyn TableProvider>) -> bool {
        provider.is::<StreamingTable>()
            || provider
                .downcast_ref::<RowIdValidatingProvider>()
                .is_some_and(|validating| validating.provider.is::<StreamingTable>())
    }

    /// Inspect only merge-owned streams on the full-table path. EOF lets the
    /// optimizer compare actual source statistics with those of the target.
    ///
    /// When the source is replaced in `plan`, `provider` is replaced too, so a
    /// later plan of the same attempt reads the probed source.
    async fn prepare_streaming_source(
        &self,
        plan: LogicalPlan,
        provider: &mut Arc<dyn TableProvider>,
        target_provider: &Arc<dyn TableProvider>,
        source_mode: SourceProviderMode,
        prepared_source: Option<&PreparedSource>,
    ) -> Result<LogicalPlan> {
        if !matches!(
            source_mode,
            SourceProviderMode::OneShot | SourceProviderMode::RetryReplay
        ) || !Self::is_streaming_provider(provider)
            || self.params.source_dedupe_behavior == SourceDedupeBehavior::FirstSeen
            || !self
                .params
                .on
                .iter()
                .all(|key| provider.schema().column_with_name(key).is_some())
        {
            return Ok(plan);
        }

        let target_rows: usize = self
            .dataset
            .load_all_fragments()
            .await?
            .iter()
            .filter_map(Fragment::num_rows)
            .sum();
        let mut source_scan = None;
        let mut target_projection = None;
        plan.apply(|node| {
            if let LogicalPlan::TableScan(scan) = node
                && let Ok(scan_provider) = source_as_provider(&scan.source)
            {
                if Arc::ptr_eq(&scan_provider, provider) {
                    source_scan = Some(scan.source.clone());
                } else if Arc::ptr_eq(&scan_provider, target_provider) {
                    target_projection = Some(scan.projected_schema.clone());
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        let Some(source_scan) = source_scan else {
            return Ok(plan);
        };
        if target_rows < MIN_TARGET_ROWS_FOR_SOURCE_STATS {
            let Some(projection) = target_projection else {
                return Ok(plan);
            };
            // Use the projection DataFusion chose for this merge, including the
            // target provider's blob representation and any system columns.
            let schema = projection.as_arrow();
            let measured = column_width::resolve(
                &self.dataset.table_state.metadata_cache,
                self.dataset.manifest().version,
                self.dataset.table_state.manifest_location.e_tag.as_deref(),
                schema
                    .fields()
                    .iter()
                    .map(AsRef::as_ref)
                    .filter(|field| !schema_fixes_width(field.data_type())),
            )
            .await;
            let width = estimated_projected_bytes_per_row(schema, self.dataset.schema(), &measured);
            if width * (target_rows as f64) < MIN_TARGET_BYTES_FOR_SOURCE_STATS {
                return Ok(plan);
            }
        }

        let source = provider.clone();
        let replacement: Arc<dyn TableProvider> =
            match prepared_source.and_then(PreparedSource::get) {
                Some(Some(table)) => table.clone(),
                Some(None) => return Ok(plan),
                None => match source_stats::probe(self.scan_source(source).await?).await? {
                    source_stats::ProbedSource::Complete(table) => {
                        let table = Arc::new(table);
                        if let Some(prepared_source) = prepared_source {
                            let _ = prepared_source.set(Some(table.clone()));
                        }
                        table
                    }
                    source_stats::ProbedSource::Streaming(stream) => {
                        if let Some(prepared_source) = prepared_source {
                            let _ = prepared_source.set(None);
                        }
                        one_shot_provider(stream)?
                    }
                },
            };
        *provider = replacement.clone();
        // The replacement preserves the original schema and supplies statistics
        // (on EOF) before physical join selection. Keep the optimized projection.
        let replacement = provider_as_source(replacement);
        Ok(plan
            .transform_up(|node| match node {
                LogicalPlan::TableScan(mut scan) if Arc::ptr_eq(&scan.source, &source_scan) => {
                    scan.source = replacement.clone();
                    Ok(Transformed::yes(LogicalPlan::TableScan(scan)))
                }
                node => Ok(Transformed::no(node)),
            })?
            .data)
    }

    /// Build the uncommitted merge-insert transaction and owned storage artifacts.
    async fn execute_uncommitted_impl(
        self,
        provider: Arc<dyn TableProvider>,
        source_mode: SourceProviderMode,
        prepared_source: Option<&PreparedSource>,
    ) -> Result<MergeInsertAttemptData> {
        let dataset = self.dataset.clone();
        let params = self.params.clone();
        let transaction_properties = self.transaction_properties.clone();
        let pending_data_uploads = self.pending_data_uploads.clone();
        let output =
            Box::pin(self.execute_uncommitted_output_impl(provider, source_mode, prepared_source))
                .await?;
        let artifacts = output.commit_artifacts();
        let stats = output.stats.clone();
        let affected_rows = output.affected_rows().cloned();
        let inserted_rows_filter = output.inserted_rows_filter.clone();
        let transaction = match output
            .into_transaction(&dataset, &params, transaction_properties)
            .await
        {
            Ok(tx) => tx,
            Err(err) => {
                if let Some(pending) = &pending_data_uploads {
                    let _ = pending.wait_all().await;
                }
                artifacts
                    .reclaim(&dataset.table_state.storage, &dataset.table_state.base)
                    .await;
                return Err(err);
            }
        };
        Ok(MergeInsertAttemptData {
            uncommitted: UncommittedMergeInsert {
                transaction,
                affected_rows,
                stats,
                inserted_rows_filter,
            },
            artifacts,
            pending_data_uploads,
        })
    }

    async fn execute_uncommitted_output_impl(
        self,
        provider: Arc<dyn TableProvider>,
        source_mode: SourceProviderMode,
        prepared_source: Option<&PreparedSource>,
    ) -> Result<MergeInsertOutput> {
        let provider = source_in_table_representation(
            provider,
            self.dataset.schema(),
            self.params.write_version(&self.dataset),
        )?;
        self.validate_source(provider.schema().as_ref())?;
        let (route, indexed_keys) = self.resolve_route(provider.schema().as_ref()).await?;
        match route.engine {
            EngineRoute::Plan(plan_route) => {
                self.execute_uncommitted_v2(plan_route, provider, source_mode, prepared_source)
                    .await
            }
            EngineRoute::Legacy(legacy_route) => {
                self.execute_legacy(
                    &route.shape,
                    legacy_route,
                    indexed_keys,
                    provider,
                    source_mode,
                )
                .await
            }
        }
    }

    /// Run the merge on the legacy engine. The source must have passed
    /// [`Self::validate_source`].
    async fn execute_legacy(
        self,
        source_shape: &SourceShape,
        route: LegacyRoute,
        indexed_keys: Vec<(String, IndexMetadata)>,
        provider: Arc<dyn TableProvider>,
        source_mode: SourceProviderMode,
    ) -> Result<MergeInsertOutput> {
        let target_bases_info = resolve_target_bases(&self.dataset, &self.params).await?;

        let source_schema = provider.schema();
        let full_schema = self.dataset.schema();
        let is_full_schema = *source_shape == SourceShape::Full;
        let source_projection = if is_full_schema {
            Some(Arc::new(canonical_source_schema(
                source_schema.as_ref(),
                &Schema::from(full_schema),
            )?))
        } else {
            None
        };
        let source_schema = source_projection.clone().unwrap_or(source_schema);
        // Both joins must also take the target columns the condition reads.
        let update_condition =
            MergerCondition::try_new(&self.params, full_schema, source_schema.as_ref())?;
        let mut cond_target_cols = update_condition
            .as_ref()
            .map(|condition| condition.target_columns.clone())
            .unwrap_or_default();
        if let Some(delete_cond) = parse_delete_condition(&self.params)? {
            cond_target_cols.extend(condition_target_columns(&delete_cond, full_schema));
        }
        let condition_columns = update_condition
            .as_ref()
            .map(|condition| condition.target_only_columns.clone())
            .unwrap_or_default();
        let source_comparison = route::classify_legacy_source(
            source_schema.as_ref(),
            full_schema,
            self.params.write_version(&self.dataset),
        )?;
        route.check_supported()?;
        // Datafusion doesn't allow duplicate column names, so both joins prefix
        // the target's columns with `target_`.
        let source_skipped_duplicates = Arc::new(AtomicU64::new(0));
        let joined = match route.join {
            LegacyJoin::IndexProbe => {
                self.create_indexed_scan_joined_stream(
                    provider,
                    source_mode,
                    indexed_keys,
                    source_projection,
                    source_comparison,
                    // This join projects a struct to the source's fields, so it
                    // also takes the nested fields the condition reads.
                    update_condition.as_ref(),
                    source_skipped_duplicates.clone(),
                )
                .await?
            }
            LegacyJoin::FullTable => {
                self.create_full_table_joined_stream(
                    provider,
                    source_projection,
                    source_comparison,
                    &condition_columns,
                    source_skipped_duplicates.clone(),
                )
                .await?
            }
        };
        let inserted_rows_filter = self
            .params
            .primary_key_field_ids(full_schema)
            .filter(|_| self.params.insert_not_matched)
            .map(KeyExistenceFilterBuilder::new);
        let preserve_row_lineage_below = self
            .staged_context
            .as_ref()
            .and_then(|context| context.preserve_row_lineage_below);
        // A partly supplied struct only reaches this engine, so the check on
        // its target rows lives in the merger.
        let partial_structs = PartialStruct::from_source(
            source_schema.fields(),
            &self.params.on,
            &full_schema.fields,
        );
        let merger = Merger::try_new(
            self.params.clone(),
            update_condition,
            source_schema,
            joined.schema().as_ref(),
            !is_full_schema,
            self.dataset.manifest.uses_stable_row_ids(),
            preserve_row_lineage_below,
            inserted_rows_filter,
            partial_structs,
        )?;
        let merge_statistics = merger.merge_stats.clone();
        let deleted_rows = merger.deleted_rows.clone();
        let updating_row_ids = merger.updating_row_ids.clone();
        let inserted_rows_filter = merger.inserted_rows_filter.clone();
        let order_updates_first = merger.with_row_id;
        let merger_schema = merger.output_schema().clone();
        let stream = joined
            .and_then(move |batch| merger.clone().execute_batch(batch))
            .try_flatten();
        let stream: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(merger_schema, stream));
        let split_legacy_full_schema = route.write == MergeInsertWriteStrategy::RewriteRows
            && self.staged_context.is_some()
            && order_updates_first;
        let stream = if order_updates_first && !split_legacy_full_schema {
            row_ids::updates_before_inserts(stream, &self.spill_session_context).await?
        } else {
            stream
        };

        let deletion_write_options = self
            .staged_context
            .as_ref()
            .map(|c| &c.deletion_write_options);
        // A pure delete (no inserts) writes nothing: the merger emits no
        // batches and only records the matched row ids.
        let mut cleanup_bases = target_bases_info.clone();
        let mut created_blob_payloads = None;
        let (write_result, inserted_rows_filter) = if route.write
            == MergeInsertWriteStrategy::DeleteOnly
        {
            cleanup_bases = None;
            // Consume the stream so the merger records the matched row ids in
            // `deleted_rows`; it produces no batches.
            let drained: Vec<RecordBatch> = stream.try_collect().await?;
            debug_assert!(drained.is_empty(), "delete-only merge must not emit rows");

            let removed_row_addrs = RoaringTreemap::from_iter(
                Arc::into_inner(deleted_rows).unwrap().into_inner().unwrap(),
            );

            let deletions = write_deletions(
                self.dataset.table_view(),
                &removed_row_addrs,
                deletion_write_options.unwrap_or(&DeletionWriteOptions::default()),
            )
            .await?;

            let write_result = MergeInsertWriteResult::RewriteRows {
                deletions,
                updated_fragments: Vec::new(),
                inserted_fragments: Vec::new(),
                fields_for_preserving_frag_bitmap: all_preserving_field_ids(full_schema),
                affected_rows: Some(RowAddrTreeMap::from(removed_row_addrs)),
            };
            (write_result, None)
        } else if route.write == MergeInsertWriteStrategy::RewriteColumns {
            // Partial-schema merge: rewrite the provided columns into existing
            // fragments in place.
            let blob_inventory = analysis::scope(&self.spill_session_context)
                .map(|scope| scope.blobs.clone())
                .unwrap_or_default();
            let write_result = Self::update_fragments(
                self.dataset.clone(),
                stream,
                target_bases_info,
                &self.spill_session_context,
                &self.spill_execution_options,
                self.params.write_version(&self.dataset),
                &self.params.on,
                self.write_params.clone(),
                self.params.write_mode == MergeInsertWriteMode::Auto,
                blob_inventory.clone(),
                deletion_write_options,
                self.pending_data_uploads.clone(),
            )
            .await?;
            if !blob_inventory.is_empty() {
                created_blob_payloads = Some(blob_inventory);
            }

            let inserted_rows_filter = inserted_rows_filter
                .lock()
                .map_err(|_| Error::internal("Merge insert key filter lock poisoned"))?
                .as_ref()
                .map(KeyExistenceFilterBuilder::build);
            (write_result, inserted_rows_filter)
        } else {
            let blob_inventory = analysis::scope(&self.spill_session_context)
                .map(|scope| scope.blobs.clone())
                .unwrap_or_default();
            let (mut updated_fragments, mut inserted_fragments) = if split_legacy_full_schema {
                let (update_stream, insert_stream) =
                    row_ids::split_updates_and_inserts(stream, &self.spill_session_context).await?;
                let updated_fragments = self
                    .write_merge_fragments(
                        update_stream,
                        target_bases_info.clone(),
                        &blob_inventory,
                    )
                    .await?;
                let inserted_fragments = match self
                    .write_merge_fragments(insert_stream, target_bases_info, &blob_inventory)
                    .await
                {
                    Ok(frags) => frags,
                    Err(e) => {
                        self.cleanup_written_artifacts(
                            cleanup_bases.as_deref(),
                            &updated_fragments,
                            &[],
                            Some(&blob_inventory),
                        )
                        .await;
                        return Err(e);
                    }
                };
                (updated_fragments, inserted_fragments)
            } else {
                let written = self
                    .write_merge_fragments(stream, target_bases_info, &blob_inventory)
                    .await?;
                (Vec::new(), written)
            };
            if !blob_inventory.is_empty() {
                created_blob_payloads = Some(blob_inventory);
            }

            // The new data files exist but are not committed yet; clean them up
            // (including files routed to target bases) if any later step fails.
            let post_write_result: Result<(
                RoaringTreemap,
                lance_table_runtime::write::DeletionArtifacts,
            )> = async {
                if let Some(row_id_sequence) = updating_row_ids.lock().unwrap().row_id_sequence() {
                    let target_frags = if split_legacy_full_schema {
                        &mut updated_fragments[..]
                    } else {
                        &mut inserted_fragments[..]
                    };
                    let fragment_sizes =
                        target_frags.iter().map(|f| f.physical_rows.unwrap() as u64);

                    // Only updated rows carry IDs. Unless split_legacy_full_schema
                    // kept them apart, the write stream stages updates before
                    // inserts so commit can assign fresh IDs to the tail.
                    let sequences = lance_table::rowids::rechunk_sequences(
                        [row_id_sequence.clone()],
                        fragment_sizes,
                        !split_legacy_full_schema,
                    )
                    .map_err(|e| {
                        Error::internal(format!(
                            "Captured row ids not equal to number of rows written: {}",
                            e
                        ))
                    })?;

                    for (fragment, sequence) in target_frags.iter_mut().zip(sequences) {
                        let serialized = lance_table::rowids::write_row_ids(&sequence);
                        fragment.row_id_meta = Some(RowIdMeta::Inline(serialized.into()));
                    }
                }

                // Apply deletions: `Merger` already records physical `_rowaddr`
                // directly, avoiding a whole-dataset `RowIdIndex` build.
                let removed_row_addrs = RoaringTreemap::from_iter(
                    Arc::into_inner(deleted_rows).unwrap().into_inner().unwrap(),
                );
                let deletions = write_deletions(
                    self.dataset.table_view(),
                    &removed_row_addrs,
                    deletion_write_options.unwrap_or(&DeletionWriteOptions::default()),
                )
                .await?;
                Ok((removed_row_addrs, deletions))
            }
            .await;
            let (removed_row_addrs, deletions) = match post_write_result {
                Ok(result) => result,
                Err(e) => {
                    self.cleanup_written_artifacts(
                        cleanup_bases.as_deref(),
                        &updated_fragments,
                        &inserted_fragments,
                        created_blob_payloads.as_ref(),
                    )
                    .await;

                    return Err(e);
                }
            };

            let inserted_rows_filter = inserted_rows_filter
                .lock()
                .map_err(|_| Error::internal("Merge insert key filter lock poisoned"))?
                .as_ref()
                .map(KeyExistenceFilterBuilder::build);

            let write_result = MergeInsertWriteResult::RewriteRows {
                deletions,
                updated_fragments,
                inserted_fragments,
                fields_for_preserving_frag_bitmap: all_preserving_field_ids(full_schema),
                affected_rows: Some(RowAddrTreeMap::from(removed_row_addrs)),
            };
            (write_result, inserted_rows_filter)
        };

        let mut stats = Arc::into_inner(merge_statistics)
            .unwrap()
            .into_inner()
            .unwrap();
        stats.num_skipped_duplicates = stats
            .num_skipped_duplicates
            .checked_add(source_skipped_duplicates.load(Ordering::Relaxed))
            .ok_or_else(|| {
                Error::internal("merge insert skipped duplicate count overflowed u64")
            })?;

        Ok(MergeInsertOutput {
            read_version: self.dataset.manifest.version,
            write_result,
            inserted_rows_filter,
            condition_target_columns: cond_target_cols,
            target_bases_info: cleanup_bases,
            created_blob_payloads,
            stats,
        })
    }

    async fn write_merge_fragments(
        &self,
        stream: SendableRecordBatchStream,
        target_bases_info: Option<Vec<crate::dataset::write::TargetBaseInfo>>,
        blob_inventory: &crate::dataset::blob::BlobPayloadInventory,
    ) -> Result<Vec<Fragment>> {
        // Bound the merge future's size as diagnostic writing adds another writer state.
        let (fragments, _) = Box::pin(write_fragments_internal_impl(
            self.params.write_version(&self.dataset),
            Some(&self.dataset),
            self.dataset.table_state.storage.clone(),
            &self.dataset.table_state.base,
            self.dataset.schema().clone(),
            from_datafusion_stream(stream),
            self.write_params.as_ref().clone(),
            target_bases_info,
            None,
            None,
            false,
            false,
            Some(blob_inventory.clone()),
            None,
            self.pending_data_uploads.clone(),
        ))
        .await?;
        Ok(fragments)
    }

    async fn cleanup_written_artifacts(
        &self,
        cleanup_bases: Option<&[crate::dataset::write::TargetBaseInfo]>,
        updated_fragments: &[Fragment],
        inserted_fragments: &[Fragment],
        blob_payloads: Option<&crate::dataset::blob::BlobPayloadInventory>,
    ) {
        if let Some(pending) = &self.pending_data_uploads {
            let _ = pending.wait_all().await;
        }
        cleanup_data_fragments(
            &self.dataset.table_state.storage,
            &self.dataset.table_state.base,
            cleanup_bases,
            updated_fragments,
        )
        .await;
        cleanup_data_fragments(
            &self.dataset.table_state.storage,
            &self.dataset.table_state.base,
            cleanup_bases,
            inserted_fragments,
        )
        .await;
        if let Some(payloads) = blob_payloads
            && !payloads.is_empty()
        {
            payloads.delete_all().await;
        }
    }

    /// Generate the execution plan and return it as a formatted string for debugging.
    ///
    /// This method takes an optional schema representing the source data, plans the merge,
    /// then formats the plan for display. If no schema is provided,
    /// defaults to the dataset's schema. The verbose flag controls the level of detail shown.
    ///
    /// # Arguments
    ///
    /// * `schema` - Optional schema of the source data. If None, uses the dataset's schema
    /// * `verbose` - If true, provides more detailed information in the plan output
    ///
    /// A schema says nothing about how the source would be wrapped, so this always
    /// reports the streaming shape: the source is stood in for by an empty one-shot
    /// stream. The wrapping affects the plan, so use [`Self::analyze_plan_batches`]
    /// or [`Self::analyze_plan_provider`] when that matters. Those execute the merge
    /// to collect metrics, writing data files they delete afterwards; this method
    /// writes nothing.
    ///
    /// # Errors
    ///
    /// Returns Error::NotSupported if the merge insert configuration doesn't support
    /// the fast path required for plan generation.
    pub async fn explain_plan(&self, schema: Option<&Schema>, verbose: bool) -> Result<String> {
        // Use provided schema or default to dataset schema
        let schema = match schema {
            Some(s) => s.clone(),
            None => arrow_schema::Schema::from(self.dataset.schema()),
        };
        // The source is converted the way `execute` converts it, so the plan
        // is explained against the schema the join sees.
        let schema = TableRepresentation::try_new_with_json(
            &schema,
            self.dataset.schema(),
            self.dataset
                .manifest
                .data_storage_format
                .lance_file_format(),
        )
        .map(|representation| representation.schema().as_ref().clone())
        .unwrap_or(schema);

        let (route, _) = self.resolve_route(&schema).await?;
        let EngineRoute::Plan(route) = route.engine else {
            return Err(Error::not_supported_source("This merge insert configuration does not support explain_plan: either the source schema is not one the plan path accepts, or the join takes the legacy scalar-index execution path.".into()));
        };

        // Stand in for the source with an empty batch of its schema.
        let empty_batch = RecordBatch::new_empty(Arc::new(schema.clone()));
        let stream = RecordBatchStreamAdapter::new(
            Arc::new(schema.clone()),
            futures::stream::once(async { Ok(empty_batch) }).boxed(),
        );

        // Plan as `execute` runs a streamed source. Clone self since planning
        // consumes the job.
        let cloned_job = self.clone();
        let source_mode = cloned_job.stream_source_mode();
        let plan = cloned_job
            .create_plan_with_source(
                route,
                one_shot_provider(Box::pin(stream))?,
                source_mode,
                None,
                BuildSideChoice::Auto,
            )
            .await?
            .plan;
        let display = DisplayableExecutionPlan::new(plan.as_ref());

        Ok(format!("{}", display.indent(verbose)))
    }

    /// Generate the execution plan, execute it with the provided data to collect metrics,
    /// and return the analysis.
    ///
    /// This method takes actual source data, plans the merge, and executes the plan to
    /// collect performance metrics and analysis.
    ///
    /// **Note:** This method executes the merge insert operation to collect metrics
    /// but **does not commit the changes**. Data and deletion files written during
    /// execution are deleted once the metrics are collected, and the dataset
    /// remains unchanged. This is intended for performance analysis only.
    ///
    /// # Arguments
    ///
    /// * `source` - The source data stream that would be used in the merge insert
    ///
    /// As in [`Self::execute`], a stream is staged for replay when conflict
    /// retries and spilling are enabled. This lets a source build that exhausts
    /// the pool retry with the target when the planner allows it.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_plan_provider`] for planning and execution errors.
    pub async fn analyze_plan(&self, source: SendableRecordBatchStream) -> Result<String> {
        self.analyze_plan_with_source(AnalysisSource::Stream(source))
            .await
    }

    /// [`Self::analyze_plan`] for materialized batches.
    ///
    /// Mirrors [`Self::execute_batches`]: the batches are wrapped in a
    /// [`MemTable`], so the reported plan is the one an in-memory source actually
    /// runs. That plan can differ from the streaming one, because the join picks
    /// its collected side from the statistics each source reports.
    ///
    /// Under [`SourceDedupeBehavior::FirstSeen`] the source is deduplicated ahead
    /// of the join and re-wrapped in a stream, so the reported plan is the
    /// streaming one and the in-memory node does not appear in it.
    ///
    /// An empty `batches` still reports an in-memory source, but it carries no
    /// schema for the provider to use, so the support check runs against the
    /// dataset's; see [`Self::analyze_plan_provider`].
    ///
    /// [`MemTable`]: datafusion::datasource::MemTable
    pub async fn analyze_plan_batches(&self, batches: Vec<RecordBatch>) -> Result<String> {
        self.analyze_plan_with_source(AnalysisSource::Batches(batches))
            .await
    }

    /// Analyze a streaming merge without committing, returning typed diagnostics.
    ///
    /// Like [`Self::analyze_plan`], this writes temporary data/deletion files and
    /// removes them after execution. Execution failures return a partial report;
    /// planning failures return an error. Dropping the future can interrupt cleanup,
    /// leaving unreferenced files for orphan cleanup. Source statistics and
    /// deduplication follow [`Self::execute`].
    ///
    /// ```
    /// # use lance::{dataset::MergeInsertJob, Result};
    /// # use datafusion::physical_plan::SendableRecordBatchStream;
    /// # async fn example(job: &MergeInsertJob, source: SendableRecordBatchStream) -> Result<()> {
    /// let report = job.analyze_plan_report(source).await?;
    /// assert!(report.execution.error.is_none());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn analyze_plan_report(
        &self,
        source: SendableRecordBatchStream,
    ) -> Result<MergeInsertAnalysis> {
        self.analyze_report(AnalysisSource::Stream(source)).await
    }

    /// [`Self::analyze_plan_report`] for materialized input, preserving its statistics.
    pub async fn analyze_plan_report_batches(
        &self,
        batches: Vec<RecordBatch>,
    ) -> Result<MergeInsertAnalysis> {
        self.analyze_report(AnalysisSource::Batches(batches)).await
    }

    /// [`Self::analyze_plan_report`] for a re-scannable provider. See
    /// [`Self::execute_provider`] for what its dictionaries may hold.
    ///
    /// Supports current-format plan execution and scalar-index joins with all join
    /// columns indexed and `when_not_matched_by_source=Keep`. Existing text analysis
    /// retains its narrower plan-only eligibility.
    /// The report describes the execution that produced its formatted plan. Logical
    /// row changes and data bytes come from the write sink, never bitmap payload rows.
    pub async fn analyze_plan_report_provider(
        &self,
        provider: Arc<dyn TableProvider>,
    ) -> Result<MergeInsertAnalysis> {
        self.analyze_report(AnalysisSource::Provider(provider))
            .await
    }

    /// [`Self::analyze_plan_report_provider`] for a native Lance dataset source.
    ///
    /// Preserves the source's native scan and statistics, as [`Self::execute_dataset`] does.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance::{Dataset, Result, dataset::MergeInsertJob};
    /// # async fn example(job: &MergeInsertJob, source: Arc<Dataset>) -> Result<()> {
    /// let report = job.analyze_plan_report_dataset(source).await?;
    /// assert!(report.execution.error.is_none());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn analyze_plan_report_dataset(
        &self,
        source: Arc<Dataset>,
    ) -> Result<MergeInsertAnalysis> {
        self.analyze_plan_report_provider(Self::dataset_source_provider(source))
            .await
    }

    async fn prepare_analysis_source(
        &self,
        source: AnalysisSource,
    ) -> Result<(Arc<dyn TableProvider>, SourceProviderMode)> {
        let (provider, mode) = match source {
            AnalysisSource::Stream(stream) => self.stream_source_to_provider(stream).await?,
            AnalysisSource::Batches(batches) => (
                self.batches_to_provider(batches)?,
                SourceProviderMode::StableSnapshot,
            ),
            AnalysisSource::Provider(provider) => (provider, SourceProviderMode::Rescannable),
        };
        let provider = source_in_table_representation(
            provider,
            self.dataset.schema(),
            self.params.write_version(&self.dataset),
        )?;
        Ok((provider, mode))
    }

    async fn analyze_report(&self, source: AnalysisSource) -> Result<MergeInsertAnalysis> {
        let operation_id = Uuid::new_v4();
        let scope = Arc::new(analysis::AnalysisScope::new(self.dataset.uri()));
        let mut job = self.clone();
        let (config, runtime) = if job.uses_caller_runtime {
            let session = &job.spill_session_context;
            let mut runtime = RuntimeEnv::clone(&session.runtime_env());
            runtime.memory_pool = Arc::new(PeakRecordingPool::new(runtime.memory_pool));
            (session.copied_config(), Arc::new(runtime))
        } else {
            let session = new_session_context_with_memory_tracking(&job.spill_execution_options)?;
            (session.copied_config(), session.runtime_env())
        };
        job.spill_session_context =
            SessionContext::new_with_config_rt(config.with_extension(scope.clone()), runtime);
        if job.uses_caller_runtime {
            lance_datafusion::udf::register_functions(&job.spill_session_context);
        }
        // Create replay in the reporting session so it shares the disk quota
        // and its spill traffic is attributed to this analysis.
        let (provider, source_mode) = job.prepare_analysis_source(source).await?;
        let (route, indexed_keys) = job.resolve_route(provider.schema().as_ref()).await?;
        let indexed = matches!(route.engine, EngineRoute::Legacy(_));
        if let EngineRoute::Legacy(legacy_route) = route.engine {
            // Report an invalid source as such, not as an unsupported configuration.
            route::classify_legacy_source(
                provider.schema().as_ref(),
                job.dataset.schema(),
                job.params.write_version(&job.dataset),
            )?;
            if job.dataset.manifest.data_storage_format.lance_file_format()
                == ConcreteFileVersion::V1
                || legacy_route.join != LegacyJoin::IndexProbe
            {
                return Err(Error::not_supported_source("Structured merge analysis requires a supported current-format plan or a fully indexed scalar join with when_not_matched_by_source=Keep".into()));
            }
        }
        let options = job.spill_execution_options.clone();
        let context = job.spill_session_context.task_ctx();
        let memory_pool = context.memory_pool().clone();
        let started = std::time::Instant::now();
        let span = tracing::info_span!("merge_insert_analysis", operation_id = %operation_id);
        let (mut execution, mut stats, output, write_mode, mut joins) = match route.engine {
            EngineRoute::Plan(plan_route) => {
                if matches!(
                    source_mode,
                    SourceProviderMode::OneShot | SourceProviderMode::RetryReplay
                ) {
                    job.validate_source(provider.schema().as_ref())?;
                }
                let prepared =
                    (source_mode == SourceProviderMode::RetryReplay).then(PreparedSource::new);
                // Report the plan that completes the merge: like execution, a
                // source build that exhausts the pool retries once with the target.
                // The report describes only that retry, so the failed attempt's
                // target reads and pool peak are left out.
                let (options_ref, memory_pool_ref) = (&options, &memory_pool);
                let (planned, analysis) = job
                    .run_with_target_fallback(
                        plan_route,
                        provider,
                        source_mode,
                        prepared.as_ref(),
                        move |planned| {
                            let context = planned.budget.session_ctx.task_ctx();
                            analyze_plan_report_with_error(
                                planned.plan,
                                options_ref.clone(),
                                context,
                            )
                        },
                        |analysis| {
                            analysis.as_ref().is_ok_and(|(_, error)| {
                                error.as_ref().is_some_and(is_hash_join_resource_exhausted)
                            })
                        },
                        move |failed| async move {
                            self.discard_analyzed_attempt(failed.plan.as_ref()).await;
                            if let Some(pool) =
                                PeakRecordingPool::from_pool(memory_pool_ref.as_ref())
                            {
                                pool.reset_peak();
                            }
                        },
                    )
                    .instrument(span.clone())
                    .await?;
                let (execution, _) = analysis?;
                let plan = planned.plan;
                let joins = collect_merge_joins(plan.as_ref());
                scope.record_target_reads(plan.as_ref());
                let output = take_exec_output(plan.as_ref());
                let stats = output.as_ref().map(|output| output.stats.clone());
                if output.is_none()
                    && let Some(payloads) = created_blob_payloads(plan.as_ref())
                {
                    payloads.delete_all().instrument(span.clone()).await;
                }
                (execution, stats, output, plan_route.write, joins)
            }
            EngineRoute::Legacy(legacy_route) => {
                // Reuse the current indexed writer and its physical execution machinery.
                // No alternate join, retries, or commits are introduced for diagnostics.
                let result = async {
                    job.validate_source(provider.schema().as_ref())?;
                    job.execute_legacy(
                        &route.shape,
                        legacy_route,
                        indexed_keys,
                        provider,
                        source_mode,
                    )
                    .await
                }
                .instrument(span.clone())
                .await;
                let mut execution = ExecutionAnalysis {
                    plan: "Indexed merge execution (see subplans)".to_owned(),
                    outcome: ExecutionOutcome::Complete,
                    error: None,
                    elapsed: started.elapsed(),
                    pool_peak_reserved_bytes: None,
                    summary: Default::default(),
                    operators: Vec::new(),
                };
                // Only the result shows when a column patch ended up writing whole
                // rows: `Auto` priced moving the matched rows as cheaper, or nothing
                // matched and the merge only inserted.
                let mode = match result.as_ref().map(|output| &output.write_result) {
                    Ok(MergeInsertWriteResult::RewriteRows { .. })
                        if legacy_route.write == MergeInsertWriteStrategy::RewriteColumns =>
                    {
                        MergeInsertWriteStrategy::RewriteRows
                    }
                    Ok(MergeInsertWriteResult::RewriteColumns {
                        rewritten_fragments,
                        inserted_fragments,
                        ..
                    }) if rewritten_fragments.is_empty() && !inserted_fragments.is_empty() => {
                        MergeInsertWriteStrategy::RewriteRows
                    }
                    _ => legacy_route.write,
                };
                let (stats, output) = match result {
                    Ok(output) => (Some(output.stats.clone()), Some(output)),
                    Err(error) => {
                        execution.outcome = ExecutionOutcome::Failed;
                        execution.error = Some(error.to_string());
                        (None, None)
                    }
                };
                (execution, stats, output, mode, Vec::new())
            }
        };
        let fragments_touched = output.as_ref().map(MergeInsertOutput::fragments_touched);
        if indexed && let (Some(stats), Some(output)) = (&mut stats, &output) {
            stats.bytes_written = 0;
            stats.num_files_written = 0;
            let (rewritten, updated, inserted) = match &output.write_result {
                MergeInsertWriteResult::RewriteColumns {
                    rewritten_fragments,
                    inserted_fragments,
                    ..
                } => (
                    Some(rewritten_fragments.as_slice()),
                    &[][..],
                    inserted_fragments.as_slice(),
                ),
                MergeInsertWriteResult::RewriteRows {
                    updated_fragments,
                    inserted_fragments,
                    ..
                } => (
                    None,
                    updated_fragments.as_slice(),
                    inserted_fragments.as_slice(),
                ),
            };
            for file in rewritten
                .into_iter()
                .flatten()
                .flat_map(|fragment| &fragment.added_files)
                .chain(
                    updated
                        .iter()
                        .chain(inserted.iter())
                        .flat_map(|fragment| &fragment.files),
                )
            {
                if let Some(bytes) = file.file_size_bytes.get() {
                    stats.bytes_written += u64::from(bytes);
                }
                stats.num_files_written += 1;
            }
        }
        scope.blobs.delete_all().instrument(span.clone()).await;
        if let Some(output) = output {
            output
                .commit_artifacts()
                .reclaim(
                    &self.dataset.table_state.storage,
                    &self.dataset.table_state.base,
                )
                .instrument(span)
                .await;
        } else {
            let patches = scope
                .patches
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            self.cleanup_uncommitted_patches(&patches)
                .instrument(span)
                .await;
        }
        execution.pool_peak_reserved_bytes =
            PeakRecordingPool::from_pool(memory_pool.as_ref()).map(|pool| pool.peak_reserved());
        let subplans = scope.plans();
        if indexed {
            execution.summary.all_times.insert(
                "merge_write_time".to_owned(),
                execution.elapsed.as_nanos() as usize,
            );
            execution.plan = subplans
                .iter()
                .map(|plan| {
                    format!(
                        "Subplan {} ({}):\n{}",
                        plan.id, plan.purpose, plan.execution.plan
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");
            joins = subplans
                .iter()
                .flat_map(|plan| plan.joins.iter().cloned())
                .collect();
        }
        let executions =
            || std::iter::once(&execution).chain(subplans.iter().map(|plan| &plan.execution));
        let materializations = scope.materialization_summaries();
        let operator_spills = analysis::operator_spills(
            executions()
                .map(|execution| &execution.summary)
                .chain(materializations.iter()),
        );
        let (target_rows_read, fragments_read) = scope.target_reads();
        let (join_duration, joined_rows) = analysis::join_measurements(executions());
        let merge_write_duration = execution
            .summary
            .all_times
            .get("merge_write_time")
            .map(|value| Duration::from_nanos(*value as u64));
        // The v2 plan joins through the index in `IndexJoinExec`, whose
        // metrics stand in for the legacy path's index-probe subplan.
        let index_join_metrics = || {
            execution
                .operators
                .iter()
                .filter(|node| node.name == "IndexJoinExec")
                .flat_map(|node| &node.metrics)
        };
        let index_join_mapped_rows = index_join_metrics()
            .filter_map(|metric| match (&*metric.name, &metric.value) {
                (
                    crate::io::exec::index_join::MAPPED_ROWS_METRIC,
                    lance_datafusion::exec::ExecutionMetricValue::Count(count),
                ) => Some(*count),
                _ => None,
            })
            .reduce(|a, b| a + b);
        let index_join_segments = index_join_metrics()
            .filter_map(|metric| match (&*metric.name, &metric.value) {
                (
                    crate::io::exec::index_join::INDEX_SEGMENTS_METRIC,
                    lance_datafusion::exec::ExecutionMetricValue::Gauge(segments),
                ) => Some(*segments),
                _ => None,
            })
            .max();
        let legacy_mapped_target_rows = subplans
            .iter()
            .filter(|plan| plan.purpose == "index_probe")
            .flat_map(|plan| &plan.execution.operators)
            .filter(|node| node.name == "MapIndexExec")
            .flat_map(|node| &node.metrics)
            .filter_map(|metric| match (&*metric.name, &metric.value) {
                ("output_rows", lance_datafusion::exec::ExecutionMetricValue::Count(count)) => {
                    Some(*count)
                }
                _ => None,
            })
            .reduce(|a, b| a + b);
        let mapped_target_rows = index_join_mapped_rows.or(legacy_mapped_target_rows);
        let complete = execution.outcome == ExecutionOutcome::Complete;
        let observed_probe = subplans.iter().any(|plan| plan.purpose == "index_probe")
            || index_join_mapped_rows.is_some();
        let index_used = if complete || observed_probe {
            Some(observed_probe)
        } else {
            None
        };
        Ok(MergeInsertAnalysis {
            operation_id,
            execution,
            joins,
            write_mode,
            stats: if complete { stats } else { None },
            fragments_touched: if complete { fragments_touched } else { None },
            subplans,
            operator_spills,
            replay_spills: scope.replay.snapshot(),
            scratch_spills: None,
            target_rows_read,
            fragments_read,
            index_used,
            join_index_segments: index_used.map(|_| {
                index_join_segments.unwrap_or_else(|| {
                    scope
                        .segments
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .len()
                })
            }),
            join_duration,
            merge_write_duration,
            joined_rows,
            mapped_target_rows,
        })
    }

    /// [`Self::analyze_plan`] from a re-scannable [`TableProvider`].
    ///
    /// Mirrors [`Self::execute_provider`]. Under
    /// [`SourceDedupeBehavior::FirstSeen`] the provider is re-wrapped in a stream
    /// before the join, so its own node does not appear in the reported plan.
    ///
    /// The support check runs against `provider.schema()`, which is the source
    /// schema the caller supplied. For a provider built from an empty batch list
    /// that schema is the dataset's, so a source whose declared schema the dataset
    /// does not have is reported rather than rejected. `execute_batches` builds its
    /// provider the same way, so the two agree. See [`Self::execute_provider`] for
    /// what its dictionaries may hold.
    ///
    /// # Errors
    ///
    /// * `Error::NotSupported` when the configuration cannot use the plan path.
    ///   The merge's route decides that; `route::SourceShape` lists the source
    ///   shapes the plan accepts.
    /// * `Error::invalid_input` from the support check, e.g. a non-nullable dataset
    ///   column the source does not supply.
    /// * Any error from building or executing the plan. This method runs the merge
    ///   to collect metrics, so I/O and source-deduplication failures surface here.
    pub async fn analyze_plan_provider(&self, provider: Arc<dyn TableProvider>) -> Result<String> {
        self.analyze_plan_with_source(AnalysisSource::Provider(provider))
            .await
    }

    async fn analyze_plan_with_source(&self, source: AnalysisSource) -> Result<String> {
        let job = self.clone();
        let (provider, source_mode) = job.prepare_analysis_source(source).await?;
        let (route, _) = job.resolve_route(provider.schema().as_ref()).await?;
        let EngineRoute::Plan(route) = route.engine else {
            return Err(Error::not_supported_source("This merge insert configuration does not support plan reporting: either the source schema is not one the plan path accepts, or the join takes the legacy scalar-index execution path.".into()));
        };

        if matches!(
            source_mode,
            SourceProviderMode::OneShot | SourceProviderMode::RetryReplay
        ) {
            job.validate_source(provider.schema().as_ref())?;
        }
        // Report the plan that completes the merge: like execution, a source
        // build that exhausts the pool retries once with the target.
        let prepared = (source_mode == SourceProviderMode::RetryReplay).then(PreparedSource::new);
        let job_ref = &job;
        let (_, full_analysis) = job
            .run_with_target_fallback(
                route,
                provider,
                source_mode,
                prepared.as_ref(),
                move |planned| job_ref.analyze_and_clean_up(planned),
                source_build_exhausted_pool,
                // Every analyzed attempt is already discarded.
                |_| std::future::ready(()),
            )
            .await?;
        let full_analysis = full_analysis?;

        // Remove the AnalyzeExec and TracedExec lines from the output
        let lines: Vec<&str> = full_analysis.lines().collect();
        let filtered_lines: Vec<&str> = lines
            .into_iter()
            .filter(|line| {
                !line.trim_start().starts_with("AnalyzeExec")
                    && !line.trim_start().starts_with("TracedExec")
            })
            .collect();

        Ok(filtered_lines.join("\n"))
    }

    /// Runs `planned` under analysis, in the session its merge would execute
    /// in, and removes what it wrote, whether or not the analysis succeeded.
    async fn analyze_and_clean_up(&self, planned: PlannedMerge) -> Result<String> {
        // The join and the write draw on one pool and one disk quota, as they
        // do when the merge executes.
        let analysis_result = analyze_plan_with_context(
            planned.plan.clone(),
            self.spill_execution_options.clone(),
            Some(planned.budget.session_ctx.task_ctx()),
        )
        .await;
        self.discard_analyzed_attempt(planned.plan.as_ref()).await;
        analysis_result
    }

    /// Removes what an analyzed, never-committed plan wrote.
    async fn discard_analyzed_attempt(&self, plan: &dyn ExecutionPlan) {
        // Nothing will ever reference these files, so remove them now rather
        // than leaving them to orphan cleanup.
        if let Some(output) = take_exec_output(plan) {
            output
                .commit_artifacts()
                .reclaim(
                    &self.dataset.table_state.storage,
                    &self.dataset.table_state.base,
                )
                .await;
        } else if let Some(created_blob_payloads) = created_blob_payloads(plan) {
            // Managed blob payloads are separate objects not in fragment files,
            // tracked incrementally even if execution failed before storing output.
            created_blob_payloads.delete_all().await;
        }
    }

    /// [`Self::analyze_plan_provider`] for a native Lance dataset.
    ///
    /// See [`Self::execute_dataset`] for a compiling example.
    pub async fn analyze_plan_dataset(&self, source: Arc<Dataset>) -> Result<String> {
        self.analyze_plan_provider(Self::dataset_source_provider(source))
            .await
    }

    /// Delete in-place patch files recorded during a failed diagnostic run.
    async fn cleanup_uncommitted_patches(&self, files: &[lance_table::format::DataFile]) {
        if !files.is_empty() {
            lance_table_runtime::write::cleanup_data_files(
                &self.dataset.table_state.storage,
                &self.dataset.table_state.base,
                None,
                files,
            )
            .await;
        }
    }
}

/// Wrapper struct that combines MergeInsertJob with the source provider for retry functionality
struct MergeInsertJobWithProvider {
    job: MergeInsertJob,
    provider: Arc<dyn TableProvider>,
    source_mode: SourceProviderMode,
    prepared_source: Option<Arc<PreparedSource>>,
    attempt_count: Arc<AtomicU32>,
}

impl RetryExecutor<Dataset> for MergeInsertJobWithProvider {
    type Data = MergeInsertAttemptData;
    type Result = (Arc<Dataset>, MergeStats);

    async fn execute_impl(&self) -> Result<Self::Data> {
        // Increment attempt counter
        self.attempt_count.fetch_add(1, Ordering::SeqCst);

        // Re-scan the provider on each retry attempt.
        let mut attempt_job = self.job.clone_for_retry();
        let pending = self
            .job
            .should_overlap_data_manifest_write()
            .then(lance_io::object_writer::PendingSinglePutCollector::new);
        attempt_job.pending_data_uploads = pending.clone();
        match attempt_job
            .execute_uncommitted_impl(
                self.provider.clone(),
                self.source_mode,
                self.prepared_source.as_deref(),
            )
            .await
        {
            Ok(data) => Ok(data),
            Err(err) => {
                if let Some(pending) = pending {
                    let _ = pending.wait_all().await;
                }
                Err(err)
            }
        }
    }

    async fn commit(&self, dataset: Arc<Dataset>, mut data: Self::Data) -> Result<Self::Result> {
        // Update stats with the current attempt count
        data.uncommitted.stats.num_attempts = self.attempt_count.load(Ordering::SeqCst);

        let mut commit_builder = CommitBuilder::new(dataset)
            .with_skip_auto_cleanup(self.job.params.skip_auto_cleanup)
            .with_inserted_row_count(data.uncommitted.stats.num_inserted_rows)
            .with_artifacts(data.artifacts)
            .with_pending_data_uploads(data.pending_data_uploads);
        if let Some(commit_retries) = self.job.params.commit_retries {
            commit_builder = commit_builder.with_max_retries(commit_retries);
        }
        if let Some(affected_rows) = data.uncommitted.affected_rows {
            commit_builder = commit_builder.with_affected_rows(affected_rows);
        }

        let new_dataset = commit_builder.execute(data.uncommitted.transaction).await?;
        Ok((Arc::new(new_dataset), data.uncommitted.stats))
    }

    fn update_dataset(&mut self, dataset: Arc<Dataset>) {
        self.job.dataset = dataset;
        self.job.key_lookup_index = Default::default();
    }
}

impl Clone for MergeInsertJob {
    fn clone(&self) -> Self {
        let mut job = self.clone_for_retry();
        if !job.uses_caller_runtime {
            job.spill_session_context = new_session_context(&job.spill_execution_options);
        }
        job
    }
}

/// The side of the merge's hash join that is collected into memory; the other
/// side streams through it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuildSide {
    Source,
    Target,
}

/// The build side [`choose_build_side`] picked, and how planning and execution
/// may still change it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuildPlan {
    /// The source builds, with join reordering off. With `fallback_to_target`,
    /// a build that exhausts the pool retries once with the target.
    Source { fallback_to_target: bool },
    /// The target builds. When `pinned`, join reordering is off, so DataFusion
    /// keeps the target on the build side; otherwise its statistics may swap
    /// the inputs.
    Target { pinned: bool },
}

impl BuildPlan {
    fn build_side(self) -> BuildSide {
        match self {
            Self::Source { .. } => BuildSide::Source,
            Self::Target { .. } => BuildSide::Target,
        }
    }

    /// Whether DataFusion must keep this build side.
    fn pinned(self) -> bool {
        match self {
            Self::Source { .. } => true,
            Self::Target { pinned } => pinned,
        }
    }

    fn falls_back_to_target(self) -> bool {
        matches!(
            self,
            Self::Source {
                fallback_to_target: true
            }
        )
    }
}

/// How [`MergeInsertJob::create_plan_with_source`] picks the build side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuildSideChoice {
    /// [`choose_build_side`] from size estimates.
    Auto,
    /// Always the target: the retry after a source build exhausted the pool.
    Target,
}

/// What [`MergeInsertJob::merge_logical_plan`] plans in either orientation.
struct MergePlanInputs {
    source: Arc<dyn TableProvider>,
    /// Under FirstSeen, the source deduplicated in its scan order. It wraps
    /// one scan of `source`, made once per attempt, so every plan of the
    /// attempt reads the same snapshot.
    deduplicated_source: Option<Arc<dyn TableProvider>>,
    source_skipped_duplicates: Arc<AtomicU64>,
    target: Arc<dyn TableProvider>,
    route: PlanRoute,
    update_condition: Option<Expr>,
    delete_condition: Option<Expr>,
}

/// A merge plan and the budget whose session must execute it.
#[derive(Clone)]
struct PlannedMerge {
    plan: Arc<dyn ExecutionPlan>,
    budget: MergeBudget,
    /// The build side the plan was made for; a source build that may fall
    /// back retries with the target after a `HashJoinInput` pool failure.
    build_plan: BuildPlan,
    condition_target_columns: Vec<String>,
}

/// One merge's memory budget: the session it plans and executes under, the
/// target scan's share of the pool, and the share left for the hash-join build.
///
/// The session shares the job's runtime (`spill_session_context`), so the join,
/// the source replay and the write all draw on one pool of
/// `LANCE_MEM_POOL_SIZE` and one temporary-directory quota. An oversized
/// hash-join build fails with `ResourcesExhausted` instead of growing.
///
/// In the plan path, DataFusion may reorder a target build only when Lance
/// cannot compare both sizes and cannot place the target within half the pool.
/// Otherwise an underestimated source could displace a target that fits.
/// A retry always keeps the target because the source already exhausted the pool.
///
/// Join and round-robin repartitioning are disabled on either side, so the
/// plan has no `RepartitionExec`: the build side is collected once into one
/// hash table and the probe runs on the scan's own partitions. Under the
/// bounded pool a `RepartitionExec` spills, and until DataFusion 56 spilling
/// from two inputs can deadlock it (apache/datafusion#24883).
///
/// `build_bytes`, half the pool, is the threshold for choosing the build
/// side; the hash join itself may reserve more of the pool.
#[derive(Clone)]
struct MergeBudget {
    session_ctx: SessionContext,
    scan: TargetScanBudget,
    build_bytes: u64,
    build_side: BuildSide,
}

impl MergeBudget {
    async fn new(job: &MergeInsertJob, build_plan: BuildPlan) -> Result<Self> {
        Ok(Self {
            session_ctx: merge_session_context(job, None, !build_plan.pinned()),
            scan: TargetScanBudget::new(job).await?,
            build_bytes: job.spill_execution_options.mem_pool_size() / 2,
            build_side: build_plan.build_side(),
        })
    }
}

/// The target scan's share of the pool. The scan is not pool-tracked, so it
/// gets a quarter of the pool for its I/O buffer and a quarter for decoded
/// batches, one per decode task; `batch_rows` sizes a batch to that from the
/// fragments' on-disk row width.
#[derive(Debug, Clone, Copy)]
struct TargetScanBudget {
    /// The I/O buffer cap, or `None` when the dataset's session has a read
    /// memory limit, which already bounds the scan's reads.
    io_bytes: Option<u64>,
    batch_rows: Option<usize>,
}

impl TargetScanBudget {
    async fn new(job: &MergeInsertJob) -> Result<Self> {
        let decode_fan_out = get_num_compute_intensive_cpus()
            .min(
                job.spill_session_context
                    .copied_config()
                    .target_partitions(),
            )
            .max(1) as u64;
        let pool_bytes = job.spill_execution_options.mem_pool_size();
        let scan_bytes = scan_io_bytes(pool_bytes, *DEFAULT_IO_BUFFER_SIZE);
        // A second cap under a read limit would only throttle the scan again;
        // batches that leave the scan are outside that limit, so keep `batch_rows`.
        Ok(Self {
            io_bytes: job
                .dataset
                .session
                .read_budget()
                .is_none()
                .then_some(scan_bytes),
            batch_rows: target_scan_batch_rows(&job.dataset, scan_bytes / decode_fan_out).await?,
        })
    }
}

/// A column name as `DataFrame::join` reads it. It parses names as SQL, which
/// lowercases them and splits them at dots unless they are quoted.
fn quoted_join_column(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// The session a merge plans and executes in: the job's session with
/// DataFusion's default batch size and no repartitioning. Without
/// `join_reordering`, DataFusion keeps the planned build side whatever its
/// statistics suggest. A `target_partitions` of `None` keeps the job's default.
fn merge_session_context(
    job: &MergeInsertJob,
    target_partitions: Option<usize>,
    join_reordering: bool,
) -> SessionContext {
    let mut config = job
        .spill_session_context
        .copied_config()
        // The job's config carries the indexed join's small batches;
        // the plan path keeps DataFusion's default.
        .with_batch_size(SessionConfig::default().batch_size());
    if let Some(target_partitions) = target_partitions {
        config = config.with_target_partitions(target_partitions);
    }
    let optimizer = &mut config.options_mut().optimizer;
    // A spilling `RepartitionExec` can deadlock before DataFusion 55.4
    // (apache/datafusion#24883), so the plan has none; see `MergeBudget`.
    optimizer.repartition_joins = false;
    // TODO(#13040): turn back on once Lance depends on DataFusion 55.4 or 56.
    optimizer.enable_round_robin_repartition = false;
    optimizer.join_reordering = join_reordering;
    // Derive from the job's session rather than its config and runtime
    // alone, so the functions registered on it, such as Lance's UDFs,
    // stay available to providers that plan their scans in this session.
    let state = SessionStateBuilder::new_from_existing(job.spill_session_context.state())
        .with_config(config)
        .build();
    SessionContext::new_with_state(state)
}

/// A quarter of the pool, at least 16 MiB, and never above the configured
/// I/O buffer, which may itself be below 16 MiB.
fn scan_io_bytes(pool_bytes: u64, configured_io_bytes: u64) -> u64 {
    const MIN_SCAN_IO_BYTES: u64 = 16 * 1024 * 1024;
    (pool_bytes / 4)
        .max(MIN_SCAN_IO_BYTES)
        .min(configured_io_bytes)
}

/// Picks the hash join's build side, whether DataFusion must keep a target
/// build there, and whether a pool failure on a source build may retry with
/// the target.
///
/// `target_bytes` is known only when every projected target column is
/// fixed-width, and `source_bytes` only when the source is held in memory.
/// `build_bytes` is a selection threshold, not a cap on what the build reserves.
///
/// With a known target, two known sides build the smaller one. Against an
/// unknown source, the target builds if it fits `build_bytes`. Otherwise a
/// stable source builds and falls back to the target if its build exhausts
/// the pool. Any other source builds the target: a one-shot source cannot be
/// read again, and a rescannable provider may return different rows to the
/// fallback's second scan, so running out of memory could change the merge.
///
/// Without a known target the size of the target build cannot be bounded: a
/// known source that fits `build_bytes` builds, final; otherwise a stable
/// source builds first and may fall back to the target, and any other source
/// builds the target.
///
/// A target chosen from a size comparison is pinned, so an underestimated
/// source cannot displace it. A target chosen only because no source build is
/// safe is not: DataFusion's statistics may still swap the inputs.
fn choose_build_side(
    target_bytes: Option<u64>,
    source_bytes: Option<u64>,
    build_bytes: u64,
    source_stable: bool,
) -> BuildPlan {
    use BuildPlan::{Source, Target};
    match (target_bytes, source_bytes) {
        (Some(target), Some(source)) if source <= target => Source {
            fallback_to_target: false,
        },
        (Some(_), Some(_)) => Target { pinned: true },
        (Some(target), None) if target <= build_bytes => Target { pinned: true },
        (Some(_), None) if source_stable => Source {
            fallback_to_target: true,
        },
        (Some(_), None) => Target { pinned: false },
        (None, Some(source)) if source <= build_bytes => Source {
            fallback_to_target: false,
        },
        (None, _) if source_stable => Source {
            fallback_to_target: true,
        },
        (None, _) => Target { pinned: false },
    }
}

/// Whether an attempt failed because the source's hash table exhausted the pool.
fn source_build_exhausted_pool<T>(outcome: &Result<T>) -> bool {
    outcome.as_ref().is_err_and(is_hash_join_resource_exhausted)
}

/// Estimated peak bytes of a hash-join build over `rows` rows holding
/// `data_bytes` of Arrow data: the collected batches and their concatenated
/// copy, plus the hash table's entry and chain slots.
fn hash_join_build_bytes(rows: u64, data_bytes: u64) -> u64 {
    const BUILD_BATCH_COPIES: u64 = 2;
    const HASH_TABLE_BYTES_PER_ROW: u64 = 32;
    data_bytes
        .saturating_mul(BUILD_BATCH_COPIES)
        .saturating_add(rows.saturating_mul(HASH_TABLE_BYTES_PER_ROW))
}

/// Bytes per row of a fixed-width Arrow type, or `None` for a type whose
/// values vary in size. Booleans and validity bitmaps round up to a byte.
pub(super) fn fixed_width_bytes(data_type: &DataType) -> Option<u64> {
    match data_type {
        DataType::Boolean => Some(1),
        DataType::FixedSizeBinary(width) => u64::try_from(*width).ok(),
        DataType::FixedSizeList(field, len) => {
            fixed_width_bytes(field.data_type())?.checked_mul(u64::try_from(*len).ok()?)
        }
        DataType::Struct(fields) => fields
            .iter()
            .map(|field| fixed_width_bytes(field.data_type()))
            .sum(),
        other => other.primitive_width().map(|width| width as u64),
    }
}

/// The projection the optimized `plan` reads from `target`.
fn projected_scan_schema(
    plan: &LogicalPlan,
    target: &Arc<dyn TableProvider>,
) -> Option<datafusion::common::DFSchemaRef> {
    let mut projected = None;
    plan.apply(|node| {
        if let LogicalPlan::TableScan(scan) = node
            && source_as_provider(&scan.source).is_ok_and(|provider| {
                std::ptr::addr_eq(Arc::as_ptr(&provider), Arc::as_ptr(target))
            })
        {
            projected = Some(scan.projected_schema.clone());
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .ok()?;
    projected
}

/// Estimated hash-join build bytes for a source already held in memory: the
/// batches given to `execute_batches`, or a stream the source probe read to
/// its end. Any other provider counts as unknown, because sizing it would scan
/// it, and a provider need not return the same rows to a second scan.
async fn in_memory_build_bytes(source: &Arc<dyn TableProvider>) -> Option<u64> {
    // Null-key validation wraps the provider without materializing it, so the
    // wrapped source is just as rescan-able and just as sizeable as the original.
    let sized = source
        .downcast_ref::<RowIdValidatingProvider>()
        .map_or(source, |validating| &validating.provider);
    let table = sized.downcast_ref::<MemTable>()?;
    let (mut rows, mut data_bytes) = (0u64, 0u64);
    for partition in &table.batches {
        for batch in partition.read().await.iter() {
            rows += batch.num_rows() as u64;
            data_bytes += batch
                .columns()
                .iter()
                .map(|column| column.get_array_memory_size() as u64)
                .sum::<u64>();
        }
    }
    Some(hash_join_build_bytes(rows, data_bytes))
}

fn is_hash_join_resource_exhausted(error: &Error) -> bool {
    fn is_hash_join(error: &DataFusionError) -> bool {
        match error {
            // DataFusion does not expose the allocation consumer structurally.
            DataFusionError::ResourcesExhausted(message) => message
                .strip_prefix("Additional allocation failed for ")
                .is_some_and(|consumer| consumer.starts_with("HashJoinInput")),
            DataFusionError::Context(_, inner) | DataFusionError::Diagnostic(_, inner) => {
                is_hash_join(inner)
            }
            DataFusionError::Shared(error) => is_hash_join(error),
            DataFusionError::Collection(errors) => errors.iter().any(is_hash_join),
            DataFusionError::External(error) => error
                .downcast_ref::<DataFusionError>()
                .is_some_and(is_hash_join),
            _ => false,
        }
    }

    fn find_datafusion_error<'a>(
        mut error: &'a (dyn std::error::Error + 'static),
    ) -> Option<&'a DataFusionError> {
        loop {
            if let Some(error) = error.downcast_ref::<DataFusionError>() {
                return Some(error);
            }
            error = error.source()?;
        }
    }

    find_datafusion_error(error).is_some_and(is_hash_join)
}

/// Total rows and on-disk bytes of the target's data files, if every fragment
/// records both.
async fn target_scan_size(dataset: &Dataset) -> Result<Option<(u64, u64)>> {
    let fragments = dataset.load_all_fragments().await?;
    Ok(fragments
        .iter()
        .try_fold((0u64, 0u64), |(rows, bytes), fragment| {
            let file_bytes = fragment
                .files
                .iter()
                .map(|file| file.file_size_bytes.get().map(|size| size.get()))
                .sum::<Option<u64>>()?;
            Some((
                rows.checked_add(fragment.physical_rows? as u64)?,
                bytes.checked_add(file_bytes)?,
            ))
        }))
}

/// Rows per target batch so a decoded batch is about `batch_bytes`, from the
/// fragments' on-disk bytes per row. `None` keeps the scanner's default: rows
/// are narrow enough for it, or a fragment lacks row counts or file sizes.
async fn target_scan_batch_rows(dataset: &Dataset, batch_bytes: u64) -> Result<Option<usize>> {
    let Some((rows, bytes)) = target_scan_size(dataset).await? else {
        return Ok(None);
    };
    if rows == 0 {
        return Ok(None);
    }
    let batch_rows = batch_bytes / bytes.div_ceil(rows).max(1);
    Ok((batch_rows < BATCH_SIZE_FALLBACK as u64).then(|| batch_rows.max(1) as usize))
}

pub(super) fn merge_insert_execution_options() -> LanceExecutionOptions {
    let options = LanceExecutionOptions {
        use_spilling: true,
        batch_size: Some(INDEXED_JOIN_BATCH_ROWS),
        ..Default::default()
    };
    // Size the operation-scoped pool with the same CPU ceiling used by the
    // fragment updater, without setting target_partition on the actual job and
    // thereby changing plan parallelism everywhere.
    let pool_sizing_options = LanceExecutionOptions {
        target_partition: Some(get_num_compute_intensive_cpus().min(8)),
        ..options.clone()
    };
    // Resolve environment-backed limits once so the held context and every
    // execution attempt use exactly the same resource configuration.
    LanceExecutionOptions {
        mem_pool_size: Some(pool_sizing_options.mem_pool_size()),
        max_temp_directory_size: Some(options.max_temp_directory_size()),
        ..options
    }
}

pub(super) fn fragment_update_session_context(
    spill_session_context: &SessionContext,
    spill_execution_options: &LanceExecutionOptions,
) -> SessionContext {
    let target_partitions = get_num_compute_intensive_cpus()
        .min(8)
        .min(MergeInsertBudget::new(spill_execution_options).fragment_partitions);
    let config = spill_session_context
        .copied_config()
        .with_target_partitions(target_partitions);
    SessionContext::new_with_config_rt(config, spill_session_context.runtime_env())
}

enum AnalysisSource {
    Stream(SendableRecordBatchStream),
    Batches(Vec<RecordBatch>),
    Provider(Arc<dyn TableProvider>),
}

/// How repeated scans of a merge source relate to one another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceProviderMode {
    /// The provider can be scanned only once.
    OneShot,
    /// A native streaming source captured by the operation's replay spool.
    RetryReplay,
    /// Every scan reads the same materialized rows.
    StableSnapshot,
    /// The provider can be scanned repeatedly, but each scan may observe different rows.
    Rescannable,
}

impl SourceProviderMode {
    fn supports_retries(self) -> bool {
        !matches!(self, Self::OneShot)
    }

    fn has_stable_snapshot(self) -> bool {
        matches!(self, Self::StableSnapshot | Self::RetryReplay)
    }
}

/// Presents all partitions from one source scan as a deterministic stream.
///
/// The indexed join snapshots this stream when the provider does not guarantee
/// that repeated scans observe the same rows. FirstSeen sources also receive a
/// temporary encounter ordinal before either consumer can reorder them.
#[derive(Debug)]
struct SequentialSourcePartitionStream {
    input: Arc<dyn ExecutionPlan>,
    schema: Arc<Schema>,
    ordinal_field: Option<Field>,
    projection_schema: Option<Arc<Schema>>,
}

impl SequentialSourcePartitionStream {
    fn try_new(
        input: Arc<dyn ExecutionPlan>,
        ordinal_field: Option<Field>,
        projection_schema: Option<Arc<Schema>>,
    ) -> Result<Self> {
        let input_schema = projection_schema.clone().unwrap_or_else(|| input.schema());
        let schema = if let Some(field) = ordinal_field.as_ref() {
            Arc::new(input_schema.as_ref().try_with_column(field.clone())?)
        } else {
            input_schema
        };
        Ok(Self {
            input,
            schema,
            ordinal_field,
            projection_schema,
        })
    }

    /// Obtain one provider scan and normalize its partitions into a single,
    /// deterministic stream.
    async fn from_provider_scan(
        provider: &Arc<dyn TableProvider>,
        context: &SessionContext,
        ordinal_field: Option<Field>,
        projection_schema: Option<Arc<Schema>>,
    ) -> Result<Arc<dyn TableProvider>> {
        let input = provider.scan(&context.state(), None, &[], None).await?;
        let partition = Arc::new(Self::try_new(input, ordinal_field, projection_schema)?);
        Ok(Arc::new(StreamingTable::try_new(
            partition.schema().clone(),
            vec![partition],
        )?))
    }
}

impl PartitionStream for SequentialSourcePartitionStream {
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
        let projection_schema = self.projection_schema.clone();
        let partition_streams = partition_streams.map(move |batch| {
            let batch = batch?;
            if let Some(projection_schema) = projection_schema.as_ref() {
                batch
                    .project_by_schema(projection_schema.as_ref())
                    .map_err(DataFusionError::from)
            } else {
                Ok(batch)
            }
        });

        if let Some(ordinal_field) = self.ordinal_field.clone() {
            let mut next_ordinal = 0_u64;
            let source_with_ordinals = partition_streams.map(move |batch| {
                let batch = batch?;
                let num_rows = u64::try_from(batch.num_rows()).map_err(|_| {
                    DataFusionError::Execution(format!(
                        "merge-insert source batch row count {} exceeds u64::MAX",
                        batch.num_rows()
                    ))
                })?;
                let end_ordinal = next_ordinal.checked_add(num_rows).ok_or_else(|| {
                    DataFusionError::Execution(format!(
                        "merge-insert source ordinal overflow at {} with batch row count {}",
                        next_ordinal,
                        batch.num_rows()
                    ))
                })?;
                let ordinals = Arc::new(UInt64Array::from_iter_values(next_ordinal..end_ordinal));
                next_ordinal = end_ordinal;
                batch
                    .try_with_column(ordinal_field.clone(), ordinals)
                    .map_err(|error| DataFusionError::External(Box::new(error)))
            });
            Box::pin(RecordBatchStreamAdapter::new(
                self.schema.clone(),
                source_with_ordinals,
            ))
        } else {
            Box::pin(RecordBatchStreamAdapter::new(
                self.schema.clone(),
                partition_streams,
            ))
        }
    }
}

impl Clone for MergeInsertJobWithProvider {
    fn clone(&self) -> Self {
        Self {
            job: self.job.clone_for_retry(),
            provider: self.provider.clone(),
            source_mode: self.source_mode,
            prepared_source: self.prepared_source.clone(),
            attempt_count: self.attempt_count.clone(),
        }
    }
}

#[cfg(test)]
mod tests;
