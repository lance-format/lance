// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded-memory keyed schema-extension merge for [`Dataset::merge`] and
//! [`FileFragment::merge_columns`].
//!
//! Small right-hand inputs stay on the in-memory [`HashJoiner`] fast path (with bounded
//! output chunking on V2 fragments and pre-allocation bounds on Legacy V1 row groups).
//! Large or wide inputs automatically switch to a spillable external sort-merge join with
//! late payload materialization governed by DataFusion's `MemoryPool` and `DiskManager`.

use std::collections::VecDeque;
use std::sync::Arc;

use arrow_array::builder::LargeBinaryBuilder;
use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, LargeBinaryArray, RecordBatch, RecordBatchIterator, RecordBatchReader,
    UInt64Array, new_null_array,
};
use arrow_cast::display::{ArrayFormatter, FormatOptions};
use arrow_row::{RowConverter, SortField};
use arrow_schema::{
    DataType, Field as ArrowField, FieldRef, Schema as ArrowSchema, SchemaRef, SortOptions,
};
use arrow_select::interleave::interleave;
use datafusion::common::{JoinType, NullEquality, config::ConfigNonZeroUsize};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
#[cfg(test)]
use datafusion::execution::context::SessionContext;
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::execution::{SendableRecordBatchStream, SpillFile};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricValue, SpillMetrics};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{ExecutionPlan, SpillManager};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::{PhysicalExpr, PhysicalSortExpr};
use datafusion_physical_plan::joins::SortMergeJoinExec;
use futures::{StreamExt, stream};
use lance_arrow::deepcopy::deep_copy_batch_sliced;
use lance_arrow::memory::MemoryAccumulator;
use lance_core::datatypes::{BlobHandling, OnMissing, OnTypeMismatch, Schema};
use lance_core::memory::{
    cgroup_memory_limit_bytes, constrained_cgroup_limit_bytes, release_file_page_cache,
    trim_glibc_heap,
};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_datafusion::exec::{
    ExecutionStatsCallback, ExecutionSummaryCounts, HardCapBatchSizeExec, LanceExecutionOptions,
    OneShotExec, collect_execution_metrics, new_session_context,
};
use lance_datafusion::spill::materialize_stream;
use lance_datafusion::utils::reader_to_stream;
use lance_table::format::Fragment;

use super::Dataset;
use super::fragment::FileFragment;
use super::hash_joiner::HashJoiner;
use super::schema_evolution::{cleanup_new_column_data_files, merge_introduces_required_field};
use super::transaction::{Operation, Transaction};
use super::update_join::late_materialize::{
    materialize_payloads_allowing_oversized_row, unique_column_name,
};

/// Row count used by scans, DataFusion operators, and the fragment updater.
const EXECUTION_BATCH_SIZE: usize = 256;
/// Default DataFusion memory pool per external-merge execution partition on unconstrained hosts.
const DEFAULT_EXTERNAL_MEMORY_POOL_SIZE_PER_PARTITION: u64 = 256 * 1024 * 1024;
/// Floor for the cgroup-scaled fallback pool so narrow sorts retain usable headroom.
const MIN_CGROUP_POOL_SIZE: u64 = 32 * 1024 * 1024;
/// Default maximum RHS row count eligible for Auto's in-memory hash path.
const DEFAULT_MAX_HASH_ROWS: usize = 250_000;
/// Upper bound on Auto's hash byte threshold even when a larger memory pool is configured.
const DEFAULT_MAX_HASH_BYTES_CAP: usize = 1024 * 1024 * 1024;
/// Upper bound for each sort's non-spillable merge reservation.
const MAX_SORT_MERGE_RESERVATION: usize = 10 * 1024 * 1024;
/// Upper bound for one lazily split RHS input slice or narrow sort batch.
const MAX_INPUT_BATCH_BYTES: usize = 25 * 1024 * 1024;
/// Fraction of the external pool allocated to one input slice / output chunk / spill buffer.
const POOL_SLICE_FRACTION: usize = 8;
/// Single partition keeps global `ROW_ADDR` ordering and predictable pool sizing.
const EXTERNAL_MERGE_PARTITIONS: usize = 1;
/// Base name for the synthetic ordinal used to recover RHS payloads after narrow-key sorts.
const RHS_ROW_ID_BASE: &str = "__lance_merge_rhs_row_id";
/// Base name for the canonical `arrow_row` key column used by both sides of the external join.
const KEY_ROW_BASE: &str = "__lance_merge_key_row";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum MergeJoinStrategy {
    #[default]
    Auto,
    #[cfg(test)]
    Hash,
    #[cfg(test)]
    SortMerge,
}

#[derive(Clone)]
pub(super) struct MergeJoinOptions {
    pub(super) execution_options: LanceExecutionOptions,
    pub(super) strategy: MergeJoinStrategy,
    pub(super) max_hash_rows: usize,
    pub(super) max_hash_bytes: usize,
    pub(super) execution_batch_size: usize,
    pub(super) sort_spill_reservation_bytes: Option<usize>,
    #[cfg(test)]
    pub(super) session_context: Option<SessionContext>,
}

/// Computes the fallback single-partition pool size from an optional cgroup memory limit.
///
/// Under constrained cgroups (`< 2 GiB`), scales down to `limit / 4` clamped to `[32 MiB, 256 MiB]`
/// so default `Dataset::merge` survives tight containers without manual `LANCE_MEM_POOL_SIZE` tuning.
fn cgroup_default_pool_size(cgroup_limit: Option<u64>) -> u64 {
    match constrained_cgroup_limit_bytes(cgroup_limit) {
        Some(limit) => (limit / 4).clamp(
            MIN_CGROUP_POOL_SIZE,
            DEFAULT_EXTERNAL_MEMORY_POOL_SIZE_PER_PARTITION,
        ),
        None => DEFAULT_EXTERNAL_MEMORY_POOL_SIZE_PER_PARTITION,
    }
}

impl MergeJoinOptions {
    fn from_cgroup_limit(cgroup_limit: Option<u64>) -> Self {
        let mut execution_options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: None,
            max_temp_directory_size: None,
            target_partition: Some(EXTERNAL_MERGE_PARTITIONS),
            batch_size: Some(EXECUTION_BATCH_SIZE),
            ..Default::default()
        };
        let default_per_partition = cgroup_default_pool_size(cgroup_limit);
        let resolved_pool_size =
            execution_options.mem_pool_size_with_default(default_per_partition);
        // Write the resolved limit back so `new_session_context` / `new_runtime_env` instantiates
        // the DataFusion memory pool with this exact value instead of falling back to 150 MiB.
        execution_options.mem_pool_size = Some(resolved_pool_size);

        let max_hash_bytes = usize::try_from(resolved_pool_size)
            .unwrap_or(usize::MAX)
            .min(DEFAULT_MAX_HASH_BYTES_CAP);
        Self {
            execution_options,
            strategy: MergeJoinStrategy::Auto,
            max_hash_rows: DEFAULT_MAX_HASH_ROWS,
            max_hash_bytes,
            execution_batch_size: EXECUTION_BATCH_SIZE,
            sort_spill_reservation_bytes: None,
            #[cfg(test)]
            session_context: None,
        }
    }

    pub(super) fn resolve_default() -> Self {
        Self::from_cgroup_limit(cgroup_memory_limit_bytes())
    }

    fn resolved_pool_size_usize(&self) -> usize {
        usize::try_from(self.execution_options.mem_pool_size()).unwrap_or(usize::MAX)
    }

    fn output_batch_budget(&self) -> usize {
        (self.resolved_pool_size_usize() / POOL_SLICE_FRACTION).max(1)
    }
}

#[derive(Clone, Copy)]
struct RhsPreparationStats {
    rows_at_selection: usize,
    estimated_bytes_at_selection: usize,
}

enum PreparedRhs {
    InMemory(Vec<RecordBatch>, RhsPreparationStats),
    External(SendableRecordBatchStream, RhsPreparationStats),
}

enum LocalStreamStorage {
    Memory(Arc<[RecordBatch]>),
    Spill {
        manager: SpillManager,
        files: VecDeque<Arc<dyn SpillFile>>,
    },
}

struct LocalMaterializedStream {
    schema: SchemaRef,
    storage: LocalStreamStorage,
}

impl LocalMaterializedStream {
    fn into_stream(self) -> DataFusionResult<SendableRecordBatchStream> {
        let schema = self.schema;
        match self.storage {
            LocalStreamStorage::Memory(batches) => {
                let batches = batches.to_vec();
                Ok(Box::pin(RecordBatchStreamAdapter::new(
                    schema,
                    stream::iter(batches.into_iter().map(Ok)),
                )))
            }
            LocalStreamStorage::Spill { manager, files } => {
                struct SpillFilesState {
                    manager: SpillManager,
                    remaining: VecDeque<Arc<dyn SpillFile>>,
                    current_stream: Option<SendableRecordBatchStream>,
                    current_file: Option<Arc<dyn SpillFile>>,
                }

                let state = SpillFilesState {
                    manager,
                    remaining: files,
                    current_stream: None,
                    current_file: None,
                };
                let output = stream::try_unfold(state, |mut state| async move {
                    loop {
                        if let Some(stream) = state.current_stream.as_mut() {
                            match stream.next().await {
                                Some(Ok(batch)) => return Ok(Some((batch, state))),
                                Some(Err(err)) => return Err(err),
                                None => {
                                    // Drop finished spill stream and its file handle immediately
                                    // so disk space and OS page cache are reclaimed incrementally.
                                    state.current_stream = None;
                                    state.current_file = None;
                                }
                            }
                        }
                        let Some(next_file) = state.remaining.pop_front() else {
                            return Ok(None);
                        };
                        let next_stream = state
                            .manager
                            .read_spill_as_stream_unbuffered(next_file.clone(), None)?;
                        state.current_file = Some(next_file);
                        state.current_stream = Some(next_stream);
                    }
                });
                Ok(Box::pin(RecordBatchStreamAdapter::new(schema, output)))
            }
        }
    }
}

/// Best-effort writeback and OS page-cache eviction for a completed Stage-2 spill chunk.
///
/// Inside tight Linux cgroup v2 containers (`memory.max` with `memory.swap.max=0`), sequential
/// multi-hundred-MiB spill writes can accumulate dirty page cache faster than kernel background
/// writeback and trigger a memcg OOM-kill even while anonymous RSS is tiny. Flushing and advising
/// `POSIX_FADV_DONTNEED` per rolled chunk bounds dirty page cache and evicts clean spill pages.
fn release_spill_file_page_cache(file: &Arc<dyn SpillFile>) {
    if let Some(path) = file.path() {
        release_file_page_cache(path);
    }
    trim_glibc_heap();
}

async fn release_spill_file_page_cache_async(file: Arc<dyn SpillFile>) {
    if !cfg!(target_os = "linux") {
        return;
    }
    let _ = tokio::task::spawn_blocking(move || release_spill_file_page_cache(&file)).await;
}

/// Best-effort writeback & page-cache eviction for newly written local `.lance` data files
/// after a wide fragment merge (`>= 32 MiB`) so consecutive wide fragments do not accumulate
/// hundreds of MiB of dirty page cache inside a tight Linux cgroup v2 container.
async fn release_new_fragment_data_files_page_cache(
    dataset: &Dataset,
    original_fragment: &FileFragment,
    updated_fragment: &Fragment,
    bytes_written: usize,
) {
    if !cfg!(target_os = "linux") || bytes_written < 32 * 1024 * 1024 {
        return;
    }
    let existing_paths: std::collections::HashSet<&str> = original_fragment
        .metadata()
        .files
        .iter()
        .map(|f| f.path.as_str())
        .collect();
    let mut local_paths: Vec<std::path::PathBuf> = Vec::new();
    for file in &updated_fragment.files {
        if !existing_paths.contains(file.path.as_str())
            && let Ok(store) = dataset.object_store(file.base_id).await
            && store.has_direct_local_paths()
        {
            let base_dir = match file.base_id {
                Some(_) => continue,
                None => dataset.data_dir(),
            };
            let obj_path = base_dir.join(file.path.as_str());
            if let Ok(Some(local)) = store.canonicalize_local_path(&obj_path).await {
                local_paths.push(local);
            }
        }
    }
    if !local_paths.is_empty() {
        let _ = tokio::task::spawn_blocking(move || {
            for path in local_paths {
                release_file_page_cache(&path);
            }
            trim_glibc_heap();
        })
        .await;
    }
}

struct AbortOnDrop(Option<tokio::task::JoinHandle<()>>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

/// Best-effort writeback, OS page-cache eviction, and glibc arena trim for all spill files
/// inside this operation's private DataFusion `DiskManager` directory.
fn release_spill_dir_page_cache_and_trim(spill_dir: &std::path::Path) {
    if !cfg!(target_os = "linux") {
        return;
    }
    if let Ok(entries) = std::fs::read_dir(spill_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file() {
                release_file_page_cache(&path);
            }
        }
    }
    trim_glibc_heap();
}

fn wrap_stage6_spill_flush_stream(
    input: SendableRecordBatchStream,
    runtime: Arc<RuntimeEnv>,
    spill_dir: Option<std::path::PathBuf>,
    flush_interval_bytes: usize,
) -> SendableRecordBatchStream {
    let schema = input.schema();
    struct Stage6FlushState {
        input: SendableRecordBatchStream,
        runtime: Arc<RuntimeEnv>,
        spill_dir: Option<std::path::PathBuf>,
        flush_interval_bytes: usize,
        emitted_since_flush: usize,
        last_spill_bytes: u64,
    }
    let state = Stage6FlushState {
        input,
        runtime,
        spill_dir,
        flush_interval_bytes: flush_interval_bytes.max(16 * 1024 * 1024),
        emitted_since_flush: 0,
        last_spill_bytes: 0,
    };
    let output = stream::try_unfold(state, |mut state| async move {
        let Some(batch) = state.input.next().await else {
            if let Some(dir) = state.spill_dir.clone() {
                let _ = tokio::task::spawn_blocking(move || {
                    release_spill_dir_page_cache_and_trim(&dir);
                })
                .await;
            }
            return Ok(None);
        };
        let batch = batch?;
        state.emitted_since_flush = state
            .emitted_since_flush
            .saturating_add(batch.get_array_memory_size());
        let cur_spill = state.runtime.disk_manager.spilling_progress().current_bytes;
        let spill_delta = cur_spill.saturating_sub(state.last_spill_bytes);
        if state.emitted_since_flush >= state.flush_interval_bytes
            || spill_delta >= state.flush_interval_bytes as u64
        {
            state.emitted_since_flush = 0;
            state.last_spill_bytes = cur_spill;
            if let Some(dir) = state.spill_dir.clone() {
                let _ = tokio::task::spawn_blocking(move || {
                    release_spill_dir_page_cache_and_trim(&dir);
                })
                .await;
            } else {
                maybe_trim_allocator_after_wide_chunk(
                    state.flush_interval_bytes,
                    state.flush_interval_bytes,
                );
            }
        }
        Ok(Some((batch, state)))
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, output))
}

/// Best-effort return of freed glibc arena pages after releasing large wide chunks.
///
/// On multi-core GNU/Linux hosts, `tokio::task::spawn_blocking` and encoder worker threads
/// allocate multi-MiB chunks in distinct glibc arenas and raise glibc's dynamic mmap threshold,
/// retaining hundreds of MiB of freed buffers across wide-column writes unless trimmed.
#[inline]
fn maybe_trim_allocator_after_wide_chunk(bytes_released: usize, budget: usize) {
    if bytes_released >= (budget / 2).max(4 * 1024 * 1024) {
        trim_glibc_heap();
    }
}

struct SplitRhsResult {
    narrow_keys: LocalMaterializedStream,
    payloads: LocalMaterializedStream,
    max_payload_row_bytes: usize,
    narrow_metrics: ExecutionPlanMetricsSet,
    payload_metrics: ExecutionPlanMetricsSet,
}

enum MergeTarget<'a> {
    Dataset(&'a Dataset),
    Fragment(&'a FileFragment),
}

impl MergeTarget<'_> {
    fn dataset(&self) -> &Dataset {
        match self {
            Self::Dataset(dataset) => dataset,
            Self::Fragment(fragment) => fragment.dataset(),
        }
    }

    fn schema(&self) -> &Schema {
        match self {
            Self::Dataset(dataset) => dataset.schema(),
            Self::Fragment(fragment) => fragment.schema(),
        }
    }

    fn left_missing_message(&self, left_on: &str) -> String {
        match self {
            Self::Dataset(_) => format!("Column {left_on} does not exist in the left side dataset"),
            Self::Fragment(_) => {
                format!("Column {left_on} does not exist in the left side fragment")
            }
        }
    }

    fn right_missing_message(&self, right_on: &str) -> String {
        match self {
            Self::Dataset(_) => {
                format!("Column {right_on} does not exist in the right side dataset")
            }
            Self::Fragment(_) => {
                format!("Column {right_on} does not exist in the right side fragment")
            }
        }
    }

    fn overlap_message(&self, column: &str) -> String {
        match self {
            Self::Dataset(_) => format!("Column {column} exists in both sides of the dataset"),
            Self::Fragment(_) => {
                format!("Column {column} exists in left side fragment and right side dataset")
            }
        }
    }
}

pub(super) async fn merge_dataset(
    dataset: &mut Dataset,
    stream: Box<dyn RecordBatchReader + Send>,
    left_on: &str,
    right_on: &str,
) -> Result<()> {
    merge_dataset_with_options(
        dataset,
        stream,
        left_on,
        right_on,
        MergeJoinOptions::resolve_default(),
    )
    .await
}

pub(super) async fn merge_dataset_with_options(
    dataset: &mut Dataset,
    stream: Box<dyn RecordBatchReader + Send>,
    left_on: &str,
    right_on: &str,
    options: MergeJoinOptions,
) -> Result<()> {
    let original_fragments = dataset.get_fragments();
    let (updated_fragments, new_schema) = merge_fragments_with_options(
        MergeTarget::Dataset(dataset),
        &original_fragments,
        stream,
        left_on,
        right_on,
        options,
    )
    .await?;

    let preserves_nullability = !merge_introduces_required_field(dataset.schema(), &new_schema);
    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::Merge {
            fragments: updated_fragments,
            schema: new_schema,
            preserves_nullability,
        },
        None,
    );

    // Once `apply_commit` has been invoked, an error does not prove the commit did not land;
    // leave newly written files for dataset GC rather than risking live-data loss.
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await?;

    Ok(())
}

pub(super) async fn merge_fragment(
    fragment: &mut FileFragment,
    stream: Box<dyn RecordBatchReader + Send>,
    left_on: &str,
    right_on: &str,
) -> Result<(Fragment, Schema)> {
    merge_fragment_with_options(
        fragment,
        stream,
        left_on,
        right_on,
        MergeJoinOptions::resolve_default(),
    )
    .await
}

pub(super) async fn merge_fragment_with_options(
    fragment: &mut FileFragment,
    stream: Box<dyn RecordBatchReader + Send>,
    left_on: &str,
    right_on: &str,
    options: MergeJoinOptions,
) -> Result<(Fragment, Schema)> {
    let original = [fragment.clone()];
    let (mut updated_fragments, new_schema) = merge_fragments_with_options(
        MergeTarget::Fragment(fragment),
        &original,
        stream,
        left_on,
        right_on,
        options,
    )
    .await?;
    let new_fragment = updated_fragments.pop().ok_or_else(|| {
        Error::internal("Fragment merge produced no updated fragment metadata".to_string())
    })?;
    Ok((new_fragment, new_schema))
}

async fn merge_fragments_with_options(
    target: MergeTarget<'_>,
    fragments: &[FileFragment],
    stream: Box<dyn RecordBatchReader + Send>,
    left_on: &str,
    right_on: &str,
    options: MergeJoinOptions,
) -> Result<(Vec<Fragment>, Schema)> {
    let left_schema = target.schema();
    if left_schema.field(left_on).is_none() && left_on != ROW_ID && left_on != ROW_ADDR {
        return Err(Error::invalid_input(target.left_missing_message(left_on)));
    }
    let right_schema = stream.schema();
    if right_schema.field_with_name(right_on).is_err() {
        return Err(Error::invalid_input(target.right_missing_message(right_on)));
    }
    let mut keep_indices = Vec::with_capacity(right_schema.fields().len().saturating_sub(1));
    for (idx, field) in right_schema.fields().iter().enumerate() {
        if field.name() == right_on {
            // `right_on` may share a name with `left_on` and is omitted from the output columns.
            continue;
        }
        if left_schema.field(field.name()).is_some() {
            return Err(Error::invalid_input(target.overlap_message(field.name())));
        }
        keep_indices.push(idx);
    }
    if keep_indices.is_empty() {
        return Err(Error::invalid_input(format!(
            "The right side has no columns besides the join key '{right_on}', so there is nothing to merge"
        )));
    }

    let out_schema = Arc::new(right_schema.project(&keep_indices)?);
    let mut new_schema: Schema = left_schema.merge(out_schema.as_ref())?;
    new_schema.try_set_field_id(Some(target.dataset().manifest.max_field_id()))?;
    let write_schema = new_schema.project_by_schema(
        out_schema.as_ref(),
        OnMissing::Error,
        OnTypeMismatch::Error,
    )?;
    // Validate only the new output columns (excluding `right_on`, which may legitimately be
    // `_rowid` or `_rowaddr`) so reserved metadata names cannot collide with internal join columns.
    write_schema.validate_writable()?;

    match prepare_rhs(stream, right_on, &options).await? {
        PreparedRhs::InMemory(batches, stats) => {
            let result = run_hash_merge(
                target.dataset(),
                fragments,
                batches,
                right_schema,
                left_on,
                right_on,
                &write_schema,
                &new_schema,
                &options,
            )
            .await?;
            report_strategy_selection(
                options.execution_options.execution_stats_callback.as_ref(),
                "hash",
                stats,
                &options,
            );
            Ok((result, new_schema))
        }
        PreparedRhs::External(right_stream, stats) => {
            if !options.execution_options.use_spilling() {
                return Err(Error::not_supported(
                    "A large merge requires DataFusion spill support, but spilling is disabled"
                        .to_string(),
                ));
            }
            // Match existing zero-fragment dataset behavior: validate key types only when at
            // least one target fragment exists, before paying external sort/spill cost.
            if !fragments.is_empty() {
                validate_key_types(left_schema, left_on, right_schema.as_ref(), right_on)?;
            }
            let updated_fragments = run_external_merge(
                target,
                fragments,
                right_stream,
                left_on,
                right_on,
                out_schema,
                &write_schema,
                &new_schema,
                options,
                stats,
            )
            .await?;
            Ok((updated_fragments, new_schema))
        }
    }
}

fn is_left_key_blob_as_binary(
    left_schema: &Schema,
    left_on: &str,
    right_key_type: &DataType,
) -> bool {
    left_on != ROW_ID
        && left_on != ROW_ADDR
        && right_key_type == &DataType::LargeBinary
        && left_schema.field(left_on).is_some_and(|f| f.is_blob())
}

fn validate_key_types(
    left_schema: &Schema,
    left_on: &str,
    right_schema: &ArrowSchema,
    right_on: &str,
) -> Result<()> {
    let right_type = right_schema.field_with_name(right_on)?.data_type();
    let left_type = match left_on {
        ROW_ID | ROW_ADDR => DataType::UInt64,
        _ => {
            let field = left_schema
                .field(left_on)
                .ok_or_else(|| Error::invalid_input(format!("Column {left_on} does not exist")))?;
            if field.is_blob() && right_type == &DataType::LargeBinary {
                DataType::LargeBinary
            } else {
                field.data_type()
            }
        }
    };
    if &left_type != right_type {
        return Err(Error::invalid_input(format!(
            "Index column type mismatch: expected {right_type}, got {left_type}"
        )));
    }
    Ok(())
}

async fn prepare_rhs(
    reader: Box<dyn RecordBatchReader + Send>,
    right_on: &str,
    options: &MergeJoinOptions,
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
    let mut saw_any_batch = false;

    while let Some(batch) = unread.next().await {
        let batch = batch?;
        saw_any_batch = true;
        if batch.num_rows() == 0 {
            if prefetched.is_empty() {
                prefetched.push(batch);
            }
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
            MergeJoinStrategy::Auto => next_row_count
                .zip(estimated_bytes)
                .map(|(rows, bytes)| rows <= options.max_hash_rows && bytes <= hash_byte_budget)
                .unwrap_or(false),
            #[cfg(test)]
            MergeJoinStrategy::Hash => true,
            #[cfg(test)]
            MergeJoinStrategy::SortMerge => false,
        };
        row_count = next_row_count.unwrap_or(usize::MAX);

        if !is_within_limits {
            tracing::debug!(
                strategy = "external",
                estimated_bytes = estimated_bytes.unwrap_or(u64::MAX as usize),
                rows = row_count,
                hash_byte_budget,
                resolved_pool_size,
                max_temp_directory_size = options.execution_options.max_temp_directory_size(),
                "selected dataset merge join strategy"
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

    if !saw_any_batch {
        return Err(Error::invalid_input("HashJoiner: No data".to_string()));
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
        "selected dataset merge join strategy"
    );
    Ok(PreparedRhs::InMemory(
        prefetched,
        RhsPreparationStats {
            rows_at_selection: row_count,
            estimated_bytes_at_selection: estimated_bytes,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
async fn run_hash_merge(
    dataset: &Dataset,
    fragments: &[FileFragment],
    batches: Vec<RecordBatch>,
    right_schema: SchemaRef,
    left_on: &str,
    right_on: &str,
    write_schema: &Schema,
    new_schema: &Schema,
    options: &MergeJoinOptions,
) -> Result<Vec<Fragment>> {
    let right_key_type = right_schema.field_with_name(right_on)?.data_type().clone();
    let left_key_blob_as_binary =
        is_left_key_blob_as_binary(dataset.schema(), left_on, &right_key_type);
    let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
        batches.into_iter().map(Ok),
        right_schema,
    ));
    let joiner = Arc::new(HashJoiner::try_new(reader, right_on).await?);

    let mut written_fragments = Vec::with_capacity(fragments.len());
    let pool_size = options.resolved_pool_size_usize();
    let output_batch_budget = options.output_batch_budget();

    for fragment in fragments {
        match merge_single_fragment_hash(
            dataset,
            fragment,
            &joiner,
            left_on,
            left_key_blob_as_binary,
            write_schema,
            new_schema,
            pool_size,
            output_batch_budget,
        )
        .await
        {
            Ok(updated) => written_fragments.push(updated),
            Err(err) => {
                cleanup_new_column_data_files(fragments, &written_fragments).await;
                return Err(err);
            }
        }
    }

    Ok(written_fragments)
}

async fn lookup_blob_key_indices_bounded(
    dataset: &Dataset,
    joiner: &HashJoiner,
    row_addrs: &UInt64Array,
    column: &str,
    key_read_budget: usize,
) -> Result<(Vec<(usize, usize)>, usize)> {
    let blobs = dataset
        .table_view()
        .to_table()
        .take_blobs_by_addresses(row_addrs.values(), column)
        .await?;
    let budget = key_read_budget.max(1);
    let mut all_indices = Vec::with_capacity(blobs.len());
    let mut chunk_count = 0usize;
    let mut pos = 0usize;

    while pos < blobs.len() {
        let chunk_start = pos;
        let mut chunk_bytes = 0usize;
        while pos < blobs.len() {
            let blob_bytes = blobs[pos]
                .as_ref()
                .map(|blob| usize::try_from(blob.size()).unwrap_or(usize::MAX))
                .unwrap_or(0);
            if pos > chunk_start && chunk_bytes.saturating_add(blob_bytes) > budget {
                break;
            }
            chunk_bytes = chunk_bytes.saturating_add(blob_bytes);
            pos += 1;
        }

        let chunk_len = pos - chunk_start;
        let mut builder = LargeBinaryBuilder::with_capacity(chunk_len, chunk_bytes);
        for blob in &blobs[chunk_start..pos] {
            match blob {
                None => builder.append_null(),
                Some(blob_file) => {
                    let data = blob_file.read().await?;
                    builder.append_value(data.as_ref());
                }
            }
        }
        let chunk_array: ArrayRef = Arc::new(builder.finish());
        let chunk_indices = joiner.lookup_indices(chunk_array)?;
        all_indices.extend(chunk_indices);
        chunk_count += 1;
        maybe_trim_allocator_after_wide_chunk(chunk_bytes, budget);
    }

    Ok((all_indices, chunk_count))
}

#[allow(clippy::too_many_arguments)]
async fn merge_single_fragment_hash(
    dataset: &Dataset,
    fragment: &FileFragment,
    joiner: &HashJoiner,
    left_on: &str,
    left_key_blob_as_binary: bool,
    write_schema: &Schema,
    new_schema: &Schema,
    pool_size: usize,
    output_batch_budget: usize,
) -> Result<Fragment> {
    let mut read_columns = if left_key_blob_as_binary {
        vec![ROW_ADDR]
    } else {
        vec![left_on]
    };
    if !read_columns.contains(&ROW_ADDR) {
        read_columns.push(ROW_ADDR);
    }
    let mut updater = fragment
        .updater(
            Some(&read_columns),
            Some((write_schema.clone(), new_schema.clone())),
            None,
            None,
        )
        .await?;

    let mut fragment_bytes_written = 0usize;
    let result: Result<Fragment> = async {
        let is_legacy_v1 = updater.is_legacy_v1();
        let out_schema = joiner.out_schema().clone();
        let null_row_bytes = schema_null_output_row_bytes(out_schema.as_ref());
        let mut cached_blank_row_bytes: Option<usize> = None;

        while let Some(batch) = updater.next().await? {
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

            let row_addrs = batch
                .column_by_name(ROW_ADDR)
                .and_then(|arr| arr.as_any().downcast_ref::<UInt64Array>())
                .ok_or_else(|| {
                    Error::internal(format!(
                        "Updater column '{ROW_ADDR}' must be a UInt64 array"
                    ))
                })?
                .clone();

            let indices = if left_key_blob_as_binary {
                lookup_blob_key_indices_bounded(
                    dataset,
                    joiner,
                    &row_addrs,
                    left_on,
                    output_batch_budget,
                )
                .await?
                .0
            } else {
                let index_column = batch
                    .column_by_name(left_on)
                    .ok_or_else(|| {
                        Error::internal(format!("Updater did not return join key '{left_on}'"))
                    })?
                    .clone();
                joiner.lookup_indices(index_column)?
            };

            if is_legacy_v1 {
                let deleted_in_group =
                    updater.peek_next_deleted_count(u32::try_from(live_rows).map_err(|_| {
                        Error::internal(format!("Live batch rows {live_rows} exceed u32 limit"))
                    })?)?;
                check_legacy_v1_hash_budget(
                    joiner.batches(),
                    &indices,
                    deleted_in_group,
                    pool_size,
                    out_schema.as_ref(),
                )?;
                let merged = joiner.collect_indices(dataset, Arc::new(indices)).await?;
                updater.update(merged).await?;
                continue;
            }

            let mut chunk_start = 0usize;
            let mut chunk_live_bytes = 0usize;
            let mut chunk_inter_deleted = 0usize;
            let mut prev_offset: Option<u32> = None;

            for row_idx in 0..live_rows {
                let (batch_i, row_i) = indices[row_idx];
                let row_bytes = hash_entry_bytes(joiner.batches(), batch_i, row_i, null_row_bytes);
                let cur_offset = RowAddress::from(row_addrs.value(row_idx)).row_offset();
                let gap = prev_offset
                    .map(|prev| cur_offset.saturating_sub(prev.saturating_add(1)) as usize)
                    .unwrap_or(0);

                // Before `cached_blank_row_bytes` is known, flush before any physical gap so
                // row 0 runs through `estimate_blank_row_bytes` immediately and bounds future gaps.
                let flush_for_unknown_gap = gap > 0 && cached_blank_row_bytes.is_none();
                let est_blank_bytes = cached_blank_row_bytes.unwrap_or(0);
                let next_inter_deleted = chunk_inter_deleted.saturating_add(gap);
                let next_live_bytes = chunk_live_bytes.saturating_add(row_bytes);
                let next_total_bytes = next_live_bytes
                    .saturating_add(next_inter_deleted.saturating_mul(est_blank_bytes));

                if row_idx > chunk_start
                    && (flush_for_unknown_gap || next_total_bytes > output_batch_budget)
                {
                    let slice = Arc::new(indices[chunk_start..row_idx].to_vec());
                    let chunk = joiner.collect_indices(dataset, slice).await?;
                    let chunk_bytes = chunk.get_array_memory_size();
                    fragment_bytes_written = fragment_bytes_written.saturating_add(chunk_bytes);
                    if cached_blank_row_bytes.is_none() {
                        cached_blank_row_bytes = Some(updater.estimate_blank_row_bytes(&chunk)?);
                    }
                    updater
                        .write_batch_chunk_bounded(chunk, output_batch_budget)
                        .await?;
                    maybe_trim_allocator_after_wide_chunk(chunk_bytes, output_batch_budget);
                    chunk_start = row_idx;
                    chunk_live_bytes = row_bytes;
                    chunk_inter_deleted = 0;
                    prev_offset = Some(cur_offset);
                } else {
                    chunk_live_bytes = next_live_bytes;
                    chunk_inter_deleted = next_inter_deleted;
                    prev_offset = Some(cur_offset);
                }
            }

            if chunk_start < live_rows {
                let slice = Arc::new(indices[chunk_start..live_rows].to_vec());
                let chunk = joiner.collect_indices(dataset, slice).await?;
                let chunk_bytes = chunk.get_array_memory_size();
                fragment_bytes_written = fragment_bytes_written.saturating_add(chunk_bytes);
                if cached_blank_row_bytes.is_none() {
                    cached_blank_row_bytes = Some(updater.estimate_blank_row_bytes(&chunk)?);
                }
                updater
                    .write_batch_chunk_bounded(chunk, output_batch_budget)
                    .await?;
                maybe_trim_allocator_after_wide_chunk(chunk_bytes, output_batch_budget);
            }
            updater.finish_batch_chunks(output_batch_budget).await?;
        }

        updater.finish().await
    }
    .await;

    match result {
        Ok(updated_fragment) => {
            release_new_fragment_data_files_page_cache(
                dataset,
                fragment,
                &updated_fragment,
                fragment_bytes_written,
            )
            .await;
            Ok(updated_fragment)
        }
        Err(err) => {
            updater.cleanup_unfinished_writer().await;
            Err(err)
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_external_merge(
    target: MergeTarget<'_>,
    fragments: &[FileFragment],
    right_stream: SendableRecordBatchStream,
    left_on: &str,
    right_on: &str,
    out_schema: SchemaRef,
    write_schema: &Schema,
    new_schema: &Schema,
    options: MergeJoinOptions,
    preparation_stats: RhsPreparationStats,
) -> Result<Vec<Fragment>> {
    // Run the single-partition external sort-merge pipeline on an isolated `current_thread`
    // Tokio runtime (with at most 2 blocking threads) so all DataFusion/Arrow allocations stay
    // concentrated in 1-2 glibc arenas instead of scattering across every host worker thread.
    let owned_is_fragment = matches!(target, MergeTarget::Fragment(_));
    let owned_dataset = target.dataset().clone();
    let owned_fragment = match target {
        MergeTarget::Dataset(_) => None,
        MergeTarget::Fragment(fragment) => Some(fragment.clone()),
    };
    let owned_fragments = fragments.to_vec();
    let left_on = left_on.to_string();
    let right_on = right_on.to_string();
    let write_schema = write_schema.clone();
    let new_schema = new_schema.clone();

    tokio::task::spawn_blocking(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(2)
            .enable_all()
            .build()
            .map_err(|err| {
                Error::internal(format!(
                    "Failed to build single-thread external merge runtime: {err}"
                ))
            })?;
        rt.block_on(async move {
            let owned_target = if owned_is_fragment {
                MergeTarget::Fragment(owned_fragment.as_ref().expect("fragment target must exist"))
            } else {
                MergeTarget::Dataset(&owned_dataset)
            };
            run_external_merge_inner(
                owned_target,
                &owned_fragments,
                right_stream,
                &left_on,
                &right_on,
                out_schema,
                &write_schema,
                &new_schema,
                options,
                preparation_stats,
            )
            .await
        })
    })
    .await
    .map_err(|err| Error::internal(format!("External merge runtime task failed: {err}")))?
}

#[allow(clippy::too_many_arguments)]
async fn run_external_merge_inner(
    target: MergeTarget<'_>,
    fragments: &[FileFragment],
    right_stream: SendableRecordBatchStream,
    left_on: &str,
    right_on: &str,
    out_schema: SchemaRef,
    write_schema: &Schema,
    new_schema: &Schema,
    options: MergeJoinOptions,
    preparation_stats: RhsPreparationStats,
) -> Result<Vec<Fragment>> {
    let MergeJoinOptions {
        mut execution_options,
        execution_batch_size,
        sort_spill_reservation_bytes,
        #[cfg(test)]
        session_context,
        ..
    } = options;
    execution_options.batch_size = Some(execution_batch_size);
    execution_options.target_partition = Some(EXTERNAL_MERGE_PARTITIONS);

    let pool_size = usize::try_from(execution_options.mem_pool_size()).unwrap_or(usize::MAX);
    let sort_spill_reservation_bytes = sort_spill_reservation_bytes.unwrap_or_else(|| {
        MAX_SORT_MERGE_RESERVATION
            .min(pool_size / POOL_SLICE_FRACTION)
            .max(1)
    });
    if sort_spill_reservation_bytes >= pool_size {
        return Err(Error::invalid_input(format!(
            "Merge sort_spill_reservation_bytes must be smaller than the external memory pool: \
             reservation={sort_spill_reservation_bytes}, pool_size={pool_size}"
        )));
    }
    let input_batch_cap = external_input_batch_cap(pool_size);
    let materialization_memory_limit = (pool_size / POOL_SLICE_FRACTION).max(1);

    #[cfg(test)]
    let session = session_context.unwrap_or_else(|| new_session_context(&execution_options));
    #[cfg(not(test))]
    let session = new_session_context(&execution_options);

    let mut state = session.state();
    state
        .config_mut()
        .options_mut()
        .execution
        .sort_spill_reservation_bytes = sort_spill_reservation_bytes;
    state.config_mut().options_mut().execution.batch_size =
        ConfigNonZeroUsize::try_new(execution_batch_size).map_err(|_| {
            Error::invalid_input(format!(
                "Merge execution_batch_size must be greater than zero, got {execution_batch_size}"
            ))
        })?;
    let task_context = state.task_ctx();

    let right_schema = right_stream.schema();
    let right_key_index = right_schema.index_of(right_on)?;
    let right_key_type = right_schema.field(right_key_index).data_type().clone();
    let left_key_blob_as_binary =
        is_left_key_blob_as_binary(target.schema(), left_on, &right_key_type);
    let rhs_row_id_name = unique_column_name(&right_schema, RHS_ROW_ID_BASE);
    let key_row_name = unique_column_name(&right_schema, KEY_ROW_BASE);
    let payload_indices = out_schema
        .fields()
        .iter()
        .map(|field| right_schema.index_of(field.name()))
        .collect::<std::result::Result<Vec<_>, _>>()?;

    // Stage 2: Single-pass lazy slicing & split RHS materialization.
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
    )
    .await?;

    // Stage 3: Sort narrow RHS encoded keys & fail fast on duplicate keys (including NULLs).
    let narrow_right_source =
        Arc::new(OneShotExec::new(narrow_keys.into_stream()?)) as Arc<dyn ExecutionPlan>;
    let sorted_right = sort_by_column(narrow_right_source, &key_row_name, input_batch_cap)?;
    let sorted_right_stream = sorted_right.execute(0, task_context.clone())?;
    let validated_right = validate_unique_sorted_keys(
        sorted_right_stream,
        &key_row_name,
        &rhs_row_id_name,
        right_on.to_string(),
        right_key_type,
    )?;
    let (validated_right_stream, right_materialization_metrics) = materialize_stream(
        validated_right,
        task_context.runtime_env(),
        materialization_memory_limit,
        "materializing sorted unique merge RHS keys",
    )
    .await?;

    // Stage 4: Preserve zero-fragment dataset behavior (duplicates already validated above).
    if fragments.is_empty() {
        drop(validated_right_stream);
        drop(payloads);
        if let Some(callback) = execution_options.execution_stats_callback.as_ref() {
            let mut counts = ExecutionSummaryCounts::default();
            record_strategy_selection(
                &mut counts,
                "sort_merge",
                preparation_stats,
                &execution_options,
                options.max_hash_bytes,
            );
            collect_metric_set(&narrow_metrics, &mut counts, "rhs_narrow_materialization");
            collect_metric_set(&payload_metrics, &mut counts, "rhs_payload_materialization");
            collect_execution_metrics(sorted_right.as_ref(), &mut counts);
            collect_spill_metrics(sorted_right.as_ref(), &mut counts, "rhs_sort");
            collect_metric_set(
                &right_materialization_metrics,
                &mut counts,
                "rhs_unique_materialization",
            );
            callback(&counts);
        }
        return Ok(Vec::new());
    }

    // Stage 5: Single narrow LHS scan + canonical RowConverter key encoding + SortMergeJoin.
    let left_stream = scan_left_keys(
        &target,
        left_on,
        left_key_blob_as_binary,
        &key_row_name,
        execution_batch_size,
        input_batch_cap,
        &execution_options,
    )
    .await?;
    let left_source = Arc::new(OneShotExec::new(left_stream)) as Arc<dyn ExecutionPlan>;
    let sorted_left = sort_by_column(left_source, &key_row_name, input_batch_cap)?;
    let validated_right_plan = Arc::new(OneShotExec::new(validated_right_stream));

    let left_key_index = sorted_left.schema().index_of(&key_row_name)?;
    let right_key_index = validated_right_plan.schema().index_of(&key_row_name)?;
    let join = Arc::new(SortMergeJoinExec::try_new(
        sorted_left.clone(),
        validated_right_plan.clone(),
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

    let left_column_count = sorted_left.schema().fields().len();
    let left_address_index = sorted_left.schema().index_of(ROW_ADDR)?;
    let right_row_id_index = validated_right_plan.schema().index_of(&rhs_row_id_name)?;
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
        "materializing unsorted merge patch mappings",
    )
    .await?;
    let unsorted_patch_mappings =
        Arc::new(OneShotExec::new(unsorted_patch_mappings)) as Arc<dyn ExecutionPlan>;
    let sorted_patch_mappings =
        sort_by_column(unsorted_patch_mappings, &rhs_row_id_name, input_batch_cap)?;
    let sorted_patch_mapping_stream = sorted_patch_mappings.execute(0, task_context.clone())?;
    let (sorted_patch_mapping_stream, patch_mapping_materialization_metrics) = materialize_stream(
        sorted_patch_mapping_stream,
        task_context.runtime_env(),
        materialization_memory_limit,
        "materializing RHS-row-ordered merge patch mappings",
    )
    .await?;

    // Stage 6: Late payload materialization & byte-derived ROW_ADDR sort.
    // Capture this operation's private DataFusion spill directory (if any spill file exists)
    // before transferring sole ownership of the rolled payload spill files.
    let session_spill_dir = match &payloads.storage {
        LocalStreamStorage::Spill { files, .. } => files
            .front()
            .and_then(|f| f.path())
            .and_then(|p| p.parent())
            .map(std::path::Path::to_path_buf),
        LocalStreamStorage::Memory(_) => None,
    };
    let payload_reader = payloads.into_stream()?;
    let patches = materialize_payloads_allowing_oversized_row(
        sorted_patch_mapping_stream,
        payload_reader,
        &rhs_row_id_name,
        out_schema.clone(),
        materialization_memory_limit,
    )?;

    // DataFusion's `SortPreservingMergeStream` emits by row count (`batch_size`) while holding
    // referenced source batches in the pool. Derive `wide_sort_batch_size` from the exact
    // observed max payload row width so wide-payload k-way merges cannot exhaust the pool.
    let wide_sort_output_budget = (materialization_memory_limit / 2).max(1);
    let wide_sort_batch_size =
        (wide_sort_output_budget / max_payload_row_bytes.max(1)).clamp(1, execution_batch_size);
    let mut wide_sort_state = session.state();
    // For wide payloads, reserve up to half the pool for `SortExec`'s sort/merge working copy
    // (while still leaving headroom for `max_payload_row_bytes`) so `in_mem_batches + sort_copy`
    // stays bounded within `pool_size` instead of peaking at ~2x `pool_size`.
    let wide_sort_reservation = options.sort_spill_reservation_bytes.unwrap_or_else(|| {
        if max_payload_row_bytes >= 64 * 1024 {
            (pool_size / 2)
                .min(
                    pool_size
                        .saturating_sub(max_payload_row_bytes)
                        .max(pool_size / POOL_SLICE_FRACTION),
                )
                .max(1)
        } else {
            sort_spill_reservation_bytes
        }
    });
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
    let wide_sort_task_context = wide_sort_state.task_ctx();

    let flush_interval_bytes =
        materialization_memory_limit.clamp(16 * 1024 * 1024, 32 * 1024 * 1024);
    // Keep a scoped background flusher alive across Stage 6 + Stage 7 for wide payloads so
    // `SortExec`'s internal multi-pass intermediate merge also flushes dirty spill pages and
    // trims glibc arenas while neither input nor output streams are yielding batches.
    let _stage6_spill_flusher = if max_payload_row_bytes >= 64 * 1024
        && let Some(dir) = session_spill_dir.clone()
    {
        let dm = task_context.runtime_env().disk_manager.clone();
        Some(AbortOnDrop(Some(tokio::spawn(async move {
            let mut last_bytes = dm.spilling_progress().current_bytes;
            let mut interval = tokio::time::interval(std::time::Duration::from_millis(250));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                let cur_bytes = dm.spilling_progress().current_bytes;
                if cur_bytes != last_bytes {
                    last_bytes = cur_bytes;
                    let dir_clone = dir.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        release_spill_dir_page_cache_and_trim(&dir_clone);
                    })
                    .await;
                }
            }
        }))))
    } else {
        None
    };
    let patches = wrap_stage6_spill_flush_stream(
        patches,
        task_context.runtime_env(),
        session_spill_dir.clone(),
        flush_interval_bytes,
    );
    let unsorted_patches = Arc::new(OneShotExec::new(patches)) as Arc<dyn ExecutionPlan>;
    let sorted_patches = sort_by_column(unsorted_patches, ROW_ADDR, wide_sort_output_budget)?;
    let patch_stream = wrap_stage6_spill_flush_stream(
        sorted_patches.execute(0, wide_sort_task_context)?,
        task_context.runtime_env(),
        session_spill_dir,
        flush_interval_bytes,
    );

    // Stage 7: Linear multi-fragment streaming write sorted by ascending `fragment.id()`.
    let mut ordered_fragments = fragments
        .iter()
        .enumerate()
        .map(|(manifest_idx, fragment)| Ok((manifest_idx, fragment_id(fragment)?, fragment)))
        .collect::<Result<Vec<_>>>()?;
    ordered_fragments.sort_by_key(|(_, frag_id, _)| *frag_id);

    let mut patch_cursor =
        SortedMergePatchCursor::try_new(patch_stream, out_schema.clone()).await?;
    let mut written_in_order: Vec<(usize, Fragment)> = Vec::with_capacity(fragments.len());

    let write_result: Result<()> = async {
        for &(manifest_idx, frag_id, fragment) in &ordered_fragments {
            let updated = write_fragment_external(
                target.dataset(),
                fragment,
                frag_id,
                &mut patch_cursor,
                write_schema,
                new_schema,
                execution_batch_size,
                pool_size,
                materialization_memory_limit,
            )
            .await?;
            written_in_order.push((manifest_idx, updated));
        }
        patch_cursor.ensure_exhausted()?;
        Ok(())
    }
    .await;

    if let Err(err) = write_result {
        let written_fragments = written_in_order
            .into_iter()
            .map(|(_, frag)| frag)
            .collect::<Vec<_>>();
        cleanup_new_column_data_files(fragments, &written_fragments).await;
        return Err(err);
    }

    if let Some(callback) = execution_options.execution_stats_callback.as_ref() {
        let mut counts = ExecutionSummaryCounts::default();
        record_strategy_selection(
            &mut counts,
            "sort_merge",
            preparation_stats,
            &execution_options,
            options.max_hash_bytes,
        );
        counts.all_counts.insert(
            "merge_join_wide_sort_batch_size".to_string(),
            wide_sort_batch_size,
        );
        collect_metric_set(&narrow_metrics, &mut counts, "rhs_narrow_materialization");
        collect_metric_set(&payload_metrics, &mut counts, "rhs_payload_materialization");
        collect_execution_metrics(sorted_right.as_ref(), &mut counts);
        collect_spill_metrics(sorted_right.as_ref(), &mut counts, "rhs_sort");
        collect_metric_set(
            &right_materialization_metrics,
            &mut counts,
            "rhs_unique_materialization",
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

    // Restore original manifest fragment order before committing `Operation::Merge`.
    written_in_order.sort_by_key(|(manifest_idx, _)| *manifest_idx);
    Ok(written_in_order.into_iter().map(|(_, frag)| frag).collect())
}

#[allow(clippy::too_many_arguments)]
async fn write_fragment_external(
    dataset: &Dataset,
    fragment: &FileFragment,
    frag_id: u32,
    patch_cursor: &mut SortedMergePatchCursor,
    write_schema: &Schema,
    new_schema: &Schema,
    execution_batch_size: usize,
    pool_size: usize,
    output_batch_budget: usize,
) -> Result<Fragment> {
    let mut updater = fragment
        .updater(
            Some(&[ROW_ADDR]),
            Some((write_schema.clone(), new_schema.clone())),
            Some(u32::try_from(execution_batch_size).map_err(|_| {
                Error::invalid_input(format!(
                    "Merge execution_batch_size exceeds u32: {execution_batch_size}"
                ))
            })?),
            None,
        )
        .await?;

    let mut fragment_bytes_written = 0usize;
    let result: Result<Fragment> = async {
        let is_legacy_v1 = updater.is_legacy_v1();
        let out_schema = patch_cursor.payload_schema().clone();
        let mut cached_blank_row_bytes: Option<usize> = None;

        while let Some(batch) = updater.next().await? {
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

            let addresses = batch
                .column_by_name(ROW_ADDR)
                .and_then(|arr| arr.as_any().downcast_ref::<UInt64Array>())
                .ok_or_else(|| {
                    Error::internal(format!(
                        "Updater column '{ROW_ADDR}' must be a UInt64 array"
                    ))
                })?
                .clone();

            if is_legacy_v1 {
                let deleted_in_group =
                    updater.peek_next_deleted_count(u32::try_from(live_rows).map_err(|_| {
                        Error::internal(format!("Live batch rows {live_rows} exceed u32 limit"))
                    })?)?;
                let merged = patch_cursor
                    .materialize_legacy_v1_batch(
                        dataset,
                        frag_id,
                        &addresses,
                        deleted_in_group,
                        pool_size,
                    )
                    .await?;
                updater.update(merged).await?;
                continue;
            }

            let mut row_pos = 0usize;
            while row_pos < live_rows {
                let (chunk, next_pos) = patch_cursor
                    .materialize_next_v2_chunk(
                        dataset,
                        frag_id,
                        &addresses,
                        row_pos,
                        output_batch_budget,
                        cached_blank_row_bytes,
                    )
                    .await?;
                let chunk_bytes = chunk.get_array_memory_size();
                fragment_bytes_written = fragment_bytes_written.saturating_add(chunk_bytes);
                if cached_blank_row_bytes.is_none() {
                    cached_blank_row_bytes = Some(updater.estimate_blank_row_bytes(&chunk)?);
                }
                updater
                    .write_batch_chunk_bounded(chunk, output_batch_budget)
                    .await?;
                maybe_trim_allocator_after_wide_chunk(chunk_bytes, output_batch_budget);
                row_pos = next_pos;
            }
            updater.finish_batch_chunks(output_batch_budget).await?;
        }

        updater.finish().await
    }
    .await;

    match result {
        Ok(updated_fragment) => {
            release_new_fragment_data_files_page_cache(
                dataset,
                fragment,
                &updated_fragment,
                fragment_bytes_written,
            )
            .await;
            Ok(updated_fragment)
        }
        Err(err) => {
            updater.cleanup_unfinished_writer().await;
            Err(err)
        }
    }
}

fn encode_key_column(column: &ArrayRef) -> Result<ArrayRef> {
    let converter = RowConverter::new(vec![SortField::new(column.data_type().clone())])?;
    let rows = converter.convert_columns(std::slice::from_ref(column))?;
    let total_bytes: usize = rows.iter().map(|row| row.as_ref().len()).sum();
    let mut builder = LargeBinaryBuilder::with_capacity(column.len(), total_bytes);
    for row in rows.iter() {
        builder.append_value(row.as_ref());
    }
    Ok(Arc::new(builder.finish()))
}

/// Lazily slices each incoming RHS batch one piece at a time (never allocating a `Vec` of all
/// slices simultaneously) and splits it into narrow encoded keys + wide payload spill buffers.
#[allow(clippy::too_many_arguments)]
async fn materialize_split_rhs_stream(
    mut right_stream: SendableRecordBatchStream,
    right_key_index: usize,
    payload_indices: &[usize],
    key_row_name: String,
    rhs_row_id_name: String,
    runtime: Arc<RuntimeEnv>,
    input_batch_cap: usize,
    materialization_memory_limit: usize,
) -> Result<SplitRhsResult> {
    let right_schema = right_stream.schema();
    let narrow_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new(key_row_name, DataType::LargeBinary, false),
        ArrowField::new(rhs_row_id_name.clone(), DataType::UInt64, false),
    ]));
    let mut payload_fields: Vec<FieldRef> = payload_indices
        .iter()
        .map(|&idx| right_schema.fields()[idx].clone())
        .collect();
    payload_fields.push(Arc::new(ArrowField::new(
        rhs_row_id_name,
        DataType::UInt64,
        false,
    )));
    let payload_schema = Arc::new(ArrowSchema::new_with_metadata(
        payload_fields,
        right_schema.metadata().clone(),
    ));

    let spill_roll_bytes = materialization_memory_limit.clamp(16 * 1024 * 1024, 32 * 1024 * 1024);

    macro_rules! append_spill_buf {
        ($batch:expr, $is_spilled:expr, $spill_manager:expr, $spill_file:expr, $spill_files:expr, $spill_chunk_bytes:expr, $buffered_batches:expr, $buffered_memory:expr, $limit:expr, $desc:expr) => {{
            let batch = $batch;
            if batch.num_rows() > 0 {
                let batch_bytes = batch.get_array_memory_size();
                if $is_spilled {
                    $spill_file.append_batch(&batch)?;
                    $spill_chunk_bytes = $spill_chunk_bytes.saturating_add(batch_bytes);
                } else {
                    $buffered_memory.record_batch(&batch);
                    $buffered_batches.push(batch);
                    if $buffered_memory.total() > $limit {
                        for buffered in $buffered_batches.drain(..) {
                            let b_bytes = buffered.get_array_memory_size();
                            $spill_file.append_batch(&buffered)?;
                            $spill_chunk_bytes = $spill_chunk_bytes.saturating_add(b_bytes);
                        }
                        $is_spilled = true;
                    }
                }
                if $is_spilled && $spill_chunk_bytes >= spill_roll_bytes {
                    if let Some(finished) = $spill_file.finish()? {
                        release_spill_file_page_cache_async(finished.clone()).await;
                        $spill_files.push_back(finished);
                    }
                    $spill_file = $spill_manager.create_in_progress_file($desc)?;
                    $spill_chunk_bytes = 0;
                }
            }
        }};
    }

    let narrow_metrics = ExecutionPlanMetricsSet::new();
    let narrow_spill_metrics = SpillMetrics::new(&narrow_metrics, 0);
    let narrow_spill_manager =
        SpillManager::new(runtime.clone(), narrow_spill_metrics, narrow_schema.clone())
            .with_batch_read_buffer_capacity(1);
    let mut narrow_spill_file =
        narrow_spill_manager.create_in_progress_file("materializing merge RHS narrow keys")?;
    let mut narrow_spill_files = VecDeque::new();
    let mut narrow_spill_chunk_bytes = 0usize;
    let mut narrow_buffered_batches = Vec::new();
    let mut narrow_buffered_memory = MemoryAccumulator::default();
    let mut narrow_is_spilled = false;

    let payload_metrics = ExecutionPlanMetricsSet::new();
    let payload_spill_metrics = SpillMetrics::new(&payload_metrics, 0);
    let payload_spill_manager =
        SpillManager::new(runtime, payload_spill_metrics, payload_schema.clone())
            .with_batch_read_buffer_capacity(1);
    let mut payload_spill_file =
        payload_spill_manager.create_in_progress_file("materializing merge RHS payloads")?;
    let mut payload_spill_files = VecDeque::new();
    let mut payload_spill_chunk_bytes = 0usize;
    let mut payload_buffered_batches = Vec::new();
    let mut payload_buffered_memory = MemoryAccumulator::default();
    let mut payload_is_spilled = false;

    let mut next_row_id = 0u64;
    let mut max_payload_row_bytes = 1usize;

    while let Some(batch) = right_stream.next().await {
        let batch = batch?;
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            continue;
        }
        let batch_needs_split = batch.get_array_memory_size() > input_batch_cap && num_rows > 1;
        let mut offset = 0usize;
        while offset < num_rows {
            let mut end = offset;
            let mut chunk_bytes = 0usize;
            while end < num_rows {
                let row_payload_bytes = batch_row_bytes(&batch, payload_indices, end);
                max_payload_row_bytes = max_payload_row_bytes.max(row_payload_bytes);
                let row_total_bytes = row_payload_bytes
                    .saturating_add(array_range_bytes(
                        batch.column(right_key_index).as_ref(),
                        end,
                        1,
                    ))
                    .saturating_add(std::mem::size_of::<u64>());
                if end > offset && chunk_bytes.saturating_add(row_total_bytes) > input_batch_cap {
                    break;
                }
                chunk_bytes = chunk_bytes.saturating_add(row_total_bytes);
                end += 1;
            }
            let len = end - offset;
            let end_row_id = next_row_id
                .checked_add(u64::try_from(len).map_err(|_| {
                    Error::invalid_input(format!("RHS merge chunk row count {len} exceeds u64"))
                })?)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "RHS merge row identifier overflowed UInt64 at {next_row_id} rows"
                    ))
                })?;
            let row_ids: ArrayRef = Arc::new(UInt64Array::from(
                (next_row_id..end_row_id).collect::<Vec<_>>(),
            ));

            let key_slice = batch.column(right_key_index).slice(offset, len);
            let encoded_keys = encode_key_column(&key_slice)?;
            let narrow_batch =
                RecordBatch::try_new(narrow_schema.clone(), vec![encoded_keys, row_ids.clone()])?;
            append_spill_buf!(
                narrow_batch,
                narrow_is_spilled,
                narrow_spill_manager,
                narrow_spill_file,
                narrow_spill_files,
                narrow_spill_chunk_bytes,
                narrow_buffered_batches,
                narrow_buffered_memory,
                materialization_memory_limit,
                "materializing merge RHS narrow keys"
            );

            let projected_payload = batch.project(payload_indices)?.slice(offset, len);
            let compact_payload = if batch_needs_split || len < num_rows {
                deep_copy_batch_sliced(&projected_payload)?
            } else {
                projected_payload
            };
            let mut payload_cols = compact_payload.columns().to_vec();
            payload_cols.push(row_ids);
            let payload_batch = RecordBatch::try_new(payload_schema.clone(), payload_cols)?;
            append_spill_buf!(
                payload_batch,
                payload_is_spilled,
                payload_spill_manager,
                payload_spill_file,
                payload_spill_files,
                payload_spill_chunk_bytes,
                payload_buffered_batches,
                payload_buffered_memory,
                materialization_memory_limit,
                "materializing merge RHS payloads"
            );

            next_row_id = end_row_id;
            offset = end;
        }
    }

    let narrow_storage = if narrow_is_spilled {
        if let Some(file) = narrow_spill_file.finish()? {
            release_spill_file_page_cache_async(file.clone()).await;
            narrow_spill_files.push_back(file);
        }
        if narrow_spill_files.is_empty() {
            LocalStreamStorage::Memory(Arc::new([]))
        } else {
            LocalStreamStorage::Spill {
                manager: narrow_spill_manager,
                files: narrow_spill_files,
            }
        }
    } else {
        LocalStreamStorage::Memory(narrow_buffered_batches.into())
    };
    let payload_storage = if payload_is_spilled {
        if let Some(file) = payload_spill_file.finish()? {
            release_spill_file_page_cache_async(file.clone()).await;
            payload_spill_files.push_back(file);
        }
        if payload_spill_files.is_empty() {
            LocalStreamStorage::Memory(Arc::new([]))
        } else {
            LocalStreamStorage::Spill {
                manager: payload_spill_manager,
                files: payload_spill_files,
            }
        }
    } else {
        LocalStreamStorage::Memory(payload_buffered_batches.into())
    };
    Ok(SplitRhsResult {
        narrow_keys: LocalMaterializedStream {
            schema: narrow_schema,
            storage: narrow_storage,
        },
        payloads: LocalMaterializedStream {
            schema: payload_schema,
            storage: payload_storage,
        },
        max_payload_row_bytes,
        narrow_metrics,
        payload_metrics,
    })
}

struct UniqueKeyState {
    input: SendableRecordBatchStream,
    key_index: usize,
    row_id_index: usize,
    right_on: String,
    key_type: DataType,
    previous_key: Option<Vec<u8>>,
}

fn validate_unique_sorted_keys(
    input: SendableRecordBatchStream,
    key_row_name: &str,
    rhs_row_id_name: &str,
    right_on: String,
    key_type: DataType,
) -> Result<SendableRecordBatchStream> {
    let schema = input.schema();
    let key_index = schema.index_of(key_row_name)?;
    let row_id_index = schema.index_of(rhs_row_id_name)?;
    let state = UniqueKeyState {
        input,
        key_index,
        row_id_index,
        right_on,
        key_type,
        previous_key: None,
    };
    let output = stream::try_unfold(state, |mut state| async move {
        let Some(batch) = state.input.next().await else {
            return Ok(None);
        };
        let batch = batch?;
        if batch.num_rows() == 0 {
            return Ok(Some((batch, state)));
        }
        let keys = batch
            .column(state.key_index)
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .ok_or_else(|| {
                DataFusionError::Internal("Encoded merge key column is not LargeBinary".to_string())
            })?;
        let row_ids = batch
            .column(state.row_id_index)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                DataFusionError::Internal("Merge RHS row ID column is not UInt64".to_string())
            })?;

        for row_idx in 0..keys.len() {
            let key_bytes = keys.value(row_idx);
            if state.previous_key.as_deref() == Some(key_bytes) {
                let rhs_row_id = row_ids.value(row_idx);
                let formatted = format_encoded_key(key_bytes, &state.key_type);
                return Err(DataFusionError::External(Box::new(Error::invalid_input(
                    format!(
                        "Duplicate right-side join key in column '{}': {formatted} \
                         (row {rhs_row_id}). Right-side join keys must be unique.",
                        state.right_on
                    ),
                ))));
            }
            match state.previous_key.as_mut() {
                Some(prev) => {
                    prev.clear();
                    prev.extend_from_slice(key_bytes);
                }
                None => state.previous_key = Some(key_bytes.to_vec()),
            }
        }
        Ok(Some((batch, state)))
    });
    Ok(Box::pin(RecordBatchStreamAdapter::new(schema, output)))
}

fn format_encoded_key(encoded: &[u8], key_type: &DataType) -> String {
    let decoded = (|| -> Result<String> {
        let converter = RowConverter::new(vec![SortField::new(key_type.clone())])?;
        let parser = converter.parser();
        let arrays = converter.convert_rows([parser.parse(encoded)])?;
        let options = FormatOptions::default().with_null("NULL");
        let formatter = ArrayFormatter::try_new(arrays[0].as_ref(), &options)?;
        Ok(formatter.value(0).to_string())
    })();
    decoded.unwrap_or_else(|_| format!("{encoded:02x?}"))
}

async fn scan_left_keys(
    target: &MergeTarget<'_>,
    left_on: &str,
    left_key_blob_as_binary: bool,
    key_row_name: &str,
    execution_batch_size: usize,
    input_batch_cap: usize,
    execution_options: &LanceExecutionOptions,
) -> Result<SendableRecordBatchStream> {
    let mut scanner = match target {
        MergeTarget::Dataset(dataset) => dataset.scan(),
        MergeTarget::Fragment(fragment) => fragment.scan(),
    };
    if left_on == ROW_ADDR {
        scanner.project(&[] as &[&str])?.with_row_address();
    } else if left_on == ROW_ID {
        scanner
            .project(&[] as &[&str])?
            .with_row_id()
            .with_row_address();
    } else {
        scanner.project(&[left_on])?.with_row_address();
        if left_key_blob_as_binary {
            scanner.blob_handling(BlobHandling::AllBinary);
        }
    }
    scanner
        .batch_size(execution_batch_size)
        .batch_size_bytes(u64::try_from(input_batch_cap).unwrap_or(u64::MAX));
    let raw_stream = scanner.try_into_dfstream(execution_options.clone()).await?;
    let raw_schema = raw_stream.schema();
    let left_key_idx = raw_schema.index_of(left_on)?;
    let left_addr_idx = raw_schema.index_of(ROW_ADDR)?;
    let encoded_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new(key_row_name, DataType::LargeBinary, false),
        raw_schema.fields()[left_addr_idx].as_ref().clone(),
    ]));
    let output_schema = encoded_schema.clone();
    let encoded_stream = raw_stream.map(move |batch_res| {
        let batch = batch_res?;
        let encoded_key = encode_key_column(batch.column(left_key_idx))
            .map_err(|err| DataFusionError::External(Box::new(err)))?;
        let addrs = batch.column(left_addr_idx).clone();
        Ok(RecordBatch::try_new(
            output_schema.clone(),
            vec![encoded_key, addrs],
        )?)
    });
    Ok(Box::pin(RecordBatchStreamAdapter::new(
        encoded_schema,
        encoded_stream,
    )))
}

struct SortedMergePatchCursor {
    input: SendableRecordBatchStream,
    payload_schema: SchemaRef,
    current_batch: Option<RecordBatch>,
    current_position: usize,
    current_batch_id: u64,
    last_patch_address: Option<u64>,
    last_original_address: Option<u64>,
}

impl SortedMergePatchCursor {
    async fn try_new(input: SendableRecordBatchStream, payload_schema: SchemaRef) -> Result<Self> {
        let input_schema = input.schema();
        let address_index = input_schema.index_of(ROW_ADDR)?;
        if address_index != 0 {
            return Err(Error::internal(format!(
                "Sorted merge patch address column must be at position 0, got {address_index}"
            )));
        }
        let mut cursor = Self {
            input,
            payload_schema,
            current_batch: None,
            current_position: 0,
            current_batch_id: 0,
            last_patch_address: None,
            last_original_address: None,
        };
        cursor.load_next_batch().await?;
        Ok(cursor)
    }

    fn payload_schema(&self) -> &SchemaRef {
        &self.payload_schema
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
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| {
                    Error::internal(format!(
                        "Sorted merge patch column '{ROW_ADDR}' must be a UInt64 array"
                    ))
                })?;
            for row_index in 0..addresses.len() {
                if addresses.is_null(row_index) {
                    return Err(Error::internal(format!(
                        "Sorted merge patch address is null at row {row_index}"
                    )));
                }
                let value = addresses.value(row_index);
                if let Some(previous) = self.last_patch_address {
                    if value == previous {
                        return Err(Error::internal(format!(
                            "Sorted merge patch stream contains duplicate address {}",
                            RowAddress::from(value)
                        )));
                    }
                    if value < previous {
                        return Err(Error::internal(format!(
                            "Sorted merge patch addresses are out of order: {value} follows {previous}"
                        )));
                    }
                }
                self.last_patch_address = Some(value);
            }
            self.current_batch_id = self.current_batch_id.checked_add(1).ok_or_else(|| {
                Error::internal("Sorted merge patch batch identifier overflowed".to_string())
            })?;
            self.current_batch = Some(batch);
            self.current_position = 0;
            return Ok(());
        }
    }

    async fn match_next_row(
        &mut self,
        expected_fragment_id: u32,
        original_value: u64,
        source_batches: &mut Vec<RecordBatch>,
        local_patch_source: &mut Option<(u64, usize)>,
        source_batch_bytes: &mut usize,
    ) -> Result<Option<(usize, usize)>> {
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

        let Some(patch_batch) = self.current_batch.as_ref() else {
            return Ok(None);
        };
        let patch_addresses = patch_batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                Error::internal(format!(
                    "Sorted merge patch column '{ROW_ADDR}' must be a UInt64 array"
                ))
            })?;
        let patch_value = patch_addresses.value(self.current_position);
        if patch_value < original_value {
            return Err(Error::internal(format!(
                "Sorted merge patch address {} precedes current live row {}",
                RowAddress::from(patch_value),
                original_address
            )));
        }
        if patch_value > original_value {
            return Ok(None);
        }

        let source_index = match *local_patch_source {
            Some((batch_id, source_index)) if batch_id == self.current_batch_id => source_index,
            _ => {
                let payload_indices = (1..patch_batch.num_columns()).collect::<Vec<_>>();
                let payload = patch_batch.project(&payload_indices)?;
                *source_batch_bytes =
                    source_batch_bytes.saturating_add(payload.get_array_memory_size());
                source_batches.push(payload);
                let source_index = source_batches.len() - 1;
                *local_patch_source = Some((self.current_batch_id, source_index));
                source_index
            }
        };
        let patch_pos = self.current_position;
        self.current_position += 1;
        if self.current_position == patch_batch.num_rows() {
            self.load_next_batch().await?;
            *local_patch_source = None;
        }
        Ok(Some((source_index, patch_pos)))
    }

    async fn materialize_next_v2_chunk(
        &mut self,
        dataset: &Dataset,
        expected_fragment_id: u32,
        addresses: &UInt64Array,
        start_pos: usize,
        max_chunk_bytes: usize,
        cached_blank_row_bytes: Option<usize>,
    ) -> Result<(RecordBatch, usize)> {
        let null_row_bytes = schema_null_output_row_bytes(self.payload_schema.as_ref());
        let mut source_batches: Vec<RecordBatch> = Vec::new();
        let mut indices: Vec<Option<(usize, usize)>> = Vec::new();
        let mut local_patch_source: Option<(u64, usize)> = None;
        let mut source_batch_bytes = 0usize;
        let mut chunk_live_bytes = 0usize;
        let mut chunk_inter_deleted = 0usize;
        let mut prev_offset: Option<u32> = None;
        let mut pos = start_pos;

        while pos < addresses.len() {
            if addresses.is_null(pos) {
                return Err(Error::internal(format!(
                    "Updater address is null at row {pos}"
                )));
            }
            let original_value = addresses.value(pos);
            let cur_offset = RowAddress::from(original_value).row_offset();
            let gap = prev_offset
                .map(|prev| cur_offset.saturating_sub(prev.saturating_add(1)) as usize)
                .unwrap_or(0);

            if pos > start_pos {
                if gap > 0 && cached_blank_row_bytes.is_none() {
                    break;
                }
                let next_row_bytes = self
                    .peek_matched_row_bytes(original_value)
                    .max(null_row_bytes);
                let next_source_bytes =
                    self.peek_new_source_bytes(original_value, local_patch_source);
                let est_blank_bytes = cached_blank_row_bytes.unwrap_or(0);
                let next_inter_deleted = chunk_inter_deleted.saturating_add(gap);
                let next_total_output = chunk_live_bytes
                    .saturating_add(next_row_bytes)
                    .saturating_add(next_inter_deleted.saturating_mul(est_blank_bytes));
                let next_total_source = source_batch_bytes.saturating_add(next_source_bytes);
                if next_total_output > max_chunk_bytes
                    || (next_source_bytes > 0 && next_total_source > max_chunk_bytes)
                {
                    break;
                }
            }

            let matched = self
                .match_next_row(
                    expected_fragment_id,
                    original_value,
                    &mut source_batches,
                    &mut local_patch_source,
                    &mut source_batch_bytes,
                )
                .await?;
            let row_bytes = match matched {
                Some((src_idx, src_row)) => {
                    full_batch_row_bytes(&source_batches[src_idx], src_row).max(null_row_bytes)
                }
                None => null_row_bytes,
            };
            indices.push(matched);
            chunk_live_bytes = chunk_live_bytes.saturating_add(row_bytes);
            chunk_inter_deleted = chunk_inter_deleted.saturating_add(gap);
            prev_offset = Some(cur_offset);
            pos += 1;
        }

        let batch = interleave_payload_with_nulls(
            dataset,
            &self.payload_schema,
            &source_batches,
            &indices,
        )?;
        Ok((batch, pos))
    }

    fn peek_matched_row_bytes(&self, original_value: u64) -> usize {
        let Some(patch_batch) = self.current_batch.as_ref() else {
            return 0;
        };
        let Some(patch_addresses) = patch_batch.column(0).as_any().downcast_ref::<UInt64Array>()
        else {
            return 0;
        };
        if patch_addresses.value(self.current_position) != original_value {
            return 0;
        }
        (1..patch_batch.num_columns()).fold(0usize, |acc, col_idx| {
            acc.saturating_add(array_range_bytes(
                patch_batch.column(col_idx).as_ref(),
                self.current_position,
                1,
            ))
        })
    }

    fn peek_new_source_bytes(
        &self,
        original_value: u64,
        local_patch_source: Option<(u64, usize)>,
    ) -> usize {
        let Some(patch_batch) = self.current_batch.as_ref() else {
            return 0;
        };
        let Some(patch_addresses) = patch_batch.column(0).as_any().downcast_ref::<UInt64Array>()
        else {
            return 0;
        };
        if patch_addresses.value(self.current_position) != original_value {
            return 0;
        }
        match local_patch_source {
            Some((batch_id, _)) if batch_id == self.current_batch_id => 0,
            _ => patch_batch.get_array_memory_size(),
        }
    }

    async fn materialize_legacy_v1_batch(
        &mut self,
        dataset: &Dataset,
        expected_fragment_id: u32,
        addresses: &UInt64Array,
        deleted_in_group: u32,
        pool_size: usize,
    ) -> Result<RecordBatch> {
        let null_row_bytes = schema_null_output_row_bytes(self.payload_schema.as_ref());
        let mut source_batches: Vec<RecordBatch> = Vec::new();
        let mut indices: Vec<Option<(usize, usize)>> = Vec::with_capacity(addresses.len());
        let mut local_patch_source: Option<(u64, usize)> = None;
        let mut source_batch_bytes = 0usize;

        let num_cols = self.payload_schema.fields().len();
        let mut sum_live_bytes = 0usize;
        let mut row0_bytes = 0usize;
        let mut sum_32bit_col_bytes = vec![0u64; num_cols];
        let mut row0_32bit_col_bytes = vec![0u64; num_cols];

        for row_idx in 0..addresses.len() {
            if addresses.is_null(row_idx) {
                return Err(Error::internal(format!(
                    "Updater address is null at row {row_idx}"
                )));
            }
            let original_value = addresses.value(row_idx);
            // Enforce both running source-batch retention and restored-output budgets BEFORE
            // retaining another matched patch batch so an oversized Legacy V1 row group fails
            // fast with `NotSupported` instead of exhausting memory.
            let next_row_bytes = self
                .peek_matched_row_bytes(original_value)
                .max(null_row_bytes);
            let next_source_bytes = self.peek_new_source_bytes(original_value, local_patch_source);
            let projected_source_bytes = source_batch_bytes.saturating_add(next_source_bytes);
            if next_source_bytes > 0 && projected_source_bytes > pool_size {
                return Err(Error::not_supported(format!(
                    "Legacy V1 merge row group requires retaining {projected_source_bytes} bytes \
                     of matched source batches, exceeding the merge memory budget of {pool_size} \
                     bytes. Upgrade to Lance V2 format or increase LANCE_MEM_POOL_SIZE."
                )));
            }
            let projected_live_bytes = sum_live_bytes.saturating_add(next_row_bytes);
            let projected_row0_bytes = if row_idx == 0 {
                next_row_bytes
            } else {
                row0_bytes
            };
            let projected_restored = projected_live_bytes
                .saturating_add((deleted_in_group as usize).saturating_mul(projected_row0_bytes));
            if projected_restored > pool_size {
                return Err(Error::not_supported(format!(
                    "Legacy V1 merge row group requires {projected_restored} bytes after restoring \
                     {deleted_in_group} deleted rows, exceeding the merge memory budget of \
                     {pool_size} bytes. Upgrade to Lance V2 format or increase LANCE_MEM_POOL_SIZE."
                )));
            }

            let matched = self
                .match_next_row(
                    expected_fragment_id,
                    original_value,
                    &mut source_batches,
                    &mut local_patch_source,
                    &mut source_batch_bytes,
                )
                .await?;
            let mut row_bytes = 0usize;
            if let Some((src_idx, src_row)) = matched {
                let src = &source_batches[src_idx];
                for (col_idx, col) in src.columns().iter().enumerate() {
                    let b = array_range_bytes(col.as_ref(), src_row, 1);
                    row_bytes = row_bytes.saturating_add(b);
                    let off_bytes = col_32bit_offset_row_bytes(col.as_ref(), src_row);
                    sum_32bit_col_bytes[col_idx] =
                        sum_32bit_col_bytes[col_idx].saturating_add(off_bytes);
                    if row_idx == 0 {
                        row0_32bit_col_bytes[col_idx] = off_bytes;
                    }
                }
            }
            row_bytes = row_bytes.max(null_row_bytes);
            if row_idx == 0 {
                row0_bytes = row_bytes;
            }
            sum_live_bytes = sum_live_bytes.saturating_add(row_bytes);
            check_legacy_v1_restored_budget(
                sum_live_bytes,
                row0_bytes,
                &sum_32bit_col_bytes,
                &row0_32bit_col_bytes,
                deleted_in_group,
                pool_size,
                self.payload_schema.as_ref(),
            )?;
            indices.push(matched);
        }

        check_legacy_v1_restored_budget(
            sum_live_bytes,
            row0_bytes,
            &sum_32bit_col_bytes,
            &row0_32bit_col_bytes,
            deleted_in_group,
            pool_size,
            self.payload_schema.as_ref(),
        )?;

        interleave_payload_with_nulls(dataset, &self.payload_schema, &source_batches, &indices)
    }

    fn ensure_exhausted(&self) -> Result<()> {
        if let Some(batch) = self.current_batch.as_ref() {
            let addresses = batch
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| {
                    Error::internal(format!(
                        "Sorted merge patch column '{ROW_ADDR}' must be a UInt64 array"
                    ))
                })?;
            let address = RowAddress::from(addresses.value(self.current_position));
            return Err(Error::internal(format!(
                "Sorted merge patch stream still contains address {address} after all updaters were exhausted"
            )));
        }
        Ok(())
    }
}

/// Interleaves per-column arrays from `source_batches` plus a 1-row `new_null_array` for
/// unmatched rows (`None`), then validates with `RecordBatch::try_new(payload_schema, columns)`
/// and `HashJoiner::check_lance_support_null` — matching `HashJoiner::collect` so non-nullable
/// columns succeed when all rows match and fail cleanly on any unmatched row.
fn interleave_payload_with_nulls(
    dataset: &Dataset,
    payload_schema: &SchemaRef,
    source_batches: &[RecordBatch],
    indices: &[Option<(usize, usize)>],
) -> Result<RecordBatch> {
    let null_source_idx = source_batches.len();
    let resolved_indices: Vec<(usize, usize)> = indices
        .iter()
        .map(|entry| entry.unwrap_or((null_source_idx, 0)))
        .collect();

    let mut columns = Vec::with_capacity(payload_schema.fields().len());
    for (col_idx, field) in payload_schema.fields().iter().enumerate() {
        let mut owned_arrays: Vec<ArrayRef> = Vec::with_capacity(source_batches.len() + 1);
        for batch in source_batches {
            owned_arrays.push(batch.column(col_idx).clone());
        }
        owned_arrays.push(new_null_array(field.data_type(), 1));
        let array_refs: Vec<&dyn Array> = owned_arrays.iter().map(Arc::as_ref).collect();
        let interleaved = interleave(&array_refs, &resolved_indices)
            .map_err(|err| Error::invalid_input(format!("MergeJoin: {err}")))?;
        HashJoiner::check_lance_support_null(field.name(), &interleaved, dataset)?;
        columns.push(interleaved);
    }

    Ok(RecordBatch::try_new(payload_schema.clone(), columns)?)
}

fn check_legacy_v1_hash_budget(
    batches: &[RecordBatch],
    indices: &[(usize, usize)],
    deleted_in_group: u32,
    pool_size: usize,
    out_schema: &ArrowSchema,
) -> Result<()> {
    let null_index = batches.len();
    let null_row_bytes = schema_null_output_row_bytes(out_schema);
    let num_cols = out_schema.fields().len();
    let mut sum_live_bytes = 0usize;
    let mut row0_bytes = 0usize;
    let mut sum_32bit_col_bytes = vec![0u64; num_cols];
    let mut row0_32bit_col_bytes = vec![0u64; num_cols];

    for (idx_pos, &(batch_i, row_i)) in indices.iter().enumerate() {
        let mut row_bytes = 0usize;
        if batch_i < null_index {
            let batch = &batches[batch_i];
            for (col_idx, col) in batch.columns().iter().enumerate() {
                let b = array_range_bytes(col.as_ref(), row_i, 1);
                row_bytes = row_bytes.saturating_add(b);
                let off_bytes = col_32bit_offset_row_bytes(col.as_ref(), row_i);
                sum_32bit_col_bytes[col_idx] =
                    sum_32bit_col_bytes[col_idx].saturating_add(off_bytes);
                if idx_pos == 0 {
                    row0_32bit_col_bytes[col_idx] = off_bytes;
                }
            }
        }
        row_bytes = row_bytes.max(null_row_bytes);
        if idx_pos == 0 {
            row0_bytes = row_bytes;
        }
        sum_live_bytes = sum_live_bytes.saturating_add(row_bytes);
    }

    check_legacy_v1_restored_budget(
        sum_live_bytes,
        row0_bytes,
        &sum_32bit_col_bytes,
        &row0_32bit_col_bytes,
        deleted_in_group,
        pool_size,
        out_schema,
    )
}

fn check_legacy_v1_restored_budget(
    sum_live_bytes: usize,
    row0_bytes: usize,
    sum_32bit_col_bytes: &[u64],
    row0_32bit_col_bytes: &[u64],
    deleted_in_group: u32,
    pool_size: usize,
    schema: &ArrowSchema,
) -> Result<()> {
    let total_restored =
        sum_live_bytes.saturating_add((deleted_in_group as usize).saturating_mul(row0_bytes));
    if total_restored > pool_size {
        return Err(Error::not_supported(format!(
            "Legacy V1 merge row group requires {total_restored} bytes after restoring \
             {deleted_in_group} deleted rows, exceeding the merge memory budget of {pool_size} \
             bytes. Upgrade to Lance V2 format or increase LANCE_MEM_POOL_SIZE."
        )));
    }
    for (col_idx, field) in schema.fields().iter().enumerate() {
        let total_col = sum_32bit_col_bytes[col_idx].saturating_add(
            (deleted_in_group as u64).saturating_mul(row0_32bit_col_bytes[col_idx]),
        );
        if total_col > i32::MAX as u64 {
            return Err(Error::not_supported(format!(
                "Legacy V1 merge row group column '{}' requires {total_col} bytes after restoring \
                 {deleted_in_group} deleted rows, exceeding the 32-bit Arrow offset limit ({}). \
                 Upgrade to Lance V2 format.",
                field.name(),
                i32::MAX
            )));
        }
    }
    Ok(())
}

fn schema_null_output_row_bytes(schema: &ArrowSchema) -> usize {
    schema.fields().iter().fold(0usize, |acc, field| {
        acc.saturating_add(null_output_row_bytes(field.data_type()))
    })
}

/// Physical byte allocation incurred by Arrow `interleave` for a single NULL output row
/// of `data_type`. Fixed-size composite types such as `FixedSizeList<Float32>` and
/// `FixedSizeBinary` allocate full child/value slots even for NULL rows.
fn null_output_row_bytes(data_type: &DataType) -> usize {
    match data_type {
        DataType::Null => 0,
        DataType::Boolean => 1,
        dt if dt.primitive_width().is_some() => dt.primitive_width().unwrap_or(1),
        DataType::FixedSizeBinary(width) => ((*width).max(0) as usize).max(1),
        DataType::FixedSizeList(field, size) => ((*size).max(0) as usize)
            .saturating_mul(null_output_row_bytes(field.data_type()))
            .saturating_add(1),
        DataType::Struct(fields) => fields.iter().fold(1usize, |acc, field| {
            acc.saturating_add(null_output_row_bytes(field.data_type()))
        }),
        DataType::Utf8 | DataType::Binary | DataType::List(_) => std::mem::size_of::<i32>(),
        DataType::LargeUtf8 | DataType::LargeBinary | DataType::LargeList(_) => {
            std::mem::size_of::<i64>()
        }
        DataType::Utf8View | DataType::BinaryView => 16,
        DataType::ListView(_) | DataType::Map(_, _) => std::mem::size_of::<i32>() * 2,
        DataType::LargeListView(_) => std::mem::size_of::<i64>() * 2,
        DataType::Dictionary(key_type, _) => key_type.primitive_width().unwrap_or(4),
        DataType::RunEndEncoded(run_ends, values) => run_ends
            .data_type()
            .primitive_width()
            .unwrap_or(4)
            .saturating_add(null_output_row_bytes(values.data_type())),
        DataType::Union(fields, _) => fields
            .iter()
            .map(|(_, field)| null_output_row_bytes(field.data_type()))
            .max()
            .unwrap_or(0)
            .saturating_add(1),
        _ => 16,
    }
}

fn hash_entry_bytes(
    batches: &[RecordBatch],
    batch_i: usize,
    row_i: usize,
    null_row_bytes: usize,
) -> usize {
    if batch_i >= batches.len() {
        return null_row_bytes;
    }
    full_batch_row_bytes(&batches[batch_i], row_i).max(null_row_bytes)
}

fn full_batch_row_bytes(batch: &RecordBatch, row: usize) -> usize {
    batch.columns().iter().fold(0usize, |acc, col| {
        acc.saturating_add(array_range_bytes(col.as_ref(), row, 1))
    })
}

fn batch_row_bytes(batch: &RecordBatch, indices: &[usize], row: usize) -> usize {
    indices.iter().fold(0usize, |acc, &col_idx| {
        acc.saturating_add(array_range_bytes(batch.column(col_idx).as_ref(), row, 1))
    })
}

/// Returns the byte/child-element contribution of `row` to any 32-bit offset buffer of `array`.
fn col_32bit_offset_row_bytes(array: &dyn Array, row: usize) -> u64 {
    if row >= array.len() {
        return 0;
    }
    match array.data_type() {
        DataType::Utf8 => {
            let offsets = array.as_string::<i32>().value_offsets();
            (offsets[row + 1] - offsets[row]).max(0) as u64
        }
        DataType::Binary => {
            let offsets = array.as_binary::<i32>().value_offsets();
            (offsets[row + 1] - offsets[row]).max(0) as u64
        }
        DataType::List(_) => {
            let offsets = array.as_list::<i32>().value_offsets();
            (offsets[row + 1] - offsets[row]).max(0) as u64
        }
        DataType::Map(_, _) => {
            let offsets = array.as_map().value_offsets();
            (offsets[row + 1] - offsets[row]).max(0) as u64
        }
        _ => 0,
    }
}

fn array_range_bytes(array: &dyn Array, start: usize, len: usize) -> usize {
    if len == 0 || start >= array.len() {
        return 0;
    }
    let len = len.min(array.len() - start);
    let end = start + len;
    match array.data_type() {
        DataType::Null => 0,
        DataType::Boolean => len.div_ceil(8).max(1),
        dt if dt.primitive_width().is_some() => {
            len.saturating_mul(dt.primitive_width().unwrap_or(1))
        }
        DataType::FixedSizeBinary(width) => len.saturating_mul((*width).max(0) as usize).max(len),
        DataType::Utf8 => {
            let offsets = array.as_string::<i32>().value_offsets();
            let data_bytes = (offsets[end] - offsets[start]).max(0) as usize;
            data_bytes.saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
        }
        DataType::LargeUtf8 => {
            let offsets = array.as_string::<i64>().value_offsets();
            let data_bytes = (offsets[end] - offsets[start]).max(0) as usize;
            data_bytes.saturating_add(len.saturating_mul(std::mem::size_of::<i64>()))
        }
        DataType::Binary => {
            let offsets = array.as_binary::<i32>().value_offsets();
            let data_bytes = (offsets[end] - offsets[start]).max(0) as usize;
            data_bytes.saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
        }
        DataType::LargeBinary => {
            let offsets = array.as_binary::<i64>().value_offsets();
            let data_bytes = (offsets[end] - offsets[start]).max(0) as usize;
            data_bytes.saturating_add(len.saturating_mul(std::mem::size_of::<i64>()))
        }
        DataType::Utf8View => {
            let views = array.as_string_view();
            let mut total = len.saturating_mul(16);
            for idx in start..end {
                if views.is_valid(idx) {
                    let bytes = views.value(idx).len();
                    if bytes > 12 {
                        total = total.saturating_add(bytes);
                    }
                }
            }
            total
        }
        DataType::BinaryView => {
            let views = array.as_binary_view();
            let mut total = len.saturating_mul(16);
            for idx in start..end {
                if views.is_valid(idx) {
                    let bytes = views.value(idx).len();
                    if bytes > 12 {
                        total = total.saturating_add(bytes);
                    }
                }
            }
            total
        }
        DataType::FixedSizeList(_, size) => {
            let fsl = array.as_fixed_size_list();
            let stride = (*size).max(0) as usize;
            array_range_bytes(
                fsl.values().as_ref(),
                start.saturating_mul(stride),
                len.saturating_mul(stride),
            )
            .saturating_add(len.div_ceil(8))
        }
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            array_range_bytes(list.values().as_ref(), child_start, child_len)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            array_range_bytes(list.values().as_ref(), child_start, child_len)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i64>()))
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            array_range_bytes(map.entries(), child_start, child_len)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
        }
        DataType::Struct(_) => {
            let struct_array = array.as_struct();
            struct_array
                .columns()
                .iter()
                .fold(len.div_ceil(8), |acc, child| {
                    acc.saturating_add(array_range_bytes(child.as_ref(), start, len))
                })
        }
        DataType::Dictionary(key_type, _) => {
            len.saturating_mul(key_type.primitive_width().unwrap_or(4))
        }
        _ => array.slice(start, len).get_array_memory_size(),
    }
}

fn external_input_batch_cap(pool_size: usize) -> usize {
    MAX_INPUT_BATCH_BYTES
        .min(pool_size / POOL_SLICE_FRACTION)
        .max(1)
}

fn sort_by_column(
    input: Arc<dyn ExecutionPlan>,
    column_name: &str,
    input_batch_cap: usize,
) -> Result<Arc<dyn ExecutionPlan>> {
    let capped = Arc::new(HardCapBatchSizeExec::new(input, input_batch_cap));
    let column_index = capped.schema().index_of(column_name)?;
    let sort_expression = PhysicalSortExpr {
        expr: Arc::new(Column::new(column_name, column_index)),
        options: SortOptions {
            descending: false,
            nulls_first: true,
        },
    };
    Ok(Arc::new(SortExec::new([sort_expression].into(), capped)))
}

fn fragment_id(fragment: &FileFragment) -> Result<u32> {
    u32::try_from(fragment.metadata().id).map_err(|_| {
        Error::invalid_input(format!(
            "Fragment id {} does not fit RowAddress fragment id",
            fragment.metadata().id
        ))
    })
}

fn report_strategy_selection(
    callback: Option<&ExecutionStatsCallback>,
    strategy: &str,
    stats: RhsPreparationStats,
    options: &MergeJoinOptions,
) {
    if let Some(callback) = callback {
        let mut counts = ExecutionSummaryCounts::default();
        record_strategy_selection(
            &mut counts,
            strategy,
            stats,
            &options.execution_options,
            options.max_hash_bytes,
        );
        callback(&counts);
    }
}

fn record_strategy_selection(
    counts: &mut ExecutionSummaryCounts,
    strategy: &str,
    stats: RhsPreparationStats,
    execution_options: &LanceExecutionOptions,
    max_hash_bytes: usize,
) {
    counts
        .all_counts
        .insert(format!("merge_join_strategy_{strategy}"), 1);
    counts.all_counts.insert(
        "merge_join_rhs_rows_at_selection".to_string(),
        stats.rows_at_selection,
    );
    counts.all_counts.insert(
        "merge_join_rhs_estimated_bytes_at_selection".to_string(),
        stats.estimated_bytes_at_selection,
    );
    counts.all_counts.insert(
        "merge_join_resolved_pool_size".to_string(),
        usize::try_from(execution_options.mem_pool_size()).unwrap_or(usize::MAX),
    );
    counts
        .all_counts
        .insert("merge_join_max_hash_bytes".to_string(), max_hash_bytes);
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
        .entry(format!("merge_join_{stage}_{name}"))
        .or_default() += value;
}

/// Ensures `updater.cleanup_unfinished_writer()` runs on any error inside [`FileFragment::merge`].
pub(super) async fn merge_fragment_with_joiner(
    mut fragment: FileFragment,
    join_column: &str,
    joiner: &HashJoiner,
) -> Result<FileFragment> {
    let mut updater = fragment
        .updater(Some(&[join_column]), None, None, None)
        .await?;

    let result: Result<Fragment> = async {
        while let Some(batch) = updater.next().await? {
            let batch = joiner
                .collect(fragment.dataset(), batch[join_column].clone())
                .await?;
            updater.update(batch).await?;
        }
        updater.finish().await
    }
    .await;

    match result {
        Ok(updated) => {
            *fragment.metadata_mut() = updated;
            Ok(fragment)
        }
        Err(err) => {
            updater.cleanup_unfinished_writer().await;
            Err(err)
        }
    }
}

#[cfg(test)]
mod tests;
