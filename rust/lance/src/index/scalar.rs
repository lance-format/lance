// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Utilities for integrating scalar indices with datasets
//!

pub(crate) mod bitmap;
pub(crate) mod bloomfilter;
pub(crate) mod btree;
mod cursor_text;
pub(crate) mod fmindex;
pub(crate) mod inverted;
pub(crate) mod json;
pub(crate) mod label_list;
pub(crate) mod list_element;
pub(crate) mod merge;
pub(crate) mod minhash_lsh;
pub(crate) mod ngram;
pub(crate) mod segment_merge;
pub(crate) mod zonemap;

use super::field_dependencies::input_field_ids;
use super::frag_reuse::{ResolvedRemapping, SegmentRemappingPlan};
#[doc(hidden)]
pub use cursor_text::AdmittedFtsText;
pub use inverted::{
    load_segment_details, load_segment_params, load_segments, load_segments_with_index_name,
};

pub use crate::index::scalar_logical::{LogicalScalarIndex, load_named_scalar_segments};

use std::borrow::Cow;
use std::sync::{Arc, LazyLock};

use uuid::Uuid;

use crate::index::DatasetIndexExt;
use crate::index::create::CreateIndexBuilder;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::vector::details::is_vector_details_type;
use crate::session::index_caches::ProstAny;
use crate::{
    Dataset,
    dataset::{
        index::{IndexReadSchedulers, LanceIndexStoreExt, open_index_store},
        scanner::{ColumnOrdering, RowAddrTreeMap},
    },
};
use arrow_schema::DataType;
use datafusion::common::Column;
use datafusion::execution::memory_pool::{MemoryLimit, MemoryPool, PeakRecordingPool};
use datafusion::logical_expr::Expr;
use datafusion::physical_plan::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_functions::core::expr_ext::FieldAccessor;
use futures::TryStreamExt;
use itertools::Itertools;
use lance_core::cache::LanceCache;
use lance_core::datatypes::{Field, format_field_path};
use lance_core::memory::{cgroup_memory_limit_bytes, constrained_cgroup_limit_bytes};
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::utils::tracing::{IO_TYPE_OPEN_SCALAR, TRACE_IO_EVENTS};
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_datafusion::exec::{LanceExecutionOptions, resolve_scalar_pool_bytes};
use lance_datafusion::projection::{OutputColumn, ProjectionPlan};
use lance_index::metrics::{MetricsCollector, NoOpMetricsCollector};
use lance_index::pb::{
    BloomFilterIndexDetails, FmIndexDetails, MinHashLshIndexDetails, RTreeIndexDetails,
};
use lance_index::pbold::{
    BTreeIndexDetails, BitmapIndexDetails, InvertedIndexDetails, LabelListIndexDetails,
    NGramIndexDetails, ZoneMapIndexDetails,
};
use lance_index::progress::IndexBuildProgress;
use lance_index::registry::IndexPluginRegistry;
use lance_index::scalar::IndexStore;
use lance_index::scalar::bloomfilter::BLOOMFILTER_FILENAME;
use lance_index::scalar::btree::BTREE_LOOKUP_NAME;
use lance_index::scalar::inverted::builder::resolve_num_workers;
use lance_index::scalar::inverted::is_inverted_details_type;
use lance_index::scalar::inverted::{
    DocumentGranularity, FtsSearchMemory, InvertedIndex, InvertedIndexPlugin, METADATA_FILE,
    reserve_bytes,
};
use lance_index::scalar::label_list::{
    LABEL_LIST_NULLS_EXACT_METADATA_KEY, LABEL_LIST_NULLS_METADATA_KEY,
    LABEL_LIST_NULLS_MIN_VERSION, LABEL_LIST_ROW_ADDR_DOMAIN_VERSION,
};
use lance_index::scalar::minhash_lsh::is_minhash_details_type;
use lance_index::scalar::ngram::POSTINGS_FILENAME;
use lance_index::scalar::registry::{
    ScalarIndexCacheKey, ScalarIndexLoad, ScalarIndexPlugin, TrainingCriteria, TrainingOrdering,
    VALUE_COLUMN_NAME,
};
use lance_index::scalar::zonemap::{ZONEMAP_INDEX_FILENAME, ZoneMapIndexBuilderParams};
use lance_index::scalar::{BuiltinIndexType, CreatedIndex, InvertedIndexParams};
use lance_index::scalar::{
    ScalarIndex, ScalarIndexParams, bitmap::BITMAP_LOOKUP_NAME, inverted::INVERT_LIST_FILE,
    lance_format::LanceIndexStore,
};
use lance_index::{Index, IndexCriteria, IndexType};
use lance_io::scheduler::SchedulerConfig;
use lance_table::feature_flags::CoveringContract;
use lance_table::format::{Fragment, IndexMetadata};
use log::info;
use prost::Message;
use tracing::instrument;

// Log an update every TRAINING_UPDATE_FREQ million rows processed
const TRAINING_UPDATE_FREQ: usize = 1000000;

pub(crate) struct TrainingRequest {
    pub fragment_ids: Option<Vec<u32>>,
}

impl TrainingRequest {
    pub fn with_fragment_ids(
        _dataset: Arc<Dataset>,
        _column: String,
        fragment_ids: Vec<u32>,
    ) -> Self {
        Self {
            fragment_ids: Some(fragment_ids),
        }
    }

    async fn create_empty_stream(
        dataset: &Dataset,
        column: &str,
        criteria: &TrainingCriteria,
    ) -> Result<SendableRecordBatchStream> {
        let column_field = dataset
            .schema()
            .field(column)
            .ok_or(Error::invalid_input_source(
                format!("No column with name {}", column).into(),
            ))?;

        let mut fields = Vec::with_capacity(3);
        // Keep the field metadata, as a scan does: it marks JSON columns, which
        // full-text indices must recognize to pick their tokenizer.
        fields.push(
            arrow_schema::Field::from(column_field)
                .with_name(VALUE_COLUMN_NAME)
                .with_nullable(true),
        );
        if criteria.needs_row_ids {
            fields.push(arrow_schema::Field::new(
                ROW_ID,
                arrow_schema::DataType::UInt64,
                false,
            ));
        }
        if criteria.needs_row_addrs {
            fields.push(arrow_schema::Field::new(
                ROW_ADDR,
                arrow_schema::DataType::UInt64,
                false,
            ));
        }

        // Create schema with the column and row_id field (matching scan_chunks behavior)
        let schema = Arc::new(arrow_schema::Schema::new(fields));

        // Create empty stream
        let empty_stream = futures::stream::empty();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            empty_stream,
        )))
    }
}

#[cfg(test)]
tokio::task_local! {
    /// Overrides the scalar training scan's I/O budget without mutating process-wide state.
    pub(crate) static TEST_TRAINING_IO_BUFFER_SIZE: u64;
    /// Overrides the cgroup memory limit for constrained training tests without mutating env vars.
    pub(crate) static TEST_TRAINING_MEMORY_LIMIT: u64;
    /// Records `(peak_reserved, final_reserved)` from the per-build scalar pool in tests.
    pub(crate) static TEST_SCALAR_BUILD_POOL_OBS: Arc<std::sync::Mutex<Vec<(usize, usize)>>>;
}

/// Which rows [`scan_training_data`] reads.
pub(crate) enum TrainingRows {
    /// Every row of these fragments.
    Fragments(Vec<Fragment>),
    /// Physical offsets by fragment, including whole fragments selected in the same scan.
    RowAddrs(RowAddrTreeMap),
}

/// The fragments with these ids, in id order, erroring on an unknown id.
async fn fragments_by_id(dataset: &Dataset, ids: Vec<u32>) -> Result<Vec<Fragment>> {
    let ids: Vec<u64> = ids.into_iter().sorted().dedup().map(u64::from).collect();
    ids.iter()
        .zip(dataset.load_fragments(&ids).await?)
        .map(|(id, fragment)| {
            fragment.map(Cow::into_owned).ok_or_else(|| {
                Error::invalid_input_source(format!("No fragment with id {}", id).into())
            })
        })
        .collect()
}

/// Progress and decode concurrency for a training scan.
#[derive(Default)]
pub(crate) struct TrainingScanOptions {
    /// Progress total when the caller already knows the selected row count.
    expected_rows: Option<u64>,
    /// Decoded batches that may be in flight ahead of the consumer.
    batch_readahead: Option<usize>,
    /// Fragments that may be read concurrently ahead of the consumer.
    fragment_readahead: Option<usize>,
    /// I/O buffer budget in bytes for the training scan.
    io_buffer_size: Option<u64>,
    /// Optional per-build memory pool shared across scan, sort, and index builder.
    pub(in crate::index) memory_pool: Option<Arc<dyn MemoryPool>>,
}

/// Construct a single per-build/per-merge [`PeakRecordingPool`] using the
/// canonical shared policy so every stage of a scalar index build or merge
/// shares one memory budget and reports one whole-build peak.
pub(in crate::index) fn new_scalar_build_memory_pool() -> Arc<PeakRecordingPool> {
    #[cfg(test)]
    let memory_limit_override = TEST_TRAINING_MEMORY_LIMIT.try_with(|limit| *limit).ok();
    #[cfg(not(test))]
    let memory_limit_override = None;
    lance_datafusion::exec::new_scalar_build_memory_pool(memory_limit_override)
}

pub(in crate::index) fn record_scalar_build_pool_completion(
    stage: &str,
    column: &str,
    index_type: &str,
    build_pool: &PeakRecordingPool,
) {
    let peak_reserved_bytes = build_pool.peak_reserved();
    let leaked_reserved_bytes = build_pool.reserved();
    #[cfg(test)]
    let _ = TEST_SCALAR_BUILD_POOL_OBS.try_with(|obs| {
        obs.lock()
            .unwrap()
            .push((peak_reserved_bytes, leaked_reserved_bytes));
    });
    log::debug!(
        "Completed scalar index {stage} on column '{column}' (type={index_type}): \
         peak_reserved_bytes={peak_reserved_bytes}, leaked_reserved_bytes={leaked_reserved_bytes}"
    );
    debug_assert_eq!(
        leaked_reserved_bytes, 0,
        "scalar index {stage} on column '{column}' (type={index_type}) leaked \
         {leaked_reserved_bytes} reserved bytes"
    );
}

impl TrainingScanOptions {
    pub(crate) fn with_expected_rows(expected_rows: u64) -> Self {
        Self {
            expected_rows: Some(expected_rows),
            ..Default::default()
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct ValueSortedTrainingBounds {
    mem_pool_size: Option<u64>,
    sort_batch_size: Option<usize>,
    sort_input_batch_bytes: Option<usize>,
    batch_size_bytes: Option<u64>,
    batch_readahead: Option<usize>,
    fragment_readahead: Option<usize>,
    io_buffer_size: Option<u64>,
}

/// Resolve cgroup-aware sort and scan bounds for `TrainingOrdering::Values`
/// scalar index training.
///
/// Only tightens defaults when a finite container cgroup limit (or explicit
/// `LANCE_MEM_POOL_SIZE` for the pre-sort batch cap) is active; never enlarges
/// a tighter caller/dataset `batch_size_bytes` or `io_buffer_size`, and leaves
/// uncapped hosts and `2 CPU / 4 GiB` pods on their existing pool/batch sizes.
fn resolve_value_sorted_training_bounds(
    memory_limit: Option<u64>,
    explicit_pool_override: Option<u64>,
    use_spilling: bool,
    default_pool_size: u64,
    default_batch_readahead: usize,
    existing_batch_size_bytes: Option<u64>,
    default_io_buffer_bytes: u64,
) -> ValueSortedTrainingBounds {
    if !use_spilling {
        return ValueSortedTrainingBounds::default();
    }

    const AUTOMATIC_BATCH_TARGET_BYTES: u64 = 16 << 20;
    let mem_pool_size =
        resolve_scalar_pool_bytes(memory_limit, explicit_pool_override, default_pool_size);
    let effective_pool = explicit_pool_override
        .or(mem_pool_size)
        .unwrap_or(default_pool_size);

    let sort_input_batch_bytes =
        (memory_limit.is_some() || explicit_pool_override.is_some()).then(|| {
            usize::try_from((effective_pool / 6).clamp(1, AUTOMATIC_BATCH_TARGET_BYTES))
                .unwrap_or(AUTOMATIC_BATCH_TARGET_BYTES as usize)
        });

    let Some(limit) = memory_limit.and_then(|l| constrained_cgroup_limit_bytes(Some(l))) else {
        return ValueSortedTrainingBounds {
            mem_pool_size,
            sort_input_batch_bytes,
            ..Default::default()
        };
    };

    let target_batch_bytes = (limit / 128).clamp(1 << 20, AUTOMATIC_BATCH_TARGET_BYTES);
    // Keep wide-row (e.g. 4 KiB) spilled IPC batches small enough that
    // DataFusion's merge reservation (~pool / 3) merges many runs in a single
    // pass instead of thrashing multi-level merges.
    let sort_batch_size = Some((effective_pool / (256 * 1024)).clamp(128, 8192) as usize);
    let batch_size_bytes = (target_batch_bytes < AUTOMATIC_BATCH_TARGET_BYTES
        && existing_batch_size_bytes.is_none_or(|existing| target_batch_bytes < existing))
    .then_some(target_batch_bytes);

    let readahead_budget = (limit / 64).max(target_batch_bytes);
    let max_readahead = (readahead_budget / target_batch_bytes)
        .clamp(1, default_batch_readahead.max(1) as u64) as usize;
    let batch_readahead = (max_readahead < default_batch_readahead).then_some(max_readahead);

    let fragment_readahead = Some(1);

    let target_io = (limit / 32).clamp(4 << 20, 32 << 20);
    let io_buffer_size = (target_io < default_io_buffer_bytes).then_some(target_io);

    ValueSortedTrainingBounds {
        mem_pool_size,
        sort_batch_size,
        sort_input_batch_bytes,
        batch_size_bytes,
        batch_readahead,
        fragment_readahead,
        io_buffer_size,
    }
}

/// Reads the field at `column` as the value column of an index.
///
/// The field is resolved in the schema and never written as SQL, where a path
/// can mean something else: `null.val` is a field of the literal `null`, and
/// `` `a` `` can also be the whole name of another column.
fn value_projection(dataset: &Dataset, column: &str) -> Result<ProjectionPlan> {
    let schema = dataset.schema();
    let path = schema
        .resolve_case_insensitive(column)
        .ok_or_else(|| Error::invalid_input(format!("Column {column} not found")))?;
    let [root, children @ ..] = path.as_slice() else {
        return Err(Error::internal(format!("Empty field path for {column}")));
    };
    let field = children.last().unwrap_or(root);
    let expr = children.iter().fold(
        Expr::Column(Column::from_name(&root.name)),
        |expr, child| expr.field(child.name.as_str()),
    );
    Ok(ProjectionPlan::from_physical_projection(
        Arc::new(dataset.clone())
            .empty_projection()
            .union_schema(&schema.project_by_ids(&[field.id], true)),
        vec![OutputColumn {
            expr,
            name: VALUE_COLUMN_NAME.to_string(),
        }],
    ))
}

/// Reads the rows a scalar index is built from: `column` projected as the
/// index's value column, with row ids or addresses as `criteria` asks, sorted
/// by value when the index type needs it. The scan goes through the regular
/// reader, so deletions and data overlays are already applied to what it
/// yields. `selection` restricts the rows read; `None` reads the whole dataset.
/// Progress for a selection uses the supplied count or the selected fragments' known
/// row counts. Without an exact total it reports only the rows processed.
pub(crate) async fn scan_training_data(
    dataset: &Dataset,
    column: &str,
    criteria: &TrainingCriteria,
    selection: Option<TrainingRows>,
    options: TrainingScanOptions,
) -> Result<SendableRecordBatchStream> {
    let expected_rows = match (options.expected_rows, &selection) {
        (None, None) => Some(dataset.count_all_rows().await? as u64),
        (None, Some(TrainingRows::Fragments(fragments)))
            if dataset.manifest.writer_version.is_some() =>
        {
            fragments
                .iter()
                .map(|f| f.num_rows().map(|rows| rows as u64))
                .sum()
        }
        (expected, _) => expected,
    };
    let total = expected_rows
        .map(|rows| format!("/{rows}"))
        .unwrap_or_default();

    let mut exec_options = LanceExecutionOptions {
        use_spilling: true,
        ..Default::default()
    };

    let mut scan = dataset.scan();
    if let Some(batch_readahead) = options.batch_readahead {
        scan.batch_readahead(batch_readahead);
    }
    if let Some(fragment_readahead) = options.fragment_readahead {
        scan.fragment_readahead(fragment_readahead);
    }
    if let Some(io_buffer_size) = options.io_buffer_size {
        scan.io_buffer_size(io_buffer_size);
    }
    // Fragment filtering is now handled in load_training_data function
    // This function just processes the fragments passed to it

    #[cfg(test)]
    let memory_limit = TEST_TRAINING_MEMORY_LIMIT
        .try_with(|limit| *limit)
        .ok()
        .or_else(cgroup_memory_limit_bytes);
    #[cfg(not(test))]
    let memory_limit = cgroup_memory_limit_bytes();
    let explicit_pool_override = std::env::var("LANCE_MEM_POOL_SIZE")
        .ok()
        .and_then(|s| s.parse::<u64>().ok());
    let existing_batch_size_bytes = dataset
        .table_state
        .file_reader_options
        .as_deref()
        .and_then(|opts| opts.batch_size_bytes);
    let bounds = resolve_value_sorted_training_bounds(
        memory_limit,
        explicit_pool_override,
        exec_options.use_spilling(),
        exec_options.mem_pool_size(),
        crate::dataset::scanner::Scanner::default_batch_readahead(),
        existing_batch_size_bytes,
        SchedulerConfig::default_io_buffer_bytes(),
    );

    // Apply constrained-cgroup (< 2 GiB) scan readahead / IO bounds for all
    // scalar training scans (including TrainingOrdering::None such as
    // JsonIndexPlugin, which decodes wide JSONB upstream and sorts internally).
    if let Some(batch_size_bytes) = bounds.batch_size_bytes {
        scan.batch_size_bytes(batch_size_bytes);
    }
    if options.batch_readahead.is_none()
        && let Some(batch_readahead) = bounds.batch_readahead
    {
        scan.batch_readahead(batch_readahead);
    }
    if options.fragment_readahead.is_none()
        && let Some(fragment_readahead) = bounds.fragment_readahead
    {
        scan.fragment_readahead(fragment_readahead);
    }
    if options.io_buffer_size.is_none()
        && let Some(io_buffer_size) = bounds.io_buffer_size
    {
        scan.io_buffer_size(io_buffer_size);
    }

    // Always apply pool sizing for all scalar builds (including
    // `TrainingOrdering::None`, such as JSON/LabelList/ListElement wrappers
    // whose downstream sort/inference/builders share the pool).
    if let Some(pool_bytes) = options
        .memory_pool
        .as_ref()
        .and_then(|pool| match pool.memory_limit() {
            MemoryLimit::Finite(limit) => Some(limit as u64),
            _ => None,
        })
        .or(bounds.mem_pool_size)
    {
        exec_options.mem_pool_size = Some(pool_bytes);
    }

    // Note: we don't need to sort for TrainingOrdering::Addresses because
    // Lance will return data in the order of the row_address by default.
    if TrainingOrdering::Values == criteria.ordering {
        scan.order_by_for_index_training(ColumnOrdering::asc_nulls_first(column.to_string()))?;

        if let Some(batch_size) = bounds.sort_batch_size {
            exec_options.batch_size = Some(batch_size);
        }
        if let Some(max_input_bytes) = bounds.sort_input_batch_bytes {
            scan.sort_input_batch_bytes(max_input_bytes);
        }
        log::debug!(
            "Value-sorted scalar training bounds (column={}, cgroup_limit={:?}, effective_pool={}, sort_batch_size={:?}, sort_input_batch_bytes={:?}, batch_size_bytes={:?}, batch_readahead={:?}, fragment_readahead={:?}, io_buffer_size={:?})",
            column,
            memory_limit,
            exec_options.mem_pool_size(),
            bounds.sort_batch_size,
            bounds.sort_input_batch_bytes,
            bounds.batch_size_bytes,
            bounds.batch_readahead,
            bounds.fragment_readahead,
            bounds.io_buffer_size,
        );
    }

    #[cfg(test)]
    if let Ok(io_buffer_size) = TEST_TRAINING_IO_BUFFER_SIZE.try_with(|size| *size) {
        scan.io_buffer_size(io_buffer_size);
    }

    if criteria.needs_row_ids {
        scan.with_row_id();
    }
    if criteria.needs_row_addrs {
        scan.with_row_address();
    }

    scan.set_projection_plan(value_projection(dataset, column)?);

    match selection {
        Some(TrainingRows::Fragments(fragments)) => {
            scan.with_fragments(fragments);
        }
        Some(TrainingRows::RowAddrs(rows)) => {
            let ids = rows.iter().map(|(id, _)| *id).collect();
            scan.with_fragments(fragments_by_id(dataset, ids).await?)
                .with_physical_row_addr_prefilter(rows);
        }
        None => {}
    }

    let batches = if let Some(memory_pool) = options.memory_pool {
        let task_ctx =
            lance_datafusion::exec::new_session_task_context_with_pool(&exec_options, memory_pool)?;
        scan.try_into_dfstream_with_context(exec_options, task_ctx)
            .await?
    } else {
        scan.try_into_dfstream(exec_options).await?
    };

    let schema = batches.schema();
    let mut rows_processed = 0;
    let mut next_update = TRAINING_UPDATE_FREQ;
    let training_uuid = uuid::Uuid::new_v4().to_string();
    info!(
        "Starting index training job with id {} on column {}",
        training_uuid, column
    );
    info!("Training index (job_id={training_uuid}): 0{total}");
    let batches = batches.map_ok(move |batch| {
        rows_processed += batch.num_rows();
        if rows_processed >= next_update {
            next_update += TRAINING_UPDATE_FREQ;
            info!("Training index (job_id={training_uuid}): {rows_processed}{total}");
        }
        batch
    });

    Ok(Box::pin(RecordBatchStreamAdapter::new(schema, batches)))
}

/// Rows in any order satisfy a trainer that accepts unordered input; the id
/// columns must match exactly because they are part of the stream's schema.
fn preprocessed_criteria_satisfy(declared: &TrainingCriteria, required: &TrainingCriteria) -> bool {
    let ordering_ok =
        required.ordering == TrainingOrdering::None || declared.ordering == required.ordering;
    ordering_ok
        && declared.needs_row_ids == required.needs_row_ids
        && declared.needs_row_addrs == required.needs_row_addrs
}

pub(crate) async fn load_training_data(
    dataset: &Dataset,
    column: &str,
    criteria: &TrainingCriteria,
    selection: Option<TrainingRows>,
    train: bool,
    fragment_ids: Option<Vec<u32>>,
    options: TrainingScanOptions,
) -> Result<SendableRecordBatchStream> {
    // Create training request with fragment_ids if provided
    let training_request = Box::new(match fragment_ids.clone() {
        Some(fragment_ids) => TrainingRequest::with_fragment_ids(
            Arc::new(dataset.clone()),
            column.to_string(),
            fragment_ids,
        ),
        None => TrainingRequest { fragment_ids: None },
    });

    if train {
        // Use the training request to scan data with fragment filtering
        if let Some(ref fragment_ids) = training_request.fragment_ids {
            let selection = Some(TrainingRows::Fragments(
                fragments_by_id(dataset, fragment_ids.clone()).await?,
            ));
            scan_training_data(dataset, column, criteria, selection, options).await
        } else {
            scan_training_data(dataset, column, criteria, selection, options).await
        }
    } else {
        TrainingRequest::create_empty_stream(dataset, column, criteria).await
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FtsTrainingScanConfig {
    pub(crate) batch_size_bytes: u64,
    pub(crate) batch_readahead: usize,
    pub(crate) fragment_readahead: Option<usize>,
    pub(crate) io_buffer_size: Option<u64>,
}

pub(crate) fn resolve_fts_training_scan_config_for_limit(
    params: &InvertedIndexParams,
    constrained_cgroup_limit_bytes: Option<u64>,
    available_cpus: usize,
) -> FtsTrainingScanConfig {
    const DEFAULT_BATCH_SIZE_BYTES: u64 = 16 * 1024 * 1024;
    const MIN_CONSTRAINED_BATCH_SIZE_BYTES: u64 = 1024 * 1024;
    const MIN_CONSTRAINED_IO_BUFFER_BYTES: u64 = 4 * 1024 * 1024;
    const MAX_CONSTRAINED_IO_BUFFER_BYTES: u64 = 32 * 1024 * 1024;

    if let Some(limit) = constrained_cgroup_limit_bytes {
        let clamped_limit = limit.max(1);
        let batch_size_bytes = (limit / 64)
            .clamp(MIN_CONSTRAINED_BATCH_SIZE_BYTES, DEFAULT_BATCH_SIZE_BYTES)
            .min(clamped_limit);
        let io_buffer_size = (limit / 16)
            .clamp(
                MIN_CONSTRAINED_IO_BUFFER_BYTES,
                MAX_CONSTRAINED_IO_BUFFER_BYTES,
            )
            .min(clamped_limit);
        return FtsTrainingScanConfig {
            batch_size_bytes,
            batch_readahead: 1,
            fragment_readahead: Some(1),
            io_buffer_size: Some(io_buffer_size),
        };
    }

    FtsTrainingScanConfig {
        batch_size_bytes: DEFAULT_BATCH_SIZE_BYTES,
        batch_readahead: resolve_num_workers(params)
            .saturating_mul(2)
            .min(available_cpus.max(1)),
        fragment_readahead: None,
        io_buffer_size: None,
    }
}

pub(crate) async fn load_fts_training_data(
    dataset: &Dataset,
    resolved: &inverted::ResolvedFtsField,
    criteria: &TrainingCriteria,
    selection: Option<TrainingRows>,
    train: bool,
    fragment_ids: Option<Vec<u32>>,
    params: &InvertedIndexParams,
) -> Result<SendableRecordBatchStream> {
    let scan_config = resolve_fts_training_scan_config_for_limit(
        params,
        lance_core::memory::constrained_cgroup_limit_bytes(
            lance_core::memory::cgroup_memory_limit_bytes(),
        ),
        get_num_compute_intensive_cpus(),
    );
    // Row-count batching alone can retain large decoded text buffers in the
    // scanner and indexing workers. Keep explicit reader settings, and apply
    // a byte target only to this training scan, not to the caller's dataset.
    let mut dataset = dataset.clone();
    Arc::make_mut(
        dataset
            .table_state
            .file_reader_options
            .get_or_insert_with(Default::default),
    )
    .batch_size_bytes
    .get_or_insert(scan_config.batch_size_bytes);
    let scan_column = if resolved.has_lists() {
        // The root is a plain name, and the scan takes a path.
        format_field_path(&[&resolved.root_column])
    } else {
        resolved.canonical_path.clone()
    };
    let stream = load_training_data(
        &dataset,
        &scan_column,
        criteria,
        selection,
        train,
        fragment_ids,
        TrainingScanOptions {
            // Allow decoding to overlap consumption without scaling speculative
            // input buffers to every CPU in a build with only a few workers.
            batch_readahead: Some(scan_config.batch_readahead),
            fragment_readahead: scan_config.fragment_readahead,
            io_buffer_size: scan_config.io_buffer_size,
            ..Default::default()
        },
    )
    .await?;
    if resolved.has_lists() {
        inverted::transform_fts_document_stream(stream, resolved.clone())
    } else {
        Ok(stream)
    }
}

#[cfg(test)]
pub(crate) mod legacy_no_batch_test {
    use super::*;
    use lance_derive::async_trait;
    use lance_index::scalar::btree::BTreeIndexPlugin;
    use lance_index::scalar::expression::ScalarQueryParser;
    use lance_index::scalar::registry::{BasicTrainer, ScalarIndexPlugin, TrainingRequest};
    use lance_index::scalar::{CreatedIndex, IndexStore, RowIdRemapper, ScalarIndex};
    use prost::Name;

    /// Test-only scalar index details whose plugin intentionally does not
    /// implement `BatchRowIdRemapper` (`supports_batch_row_id_remapping() == false`).
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct LegacyNoBatchTestIndexDetails {}

    impl Name for LegacyNoBatchTestIndexDetails {
        const NAME: &'static str = "LegacyNoBatchTestIndexDetails";
        const PACKAGE: &'static str = "lance.test";
    }

    #[derive(Debug, Default)]
    pub struct LegacyNoBatchTestPlugin;

    #[async_trait]
    impl BasicTrainer for LegacyNoBatchTestPlugin {
        fn new_training_request(
            &self,
            params: &str,
            field: &arrow_schema::Field,
        ) -> Result<Box<dyn TrainingRequest>> {
            BTreeIndexPlugin.new_training_request(params, field)
        }

        async fn train_index(
            &self,
            data: SendableRecordBatchStream,
            index_store: &dyn IndexStore,
            request: Box<dyn TrainingRequest>,
            fragment_ids: Option<Vec<u32>>,
            progress: Arc<dyn IndexBuildProgress>,
        ) -> Result<CreatedIndex> {
            let created = BTreeIndexPlugin
                .train_index(data, index_store, request, fragment_ids, progress)
                .await?;
            Ok(CreatedIndex {
                index_details: prost_types::Any::from_msg(&LegacyNoBatchTestIndexDetails {})?,
                index_version: 0,
                files: created.files,
            })
        }
    }

    #[async_trait]
    impl ScalarIndexPlugin for LegacyNoBatchTestPlugin {
        fn name(&self) -> &str {
            "LegacyNoBatchTest"
        }

        fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
            Some(self)
        }

        fn provides_exact_answer(&self) -> bool {
            true
        }

        fn version(&self) -> u32 {
            0
        }

        fn current_minor_version(
            &self,
            _index_version: u32,
            _index_details: &prost_types::Any,
        ) -> Option<u32> {
            Some(0)
        }

        fn supports_batch_row_id_remapping(&self) -> bool {
            false
        }

        fn supports_staged_v0_translation(&self) -> bool {
            false
        }

        fn new_query_parser(
            &self,
            index_name: String,
            _index_details: &prost_types::Any,
        ) -> Option<Box<dyn ScalarQueryParser>> {
            let btree_details = prost_types::Any::from_msg(&BTreeIndexDetails::default()).ok()?;
            BTreeIndexPlugin.new_query_parser(index_name, &btree_details)
        }

        async fn load_index(
            &self,
            index_store: Arc<dyn IndexStore>,
            _index_details: &prost_types::Any,
            _index_version: u32,
            frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
            cache: &LanceCache,
        ) -> Result<Arc<dyn ScalarIndex>> {
            let btree_details = prost_types::Any::from_msg(&BTreeIndexDetails::default())?;
            BTreeIndexPlugin
                .load_index(index_store, &btree_details, 0, frag_reuse_index, cache)
                .await
        }

        fn details_as_json(&self, _details: &prost_types::Any) -> Result<serde_json::Value> {
            Ok(serde_json::json!({}))
        }
    }

    pub fn is_legacy_no_batch_test_details_type(type_url: &str) -> bool {
        let name = type_url.rsplit_once('/').map_or(type_url, |(_, name)| name);
        name.eq_ignore_ascii_case(&LegacyNoBatchTestIndexDetails::full_name())
    }
}

// The R-tree plugin is added here because `register_scalar_index_plugin` only works before the
// first default registry is built, and code outside `lance` can build one at any time.
pub(crate) static SCALAR_INDEX_PLUGIN_REGISTRY: LazyLock<Arc<IndexPluginRegistry>> =
    LazyLock::new(|| {
        lance_index::registry::ensure_table_details_capabilities_registered();
        IndexPluginRegistry::with_default_plugins_and(|registry| {
            #[cfg(feature = "geo")]
            registry.add_plugin::<
                lance_index::pb::RTreeIndexDetails,
                lance_geo::rtree::RTreeIndexPlugin,
            >();
            #[cfg(test)]
            registry.add_plugin::<
                legacy_no_batch_test::LegacyNoBatchTestIndexDetails,
                legacy_no_batch_test::LegacyNoBatchTestPlugin,
            >();
        })
    });

/// Registered scalar aliases share one identity. Details outside the scalar
/// registry retain their original URL as their identity.
pub(super) fn index_details_type_matches(left: &str, right: &str) -> bool {
    left == right
        || SCALAR_INDEX_PLUGIN_REGISTRY
            .canonical_details_type_name(left)
            .is_some_and(|name| {
                SCALAR_INDEX_PLUGIN_REGISTRY.canonical_details_type_name(right) == Some(name)
            })
}

pub struct IndexDetails(pub Arc<prost_types::Any>);

impl IndexDetails {
    /// Returns true if the index is a vector index
    pub fn is_vector(&self) -> bool {
        is_vector_details_type(&self.0.type_url)
    }

    /// Returns true if the index supports FTS
    pub fn supports_fts(&self) -> bool {
        // In the future this may need to change if we want FTS indices to be pluggable
        is_inverted_details_type(&self.0.type_url)
    }

    /// Returns true if the index supports MinHash similarity search
    pub fn supports_minhash(&self) -> bool {
        is_minhash_details_type(&self.0.type_url)
    }

    /// Returns the plugin for the index
    pub fn get_plugin(&self) -> Result<&dyn ScalarIndexPlugin> {
        SCALAR_INDEX_PLUGIN_REGISTRY.get_plugin_by_details(self.0.as_ref())
    }

    /// Returns the index version
    pub fn index_version(&self) -> Result<u32> {
        if self.is_vector() {
            // VectorIndexDetails currently does not include the concrete vector
            // subtype (IVF_PQ / IVF_RQ / ...), so compatibility filtering cannot
            // do per-subtype version checks here. Use the highest supported
            // vector index version as a safe upper bound; older binaries still
            // ignore newer indices based on their own lower bound.
            Ok(IndexType::max_vector_version())
        } else {
            self.get_plugin().map(|p| p.version())
        }
    }
}

/// The format version of `index_type` from before it moved to the row-address
/// domain, for the index types that did so with a version bump.
pub(in crate::index) fn row_id_domain_version(index_type: &str) -> Option<u32> {
    use lance_index::scalar::{bitmap, btree, label_list, ngram};
    let is = |builtin: BuiltinIndexType| index_type.eq_ignore_ascii_case(builtin.as_str());
    #[cfg(feature = "geo")]
    if is(BuiltinIndexType::RTree) {
        return Some(lance_geo::rtree::RTREE_ROW_ID_DOMAIN_VERSION);
    }
    if is(BuiltinIndexType::BTree) {
        Some(btree::BTREE_ROW_ID_DOMAIN_VERSION)
    } else if is(BuiltinIndexType::Bitmap) {
        Some(bitmap::BITMAP_ROW_ID_DOMAIN_VERSION)
    } else if is(BuiltinIndexType::LabelList) {
        Some(label_list::LABEL_LIST_ROW_ID_DOMAIN_VERSION)
    } else if is(BuiltinIndexType::NGram) {
        Some(ngram::NGRAM_ROW_ID_DOMAIN_VERSION)
    } else {
        None
    }
}

/// The domain (see [`IndexMetadata::results_are_row_addrs`]) shared by
/// `segments`, for a merge that reuses their stored data without a rescan and
/// so writes its result in that same domain.
///
/// Refuses segments that disagree, since their stored identifiers would be
/// combined as-is, and -- on a dataset with stable row ids -- a segment
/// persisted before its type moved to the row-address domain: its row ids
/// differ from the row addresses newly scanned data holds. Such a segment
/// must be rebuilt first (e.g. with `create_index(..., replace: true)`).
pub(in crate::index) fn shared_segment_domain(
    dataset: &Dataset,
    index_type: &str,
    segments: &[&IndexMetadata],
) -> Result<bool> {
    let Some(first) = segments.first() else {
        return Ok(true);
    };
    let results_are_row_addrs = first.results_are_row_addrs();
    if let Some(other) = segments
        .iter()
        .find(|segment| segment.results_are_row_addrs() != results_are_row_addrs)
    {
        return Err(Error::invalid_input(format!(
            "{index_type} segments {} and {} disagree on whether they store row ids or row \
             addresses and cannot be merged; rebuild the index first (e.g. with \
             create_index(..., replace: true))",
            first.uuid, other.uuid,
        )));
    }
    if !results_are_row_addrs && dataset.manifest.uses_stable_row_ids() {
        return Err(Error::invalid_input(format!(
            "{index_type} segment {} predates row-address-domain support and cannot be merged \
             on a dataset with stable row IDs; rebuild it first (e.g. with \
             create_index(..., replace: true))",
            first.uuid,
        )));
    }
    Ok(results_are_row_addrs)
}

/// Result of building a scalar index into a [`LanceIndexStore`], carrying manifest-ready
/// [`lance_table::format::IndexFile`] entries enriched with exact `file_metadata_size_bytes`.
#[derive(Debug, Clone)]
pub(in crate::index) struct BuiltScalarIndex {
    pub(in crate::index) index_details: prost_types::Any,
    pub(in crate::index) index_version: u32,
    pub(in crate::index) files: Vec<lance_table::format::IndexFile>,
}

impl BuiltScalarIndex {
    pub(in crate::index) fn from_created(created: CreatedIndex, store: &LanceIndexStore) -> Self {
        Self {
            index_details: created.index_details,
            index_version: created.index_version,
            files: store.enrich_table_index_files(created.files),
        }
    }
}

/// Build a Scalar Index (returns details to store in the manifest)
#[allow(clippy::too_many_arguments)]
#[instrument(level = "debug", skip_all)]
pub(super) async fn build_scalar_index(
    dataset: &Dataset,
    column: &str,
    uuid: Uuid,
    params: &ScalarIndexParams,
    train: bool,
    fragment_ids: Option<Vec<u32>>,
    preprocessed_data: Option<(SendableRecordBatchStream, TrainingCriteria)>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<BuiltScalarIndex> {
    lance_index::resources::admission::check_unscoped_index_build("scalar build")?;
    let inverted_params = (params.index_type.eq_ignore_ascii_case("inverted")
        || params.index_type.eq_ignore_ascii_case("fts"))
    .then(|| serde_json::from_str::<InvertedIndexParams>(params.params.as_deref().unwrap_or("{}")))
    .transpose()?;
    let resolved_fts_field = inverted_params
        .as_ref()
        .map(|params| {
            inverted::resolve_fts_field(dataset.schema(), column, params.get_document_granularity())
        })
        .transpose()?;
    let field = if let Some(resolved) = &resolved_fts_field {
        let source = dataset
            .schema()
            .field_by_id(resolved.final_field_id)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "FTS field id {} is missing from the dataset schema",
                    resolved.final_field_id
                ))
            })?;
        if resolved.has_lists() {
            arrow_schema::Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true)
        } else {
            source.into()
        }
    } else {
        let field = dataset
            .schema()
            .field(column)
            .ok_or(Error::invalid_input_source(
                format!("No column with name {}", column).into(),
            ))?;
        field.into()
    };

    let index_store = LanceIndexStore::from_dataset_for_new(dataset, &uuid)?;

    let index_store = if let Some(params) = &inverted_params {
        let ids = super::fts_covering::resolve(dataset, &params.covering_columns)?;
        inverted::bind_document_columns(dataset, index_store, &ids).await?
    } else {
        index_store
    };

    let plugin = SCALAR_INDEX_PLUGIN_REGISTRY.get_plugin_by_name(&params.index_type)?;
    let trainer = plugin.basic_trainer().ok_or_else(|| {
        Error::invalid_input_source(
            format!("The '{}' index type does not support basic training, please refer to the index's documentation for more details on how to create this index.", params.index_type).into(),
        )
    })?;
    let mut training_request =
        trainer.new_training_request(params.params.as_deref().unwrap_or("{}"), &field)?;
    // Only the plugin knows whether its stored layout depends on this, and the
    // default is a no-op. FTS uses it to choose the `index_version` it trains
    // at, which in turn names its document identity column -- the relabeling
    // below covers the types whose version is a single fixed constant.
    training_request.set_stable_row_ids(dataset.manifest.uses_stable_row_ids());
    let build_pool = new_scalar_build_memory_pool();
    let dyn_build_pool: Arc<dyn MemoryPool> = Arc::clone(&build_pool) as Arc<dyn MemoryPool>;
    training_request.set_memory_pool(Arc::clone(&dyn_build_pool));

    // A zone map trained from the table reuses the write seeds its fragments
    // already carry and scans only the fragments without one. A caller that
    // supplies the rows itself has already chosen what to train from.
    if train
        && preprocessed_data.is_none()
        && params
            .index_type
            .eq_ignore_ascii_case(BuiltinIndexType::ZoneMap.as_str())
    {
        let zone_map_params = serde_json::from_str::<ZoneMapIndexBuilderParams>(
            params.params.as_deref().unwrap_or("{}"),
        )?;
        // The zones hold what the scan yields: a blob column arrives as its
        // descriptor, not as the schema's binary type.
        let value_type = dataset
            .schema()
            .field(column)
            .map(|field| {
                lance_core::datatypes::BlobHandling::default()
                    .unload_if_needed(field.clone())
                    .data_type()
            })
            .unwrap_or_else(|| field.data_type().clone());
        let created = zonemap::build_segment_with_seeds(
            dataset,
            column,
            zone_map_params,
            &value_type,
            fragment_ids,
            training_request.criteria(),
            &index_store,
            progress.as_ref(),
        )
        .await?;
        return Ok(BuiltScalarIndex::from_created(created, &index_store));
    }

    progress.stage_start("load_data", None, "rows").await?;
    let training_data = match (preprocessed_data, resolved_fts_field.as_ref()) {
        (Some((preprocessed_data, declared)), _) => {
            let required = training_request.criteria();
            if !preprocessed_criteria_satisfy(&declared, required) {
                return Err(Error::invalid_input(format!(
                    "preprocessed data for index type '{}' is {declared:?}, but it trains from \
                     {required:?}",
                    params.index_type
                )));
            }
            preprocessed_data
        }
        (None, Some(resolved)) => {
            let fts_params = inverted_params.as_ref().ok_or_else(|| {
                Error::internal("resolved FTS field is missing its training parameters")
            })?;
            load_fts_training_data(
                dataset,
                resolved,
                training_request.criteria(),
                None,
                train,
                fragment_ids.clone(),
                fts_params,
            )
            .await?
        }
        (None, None) => {
            load_training_data(
                dataset,
                column,
                training_request.criteria(),
                None,
                train,
                fragment_ids.clone(),
                TrainingScanOptions {
                    memory_pool: Some(Arc::clone(&dyn_build_pool)),
                    ..Default::default()
                },
            )
            .await?
        }
    };
    progress.stage_complete("load_data").await?;

    let mut created_index = trainer
        .train_index(
            training_data,
            &index_store,
            training_request,
            fragment_ids,
            progress,
        )
        .await?;
    record_scalar_build_pool_completion("build", column, &params.index_type, build_pool.as_ref());

    // A list-element index names its keys; record which fields they are, so
    // the index follows them through renames.
    if list_element::is_list_element(&created_index.index_details) {
        let indexed_field = dataset
            .schema()
            .field(column)
            .ok_or_else(|| Error::invalid_input(format!("No column with name {column}")))?;
        list_element::record_key_field_ids(indexed_field, &mut created_index)?;
    }

    // BTree, Bitmap, LabelList, NGram, and RTree always train on physical row
    // addresses -- the plugins' TrainingCriteria has no per-dataset awareness
    // to vary that -- but a row address and a row id are the same value on a
    // dataset that does not use stable row ids, so the trained page data is
    // identical either way there. Label it with the pre-migration version in
    // that case: an old build already understands it, so a user who never
    // turns on stable row ids sees no forward-compatibility impact from the
    // address-domain migration (see BTREE_ROW_ID_DOMAIN_VERSION,
    // BITMAP_ROW_ID_DOMAIN_VERSION, LABEL_LIST_ROW_ID_DOMAIN_VERSION,
    // NGRAM_ROW_ID_DOMAIN_VERSION, and RTREE_ROW_ID_DOMAIN_VERSION).
    // Only a stable-row-id dataset -- where the two domains genuinely
    // diverge -- needs the address-domain version these plugins actually
    // trained.
    if !dataset.manifest.uses_stable_row_ids() {
        if let Some(version) = row_id_domain_version(&params.index_type) {
            created_index.index_version = version;
        } else if params.index_type.eq_ignore_ascii_case("json") {
            // A JSON index trains its target the same way the target's own
            // plugin would, so the same relabeling applies to a wrapped BTree,
            // Bitmap, or LabelList.
            lance_index::scalar::json::relabel_as_row_id_domain(&mut created_index)?;
        }
        // Inverted needs nothing here: its pre-migration version varies with
        // the chosen posting format and document granularity, so it is settled
        // before training instead (`set_stable_row_ids` on its training
        // request) -- which is also what makes it write that version's
        // identity column.
    }

    Ok(BuiltScalarIndex::from_created(created_index, &index_store))
}

async fn infer_inverted_index_details(
    dataset: &Dataset,
    index: &IndexMetadata,
    blank: InvertedIndexDetails,
) -> Result<InvertedIndexDetails> {
    let key = crate::session::index_caches::ScalarIndexDetailsKey { uuid: &index.uuid };
    let cached = match dataset
        .table_state
        .metadata_cache
        .get_or_insert_with_key(key, || async {
            let store = LanceIndexStore::from_dataset_for_existing(dataset, index).await?;
            let params =
                InvertedIndex::load_inverted_training_params(&store, DocumentGranularity::Row)
                    .await?;
            let details = InvertedIndexDetails::try_from(&params)?;
            Ok(ProstAny(Arc::new(prost_types::Any::from_msg(&details)?)))
        })
        .await
    {
        Ok(cached) => cached,
        Err(err)
            if err.is_not_found()
                && index.fragment_bitmap.as_ref().is_some_and(|b| b.is_empty()) =>
        {
            return Ok(blank);
        }
        Err(err) => return Err(err),
    };
    let mut details = InvertedIndexDetails::decode(cached.0.value.as_slice())?;
    details.posting_format_version = blank
        .posting_format_version
        .or(details.posting_format_version);
    Ok(details)
}

/// Fetches the scalar index plugin for a given index metadata
///
/// The fast path, on newer datasets, is just a plugin lookup by the type URL of the index details.
///
/// If the index details are missing (older dataset) then we need to look at the files present in the
/// index directory to guess the index type.
pub async fn fetch_index_details(
    dataset: &Dataset,
    column: &str,
    index: &IndexMetadata,
) -> Result<Arc<prost_types::Any>> {
    let index_details = match index.index_details.as_ref() {
        Some(details) => details.clone(),
        None => Box::pin(infer_scalar_index_details(dataset, column, index)).await?,
    };

    if is_inverted_details_type(&index_details.type_url) {
        let mut details =
            InvertedIndexDetails::decode(index_details.value.as_slice()).map_err(|err| {
                Error::io(format!(
                    "failed to decode InvertedIndexDetails payload: {err}"
                ))
            })?;
        let is_blank = inverted::is_blank_inverted_details(&details);
        let is_complete = !is_blank && details.posting_format_version.is_some();
        if is_blank {
            details = Box::pin(infer_inverted_index_details(dataset, index, details)).await?;
        }
        let details = inverted::normalize_inverted_details(index, details)?;
        if is_complete
            && index_details.type_url == <InvertedIndexDetails as prost::Name>::type_url()
        {
            return Ok(index_details);
        }
        return Ok(Arc::new(prost_types::Any::from_msg(&details).map_err(
            |err| {
                Error::io(format!(
                    "failed to encode InvertedIndexDetails payload: {err}"
                ))
            },
        )?));
    }

    Ok(index_details)
}

/// Recover the build parameters of a committed scalar index segment.
///
/// The segment must index one keyed field in `dataset`'s current schema. Carried
/// covering fields do not affect parameter recovery. The returned index type and
/// parameters can be passed to [`DatasetIndexExt::create_index`] with
/// [`IndexType::Scalar`], including for wrapper indices such as JSON.
///
/// Inverted indices use the metadata-only [`load_segment_params`] path without
/// opening or caching the index. Other scalar indices are opened through the
/// dataset's index cache and recover their parameters with
/// [`ScalarIndex::derive_index_params`]. Only persisted or reconstructible
/// settings are recovered; creation-only options such as FTS worker counts and
/// memory limits are not retained.
///
/// # Example
///
/// ```
/// # use lance::{Dataset, Result};
/// use lance::index::{DatasetIndexExt, scalar::load_scalar_segment_params};
/// use lance_index::IndexType;
///
/// # async fn rebuild(dataset: &mut Dataset) -> Result<()> {
/// let indices = dataset.load_indices().await?;
/// if let Some(segment) = indices.iter().find(|index| index.name == "text_idx") {
///     let params = load_scalar_segment_params(dataset, segment).await?;
///     dataset
///         .create_index(
///             &["text"],
///             IndexType::Scalar,
///             Some(segment.name.clone()),
///             &params,
///             true,
///         )
///         .await?;
/// }
/// # Ok(())
/// # }
/// ```
pub async fn load_scalar_segment_params(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<ScalarIndexParams> {
    let inputs = input_field_ids(segment)?;
    let field_id = inputs
        .first()
        .copied()
        .filter(|_| inputs.len() == 1)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "Scalar index {} ({}) must have one keyed field, got {:?}",
                segment.name,
                segment.uuid,
                segment.keyed_fields()
            ))
        })?;
    let column = dataset.schema().field_path(field_id)?;
    let details = IndexDetails(fetch_index_details(dataset, &column, segment).await?);
    if details.is_vector() {
        return Err(Error::invalid_input(format!(
            "Index {} ({}) is a vector index, not a scalar index",
            segment.name, segment.uuid
        )));
    }

    if details.supports_fts() {
        let inverted_details = InvertedIndexDetails::decode(details.0.value.as_slice())?;
        let store = LanceIndexStore::from_dataset_for_existing(dataset, segment).await?;
        let params = InvertedIndex::load_training_params(
            &store,
            inverted_details.document_granularity.try_into()?,
        )
        .await?;
        return inverted::covering_training_params(dataset, params, &segment.covering_fields);
    }

    open_scalar_index(dataset, &column, segment, &NoOpMetricsCollector)
        .await?
        .derive_index_params()
}

/// Returns `true` when the index's single keyed column and every enclosing
/// ancestor field in `dataset.schema()` are schema-proven non-nullable.
pub(crate) fn index_column_is_non_nullable(dataset: &Dataset, index: &IndexMetadata) -> bool {
    let Some(field_id) = index.keyed_field() else {
        return false;
    };
    dataset
        .schema()
        .field_ancestry_by_id(field_id)
        .is_some_and(|ancestors| {
            !ancestors.is_empty() && ancestors.iter().all(|field| !field.nullable)
        })
}

/// Query-time wrapper for a `LabelList` index on a schema-proven non-nullable
/// column. Because no row can contain a NULL list value, `IS NULL` is exact
/// empty and membership queries under `NOT` (`track_nulls = true`) remain exact
/// without requiring the file-level `lance:label_list_nulls_exact` marker.
#[derive(Debug)]
struct NonNullableLabelListIndex {
    inner: Arc<dyn ScalarIndex>,
}

impl lance_core::deepsize::DeepSizeOf for NonNullableLabelListIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[lance_derive::async_trait]
impl Index for NonNullableLabelListIndex {
    fn as_any(&self) -> &dyn std::any::Any {
        self.inner.as_any()
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        self.inner.statistics()
    }

    async fn prewarm(&self) -> Result<()> {
        self.inner.prewarm().await
    }

    fn supports_scoped_prewarm(&self) -> bool {
        self.inner.supports_scoped_prewarm()
    }

    async fn verify_prewarm_residency(&self) -> Result<()> {
        self.inner.verify_prewarm_residency().await
    }

    fn index_type(&self) -> IndexType {
        self.inner.index_type()
    }

    async fn calculate_included_frags(&self) -> Result<roaring::RoaringBitmap> {
        self.inner.calculate_included_frags().await
    }
}

#[lance_derive::async_trait]
impl ScalarIndex for NonNullableLabelListIndex {
    async fn search(
        &self,
        query: &dyn lance_index::scalar::AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<lance_index::scalar::SearchResult> {
        self.search_with_options(
            query,
            lance_index::scalar::SearchOptions::default(),
            metrics,
        )
        .await
    }

    async fn search_with_options(
        &self,
        query: &dyn lance_index::scalar::AnyQuery,
        options: lance_index::scalar::SearchOptions,
        metrics: &dyn MetricsCollector,
    ) -> Result<lance_index::scalar::SearchResult> {
        if matches!(
            query
                .as_any()
                .downcast_ref::<lance_index::scalar::LabelListQuery>(),
            Some(lance_index::scalar::LabelListQuery::IsNull)
        ) {
            return Ok(lance_index::scalar::SearchResult::Exact(
                lance_select::NullableRowAddrSet::default(),
            ));
        }
        self.inner
            .search_with_options(query, options.with_track_nulls(false), metrics)
            .await
    }

    async fn candidate_fragment_ids(
        &self,
        query: &dyn lance_index::scalar::AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<Option<roaring::RoaringBitmap>> {
        self.inner.candidate_fragment_ids(query, metrics).await
    }

    fn as_ordered(&self) -> Option<&dyn lance_index::scalar::OrderedScalarIndex> {
        self.inner.as_ordered()
    }

    fn lookup<'a>(
        &'a self,
        keys: arrow_array::ArrayRef,
        metrics: &'a dyn MetricsCollector,
    ) -> Result<futures::stream::BoxStream<'a, Result<arrow_array::RecordBatch>>> {
        self.inner.lookup(keys, metrics)
    }

    fn results_are_row_addresses(&self) -> bool {
        self.inner.results_are_row_addresses()
    }

    #[allow(deprecated)]
    fn can_remap(&self) -> bool {
        self.inner.can_remap()
    }

    async fn remap(
        &self,
        mapping: &lance_core::utils::row_addr_remap::RowAddrRemap,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.inner.remap(mapping, dest_store).await
    }

    fn stored_fragments(&self) -> Option<roaring::RoaringBitmap> {
        self.inner.stored_fragments()
    }

    async fn remap_streaming(
        &self,
        translator: &lance_index::scalar::RowAddrTranslator,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.inner.remap_streaming(translator, dest_store).await
    }

    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<lance_index::scalar::OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        self.inner
            .update(new_data, dest_store, old_data_filter)
            .await
    }

    fn update_criteria(&self) -> lance_index::scalar::UpdateCriteria {
        self.inner.update_criteria()
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        self.inner.derive_index_params()
    }

    fn training_data_type(&self) -> Option<DataType> {
        self.inner.training_data_type()
    }

    async fn is_all_null(&self) -> Result<bool> {
        self.inner.is_all_null().await
    }

    fn value_range(
        &self,
    ) -> Option<(
        datafusion::scalar::ScalarValue,
        datafusion::scalar::ScalarValue,
    )> {
        self.inner.value_range()
    }
}

fn maybe_wrap_non_nullable_label_list(
    dataset: &Dataset,
    index: &IndexMetadata,
    index_details: &prost_types::Any,
    opened: Arc<dyn ScalarIndex>,
) -> Arc<dyn ScalarIndex> {
    if index_details.type_url.ends_with("LabelListIndexDetails")
        && index.index_version < LABEL_LIST_ROW_ADDR_DOMAIN_VERSION as i32
        && index_column_is_non_nullable(dataset, index)
    {
        Arc::new(NonNullableLabelListIndex { inner: opened })
    } else {
        opened
    }
}

/// Validates that a nullable `v1+` `LabelList` segment has the required
/// `lance:label_list_nulls` metadata key (returning an error on metadata
/// corruption) and reports whether its file-level metadata carries the
/// `lance:label_list_nulls_exact = "true"` marker.
pub(crate) async fn validate_and_check_v1_label_list_exact_nulls(
    dataset: &Dataset,
    index: &IndexMetadata,
    index_store: &dyn IndexStore,
) -> Result<bool> {
    if index_column_is_non_nullable(dataset, index) {
        return Ok(true);
    }

    let reader = index_store.open_index_file(BITMAP_LOOKUP_NAME).await?;
    let metadata = &reader.schema().metadata;
    if !metadata.contains_key(LABEL_LIST_NULLS_METADATA_KEY) {
        return Err(Error::internal(format!(
            "LabelList index {} is missing required metadata key {}",
            index.name, LABEL_LIST_NULLS_METADATA_KEY
        )));
    }

    Ok(metadata
        .get(LABEL_LIST_NULLS_EXACT_METADATA_KEY)
        .is_some_and(|v| v == "true"))
}

async fn validate_label_list_index_compatibility(
    dataset: &Dataset,
    index: &IndexMetadata,
    index_store: &dyn IndexStore,
) -> Result<()> {
    let Some(_field) = index
        .keyed_field()
        .and_then(|id| dataset.schema().field_by_id(id))
    else {
        return Ok(());
    };

    if index_column_is_non_nullable(dataset, index) {
        return Ok(());
    }

    if index.index_version < LABEL_LIST_NULLS_MIN_VERSION {
        log::warn!(
            "LabelList index {} is old; NOT filters may be incorrect on nullable lists. Consider rebuilding.",
            index.name
        );
        return Ok(());
    }

    validate_and_check_v1_label_list_exact_nulls(dataset, index, index_store).await?;
    Ok(())
}

pub async fn open_scalar_index(
    dataset: &Dataset,
    column: &str,
    index: &IndexMetadata,
    metrics: &dyn MetricsCollector,
) -> Result<Arc<dyn ScalarIndex>> {
    open_scalar_index_with_plan(
        dataset,
        column,
        index,
        None,
        super::frag_reuse::OpenPurpose::Query,
        metrics,
    )
    .await
}

struct PreparedScalarOpen {
    index_cache: LanceCache,
    frag_reuse_index: Option<Arc<dyn lance_index::scalar::RowIdRemapper>>,
    batch_remapping: Option<Arc<dyn lance_index::scalar::BatchRowIdRemapper>>,
}

fn declared_version_cache_namespace(index: &IndexMetadata) -> Option<String> {
    use prost::Message as _;
    let details = index.index_details.as_deref()?;
    match lance_table::format::IndexDetailsType::from_url(&details.type_url)? {
        lance_table::format::IndexDetailsType::LabelList => {
            if index.index_version < LABEL_LIST_ROW_ADDR_DOMAIN_VERSION as i32 {
                Some(format!("label-list-v{}", index.index_version))
            } else {
                None
            }
        }
        lance_table::format::IndexDetailsType::MinHashLsh => {
            if index.index_version
                == lance_index::scalar::minhash_lsh::MINHASH_LSH_INDEX_VERSION as i32
            {
                None
            } else {
                Some(format!("minhash-v{}", index.index_version))
            }
        }
        lance_table::format::IndexDetailsType::Json => {
            let target_tag =
                match lance_index::pb::JsonIndexDetails::decode(details.value.as_slice()) {
                    Ok(json) => match json.target_details.as_ref() {
                        Some(target) => format!("t{}", json.effective_target_version(target)),
                        None => "missing".to_string(),
                    },
                    Err(_) => "corrupt".to_string(),
                };
            Some(format!("json-v{}-{target_tag}", index.index_version))
        }
        _ => None,
    }
}

fn opened_index_expected_row_addr_domain(index: &IndexMetadata) -> Option<bool> {
    use prost::Message as _;
    let details = index.index_details.as_deref()?;
    match lance_table::format::IndexDetailsType::from_url(&details.type_url)? {
        lance_table::format::IndexDetailsType::MinHashLsh => Some(index.results_are_row_addrs()),
        lance_table::format::IndexDetailsType::Json => {
            let json = lance_index::pb::JsonIndexDetails::decode(details.value.as_slice()).ok()?;
            let target = json.target_details.as_ref()?;
            let target_version = json.effective_target_version(target);
            Some(lance_table::format::index_details_are_row_addrs(
                target,
                target_version as i32,
            ))
        }
        _ => None,
    }
}

pub(super) fn scalar_index_cache(
    dataset: &Dataset,
    index: &IndexMetadata,
    resolved: &Option<(Uuid, ResolvedRemapping)>,
) -> LanceCache {
    let cache_id = super::frag_reuse::fri_cache_id(resolved);
    let mut index_cache =
        super::frag_reuse::scoped_index_cache(dataset, resolved).for_index(&index.uuid, cache_id);
    if let Some(version_namespace) = declared_version_cache_namespace(index) {
        index_cache = index_cache.with_key_prefix(&version_namespace);
    }
    if let Some(namespace) = super::local_fragment_aliases::alias_cache_namespace(index) {
        return index_cache.with_key_prefix(&namespace);
    }
    if index.created_at.is_some() && partitioned_fts_payload(index) {
        // Keep persisted entries from before staged-build isolation out.
        // Publication can reset created_at on the same files, and retries
        // can share a timestamp. Only the UUID fence protects staged reuse.
        return index_cache.with_key_prefix(&format!(
            "fts-build-v1/{}/{}",
            index.index_version, index.minor_version
        ));
    }
    index_cache
}

fn partitioned_fts_payload(index: &IndexMetadata) -> bool {
    index.base_id.is_none()
        && index.local_fragment_aliases.is_empty()
        && index.index_version >= 0
        && super::segment::segment_has_inverted_details(index)
        && index.files.as_ref().is_some_and(|files| {
            files
                .iter()
                .any(|file| file.path == METADATA_FILE && file.size_bytes > 0)
        })
}

enum ScalarCacheScope {
    Mapping,
    SharedFtsPayload(LanceCache),
    PrivateFts,
    UnverifiedFts,
}

/// Compute the policy before looking up a live handle. A same-store hit
/// bypasses rebind, so maintenance and queries must make the same choice.
async fn scalar_cache_scope(
    dataset: &Dataset,
    index: &IndexMetadata,
    resolved: &Option<(Uuid, ResolvedRemapping)>,
    stored: &[IndexMetadata],
) -> Result<ScalarCacheScope> {
    if !super::segment::segment_has_inverted_details(index) {
        return Ok(ScalarCacheScope::Mapping);
    }
    if dataset
        .storage_for_index(index)
        .await?
        .physical_store_id()
        .is_none()
    {
        return Ok(ScalarCacheScope::UnverifiedFts);
    }
    if index.base_id.is_some() {
        return Ok(ScalarCacheScope::Mapping);
    }
    // A transaction's synthetic listing is not evidence of publication.
    let base;
    let stored = if let Some(staged) = &dataset.staged_indices {
        base = super::loading::load_all_indices(&staged.base).await?;
        base.as_slice()
    } else {
        stored
    };
    if let Some(committed) = stored.iter().find(|entry| entry.uuid == index.uuid) {
        if !same_fts_build(index, committed) {
            return Ok(ScalarCacheScope::PrivateFts);
        }
    } else {
        // Whole builds can retry under a caller-supplied UUID. The staged
        // coverage file is the fence checked by execute_segment before it
        // accepts such a UUID. Never seed the published cache without it.
        let receipt = dataset
            .indices_dir()
            .join(index.uuid.to_string())
            .join(super::provenance::STAGED_COVERAGE_FILE);
        match dataset.table_state.storage.exists(&receipt).await {
            Ok(true) => {}
            Ok(false) => return Ok(ScalarCacheScope::PrivateFts),
            Err(error) => {
                log::warn!(
                    "Cannot verify staged FTS receipt for {}: {error}. Isolating its cache.",
                    index.uuid
                );
                return Ok(ScalarCacheScope::PrivateFts);
            }
        }
    }
    let translated = matches!(
        resolved,
        Some((
            _,
            ResolvedRemapping::V0 {
                cache_id: Some(_),
                ..
            } | ResolvedRemapping::V1Translate { .. }
        ))
    );
    if translated
        && index.created_at.is_some()
        && partitioned_fts_payload(index)
        && super::segment::index_is_usable(index)
    {
        // Keep projections and readiness in the mapping-specific container.
        Ok(ScalarCacheScope::SharedFtsPayload(scalar_index_cache(
            dataset, index, &None,
        )))
    } else {
        Ok(ScalarCacheScope::Mapping)
    }
}

// A whole-segment open may come from caller-supplied staged metadata.
// Match the physical build in the pinned listing, ignoring coverage,
// which is allowed to change while the files stay immutable.
fn same_fts_build(index: &IndexMetadata, stored: &IndexMetadata) -> bool {
    stored.uuid == index.uuid
        && stored.base_id == index.base_id
        && stored.local_fragment_aliases == index.local_fragment_aliases
        && stored.fields == index.fields
        && stored.covering_fields == index.covering_fields
        && stored.created_at.map(|t| t.timestamp_millis())
            == index.created_at.map(|t| t.timestamp_millis())
        && stored.index_version == index.index_version
        && stored.minor_version == index.minor_version
        && stored.index_details == index.index_details
        && stored.files == index.files
}

impl ScalarCacheScope {
    fn allows_warm_live_cache_reuse(&self) -> bool {
        !matches!(self, Self::PrivateFts | Self::UnverifiedFts)
    }

    fn bypasses_container_cache(&self) -> bool {
        matches!(self, Self::PrivateFts | Self::UnverifiedFts)
    }

    fn caches(self, mapped: LanceCache) -> (LanceCache, Option<LanceCache>) {
        match self {
            Self::Mapping => (mapped, None),
            Self::SharedFtsPayload(payload) => (mapped, Some(payload)),
            // The session still owns and budgets the entries. Neither another
            // retry nor the eventual committed open can find this reader's keys.
            Self::PrivateFts | Self::UnverifiedFts => {
                (mapped.with_key_prefix(&Uuid::new_v4().to_string()), None)
            }
        }
    }
}

fn prepare_scalar_open_state(
    dataset: &Dataset,
    index: &IndexMetadata,
    resolved: &Option<(Uuid, ResolvedRemapping)>,
    plugin: &dyn ScalarIndexPlugin,
) -> Result<PreparedScalarOpen> {
    let index_cache = scalar_index_cache(dataset, index, resolved);
    let (frag_reuse_index, batch_remapping) =
        match resolved.as_ref().map(|(_, remapping)| remapping) {
            Some(ResolvedRemapping::V0 { remapper, .. }) => (Some(remapper.clone()), None),
            // An untouched segment on a tagged dataset loads the original way,
            // with no remapper; every plugin (including legacy-API-only ones)
            // supports this.
            Some(ResolvedRemapping::V1Identity) => (None, None),
            Some(ResolvedRemapping::V1Translate { remapper, .. }) => (None, Some(remapper.clone())),
            None => (None, None),
        };
    if !index.local_fragment_aliases.is_empty() {
        let Some(details) = index.index_details.as_deref() else {
            return Err(Error::not_supported(format!(
                "Index segment {} stores provisional fragment ids and has no index details",
                index.uuid
            )));
        };
        if !super::frag_reuse_with_stable_row_ids::scalar_details_support_batch_remapping(
            details, plugin,
        ) {
            return Err(Error::not_supported(format!(
                "Index segment {} stores provisional fragment ids, which {} indices do not support",
                index.uuid,
                plugin.name()
            )));
        }
        if dataset.manifest.uses_stable_row_ids()
            && !super::frag_reuse_with_stable_row_ids::index_effective_results_are_row_addrs(index)
        {
            return Err(Error::not_supported(format!(
                "Index segment {} stores logical row ids, and provisional fragment ids cannot retarget those",
                index.uuid
            )));
        }
    }
    let (frag_reuse_index, batch_remapping) = match batch_remapping {
        Some(batch_remapping) => (
            None,
            Some(super::local_fragment_aliases::compose_batch_remapper(
                index,
                batch_remapping,
            )),
        ),
        None => (
            super::local_fragment_aliases::LocalFragmentRemapper::compose(index, frag_reuse_index),
            None,
        ),
    };
    Ok(PreparedScalarOpen {
        index_cache,
        frag_reuse_index,
        batch_remapping,
    })
}

/// [`open_scalar_index`] for a segment the manifest does not list (a staged
/// build being merged): `staged` is its translation plan from
/// [`super::frag_reuse::plan_staged_segments`]. With `None` the segment is
/// looked up in the snapshot plan, which only knows committed segments.
pub(crate) async fn open_scalar_index_with_plan(
    dataset: &Dataset,
    column: &str,
    index: &IndexMetadata,
    staged: Option<&super::frag_reuse::SegmentRemappingPlan>,
    purpose: super::frag_reuse::OpenPurpose,
    metrics: &dyn MetricsCollector,
) -> Result<Arc<dyn ScalarIndex>> {
    let stored = super::loading::load_all_indices(dataset).await?;
    let resolved = super::frag_reuse::open_row_id_remapping_from_metadata(
        dataset, index, &stored, staged, purpose, metrics,
    )
    .await?;
    let scope = scalar_cache_scope(dataset, index, &resolved, &stored).await?;
    let (opened, _) = open_and_load_scalar_index_with_cold_admit(
        dataset,
        column,
        index,
        None,
        resolved,
        scope,
        metrics,
        None,
        || async {},
        |_, _| {},
    )
    .await?;
    Ok(opened)
}

/// These pruning plugins open one file. A known size avoids the HEAD request
/// issued outside the index store's range-read scheduler.
pub(crate) fn fragment_pruning_has_file_size(index: &IndexMetadata) -> bool {
    let Some(plugin) = index.index_details.as_ref().and_then(|details| {
        SCALAR_INDEX_PLUGIN_REGISTRY
            .get_plugin_by_details(details.as_ref())
            .ok()
    }) else {
        return false;
    };
    let filename = match plugin.name() {
        "ZoneMap" => ZONEMAP_INDEX_FILENAME,
        "BloomFilter" => BLOOMFILTER_FILENAME,
        _ => return false,
    };
    index.files.as_ref().is_some_and(|files| {
        files
            .iter()
            .any(|file| file.path == filename && file.size_bytes > 0)
    })
}

/// Open a query-visible segment from a verified listing, reusing the stored
/// snapshot metadata to resolve fragment-reuse translation.
pub(crate) fn open_scalar_index_from_metadata<'a>(
    dataset: &'a Dataset,
    column: &'a str,
    index: &'a IndexMetadata,
    stored: &'a [IndexMetadata],
    plan: Option<&'a SegmentRemappingPlan>,
    shared: Option<&'a IndexReadSchedulers>,
    metrics: &'a dyn MetricsCollector,
) -> futures::future::BoxFuture<'a, Result<Arc<dyn ScalarIndex>>> {
    Box::pin(async move {
        let (opened, _) = open_scalar_index_from_metadata_admitted(
            dataset,
            column,
            index,
            stored,
            plan,
            shared,
            metrics,
            || async {},
            |_, _| {},
        )
        .await?;
        Ok(opened)
    })
}

pub(crate) fn open_scalar_index_for_pruning<'a>(
    dataset: &'a Dataset,
    column: &'a str,
    index: &'a IndexMetadata,
    stored: &'a [IndexMetadata],
    plan: Option<&'a SegmentRemappingPlan>,
    shared: Option<&'a IndexReadSchedulers>,
) -> futures::future::BoxFuture<'a, Result<Arc<dyn ScalarIndex>>> {
    open_scalar_index_from_metadata(
        dataset,
        column,
        index,
        stored,
        plan,
        shared,
        &NoOpMetricsCollector,
    )
}

async fn try_warm_cached_scalar_index(
    dataset: &Dataset,
    index: &IndexMetadata,
    index_cache: &lance_core::cache::LanceCache,
) -> Result<Option<Arc<dyn ScalarIndex>>> {
    if index_cache.capacity_bytes() == Some(0) {
        return Ok(None);
    }
    let Some(entry) = index_cache.get_unsized_with_key(&ScalarIndexCacheKey).await else {
        return Ok(None);
    };
    if !entry.has_live_index() {
        return Ok(None);
    }
    let index_dir = dataset
        .indice_files_dir(index)?
        .join(index.uuid.to_string());
    let storage = dataset.storage_for_index(index).await?;
    let format_version = crate::dataset::index::dataset_format_version(dataset);
    let metadata_cache: &lance_core::cache::LanceCache = &dataset.table_state.metadata_cache;
    Ok(entry.live_index_for_lance_store(
        &storage,
        &index_dir,
        metadata_cache,
        format_version,
        index_cache,
    ))
}

/// Like [`open_scalar_index_from_metadata`], but gates cold cache misses with
/// `admit_cold_load` and passes the decoded index to `on_cold_loaded` before
/// returning the guard alongside the opened handle so callers can hold the
/// admission until the handle is dropped. Warm `LanceCache` hits bypass
/// `admit_cold_load` and return `None` for the guard.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn open_scalar_index_from_metadata_admitted<G, F, Fut, R>(
    dataset: &Dataset,
    column: &str,
    index: &IndexMetadata,
    stored: &[IndexMetadata],
    plan: Option<&SegmentRemappingPlan>,
    shared: Option<&IndexReadSchedulers>,
    metrics: &dyn MetricsCollector,
    admit_cold_load: F,
    on_cold_loaded: R,
) -> Result<(Arc<dyn ScalarIndex>, Option<G>)>
where
    G: Send + 'static,
    F: Fn() -> Fut + Send + Sync,
    Fut: std::future::Future<Output = G> + Send,
    R: Fn(&mut G, &dyn ScalarIndex) + Send + Sync,
{
    let resolved = super::frag_reuse::open_row_id_remapping_from_metadata(
        dataset,
        index,
        stored,
        plan,
        super::frag_reuse::OpenPurpose::Query,
        metrics,
    )
    .await?;
    let scope = scalar_cache_scope(dataset, index, &resolved, stored).await?;
    open_and_load_scalar_index_with_cold_admit(
        dataset,
        column,
        index,
        None,
        resolved,
        scope,
        metrics,
        shared,
        admit_cold_load,
        on_cold_loaded,
    )
    .await
}

// Only used to verify legacy JSON coverage without fragment reuse.
// FTS opens need the stored listing to choose their payload and footer scopes.
pub(super) async fn open_scalar_index_with_remapping(
    dataset: &Dataset,
    column: &str,
    index: &IndexMetadata,
    resolved: Option<(Uuid, ResolvedRemapping)>,
    metrics: &dyn MetricsCollector,
) -> Result<Arc<dyn ScalarIndex>> {
    let (opened, _) = open_and_load_scalar_index_with_cold_admit(
        dataset,
        column,
        index,
        None,
        resolved,
        ScalarCacheScope::Mapping,
        metrics,
        None,
        || async {},
        |_, _| {},
    )
    .await?;
    Ok(opened)
}

/// Open a scalar index segment once without admitting its handle, partitions,
/// or dictionary into `dataset.index_cache`. Used by background remap so
/// remapping many segments does not pollute or bloat foreground query caches.
pub(crate) async fn open_scalar_index_without_cache_admission(
    dataset: &Dataset,
    column: &str,
    index: &IndexMetadata,
    metrics: &dyn MetricsCollector,
) -> Result<Arc<dyn ScalarIndex>> {
    let resolved = super::frag_reuse::open_row_id_remapping_with_plan(
        dataset,
        index,
        None,
        super::frag_reuse::OpenPurpose::Query,
        metrics,
    )
    .await?;
    let store = LanceIndexStore::from_dataset_for_existing(dataset, index).await?;
    let index_store = Arc::new(store);

    let mut index_details = fetch_index_details(dataset, column, index).await?;
    if list_element::is_list_element(&index_details) {
        index_details = list_element::details_for_open(dataset.schema(), index, index_details)?;
    }
    let plugin = SCALAR_INDEX_PLUGIN_REGISTRY.get_plugin_by_details(index_details.as_ref())?;

    let PreparedScalarOpen {
        frag_reuse_index,
        batch_remapping,
        ..
    } = prepare_scalar_open_state(dataset, index, &resolved, plugin)?;

    if index_details.type_url.ends_with("LabelListIndexDetails") {
        validate_label_list_index_compatibility(dataset, index, index_store.as_ref()).await?;
    }

    let index_version = u32::try_from(index.index_version).unwrap_or(0);
    let no_cache = lance_core::cache::LanceCache::no_cache();

    let open = || {
        let index_store = index_store.clone();
        let batch_remapping = batch_remapping.clone();
        let frag_reuse_index = frag_reuse_index.clone();
        let index_details = &index_details;
        let no_cache = &no_cache;
        async move {
            match batch_remapping {
                Some(remapping) => {
                    plugin
                        .load_index_with_remapping(
                            index_store,
                            index_details,
                            index_version,
                            Some(remapping),
                            no_cache,
                        )
                        .await
                }
                None => {
                    plugin
                        .load_index(
                            index_store,
                            index_details,
                            index_version,
                            frag_reuse_index,
                            no_cache,
                        )
                        .await
                }
            }
        }
    };
    let opened = if index_details.type_url.rsplit('.').next() == Some("InvertedIndexDetails") {
        lance_index::scalar::inverted::open_with_fts_remap_budget(open).await?
    } else {
        open().await?
    };

    tracing::info!(
        target: TRACE_IO_EVENTS,
        index_uuid = %index.uuid,
        r#type = IO_TYPE_OPEN_SCALAR,
        index_type = opened.index_type().to_string()
    );
    metrics.record_index_load();
    Ok(opened)
}

#[allow(clippy::too_many_arguments)]
async fn open_and_load_scalar_index_with_cold_admit<G, F, Fut, R>(
    dataset: &Dataset,
    column: &str,
    index: &IndexMetadata,
    preloaded_details: Option<Arc<prost_types::Any>>,
    resolved: Option<(Uuid, ResolvedRemapping)>,
    mut scope: ScalarCacheScope,
    metrics: &dyn MetricsCollector,
    shared: Option<&IndexReadSchedulers>,
    admit_cold_load: F,
    on_cold_loaded: R,
) -> Result<(Arc<dyn ScalarIndex>, Option<G>)>
where
    G: Send + 'static,
    F: Fn() -> Fut + Send + Sync,
    Fut: std::future::Future<Output = G> + Send,
    R: Fn(&mut G, &dyn ScalarIndex) + Send + Sync,
{
    let mut index_details = match preloaded_details {
        Some(details) => details,
        None => fetch_index_details(dataset, column, index).await?,
    };
    if list_element::is_list_element(&index_details) {
        index_details = list_element::details_for_open(dataset.schema(), index, index_details)?;
    }
    let plugin = SCALAR_INDEX_PLUGIN_REGISTRY.get_plugin_by_details(index_details.as_ref())?;
    if !matches!(scope, ScalarCacheScope::UnverifiedFts)
        && plugin.name() == "Inverted"
        && dataset
            .storage_for_index(index)
            .await?
            .physical_store_id()
            .is_none()
    {
        scope = ScalarCacheScope::UnverifiedFts;
    }

    let PreparedScalarOpen {
        index_cache,
        frag_reuse_index,
        batch_remapping,
    } = prepare_scalar_open_state(dataset, index, &resolved, plugin)?;
    let allows_warm_reuse = scope.allows_warm_live_cache_reuse();
    let bypasses_container_cache = scope.bypasses_container_cache();
    let index_store_opt_scope = matches!(
        scope,
        ScalarCacheScope::PrivateFts | ScalarCacheScope::UnverifiedFts
    );
    let (index_cache, payload) = scope.caches(index_cache);

    // Warm fast path: if this plugin stores its live handle under
    // `ScalarIndexCacheKey` (or batch remapping always routes through
    // `single_flight_store_bound_open_with_snapshot`), reuse an active handle
    // bound to the same storage, directory, format version, metadata cache,
    // and index cache handle before constructing a fresh `LanceIndexStore`.
    if allows_warm_reuse
        && (batch_remapping.is_some() || plugin.supports_live_cache_reuse())
        && let Some(opened) = try_warm_cached_scalar_index(dataset, index, &index_cache).await?
        && !list_element::has_other_key_names(opened.as_ref(), &index_details)
    {
        if let Some(expected_row_addr) = opened_index_expected_row_addr_domain(index)
            && opened.results_are_row_addresses() != expected_row_addr
        {
            return Err(Error::corrupt_file_named(
                &format!("_indices/{}", index.uuid),
                format!(
                    "cached index segment {} reports results_are_row_addresses={} but metadata declares {}",
                    index.uuid,
                    opened.results_are_row_addresses(),
                    expected_row_addr,
                ),
            ));
        }
        let opened = maybe_wrap_non_nullable_label_list(dataset, index, &index_details, opened);
        return Ok((opened, None));
    }

    let index_store = Arc::new(if index_store_opt_scope {
        inverted::uncached_fts_store(dataset, index, shared).await?
    } else {
        open_index_store(dataset, index, shared).await?
    });
    let index_uuid = index.uuid;
    let guard_slot: std::sync::Mutex<Option<G>> = std::sync::Mutex::new(None);
    let guard_slot_ref = &guard_slot;
    let admit_cold_load = &admit_cold_load;
    let on_cold_loaded = &on_cold_loaded;

    // Runs only on a cold miss, and at most once even under concurrent opens
    // (the plugin coalesces). The compat check lives here because a warm hit was
    // already validated this session, saving the extra `open_index_file` IOP.
    let make_load = || -> ScalarIndexLoad<'_> {
        let index_store = index_store.clone();
        let batch_remapping = batch_remapping.clone();
        let frag_reuse_index = frag_reuse_index.clone();
        let index_cache = payload.as_ref().unwrap_or(&index_cache).clone();
        let index_details = index_details.clone();
        Box::pin(async move {
            // Release any prior guard before acquiring a fresh admission (e.g.
            // on a list-element rename reload) so we never double-hold a slot.
            {
                let _ = guard_slot_ref.lock().unwrap().take();
            }
            let mut guard = admit_cold_load().await;

            if index_details.type_url.ends_with("LabelListIndexDetails") {
                validate_label_list_index_compatibility(dataset, index, index_store.as_ref())
                    .await?;
            }

            let index_version = u32::try_from(index.index_version).unwrap_or(0);

            let index = match batch_remapping {
                Some(remapping) => {
                    plugin
                        .load_index_with_remapping(
                            index_store,
                            &index_details,
                            index_version,
                            Some(remapping),
                            &index_cache,
                        )
                        .await?
                }
                None => {
                    plugin
                        .load_index(
                            index_store,
                            &index_details,
                            index_version,
                            frag_reuse_index,
                            &index_cache,
                        )
                        .await?
                }
            };

            on_cold_loaded(&mut guard, index.as_ref());
            *guard_slot_ref.lock().unwrap() = Some(guard);

            tracing::info!(target: TRACE_IO_EVENTS, index_uuid = %index_uuid, r#type = IO_TYPE_OPEN_SCALAR, index_type = index.index_type().to_string());
            metrics.record_index_load();
            Ok(index)
        })
    };

    let opened = if bypasses_container_cache {
        make_load().await?
    } else if let Some(payload) = payload.as_ref() {
        open_cached_fts(
            index_store.clone(),
            &index_cache,
            make_load(),
            frag_reuse_index.clone(),
            batch_remapping.clone(),
            payload,
        )
        .await?
    } else if let Some(batch_remapping) = batch_remapping.clone() {
        let rebind_store = index_store.clone();
        let rebind_cache = index_cache.clone();
        lance_index::scalar::registry::single_flight_store_bound_open_with_snapshot(
            index_store.clone(),
            &index_cache,
            make_load(),
            move |index| async move {
                plugin.rebind_with_remapping_and_cache(
                    index.as_ref(),
                    rebind_store,
                    Some(batch_remapping),
                    &rebind_cache,
                )
            },
            |index| plugin.cache_snapshot(index),
        )
        .await?
    } else {
        plugin
            .get_or_insert_in_cache(
                index_store.clone(),
                frag_reuse_index.clone(),
                &index_cache,
                make_load(),
            )
            .await?
    };
    // A list-element index cached before a rename reads its keys by their old
    // names. Searching does not use them, but updating does, so load it again.
    if list_element::has_other_key_names(opened.as_ref(), &index_details) {
        let reloaded = make_load().await?;
        let guard = guard_slot.into_inner().unwrap();
        return Ok((reloaded, guard));
    }
    let guard = guard_slot.into_inner().unwrap();
    let opened = maybe_wrap_non_nullable_label_list(dataset, index, &index_details, opened);
    Ok((opened, guard))
}

async fn open_cached_fts(
    store: Arc<dyn IndexStore>,
    container: &LanceCache,
    load: ScalarIndexLoad<'_>,
    remapper: Option<Arc<dyn lance_index::scalar::RowIdRemapper>>,
    batch: Option<Arc<dyn lance_index::scalar::BatchRowIdRemapper>>,
    payload: &LanceCache,
) -> Result<Arc<dyn ScalarIndex>> {
    lance_index::scalar::registry::single_flight_store_bound_open_with_snapshot(
        store.clone(),
        container,
        load,
        move |cached| async move {
            InvertedIndexPlugin.rebind_cached_index(
                cached.as_ref(),
                store,
                remapper,
                batch,
                payload,
            )
        },
        |cached| InvertedIndexPlugin.cache_snapshot(cached),
    )
    .await
}

fn partition_scope_cache_prefix(partition_ids: &[u64]) -> String {
    use std::fmt::Write;
    let mut prefix = String::from("fts-parts:");
    for (idx, part_id) in partition_ids.iter().enumerate() {
        if idx > 0 {
            prefix.push(',');
        }
        write!(&mut prefix, "{part_id}").expect("writing to a String cannot fail");
    }
    prefix
}

/// Open a selected native FTS segment with the same admission context that
/// will prepare and score its cursor page. The caller supplies the committed
/// segment chosen by query planning for this pinned dataset.
#[doc(hidden)]
pub async fn open_inverted_index_admitted(
    dataset: &Dataset,
    column: &str,
    segment: &IndexMetadata,
    memory: Arc<FtsSearchMemory>,
) -> Result<Arc<InvertedIndex>> {
    AdmittedFtsSnapshot::open(dataset, memory)
        .await?
        .open_segment(column, segment)
        .await
}

/// A query-owned view of the raw index listing of an already-open dataset.
/// Reuse it across the segments and columns that contribute to one FTS query.
#[doc(hidden)]
pub struct AdmittedFtsSnapshot<'a> {
    dataset: &'a Dataset,
    memory: Arc<FtsSearchMemory>,
    indices: lance_table_runtime::AdmittedIndexSection,
    live_fragments: Cow<'a, roaring::RoaringBitmap>,
}

/// The complete selected segment roster for one column of a pinned snapshot.
#[doc(hidden)]
pub struct AdmittedFtsColumn {
    segments: Vec<IndexMetadata>,
    field_id: i32,
    canonical_path: String,
    snapshot_uri: String,
    snapshot_etag: Option<String>,
    snapshot_version: u64,
    memory: std::sync::Weak<FtsSearchMemory>,
    _memory: datafusion::execution::memory_pool::MemoryReservation,
}

impl AdmittedFtsColumn {
    pub fn segments(&self) -> &[IndexMetadata] {
        &self.segments
    }

    pub fn field_id(&self) -> i32 {
        self.field_id
    }

    pub fn canonical_path(&self) -> &str {
        &self.canonical_path
    }

    pub(super) fn belongs_to(&self, snapshot: &AdmittedFtsSnapshot<'_>) -> bool {
        self.snapshot_version == snapshot.dataset.version().version
            && self.snapshot_uri == snapshot.dataset.uri()
            && self.snapshot_etag.as_deref()
                == snapshot.dataset.manifest_location().e_tag.as_deref()
            && self.memory.ptr_eq(&Arc::downgrade(&snapshot.memory))
            && !self.segments.is_empty()
    }
}

impl<'a> AdmittedFtsSnapshot<'a> {
    /// Check whether default reads would require a MemWAL merge without
    /// opening its index or materializing unrelated index metadata.
    #[doc(hidden)]
    pub fn has_mem_wal(&self) -> Result<bool> {
        self.indices
            .contains_name(lance_table::system_index::mem_wal::MEM_WAL_INDEX_NAME)
    }

    /// Visit indexed scalar text columns without opening or decoding index
    /// entries. The caller admits any collection it builds from these names.
    #[doc(hidden)]
    pub fn visit_indexed_text_columns(
        &self,
        mut visit: impl FnMut(&str) -> Result<()>,
    ) -> Result<()> {
        for field in &self.dataset.schema().fields {
            if !field.children.is_empty()
                || !matches!(field.logical_type.as_str(), "string" | "large_string")
            {
                continue;
            }
            let mut indexed = false;
            self.indices
                .visit_fts_entries(field.id, is_inverted_details_type, |_, _| {
                    indexed = true;
                    Ok(())
                })?;
            if indexed {
                if field
                    .name
                    .chars()
                    .all(|ch| ch.is_alphanumeric() || ch == '_')
                {
                    visit(&field.name)?;
                } else {
                    let scratch = self.memory.reservation();
                    let bytes = field
                        .name
                        .len()
                        .checked_mul(2)
                        .and_then(|bytes| bytes.checked_add(128))
                        .ok_or_else(|| {
                            Error::backpressure("FTS column path exceeds its size bound")
                        })?;
                    reserve_bytes(Some(&scratch), bytes)?;
                    let formatted =
                        lance_core::datatypes::format_field_path(&[field.name.as_str()]);
                    visit(&formatted)?;
                }
            }
        }
        Ok(())
    }

    /// Verify the manifest generation and admit its raw index section before
    /// selecting or opening native FTS segment files.
    pub async fn open(dataset: &'a Dataset, memory: Arc<FtsSearchMemory>) -> Result<Self> {
        if dataset.staged_indices.is_some()
            || dataset
                .load_all_fragments()
                .await?
                .iter()
                .any(|fragment| fragment.deletion_file.is_some() || !fragment.overlays.is_empty())
        {
            return Err(Error::backpressure(
                "admitted FTS requires committed coverage without overlays or deletions",
            ));
        }
        let live_fragments = dataset.load_fragment_bitmap().await?;
        let snapshot = dataset.manifest();
        let location = dataset.manifest_location();
        if location.version != snapshot.version {
            return Err(Error::backpressure(
                "admitted FTS requires the selected manifest version",
            ));
        }
        let position = snapshot
            .index_section
            .ok_or_else(|| Error::index("dataset snapshot has no index metadata"))?;
        let storage = dataset.storage(None).await?;
        let section = lance_table_runtime::AdmittedIndexSection::open(
            &storage,
            location,
            position,
            memory.as_ref(),
        )
        .await?;
        Ok(Self {
            dataset,
            memory,
            indices: section,
            live_fragments,
        })
    }

    /// Resolve one unambiguous, fully covered native index directly from the
    /// admitted listing. Preserve its committed segment order for scoring.
    pub fn select_column(&self, column: &str) -> Result<AdmittedFtsColumn> {
        self.select_column_sources(column, true)
    }

    /// Resolve disjoint native sources for a column with residual fragments.
    /// At least one native segment supplies the document analyzer.
    #[doc(hidden)]
    pub fn select_column_with_residual(&self, column: &str) -> Result<AdmittedFtsColumn> {
        self.select_column_sources(column, false)
    }

    /// Return the ascending live fragment IDs outside `column`'s committed
    /// disjoint native segments, admitted under the snapshot's search memory.
    #[doc(hidden)]
    pub fn residual_fragment_ids(
        &self,
        column: &AdmittedFtsColumn,
    ) -> Result<lance_index::scalar::inverted::FtsSearchResults<u32>> {
        if !column.belongs_to(self) {
            return Err(Error::invalid_input(
                "admitted FTS column does not belong to this snapshot",
            ));
        }
        self.validate_disjoint_coverage(&column.segments)?;
        let mut residuals = lance_index::scalar::inverted::FtsSearchResults::with_capacity(
            0,
            Some(self.memory.as_ref()),
        )?;
        for frag_id in self.live_fragments.iter() {
            let covered = column.segments.iter().any(|segment| {
                segment
                    .fragment_bitmap
                    .as_ref()
                    .is_some_and(|bitmap| bitmap.contains(frag_id))
            });
            if !covered {
                residuals.push(frag_id)?;
            }
        }
        Ok(residuals)
    }

    fn select_column_sources(&self, column: &str, complete: bool) -> Result<AdmittedFtsColumn> {
        if self.has_mem_wal()? {
            return Err(Error::backpressure(
                "admitted FTS does not support active MemWAL overlays",
            ));
        }
        let memory = self.memory.reservation();
        let etag_len = self
            .dataset
            .manifest_location()
            .e_tag
            .as_ref()
            .map_or(0, String::len);
        let path_bytes = column
            .len()
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(self.dataset.uri().len()))
            .and_then(|bytes| bytes.checked_add(etag_len))
            .and_then(|bytes| bytes.checked_add(384))
            .ok_or_else(|| Error::backpressure("FTS column path exceeds its size bound"))?;
        reserve_bytes(Some(&memory), path_bytes)?;
        let field =
            inverted::resolve_fts_field(self.dataset.schema(), column, DocumentGranularity::Row)?;
        let mut segments = Vec::<IndexMetadata>::new();
        self.indices.visit_fts_entries(
            field.final_field_id,
            is_inverted_details_type,
            |entry, bytes| {
                // Include vector growth with the old and new element storage live.
                let bytes = usize::try_from(bytes)
                    .ok()
                    .and_then(|bytes| bytes.checked_add(4 * size_of::<IndexMetadata>()))
                    .ok_or_else(|| {
                        Error::backpressure("FTS index roster exceeds its size bound")
                    })?;
                reserve_bytes(Some(&memory), bytes)?;
                let stored = self.decode_segment(entry, field.final_field_id)?;
                if segments
                    .first()
                    .is_some_and(|first| stored.name != first.name)
                    || segments.iter().any(|segment| stored.uuid == segment.uuid)
                {
                    return Err(Error::backpressure(
                        "admitted FTS requires a single native index per query column",
                    ));
                }
                segments.push(stored);
                Ok(())
            },
        )?;
        if segments.is_empty() {
            return Err(Error::backpressure(
                "admitted FTS requires a native index for each query column",
            ));
        }
        if complete {
            self.validate_complete_coverage(&segments)?;
        } else {
            let covered = self.validate_disjoint_coverage(&segments)?;
            if covered < self.live_fragments.len() {
                let top_scalar = self
                    .dataset
                    .schema()
                    .fields
                    .iter()
                    .find(|candidate| candidate.id == field.final_field_id)
                    .is_some_and(|candidate| {
                        candidate.children.is_empty()
                            && matches!(candidate.logical_type.as_str(), "string" | "large_string")
                    });
                if !top_scalar {
                    return Err(Error::backpressure(
                        "FTS cursor requires a committed scalar V2.2 residual text source",
                    ));
                }
            }
        }
        Ok(AdmittedFtsColumn {
            segments,
            field_id: field.final_field_id,
            canonical_path: field.canonical_path,
            snapshot_uri: self.dataset.uri().to_owned(),
            snapshot_etag: self.dataset.manifest_location().e_tag.clone(),
            snapshot_version: self.dataset.version().version,
            memory: Arc::downgrade(&self.memory),
            _memory: memory,
        })
    }

    /// Validate the coordinator's indexed-only source assignment for one
    /// column before starting corpus statistics. With disjoint subsets, the
    /// total cardinality proves coverage without allocating a bitmap union.
    pub fn validate_complete_coverage(&self, segments: &[IndexMetadata]) -> Result<()> {
        if self.validate_disjoint_coverage(segments)? != self.live_fragments.len() {
            return Err(Error::backpressure(
                "admitted FTS requires indexed coverage for every pinned fragment",
            ));
        }
        Ok(())
    }

    fn validate_disjoint_coverage(&self, segments: &[IndexMetadata]) -> Result<u64> {
        let live = &self.live_fragments;
        let mut covered = 0_u64;
        for (ordinal, segment) in segments.iter().enumerate() {
            let bitmap = segment.fragment_bitmap.as_ref().ok_or_else(|| {
                Error::backpressure("admitted FTS requires committed fragment coverage")
            })?;
            if bitmap.is_empty()
                || !bitmap.is_subset(live)
                || segments[..ordinal].iter().any(|previous| {
                    previous
                        .fragment_bitmap
                        .as_ref()
                        .is_some_and(|other| !bitmap.is_disjoint(other))
                })
            {
                return Err(Error::backpressure(
                    "admitted FTS requires disjoint live index coverage",
                ));
            }
            covered += bitmap.len();
        }
        Ok(covered)
    }

    /// Admit just the selected committed segment and keep its file roster
    /// charged for as long as the physical index remains live.
    pub async fn open_segment(
        &self,
        column: &str,
        segment: &IndexMetadata,
    ) -> Result<Arc<InvertedIndex>> {
        let coverage = segment.fragment_bitmap.as_ref().ok_or_else(|| {
            Error::backpressure("admitted FTS requires committed fragment coverage")
        })?;
        self.open_index(column, segment.uuid, coverage).await
    }

    /// Bind a subordinate scoring window to the coordinator's selected UUID
    /// and fragment coverage using only the verified raw snapshot listing.
    pub async fn open_index(
        &self,
        column: &str,
        uuid: Uuid,
        expected_coverage: &roaring::RoaringBitmap,
    ) -> Result<Arc<InvertedIndex>> {
        let dataset = self.dataset;
        let (entry, bytes) = self
            .indices
            .fts_entry(uuid)?
            .ok_or_else(|| Error::index(format!("Index {uuid} not found")))?;
        let roster_memory = self.memory.reservation();
        let bytes = usize::try_from(bytes)
            .ok()
            .and_then(|bytes| {
                column
                    .len()
                    .checked_mul(4)
                    .and_then(|path| path.checked_add(256))
                    .and_then(|path| bytes.checked_add(path))
            })
            .ok_or_else(|| Error::backpressure("FTS manifest index workspace exceeds usize"))?;
        reserve_bytes(Some(&roster_memory), bytes)?;
        let field =
            inverted::resolve_fts_field(dataset.schema(), column, DocumentGranularity::Row)?;
        let stored = self.decode_segment(entry, field.final_field_id)?;
        let coverage = stored.fragment_bitmap.as_ref();
        if stored.uuid != uuid
            || coverage != Some(expected_coverage)
            || coverage
                .is_none_or(|bitmap| bitmap.is_empty() || !bitmap.is_subset(&self.live_fragments))
        {
            return Err(Error::backpressure(
                "admitted FTS requires committed coverage without overlays, deletions or remapping",
            ));
        }
        let store = LanceIndexStore::from_dataset_for_existing(dataset, &stored)
            .await?
            .with_payload_read_budget(self.memory.clone())
            .with_admitted_file_roster(roster_memory);
        let cache = lance_core::cache::LanceCache::no_cache();
        let index = InvertedIndex::load(Arc::new(store), None, &cache)
            .in_domain_of_version(stored.index_version as u32)
            .with_row_ids_as_addresses(!dataset.manifest().uses_stable_row_ids())
            .await?;
        if index.params().get_document_granularity() != DocumentGranularity::Row {
            return Err(Error::backpressure("admitted FTS requires row documents"));
        }
        Ok(index)
    }

    fn decode_segment(&self, entry: &[u8], field_id: i32) -> Result<IndexMetadata> {
        let proto = lance_table::format::pb::IndexMetadata::decode(entry)?;
        if proto.base_id.is_some()
            || !proto.local_fragment_aliases.is_empty()
            || !proto.covering_fields.is_empty()
        {
            return Err(Error::backpressure(
                "admitted FTS requires primary-base index files with native row addresses and no covering fields",
            ));
        }
        let stored = IndexMetadata::from_manifest_proto(
            proto,
            CoveringContract::of(self.dataset.manifest()),
        )?;
        let valid_domain = matches!(stored.index_version, 0..=4)
            && (stored.results_are_row_addrs() || !self.dataset.manifest().uses_stable_row_ids());
        if input_field_ids(&stored)?.as_ref() != [field_id]
            || !stored
                .index_details
                .as_ref()
                .is_some_and(|details| is_inverted_details_type(&details.type_url) && valid_domain)
        {
            return Err(Error::backpressure(
                "admitted FTS requires a native row-address index for the requested field",
            ));
        }
        Ok(stored)
    }
}

/// Open a committed FTS [`InvertedIndex`] segment for query execution,
/// optionally restricted to an explicit non-empty subset of physical
/// `InvertedPartition` IDs.
///
/// The segment UUID is always resolved against the dataset's query-visible
/// index listing (`OpenPurpose::Query`) before checking any cache or opening
/// remappers. When `partition_ids` is `None`, opens the whole segment through
/// the standard scalar-index path.
///
/// When `partition_ids` is `Some`, duplicate IDs are deduplicated and sorted
/// ascending. The scoped container handle is cached under an isolated
/// partition-set key while sharing per-partition `part-{id}` posting and
/// document cache entries with whole-segment opens and prewarm.
pub async fn open_inverted_index_partitions(
    dataset: &Dataset,
    column: &str,
    uuid: &Uuid,
    partition_ids: Option<&[u64]>,
    metrics: &dyn MetricsCollector,
) -> Result<Arc<InvertedIndex>> {
    let index = dataset
        .load_index_with_purpose(uuid, super::frag_reuse::OpenPurpose::Query)
        .await?
        .ok_or_else(|| Error::index(format!("Index {uuid} not found")))?;

    let field = inverted::resolve_fts_field(
        dataset.schema(),
        column,
        lance_index::scalar::inverted::DocumentGranularity::Row,
    )?;
    let inputs = input_field_ids(&index)?;
    if inputs.as_ref() != [field.final_field_id] {
        return Err(Error::invalid_input(format!(
            "Requested FTS segment {uuid} from index '{}' does not index column '{column}' \
             (field {}); indexed input fields are {inputs:?}",
            index.name, field.final_field_id
        )));
    }

    let index_details = fetch_index_details(dataset, &field.canonical_path, &index).await?;
    if !is_inverted_details_type(&index_details.type_url) {
        return Err(Error::invalid_input(format!(
            "Index for column {column} and segment {uuid} is not an inverted index (details type {})",
            index_details.type_url
        )));
    }

    let stored = super::loading::load_all_indices(dataset).await?;
    let Some(raw_ids) = partition_ids else {
        let resolved = super::frag_reuse::open_row_id_remapping_from_metadata(
            dataset,
            &index,
            &stored,
            None,
            super::frag_reuse::OpenPurpose::Query,
            metrics,
        )
        .await?;
        let scope = scalar_cache_scope(dataset, &index, &resolved, &stored).await?;
        let (opened, _) = open_and_load_scalar_index_with_cold_admit(
            dataset,
            &field.canonical_path,
            &index,
            Some(index_details),
            resolved,
            scope,
            metrics,
            None,
            || async {},
            |_, _| {},
        )
        .await?;
        return lance_index::scalar::downcast_scalar_index::<InvertedIndex>(opened).map_err(|_| {
            Error::invalid_input(format!(
                "Index for column {} and segment {} is not an inverted index",
                column, uuid
            ))
        });
    };

    if raw_ids.is_empty() {
        return Err(Error::invalid_input(format!(
            "partition-scoped FTS open for segment {uuid} requires at least one partition ID"
        )));
    }
    let mut sorted_ids = raw_ids.to_vec();
    sorted_ids.sort_unstable();
    sorted_ids.dedup();

    let resolved = super::frag_reuse::open_row_id_remapping_from_metadata(
        dataset,
        &index,
        &stored,
        None,
        super::frag_reuse::OpenPurpose::Query,
        metrics,
    )
    .await?;

    let scope = scalar_cache_scope(dataset, &index, &resolved, &stored).await?;
    let allows_warm_reuse = scope.allows_warm_live_cache_reuse();
    let bypasses_container_cache = scope.bypasses_container_cache();
    let uncached_store = matches!(
        scope,
        ScalarCacheScope::PrivateFts | ScalarCacheScope::UnverifiedFts
    );
    let PreparedScalarOpen {
        index_cache: segment_cache,
        frag_reuse_index,
        batch_remapping,
    } = prepare_scalar_open_state(dataset, &index, &resolved, &InvertedIndexPlugin)?;
    let (segment_cache, payload) = scope.caches(segment_cache);
    let scoped_container_cache =
        segment_cache.with_key_prefix(&partition_scope_cache_prefix(&sorted_ids));
    let segment_cache = payload.unwrap_or(segment_cache);

    if allows_warm_reuse
        && let Some(opened) =
            try_warm_cached_scalar_index(dataset, &index, &scoped_container_cache).await?
    {
        return lance_index::scalar::downcast_scalar_index::<InvertedIndex>(opened).map_err(|_| {
            Error::internal(format!(
                "cached partition-scoped FTS index for segment {uuid} has an unexpected type"
            ))
        });
    }

    let index_store = Arc::new(if uncached_store {
        inverted::uncached_fts_store(dataset, &index, None).await?
    } else {
        open_index_store(dataset, &index, None).await?
    });

    let index_uuid = index.uuid;
    let index_version = u32::try_from(index.index_version).unwrap_or(0);
    let sorted_ids_arc: Arc<[u64]> = Arc::from(sorted_ids.into_boxed_slice());

    let load_store = index_store.clone();
    let load_frag_reuse = frag_reuse_index.clone();
    let load_batch = batch_remapping.clone();
    let load_segment_cache = segment_cache.clone();
    let load: ScalarIndexLoad<'_> = Box::pin(async move {
        let loaded = InvertedIndexPlugin
            .load_index_partitions(
                load_store,
                &index_details,
                index_version,
                load_frag_reuse,
                load_batch,
                sorted_ids_arc,
                &load_segment_cache,
            )
            .await?;
        tracing::info!(
            target: TRACE_IO_EVENTS,
            index_uuid = %index_uuid,
            r#type = IO_TYPE_OPEN_SCALAR,
            index_type = loaded.index_type().to_string()
        );
        metrics.record_index_load();
        Ok(loaded as Arc<dyn ScalarIndex>)
    });

    let opened = if bypasses_container_cache {
        load.await?
    } else {
        open_cached_fts(
            index_store,
            &scoped_container_cache,
            load,
            frag_reuse_index,
            batch_remapping,
            &segment_cache,
        )
        .await?
    };

    lance_index::scalar::downcast_scalar_index::<InvertedIndex>(opened).map_err(|_| {
        Error::internal(format!(
            "cached partition-scoped FTS index for segment {uuid} has an unexpected type"
        ))
    })
}

pub(crate) async fn cached_scalar_index_container(
    dataset: &Dataset,
    uuid: &Uuid,
) -> Option<Arc<dyn ScalarIndex>> {
    let metadata = dataset.load_indices().await.ok()?;
    let index = metadata.iter().find(|idx| idx.uuid == *uuid)?;
    let resolved = super::frag_reuse::open_row_id_remapping(dataset, index, &NoOpMetricsCollector)
        .await
        .ok()?;
    let index_cache = scalar_index_cache(dataset, index, &resolved);
    index_cache
        .get_unsized_with_key(&ScalarIndexCacheKey)
        .await
        .map(|entry| entry.index())
}

pub(crate) async fn infer_scalar_index_details(
    dataset: &Dataset,
    column: &str,
    index: &IndexMetadata,
) -> Result<Arc<prost_types::Any>> {
    let type_key = crate::session::index_caches::ScalarIndexDetailsKey { uuid: &index.uuid };
    if let Some(index_details) = dataset.index_cache.get_with_key(&type_key).await {
        return Ok(index_details.0.clone());
    }

    let index_dir = dataset
        .indice_files_dir(index)?
        .join(index.uuid.to_string());
    let col = index
        .keyed_field()
        .and_then(|id| dataset.schema().field_by_id(id))
        .or_else(|| dataset.schema().field(column))
        .ok_or_else(|| {
            Error::internal(format!(
                "Index refers to column {} which does not exist in dataset schema",
                column
            ))
        })?;

    let storage = dataset.storage_for_index(index).await?;
    let has_index_file = |file_name: &'static str| {
        let index_dir = index_dir.clone();
        let storage = &storage;
        async move {
            if let Some(files) = index.files.as_ref()
                && !files.is_empty()
            {
                return Ok::<bool, Error>(files.iter().any(|f| f.path == file_name));
            }
            storage
                .exists(&index_dir.join(file_name))
                .await
                .map_err(Into::into)
        }
    };

    let index_details = if has_index_file(METADATA_FILE).await? {
        // Fall back to defaults if metadata cannot be read.
        let details = infer_inverted_index_details(dataset, index, InvertedIndexDetails::default())
            .await
            .unwrap_or_default();
        prost_types::Any::from_msg(&details).unwrap()
    } else if has_index_file(INVERT_LIST_FILE).await? {
        prost_types::Any::from_msg(&InvertedIndexDetails::default()).unwrap()
    } else if let DataType::List(_) | DataType::LargeList(_) = col.data_type() {
        prost_types::Any::from_msg(&LabelListIndexDetails::default()).unwrap()
    } else if has_index_file(BITMAP_LOOKUP_NAME).await? {
        prost_types::Any::from_msg(&BitmapIndexDetails::default()).unwrap()
    } else if has_index_file(BTREE_LOOKUP_NAME).await? {
        prost_types::Any::from_msg(&BTreeIndexDetails::default()).unwrap()
    } else if has_index_file(ZONEMAP_INDEX_FILENAME).await? {
        prost_types::Any::from_msg(&ZoneMapIndexDetails::default()).unwrap()
    } else if has_index_file(BLOOMFILTER_FILENAME).await? {
        prost_types::Any::from_msg(&BloomFilterIndexDetails::default()).unwrap()
    } else if has_index_file(POSTINGS_FILENAME).await? {
        prost_types::Any::from_msg(&NGramIndexDetails::default()).unwrap()
    } else if has_index_file("signatures.lance").await? || has_index_file("bands.lance").await? {
        prost_types::Any::from_msg(&MinHashLshIndexDetails::default()).unwrap()
    } else if index
        .files
        .as_ref()
        .is_some_and(|files| files.iter().any(|f| f.path.ends_with("_fm.lance")))
        || has_index_file("part_0_fm.lance").await?
    {
        prost_types::Any::from_msg(&FmIndexDetails::default()).unwrap()
    } else if has_index_file("nulls.lance").await? {
        prost_types::Any::from_msg(&RTreeIndexDetails::default()).unwrap()
    } else {
        let mut matched = None;
        for plugin in SCALAR_INDEX_PLUGIN_REGISTRY.plugins() {
            if let Some((marker_file, default_details)) = plugin.legacy_index_file_marker()
                && has_index_file(marker_file).await?
            {
                matched = Some(default_details);
                break;
            }
        }
        matched
            .unwrap_or_else(|| prost_types::Any::from_msg(&BTreeIndexDetails::default()).unwrap())
    };

    let index_details = Arc::new(index_details);
    let prost_any = Arc::new(ProstAny(index_details.clone()));

    dataset
        .index_cache
        .insert_with_key(&type_key, prost_any)
        .await;
    Ok(index_details)
}

pub fn index_matches_criteria(
    index: &IndexMetadata,
    criteria: &IndexCriteria,
    fields: &[&Field],
    has_multiple_indices: bool,
    schema: &lance_core::datatypes::Schema,
) -> Result<bool> {
    if let Some(name) = &criteria.has_name
        && &index.name != name
    {
        return Ok(false);
    }

    if let Some(for_column) = criteria.for_column {
        // Carried columns and additional dependencies do not add query inputs.
        // An index whose declaration does not resolve answers for no column.
        if !input_field_ids(index).is_ok_and(|inputs| inputs.len() == 1) {
            return Ok(false);
        }
        if fields.len() != 1 {
            // Callers must resolve `fields` from the query inputs alone. A caller
            // that passes all of `index.fields` -- dependencies included --
            // lands here for every covered index and silently gets "no match"
            // rather than an error, which is how `describe_indices` came to omit
            // them.
            return Ok(false);
        }
        let is_fts_index = index
            .index_details
            .as_ref()
            .is_some_and(|details| is_inverted_details_type(&details.type_url));
        if criteria.must_support_fts && is_fts_index {
            let requested_granularity = criteria
                .fts_document_granularity
                .unwrap_or(lance_index::scalar::inverted::DocumentGranularity::Row);
            let requested = inverted::resolve_fts_field(schema, for_column, requested_granularity)?;
            if index.fields[0] != requested.final_field_id {
                return Ok(false);
            }
            let Some(details_any) = index.index_details.as_ref() else {
                return Ok(false);
            };
            let details =
                InvertedIndexDetails::decode(details_any.value.as_slice()).map_err(|err| {
                    Error::io(format!(
                        "failed to decode InvertedIndexDetails payload: {err}"
                    ))
                })?;
            let details = inverted::normalize_inverted_details(index, details)?;
            let stored_granularity = lance_index::scalar::inverted::DocumentGranularity::try_from(
                details.document_granularity,
            )?;
            if stored_granularity != requested_granularity {
                return Ok(false);
            }
        } else {
            let field = fields[0];
            // Build the full field path for nested fields
            let field_path = if let Some(ancestors) = schema.field_ancestry_by_id(field.id) {
                let field_refs: Vec<&str> = ancestors.iter().map(|f| f.name.as_str()).collect();
                lance_core::datatypes::format_field_path(&field_refs)
            } else {
                field.name.clone()
            };
            if for_column != field_path {
                return Ok(false);
            }
        }
    }

    let index_details = index.index_details.clone().map(IndexDetails);
    let Some(index_details) = index_details else {
        if has_multiple_indices {
            return Err(Error::invalid_input_source(format!(
                "An index {} on the field with id {} co-exists with other indices on the same column but was written with an older Lance version, and this is not supported.  Please retrain this index.",
                index.name,
                index.fields.first().unwrap_or(&0),
            ).into()));
        }

        // An index on a list column written before index details were stored
        // can be a LABEL_LIST index, which answers list membership and not
        // equality on the whole list, so it cannot serve an exact equality join.
        if criteria.must_support_exact_equality
            && fields.iter().any(|field| {
                matches!(
                    field.data_type(),
                    DataType::List(_) | DataType::LargeList(_)
                )
            })
        {
            return Ok(false);
        }

        // If we don't have details then allow it for backwards compatibility
        return Ok(true);
    };

    // Only apply scalar-specific checks to scalar indices
    if !index_details.is_vector() {
        if criteria.must_support_fts && !index_details.supports_fts() {
            return Ok(false);
        }
        if criteria.must_support_minhash && !index_details.supports_minhash() {
            return Ok(false);
        }

        // We should not use FTS / NGram indices for exact equality queries
        // (i.e. merge insert with a join on the indexed column)
        if criteria.must_support_exact_equality {
            let plugin = index_details.get_plugin()?;
            if !plugin.provides_exact_answer() {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Initialize a scalar index from a source dataset
pub async fn initialize_scalar_index(
    target_dataset: &mut Dataset,
    source_dataset: &Dataset,
    source_index: &IndexMetadata,
    field_names: &[&str],
) -> Result<()> {
    if field_names.is_empty() || field_names.len() > 1 {
        return Err(Error::index(format!(
            "Unsupported fields for scalar index: {:?}",
            field_names
        )));
    }

    // Scalar indices currently support only single fields, use the first one
    let column_name = field_names[0];

    let source_scalar_index = source_dataset
        .open_scalar_index(column_name, &source_index.uuid, &NoOpMetricsCollector)
        .await?;

    let params = source_scalar_index.derive_index_params()?;
    let index_type = source_scalar_index.index_type();

    // For Inverted index, we need to parse the params JSON and create InvertedIndexParams
    if index_type == IndexType::Inverted {
        // Extract the JSON string from ScalarIndexParams
        let params_json = params
            .params
            .as_ref()
            .ok_or_else(|| Error::index("Inverted index params missing".to_string()))?;

        // Parse the JSON into InvertedIndexParams
        let inverted_params: InvertedIndexParams = serde_json::from_str(params_json)?;
        let resolved = inverted::resolve_fts_field_by_id(
            target_dataset.schema(),
            *source_index.fields.first().ok_or_else(|| {
                Error::index("Inverted index metadata has no indexed field".to_string())
            })?,
            inverted_params.get_document_granularity(),
        )?;

        CreateIndexBuilder::new(
            target_dataset,
            &[&resolved.canonical_path],
            index_type,
            &inverted_params,
        )
        .name(source_index.name.clone())
        .copy_of_existing()
        .await?;
    } else {
        target_dataset
            .create_index(
                &[column_name],
                index_type,
                Some(source_index.name.clone()),
                &params,
                false,
            )
            .await?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    use super::*;
    use crate::dataset::Dataset;
    use arrow::{
        array::AsArray,
        datatypes::{Int32Type, UInt64Type},
    };
    use arrow_schema::DataType;
    use futures::TryStreamExt;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_core::{datatypes::Field, utils::address::RowAddress};
    use lance_datagen::array;
    use lance_index::pb::VectorIndexDetails;
    use lance_index::{IndexType, optimize::OptimizeOptions};
    use lance_index::{
        pbold::NGramIndexDetails,
        scalar::{BuiltinIndexType, ScalarIndexParams},
    };

    fn make_index_metadata(
        name: &str,
        field_id: i32,
        index_type: Option<IndexType>,
    ) -> lance_table::format::IndexMetadata {
        let index_details = index_type
            .map(|index_type| match index_type {
                IndexType::BTree => {
                    prost_types::Any::from_msg(&BTreeIndexDetails::default()).unwrap()
                }
                IndexType::Inverted => {
                    prost_types::Any::from_msg(&InvertedIndexDetails::default()).unwrap()
                }
                IndexType::NGram => {
                    prost_types::Any::from_msg(&NGramIndexDetails::default()).unwrap()
                }
                IndexType::Vector => {
                    prost_types::Any::from_msg(&VectorIndexDetails::default()).unwrap()
                }
                _ => {
                    unimplemented!("unsupported index type: {}", index_type)
                }
            })
            .map(Arc::new);
        lance_table::format::IndexMetadata {
            uuid: uuid::Uuid::new_v4(),
            name: name.to_string(),
            fields: vec![field_id],
            covering_fields: vec![],
            dataset_version: 1,
            fragment_bitmap: None,
            index_details,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        }
    }

    #[test]
    fn staged_fts_payload_requires_the_committed_build() {
        let mut segment = make_index_metadata("text_idx", 0, Some(IndexType::Inverted));
        segment.created_at = Some(chrono::Utc::now());
        segment.files = Some(vec![lance_table::format::IndexFile {
            path: METADATA_FILE.into(),
            size_bytes: 100,
            file_metadata_size_bytes: None,
        }]);
        let stored = segment.clone();
        segment.fragment_bitmap = Some([10_u32, 11].into_iter().collect());
        assert!(same_fts_build(&segment, &stored));
        let mut replacement = segment.clone();
        replacement.uuid = Uuid::new_v4();
        assert!(!same_fts_build(&replacement, &stored));
        let mut retry = segment.clone();
        retry.files.as_mut().unwrap()[0].size_bytes += 1;
        assert!(!same_fts_build(&retry, &stored));
        segment.created_at = None;
        assert!(!same_fts_build(&segment, &stored));
    }

    #[test]
    fn test_index_matches_criteria_vector_index() {
        let index1 = make_index_metadata("vector_index", 1, Some(IndexType::Vector));

        let criteria = IndexCriteria {
            must_support_fts: false,
            fts_document_granularity: None,
            must_support_exact_equality: false,
            must_support_minhash: false,
            for_column: None,
            has_name: None,
        };

        let field = Field::new_arrow("mycol", DataType::Int32, true).unwrap();
        let schema = lance_core::datatypes::Schema {
            fields: vec![field.clone()],
            metadata: Default::default(),
        };
        // Vector indices should now match basic criteria
        let result = index_matches_criteria(&index1, &criteria, &[&field], true, &schema).unwrap();
        assert!(result);

        let result = index_matches_criteria(&index1, &criteria, &[&field], false, &schema).unwrap();
        assert!(result);
    }

    #[test]
    fn test_index_matches_criteria_scalar_index() {
        let btree_index = make_index_metadata("btree_index", 1, Some(IndexType::BTree));
        let inverted_index = make_index_metadata("inverted_index", 1, Some(IndexType::Inverted));
        let ngram_index = make_index_metadata("ngram_index", 1, Some(IndexType::NGram));

        let criteria = IndexCriteria {
            must_support_fts: false,
            fts_document_granularity: None,
            must_support_exact_equality: false,
            must_support_minhash: false,
            for_column: None,
            has_name: None,
        };

        let field = Field::new_arrow("mycol", DataType::Int32, true).unwrap();
        let schema = lance_core::datatypes::Schema {
            fields: vec![field.clone()],
            metadata: Default::default(),
        };
        let result =
            index_matches_criteria(&btree_index, &criteria, &[&field], true, &schema).unwrap();
        assert!(result);

        let result =
            index_matches_criteria(&btree_index, &criteria, &[&field], false, &schema).unwrap();
        assert!(result);

        // test for_column
        let mut criteria = IndexCriteria {
            must_support_fts: false,
            fts_document_granularity: None,
            must_support_exact_equality: false,
            must_support_minhash: false,
            for_column: Some("mycol"),
            has_name: None,
        };
        let result =
            index_matches_criteria(&btree_index, &criteria, &[&field], false, &schema).unwrap();
        assert!(result);

        criteria.for_column = Some("mycol2");
        let result =
            index_matches_criteria(&btree_index, &criteria, &[&field], false, &schema).unwrap();
        assert!(!result);

        // test has_name
        let mut criteria = IndexCriteria {
            must_support_fts: false,
            fts_document_granularity: None,
            must_support_exact_equality: false,
            must_support_minhash: false,
            for_column: None,
            has_name: Some("btree_index"),
        };
        let result =
            index_matches_criteria(&btree_index, &criteria, &[&field], true, &schema).unwrap();
        assert!(result);
        let result =
            index_matches_criteria(&btree_index, &criteria, &[&field], false, &schema).unwrap();
        assert!(result);

        criteria.has_name = Some("btree_index2");
        let result =
            index_matches_criteria(&btree_index, &criteria, &[&field], true, &schema).unwrap();
        assert!(!result);
        let result =
            index_matches_criteria(&btree_index, &criteria, &[&field], false, &schema).unwrap();
        assert!(!result);

        // test supports_exact_equality
        let mut criteria = IndexCriteria {
            must_support_fts: false,
            fts_document_granularity: None,
            must_support_exact_equality: true,
            must_support_minhash: false,
            for_column: None,
            has_name: None,
        };
        let result =
            index_matches_criteria(&btree_index, &criteria, &[&field], false, &schema).unwrap();
        assert!(result);

        criteria.must_support_fts = true;
        let result =
            index_matches_criteria(&inverted_index, &criteria, &[&field], false, &schema).unwrap();
        assert!(!result);

        criteria.must_support_fts = false;
        let result =
            index_matches_criteria(&ngram_index, &criteria, &[&field], true, &schema).unwrap();
        assert!(!result);

        // A JSON index answers equality on the value at a path, not on the
        // document, so it must not be chosen as an exact-equality join key
        // even when its target index is exact.
        let mut json_index = make_index_metadata("json_index", 1, Some(IndexType::BTree));
        json_index.index_details = Some(Arc::new(
            prost_types::Any::from_msg(&lance_index::pb::JsonIndexDetails {
                path: "p".to_string(),
                target_details: Some(
                    prost_types::Any::from_msg(&BTreeIndexDetails::default()).unwrap(),
                ),
                target_data_type: 0,
                target_index_version: Some(0),
            })
            .unwrap(),
        ));
        let json_field = Field::new_arrow("myjson", DataType::Utf8, true).unwrap();
        let json_schema = lance_core::datatypes::Schema {
            fields: vec![json_field.clone()],
            metadata: Default::default(),
        };
        let result =
            index_matches_criteria(&json_index, &criteria, &[&json_field], false, &json_schema)
                .unwrap();
        assert!(!result);

        // Without the exact-equality requirement the same index still matches.
        criteria.must_support_exact_equality = false;
        let result =
            index_matches_criteria(&json_index, &criteria, &[&json_field], false, &json_schema)
                .unwrap();
        assert!(result);

        // test multiple indices
        let mut criteria = IndexCriteria {
            must_support_fts: false,
            fts_document_granularity: None,
            must_support_exact_equality: false,
            must_support_minhash: false,
            for_column: None,
            has_name: None,
        };
        let result =
            index_matches_criteria(&btree_index, &criteria, &[&field], true, &schema).unwrap();
        assert!(result);

        criteria.must_support_fts = true;
        let result =
            index_matches_criteria(&inverted_index, &criteria, &[&field], true, &schema).unwrap();
        assert!(result);

        criteria.must_support_fts = false;
        let result =
            index_matches_criteria(&ngram_index, &criteria, &[&field], true, &schema).unwrap();
        assert!(result);
    }

    /// A covered scalar index lists its carried columns in `fields` too. It must
    /// still match its keyed column -- rejecting on `fields.len() != 1` would
    /// silently stop selecting it, with no error and no failing query, just a
    /// plan that quietly stops using the index.
    #[test]
    fn test_index_matches_criteria_covered_index() {
        let mut btree_index = make_index_metadata("btree_index", 1, Some(IndexType::BTree));
        // Keyed on field 1, carrying field 2 -- a valid trailing subset.
        btree_index.fields = vec![1, 2];
        btree_index.covering_fields = vec![2];

        let criteria = IndexCriteria {
            must_support_fts: false,
            fts_document_granularity: None,
            must_support_exact_equality: false,
            must_support_minhash: false,
            for_column: Some("mycol"),
            has_name: None,
        };

        let field = Field::new_arrow("mycol", DataType::Int32, true).unwrap();
        let schema = lance_core::datatypes::Schema {
            fields: vec![field.clone()],
            metadata: Default::default(),
        };

        let result =
            index_matches_criteria(&btree_index, &criteria, &[&field], false, &schema).unwrap();
        assert!(
            result,
            "a covered scalar index must still match its keyed column"
        );

        // A genuinely composite index -- two keyed fields, no declaration --
        // stays rejected: `for_column` means the index maps to a single column.
        let mut composite = make_index_metadata("composite", 1, Some(IndexType::BTree));
        composite.fields = vec![1, 2];
        composite.covering_fields = vec![];
        let result =
            index_matches_criteria(&composite, &criteria, &[&field], false, &schema).unwrap();
        assert!(!result, "a composite index must not match a single column");
    }

    /// Regression guard for over-projection of `Map` siblings in
    /// `Field::apply_projection`. Before the parent-selection guard,
    /// every `Map` column in a schema survived every projection because
    /// `apply_projection` cloned `Map` children unconditionally without
    /// checking whether the parent itself was selected. On scalar-index
    /// training scans this turned a single-column projection into a wide
    /// one, ballooning the per-row tuple width fed into `SortExec` and
    /// producing >100 GiB external-sort spills on tables with several
    /// `Map` columns.
    ///
    /// Coverage:
    ///
    /// 1. Plain `Binary` siblings stay narrow — sanity check that
    ///    non-Map schemas weren't affected by the bug.
    /// 2. `Map` siblings stay narrow — the actual regression guard.
    /// 3. The same `Map`-sibling schema scanned via `with_fragments`,
    ///    the path `optimize_indices` uses for delta training scans.
    /// 4. When the caller *does* request a Map column, the Map's
    ///    internal children (entries struct + key/value) are still
    ///    preserved (the original intent of PR #5349).
    #[tokio::test]
    async fn scan_training_data_does_not_pull_unrelated_map_siblings() {
        use arrow_array::types::Int32Type;
        use lance_datagen::ByteCount;
        use lance_file::version::LanceFileVersion;

        const FRAGMENTS: u32 = 2;
        const ROWS_PER_FRAGMENT: u32 = 32;
        const BINARY_BYTES: u64 = 20;

        async fn projection_columns(dataset: &Dataset, column: &str) -> Vec<String> {
            let mut scan = dataset.scan();
            scan.order_by(Some(vec![ColumnOrdering::asc_nulls_first(
                column.to_string(),
            )]))
            .unwrap();
            scan.with_row_id();
            scan.project_with_transform(&[(VALUE_COLUMN_NAME, column)])
                .unwrap();
            let plan = scan.explain_plan(false).await.unwrap();
            // FilteredReadExec's Display emits `projection=[col1, col2, ...]`;
            // pluck the column list out of the line. We do not depend on
            // ordering or whitespace beyond the literal `projection=[` /
            // `]` markers so the assertion stays robust to unrelated plan
            // formatting changes.
            let line = plan
                .lines()
                .find(|l| l.contains("projection=["))
                .unwrap_or_else(|| panic!("LanceRead line missing in plan:\n{}", plan));
            let start = line.find("projection=[").unwrap() + "projection=[".len();
            let rest = &line[start..];
            let end = rest.find(']').unwrap();
            rest[..end]
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        }

        // Variant 1: plain `Binary` siblings — sanity check that the prior
        // narrow-projection behaviour still holds for non-Map schemas.
        let bin_dataset = lance_datagen::gen_batch()
            .col(
                "bin_a",
                array::rand_fixedbin(ByteCount::from(BINARY_BYTES), false),
            )
            .col(
                "bin_b",
                array::rand_fixedbin(ByteCount::from(BINARY_BYTES), false),
            )
            .col(
                "bin_c",
                array::rand_fixedbin(ByteCount::from(BINARY_BYTES), false),
            )
            .col(
                "bin_d",
                array::rand_fixedbin(ByteCount::from(BINARY_BYTES), false),
            )
            .col("idx", array::step::<Int32Type>())
            .into_ram_dataset(
                FragmentCount::from(FRAGMENTS),
                FragmentRowCount::from(ROWS_PER_FRAGMENT),
            )
            .await
            .unwrap();
        assert_eq!(
            projection_columns(&bin_dataset, "idx").await,
            vec!["idx".to_string()],
            "binary-siblings schema must project only the requested column"
        );

        // Variant 2: `Map` siblings + a fixed-size `Binary` index column —
        // the actual regression guard. Multiple Map types with different
        // value shapes (`Utf8`, `List<Utf8>`, `Float64`) exercise the
        // children-clone codepath across a few representative shapes.
        let map_dir = TempStrDir::default();
        let map_uri = format!("{}/maps", map_dir.as_str());
        let map_params = crate::dataset::WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            max_rows_per_file: ROWS_PER_FRAGMENT as usize,
            ..Default::default()
        };
        let map_dataset = lance_datagen::gen_batch()
            .col("map_a", array::rand_map(&DataType::Utf8, &DataType::Utf8))
            .col(
                "map_b",
                array::rand_map(
                    &DataType::Utf8,
                    &DataType::List(Arc::new(arrow_schema::Field::new(
                        "item",
                        DataType::Utf8,
                        true,
                    ))),
                ),
            )
            .col(
                "map_c",
                array::rand_map(&DataType::Utf8, &DataType::Float64),
            )
            .col(
                "map_d",
                array::rand_map(&DataType::Utf8, &DataType::Float64),
            )
            .col(
                "indexed",
                array::rand_fixedbin(ByteCount::from(BINARY_BYTES), false),
            )
            .into_dataset_with_params(
                &map_uri,
                FragmentCount::from(FRAGMENTS),
                FragmentRowCount::from(ROWS_PER_FRAGMENT),
                Some(map_params),
            )
            .await
            .unwrap();
        assert_eq!(
            projection_columns(&map_dataset, "indexed").await,
            vec!["indexed".to_string()],
            "map-siblings schema must not pull unrelated Map columns into LanceRead"
        );

        // Variant 3: same dataset, exercising the `with_fragments` delta
        // path used by `optimize_indices` for incremental BTree updates.
        let frag = map_dataset.fragments().first().cloned().unwrap();
        let mut scan = map_dataset.scan();
        scan.order_by(Some(vec![ColumnOrdering::asc_nulls_first(
            "indexed".to_string(),
        )]))
        .unwrap();
        scan.with_row_id();
        scan.with_fragments(vec![frag]);
        scan.project_with_transform(&[(VALUE_COLUMN_NAME, "indexed")])
            .unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        let line = plan
            .lines()
            .find(|l| l.contains("projection=["))
            .unwrap_or_else(|| panic!("LanceRead line missing:\n{}", plan));
        assert!(
            line.contains("projection=[indexed]"),
            "with_fragments delta scan must also project only the indexed column; got:\n{}",
            line
        );

        // Variant 4: when the Map column itself is requested, its internal
        // children (entries struct with key/value) must still be preserved
        // — this is the original intent of PR #5349 and the reason
        // `apply_projection` clones the children whole-cloth for selected
        // Map fields.
        let mut scan = map_dataset.scan();
        scan.project(&["map_c"]).unwrap();
        let projected_schema = scan.schema().await.unwrap();
        let projected = projected_schema.field_with_name("map_c").unwrap();
        match projected.data_type() {
            DataType::Map(entries, _) => match entries.data_type() {
                DataType::Struct(children) => {
                    assert_eq!(
                        children.len(),
                        2,
                        "selected Map column must keep its key/value entries struct"
                    );
                }
                other => panic!("Map entries should be Struct, got {:?}", other),
            },
            other => panic!("expected Map type, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_open_scalar_index_coalesces_concurrent_cold_opens() {
        use crate::dataset::builder::DatasetBuilder;
        use arrow::datatypes::Int64Type;
        use futures::future::try_join_all;
        use lance_index::metrics::LocalMetricsCollector;
        use std::sync::atomic::Ordering;

        let dir = TempStrDir::default();
        let uri = dir.as_ref();
        let mut ds = lance_datagen::gen_batch()
            .col("id", array::step::<Int64Type>())
            .into_dataset(uri, FragmentCount::from(1), FragmentRowCount::from(200))
            .await
            .unwrap();

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        ds.create_index(&["id"], IndexType::Scalar, None, &params, false)
            .await
            .unwrap();

        // Reopen so the index cache is cold for the concurrent opens below.
        let ds = DatasetBuilder::from_uri(uri).load().await.unwrap();
        let id_field = ds.schema().field("id").unwrap().id;
        let index_meta = ds
            .load_indices()
            .await
            .unwrap()
            .iter()
            .find(|idx| idx.fields == [id_field])
            .cloned()
            .expect("btree index on `id`");

        // Eight concurrent cold opens; single-flight means the loader (which calls
        // `record_index_load`) runs exactly once, not once per open.
        let metrics = LocalMetricsCollector::default();
        let indices =
            try_join_all((0..8).map(|_| open_scalar_index(&ds, "id", &index_meta, &metrics)))
                .await
                .unwrap();

        assert_eq!(indices.len(), 8);
        assert_eq!(metrics.index_loads.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn test_current_source_preserves_compaction_rescan() {
        let dataset = lance_datagen::gen_batch()
            .col("values", array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(1))
            .await
            .unwrap();
        let mut source = make_index_metadata("values_idx", 0, Some(IndexType::BTree));
        source.dataset_version = dataset.manifest.version;
        source.fragment_bitmap = Some([0].into_iter().collect());
        let rescan = [1].into_iter().collect::<roaring::RoaringBitmap>();
        let refresh =
            merge::RefreshScope::from_segments(&dataset, &[&source], None, rescan.clone())
                .await
                .unwrap();
        assert_eq!(refresh.affected_fragments(), rescan);
    }

    #[tokio::test]
    async fn test_selected_training_scan_skips_unrelated_file_with_unknown_row_count() {
        let mut dataset = lance_datagen::gen_batch()
            .col("values", array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(2))
            .await
            .unwrap();
        let fragments = Arc::make_mut(&mut Arc::make_mut(&mut dataset.manifest).fragments);
        fragments[1].physical_rows = None;
        let unrelated_file = fragments[1].files[0].path.clone();
        dataset.table_state.metadata_cache.clear().await;
        dataset.table_state.storage.io_stats_incremental();

        let batches = scan_training_data(
            &dataset,
            "values",
            &TrainingCriteria::new(TrainingOrdering::None).with_row_addr(),
            Some(TrainingRows::RowAddrs([1].into_iter().collect())),
            TrainingScanOptions::default(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(
            batches[0][ROW_ADDR]
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[1]
        );
        let requests = dataset.table_state.storage.io_stats_incremental().requests;
        assert!(
            !requests
                .iter()
                .any(|read| read.path.as_ref().ends_with(&unrelated_file)),
            "local training scan read {unrelated_file}: {requests:?}"
        );
    }

    #[tokio::test]
    async fn test_load_training_data_addr_sort() {
        // Create test data using lance_datagen
        let dataset = lance_datagen::gen_batch()
            .col("values", array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(10))
            .await
            .unwrap();

        // Test scan_aligned_chunks with different chunk sizes
        log::info!("Testing with chunk_size=10:");
        let stream = load_training_data(
            &dataset,
            "values",
            &TrainingCriteria::new(TrainingOrdering::Addresses).with_row_addr(),
            None,
            true,
            None,
            TrainingScanOptions::default(),
        )
        .await
        .unwrap();

        // Row addresses should be strictly increasing and ending with fragment id=3
        let mut max_frag_id_seen = 0;
        let mut last_rowaddr = 0;
        for batch in stream.try_collect::<Vec<_>>().await.unwrap() {
            for rowaddr in batch
                .column_by_name(ROW_ADDR)
                .unwrap()
                .as_primitive::<UInt64Type>()
                .values()
            {
                assert!(last_rowaddr == 0 || *rowaddr > last_rowaddr);
                last_rowaddr = *rowaddr;
                let frag_id = RowAddress::from(*rowaddr).fragment_id();
                max_frag_id_seen = frag_id;
            }
        }
        assert_eq!(max_frag_id_seen, 3);
    }

    #[rstest::rstest]
    #[case::default_limit(None)]
    #[case::explicit_limit(Some(64 * 1024 * 1024))]
    #[tokio::test]
    async fn test_fts_training_scan_byte_target(
        #[case] byte_target: Option<u64>,
        #[values(1, 3)] workers: usize,
    ) {
        async fn largest_original_batch(dataset: &Dataset) -> usize {
            let mut scan = dataset.scan();
            scan.project(&["content"]).unwrap().batch_size(40);
            scan.try_into_stream()
                .await
                .unwrap()
                .map_ok(|batch| batch.num_rows())
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
                .into_iter()
                .max()
                .unwrap()
        }

        let text = "x".repeat(512 * 1024);
        let mut dataset = lance_datagen::gen_batch()
            .col("content", array::fill_utf8(text.clone()))
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(40))
            .await
            .unwrap();
        if let Some(byte_target) = byte_target {
            dataset.table_state.file_reader_options =
                Some(Arc::new(lance_file::reader::FileReaderOptions {
                    batch_size_bytes: Some(byte_target),
                    read_chunk_size: 1024 * 1024,
                    ..Default::default()
                }));
        }
        assert!(largest_original_batch(&dataset).await >= 40);
        let params = InvertedIndexParams::default().num_workers(workers);
        let resolved = inverted::resolve_fts_field(
            dataset.schema(),
            "content",
            params.get_document_granularity(),
        )
        .unwrap();
        let mut stream = load_fts_training_data(
            &dataset,
            &resolved,
            &TrainingCriteria::new(TrainingOrdering::None).with_row_id(),
            None,
            true,
            None,
            &params,
        )
        .await
        .unwrap();
        let mut batch_rows = Vec::new();
        while let Some(batch) = stream.try_next().await.unwrap() {
            batch_rows.push(batch.num_rows());
            let values = batch[VALUE_COLUMN_NAME].as_string::<i32>();
            for value in values.iter() {
                assert_eq!(value, Some(text.as_str()));
            }
        }
        assert_eq!(batch_rows.iter().sum::<usize>(), 80);
        if byte_target.is_none() {
            assert!(batch_rows.iter().all(|&rows| rows < 40), "{batch_rows:?}");
            assert!(dataset.table_state.file_reader_options.is_none());
        } else {
            assert!(batch_rows.iter().any(|&rows| rows >= 40), "{batch_rows:?}");
            let options = dataset.table_state.file_reader_options.as_ref().unwrap();
            assert_eq!(options.batch_size_bytes, byte_target);
            assert_eq!(options.read_chunk_size, 1024 * 1024);
        }
        assert!(largest_original_batch(&dataset).await >= 40);
    }

    #[tokio::test]
    async fn test_initialize_scalar_index_btree() {
        use crate::dataset::Dataset;
        use crate::index::DatasetIndexExt;
        use arrow_array::types::Float32Type;
        use lance_datagen::{BatchCount, RowCount, array};
        use lance_index::metrics::NoOpMetricsCollector;
        use lance_index::scalar::ScalarIndexParams;

        let test_dir = TempStrDir::default();
        let source_uri = format!("{}/source", test_dir.as_str());
        let target_uri = format!("{}/target", test_dir.as_str());

        // Create source dataset with BTree index
        let source_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("value", array::rand::<Float32Type>())
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));
        let mut source_dataset = Dataset::write(source_reader, &source_uri, None)
            .await
            .unwrap();

        // Create BTree index on source with custom zone_size
        use lance_index::scalar::btree::BTreeParameters;

        let btree_params = BTreeParameters {
            zone_size: Some(50),
            ..Default::default()
        };
        let params_json = serde_json::to_value(&btree_params).unwrap();
        let index_params =
            ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree)
                .with_params(&params_json);

        source_dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_btree".to_string()),
                &index_params,
                false,
            )
            .await
            .unwrap();

        // Reload to get updated metadata
        let source_dataset = Dataset::open(&source_uri).await.unwrap();
        let source_indices = source_dataset.load_indices().await.unwrap();
        let source_index = source_indices
            .iter()
            .find(|idx| idx.name == "id_btree")
            .unwrap();

        // Create target dataset with same schema
        let target_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("value", array::rand::<Float32Type>())
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));
        let mut target_dataset = Dataset::write(target_reader, &target_uri, None)
            .await
            .unwrap();

        // Initialize BTree index on target
        super::initialize_scalar_index(&mut target_dataset, &source_dataset, source_index, &["id"])
            .await
            .unwrap();

        // Verify index was created
        let target_indices = target_dataset.load_indices().await.unwrap();
        assert_eq!(target_indices.len(), 1, "Target should have 1 index");
        assert_eq!(
            target_indices[0].name, "id_btree",
            "Index name should match"
        );
        assert_eq!(
            target_indices[0].fields,
            vec![0],
            "Index should be on field 0 (id)"
        );

        // Verify the index type is correct
        let target_scalar_index = target_dataset
            .open_scalar_index("id", &target_indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        assert_eq!(
            target_scalar_index.index_type(),
            IndexType::BTree,
            "Index type should be BTree"
        );

        // Verify BTree parameters are preserved
        let derived_params = target_scalar_index.derive_index_params().unwrap();
        if let Some(params_json) = derived_params.params {
            let params: BTreeParameters = serde_json::from_str(&params_json).unwrap();
            assert_eq!(params.zone_size, Some(50), "BTree zone_size should be 50");
        } else {
            panic!("BTree index should have parameters");
        }
    }

    #[tokio::test]
    async fn test_optimize_scalar_index_btree() {
        use crate::dataset::Dataset;
        use crate::index::DatasetIndexExt;
        use arrow_array::types::Float32Type;
        use lance_datagen::{BatchCount, RowCount, array};
        use lance_index::metrics::NoOpMetricsCollector;
        use lance_index::scalar::ScalarIndexParams;

        let test_dir = TempStrDir::default();
        let uri = format!("{}/source", test_dir.as_str());

        // Create source dataset with BTree index
        let reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("value", array::rand::<Float32Type>())
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));
        let mut dataset = Dataset::write(reader, &uri, None).await.unwrap();

        // Create BTree index on source with custom zone_size
        use lance_index::scalar::btree::BTreeParameters;

        let btree_params = BTreeParameters {
            zone_size: Some(50),
            ..Default::default()
        };
        let params_json = serde_json::to_value(&btree_params).unwrap();
        let index_params =
            ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree)
                .with_params(&params_json);

        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_btree".to_string()),
                &index_params,
                false,
            )
            .await
            .unwrap();

        // Verify index was created
        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1, "Target should have 1 index");
        assert_eq!(indices[0].name, "id_btree", "Index name should match");
        assert_eq!(
            indices[0].fields,
            vec![0],
            "Index should be on field 0 (id)"
        );

        // Verify the index type is correct
        let scalar_index = dataset
            .open_scalar_index("id", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        assert_eq!(
            scalar_index.index_type(),
            IndexType::BTree,
            "Index type should be BTree"
        );

        // Verify BTree parameters are preserved
        let derived_params = scalar_index.derive_index_params().unwrap();
        if let Some(params_json) = derived_params.params {
            let params: BTreeParameters = serde_json::from_str(&params_json).unwrap();
            assert_eq!(params.zone_size, Some(50), "BTree zone_size should be 50");
        } else {
            panic!("BTree index should have parameters");
        }

        // Append more data to dataset
        let reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("value", array::rand::<Float32Type>())
            .into_reader_rows(RowCount::from(200), BatchCount::from(1));
        dataset.append(reader, None).await.unwrap();

        // Optimize BTree index
        let optimize_index_options =
            OptimizeOptions::new().index_names(vec!["id_btree".to_string()]);
        dataset
            .optimize_indices(&optimize_index_options)
            .await
            .unwrap();

        // Verify BTree parameters are same after optimization
        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1, "Target should have 1 index");
        assert_eq!(indices[0].name, "id_btree", "Index name should match");
        assert_eq!(
            indices[0].fields,
            vec![0],
            "Index should be on field 0 (id)"
        );

        let scalar_index = dataset
            .open_scalar_index("id", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        assert_eq!(
            scalar_index.index_type(),
            IndexType::BTree,
            "Index type should be BTree"
        );

        let derived_params = scalar_index.derive_index_params().unwrap();
        if let Some(params_json) = derived_params.params {
            let params: BTreeParameters = serde_json::from_str(&params_json).unwrap();
            assert_eq!(params.zone_size, Some(50), "BTree zone_size should be 50");
        } else {
            panic!("BTree index should have parameters");
        }
    }

    #[tokio::test]
    async fn test_initialize_scalar_index_bitmap() {
        use crate::dataset::Dataset;
        use crate::index::DatasetIndexExt;
        use arrow_array::types::Float32Type;
        use lance_datagen::{BatchCount, RowCount, array};
        use lance_index::scalar::ScalarIndexParams;

        let test_dir = TempStrDir::default();
        let source_uri = format!("{}/source", test_dir.as_str());
        let target_uri = format!("{}/target", test_dir.as_str());

        // Create source dataset with low cardinality column for bitmap index
        let source_reader = lance_datagen::gen_batch()
            .col(
                "category",
                array::cycle::<Int32Type>((0..10).collect::<Vec<_>>()),
            )
            .col("value", array::rand::<Float32Type>())
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));
        let mut source_dataset = Dataset::write(source_reader, &source_uri, None)
            .await
            .unwrap();

        // Create Bitmap index on source
        source_dataset
            .create_index(
                &["category"],
                IndexType::Bitmap,
                Some("category_bitmap".to_string()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        // Reload to get updated metadata
        let source_dataset = Dataset::open(&source_uri).await.unwrap();
        let source_indices = source_dataset.load_indices().await.unwrap();
        let source_index = source_indices
            .iter()
            .find(|idx| idx.name == "category_bitmap")
            .unwrap();

        // Create target dataset with same schema
        let target_reader = lance_datagen::gen_batch()
            .col(
                "category",
                array::cycle::<Int32Type>((0..10).collect::<Vec<_>>()),
            )
            .col("value", array::rand::<Float32Type>())
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));
        let mut target_dataset = Dataset::write(target_reader, &target_uri, None)
            .await
            .unwrap();

        // Initialize Bitmap index on target
        super::initialize_scalar_index(
            &mut target_dataset,
            &source_dataset,
            source_index,
            &["category"],
        )
        .await
        .unwrap();

        // Verify index was created
        let target_indices = target_dataset.load_indices().await.unwrap();
        assert_eq!(target_indices.len(), 1, "Target should have 1 index");
        assert_eq!(
            target_indices[0].name, "category_bitmap",
            "Index name should match"
        );
        assert_eq!(
            target_indices[0].fields,
            vec![0],
            "Index should be on field 0 (category)"
        );
    }

    #[tokio::test]
    async fn test_initialize_scalar_index_inverted() {
        use crate::dataset::Dataset;
        use crate::index::DatasetIndexExt;
        use lance_datagen::{BatchCount, ByteCount, RowCount, array};
        use lance_index::metrics::NoOpMetricsCollector;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let test_dir = TempStrDir::default();
        let source_uri = format!("{}/source", test_dir.as_str());
        let target_uri = format!("{}/target", test_dir.as_str());

        // Create source dataset with text column for inverted index
        let source_reader = lance_datagen::gen_batch()
            .col("text", array::rand_utf8(ByteCount::from(50), false))
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));
        let mut source_dataset = Dataset::write(source_reader, &source_uri, None)
            .await
            .unwrap();

        // Create Inverted (FTS) index on source with custom parameters
        let inverted_params = InvertedIndexParams::default()
            .base_tokenizer("whitespace".to_string())
            .with_position(true)
            .max_token_length(Some(128))
            .lower_case(false)
            .stem(false)
            .remove_stop_words(false)
            .ascii_folding(false);

        source_dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_fts".to_string()),
                &inverted_params,
                false,
            )
            .await
            .unwrap();

        // Reload to get updated metadata
        let source_dataset = Dataset::open(&source_uri).await.unwrap();
        let source_indices = source_dataset.load_indices().await.unwrap();
        let source_index = source_indices
            .iter()
            .find(|idx| idx.name == "text_fts")
            .unwrap();

        // Create target dataset with same schema
        let target_reader = lance_datagen::gen_batch()
            .col("text", array::rand_utf8(ByteCount::from(50), false))
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));
        let mut target_dataset = Dataset::write(target_reader, &target_uri, None)
            .await
            .unwrap();

        // Initialize Inverted index on target
        super::initialize_scalar_index(
            &mut target_dataset,
            &source_dataset,
            source_index,
            &["text"],
        )
        .await
        .unwrap();

        // Verify index was created
        let target_indices = target_dataset.load_indices().await.unwrap();
        assert_eq!(target_indices.len(), 1, "Target should have 1 index");
        assert_eq!(
            target_indices[0].name, "text_fts",
            "Index name should match"
        );
        assert_eq!(
            target_indices[0].fields,
            vec![0],
            "Index should be on field 0 (text)"
        );

        // Verify the index type is correct
        let target_scalar_index = target_dataset
            .open_scalar_index("text", &target_indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        assert_eq!(
            target_scalar_index.index_type(),
            IndexType::Inverted,
            "Index type should be Inverted"
        );

        // Verify parameters are preserved by parsing the JSON params
        let derived_params = target_scalar_index.derive_index_params().unwrap();
        assert!(
            derived_params.params.is_some(),
            "Inverted index should have parameters"
        );

        // Parse the JSON parameters to verify specific fields
        let params_json = derived_params.params.unwrap();
        let params: serde_json::Value = serde_json::from_str(&params_json).unwrap();

        // Verify all the custom parameters we set
        assert_eq!(
            params["base_tokenizer"].as_str().unwrap(),
            "whitespace",
            "Base tokenizer should be whitespace"
        );
        assert!(
            params["with_position"].as_bool().unwrap(),
            "with_position should be true"
        );
        assert_eq!(
            params["max_token_length"].as_u64().unwrap(),
            128,
            "max_token_length should be 128"
        );
        assert!(
            !params["lower_case"].as_bool().unwrap(),
            "lower_case should be false"
        );
        assert!(!params["stem"].as_bool().unwrap(), "stem should be false");
        assert!(
            !params["remove_stop_words"].as_bool().unwrap(),
            "remove_stop_words should be false"
        );
        assert!(
            !params["ascii_folding"].as_bool().unwrap(),
            "ascii_folding should be false"
        );
    }

    #[tokio::test]
    async fn test_initialize_scalar_index_zonemap() {
        use crate::dataset::Dataset;
        use crate::index::DatasetIndexExt;
        use arrow_array::types::Float32Type;
        use lance_datagen::{BatchCount, RowCount, array};
        use lance_index::metrics::NoOpMetricsCollector;
        use lance_index::scalar::ScalarIndexParams;
        use lance_index::scalar::zonemap::ZoneMapIndexBuilderParams;

        let test_dir = TempStrDir::default();
        let source_uri = format!("{}/source", test_dir.as_str());
        let target_uri = format!("{}/target", test_dir.as_str());

        // Create source dataset with ZoneMap index
        let source_reader = lance_datagen::gen_batch()
            .col("value", array::rand::<Float32Type>())
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(1000), BatchCount::from(1));
        let mut source_dataset = Dataset::write(source_reader, &source_uri, None)
            .await
            .unwrap();

        // Create ZoneMap index on source with custom rows_per_zone
        let zonemap_params = ZoneMapIndexBuilderParams::new(200);
        let params_json = serde_json::to_value(&zonemap_params).unwrap();
        let index_params =
            ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::ZoneMap)
                .with_params(&params_json);

        source_dataset
            .create_index(
                &["value"],
                IndexType::ZoneMap,
                Some("value_zonemap".to_string()),
                &index_params,
                false,
            )
            .await
            .unwrap();

        // Reload to get updated metadata
        let source_dataset = Dataset::open(&source_uri).await.unwrap();
        let source_indices = source_dataset.load_indices().await.unwrap();
        let source_index = source_indices
            .iter()
            .find(|idx| idx.name == "value_zonemap")
            .unwrap();

        // Create target dataset with same schema
        let target_reader = lance_datagen::gen_batch()
            .col("value", array::rand::<Float32Type>())
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(1000), BatchCount::from(1));
        let mut target_dataset = Dataset::write(target_reader, &target_uri, None)
            .await
            .unwrap();

        // Initialize ZoneMap index on target
        super::initialize_scalar_index(
            &mut target_dataset,
            &source_dataset,
            source_index,
            &["value"],
        )
        .await
        .unwrap();

        // Verify index was created
        let target_indices = target_dataset.load_indices().await.unwrap();
        assert_eq!(target_indices.len(), 1, "Target should have 1 index");
        assert_eq!(
            target_indices[0].name, "value_zonemap",
            "Index name should match"
        );
        assert_eq!(
            target_indices[0].fields,
            vec![0],
            "Index should be on field 0 (value)"
        );

        // Verify the index type is correct
        let target_scalar_index = target_dataset
            .open_scalar_index("value", &target_indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        assert_eq!(
            target_scalar_index.index_type(),
            IndexType::ZoneMap,
            "Index type should be ZoneMap"
        );

        // Verify ZoneMap statistics show correct rows_per_zone
        let stats = target_scalar_index.statistics().unwrap();
        let rows_per_zone = stats["rows_per_zone"].as_u64().unwrap();
        assert_eq!(rows_per_zone, 200, "ZoneMap rows_per_zone should be 200");
    }

    #[tokio::test]
    async fn test_zonemap_with_deletions() {
        let deletion_predicates = [
            "NOT value",            // every other row
            "id > 8191 or id < 10", // Second zone of each fragment
            "id < 9190 ",           // Most of first zone
        ];
        let query_predicates = ["value", "id <= 8191", "id >= 1"];

        async fn filter_query(ds: &Dataset, query_pred: &str) -> arrow_array::RecordBatch {
            ds.scan()
                .filter(query_pred)
                .unwrap()
                .try_into_batch()
                .await
                .unwrap()
        }

        for del_pred in &deletion_predicates {
            // We use 2 * 8192 so each fragment has two zones.
            let mut ds = lance_datagen::gen_batch()
                .col("id", array::step::<UInt64Type>())
                .col("value", array::cycle_bool(vec![true, false]))
                .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(2 * 8192))
                .await
                .unwrap();

            // Create zonemap index on "value" column
            let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
            ds.create_index_builder(&["value"], IndexType::Scalar, &params)
                .name("value_zone_map".into())
                .await
                .unwrap();
            ds.create_index_builder(&["id"], IndexType::Scalar, &params)
                .name("id_zone_map".into())
                .await
                .unwrap();

            ds.delete(del_pred).await.unwrap();
            let mut result_before = Vec::new();
            for query_pred in &query_predicates {
                let batch = filter_query(&ds, query_pred).await;
                result_before.push(batch);
            }
            ds.drop_index("value_zone_map").await.unwrap();
            ds.drop_index("id_zone_map").await.unwrap();

            let mut expected = Vec::new();
            for query_pred in &query_predicates {
                let batch = filter_query(&ds, query_pred).await;
                expected.push(batch);
            }

            for (before, expected) in result_before.iter().zip(expected.iter()) {
                assert_eq!(
                    before, expected,
                    "Zonemap index with deletions returned wrong results for deletion predicate '{}'",
                    del_pred
                );
            }

            // Now recreate the indexes for the next iteration
            ds.create_index_builder(&["value"], IndexType::Scalar, &params)
                .name("value_zone_map".into())
                .await
                .unwrap();
            ds.create_index_builder(&["id"], IndexType::Scalar, &params)
                .name("id_zone_map".into())
                .await
                .unwrap();
            let mut result_after = Vec::new();
            for query_pred in &query_predicates {
                let batch = filter_query(&ds, query_pred).await;
                result_after.push(batch);
            }

            for (after, expected) in result_after.iter().zip(expected.iter()) {
                assert_eq!(
                    after, expected,
                    "Zonemap index with deletions returned wrong results for deletion predicate '{}' after re-creating the index",
                    del_pred
                );
            }
        }
    }

    #[tokio::test]
    async fn test_zonemap_deletion_then_index() {
        use arrow::datatypes::UInt64Type;
        use lance_datagen::array;
        use lance_index::IndexType;
        use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};

        // Create dataset with 10 rows in two fragments: alternating boolean values
        // Rows 0,2,4,6,8 have value=true, rows 1,3,5,7,9 have value=false
        let mut ds = lance_datagen::gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col("value", array::cycle_bool(vec![true, false]))
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(5))
            .await
            .unwrap();

        // Delete rows where value=false (rows 1, 3, 5, 7, 9)
        ds.delete("NOT value").await.unwrap();

        // Verify data before index creation: should have 5 rows with value=true
        let before_index = ds
            .scan()
            .filter("value")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        let before_ids = before_index["id"]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap()
            .values();

        assert_eq!(
            before_ids,
            &[0, 2, 4, 6, 8],
            "Before index: should have 5 rows"
        );

        // Create zonemap index on "value" column
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
        ds.create_index(&["value"], IndexType::Scalar, None, &params, false)
            .await
            .unwrap();

        let after_index = ds
            .scan()
            .filter("value")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        let after_ids = after_index["id"]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap()
            .values();

        // This assertion will FAIL if bug #4758 is present
        assert_eq!(
            after_ids.len(),
            5,
            "Expected 5 rows after index creation, got {}. Only {:?} returned instead of [0, 2, 4, 6, 8]",
            after_ids.len(),
            after_ids
        );
        assert_eq!(
            after_ids,
            &[0, 2, 4, 6, 8],
            "Zonemap index with deletions returns wrong results"
        );
    }

    #[tokio::test]
    async fn test_dataset_column_value_range() {
        use crate::index::DatasetIndexExt;
        use arrow::datatypes::Int64Type;
        use datafusion::scalar::ScalarValue;
        use lance_datagen::array;
        use lance_index::IndexType;
        use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};

        // 2 fragments x 5 rows: `id` and `other` both step 0..9.
        let mut ds = lance_datagen::gen_batch()
            .col("id", array::step::<Int64Type>())
            .col("other", array::step::<Int64Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(5))
            .await
            .unwrap();

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
        ds.create_index(&["id"], IndexType::Scalar, None, &params, false)
            .await
            .unwrap();

        // Folded straight from the ZoneMap summaries: global [0, 9].
        assert_eq!(
            ds.statistics().column_value_range("id").await.unwrap(),
            Some((ScalarValue::Int64(Some(0)), ScalarValue::Int64(Some(9))))
        );
        // `other` has no ZoneMap index -> no precomputed range.
        assert_eq!(
            ds.statistics().column_value_range("other").await.unwrap(),
            None
        );
    }

    #[tokio::test]
    async fn test_column_value_range_none_when_index_misses_fragments() {
        use crate::index::DatasetIndexExt;
        use arrow::datatypes::Int64Type;
        use lance_datagen::{BatchCount, RowCount, array};
        use lance_index::IndexType;
        use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};

        // Index covers the initial 2 fragments.
        let mut ds = lance_datagen::gen_batch()
            .col("id", array::step::<Int64Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(5))
            .await
            .unwrap();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
        ds.create_index(&["id"], IndexType::Scalar, None, &params, false)
            .await
            .unwrap();
        assert!(
            ds.statistics()
                .column_value_range("id")
                .await
                .unwrap()
                .is_some()
        );

        // Append a fragment the index doesn't cover. Its rows may hold values
        // outside the indexed range, so any non-None range would be a subset
        // unsound to prune with -> must return None until the index is rebuilt.
        let reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int64Type>())
            .into_reader_rows(RowCount::from(5), BatchCount::from(1));
        ds.append(reader, None).await.unwrap();

        assert_eq!(
            ds.statistics().column_value_range("id").await.unwrap(),
            None
        );
    }

    #[tokio::test]
    async fn test_column_value_range_folds_multiple_segments() {
        use crate::index::DatasetIndexExt;
        use arrow::datatypes::Int64Type;
        use datafusion::scalar::ScalarValue;
        use lance_datagen::array;
        use lance_index::IndexType;
        use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};

        // 2 fragments x 5 rows (`id` steps 0..9). Build one ZoneMap segment per
        // fragment, then commit them as a single multi-segment logical index.
        let mut ds = lance_datagen::gen_batch()
            .col("id", array::step::<Int64Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(5))
            .await
            .unwrap();

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
        let columns = ["id"];
        let mut segments = Vec::new();
        for fragment_id in [0_u32, 1_u32] {
            let mut builder = ds
                .create_index_builder(&columns, IndexType::Scalar, &params)
                .name("id_idx".to_string())
                .fragments(vec![fragment_id]);
            segments.push(builder.execute_uncommitted().await.unwrap());
        }
        // execute_uncommitted yields ready IndexMetadata segments (IntoIndexSegment);
        // build_all is vector-only, so commit the per-fragment segments directly.
        ds.commit_existing_index_segments("id_idx", "id", segments)
            .await
            .unwrap();

        // Two disjoint segments jointly cover every live fragment -> the fold
        // spans both and yields the global range, not None.
        assert_eq!(ds.load_indices_by_name("id_idx").await.unwrap().len(), 2);
        assert_eq!(
            ds.statistics().column_value_range("id").await.unwrap(),
            Some((ScalarValue::Int64(Some(0)), ScalarValue::Int64(Some(9))))
        );
    }

    /// A covered ZoneMap (`fields=[id, other]`, `other` carried) must still be
    /// found by `column_value_range("id")`: matching on `idx.fields` as a whole
    /// (rather than its keyed prefix) would silently exclude it and lose range
    /// pruning with no error.
    #[tokio::test]
    async fn test_column_value_range_recognizes_covered_index() {
        use crate::index::DatasetIndexExt;
        use arrow::datatypes::Int64Type;
        use datafusion::scalar::ScalarValue;
        use lance_datagen::array;
        use lance_index::IndexType;
        use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};

        // 2 fragments x 5 rows: `id` and `other` both step 0..9.
        let mut ds = lance_datagen::gen_batch()
            .col("id", array::step::<Int64Type>())
            .col("other", array::step::<Int64Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(5))
            .await
            .unwrap();
        let other_field_id = ds.schema().field("other").unwrap().id;

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
        let mut segment = ds
            .create_index_builder(&["id"], IndexType::Scalar, &params)
            .name("id_idx".to_string())
            .execute_uncommitted()
            .await
            .unwrap();
        // Nothing writes a covering declaration yet, so it is hand-constructed
        // here on top of a real single-field segment: read plumbing never touches
        // covered-column storage, so a declaration naming a real, uninvolved
        // column is a faithful stand-in for a genuinely covered segment.
        segment.fields.push(other_field_id);
        segment.covering_fields = vec![other_field_id];
        ds.commit_existing_index_segments("id_idx", "id", vec![segment])
            .await
            .unwrap();

        assert_eq!(ds.load_indices_by_name("id_idx").await.unwrap().len(), 1);
        assert_eq!(
            ds.statistics().column_value_range("id").await.unwrap(),
            Some((ScalarValue::Int64(Some(0)), ScalarValue::Int64(Some(9)))),
            "covered ZoneMap must still be matched by its keyed column"
        );
    }

    #[tokio::test]
    async fn test_zonemap_index_then_deletion() {
        // Tests the opposite scenario: create index FIRST, then perform deletions
        // Verifies that zonemap index properly handles deletions that occur after index creation
        use arrow::datatypes::UInt64Type;
        use lance_datagen::array;
        use lance_index::IndexType;
        use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};

        // Create dataset with 10 rows: alternating boolean values
        // Rows 0,2,4,6,8 have value=true, rows 1,3,5,7,9 have value=false
        let mut ds = lance_datagen::gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col("value", array::cycle_bool(vec![true, false]))
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(5))
            .await
            .unwrap();

        // Verify initial data: should have 10 rows
        let initial_data = ds.scan().try_into_batch().await.unwrap();

        let initial_count: usize = initial_data["id"].len();
        assert_eq!(initial_count, 10, "Should start with 10 rows");

        // CREATE INDEX FIRST (before deletion)
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
        ds.create_index(&["value"], IndexType::Scalar, None, &params, false)
            .await
            .unwrap();

        // Query with index before deletion - should return all 5 rows with value=true
        let before_deletion = ds
            .scan()
            .filter("value")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        let before_deletion_ids = before_deletion["id"]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap()
            .values();

        assert_eq!(
            before_deletion_ids,
            &[0, 2, 4, 6, 8],
            "Before deletion: should return 5 rows with value=true"
        );

        // NOW DELETE rows where value=false (rows 1, 3, 5, 7, 9)
        ds.delete("NOT value").await.unwrap();

        // Query after deletion - should still return 5 rows with value=true
        let after_deletion = ds
            .scan()
            .filter("value")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        let after_deletion_ids = after_deletion["id"]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap()
            .values();

        // Verify we get the correct data after deletion
        assert_eq!(
            after_deletion_ids.len(),
            5,
            "After deletion: Expected 5 rows, got {}",
            after_deletion_ids.len()
        );
        assert_eq!(
            after_deletion_ids,
            &[0, 2, 4, 6, 8],
            "After deletion: Should return rows [0, 2, 4, 6, 8] with value=true"
        );

        // Verify the actual values are correct
        let after_deletion_values: Vec<bool> = after_deletion["value"]
            .as_any()
            .downcast_ref::<arrow_array::BooleanArray>()
            .unwrap()
            .iter()
            .flatten()
            .collect();

        assert_eq!(
            after_deletion_values,
            vec![true, true, true, true, true],
            "All returned rows should have value=true"
        );

        // Count rows matching "value = true"
        let count_true = ds
            .scan()
            .filter("value")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let count_true_rows: usize = count_true.num_rows();

        // Count rows matching "value = false" (should be 0 after deletion)
        let count_false = ds
            .scan()
            .filter("NOT value")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let count_false_rows: usize = count_false.num_rows();

        // The key assertions: filtered queries should return correct data
        assert_eq!(
            count_true_rows, 5,
            "Should have exactly 5 rows with value=true"
        );
        assert_eq!(
            count_false_rows, 0,
            "Should have 0 rows with value=false after deletion"
        );
    }

    #[tokio::test]
    async fn test_bloomfilter_deletion_then_index() {
        // Reproduces the same bug as #4758 but for bloom filter indexes
        // After deleting rows and creating a bloom filter index, queries return fewer results than expected
        use arrow::datatypes::UInt64Type;
        use lance_datagen::array;
        use lance_index::IndexType;
        use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};

        // Create dataset with 10 rows: alternating string values "apple" and "banana"
        // Rows 0,2,4,6,8 have value="apple", rows 1,3,5,7,9 have value="banana"
        let mut ds = lance_datagen::gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col("value", array::cycle_utf8_literals(&["apple", "banana"]))
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(5))
            .await
            .unwrap();

        // Delete rows where value="banana" (rows 1, 3, 5, 7, 9)
        ds.delete("value = 'banana'").await.unwrap();

        // Verify data before index creation: should have 5 rows with value="apple"
        let before_index = ds
            .scan()
            .filter("value = 'apple'")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        let before_ids = before_index["id"]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap()
            .values();

        assert_eq!(
            before_ids,
            &[0, 2, 4, 6, 8],
            "Before index: should have 5 rows"
        );

        // Create bloom filter index on "value" column with small zone size to ensure the bug is triggered
        #[derive(serde::Serialize)]
        struct BloomParams {
            number_of_items: u64,
            probability: f64,
        }
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter).with_params(
            &BloomParams {
                number_of_items: 5, // Small zone size to ensure multiple zones
                probability: 0.01,
            },
        );
        ds.create_index(&["value"], IndexType::Scalar, None, &params, false)
            .await
            .unwrap();

        let after_index = ds
            .scan()
            .filter("value = 'apple'")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        let after_ids = after_index["id"]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap()
            .values();

        // This assertion verifies the fix works
        assert_eq!(
            after_ids.len(),
            5,
            "Expected 5 rows after index creation, got {}. Only {:?} returned instead of [0, 2, 4, 6, 8]",
            after_ids.len(),
            after_ids
        );
        assert_eq!(
            after_ids,
            &[0, 2, 4, 6, 8],
            "Bloom filter index with deletions returns wrong results"
        );
    }

    #[tokio::test]
    async fn test_bloomfilter_index_then_deletion() {
        // Tests the opposite scenario: create bloom filter index FIRST, then perform deletions
        // Verifies that bloom filter index properly handles deletions that occur after index creation
        use arrow::datatypes::UInt64Type;
        use lance_datagen::array;
        use lance_index::IndexType;
        use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};

        // Create dataset with 10 rows: alternating string values "apple" and "banana"
        // Rows 0,2,4,6,8 have value="apple", rows 1,3,5,7,9 have value="banana"
        let mut ds = lance_datagen::gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col("value", array::cycle_utf8_literals(&["apple", "banana"]))
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(5))
            .await
            .unwrap();

        // Verify initial data: should have 10 rows
        let initial_data = ds.scan().try_into_batch().await.unwrap();

        let initial_count: usize = initial_data.num_rows();
        assert_eq!(initial_count, 10, "Should start with 10 rows");

        // CREATE INDEX FIRST (before deletion)
        #[derive(serde::Serialize)]
        struct BloomParams {
            number_of_items: u64,
            probability: f64,
        }
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter).with_params(
            &BloomParams {
                number_of_items: 5, // Small zone size to ensure multiple zones
                probability: 0.01,
            },
        );
        ds.create_index(&["value"], IndexType::Scalar, None, &params, false)
            .await
            .unwrap();

        // Query with index before deletion - should return all 5 rows with value="apple"
        let before_deletion = ds
            .scan()
            .filter("value = 'apple'")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        let before_deletion_ids = before_deletion["id"]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap()
            .values();

        assert_eq!(
            before_deletion_ids,
            &[0, 2, 4, 6, 8],
            "Before deletion: should return 5 rows with value='apple'"
        );

        // NOW DELETE rows where value="banana" (rows 1, 3, 5, 7, 9)
        ds.delete("value = 'banana'").await.unwrap();

        // Query after deletion - should still return 5 rows with value="apple"
        let after_deletion = ds
            .scan()
            .filter("value = 'apple'")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        let after_deletion_ids = after_deletion["id"]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap()
            .values();

        // Verify we get the correct data after deletion
        assert_eq!(
            after_deletion_ids.len(),
            5,
            "After deletion: Expected 5 rows, got {}",
            after_deletion_ids.len()
        );
        assert_eq!(
            after_deletion_ids,
            &[0, 2, 4, 6, 8],
            "After deletion: Should return rows [0, 2, 4, 6, 8] with value='apple'"
        );

        // Verify the actual values are correct
        let after_deletion_values: Vec<&str> = after_deletion["value"]
            .as_any()
            .downcast_ref::<arrow_array::StringArray>()
            .unwrap()
            .iter()
            .flatten()
            .collect();

        assert_eq!(
            after_deletion_values,
            vec!["apple", "apple", "apple", "apple", "apple"],
            "All returned rows should have value='apple'"
        );

        // Count rows matching "value = 'apple'"
        let count_apple = ds
            .scan()
            .filter("value = 'apple'")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let count_apple_rows: usize = count_apple.num_rows();

        // Count rows matching "value = 'banana'" (should be 0 after deletion)
        let count_banana = ds
            .scan()
            .filter("value = 'banana'")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let count_banana_rows: usize = count_banana.num_rows();

        // The key assertions: filtered queries should return correct data
        assert_eq!(
            count_apple_rows, 5,
            "Should have exactly 5 rows with value='apple'"
        );
        assert_eq!(
            count_banana_rows, 0,
            "Should have 0 rows with value='banana' after deletion"
        );
    }

    // End-to-end: create index → delete a whole fragment → search (via index) →
    // update index → search again.  No deleted rows should ever appear.
    #[tokio::test]
    async fn test_zonemap_search_with_deleted_fragment_before_and_after_update() {
        use arrow::datatypes::Int32Type;
        use lance_datagen::array;
        use lance_index::IndexType;
        use lance_index::optimize::OptimizeOptions;
        use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};

        // 3 fragments × 10 rows: id 0-9 (frag 0), 10-19 (frag 1), 20-29 (frag 2).
        let mut ds = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(10))
            .await
            .unwrap();

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
        ds.create_index(&["id"], IndexType::Scalar, None, &params, false)
            .await
            .unwrap();

        // Delete the middle fragment entirely.
        ds.delete("id >= 10 AND id < 20").await.unwrap();

        // Helper: run a filter scan and return the sorted id values.
        async fn live_ids(ds: &crate::Dataset) -> Vec<i32> {
            let batch = ds
                .scan()
                .filter("id >= 0")
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            let mut ids: Vec<i32> = batch["id"]
                .as_any()
                .downcast_ref::<arrow_array::Int32Array>()
                .unwrap()
                .values()
                .to_vec();
            ids.sort_unstable();
            ids
        }

        // --- Before index update ---
        let ids = live_ids(&ds).await;
        assert_eq!(ids.len(), 20, "expected 20 live rows before index update");
        assert!(
            ids.iter().all(|&id| !(10..20).contains(&id)),
            "deleted fragment rows (id 10-19) must not appear before index update; got: {:?}",
            ids
        );

        // Update the zone map index to reflect the deletion.
        ds.optimize_indices(&OptimizeOptions::new()).await.unwrap();

        // --- After index update ---
        let ids = live_ids(&ds).await;
        assert_eq!(ids.len(), 20, "expected 20 live rows after index update");
        assert!(
            ids.iter().all(|&id| !(10..20).contains(&id)),
            "deleted fragment rows (id 10-19) must not appear after index update; got: {:?}",
            ids
        );
    }

    #[tokio::test]
    async fn test_infer_scalar_index_details_for_builtin_types() {
        use arrow::datatypes::Int32Type;
        use lance_datagen::{ByteCount, array};
        use lance_index::IndexType;
        use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};

        let mut ds = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("text", array::rand_utf8(ByteCount::from(12), false))
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(16))
            .await
            .unwrap();

        let cases = [
            (
                "id",
                "btree_idx",
                ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                "/lance.table.BTreeIndexDetails",
            ),
            (
                "id",
                "bitmap_idx",
                ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
                "/lance.table.BitmapIndexDetails",
            ),
            (
                "id",
                "zonemap_idx",
                ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
                "/lance.table.ZoneMapIndexDetails",
            ),
            (
                "id",
                "bloom_idx",
                ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter),
                "/lance.index.pb.BloomFilterIndexDetails",
            ),
            (
                "text",
                "ngram_idx",
                ScalarIndexParams::for_builtin(BuiltinIndexType::NGram),
                "/lance.table.NGramIndexDetails",
            ),
        ];

        for (col, idx_name, params, expected_type_url) in cases {
            ds.create_index(
                &[col],
                IndexType::Scalar,
                Some(idx_name.to_string()),
                &params,
                false,
            )
            .await
            .unwrap();

            let mut idx = ds
                .load_indices_by_name(idx_name)
                .await
                .unwrap()
                .into_iter()
                .next()
                .unwrap();
            idx.index_details = None;

            // 1. Infer using `idx.files` when present
            let inferred = super::infer_scalar_index_details(&ds, col, &idx)
                .await
                .unwrap();
            assert_eq!(inferred.type_url, expected_type_url);

            // 2. Infer via object store fallback when `idx.files` is absent (new UUID to bypass cache)
            let mut idx_no_files = idx.clone();
            idx_no_files.files = None;
            ds.index_cache.clear().await;
            let inferred_no_files = super::infer_scalar_index_details(&ds, col, &idx_no_files)
                .await
                .unwrap();
            assert_eq!(inferred_no_files.type_url, expected_type_url);
        }
    }

    #[test]
    fn test_fts_training_scan_config_constrained_vs_unconstrained() {
        let params = InvertedIndexParams::default();

        let constrained_256m =
            super::resolve_fts_training_scan_config_for_limit(&params, Some(256 * 1024 * 1024), 16);
        assert_eq!(constrained_256m.batch_size_bytes, 4 * 1024 * 1024);
        assert_eq!(constrained_256m.batch_readahead, 1);
        assert_eq!(constrained_256m.fragment_readahead, Some(1));
        assert_eq!(constrained_256m.io_buffer_size, Some(16 * 1024 * 1024));

        let unconstrained = super::resolve_fts_training_scan_config_for_limit(&params, None, 16);
        assert_eq!(unconstrained.batch_size_bytes, 16 * 1024 * 1024);
        assert!(unconstrained.batch_readahead >= 1 && unconstrained.batch_readahead <= 16);
        assert_eq!(unconstrained.fragment_readahead, None);
        assert_eq!(unconstrained.io_buffer_size, None);
    }

    #[test]
    fn test_value_sorted_training_bounds_matrix_and_read_params_preservation() {
        const MIB: u64 = 1 << 20;

        // 1. 256 MiB cgroup on 16-vCPU host (default pool 2.4 GiB, default readahead 16).
        let b256 = super::resolve_value_sorted_training_bounds(
            Some(256 * MIB),
            None,
            true,
            16 * 150 * MIB,
            16,
            None,
            32 * MIB,
        );
        assert_eq!(b256.mem_pool_size, Some(256 * MIB / 5));
        assert_eq!(
            b256.sort_batch_size,
            Some((256 * MIB / 5 / (256 * 1024)) as usize)
        );
        assert_eq!(b256.batch_size_bytes, Some(2 * MIB));
        assert_eq!(b256.batch_readahead, Some(2));
        assert_eq!(b256.fragment_readahead, Some(1));
        assert_eq!(b256.io_buffer_size, Some(8 * MIB));
        assert_eq!(
            b256.sort_input_batch_bytes,
            Some((256 * MIB / 5 / 6) as usize)
        );
        // Verify 256 MiB pool headroom after sort_spill_reservation_bytes (pool / 3)
        // comfortably exceeds 2 * 12 MiB for Xuanwo's 12 MiB Utf8 key.
        let p256 = b256.mem_pool_size.unwrap();
        assert!(p256 - p256 / 3 >= 2 * 12 * MIB);

        // 2. Tighter explicit ReadParams batch_size_bytes (1 MiB) must NEVER be enlarged.
        let b256_tight_caller = super::resolve_value_sorted_training_bounds(
            Some(256 * MIB),
            None,
            true,
            16 * 150 * MIB,
            16,
            Some(MIB),
            32 * MIB,
        );
        assert_eq!(b256_tight_caller.batch_size_bytes, None);

        // 3. Production 4 GiB / 2 CPU pod: preserves 300 MiB pool, 2 readahead, default batch & IO.
        let b4g_2cpu = super::resolve_value_sorted_training_bounds(
            Some(4096 * MIB),
            None,
            true,
            2 * 150 * MIB,
            2,
            None,
            128 * MIB,
        );
        assert_eq!(b4g_2cpu.mem_pool_size, Some(300 * MIB));
        assert_eq!(b4g_2cpu.sort_batch_size, None);
        assert_eq!(b4g_2cpu.batch_size_bytes, None);
        assert_eq!(b4g_2cpu.sort_input_batch_bytes, Some((16 * MIB) as usize));
        assert_eq!(b4g_2cpu.batch_readahead, None);
        assert_eq!(b4g_2cpu.fragment_readahead, None);
        assert_eq!(b4g_2cpu.io_buffer_size, None);

        // 4. Explicit LANCE_MEM_POOL_SIZE override is preserved (not overwritten), still enables pre-sort cap.
        let b_override = super::resolve_value_sorted_training_bounds(
            Some(256 * MIB),
            Some(12 * MIB),
            true,
            16 * 150 * MIB,
            16,
            None,
            32 * MIB,
        );
        assert_eq!(b_override.mem_pool_size, None);
        assert_eq!(b_override.sort_input_batch_bytes, Some((2 * MIB) as usize));

        // 5. Uncapped host & no override -> completely untouched.
        let uncapped = super::resolve_value_sorted_training_bounds(
            None,
            None,
            true,
            16 * 150 * MIB,
            16,
            None,
            256 * MIB,
        );
        assert_eq!(uncapped, super::ValueSortedTrainingBounds::default());

        // 6. Spilling bypassed -> completely untouched.
        let bypassed = super::resolve_value_sorted_training_bounds(
            Some(256 * MIB),
            None,
            false,
            16 * 150 * MIB,
            16,
            None,
            32 * MIB,
        );
        assert_eq!(bypassed, super::ValueSortedTrainingBounds::default());
    }

    #[tokio::test]
    async fn test_bitmap_v20_wide_and_json_wide_exact_row_addr_parity() {
        use crate::dataset::WriteParams;
        use arrow_array::{
            Array, ArrayRef, RecordBatch, RecordBatchIterator, StringArray, UInt64Array,
        };
        use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
        use lance_arrow::json::JsonArray;
        use lance_file::version::LanceFileVersion;

        // 1. V2.0 legacy format (no byte-bounded decode) with wide 4 KiB strings + nulls across 2 fragments.
        let vals: Vec<Option<String>> = (0..256)
            .map(|i| {
                if i % 17 == 0 {
                    None
                } else {
                    Some(format!("k{:03}_{}", (i * 13) % 16, "w".repeat(4096)))
                }
            })
            .collect();
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "s",
            DataType::Utf8,
            true,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(StringArray::from(
                vals.iter().map(|v| v.as_deref()).collect::<Vec<_>>(),
            ))],
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://v20_wide_bitmap",
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_0),
                max_rows_per_file: 128,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(ds.get_fragments().len(), 2);

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
        ds.create_index(
            &["s"],
            IndexType::Bitmap,
            Some("s_bmp".into()),
            &params,
            true,
        )
        .await
        .unwrap();

        // Full (key, _rowaddr) exact set parity against independent unindexed scan.
        let mut full_scan = ds.scan();
        full_scan
            .project(&["s"])
            .unwrap()
            .with_row_address()
            .use_scalar_index(false);
        let full_batch = full_scan.try_into_batch().await.unwrap();
        let s_col = full_batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let addr_col = full_batch
            .column_by_name(ROW_ADDR)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let mut expected: std::collections::BTreeMap<Option<String>, Vec<u64>> =
            std::collections::BTreeMap::new();
        for i in 0..full_batch.num_rows() {
            let k = s_col.is_valid(i).then(|| s_col.value(i).to_string());
            expected.entry(k).or_default().push(addr_col.value(i));
        }

        for (k, mut exp_addrs) in expected {
            exp_addrs.sort_unstable();
            let filter = match &k {
                Some(v) => format!("s = '{v}'"),
                None => "s IS NULL".to_string(),
            };
            let mut idx_scan = ds.scan();
            idx_scan
                .project::<&str>(&[])
                .unwrap()
                .with_row_address()
                .filter(&filter)
                .unwrap();
            let plan = idx_scan.explain_plan(false).await.unwrap();
            assert!(
                plan.contains("ScalarIndex") || plan.contains("IndexSearch"),
                "{plan}"
            );
            let idx_batch = idx_scan.try_into_batch().await.unwrap();
            let mut actual: Vec<u64> = idx_batch
                .column_by_name(ROW_ADDR)
                .unwrap()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .values()
                .to_vec();
            actual.sort_unstable();
            assert_eq!(actual, exp_addrs, "exact _rowaddr mismatch for key={k:?}");
        }

        // 2. JSON-wrapped Bitmap on wide 4 KiB string path values.
        let json_strings: Vec<Option<String>> = (0..128)
            .map(|i| {
                if i % 19 == 0 {
                    None
                } else {
                    let v = format!("jk{:02}_{}", (i * 7) % 8, "j".repeat(4096));
                    Some(format!(r#"{{"tag":"{v}"}}"#))
                }
            })
            .collect();
        let json_arr: ArrayRef = Arc::new(
            JsonArray::try_from(Arc::new(StringArray::from(
                json_strings
                    .iter()
                    .map(|v| v.as_deref())
                    .collect::<Vec<_>>(),
            )) as ArrayRef)
            .unwrap()
            .into_inner(),
        );
        let jschema = Arc::new(ArrowSchema::new(vec![lance_arrow::json::json_field(
            "doc", true,
        )]));
        let jbatch = RecordBatch::try_new(jschema.clone(), vec![json_arr]).unwrap();
        let mut jds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(jbatch)], jschema),
            "memory://json_wide_bitmap",
            Some(WriteParams {
                max_rows_per_file: 64,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let scalar_params =
            ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
                "path": "tag",
                "target_index_type": "bitmap",
                "target_index_parameters": null,
                "target_data_type": "Utf8",
            }));
        jds.create_index(
            &["doc"],
            IndexType::Scalar,
            Some("doc_tag_bmp".into()),
            &scalar_params,
            true,
        )
        .await
        .unwrap();

        for bucket in 0..8 {
            let target = format!("jk{bucket:02}_{}", "j".repeat(4096));
            let filter = format!("json_get_string(doc, 'tag') = '{target}'");
            let mut indexed = jds.scan();
            indexed
                .project::<&str>(&[])
                .unwrap()
                .with_row_address()
                .filter(&filter)
                .unwrap();
            let mut unindexed = jds.scan();
            unindexed
                .project::<&str>(&[])
                .unwrap()
                .with_row_address()
                .use_scalar_index(false)
                .filter(&filter)
                .unwrap();
            let mut a: Vec<u64> = indexed
                .try_into_batch()
                .await
                .unwrap()
                .column_by_name(ROW_ADDR)
                .unwrap()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .values()
                .to_vec();
            let mut b: Vec<u64> = unindexed
                .try_into_batch()
                .await
                .unwrap()
                .column_by_name(ROW_ADDR)
                .unwrap()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .values()
                .to_vec();
            a.sort_unstable();
            b.sort_unstable();
            assert!(!a.is_empty());
            assert_eq!(
                a, b,
                "JSON bitmap exact _rowaddr mismatch for bucket {bucket}"
            );
        }
    }

    #[tokio::test]
    async fn test_bitmap_12mib_key_constrained_e2e_single_and_multi_fragment_spill_merge() {
        use crate::dataset::WriteParams;
        use arrow_array::{RecordBatch, RecordBatchIterator, StringArray, UInt64Array};
        use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
        use datafusion::logical_expr::{col, lit};

        const LIMIT_256M: u64 = 256 * 1024 * 1024;
        const KEY_12M: usize = 12 * 1024 * 1024;
        const LIMIT_40M: u64 = 40 * 1024 * 1024;
        const KEY_1400K: usize = 1400 * 1024;

        async fn scan_addrs_expr(
            ds: &Dataset,
            expr: datafusion::logical_expr::Expr,
            use_index: bool,
            require_index_plan: bool,
        ) -> Vec<u64> {
            let mut scan = ds.scan();
            scan.project::<&str>(&[])
                .unwrap()
                .with_row_address()
                .use_scalar_index(use_index)
                .filter_expr(expr);
            if require_index_plan {
                let plan = scan.explain_plan(false).await.unwrap();
                assert!(
                    plan.contains("ScalarIndex") || plan.contains("IndexSearch"),
                    "expected indexed scan plan, got: {plan}"
                );
            }
            let batch = scan.try_into_batch().await.unwrap();
            let mut addrs = if batch.num_rows() == 0 {
                Vec::new()
            } else {
                batch
                    .column_by_name(ROW_ADDR)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            };
            addrs.sort_unstable();
            addrs
        }

        // 1. Small E2E fixture: 12 MiB key (with duplicate!) + smaller keys + NULLs,
        // verifying indexed execution and exact _rowaddr parity for EVERY key and IS NULL.
        let mut big_key = String::with_capacity(KEY_12M);
        big_key.push_str("huge_12m_");
        big_key.extend(std::iter::repeat_n('m', KEY_12M - big_key.len()));
        let small_a = "alpha_key".to_string();
        let small_b = "omega_key".to_string();

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "col",
            DataType::Utf8,
            true,
        )]));
        let rows: Vec<Option<&str>> = vec![
            Some(small_b.as_str()),
            None,
            Some(big_key.as_str()),
            Some(small_a.as_str()),
            None,
            Some(big_key.as_str()),
            Some(small_a.as_str()),
        ];
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(StringArray::from(rows))]).unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            "memory://bitmap_12m_small_e2e",
            Some(WriteParams {
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
        super::TEST_TRAINING_MEMORY_LIMIT
            .scope(LIMIT_256M, async {
                ds.create_index(
                    &["col"],
                    IndexType::Bitmap,
                    Some("col_idx".into()),
                    &params,
                    true,
                )
                .await
            })
            .await
            .unwrap();

        for key in [&big_key, &small_a, &small_b] {
            let idx = scan_addrs_expr(&ds, col("col").eq(lit(key.clone())), true, true).await;
            let raw = scan_addrs_expr(&ds, col("col").eq(lit(key.clone())), false, false).await;
            assert!(!idx.is_empty());
            assert_eq!(
                idx,
                raw,
                "exact _rowaddr mismatch for key len={}",
                key.len()
            );
        }
        let idx_null = scan_addrs_expr(&ds, col("col").is_null(), true, false).await;
        let raw_null = scan_addrs_expr(&ds, col("col").is_null(), false, false).await;
        assert_eq!(idx_null.len(), 2);
        assert_eq!(idx_null, raw_null, "exact _rowaddr mismatch for IS NULL");

        // 2. Multi-fragment: a 40 MiB cgroup takes the constrained scan bounds (1 MiB
        // batches, 4 MiB I/O buffer, one fragment at a time) with an 8 MiB sort pool,
        // which can seat only a few of these 1.4 MiB keys per merge pass.
        let mut keys_8 = Vec::with_capacity(8);
        let mut batches_8 = Vec::with_capacity(8);
        for i in (0..8usize).rev() {
            let mut k = format!("k{i:02}_");
            k.extend(std::iter::repeat_n(
                (b'a' + i as u8) as char,
                KEY_1400K - k.len(),
            ));
            let b = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(StringArray::from(vec![Some(k.as_str())]))],
            )
            .unwrap();
            keys_8.push(k);
            batches_8.push(Ok(b));
        }
        let mut ds8 = Dataset::write(
            RecordBatchIterator::new(batches_8, schema.clone()),
            "memory://bitmap_8x_spill_merge",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(ds8.get_fragments().len(), 4);

        super::TEST_TRAINING_MEMORY_LIMIT
            .scope(LIMIT_40M, async {
                ds8.create_index(
                    &["col"],
                    IndexType::Bitmap,
                    Some("col_idx".into()),
                    &params,
                    true,
                )
                .await
            })
            .await
            .unwrap();

        for key in &keys_8 {
            let idx = scan_addrs_expr(&ds8, col("col").eq(lit(key.clone())), true, true).await;
            let raw = scan_addrs_expr(&ds8, col("col").eq(lit(key.clone())), false, false).await;
            assert_eq!(idx.len(), 1);
            assert_eq!(idx, raw, "8x1.4MiB exact _rowaddr mismatch");
        }
    }

    mod warm_open_tests {
        use super::*;
        use crate::dataset::{ColumnAlteration, ReadParams, WriteParams};
        use crate::session::Session;
        use arrow_array::{
            Array, Int32Array, ListArray, RecordBatch, RecordBatchIterator, StringArray,
            StructArray,
        };
        use arrow_buffer::OffsetBuffer;
        use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
        use lance_core::cache::QuickCacheBackend;
        use lance_index::scalar::inverted::InvertedIndexParams;
        use lance_index::scalar::list_element::{ListElementIndex, ListElementIndexParams};
        use lance_io::storage::{BackendWrapper, StorageBackend, StorageRegistry};

        #[tokio::test]
        async fn test_warm_scalar_open_fast_path_reuses_live_handles() {
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new("text", DataType::Utf8, false),
            ]));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
                    Arc::new(StringArray::from(vec![
                        "lance fast search",
                        "lance concurrent open",
                        "warm cache handle",
                        "zero clone reuse",
                    ])),
                ],
            )
            .unwrap();

            let session = Arc::new(Session::with_index_cache_backend(
                Arc::new(QuickCacheBackend::with_capacity(32 * 1024 * 1024)),
                8 * 1024 * 1024,
                Default::default(),
            ));
            let mut ds = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                "memory://warm_open_fast_path",
                Some(WriteParams {
                    session: Some(session),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();

            ds.create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_idx".into()),
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
            ds.create_index(
                &["id"],
                IndexType::Scalar,
                Some("id_zm".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
                true,
            )
            .await
            .unwrap();

            let indices = ds.load_indices().await.unwrap();
            let fts_meta = indices.iter().find(|i| i.name == "text_idx").unwrap();
            let zm_meta = indices.iter().find(|i| i.name == "id_zm").unwrap();

            // 1. Whole-segment FTS open reuses the exact Arc<InvertedIndex> while live.
            let h1 = open_inverted_index_partitions(
                &ds,
                "text",
                &fts_meta.uuid,
                None,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            let h2 = open_inverted_index_partitions(
                &ds,
                "text",
                &fts_meta.uuid,
                None,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            assert!(
                Arc::ptr_eq(&h1, &h2),
                "warm whole-segment FTS open must reuse exact Arc<InvertedIndex>"
            );
            let part_ids = h1.partition_ids();
            assert!(!part_ids.is_empty());

            // Dropping both handles releases the cached live_index weak ref (#9937).
            let h1_ptr = Arc::as_ptr(&h1) as usize;
            drop(h1);
            drop(h2);
            let h3 = open_inverted_index_partitions(
                &ds,
                "text",
                &fts_meta.uuid,
                None,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            assert_ne!(
                Arc::as_ptr(&h3) as usize,
                h1_ptr,
                "after all live handles drop, rebind must produce a fresh Arc (#9937)"
            );
            drop(h3);

            // 2. Partition-scoped FTS open reuses exact Arc<InvertedIndex> while live.
            let p1 = open_inverted_index_partitions(
                &ds,
                "text",
                &fts_meta.uuid,
                Some(&part_ids[..1]),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            let p2 = open_inverted_index_partitions(
                &ds,
                "text",
                &fts_meta.uuid,
                Some(&part_ids[..1]),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            assert!(
                Arc::ptr_eq(&p1, &p2),
                "warm partition-scoped FTS open must reuse exact Arc<InvertedIndex>"
            );
            drop(p1);
            drop(p2);

            // 3. ZoneMap pruning open hits warm fast path, bypasses cold admission, and returns guard=None.
            let cold_admits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let admit_count = cold_admits.clone();
            let (z1, g1) = open_scalar_index_from_metadata_admitted(
                &ds,
                "id",
                zm_meta,
                indices.as_ref(),
                None,
                None,
                &NoOpMetricsCollector,
                || {
                    let admit_count = admit_count.clone();
                    async move {
                        admit_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        42usize
                    }
                },
                |_, _| {},
            )
            .await
            .unwrap();
            assert_eq!(g1, Some(42));
            assert_eq!(cold_admits.load(std::sync::atomic::Ordering::Relaxed), 1);

            let admit_count = cold_admits.clone();
            let (z2, g2) = open_scalar_index_from_metadata_admitted(
                &ds,
                "id",
                zm_meta,
                indices.as_ref(),
                None,
                None,
                &NoOpMetricsCollector,
                || {
                    let admit_count = admit_count.clone();
                    async move {
                        admit_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        99usize
                    }
                },
                |_, _| {},
            )
            .await
            .unwrap();
            assert!(
                Arc::ptr_eq(&z1, &z2),
                "warm ZoneMap open must reuse exact Arc"
            );
            assert_eq!(g2, None, "warm ZoneMap open must bypass cold admission");
            assert_eq!(cold_admits.load(std::sync::atomic::Ordering::Relaxed), 1);
        }

        #[tokio::test]
        async fn test_warm_scalar_open_two_live_sessions_isolated() {
            let tmp = lance_core::utils::tempfile::TempStrDir::default();
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new("text", DataType::Utf8, false),
            ]));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![1, 2, 3])),
                    Arc::new(StringArray::from(vec![
                        "session isolation test",
                        "shared backend storage",
                        "concurrent live handles",
                    ])),
                ],
            )
            .unwrap();

            let shared_backend = Arc::new(QuickCacheBackend::with_capacity(32 * 1024 * 1024));
            let shared_registry = Arc::new(StorageRegistry::default());
            let session_a = Arc::new(Session::with_index_cache_backend(
                shared_backend.clone(),
                8 * 1024 * 1024,
                shared_registry.clone(),
            ));
            let session_b = Arc::new(Session::with_index_cache_backend(
                shared_backend,
                8 * 1024 * 1024,
                shared_registry,
            ));

            let mut ds_a = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                tmp.as_str(),
                Some(WriteParams {
                    session: Some(session_a),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            ds_a.create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_idx".into()),
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
            ds_a.create_index(
                &["id"],
                IndexType::Scalar,
                Some("id_zm".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
                true,
            )
            .await
            .unwrap();

            let ds_b = crate::dataset::builder::DatasetBuilder::from_uri(tmp.as_str())
                .with_read_params(ReadParams {
                    session: Some(session_b),
                    ..Default::default()
                })
                .load()
                .await
                .unwrap();

            // Both datasets share the exact same Arc<Storage> via shared_registry.
            assert!(Arc::ptr_eq(
                &ds_a.table_state.storage,
                &ds_b.table_state.storage
            ));

            let indices = ds_a.load_indices().await.unwrap();
            let fts_meta = indices.iter().find(|i| i.name == "text_idx").unwrap();
            let zm_meta = indices.iter().find(|i| i.name == "id_zm").unwrap();

            // Hold Session A's FTS handle live while Session B opens the same segment.
            let fts_a = open_inverted_index_partitions(
                &ds_a,
                "text",
                &fts_meta.uuid,
                None,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            let fts_b = open_inverted_index_partitions(
                &ds_b,
                "text",
                &fts_meta.uuid,
                None,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            assert!(
                !Arc::ptr_eq(&fts_a, &fts_b),
                "simultaneously live Session B must not reuse Session A's FTS handle"
            );

            let zm_a = open_scalar_index(&ds_a, "id", zm_meta, &NoOpMetricsCollector)
                .await
                .unwrap();
            let zm_b = open_scalar_index(&ds_b, "id", zm_meta, &NoOpMetricsCollector)
                .await
                .unwrap();
            assert!(
                !Arc::ptr_eq(&zm_a, &zm_b),
                "simultaneously live Session B must not reuse Session A's ZoneMap handle"
            );

            // Drop Session A completely and verify Session B's handle still serves
            // queries using its own live cache state rather than Session A's dropped state.
            let session_b_hits_before = ds_b.session.cache_diagnostics().index.activity.hits;
            drop(fts_a);
            drop(zm_a);
            drop(ds_a);
            let query = lance_index::scalar::TokenQuery::TokensContains("isolation".to_string());
            for _ in 0..2 {
                let rows = match fts_b.search(&query, &NoOpMetricsCollector).await.unwrap() {
                    lance_index::scalar::SearchResult::Exact(rows)
                    | lance_index::scalar::SearchResult::AtMost(rows) => rows,
                    other => panic!("unexpected FTS search result: {other:?}"),
                };
                assert_eq!(rows.true_rows().row_addrs().unwrap().count(), 1);
            }
            assert!(
                ds_b.session.cache_diagnostics().index.activity.hits > session_b_hits_before,
                "Session B's FTS handle must record cache hits on its own live Session B cache"
            );
        }

        #[tokio::test]
        async fn test_warm_scalar_open_wrapped_storage_and_list_element_rename() {
            #[derive(Debug)]
            struct IdentityWrapper;
            impl BackendWrapper for IdentityWrapper {
                fn wrap(
                    &self,
                    _store_prefix: &str,
                    store: Arc<dyn StorageBackend>,
                ) -> Arc<dyn StorageBackend> {
                    store
                }
            }

            let elem_fields = Fields::from(vec![ArrowField::new("label", DataType::Utf8, true)]);
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("text", DataType::Utf8, false),
                ArrowField::new(
                    "detections",
                    DataType::List(Arc::new(ArrowField::new(
                        "item",
                        DataType::Struct(elem_fields.clone()),
                        true,
                    ))),
                    true,
                ),
            ]));
            let struct_arr = StructArray::new(
                elem_fields,
                vec![Arc::new(StringArray::from(vec!["cat", "dog"])) as arrow_array::ArrayRef],
                None,
            );
            let list_arr = ListArray::new(
                Arc::new(ArrowField::new(
                    "item",
                    struct_arr.data_type().clone(),
                    true,
                )),
                OffsetBuffer::new(vec![0i32, 1, 2].into()),
                Arc::new(struct_arr),
                None,
            );
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from(vec!["cat alpha", "dog beta"])),
                    Arc::new(list_arr),
                ],
            )
            .unwrap();

            let session = Arc::new(Session::with_index_cache_backend(
                Arc::new(QuickCacheBackend::with_capacity(32 * 1024 * 1024)),
                8 * 1024 * 1024,
                Default::default(),
            ));
            let mut ds = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                "memory://warm_open_wrapper_and_rename",
                Some(WriteParams {
                    session: Some(session),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();

            ds.create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_idx".into()),
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
            let le_params = ScalarIndexParams {
                index_type: lance_index::scalar::list_element::ListElementIndexPlugin
                    .name()
                    .to_string(),
                params: Some(
                    serde_json::to_string(&ListElementIndexParams {
                        keys: vec!["label".to_string()],
                        zone_size: None,
                    })
                    .unwrap(),
                ),
            };
            ds.create_index(
                &["detections"],
                IndexType::Scalar,
                Some("det_idx".into()),
                &le_params,
                true,
            )
            .await
            .unwrap();

            // 1. Wrapped Storage on the same Session misses the fast path and rebinds.
            let indices = ds.load_indices().await.unwrap();
            let fts_meta = indices.iter().find(|i| i.name == "text_idx").unwrap();
            let plain_fts = open_inverted_index_partitions(
                &ds,
                "text",
                &fts_meta.uuid,
                None,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            let wrapped_ds =
                ds.with_backend_wrappers([Arc::new(IdentityWrapper) as Arc<dyn BackendWrapper>]);
            let wrapped_fts = open_inverted_index_partitions(
                &wrapped_ds,
                "text",
                &fts_meta.uuid,
                None,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            assert!(
                !Arc::ptr_eq(&plain_fts, &wrapped_fts),
                "wrapped Storage must miss warm fast path and rebind"
            );
            drop(plain_fts);
            drop(wrapped_fts);

            // 2. Warm ListElementIndex cached before a key-field rename must still reload
            // with the renamed key name rather than returning the stale cached handle.
            let le_meta = indices
                .iter()
                .find(|i| i.name == "det_idx")
                .unwrap()
                .clone();
            let before = open_scalar_index(&ds, "detections", &le_meta, &NoOpMetricsCollector)
                .await
                .unwrap();
            let before_le = before.as_any().downcast_ref::<ListElementIndex>().unwrap();
            assert_eq!(before_le.key_names(), &["label".to_string()]);

            ds.alter_columns(&[ColumnAlteration::new("detections.item.label".to_string())
                .rename("tag".to_string())])
                .await
                .unwrap();
            let after = open_scalar_index(&ds, "detections", &le_meta, &NoOpMetricsCollector)
                .await
                .unwrap();
            let after_le = after.as_any().downcast_ref::<ListElementIndex>().unwrap();
            assert_eq!(
                after_le.key_names(),
                &["tag".to_string()],
                "ListElementIndex rename must bypass warm fast path and reload with new key name"
            );
            assert!(!Arc::ptr_eq(&before, &after));
        }

        #[tokio::test]
        async fn test_warm_scalar_open_btree_zero_scalar_cache_misses_and_bloomfilter_rebinds() {
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("k", DataType::Int32, false),
                ArrowField::new("bf", DataType::Int32, false),
            ]));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
                    Arc::new(Int32Array::from(vec![10, 20, 30, 40])),
                ],
            )
            .unwrap();

            let session = Arc::new(Session::with_index_cache_backend(
                Arc::new(QuickCacheBackend::with_capacity(32 * 1024 * 1024)),
                8 * 1024 * 1024,
                Default::default(),
            ));
            let mut ds = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                "memory://warm_open_btree_and_bloomfilter",
                Some(WriteParams {
                    session: Some(session.clone()),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();

            ds.create_index(
                &["k"],
                IndexType::BTree,
                Some("k_btree".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                true,
            )
            .await
            .unwrap();
            ds.create_index(
                &["bf"],
                IndexType::Scalar,
                Some("bf_idx".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter),
                true,
            )
            .await
            .unwrap();

            let indices = ds.load_indices().await.unwrap();
            let btree_meta = indices.iter().find(|i| i.name == "k_btree").unwrap();
            let bf_meta = indices.iter().find(|i| i.name == "bf_idx").unwrap();

            // Warm BTree open must never probe `ScalarIndexCacheKey` (0 "ScalarIndex" misses).
            let _ = open_scalar_index(&ds, "k", btree_meta, &NoOpMetricsCollector)
                .await
                .unwrap();
            let scalar_misses = || {
                let session = session.clone();
                async move {
                    session
                        .cache_diagnostics_by_type(
                            lance_core::cache::CacheSnapshotMode::Approximate,
                        )
                        .await
                        .index
                        .by_type
                        .unwrap()
                        .activity
                        .iter()
                        .find(|t| t.type_name == "ScalarIndex")
                        .map_or(0, |t| t.activity.misses)
                }
            };
            let before_scalar_misses = scalar_misses().await;

            for _ in 0..5 {
                let _ = open_scalar_index(&ds, "k", btree_meta, &NoOpMetricsCollector)
                    .await
                    .unwrap();
            }
            let after_scalar_misses = scalar_misses().await;
            assert_eq!(
                after_scalar_misses, before_scalar_misses,
                "BTreeIndex warm opens must incur 0 ScalarIndexCacheKey probes/misses"
            );

            // BloomFilterPlugin opts out of pre-store live reuse so per-request rebinding stays intact.
            assert!(
                !lance_index::scalar::bloomfilter::BloomFilterIndexPlugin
                    .supports_live_cache_reuse()
            );
            assert!(!lance_index::scalar::btree::BTreeIndexPlugin.supports_live_cache_reuse());
            assert!(lance_index::scalar::inverted::InvertedIndexPlugin.supports_live_cache_reuse());
            assert!(lance_index::scalar::zonemap::ZoneMapIndexPlugin.supports_live_cache_reuse());
            let bf1 = open_scalar_index(&ds, "bf", bf_meta, &NoOpMetricsCollector)
                .await
                .unwrap();
            let bf2 = open_scalar_index(&ds, "bf", bf_meta, &NoOpMetricsCollector)
                .await
                .unwrap();
            assert!(
                !Arc::ptr_eq(&bf1, &bf2),
                "BloomFilterIndex must continue rebinding per request"
            );
        }

        #[tokio::test]
        async fn test_scalar_build_and_merge_share_single_peak_recording_pool_with_zero_leaks() {
            use arrow_array::{
                RecordBatch, RecordBatchIterator, StringArray,
                builder::{ListBuilder, StringBuilder},
            };
            use lance_arrow::json::{JsonArray, json_field};
            use lance_index::optimize::OptimizeOptions;
            use lance_index::scalar::json::JsonIndexParameters;

            let obs = Arc::new(std::sync::Mutex::new(Vec::<(usize, usize)>::new()));
            let make_batch = |start: i32, count: i32| {
                let mut labels = ListBuilder::new(StringBuilder::new());
                let mut jsons = Vec::with_capacity(count as usize);
                let mut strs = Vec::with_capacity(count as usize);
                let mut cats = Vec::with_capacity(count as usize);
                for i in start..(start + count) {
                    strs.push(format!("key_{i:06}"));
                    cats.push(format!("cat_{}", i % 16));
                    labels.values().append_value(format!("lbl_{}", i % 12));
                    labels.append(true);
                    jsons.push(format!(r#"{{"score":{i}}}"#));
                }
                let json_arr =
                    JsonArray::try_from_iter(jsons.iter().map(|s| Some(s.as_str()))).unwrap();
                let schema = Arc::new(ArrowSchema::new(vec![
                    ArrowField::new("k", DataType::Utf8, false),
                    ArrowField::new("cat", DataType::Utf8, false),
                    ArrowField::new(
                        "tags",
                        DataType::List(Arc::new(ArrowField::new("item", DataType::Utf8, true))),
                        true,
                    ),
                    json_field("doc", true),
                ]));
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(StringArray::from(strs)),
                        Arc::new(StringArray::from(cats)),
                        Arc::new(labels.finish()),
                        Arc::new(json_arr.into_inner()),
                    ],
                )
                .unwrap()
            };

            let batch1 = make_batch(0, 512);
            let schema = batch1.schema();
            let mut ds = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch1)], schema.clone()),
                "memory://scalar_shared_memory_pool_e2e",
                None,
            )
            .await
            .unwrap();

            TEST_TRAINING_MEMORY_LIMIT
                .scope(128 << 20, async {
                    TEST_SCALAR_BUILD_POOL_OBS
                        .scope(Arc::clone(&obs), async {
                            ds.create_index(
                                &["k"],
                                IndexType::BTree,
                                Some("k_btree".into()),
                                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                                true,
                            )
                            .await
                            .unwrap();
                            ds.create_index(
                                &["cat"],
                                IndexType::Bitmap,
                                Some("cat_bitmap".into()),
                                &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
                                true,
                            )
                            .await
                            .unwrap();
                            ds.create_index(
                                &["tags"],
                                IndexType::LabelList,
                                Some("tags_ll".into()),
                                &ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList),
                                true,
                            )
                            .await
                            .unwrap();
                            let json_params: ScalarIndexParams = JsonIndexParameters::new(
                                "score",
                                ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                            )
                            .into();
                            ds.create_index(
                                &["doc"],
                                IndexType::Scalar,
                                Some("doc_json".into()),
                                &json_params,
                                true,
                            )
                            .await
                            .unwrap();

                            // Append a second fragment and run optimize_indices (delta + merge)
                            // to exercise RowMergePlan::execute across all four scalar families.
                            let batch2 = make_batch(512, 512);
                            ds.append(
                                RecordBatchIterator::new(vec![Ok(batch2)], schema.clone()),
                                None,
                            )
                            .await
                            .unwrap();
                            ds.optimize_indices(&OptimizeOptions::merge(1))
                                .await
                                .unwrap();
                        })
                        .await;
                })
                .await;

            let observations = obs.lock().unwrap().clone();
            assert!(
                observations.len() >= 8,
                "expected build + merge pool observations across all 4 scalar families, got {}",
                observations.len()
            );
            for (i, (peak, leaked)) in observations.iter().enumerate() {
                assert!(
                    *peak > 0,
                    "observation {i} recorded peak_reserved == 0 (pool not threaded)"
                );
                assert_eq!(
                    *leaked, 0,
                    "observation {i} leaked {leaked} reserved bytes after completion"
                );
            }

            // Query parity across all four indices post-merge.
            let btree_rows = ds
                .scan()
                .filter("k = 'key_000777'")
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(btree_rows.num_rows(), 1);
            let bitmap_rows = ds
                .scan()
                .filter("cat = 'cat_3'")
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(bitmap_rows.num_rows(), 64);
        }
    }
}
