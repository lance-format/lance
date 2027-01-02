// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Replay authoritative input values without retaining the vector stream in memory.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_array::{Array, ListArray, RecordBatch, cast::AsArray};
use arrow_schema::DataType;
use futures::{StreamExt, TryStreamExt, stream};
use lance_arrow::RecordBatchExt;
use lance_arrow::ipc::{read_ipc_stream_single, write_ipc_stream};
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use lance_io::spill::{PreparedSpillIo, Spill, SpillMetrics, SpillResources, SpillStore};
use lance_io::stream::BatchStream;
use lance_io::traits::Writer;
use tokio::io::AsyncWriteExt;

/// Default operation-level physical temp-disk spill cap (1200 MiB) applied
/// proactively across shuffle, dataset replay, and PQ transpose scratch even
/// on uncapped `Session::default()`. Sized cleanly below 1.25 GiB (1280 MiB)
/// so pure append/merge operations up to ~1.1 GiB stay single-window (`M == 1`)
/// with zero extra remote re-scans while still capping uncapped operations.
pub(in crate::index::vector) const DEFAULT_OPERATION_SPILL_BUDGET_BYTES: u64 = 1200 * 1024 * 1024;

/// Maximum raw vector replay size (64 MiB) cached for `RawVectorSource::Dataset`
/// before switching to zero-spill direct snapshot fragment replay.
pub(in crate::index::vector) const DEFAULT_DATASET_RAW_REPLAY_CAP_BYTES: u64 = 64 * 1024 * 1024;

struct OptimizePreparedSpillIo;

impl PreparedSpillIo for OptimizePreparedSpillIo {
    fn start(self: Box<Self>) -> Result<Box<dyn Send + Sync>> {
        Ok(Box::new(()))
    }
}

/// Cap single spill write-buffer pass-through allocations at 256 KiB when
/// running under a tight memory limit (`<= 4 GiB`). On ample-memory hosts,
/// `None` lets `LocalSpillWriter` use its single-syscall large-write
/// pass-through without chunking; under tight cgroups, rejecting pass-through
/// reservations `> 256 KiB` steers `LocalSpillWriter` onto its recycled 256 KiB
/// `spare_buffer` path so multi-MiB IPC batches do not allocate unrecycled
/// buffers across Tokio/blocking threads and inflate glibc arenas.
const CONSTRAINED_SPILL_WRITE_BUFFER_BYTES: usize = 256 * 1024;

/// Lightweight private `SpillResources` adapter used to construct an
/// `OperationSpillScope` via `SpillStore::scope_with_resources` without adding
/// any new methods to `pub trait SpillStore`.
#[derive(Debug)]
struct OptimizeSpillResources {
    max_write_buffer_bytes: Option<usize>,
}

impl OptimizeSpillResources {
    fn for_current_memory_limit() -> Self {
        Self::with_max_write_buffer_bytes(
            super::is_constrained_heap_limit().then_some(CONSTRAINED_SPILL_WRITE_BUFFER_BYTES),
        )
    }

    fn with_max_write_buffer_bytes(max_write_buffer_bytes: Option<usize>) -> Self {
        Self {
            max_write_buffer_bytes,
        }
    }
}

impl SpillResources for OptimizeSpillResources {
    fn check_open(&self, _stage: &str) -> Result<()> {
        Ok(())
    }

    fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>> {
        if stage == "spill write buffer"
            && let Some(limit) = self.max_write_buffer_bytes
            && bytes > limit
        {
            return Err(Error::execution(format!(
                "{stage}: buffer size {bytes} exceeds constrained spill write buffer limit {limit}"
            )));
        }
        Ok(Box::new(()))
    }

    fn prepare_io(&self, _stage: &'static str) -> Result<Box<dyn PreparedSpillIo>> {
        Ok(Box::new(OptimizePreparedSpillIo))
    }
}

/// Single backing-bound spill scope shared across planning, shuffle, PQ
/// transposition, and retries of one IVF index build/optimize operation.
#[derive(Clone)]
pub(in crate::index::vector) struct OperationSpillScope {
    store: Arc<dyn SpillStore>,
    metrics: Option<Arc<SpillMetrics>>,
    effective_cap_bytes: Arc<AtomicU64>,
}

impl OperationSpillScope {
    pub(in crate::index::vector) fn new(
        parent: &Arc<dyn SpillStore>,
        cap_bytes: u64,
    ) -> Result<Self> {
        let cap_bytes = cap_bytes.max(1);
        let (store, metrics) = parent.scope_with_resources(
            Some(cap_bytes),
            Arc::new(OptimizeSpillResources::for_current_memory_limit()),
        )?;
        Ok(Self {
            store,
            metrics: Some(metrics),
            effective_cap_bytes: Arc::new(AtomicU64::new(cap_bytes)),
        })
    }

    pub(in crate::index::vector) fn default_for_session(
        parent: &Arc<dyn SpillStore>,
    ) -> Result<Self> {
        Self::new(parent, DEFAULT_OPERATION_SPILL_BUDGET_BYTES)
    }

    /// Create an operation-level spill scope when `parent` supports
    /// `scope_with_resources`. Custom `SpillStore` backends that only implement
    /// `new_spill` and inherit default `Error::NotSupported` fall back to
    /// `Ok(None)` so both fresh builds and `optimize_indices()` continue using
    /// the caller's `SpillStore` directly; operational errors always propagate.
    pub(in crate::index::vector) fn try_default_for_session(
        parent: &Arc<dyn SpillStore>,
    ) -> Result<Option<Self>> {
        match Self::default_for_session(parent) {
            Ok(scope) => Ok(Some(scope)),
            Err(Error::NotSupported { .. }) => Ok(None),
            Err(err) => Err(err),
        }
    }

    pub(in crate::index::vector) fn store(&self) -> &Arc<dyn SpillStore> {
        &self.store
    }

    pub(in crate::index::vector) fn cap_bytes(&self) -> u64 {
        self.effective_cap_bytes.load(Ordering::Relaxed)
    }

    /// Tighten the observed cap after hitting a stricter parent `DiskQuota`.
    pub(in crate::index::vector) fn record_disk_cap(&self, cap_bytes: u64) {
        self.effective_cap_bytes
            .fetch_min(cap_bytes.max(1), Ordering::Relaxed);
    }

    /// Observational live charged bytes (authoritative enforcement is `DiskQuota`).
    pub(in crate::index::vector) fn charged_bytes(&self) -> u64 {
        self.metrics
            .as_ref()
            .map_or(0, |metrics| metrics.snapshot().charged_bytes)
    }

    /// Observational remaining headroom under this scope's effective cap.
    pub(in crate::index::vector) fn remaining_bytes(&self) -> u64 {
        self.cap_bytes().saturating_sub(self.charged_bytes())
    }

    #[cfg(test)]
    pub(in crate::index::vector) fn metrics(&self) -> Option<&Arc<SpillMetrics>> {
        self.metrics.as_ref()
    }
}

use super::{RAW_VECTOR_FETCH_BYTES, slice_evenly, split_multivector_rows};
use crate::index::vector::utils::{get_column_from_batch, multivector_row_bytes};

/// Expose the selected vector as the literal column expected by IVF transforms.
/// Prepared assignments/codes are excluded, and nested parent nulls stay null.
pub(super) fn raw_vector_batch(batch: &RecordBatch, column: &str) -> Result<RecordBatch> {
    let schema = batch.schema();
    let (field, vectors) = if let Some((index, field)) = schema.column_with_name(column) {
        (field.clone(), batch.column(index).clone())
    } else {
        let path = lance_core::datatypes::parse_field_path(column)?;
        let (root, nested) = path
            .split_first()
            .ok_or_else(|| Error::invalid_input("empty vector field path"))?;
        let (index, root_field) = schema
            .column_with_name(root)
            .ok_or_else(|| Error::invalid_input(format!("missing vector column {column}")))?;
        let mut field = root_field.clone();
        let mut vectors = batch.column(index).clone();
        let mut validity = None;
        let mut nullable = field.is_nullable();
        for name in nested {
            let parent = vectors.as_struct_opt().ok_or_else(|| {
                Error::invalid_input(format!("non-struct parent for vector column {column}"))
            })?;
            validity = arrow_buffer::NullBuffer::union(validity.as_ref(), parent.nulls());
            let index = parent
                .fields()
                .iter()
                .position(|field| field.name() == name)
                .ok_or_else(|| {
                    Error::invalid_input(format!("missing vector field {name} in {column}"))
                })?;
            field = parent.fields()[index].as_ref().clone();
            nullable |= field.is_nullable();
            vectors = parent.column(index).clone();
        }
        if validity.is_some() {
            let nulls = arrow_buffer::NullBuffer::union(validity.as_ref(), vectors.nulls());
            vectors =
                arrow_array::make_array(vectors.to_data().into_builder().nulls(nulls).build()?);
        }
        (field.with_name(column).with_nullable(nullable), vectors)
    };
    let (id_index, id_field) = schema
        .column_with_name(lance_core::ROW_ID)
        .ok_or_else(|| Error::invalid_input("IVF raw input is missing _rowid"))?;
    let schema = arrow_schema::Schema::new_with_metadata(
        vec![id_field.clone(), field],
        schema.metadata().clone(),
    );
    Ok(RecordBatch::try_new(
        Arc::new(schema),
        vec![batch.column(id_index).clone(), vectors],
    )?)
}

/// Limit the decoded values passed to serialization and assignment. Slices can
/// still retain the caller's original buffers until its batch is exhausted.
pub(super) fn bound_raw_input(input: BatchStream, column: &str, budget: usize) -> BatchStream {
    let column = column.to_owned();
    input
        .map(move |batch| {
            let batch = raw_vector_batch(&batch?, &column)?;
            bound_raw_batch(batch, &column, budget)
                .map(|batches| stream::iter(batches.into_iter().map(Ok)))
        })
        .try_flatten()
        .boxed()
}

/// Coalesce consecutive small multivector batches (such as single-row
/// constrained multivector scans) up to `budget` before writing a replay spill
/// so the spill range table stays bounded by `O(bytes / budget)` rather than
/// `O(rows)`. Non-multivector (`FixedSizeList`) batches and multivector batches
/// already at least `budget / 2` pass through without copying.
pub(super) fn coalesce_raw_input(input: BatchStream, column: &str, budget: usize) -> BatchStream {
    struct CoalescingRawInput {
        input: BatchStream,
        column: String,
        budget: usize,
        ready: VecDeque<RecordBatch>,
        compacted: Vec<RecordBatch>,
        compacted_retained: usize,
        small: Vec<RecordBatch>,
        small_retained: usize,
        pending_bytes: usize,
        exhausted: bool,
    }

    impl CoalescingRawInput {
        fn has_pending(&self) -> bool {
            !self.compacted.is_empty() || !self.small.is_empty()
        }

        fn pending_schema(&self) -> Option<arrow_schema::SchemaRef> {
            self.compacted
                .first()
                .or_else(|| self.small.first())
                .map(RecordBatch::schema)
        }

        fn compact_small(&mut self) -> Result<()> {
            if self.small.is_empty() {
                return Ok(());
            }
            let chunk = if self.small.len() == 1 {
                self.small.pop().unwrap()
            } else {
                let schema = self.small[0].schema();
                let combined = arrow::compute::concat_batches(&schema, &self.small)?;
                self.small.clear();
                combined
            };
            self.small_retained = 0;
            self.compacted_retained = self
                .compacted_retained
                .saturating_add(chunk.get_array_memory_size());
            self.compacted.push(chunk);
            Ok(())
        }

        fn flush_pending(&mut self) -> Result<Option<RecordBatch>> {
            if !self.has_pending() {
                return Ok(None);
            }
            self.pending_bytes = 0;
            self.compacted_retained = 0;
            self.small_retained = 0;
            let total = self.compacted.len() + self.small.len();
            if total == 1 {
                return Ok(self.compacted.pop().or_else(|| self.small.pop()));
            }
            let schema = self
                .pending_schema()
                .ok_or_else(|| Error::internal("missing schema for pending replay batches"))?;
            self.compacted.append(&mut self.small);
            let combined = arrow::compute::concat_batches(&schema, &self.compacted)?;
            self.compacted.clear();
            Ok(Some(combined))
        }

        fn push_piece(&mut self, piece: RecordBatch) -> Result<()> {
            if piece.num_rows() == 0 {
                return Ok(());
            }
            if !matches!(
                get_column_from_batch(&piece, &self.column)?.data_type(),
                DataType::List(_)
            ) {
                if self.has_pending()
                    && let Some(flushed) = self.flush_pending()?
                {
                    self.ready.push_back(flushed);
                }
                self.ready.push_back(piece);
                return Ok(());
            }
            let piece_bytes = raw_batch_logical_bytes(&piece, &self.column)?;
            let passthrough_threshold = (self.budget / 2).max(1);
            if !self.has_pending() && piece_bytes >= passthrough_threshold {
                self.ready.push_back(piece);
                return Ok(());
            }
            if self.has_pending()
                && (self.pending_bytes.saturating_add(piece_bytes) > self.budget
                    || self.pending_schema().as_ref() != Some(&piece.schema()))
                && let Some(flushed) = self.flush_pending()?
            {
                self.ready.push_back(flushed);
            }
            if !self.has_pending() && piece_bytes >= passthrough_threshold {
                self.ready.push_back(piece);
                return Ok(());
            }
            // Avoid pinning oversized parent buffers across buffered small slices.
            // `concat_batches(&[piece])` returns a zero-copy slice in Arrow, so
            // deep-copy only the visible rows with `shrink_to_fit`.
            let piece =
                if piece.get_array_memory_size() > piece_bytes.saturating_mul(2).max(16 * 1024) {
                    piece.shrink_to_fit()?
                } else {
                    piece
                };
            let retained_bytes = piece.get_array_memory_size().max(piece_bytes);
            self.pending_bytes = self.pending_bytes.saturating_add(piece_bytes);
            self.small_retained = self.small_retained.saturating_add(retained_bytes);
            self.small.push(piece);

            let small_compact_threshold = (self.budget / 2).max(1);
            if self.small.len() >= 2 && self.small_retained >= small_compact_threshold {
                self.compact_small()?;
            }
            if (self.pending_bytes >= self.budget
                || self.compacted_retained.saturating_add(self.small_retained) >= self.budget)
                && let Some(flushed) = self.flush_pending()?
            {
                self.ready.push_back(flushed);
            }
            Ok(())
        }
    }

    let state = CoalescingRawInput {
        input,
        column: column.to_owned(),
        budget: budget.max(1),
        ready: VecDeque::new(),
        compacted: Vec::new(),
        compacted_retained: 0,
        small: Vec::new(),
        small_retained: 0,
        pending_bytes: 0,
        exhausted: false,
    };

    stream::try_unfold(state, |mut state| async move {
        loop {
            if let Some(batch) = state.ready.pop_front() {
                return Ok(Some((batch, state)));
            }
            if state.exhausted {
                if let Some(flushed) = state.flush_pending()? {
                    return Ok(Some((flushed, state)));
                }
                return Ok(None);
            }
            match state.input.try_next().await? {
                Some(batch) => {
                    state.push_piece(batch)?;
                }
                None => {
                    state.exhausted = true;
                }
            }
        }
    })
    .boxed()
}

fn raw_vector_element_bytes(data_type: &DataType) -> Result<usize> {
    match data_type {
        DataType::List(_) => multivector_row_bytes(data_type, 1),
        DataType::FixedSizeList(field, dimension) => {
            let width = field.data_type().primitive_width().ok_or_else(|| {
                Error::invalid_input(format!(
                    "unsupported vector element type {}",
                    field.data_type()
                ))
            })?;
            usize::try_from(*dimension)
                .ok()
                .and_then(|dim| dim.checked_mul(width))
                .ok_or_else(|| {
                    Error::invalid_input(format!("invalid vector dimension {dimension}"))
                })
        }
        other => Err(Error::invalid_input(format!(
            "unsupported vector type {other}"
        ))),
    }
}

fn raw_batch_logical_bytes(batch: &RecordBatch, column: &str) -> Result<usize> {
    let vectors = get_column_from_batch(batch, column)?;
    let vector_bytes = raw_vector_element_bytes(vectors.data_type())?;
    let rows = batch.num_rows();
    if let Some(lists) = vectors.as_list_opt::<i32>() {
        let offsets = lists.value_offsets();
        let num_vectors = offsets
            .last()
            .zip(offsets.first())
            .and_then(|(end, start)| usize::try_from(*end - *start).ok())
            .unwrap_or(0);
        // Count per-row _rowid (8B) + list offset/validity overhead (8B) even for empty/null rows.
        Ok(num_vectors
            .saturating_mul(vector_bytes)
            .saturating_add(rows.saturating_mul(16)))
    } else {
        Ok(rows.saturating_mul(vector_bytes.saturating_add(8)))
    }
}

fn bound_raw_batch(batch: RecordBatch, column: &str, budget: usize) -> Result<Vec<RecordBatch>> {
    let vectors = get_column_from_batch(&batch, column)?;
    let vector_bytes = raw_vector_element_bytes(vectors.data_type())?;
    let max_vectors = (budget / vector_bytes.saturating_add(8).max(1)).max(1);
    if batch.num_rows() == 0 {
        return Ok(vec![batch]);
    }
    let Some(lists) = vectors.as_list_opt::<i32>() else {
        let slices = batch.num_rows().div_ceil(max_vectors);
        return Ok(slice_evenly(batch, slices).collect());
    };
    let DataType::List(item) = lists.data_type() else {
        return Err(Error::internal("list vectors have a non-list data type"));
    };
    let mut bounded = Vec::new();
    let mut start = 0;
    let mut count = 0usize;
    for row in 0..batch.num_rows() {
        let len = lists.value_length(row) as usize;
        let hidden = lists.is_null(row) && len > 0;
        if hidden || len > max_vectors {
            if row > start {
                bounded.push(batch.slice(start, row - start));
            }
            let source_row = batch.slice(row, 1);
            if hidden {
                // IPC includes child buffers even for null list parents. Drop
                // invisible children without allocating a mask over those values.
                let empty = ListArray::new(
                    item.clone(),
                    arrow_buffer::OffsetBuffer::new(vec![0, 0].into()),
                    lists.values().slice(0, 0),
                    Some(arrow_buffer::NullBuffer::new_null(1)),
                );
                bounded.push(source_row.replace_column_by_name(column, Arc::new(empty))?);
            } else {
                bounded.extend(split_multivector_rows(&source_row, column, max_vectors)?);
            }
            start = row + 1;
            count = 0;
        } else {
            let len = len.max(1);
            if row > start && count + len > max_vectors {
                bounded.push(batch.slice(start, row - start));
                start = row;
                count = 0;
            }
            count += len;
        }
    }
    if start < batch.num_rows() {
        bounded.push(batch.slice(start, batch.num_rows() - start));
    }
    Ok(bounded)
}

/// A snapshot scan or an immutable copy of an explicit input stream.
#[derive(Clone)]
pub(in crate::index::vector) enum RawVectorSource {
    Empty,
    Dataset {
        dataset: Arc<crate::Dataset>,
        column: String,
        fragments: Option<Vec<u32>>,
        /// See [`super::pipeline::scan_dataset_vectors`].
        address_domain: bool,
        filter_nulls: bool,
        replay_cap_bytes: u64,
        replay_disabled: Arc<AtomicBool>,
        spill_scope: Option<OperationSpillScope>,
        multivector_scan_tuning: Arc<tokio::sync::OnceCell<(usize, usize)>>,
        replay: Arc<tokio::sync::OnceCell<RawReplay>>,
    },
    Replay(RawReplay),
}

impl RawVectorSource {
    pub(in crate::index::vector) fn dataset(
        dataset: Arc<crate::Dataset>,
        column: String,
        fragments: Option<Vec<u32>>,
        address_domain: bool,
        filter_nulls: bool,
        spill_scope: Option<OperationSpillScope>,
    ) -> Self {
        Self::Dataset {
            dataset,
            column,
            fragments,
            address_domain,
            filter_nulls,
            replay_cap_bytes: DEFAULT_DATASET_RAW_REPLAY_CAP_BYTES,
            replay_disabled: Arc::new(AtomicBool::new(false)),
            spill_scope,
            multivector_scan_tuning: Arc::new(tokio::sync::OnceCell::new()),
            replay: Arc::new(tokio::sync::OnceCell::new()),
        }
    }

    pub(in crate::index::vector) fn address_domain(&self) -> Option<bool> {
        match self {
            Self::Dataset { address_domain, .. } => Some(*address_domain),
            Self::Empty | Self::Replay(_) => None,
        }
    }

    pub(in crate::index::vector) fn is_dataset_or_empty(&self) -> bool {
        matches!(self, Self::Dataset { .. } | Self::Empty)
    }

    pub(in crate::index::vector) fn is_dataset(&self) -> bool {
        matches!(self, Self::Dataset { .. })
    }

    pub(super) fn disable_replay(&self) {
        if let Self::Dataset {
            replay_disabled, ..
        } = self
        {
            replay_disabled.store(true, Ordering::Relaxed);
        }
    }

    pub(in crate::index::vector) fn with_spill_scope(mut self, scope: OperationSpillScope) -> Self {
        if let Self::Dataset { spill_scope, .. } = &mut self {
            *spill_scope = Some(scope);
        }
        self
    }

    async fn estimate_dataset_raw_bytes(
        dataset: &crate::Dataset,
        column: &str,
        fragments: Option<&[u32]>,
    ) -> Result<Option<u64>> {
        let Ok((vector_type, _)) =
            crate::index::vector::utils::get_vector_type(dataset.schema(), column)
        else {
            return Ok(None);
        };
        if matches!(vector_type, DataType::List(_)) {
            // Multivector widths vary per row; let bounded recording check actual bytes.
            return Ok(None);
        }
        let Ok(row_bytes) = raw_vector_element_bytes(&vector_type) else {
            return Ok(None);
        };
        let num_rows = match fragments {
            Some(ids) => dataset.count_rows_in_existing_fragments(ids).await?,
            None => dataset.count_rows(None).await?,
        };
        Ok(Some(
            (num_rows as u64).saturating_mul((row_bytes + 8) as u64),
        ))
    }

    pub(super) async fn open(&self) -> Result<BatchStream> {
        match self {
            Self::Empty => Ok(stream::empty().boxed()),
            Self::Dataset {
                dataset,
                column,
                fragments,
                address_domain,
                filter_nulls,
                replay_cap_bytes,
                replay_disabled,
                spill_scope,
                multivector_scan_tuning,
                replay,
            } => {
                if let Some(cached) = replay.get() {
                    return cached.open().await;
                }
                let constrained_budget = super::bounded_vector_scan_batch_bytes();
                let budget = constrained_budget.unwrap_or(RAW_VECTOR_FETCH_BYTES);
                let direct_stream = || async {
                    let input = Box::pin(super::pipeline::scan_dataset_vectors_with_options(
                        dataset,
                        column,
                        fragments.as_deref(),
                        *address_domain,
                        *filter_nulls,
                        Some(multivector_scan_tuning.as_ref()),
                    ))
                    .await?;
                    // On ample RAM, `scan_dataset_vectors_with_options` already
                    // projects `[column, _rowid]` for top-level non-multivector
                    // columns; passing it through directly avoids re-slicing
                    // default 8192-row 1024d batches (32.06 MiB > 32.00 MiB).
                    if constrained_budget.is_none()
                        && dataset
                            .schema()
                            .field(column)
                            .is_some_and(|f| !matches!(f.data_type(), DataType::List(_)))
                    {
                        return Ok::<BatchStream, Error>(input);
                    }
                    Ok::<BatchStream, Error>(coalesce_raw_input(
                        bound_raw_input(input, column, budget),
                        column,
                        budget,
                    ))
                };

                if replay_disabled.load(Ordering::Relaxed) || *replay_cap_bytes == 0 {
                    return direct_stream().await;
                }
                if let Some(est_bytes) =
                    Self::estimate_dataset_raw_bytes(dataset, column, fragments.as_deref()).await?
                    && est_bytes > *replay_cap_bytes
                {
                    replay_disabled.store(true, Ordering::Relaxed);
                    return direct_stream().await;
                }

                // Try small-input replay cache (<= replay_cap_bytes) so normal
                // small-append optimizes avoid a second S3 fragment scan.
                // Any byte-cap or DiskCapExceeded immediately disables replay
                // and falls back to zero-spill direct fragment streaming.
                let fallback_store = dataset.session().shared_spill_store();
                let store_ref: &dyn SpillStore = spill_scope
                    .as_ref()
                    .map(|scope| scope.store().as_ref())
                    .unwrap_or_else(|| fallback_store.as_ref());
                enum ReplayInitError {
                    FallbackToDirect,
                    Fatal(Error),
                }
                let init = replay
                    .get_or_try_init(|| async {
                        let input = Box::pin(super::pipeline::scan_dataset_vectors_with_options(
                            dataset,
                            column,
                            fragments.as_deref(),
                            *address_domain,
                            *filter_nulls,
                            Some(multivector_scan_tuning.as_ref()),
                        ))
                        .await
                        .map_err(ReplayInitError::Fatal)?;
                        let mut recorder = RecordingInput::new(coalesce_raw_input(
                            bound_raw_input(input, column, budget),
                            column,
                            budget,
                        ));
                        match Box::pin(recorder.finish_bounded(store_ref, Some(*replay_cap_bytes)))
                            .await
                        {
                            Ok(Some(raw_replay)) => Ok(raw_replay),
                            Ok(None) => Err(ReplayInitError::FallbackToDirect),
                            Err(Error::DiskCapExceeded { cap_bytes, .. }) => {
                                if let Some(scope) = spill_scope {
                                    scope.record_disk_cap(cap_bytes);
                                }
                                Err(ReplayInitError::FallbackToDirect)
                            }
                            Err(err) => Err(ReplayInitError::Fatal(err)),
                        }
                    })
                    .await;
                match init {
                    Ok(raw_replay) => raw_replay.open().await,
                    Err(ReplayInitError::FallbackToDirect) => {
                        replay_disabled.store(true, Ordering::Relaxed);
                        direct_stream().await
                    }
                    Err(ReplayInitError::Fatal(err)) => Err(err),
                }
            }
            Self::Replay(replay) => replay.open().await,
        }
    }
}

/// A completed spill can be opened independently for planning and final shuffle.
/// The range table has one entry per batch, never one entry per vector.
#[derive(Clone)]
pub(in crate::index::vector) struct RawReplay {
    spill: Option<Arc<dyn Spill>>,
    ranges: Arc<[Range<usize>]>,
}

impl RawReplay {
    pub(super) fn empty() -> Self {
        Self {
            spill: None,
            ranges: Arc::from([]),
        }
    }

    pub(super) fn select(&self, indices: &[usize]) -> Result<Self> {
        let ranges = indices
            .iter()
            .map(|index| {
                self.ranges.get(*index).cloned().ok_or_else(|| {
                    Error::internal(format!("IVF sample batch {index} is missing from replay"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            spill: self.spill.clone(),
            ranges: ranges.into(),
        })
    }

    pub(super) async fn open(&self) -> Result<BatchStream> {
        let Some(spill) = &self.spill else {
            return Ok(stream::empty().boxed());
        };
        let reader = spill.reader().await?;
        let ranges = self.ranges.clone();
        Ok(
            stream::try_unfold((reader, ranges, 0), |(reader, ranges, next)| async move {
                let Some(range) = ranges.get(next) else {
                    return Ok(None);
                };
                let bytes = reader
                    .get_range_u64(range.start as u64..range.end as u64)
                    .await?;
                let batch = spawn_cpu(move || read_ipc_stream_single(&bytes)).await?;
                Ok(Some((batch, (reader, ranges, next + 1))))
            })
            .boxed(),
        )
    }
}

/// Own every consumed batch until its complete bytes have reached the spill.
/// Cancellation can interrupt serialization, a partial write, or shutdown; none
/// of those operations may silently replace the caller's values with a scan.
pub(in crate::index::vector) struct RecordingInput {
    input: BatchStream,
    writer: Option<Box<dyn Writer>>,
    spill: Option<Arc<dyn Spill>>,
    ranges: Vec<Range<usize>>,
    pending_batch: Option<RecordBatch>,
    pending_bytes: Vec<u8>,
    written: usize,
    position: usize,
    exhausted: bool,
    failure: Option<String>,
}

impl RecordingInput {
    pub(super) fn new(input: BatchStream) -> Self {
        Self {
            input,
            writer: None,
            spill: None,
            ranges: Vec::new(),
            pending_batch: None,
            pending_bytes: Vec::new(),
            written: 0,
            position: 0,
            exhausted: false,
            failure: None,
        }
    }

    pub(super) async fn finish(&mut self, store: &dyn SpillStore) -> Result<RawReplay> {
        if let Some(error) = &self.failure {
            return Err(Error::invalid_input(format!(
                "IVF input replay failed; supply a new input stream before retrying: {error}"
            )));
        }
        let result = self.finish_inner(store, None).await;
        match result {
            Ok(Some(replay)) => Ok(replay),
            Ok(None) => Err(Error::internal(
                "unbounded IVF input replay returned cap-exceeded",
            )),
            Err(error) => {
                self.failure = Some(error.to_string());
                Err(error)
            }
        }
    }

    /// Record up to `max_bytes`. Returns `Ok(None)` (dropping partial spill
    /// handles immediately) if the serialized stream exceeds `max_bytes`.
    pub(super) async fn finish_bounded(
        &mut self,
        store: &dyn SpillStore,
        max_bytes: Option<u64>,
    ) -> Result<Option<RawReplay>> {
        if let Some(error) = &self.failure {
            return Err(Error::invalid_input(format!(
                "IVF input replay failed; supply a new input stream before retrying: {error}"
            )));
        }
        let result = self.finish_inner(store, max_bytes).await;
        if let Err(error) = &result {
            self.failure = Some(error.to_string());
        }
        result
    }

    async fn finish_inner(
        &mut self,
        store: &dyn SpillStore,
        max_bytes: Option<u64>,
    ) -> Result<Option<RawReplay>> {
        loop {
            if self.pending_batch.is_none() && !self.exhausted {
                self.pending_batch = self.input.try_next().await?;
                self.exhausted = self.pending_batch.is_none();
            }
            let Some(batch) = &self.pending_batch else {
                break;
            };
            if self.pending_bytes.is_empty() {
                let batch = batch.clone();
                self.pending_bytes = spawn_cpu(move || -> Result<Vec<u8>> {
                    let mut bytes = Vec::new();
                    write_ipc_stream(&batch, &mut bytes)?;
                    Ok(bytes)
                })
                .await?;
            }
            if let Some(cap) = max_bytes
                && (self.position as u64).saturating_add(self.pending_bytes.len() as u64) > cap
            {
                self.writer = None;
                self.spill = None;
                self.ranges.clear();
                self.pending_batch = None;
                self.pending_bytes.clear();
                return Ok(None);
            }
            if self.writer.is_none() {
                let (writer, spill) = store.new_spill().await?;
                self.writer = Some(writer);
                self.spill = Some(spill.into());
            }
            let writer = self.writer.as_mut().ok_or_else(|| {
                Error::internal("IVF replay writer missing for a pending input batch")
            })?;
            while self.written < self.pending_bytes.len() {
                let count = writer.write(&self.pending_bytes[self.written..]).await?;
                if count == 0 {
                    return Err(Error::io("IVF input replay write returned zero bytes"));
                }
                self.written = self
                    .written
                    .checked_add(count)
                    .ok_or_else(|| Error::invalid_input("IVF input replay batch size overflow"))?;
            }
            let end = self
                .position
                .checked_add(self.written)
                .ok_or_else(|| Error::invalid_input("IVF input replay file size overflow"))?;
            self.ranges.push(self.position..end);
            self.position = end;
            self.pending_batch = None;
            self.pending_bytes.clear();
            self.written = 0;
        }
        if let Some(writer) = self.writer.as_mut() {
            Writer::shutdown(writer).await?;
        }
        Ok(Some(RawReplay {
            spill: self.spill.clone(),
            ranges: self.ranges.clone().into(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{ArrayRef, StructArray, record_batch};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_io::spill::LocalSpillStore;
    use tokio::sync::Notify;

    #[test]
    fn raw_nested_vectors_keep_parent_nulls_and_discard_codes() -> Result<()> {
        let values: ArrayRef = Arc::new(arrow_array::FixedSizeListArray::try_new_from_values(
            arrow_array::Float32Array::from(vec![1., 2.]),
            1,
        )?);
        let nested = StructArray::new(
            vec![arrow_schema::Field::new(
                "v.with.dots",
                values.data_type().clone(),
                false,
            )]
            .into(),
            vec![values.clone()],
            Some(arrow_buffer::NullBuffer::from(vec![true, false])),
        );
        let batch = RecordBatch::try_from_iter([
            ("data", Arc::new(nested) as ArrayRef),
            (
                lance_core::ROW_ID,
                Arc::new(arrow_array::UInt64Array::from(vec![1, 2])) as ArrayRef,
            ),
            (lance_index::vector::flat::storage::FLAT_COLUMN, values),
        ])?;
        let raw = raw_vector_batch(&batch, "data.`v.with.dots`")?;
        assert_eq!(raw.num_columns(), 2);
        let vectors = &raw["data.`v.with.dots`"];
        assert!(vectors.is_valid(0));
        assert!(vectors.is_null(1));
        assert!(
            raw.schema()
                .field_with_name("data.`v.with.dots`")?
                .is_nullable()
        );
        assert_eq!(&raw[lance_core::ROW_ID], &batch[lance_core::ROW_ID]);
        Ok(())
    }

    #[tokio::test]
    async fn cancelled_recording_replays_the_prefix_and_remaining_input() -> Result<()> {
        let first = record_batch!(("id", UInt64, [1, 1]), ("value", Int32, [Some(5), None]))?;
        let second = record_batch!(("id", UInt64, [2]), ("value", Int32, [Some(8)]))?;
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let ready = entered.clone();
        let released = release.clone();
        let next = second.clone();
        let input = stream::iter([Ok(first.clone())])
            .chain(stream::once(async move {
                ready.notify_one();
                released.notified().await;
                Ok(next)
            }))
            .boxed();
        let store = LocalSpillStore::new()?;
        let mut recording = RecordingInput::new(input);
        {
            let finish = recording.finish(&store);
            tokio::pin!(finish);
            tokio::select! {
                result = &mut finish => panic!("recording should suspend: {:?}", result.err()),
                _ = entered.notified() => {}
            }
        }
        release.notify_one();
        let replay = recording.finish(&store).await?;
        drop(recording);
        for _ in 0..2 {
            let batches = replay.open().await?.try_collect::<Vec<_>>().await?;
            assert_eq!(batches, vec![first.clone(), second.clone()]);
        }
        let selected = replay.select(&[1])?;
        drop(replay);
        assert_eq!(
            selected.open().await?.try_collect::<Vec<_>>().await?,
            vec![second]
        );
        Ok(())
    }

    #[tokio::test]
    async fn failed_input_cannot_be_retried_as_a_successful_prefix() -> Result<()> {
        let batch = record_batch!(("id", UInt64, [1]))?;
        let input =
            stream::iter([Ok(batch), Err(Error::invalid_input("failed input suffix"))]).boxed();
        let mut recording = RecordingInput::new(input);
        let store = LocalSpillStore::new()?;
        let error = recording.finish(&store).await.err().unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("failed input suffix"));
        let error = recording.finish(&store).await.err().unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("supply a new input stream"));
        Ok(())
    }

    #[rstest::rstest]
    #[case::top_level(false)]
    #[case::nested(true)]
    fn bounded_fixed_vectors_preserve_nested_schema(#[case] nested: bool) -> Result<()> {
        let values: ArrayRef = Arc::new(arrow_array::FixedSizeListArray::try_new_from_values(
            arrow_array::Float32Array::from(vec![0., 1., 2., 3., 4., 5.]),
            1,
        )?);
        let (name, column, values) = if nested {
            let field = Arc::new(arrow_schema::Field::new(
                "v.with.dots",
                values.data_type().clone(),
                true,
            ));
            (
                "data",
                "data.`v.with.dots`",
                Arc::new(StructArray::from(vec![(field, values)])) as ArrayRef,
            )
        } else {
            ("vec", "vec", values)
        };
        let batch = RecordBatch::try_from_iter([
            (name, values),
            (
                lance_core::ROW_ID,
                Arc::new(arrow_array::UInt64Array::from(vec![0, 1, 2, 3, 4, 5])) as ArrayRef,
            ),
        ])?;
        let batch = raw_vector_batch(&batch, column)?;
        let bounded = bound_raw_batch(batch.clone(), column, 24)?;
        assert!(bounded.iter().all(|batch| batch.num_rows() <= 2));
        assert_eq!(
            arrow::compute::concat_batches(&batch.schema(), &bounded)?,
            batch
        );
        Ok(())
    }

    #[rstest::rstest]
    #[case::top_level(false)]
    #[case::nested(true)]
    #[tokio::test]
    async fn bounded_multivectors_preserve_nulls_and_repeated_ids(
        #[case] nested: bool,
    ) -> Result<()> {
        let values = arrow_array::FixedSizeListArray::try_new_from_values(
            arrow_array::Float32Array::from((0..19).map(|value| value as f32).collect::<Vec<_>>()),
            1,
        )?;
        let item = Arc::new(arrow_schema::Field::new(
            "custom_item",
            values.data_type().clone(),
            false,
        ));
        let lists: ArrayRef = Arc::new(ListArray::new(
            item,
            arrow_buffer::OffsetBuffer::new(vec![0, 3, 15, 15, 19].into()),
            Arc::new(values),
            Some(arrow_buffer::NullBuffer::from(vec![
                true, false, true, true,
            ])),
        ));
        let (name, column, lists) = if nested {
            let field = Arc::new(arrow_schema::Field::new(
                "vectors",
                lists.data_type().clone(),
                true,
            ));
            (
                "data",
                "data.vectors",
                Arc::new(StructArray::from(vec![(field, lists)])) as ArrayRef,
            )
        } else {
            ("vec", "vec", lists)
        };
        let batch = RecordBatch::try_from_iter([
            (name, lists),
            (
                lance_core::ROW_ID,
                Arc::new(arrow_array::UInt64Array::from(vec![10, 11, 12, 13])) as ArrayRef,
            ),
        ])?;
        let batch = raw_vector_batch(&batch, column)?;
        let bounded = bound_raw_batch(batch.clone(), column, 24)?;
        let store = LocalSpillStore::new()?;
        let replay = RecordingInput::new(stream::iter(bounded.into_iter().map(Ok)).boxed())
            .finish(&store)
            .await?;
        let mut batches = replay.open().await?;
        let mut ids = Vec::<u64>::new();
        let mut vectors = Vec::<f32>::new();
        let mut nulls = 0;
        let mut empty = 0;
        while let Some(piece) = batches.try_next().await? {
            assert_eq!(piece.schema(), batch.schema());
            let values = get_column_from_batch(&piece, column)?;
            let lists = values.as_list::<i32>();
            assert!(lists.value_offsets().last().unwrap() - lists.value_offsets()[0] <= 2);
            ids.extend(
                piece[lance_core::ROW_ID]
                    .as_primitive::<arrow_array::types::UInt64Type>()
                    .values(),
            );
            for row in 0..lists.len() {
                if lists.is_null(row) {
                    nulls += 1;
                    assert_eq!(
                        lists.value_length(row),
                        0,
                        "hidden children must not reach IPC"
                    );
                } else {
                    empty += usize::from(lists.value_length(row) == 0);
                    vectors.extend(
                        lists
                            .value(row)
                            .as_fixed_size_list()
                            .values()
                            .as_primitive::<arrow_array::types::Float32Type>()
                            .values(),
                    );
                }
            }
        }
        assert_eq!(ids, vec![10, 10, 11, 12, 13, 13]);
        assert_eq!(vectors, vec![0., 1., 2., 15., 16., 17., 18.]);
        assert_eq!(nulls, 1);
        assert_eq!(empty, 1);
        Ok(())
    }

    #[derive(Clone, Copy)]
    enum PauseAt {
        PartialWrite,
        Shutdown,
    }

    struct SpillGate {
        entered: Notify,
        released: std::sync::atomic::AtomicBool,
    }

    struct GatedStore {
        inner: LocalSpillStore,
        pause: PauseAt,
        gate: Arc<SpillGate>,
    }

    struct GatedWriter {
        inner: Box<dyn Writer>,
        pause: PauseAt,
        gate: Arc<SpillGate>,
        accepted: usize,
    }

    #[lance_derive::async_trait]
    impl SpillStore for GatedStore {
        async fn new_spill(&self) -> Result<(Box<dyn Writer>, Box<dyn Spill>)> {
            let (inner, spill) = self.inner.new_spill().await?;
            Ok((
                Box::new(GatedWriter {
                    inner,
                    pause: self.pause,
                    gate: self.gate.clone(),
                    accepted: 0,
                }),
                spill,
            ))
        }
    }

    impl tokio::io::AsyncWrite for GatedWriter {
        fn poll_write(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
            data: &[u8],
        ) -> std::task::Poll<std::io::Result<usize>> {
            if matches!(self.pause, PauseAt::PartialWrite)
                && !self.gate.released.load(std::sync::atomic::Ordering::SeqCst)
            {
                if self.accepted > 0 {
                    self.gate.entered.notify_one();
                    return std::task::Poll::Pending;
                }
                let count = std::task::ready!(
                    std::pin::Pin::new(&mut self.inner).poll_write(cx, &data[..data.len().min(7)])
                )?;
                self.accepted += count;
                return std::task::Poll::Ready(Ok(count));
            }
            std::pin::Pin::new(&mut self.inner).poll_write(cx, data)
        }
        fn poll_flush(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::pin::Pin::new(&mut self.inner).poll_flush(cx)
        }
        fn poll_shutdown(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::pin::Pin::new(&mut self.inner).poll_shutdown(cx)
        }
    }

    #[lance_derive::async_trait]
    impl Writer for GatedWriter {
        async fn tell(&mut self) -> Result<usize> {
            self.inner.tell().await
        }
        async fn shutdown(&mut self) -> Result<lance_io::object_writer::WriteResult> {
            if matches!(self.pause, PauseAt::Shutdown)
                && !self.gate.released.load(std::sync::atomic::Ordering::SeqCst)
            {
                self.gate.entered.notify_one();
                futures::future::pending::<()>().await;
            }
            Writer::shutdown(&mut self.inner).await
        }
    }

    #[rstest::rstest]
    #[case::partial_write(PauseAt::PartialWrite)]
    #[case::shutdown(PauseAt::Shutdown)]
    #[tokio::test]
    async fn cancelled_spill_write_resumes_without_losing_bytes(
        #[case] pause: PauseAt,
    ) -> Result<()> {
        let batch = record_batch!(("id", UInt64, [1, 2]))?;
        let gate = Arc::new(SpillGate {
            entered: Notify::new(),
            released: std::sync::atomic::AtomicBool::new(false),
        });
        let store = GatedStore {
            inner: LocalSpillStore::new()?,
            pause,
            gate: gate.clone(),
        };
        let mut recording = RecordingInput::new(stream::iter([Ok(batch.clone())]).boxed());
        {
            let finish = recording.finish(&store);
            tokio::pin!(finish);
            tokio::select! {
                _ = gate.entered.notified() => {}
                result = &mut finish => panic!("spill should suspend: {:?}", result.err()),
            }
        }
        match pause {
            PauseAt::PartialWrite => assert_eq!(recording.written, 7),
            PauseAt::Shutdown => assert!(recording.exhausted),
        }
        assert!(recording.spill.as_ref().unwrap().reader().await.is_err());
        gate.released
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let replay = recording.finish(&store).await?;
        drop(recording);
        drop(store);
        assert_eq!(
            replay.open().await?.try_collect::<Vec<_>>().await?,
            vec![batch]
        );
        Ok(())
    }

    #[tokio::test]
    async fn empty_input_needs_no_spill_quota() -> Result<()> {
        let store = LocalSpillStore::with_cap(0)?;
        let replay = RecordingInput::new(stream::empty().boxed())
            .finish(&store)
            .await?;
        assert!(replay.open().await?.try_next().await?.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn bound_raw_input_coalesces_single_row_multivector_batches_for_replay() -> Result<()> {
        let item_field = Arc::new(arrow_schema::Field::new("item", DataType::Float32, true));
        let vec_field = Arc::new(arrow_schema::Field::new(
            "item",
            DataType::FixedSizeList(item_field, 4),
            true,
        ));
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new(lance_core::ROW_ID, DataType::UInt64, false),
            arrow_schema::Field::new("vec", DataType::List(vec_field.clone()), true),
        ]));

        // Simulate 1,000 single-row multivector scan batches (mix of 1-vector, empty, and null rows).
        const ROWS: usize = 1_000;
        let mut single_row_batches = Vec::with_capacity(ROWS);
        for row in 0..ROWS {
            let list = match row % 10 {
                0 => ListArray::new(
                    vec_field.clone(),
                    arrow_buffer::OffsetBuffer::new(vec![0_i32, 0].into()),
                    Arc::new(arrow_array::FixedSizeListArray::try_new_from_values(
                        arrow_array::Float32Array::from(Vec::<f32>::new()),
                        4,
                    )?),
                    Some(arrow_buffer::NullBuffer::new_null(1)),
                ),
                5 => ListArray::new(
                    vec_field.clone(),
                    arrow_buffer::OffsetBuffer::new(vec![0_i32, 0].into()),
                    Arc::new(arrow_array::FixedSizeListArray::try_new_from_values(
                        arrow_array::Float32Array::from(Vec::<f32>::new()),
                        4,
                    )?),
                    None,
                ),
                _ => {
                    let v = row as f32;
                    let fsl = arrow_array::FixedSizeListArray::try_new_from_values(
                        arrow_array::Float32Array::from(vec![v, v + 1.0, v + 2.0, v + 3.0]),
                        4,
                    )?;
                    ListArray::new(
                        vec_field.clone(),
                        arrow_buffer::OffsetBuffer::new(vec![0_i32, 1].into()),
                        Arc::new(fsl),
                        None,
                    )
                }
            };
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(arrow_array::UInt64Array::from(vec![row as u64])),
                    Arc::new(list),
                ],
            )?;
            single_row_batches.push(Ok(batch));
        }

        let store = LocalSpillStore::new()?;
        let budget = 8 * 1024;
        let replay = RecordingInput::new(coalesce_raw_input(
            bound_raw_input(stream::iter(single_row_batches).boxed(), "vec", budget),
            "vec",
            budget,
        ))
        .finish(&store)
        .await?;

        // 1,000 tiny 1-row batches (~32 KiB total) must coalesce into a handful of
        // replay ranges instead of 1,000 per-row ranges.
        assert!(
            replay.ranges.len() < 32,
            "expected coalesced replay ranges, got {}",
            replay.ranges.len()
        );

        let replayed = replay.open().await?.try_collect::<Vec<_>>().await?;
        let mut seen_rows = 0usize;
        for batch in replayed {
            let ids = batch[lance_core::ROW_ID].as_primitive::<arrow_array::types::UInt64Type>();
            let lists = batch["vec"].as_list::<i32>();
            for i in 0..batch.num_rows() {
                assert_eq!(ids.value(i), seen_rows as u64);
                match seen_rows % 10 {
                    0 => assert!(lists.is_null(i)),
                    5 => {
                        assert!(!lists.is_null(i));
                        assert_eq!(lists.value_length(i), 0);
                    }
                    _ => {
                        assert_eq!(lists.value_length(i), 1);
                        let vals = lists
                            .value(i)
                            .as_fixed_size_list()
                            .values()
                            .as_primitive::<arrow_array::types::Float32Type>()
                            .values()
                            .to_vec();
                        let v = seen_rows as f32;
                        assert_eq!(vals, vec![v, v + 1.0, v + 2.0, v + 3.0]);
                    }
                }
                seen_rows += 1;
            }
        }
        assert_eq!(seen_rows, ROWS);
        Ok(())
    }

    #[tokio::test]
    async fn coalesce_raw_input_compacts_slices_from_shared_parent_buffer() -> Result<()> {
        // Build one ~1 MiB parent RecordBatch and yield 1,000 single-row slices
        // sharing that backing buffer. Each slice reports the full ~1 MiB parent
        // buffer size (> budget = 32 KiB); `shrink_to_fit` must copy only the
        // visible row so slices pack into O(total_bytes / budget) replay ranges
        // rather than flushing one range per row.
        const ROWS: usize = 1_000;
        const DIM: usize = 256;
        let flat: Vec<f32> = (0..ROWS * DIM)
            .map(|i| ((i / DIM) as f32) + ((i % DIM) as f32) * 0.001)
            .collect();
        let fsl = arrow_array::FixedSizeListArray::try_new_from_values(
            arrow_array::Float32Array::from(flat),
            DIM as i32,
        )?;
        let vec_field = Arc::new(arrow_schema::Field::new(
            "item",
            fsl.data_type().clone(),
            true,
        ));
        let offsets: Vec<i32> = (0..=ROWS as i32).collect();
        let list = ListArray::new(
            vec_field.clone(),
            arrow_buffer::OffsetBuffer::new(offsets.into()),
            Arc::new(fsl),
            None,
        );
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new(lance_core::ROW_ID, DataType::UInt64, false),
            arrow_schema::Field::new("vec", DataType::List(vec_field), true),
        ]));
        let parent = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(arrow_array::UInt64Array::from_iter_values(0..ROWS as u64)),
                Arc::new(list),
            ],
        )?;
        let budget = 32 * 1024;
        assert!(
            parent.slice(0, 1).get_array_memory_size() > budget * 10,
            "each 1-row slice must initially retain the large shared parent buffer"
        );

        let slices = (0..ROWS).map(move |row| Ok(parent.slice(row, 1)));
        let store = LocalSpillStore::new()?;
        let replay = RecordingInput::new(coalesce_raw_input(
            bound_raw_input(stream::iter(slices).boxed(), "vec", budget),
            "vec",
            budget,
        ))
        .finish(&store)
        .await?;

        assert!(
            replay.ranges.len() < 64,
            "shared-parent slices must coalesce instead of writing 1 range/row, got {}",
            replay.ranges.len()
        );

        let replayed = replay.open().await?.try_collect::<Vec<_>>().await?;
        let mut seen = 0usize;
        for batch in replayed {
            let ids = batch[lance_core::ROW_ID].as_primitive::<arrow_array::types::UInt64Type>();
            let lists = batch["vec"].as_list::<i32>();
            for i in 0..batch.num_rows() {
                assert_eq!(ids.value(i), seen as u64);
                let list_val = lists.value(i);
                let vals = list_val
                    .as_fixed_size_list()
                    .values()
                    .as_primitive::<arrow_array::types::Float32Type>()
                    .values();
                assert_eq!(vals.len(), DIM);
                assert_eq!(vals[0], seen as f32);
                assert_eq!(vals[DIM - 1], (seen as f32) + ((DIM - 1) as f32) * 0.001);
                seen += 1;
            }
        }
        assert_eq!(seen, ROWS);
        Ok(())
    }

    #[tokio::test]
    async fn test_operation_spill_scope_propagates_operational_and_unsupported_errors() -> Result<()>
    {
        struct FailingScopeStore;

        #[async_trait::async_trait]
        impl SpillStore for FailingScopeStore {
            async fn new_spill(&self) -> Result<(Box<dyn Writer>, Box<dyn Spill>)> {
                Err(Error::internal("should not allocate on failed scope"))
            }

            fn scope_with_resources(
                &self,
                _cap_bytes: Option<u64>,
                _resources: Arc<dyn SpillResources>,
            ) -> Result<(Arc<dyn SpillStore>, Arc<SpillMetrics>)> {
                Err(Error::io("simulated cleanup worker spawn failure"))
            }
        }

        struct UnsupportedScopeStore;

        #[async_trait::async_trait]
        impl SpillStore for UnsupportedScopeStore {
            async fn new_spill(&self) -> Result<(Box<dyn Writer>, Box<dyn Spill>)> {
                Err(Error::internal("should not fall back to uncapped parent"))
            }
        }

        let failing: Arc<dyn SpillStore> = Arc::new(FailingScopeStore);
        let err = OperationSpillScope::new(&failing, 1024)
            .err()
            .expect("operational scope construction failure must propagate");
        assert!(
            err.to_string()
                .contains("simulated cleanup worker spawn failure"),
            "unexpected error: {err}"
        );

        let unsupported: Arc<dyn SpillStore> = Arc::new(UnsupportedScopeStore);
        let unsupported_err = OperationSpillScope::new(&unsupported, 1024)
            .err()
            .expect("unsupported spill store must propagate instead of redirecting to local disk");
        assert!(
            matches!(unsupported_err, Error::NotSupported { .. }),
            "expected NotSupported, got: {unsupported_err}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_dataset_replay_records_parent_disk_cap_on_fallback() -> Result<()> {
        use arrow_array::{FixedSizeListArray, Float32Array, RecordBatchIterator};
        use arrow_schema::{DataType, Field, Schema};

        let parent_cap = 256u64;
        let parent_local = Arc::new(LocalSpillStore::with_cap(parent_cap)?);
        let parent_metrics = parent_local.metrics();
        let parent_store: Arc<dyn SpillStore> = parent_local;
        let session =
            Arc::new(crate::session::Session::default().with_spill_store(parent_store.clone()));

        let dim = 16usize;
        let rows = 64usize;
        let vals: Vec<f32> = (0..rows * dim).map(|i| i as f32 * 0.25).collect();
        let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32)?;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)])?;
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let ds = crate::Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            dir.as_str(),
            Some(crate::dataset::WriteParams {
                session: Some(session),
                ..Default::default()
            }),
        )
        .await?;

        let op_scope = OperationSpillScope::default_for_session(&parent_store)?;
        assert_eq!(op_scope.cap_bytes(), DEFAULT_OPERATION_SPILL_BUDGET_BYTES);

        let raw = RawVectorSource::dataset(
            Arc::new(ds),
            "vec".to_string(),
            None,
            true,
            false,
            Some(op_scope.clone()),
        );
        let replayed = raw.open().await?.try_collect::<Vec<_>>().await?;
        let total_rows: usize = replayed.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, rows);
        assert_eq!(
            op_scope.cap_bytes(),
            parent_cap,
            "dataset replay DiskCapExceeded must tighten shared OperationSpillScope cap_bytes"
        );
        assert!(
            parent_metrics.snapshot().quota_failures >= 1,
            "expected parent quota failure during dataset replay"
        );
        assert_eq!(parent_metrics.snapshot().charged_bytes, 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_operation_spill_scope_preserves_bounded_parent_resources() -> Result<()> {
        use lance_io::spill::LocalSpillStore;
        use std::sync::atomic::AtomicBool;

        #[derive(Debug)]
        struct ExhaustibleParentResources {
            exhausted: AtomicBool,
        }
        impl SpillResources for ExhaustibleParentResources {
            fn check_open(&self, _stage: &str) -> Result<()> {
                Ok(())
            }
            fn reserve(&self, _stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>> {
                if self.exhausted.load(Ordering::SeqCst) {
                    return Err(Error::execution(format!(
                        "parent memory exhausted for {bytes} bytes"
                    )));
                }
                Ok(Box::new(()))
            }
            fn prepare_io(&self, _stage: &'static str) -> Result<Box<dyn PreparedSpillIo>> {
                Ok(Box::new(OptimizePreparedSpillIo))
            }
        }

        use tokio::io::AsyncWriteExt;

        let parent_state = Arc::new(ExhaustibleParentResources {
            exhausted: AtomicBool::new(false),
        });
        let parent_res: Arc<dyn SpillResources> = parent_state.clone();
        let raw_parent: Arc<dyn SpillStore> = Arc::new(LocalSpillStore::new()?);
        let (bounded_parent, _) =
            raw_parent.scope_with_resources(Some(8 * 1024 * 1024), Arc::clone(&parent_res))?;
        let op_scope = OperationSpillScope::new(&bounded_parent, 4 * 1024 * 1024)?;

        assert!(
            op_scope.store().uses_resources(&parent_res),
            "OperationSpillScope must preserve the caller's bounded SpillResources owner"
        );

        let (mut writer, _spill) = op_scope.store().new_spill().await?;
        parent_state.exhausted.store(true, Ordering::SeqCst);
        let err = writer
            .write_all(&vec![0x5Au8; 1024 * 1024])
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("parent memory exhausted"),
            "expected parent memory exhaustion error on large write, got {err:?}"
        );
        drop(writer);
        Ok(())
    }

    #[tokio::test]
    async fn test_optimize_spill_resources_constrained_write_buffer_cap_falls_back_to_chunked_writes()
    -> Result<()> {
        use lance_io::spill::LocalSpillStore;
        use tokio::io::AsyncWriteExt;

        let constrained = Arc::new(OptimizeSpillResources::with_max_write_buffer_bytes(Some(
            CONSTRAINED_SPILL_WRITE_BUFFER_BYTES,
        )));
        assert!(
            constrained
                .reserve("spill write buffer", CONSTRAINED_SPILL_WRITE_BUFFER_BYTES)
                .is_ok()
        );
        assert!(
            constrained
                .reserve(
                    "spill write buffer",
                    CONSTRAINED_SPILL_WRITE_BUFFER_BYTES + 1
                )
                .is_err()
        );
        // Large spill reads must never be rejected by the write-buffer cap.
        assert!(
            constrained
                .reserve("spill read buffer", 2 * 1024 * 1024)
                .is_ok()
        );

        let raw_parent: Arc<dyn SpillStore> = Arc::new(LocalSpillStore::new()?);
        let (scoped, _) = raw_parent.scope_with_resources(Some(4 * 1024 * 1024), constrained)?;
        let (mut writer, spill) = scoped.new_spill().await?;
        let payload = vec![0x3Cu8; 1024 * 1024];
        writer.write_all(&payload).await?;
        AsyncWriteExt::shutdown(&mut writer).await?;
        drop(writer);

        let reader = spill.reader().await?;
        let read_back = reader.get_range_u64(0..payload.len() as u64).await?;
        assert_eq!(read_back.as_ref(), payload.as_slice());
        Ok(())
    }
}
