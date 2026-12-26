// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::num::NonZeroU32;
use std::ops::Range;
use std::pin::Pin;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

use arrow_array::{RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use datafusion::common::Column;
use datafusion::error::DataFusionError;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_expr::Expr;
use futures::{Stream, StreamExt};
use lance_arrow::RecordBatchExt;
use lance_arrow::json::convert_lance_json_to_arrow;
use lance_core::ROW_ADDR;
use lance_core::datatypes::{BlobHandling, Schema};
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_datafusion::projection::{OutputColumn, ProjectionPlan};
use lance_table_runtime::{
    MissingRowPolicy, TableView, TakeOptions, TakeProjection, TakeSelection,
};
use tracing::Span;

use super::{
    Dataset, ProjectionRequest, fragment::FileFragment, scanner::DatasetRecordBatchStream,
};
use crate::{Error, Result};

#[derive(Debug, Default)]
struct TakeIoStats {
    fragments_selected: AtomicU64,
    logical_ranges: AtomicU64,
    logical_requested_bytes: AtomicU64,
    logical_union_bytes: AtomicU64,
    physical_iops: AtomicU64,
    scheduler_requests: AtomicU64,
    physical_bytes: AtomicU64,
    cloud_reader_attempts: AtomicU64,
    cloud_reader_failed_attempts: AtomicU64,
    cloud_reader_body_bytes: AtomicU64,
    active_reads: AtomicU64,
    peak_active_reads: AtomicU64,
    max_queue_time_ns: AtomicU64,
    max_read_time_ns: AtomicU64,
}

#[derive(Debug, Clone, Copy)]
struct TakeIoSnapshot {
    fragments_selected: u64,
    logical_ranges: u64,
    logical_requested_bytes: u64,
    logical_union_bytes: u64,
    physical_iops: u64,
    scheduler_requests: u64,
    physical_bytes: u64,
    cloud_reader_attempts: u64,
    cloud_reader_failed_attempts: u64,
    cloud_reader_body_bytes: u64,
    peak_active_reads: u64,
    max_queue_time_ns: u64,
    max_read_time_ns: u64,
}

struct TakeTraceGuard {
    span: Span,
    stats: Arc<TakeIoStats>,
    started_at: Instant,
    outcome: &'static str,
    is_recorded: bool,
}

fn duration_ns(duration: Duration) -> u64 {
    duration.as_nanos().min(u64::MAX as u128) as u64
}

impl TakeIoStats {
    fn snapshot(&self) -> TakeIoSnapshot {
        TakeIoSnapshot {
            fragments_selected: self.fragments_selected.load(Ordering::Relaxed),
            logical_ranges: self.logical_ranges.load(Ordering::Relaxed),
            logical_requested_bytes: self.logical_requested_bytes.load(Ordering::Relaxed),
            logical_union_bytes: self.logical_union_bytes.load(Ordering::Relaxed),
            physical_iops: self.physical_iops.load(Ordering::Relaxed),
            scheduler_requests: self.scheduler_requests.load(Ordering::Relaxed),
            physical_bytes: self.physical_bytes.load(Ordering::Relaxed),
            cloud_reader_attempts: self.cloud_reader_attempts.load(Ordering::Relaxed),
            cloud_reader_failed_attempts: self.cloud_reader_failed_attempts.load(Ordering::Relaxed),
            cloud_reader_body_bytes: self.cloud_reader_body_bytes.load(Ordering::Relaxed),
            peak_active_reads: self.peak_active_reads.load(Ordering::Relaxed),
            max_queue_time_ns: self.max_queue_time_ns.load(Ordering::Relaxed),
            max_read_time_ns: self.max_read_time_ns.load(Ordering::Relaxed),
        }
    }
}

impl IoStatsRecorder for TakeIoStats {
    fn record_fragments_selected(&self, count: usize) {
        self.fragments_selected
            .store(count as u64, Ordering::Relaxed);
    }

    fn record_request(&self, ranges: &[Range<u64>]) {
        self.record_request_transform(ranges, ranges);
    }

    fn record_request_transform(
        &self,
        logical_ranges: &[Range<u64>],
        physical_ranges: &[Range<u64>],
    ) {
        self.scheduler_requests.fetch_add(1, Ordering::Relaxed);
        self.logical_ranges
            .fetch_add(logical_ranges.len() as u64, Ordering::Relaxed);
        self.logical_requested_bytes
            .fetch_add(ranges_bytes(logical_ranges), Ordering::Relaxed);
        self.logical_union_bytes
            .fetch_add(union_bytes(logical_ranges), Ordering::Relaxed);
        self.physical_iops
            .fetch_add(physical_ranges.len() as u64, Ordering::Relaxed);
        self.physical_bytes
            .fetch_add(ranges_bytes(physical_ranges), Ordering::Relaxed);
    }

    fn record_cloud_reader_attempt(&self, body_bytes: u64, failed: bool) {
        self.cloud_reader_attempts.fetch_add(1, Ordering::Relaxed);
        self.cloud_reader_body_bytes
            .fetch_add(body_bytes, Ordering::Relaxed);
        if failed {
            self.cloud_reader_failed_attempts
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    fn records_cloud_reader_attempts(&self) -> bool {
        true
    }

    fn records_read_lifecycle(&self) -> bool {
        true
    }

    fn record_read_started(&self, queue_time: Duration) {
        let active = self.active_reads.fetch_add(1, Ordering::Relaxed) + 1;
        self.peak_active_reads.fetch_max(active, Ordering::Relaxed);
        self.max_queue_time_ns
            .fetch_max(duration_ns(queue_time), Ordering::Relaxed);
    }

    fn record_read_completed(&self, read_time: Duration) {
        self.active_reads.fetch_sub(1, Ordering::Relaxed);
        self.max_read_time_ns
            .fetch_max(duration_ns(read_time), Ordering::Relaxed);
    }
}

fn ranges_bytes(ranges: &[Range<u64>]) -> u64 {
    ranges.iter().fold(0_u64, |total, range| {
        total.saturating_add(range.end.saturating_sub(range.start))
    })
}

fn union_bytes(ranges: &[Range<u64>]) -> u64 {
    let Some(first) = ranges.first() else {
        return 0;
    };
    let mut total = 0_u64;
    let mut current = first.clone();
    for range in &ranges[1..] {
        if range.start <= current.end {
            current.end = current.end.max(range.end);
        } else {
            total = total.saturating_add(current.end.saturating_sub(current.start));
            current = range.clone();
        }
    }
    total.saturating_add(current.end.saturating_sub(current.start))
}

impl TakeTraceGuard {
    fn new(span: Span) -> Self {
        Self {
            span,
            stats: Arc::new(TakeIoStats::default()),
            started_at: Instant::now(),
            outcome: "cancelled",
            is_recorded: false,
        }
    }

    fn stats(&self) -> Arc<TakeIoStats> {
        self.stats.clone()
    }

    fn finish<T>(&mut self, result: &Result<T>) {
        self.outcome = if result.is_ok() { "ok" } else { "error" };
        self.record();
    }

    fn record(&mut self) {
        if self.is_recorded {
            return;
        }
        let stats = self.stats.snapshot();
        self.span
            .record("fragments_selected", stats.fragments_selected);
        self.span.record("logical_ranges", stats.logical_ranges);
        self.span
            .record("logical_requested_bytes", stats.logical_requested_bytes);
        self.span
            .record("logical_union_bytes", stats.logical_union_bytes);
        self.span.record("physical_iops", stats.physical_iops);
        self.span
            .record("scheduler_requests", stats.scheduler_requests);
        self.span.record("physical_bytes", stats.physical_bytes);
        self.span
            .record("cloud_reader_attempts", stats.cloud_reader_attempts);
        self.span.record(
            "cloud_reader_failed_attempts",
            stats.cloud_reader_failed_attempts,
        );
        self.span
            .record("cloud_reader_body_bytes", stats.cloud_reader_body_bytes);
        self.span
            .record("peak_active_reads", stats.peak_active_reads);
        self.span
            .record("max_scheduler_queue_time_ns", stats.max_queue_time_ns);
        self.span
            .record("max_child_read_time_ns", stats.max_read_time_ns);
        self.span
            .record("elapsed_ns", duration_ns(self.started_at.elapsed()));
        self.span.record("outcome", self.outcome);
        self.is_recorded = true;
    }
}

impl Drop for TakeTraceGuard {
    fn drop(&mut self) {
        self.record();
    }
}

pub async fn row_offsets_to_row_addresses(
    fragments: &[FileFragment],
    row_indices: &[u64],
) -> Result<Vec<u64>> {
    lance_table_runtime::take::row_offsets_to_row_addresses(
        fragments.iter().map(FileFragment::as_runtime),
        row_indices,
    )
    .await
}

pub async fn take(
    dataset: &Dataset,
    offsets: &[u64],
    projection: ProjectionRequest,
    span: Option<Span>,
) -> Result<RecordBatch> {
    take_with_io_parallelism(dataset, offsets, projection, None, span).await
}

pub async fn take_with_io_parallelism(
    dataset: &Dataset,
    offsets: &[u64],
    projection: ProjectionRequest,
    io_parallelism: Option<u32>,
    span: Option<Span>,
) -> Result<RecordBatch> {
    let mut trace = span.map(TakeTraceGuard::new);
    let io_stats = trace.as_ref().map(TakeTraceGuard::stats);
    let result = execute_take(dataset, offsets, projection, io_parallelism, io_stats).await;
    if let Some(trace) = trace.as_mut() {
        trace.finish(&result);
    }
    result
}

async fn execute_take(
    dataset: &Dataset,
    offsets: &[u64],
    projection: ProjectionRequest,
    io_parallelism: Option<u32>,
    io_stats: Option<Arc<TakeIoStats>>,
) -> Result<RecordBatch> {
    let io_parallelism = io_parallelism
        .map(|limit| {
            NonZeroU32::new(limit).ok_or_else(|| {
                Error::invalid_input("take io_parallelism must be greater than 0, got 0")
            })
        })
        .transpose()?;
    let view = dataset.table_view();
    let io_stats = io_stats.map(|stats| stats as Arc<dyn IoStatsRecorder>);
    match projection {
        ProjectionRequest::Schema(schema) => {
            let projection = TakeProjection::try_new(dataset.manifest.clone(), &schema)?;
            view.take_with_options_with_io_stats(
                TakeSelection::Indices(offsets),
                &projection,
                TakeOptions {
                    io_parallelism,
                    ..Default::default()
                },
                io_stats,
            )
            .await
        }
        projection @ ProjectionRequest::Sql(_) => {
            let projection = projection.into_projection_plan_for(dataset.manifest.clone())?;
            take_expressions(
                &view,
                TakeSelection::Indices(offsets),
                Arc::new(projection),
                TakeOptions {
                    io_parallelism,
                    ..Default::default()
                },
                io_stats,
            )
            .await
        }
    }
}

pub async fn take_rows(
    dataset: &Dataset,
    row_ids: &[u64],
    projection: ProjectionRequest,
) -> Result<RecordBatch> {
    let output = build_take_output(dataset.manifest.clone(), projection)?;
    execute_rows_take(
        dataset,
        TakeRowsRef::Ids(row_ids),
        output,
        TakeOptions::default(),
        MissingRowPolicy::Ignore,
        None,
    )
    .await
}

async fn take_expressions(
    view: &TableView<'_>,
    selection: TakeSelection<'_>,
    projection: Arc<ProjectionPlan>,
    options: TakeOptions,
    io_stats: Option<Arc<dyn IoStatsRecorder>>,
) -> Result<RecordBatch> {
    let batch = take_stored_expressions(view, selection, projection, options, io_stats).await?;
    Ok(convert_lance_json_to_arrow(&batch)?)
}

/// Take rows by physical address, keeping JSON columns as the JSONB that a scan
/// plan carries. The public takes return them as Arrow JSON text instead.
pub async fn take_stored_addresses(
    dataset: &Dataset,
    addresses: &[u64],
    projection: Arc<ProjectionPlan>,
) -> Result<RecordBatch> {
    take_stored_expressions(
        &dataset.table_view(),
        TakeSelection::RowAddresses(addresses),
        projection,
        TakeOptions::default(),
        None,
    )
    .await
}

async fn take_stored_expressions(
    view: &TableView<'_>,
    selection: TakeSelection<'_>,
    mut projection: Arc<ProjectionPlan>,
    options: TakeOptions,
    io_stats: Option<Arc<dyn IoStatsRecorder>>,
) -> Result<RecordBatch> {
    let batch = view
        .take_physical_with_io_stats(
            selection,
            &projection.physical_projection,
            projection.must_add_row_offset,
            options,
            io_stats,
        )
        .await?;
    let Some(batch) = batch else {
        let mut batch = RecordBatch::new_empty(Arc::new(projection.output_schema()?));
        if options.with_row_address && batch.column_by_name(ROW_ADDR).is_none() {
            batch = batch.try_with_column(
                ArrowField::new(ROW_ADDR, DataType::UInt64, false),
                Arc::new(UInt64Array::from(Vec::<u64>::new())),
            )?;
        }
        return Ok(batch);
    };

    if options.with_row_address
        && !projection
            .requested_output_expr
            .iter()
            .any(|c| c.name == ROW_ADDR)
    {
        Arc::make_mut(&mut projection)
            .requested_output_expr
            .push(OutputColumn {
                expr: Expr::Column(Column::from_name(ROW_ADDR)),
                name: ROW_ADDR.to_string(),
            });
    }
    projection.project_batch(batch).await
}

/// Get a stream of batches based on iterator of ranges of row numbers.
///
/// `batch_readahead` must be greater than zero; otherwise the stream yields an invalid-input error.
///
/// This is an experimental API. It may change at any time.
pub fn take_scan(
    dataset: &Dataset,
    row_ranges: Pin<Box<dyn Stream<Item = Result<Range<u64>>> + Send>>,
    projection: Arc<Schema>,
    batch_readahead: usize,
) -> DatasetRecordBatchStream {
    // `take` returns blob columns as descriptions, so the stream must declare them too.
    let output_schema = Schema {
        fields: projection
            .fields
            .iter()
            .map(|field| BlobHandling::default().unload_if_needed(field.clone()))
            .collect(),
        metadata: projection.metadata.clone(),
    };
    let arrow_schema = Arc::new(ArrowSchema::from(&output_schema));
    if batch_readahead == 0 {
        let error = DataFusionError::from(Error::invalid_input(
            "batch_readahead must be greater than 0, got 0",
        ));
        return DatasetRecordBatchStream::new(Box::pin(RecordBatchStreamAdapter::new(
            arrow_schema,
            futures::stream::once(std::future::ready(Err(error))),
        )));
    }
    let dataset = Arc::new(dataset.clone());
    let batch_stream = row_ranges
        .map(move |res| {
            let dataset = dataset.clone();
            let projection = projection.clone();
            let fut = async move {
                let range = res.map_err(|err| DataFusionError::External(Box::new(err)))?;
                let row_pos: Vec<u64> = (range.start..range.end).collect();
                dataset
                    .take(&row_pos, ProjectionRequest::Schema(projection.clone()))
                    .await
                    .map_err(|err| DataFusionError::External(Box::new(err)))
            };
            async move { lance_core::utils::tokio::spawn(fut).await.unwrap() }
        })
        .buffered(batch_readahead);

    DatasetRecordBatchStream::new(Box::pin(RecordBatchStreamAdapter::new(
        arrow_schema,
        batch_stream,
    )))
}

enum TakeRowsRef<'a> {
    Ids(&'a [u64]),
    Addresses(&'a [u64]),
}

#[derive(Clone, Debug)]
enum TakeRows {
    Ids(Vec<u64>),
    Addresses(Vec<u64>),
}

impl TakeRows {
    fn as_ref(&self) -> TakeRowsRef<'_> {
        match self {
            Self::Ids(rows) => TakeRowsRef::Ids(rows),
            Self::Addresses(rows) => TakeRowsRef::Addresses(rows),
        }
    }
}

#[derive(Clone, Debug)]
enum TakeOutput {
    Schema(TakeProjection),
    Expressions(Arc<ProjectionPlan>),
}

fn build_take_output(
    manifest: Arc<lance_table::format::Manifest>,
    projection: ProjectionRequest,
) -> Result<TakeOutput> {
    match projection {
        ProjectionRequest::Schema(schema) => Ok(TakeOutput::Schema(TakeProjection::try_new(
            manifest, &schema,
        )?)),
        projection @ ProjectionRequest::Sql(_) => Ok(TakeOutput::Expressions(Arc::new(
            projection.into_projection_plan_for(manifest)?,
        ))),
    }
}

async fn execute_rows_take(
    dataset: &Dataset,
    rows: TakeRowsRef<'_>,
    output: TakeOutput,
    options: TakeOptions,
    missing_row_policy: MissingRowPolicy,
    io_stats: Option<Arc<dyn IoStatsRecorder>>,
) -> Result<RecordBatch> {
    let strict = missing_row_policy == MissingRowPolicy::Error;
    let resolved_addrs: Vec<u64>;
    let selection = match rows {
        TakeRowsRef::Ids([]) => TakeSelection::RowAddresses(&[]),
        TakeRowsRef::Ids(ids) => {
            if let Some(resolved) = crate::dataset::rowids::resolve_take_row_ids(
                dataset,
                ids,
                !options.ignore_deletions,
            )
            .await?
            {
                if strict {
                    let missing = ids
                        .iter()
                        .zip(&resolved)
                        .filter(|(_, address)| address.is_none())
                        .map(|(&id, _)| id)
                        .collect::<Vec<_>>();
                    if !missing.is_empty() {
                        return Err(Error::invalid_input(format!(
                            "{} of {} requested row IDs are deleted or unknown; first missing: {:?}",
                            missing.len(),
                            ids.len(),
                            &missing[..missing.len().min(10)]
                        )));
                    }
                }
                resolved_addrs = resolved.into_iter().flatten().map(u64::from).collect();
                TakeSelection::RowAddresses(&resolved_addrs)
            } else {
                TakeSelection::RowAddresses(ids)
            }
        }
        TakeRowsRef::Addresses(addrs) => TakeSelection::RowAddresses(addrs),
    };
    let requested = match rows {
        TakeRowsRef::Ids(rows) | TakeRowsRef::Addresses(rows) => rows.len(),
    };
    let view = dataset.table_view();
    let batch = match output {
        TakeOutput::Schema(projection) => {
            view.take_with_options_with_io_stats(selection, &projection, options, io_stats)
                .await?
        }
        TakeOutput::Expressions(projection) => {
            take_expressions(&view, selection, projection, options, io_stats).await?
        }
    };
    // A physical-address take omits deleted rows without naming them.
    if strict && batch.num_rows() != requested {
        return Err(Error::invalid_input(format!(
            "take returned {} of {requested} requested rows; the others are deleted",
            batch.num_rows()
        )));
    }
    Ok(batch)
}

/// Builder for the `take` operation.
#[derive(Clone, Debug)]
pub struct TakeBuilder {
    dataset: Arc<Dataset>,
    rows: TakeRows,
    output: TakeOutput,
    with_row_address: bool,
    ignore_deletions: bool,
    missing_row_policy: MissingRowPolicy,
    io_parallelism: Option<u32>,
}

impl TakeBuilder {
    /// Create a new `TakeBuilder` for taking by id
    pub fn try_new_from_ids(
        dataset: Arc<Dataset>,
        row_ids: Vec<u64>,
        projection: ProjectionRequest,
    ) -> Result<Self> {
        let output = build_take_output(dataset.manifest.clone(), projection)?;
        Ok(Self {
            dataset,
            rows: TakeRows::Ids(row_ids),
            output,
            with_row_address: false,
            ignore_deletions: false,
            missing_row_policy: MissingRowPolicy::Ignore,
            io_parallelism: None,
        })
    }

    /// Create a new `TakeBuilder` for taking by address
    pub fn try_new_from_addresses(
        dataset: Arc<Dataset>,
        addresses: Vec<u64>,
        projection: Arc<ProjectionPlan>,
    ) -> Result<Self> {
        Ok(Self {
            dataset,
            rows: TakeRows::Addresses(addresses),
            output: TakeOutput::Expressions(projection),
            with_row_address: false,
            ignore_deletions: false,
            missing_row_policy: MissingRowPolicy::Ignore,
            io_parallelism: None,
        })
    }

    /// Create a new `TakeBuilder` for taking by physical row address with a projection request.
    pub fn try_new_from_address_projection(
        dataset: Arc<Dataset>,
        addresses: Vec<u64>,
        projection: ProjectionRequest,
    ) -> Result<Self> {
        let output = build_take_output(dataset.manifest.clone(), projection)?;
        Ok(Self {
            dataset,
            rows: TakeRows::Addresses(addresses),
            output,
            with_row_address: false,
            ignore_deletions: false,
            missing_row_policy: MissingRowPolicy::Ignore,
            io_parallelism: None,
        })
    }

    /// Adds row addresses to the output
    pub fn with_row_address(mut self, with_row_address: bool) -> Self {
        self.with_row_address = with_row_address;
        self
    }

    /// Takes the rows as if the dataset had no deletions.
    ///
    /// Deletion files are read only where a row id could name more than one
    /// physical copy (fragments whose id spans overlap, as after an update),
    /// neither to filter the rows nor for the other fragments, so on a table
    /// with many fragments the take saves one request per fragment. A deleted
    /// row may come back with its stored values or be dropped, depending on
    /// whether its fragment's deletion vector was needed, so the output is
    /// only complete for live ids: use this only when the ids are known to be
    /// live, for example row ids from an index built after the last deletion.
    pub fn with_ignore_deletions(mut self, ignore_deletions: bool) -> Self {
        self.ignore_deletions = ignore_deletions;
        self
    }

    /// Sets how the take handles requested rows that are deleted or unknown.
    ///
    /// With the default [`MissingRowPolicy::Ignore`], the outcome depends on
    /// the row-ID mode. Without stable row IDs, a row ID is a physical address.
    ///
    /// | Requested ID | Physical addresses | Stable row IDs |
    /// | --- | --- | --- |
    /// | Deleted row | Omitted¹ | Omitted |
    /// | Unknown offset in an existing fragment | [`Error::InvalidInput`] | Omitted |
    /// | Unknown fragment, such as ID 2^63 when no fragment 2^31 exists | [`Error::InvalidInput`] | Omitted |
    ///
    /// ¹ An output that reads the `_rowoffset` system column, or one with
    /// [`Self::with_row_address`], needs one row per address, so the take
    /// fails with [`Error::NotSupported`].
    ///
    /// The other rows keep request order and duplicates. With
    /// [`Self::with_ignore_deletions`], deleted rows can come back instead of
    /// being omitted.
    ///
    /// [`MissingRowPolicy::Error`] fails with [`Error::InvalidInput`] instead
    /// of omitting rows. With stable row IDs, the error gives the number of
    /// missing request positions and the first missing IDs. With physical
    /// addresses, the errors above are unchanged, and an omitted deleted row
    /// fails with the returned and requested row counts. This policy cannot
    /// be combined with [`Self::with_ignore_deletions`].
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance::dataset::MissingRowPolicy;
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: Arc<Dataset>, row_ids: &[u64]) -> Result<()> {
    /// let batch = dataset
    ///     .take_builder(row_ids, dataset.schema().clone())?
    ///     .with_missing_row_policy(MissingRowPolicy::Error)
    ///     .execute()
    ///     .await?;
    /// assert_eq!(batch.num_rows(), row_ids.len());
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_missing_row_policy(mut self, missing_row_policy: MissingRowPolicy) -> Self {
        self.missing_row_policy = missing_row_policy;
        self
    }

    /// Sets the maximum active fragment-reader data reads in the primary base for this take.
    ///
    /// Current-format primary-base data and overlay files opened through the
    /// fragment reader share one scheduler with this request ceiling, and
    /// fragment-reader fanout is capped at `min(store_parallelism, io_parallelism)`.
    /// This does not increase fragment-reader fanout above the store default, so
    /// actual concurrency may be lower. Legacy v1 files, additional-base
    /// schedulers, and auxiliary metadata or lineage reads (such as deletion
    /// vectors and spilled row-ID or row-version sequences) keep their existing
    /// schedulers. Must be greater than zero.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: Arc<Dataset>) -> Result<()> {
    /// let batch = dataset
    ///     .take_builder(&[0, 1, 2], dataset.schema().clone())?
    ///     .with_io_parallelism(64)
    ///     .execute()
    ///     .await?;
    /// # let _ = batch;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_io_parallelism(mut self, io_parallelism: u32) -> Self {
        self.io_parallelism = Some(io_parallelism);
        self
    }

    /// Execute the take operation and return a single batch
    pub async fn execute(self) -> Result<RecordBatch> {
        self.execute_with_io_stats(None).await
    }

    pub(crate) async fn execute_with_io_stats(
        self,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> Result<RecordBatch> {
        let strict = self.missing_row_policy == MissingRowPolicy::Error;
        if strict && self.ignore_deletions {
            return Err(Error::invalid_input(
                "TakeBuilder missing_row_policy Error cannot be combined with ignore_deletions, \
                 which skips the deletion files needed to detect deleted rows",
            ));
        }
        let io_parallelism = self
            .io_parallelism
            .map(|limit| {
                NonZeroU32::new(limit).ok_or_else(|| {
                    Error::invalid_input("TakeBuilder io_parallelism must be greater than 0, got 0")
                })
            })
            .transpose()?;
        let options = TakeOptions {
            with_row_address: self.with_row_address,
            ignore_deletions: self.ignore_deletions,
            io_parallelism,
            ..Default::default()
        };
        execute_rows_take(
            &self.dataset,
            self.rows.as_ref(),
            self.output,
            options,
            self.missing_row_policy,
            io_stats,
        )
        .await
    }

    pub fn is_empty(&self) -> bool {
        match &self.rows {
            TakeRows::Ids(rows) | TakeRows::Addresses(rows) => rows.is_empty(),
        }
    }
}

#[cfg(test)]
mod test {
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int64Type;
    use arrow_array::{Array, ArrayRef};
    use arrow_array::{
        Int32Array, LargeBinaryArray, ListArray, MapArray, RecordBatchIterator, StringArray,
        StructArray,
    };
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::{DataType, Fields, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use lance_arrow::ARROW_EXT_NAME_KEY;
    use lance_arrow::json::{ARROW_JSON_EXT_NAME, is_arrow_json_field, is_json_field};
    use lance_core::utils::address::RowAddress;
    use lance_core::{ROW_ADDR_FIELD, ROW_ID_FIELD};
    use lance_file::version::LanceFileVersion;
    use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy};

    use lance_io::storage::{BackendConfig, BackendWrapper};
    use lance_io::stream::RecordBatchStream;
    use lance_io::utils::testing::{
        DelayConfig, DelayedBackend, TestBackendWrapper, TestStorageProvider, memory_backend,
    };
    use pretty_assertions::assert_eq;
    use rstest::rstest;
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use tracing::{
        Id, Subscriber,
        field::{Field, Visit},
        span::{Attributes, Record},
    };
    use tracing_subscriber::{
        Layer,
        filter::LevelFilter,
        layer::{Context, SubscriberExt},
    };

    use crate::dataset::{
        MergeInsertBuilder, UpdateBuilder, WhenMatched, WhenNotMatched, WriteParams,
        optimize::{CompactionOptions, compact_files},
        scanner::test_dataset::TestVectorDataset,
    };
    use crate::session::Session;
    use crate::utils::test::ThrottledStoreWrapper;

    use super::*;

    const TAKE_SUMMARY_FIELDS: [&str; 16] = [
        "num_rows",
        "fragments_selected",
        "logical_ranges",
        "logical_requested_bytes",
        "logical_union_bytes",
        "physical_iops",
        "scheduler_requests",
        "physical_bytes",
        "cloud_reader_attempts",
        "cloud_reader_failed_attempts",
        "cloud_reader_body_bytes",
        "peak_active_reads",
        "max_scheduler_queue_time_ns",
        "max_child_read_time_ns",
        "elapsed_ns",
        "outcome",
    ];

    #[derive(Debug, Default)]
    struct CapturedTakeSpan {
        field_names: Vec<String>,
        values: BTreeMap<String, String>,
        record_counts: BTreeMap<String, usize>,
    }

    #[derive(Debug, Default)]
    struct TakeSpanState {
        open: HashMap<Id, CapturedTakeSpan>,
        closed: Vec<CapturedTakeSpan>,
    }

    #[derive(Clone, Debug, Default)]
    struct TakeSpanCapture(Arc<Mutex<TakeSpanState>>);

    type LightweightTakeSpan = (String, Vec<String>, BTreeMap<String, String>);

    #[derive(Clone, Debug, Default)]
    struct LightweightTakeSpanCapture(Arc<Mutex<Vec<LightweightTakeSpan>>>);

    struct FieldCapture<'a> {
        values: &'a mut BTreeMap<String, String>,
        record_counts: &'a mut BTreeMap<String, usize>,
    }

    impl Visit for FieldCapture<'_> {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.values.insert(
                field.name().to_string(),
                format!("{value:?}").trim_matches('"').to_string(),
            );
            *self
                .record_counts
                .entry(field.name().to_string())
                .or_default() += 1;
        }

        fn record_u64(&mut self, field: &Field, value: u64) {
            self.values
                .insert(field.name().to_string(), value.to_string());
            *self
                .record_counts
                .entry(field.name().to_string())
                .or_default() += 1;
        }

        fn record_str(&mut self, field: &Field, value: &str) {
            self.values
                .insert(field.name().to_string(), value.to_string());
            *self
                .record_counts
                .entry(field.name().to_string())
                .or_default() += 1;
        }
    }

    impl<S> Layer<S> for TakeSpanCapture
    where
        S: Subscriber,
    {
        fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, _ctx: Context<'_, S>) {
            if attrs.metadata().name() != "take_io" {
                return;
            }
            let mut span = CapturedTakeSpan {
                field_names: attrs
                    .metadata()
                    .fields()
                    .iter()
                    .map(|field| field.name().to_string())
                    .collect(),
                ..Default::default()
            };
            attrs.record(&mut FieldCapture {
                values: &mut span.values,
                record_counts: &mut span.record_counts,
            });
            self.0.lock().unwrap().open.insert(id.clone(), span);
        }

        fn on_record(&self, id: &Id, values: &Record<'_>, _ctx: Context<'_, S>) {
            let mut state = self.0.lock().unwrap();
            let Some(span) = state.open.get_mut(id) else {
                return;
            };
            values.record(&mut FieldCapture {
                values: &mut span.values,
                record_counts: &mut span.record_counts,
            });
        }

        fn on_close(&self, id: Id, _ctx: Context<'_, S>) {
            let mut state = self.0.lock().unwrap();
            if let Some(span) = state.open.remove(&id) {
                state.closed.push(span);
            }
        }
    }

    impl TakeSpanCapture {
        fn take_spans(&self) -> Vec<CapturedTakeSpan> {
            let mut state = self.0.lock().unwrap();
            std::mem::take(&mut state.closed)
        }
    }

    impl<S> Layer<S> for LightweightTakeSpanCapture
    where
        S: Subscriber,
    {
        fn on_new_span(&self, attrs: &Attributes<'_>, _id: &Id, _ctx: Context<'_, S>) {
            let name = attrs.metadata().name();
            if name != "take" && name != "take_with_io_parallelism" {
                return;
            }
            let mut values = BTreeMap::new();
            let mut record_counts = BTreeMap::new();
            attrs.record(&mut FieldCapture {
                values: &mut values,
                record_counts: &mut record_counts,
            });
            self.0.lock().unwrap().push((
                name.to_string(),
                attrs
                    .metadata()
                    .fields()
                    .iter()
                    .map(|field| field.name().to_string())
                    .collect(),
                values,
            ));
        }
    }

    impl LightweightTakeSpanCapture {
        fn take_spans(&self) -> Vec<LightweightTakeSpan> {
            std::mem::take(&mut *self.0.lock().unwrap())
        }
    }

    #[rstest]
    #[case::empty(&[])]
    #[case::contiguous(&[0, 1])]
    #[case::sorted(&[0, 4, 4])]
    #[case::unsorted(&[4, 0, 4])]
    #[case::mixed_deleted(&[4, 1, 0, 4])]
    #[case::deleted_only(&[1, 1])]
    #[tokio::test]
    async fn test_take_empty_projection(
        #[case] indices: &[u64],
        #[values(false, true)] enable_stable_row_ids: bool,
        #[values(false, true)] delete_row: bool,
        #[values(false, true)] by_id: bool,
    ) {
        let data = test_batch(0..6);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data.clone())], data.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 3,
                enable_stable_row_ids,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        if delete_row {
            dataset.delete("i = 1").await.unwrap();
        }
        let expected_rows = if by_id && delete_row {
            indices.iter().filter(|&&id| id != 1).count()
        } else {
            indices.len()
        };
        let row_ids = indices
            .iter()
            .map(|&id| {
                if enable_stable_row_ids {
                    id
                } else {
                    u64::from(RowAddress::new_from_parts((id / 3) as u32, (id % 3) as u32))
                }
            })
            .collect::<Vec<_>>();
        let projection = ProjectionRequest::from_columns(Vec::<&str>::new(), dataset.schema());
        dataset.table_state.storage.io_stats_incremental();
        let batch = if by_id {
            dataset.take_rows(&row_ids, projection).await.unwrap()
        } else {
            dataset.take(indices, projection).await.unwrap()
        };
        assert_eq!(batch.num_columns(), 0);
        assert_eq!(batch.num_rows(), expected_rows);
        assert!(
            dataset
                .table_state
                .storage
                .io_stats_incremental()
                .requests
                .iter()
                .all(|request| !request.path.as_ref().contains("/data/"))
        );

        let projection = ProjectionRequest::from_sql([("answer", "42")]);
        let batch = if by_id {
            dataset.take_rows(&row_ids, projection).await.unwrap()
        } else {
            dataset.take(indices, projection).await.unwrap()
        };
        assert_eq!(batch.num_columns(), 1);
        assert_eq!(batch.num_rows(), expected_rows);
        assert_eq!(batch.schema().field(0).name(), "answer");
        assert_eq!(
            batch["answer"]
                .as_primitive::<Int64Type>()
                .values()
                .as_ref(),
            vec![42; expected_rows]
        );
        assert!(
            dataset
                .table_state
                .storage
                .io_stats_incremental()
                .requests
                .iter()
                .all(|request| !request.path.as_ref().contains("/data/"))
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_take_empty_projection_bounds(#[values(false, true)] enable_stable_row_ids: bool) {
        let data = test_batch(0..6);
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data.clone())], data.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 3,
                enable_stable_row_ids,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        let projection = ProjectionRequest::from_columns(Vec::<&str>::new(), dataset.schema());
        let error = dataset.take(&[6], projection.clone()).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("take index 6 is out of bounds"),
            "{error}"
        );

        if enable_stable_row_ids {
            let batch = dataset.take_rows(&[6], projection.clone()).await.unwrap();
            assert_eq!((batch.num_rows(), batch.num_columns()), (0, 0));
            let batch = dataset.take_rows(&[6, 0, 0], projection).await.unwrap();
            assert_eq!((batch.num_rows(), batch.num_columns()), (2, 0));
        } else {
            let error = dataset
                .take_rows(&[3], projection.clone())
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains("Invalid read params"), "{error}");
            let missing = u64::from(RowAddress::new_from_parts(2, 0));
            let error = dataset.take_rows(&[missing], projection).await.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(
                error.to_string().contains("non-existent fragment: 2"),
                "{error}"
            );
        }
    }

    #[rstest]
    #[case::single(&[6])]
    #[case::repeated(&[6, 6])]
    #[case::sorted(&[0, 6])]
    #[case::unsorted(&[6, 0])]
    #[tokio::test]
    async fn test_take_out_of_bound(
        #[case] indices: &[u64],
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let data = test_batch(0..6);
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data.clone())], data.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 3,
                enable_stable_row_ids,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        let error = dataset
            .take(indices, dataset.schema().clone())
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("take index 6 is out of bounds for a table with 6 rows"),
            "{error}"
        );
    }

    #[rstest]
    #[case::empty(vec![])]
    #[case::missing(vec![100])]
    #[tokio::test]
    async fn test_take_empty_row_address_schema(
        #[case] ids: Vec<u64>,
        #[values(false, true)] explicit_address: bool,
        #[values(false, true)] with_row_address: bool,
    ) {
        let data = test_batch(0..4);
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(data.clone())], data.schema()),
                "memory://",
                Some(WriteParams {
                    max_rows_per_file: 2,
                    enable_stable_row_ids: true,
                    data_storage_version: Some(LanceFileVersion::Stable),
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        assert_eq!(dataset.get_fragments().len(), 2);
        let columns = if explicit_address {
            vec!["i", ROW_ADDR]
        } else {
            vec!["i"]
        };
        let projection = ProjectionRequest::from_columns(columns, dataset.schema());
        let expected = dataset
            .take_builder(&[0], projection.clone())
            .unwrap()
            .with_row_address(with_row_address)
            .execute()
            .await
            .unwrap();
        let actual = dataset
            .take_builder(&ids, projection)
            .unwrap()
            .with_row_address(with_row_address)
            .execute()
            .await
            .unwrap();
        assert_eq!(actual.num_rows(), 0);
        assert_eq!(actual.schema(), expected.schema());
    }

    // Used to validate that futures returned are Send.
    fn require_send<T: Send>(t: T) -> T {
        t
    }

    fn test_batch(i_range: Range<i32>) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, false),
            ArrowField::new("s", DataType::Utf8, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(i_range.clone())),
                Arc::new(StringArray::from_iter_values(
                    i_range.map(|i| format!("str-{}", i)),
                )),
            ],
        )
        .unwrap()
    }

    #[test]
    fn take_io_stats_track_peaks_and_maxima() {
        let stats = TakeIoStats::default();
        stats.record_request_transform(&[0..10, 5..15, 20..25, 20..25], &[0..25]);
        stats.record_cloud_reader_attempt(8, true);
        stats.record_cloud_reader_attempt(25, false);
        stats.record_read_started(Duration::from_millis(7));
        stats.record_read_started(Duration::from_millis(3));
        stats.record_read_completed(Duration::from_millis(5));
        stats.record_read_completed(Duration::from_millis(11));

        let snapshot = stats.snapshot();
        assert_eq!(snapshot.logical_ranges, 4);
        assert_eq!(snapshot.logical_requested_bytes, 30);
        assert_eq!(snapshot.logical_union_bytes, 20);
        assert_eq!(snapshot.physical_iops, 1);
        assert_eq!(snapshot.scheduler_requests, 1);
        assert_eq!(snapshot.physical_bytes, 25);
        assert_eq!(snapshot.cloud_reader_attempts, 2);
        assert_eq!(snapshot.cloud_reader_failed_attempts, 1);
        assert_eq!(snapshot.cloud_reader_body_bytes, 33);
        assert_eq!(snapshot.peak_active_reads, 2);
        assert_eq!(snapshot.max_queue_time_ns, 7_000_000);
        assert_eq!(snapshot.max_read_time_ns, 11_000_000);
        assert_eq!(stats.active_reads.load(Ordering::Relaxed), 0);
    }

    async fn take_trace_dataset() -> Dataset {
        let data = test_batch(0..9);
        Dataset::write(
            RecordBatchIterator::new([Ok(data.clone())], data.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 3,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    fn assert_take_span(
        span: &CapturedTakeSpan,
        outcome: &str,
        num_rows: usize,
        fragments_selected: usize,
        io_parallelism: Option<u32>,
    ) {
        let mut expected_fields = TAKE_SUMMARY_FIELDS.map(str::to_string).to_vec();
        if io_parallelism.is_some() {
            expected_fields.insert(1, "io_parallelism".to_string());
        }
        assert_eq!(span.field_names, expected_fields);
        for field in TAKE_SUMMARY_FIELDS {
            assert_eq!(span.record_counts.get(field), Some(&1), "field {field}");
        }
        assert_eq!(span.values["outcome"], outcome);
        assert_eq!(span.values["num_rows"], num_rows.to_string());
        if let Some(io_parallelism) = io_parallelism {
            assert_eq!(span.record_counts.get("io_parallelism"), Some(&1));
            assert_eq!(span.values["io_parallelism"], io_parallelism.to_string());
        }
        assert_eq!(
            span.values["fragments_selected"],
            fragments_selected.to_string()
        );
        assert!(span.values["elapsed_ns"].parse::<u64>().is_ok());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dataset_take_records_public_paths() {
        let dataset = take_trace_dataset().await;
        let capture = TakeSpanCapture::default();
        let subscriber = tracing_subscriber::registry().with(capture.clone());
        let _guard = tracing::subscriber::set_default(subscriber);

        dataset
            .take(&[0, 1], dataset.schema().clone())
            .await
            .unwrap();
        dataset
            .take(&[0, 3, 6], dataset.schema().clone())
            .await
            .unwrap();
        dataset
            .take_with_io_parallelism(&[6, 0, 3], dataset.schema().clone(), 2)
            .await
            .unwrap();
        let empty = dataset.take(&[], dataset.schema().clone()).await.unwrap();
        assert_eq!(empty.num_rows(), 0);
        let error = dataset
            .take(&[9], dataset.schema().clone())
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let error = dataset
            .take_with_io_parallelism(&[0], dataset.schema().clone(), 0)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");

        let spans = capture.take_spans();
        assert_eq!(spans.len(), 6);
        assert_take_span(&spans[0], "ok", 2, 1, None);
        assert_take_span(&spans[1], "ok", 3, 3, None);
        assert_take_span(&spans[2], "ok", 3, 3, Some(2));
        assert_take_span(&spans[3], "ok", 0, 0, None);
        assert_take_span(&spans[4], "error", 1, 0, None);
        assert_take_span(&spans[5], "error", 1, 0, Some(0));
        for span in &spans[..3] {
            assert!(span.values["logical_ranges"].parse::<u64>().unwrap() > 0);
            assert!(span.values["physical_iops"].parse::<u64>().unwrap() > 0);
            assert!(span.values["scheduler_requests"].parse::<u64>().unwrap() > 0);
            assert!(span.values["physical_bytes"].parse::<u64>().unwrap() > 0);
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dataset_take_records_cloud_transport() {
        let mut config = BackendConfig::new(memory_backend(), "s3").with_block_size(64 * 1024);
        config.list_is_lexically_ordered = true;
        config.io_parallelism = 8;
        config.is_local = false;
        config.is_remote = true;
        let session = Arc::new(Session::default());
        session
            .store_registry()
            .insert("s3", Arc::new(TestStorageProvider(config)));
        let data = test_batch(0..9);
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data.clone())], data.schema()),
            "s3://take-observability-test/table",
            Some(WriteParams {
                max_rows_per_file: 3,
                data_storage_version: Some(LanceFileVersion::Stable),
                session: Some(session),
                commit_handler: Some(Arc::new(
                    lance_table::io::commit::ConditionalPutCommitHandler,
                )),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let capture = TakeSpanCapture::default();
        let subscriber = tracing_subscriber::registry().with(capture.clone());
        let _guard = tracing::subscriber::set_default(subscriber);

        dataset.take(&[0], dataset.schema().clone()).await.unwrap();

        let spans = capture.take_spans();
        assert_eq!(spans.len(), 1);
        assert_take_span(&spans[0], "ok", 1, 1, None);
        assert!(
            spans[0].values["cloud_reader_attempts"]
                .parse::<u64>()
                .unwrap()
                > 0
        );
        assert!(
            spans[0].values["cloud_reader_body_bytes"]
                .parse::<u64>()
                .unwrap()
                > 0
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dataset_take_records_cancellation() {
        let dataset =
            take_trace_dataset()
                .await
                .with_backend_wrappers([Arc::new(ThrottledStoreWrapper {
                    config: DelayConfig {
                        wait_get_per_call: Duration::from_millis(200),
                        ..Default::default()
                    },
                }) as Arc<dyn BackendWrapper>]);
        let capture = TakeSpanCapture::default();
        let subscriber = tracing_subscriber::registry().with(capture.clone());
        let _guard = tracing::subscriber::set_default(subscriber);

        let timed_out = tokio::time::timeout(
            Duration::from_millis(20),
            dataset.take(&[0], dataset.schema().clone()),
        )
        .await;
        assert!(timed_out.is_err());

        let spans = capture.take_spans();
        assert_eq!(spans.len(), 1);
        assert_take_span(&spans[0], "cancelled", 1, 1, None);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dataset_take_preserves_info_spans_without_io_summary() {
        let dataset = take_trace_dataset().await;
        let summary_capture = TakeSpanCapture::default();
        let lightweight_capture = LightweightTakeSpanCapture::default();
        let subscriber = tracing_subscriber::registry()
            .with(summary_capture.clone().with_filter(LevelFilter::INFO))
            .with(lightweight_capture.clone().with_filter(LevelFilter::INFO));
        let _guard = tracing::subscriber::set_default(subscriber);

        dataset.take(&[0], dataset.schema().clone()).await.unwrap();
        dataset
            .take_with_io_parallelism(&[0], dataset.schema().clone(), 2)
            .await
            .unwrap();

        assert!(summary_capture.take_spans().is_empty());
        let lightweight_spans = lightweight_capture.take_spans();
        assert_eq!(lightweight_spans.len(), 2);
        assert_eq!(lightweight_spans[0].0, "take");
        assert_eq!(lightweight_spans[0].1, vec!["num_rows"]);
        assert_eq!(lightweight_spans[0].2["num_rows"], "1");
        assert_eq!(lightweight_spans[1].0, "take_with_io_parallelism");
        assert_eq!(lightweight_spans[1].1, vec!["num_rows", "io_parallelism"]);
        assert_eq!(lightweight_spans[1].2["num_rows"], "1");
        assert_eq!(lightweight_spans[1].2["io_parallelism"], "2");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn concurrent_public_take_summaries_do_not_mix() {
        let dataset = take_trace_dataset().await;
        let capture = TakeSpanCapture::default();
        let subscriber = tracing_subscriber::registry().with(capture.clone());
        let _guard = tracing::subscriber::set_default(subscriber);

        let (one_fragment, two_fragments) = tokio::join!(
            dataset.take(&[0], dataset.schema().clone()),
            dataset.take(&[3, 6], dataset.schema().clone()),
        );
        assert_eq!(one_fragment.unwrap().num_rows(), 1);
        assert_eq!(two_fragments.unwrap().num_rows(), 2);

        let mut spans = capture.take_spans();
        spans.sort_by_key(|span| span.values["num_rows"].parse::<usize>().unwrap());
        assert_eq!(spans.len(), 2);
        assert_take_span(&spans[0], "ok", 1, 1, None);
        assert_take_span(&spans[1], "ok", 2, 2, None);
    }

    #[rstest]
    #[case::top_level(&["i", "nope"], Some("nope"))]
    #[case::nested(&["st.a", "st.nope"], Some("st.nope"))]
    #[case::under_a_leaf(&["i.a"], Some("i.a"))]
    #[case::nested_and_system(&["st.a", "_rowid"], None)]
    #[tokio::test]
    async fn test_take_projection_from_column_names(
        #[case] columns: &[&str],
        #[case] missing: Option<&str>,
    ) {
        let child = Arc::new(ArrowField::new("a", DataType::Int32, false));
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, false),
            ArrowField::new("st", DataType::Struct(vec![child.clone()].into()), false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                Arc::new(StructArray::new(
                    vec![child].into(),
                    vec![Arc::new(Int32Array::from(vec![10, 11]))],
                    None,
                )),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new([Ok(batch)], schema);
        let dataset = Dataset::write(reader, "memory://", None).await.unwrap();

        let projection = ProjectionRequest::try_from_columns(columns, dataset.schema());
        match missing {
            Some(missing) => {
                let err = projection.unwrap_err();
                assert!(matches!(err, Error::FieldNotFound { .. }), "{err:?}");
                assert!(err.to_string().contains(missing), "{err}");
            }
            None => {
                let values = dataset.take(&[1], projection.unwrap()).await.unwrap();
                let st = values["st"].as_struct();
                assert_eq!(st.column_names(), vec!["a"]);
                assert_eq!(
                    st.column(0)
                        .as_primitive::<arrow_array::types::Int32Type>()
                        .value(0),
                    11
                );
                assert!(values.column_by_name("_rowid").is_some());
            }
        }
    }

    /// How a nested field carries one Arrow JSON document per row.
    #[derive(Clone, Copy, Debug)]
    enum NestedJson {
        /// `struct<doc: json>`
        Struct,
        /// `list<struct<doc: json>>` with one element per row
        ListOfStruct,
        /// `map<string, json>` with one entry per row
        Map,
    }

    fn arrow_json_field(name: &str) -> ArrowField {
        ArrowField::new(name, DataType::Utf8, true).with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        )]))
    }

    fn nested_json_array(shape: NestedJson, docs: &[String]) -> ArrayRef {
        let docs: ArrayRef = Arc::new(StringArray::from_iter_values(docs));
        let one_per_row = || OffsetBuffer::from_lengths(std::iter::repeat_n(1, docs.len()));
        let doc_struct = || {
            StructArray::new(
                Fields::from(vec![arrow_json_field("doc")]),
                vec![docs.clone()],
                None,
            )
        };
        match shape {
            NestedJson::Struct => Arc::new(doc_struct()),
            NestedJson::ListOfStruct => {
                let values = doc_struct();
                let item = Arc::new(ArrowField::new("item", values.data_type().clone(), true));
                Arc::new(ListArray::new(item, one_per_row(), Arc::new(values), None))
            }
            NestedJson::Map => {
                let keys: ArrayRef = Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                    "k",
                    docs.len(),
                )));
                let entry_fields = Fields::from(vec![
                    ArrowField::new("key", DataType::Utf8, false),
                    arrow_json_field("value"),
                ]);
                let entries = StructArray::new(entry_fields, vec![keys, docs.clone()], None);
                let entries_field = Arc::new(ArrowField::new(
                    "entries",
                    entries.data_type().clone(),
                    false,
                ));
                Arc::new(MapArray::new(
                    entries_field,
                    one_per_row(),
                    entries,
                    None,
                    false,
                ))
            }
        }
    }

    /// The JSON leaf of `payload`, which a read must return as Arrow JSON.
    fn nested_json_leaf(shape: NestedJson, payload: &ArrowField) -> ArrowField {
        let child = |data_type: &DataType| match data_type {
            DataType::Struct(fields) => fields.clone(),
            other => panic!("expected struct, got {other}"),
        };
        match (shape, payload.data_type()) {
            (NestedJson::Struct, DataType::Struct(fields)) => fields[0].as_ref().clone(),
            (NestedJson::ListOfStruct, DataType::List(item)) => {
                child(item.data_type())[0].as_ref().clone()
            }
            (NestedJson::Map, DataType::Map(entries, _)) => {
                child(entries.data_type())[1].as_ref().clone()
            }
            (shape, other) => panic!("unexpected {shape:?} payload type {other}"),
        }
    }

    fn nested_json_doc(shape: NestedJson, payload: &ArrayRef, row: usize) -> String {
        let docs = match shape {
            NestedJson::Struct => payload.as_struct().column(0).clone(),
            NestedJson::ListOfStruct => payload
                .as_list::<i32>()
                .value(row)
                .as_struct()
                .column(0)
                .clone(),
            NestedJson::Map => payload.as_map().value(row).column(1).clone(),
        };
        let row = if matches!(shape, NestedJson::Struct) {
            row
        } else {
            0
        };
        docs.as_string::<i32>().value(row).to_string()
    }

    /// Rows `(id, label, payload)` whose payload holds `{"v":<version>}`.
    fn nested_json_batch(shape: NestedJson, ids: &[i32], version: i32) -> RecordBatch {
        let docs = ids
            .iter()
            .map(|id| format!(r#"{{"v":{}}}"#, version + id))
            .collect::<Vec<_>>();
        let payload = nested_json_array(shape, &docs);
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("label", DataType::Utf8, true),
            ArrowField::new("payload", payload.data_type().clone(), true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(ids.to_vec())),
                Arc::new(StringArray::from_iter_values(
                    ids.iter().map(|_| "original"),
                )),
                payload,
            ],
        )
        .unwrap()
    }

    #[rstest]
    #[tokio::test]
    async fn test_take(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let data = test_batch(0..400);
        let write_params = WriteParams {
            max_rows_per_file: 40,
            max_rows_per_group: 10,
            data_storage_version: Some(data_storage_version),
            enable_stable_row_ids,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();

        assert_eq!(dataset.count_rows(None).await.unwrap(), 400);
        let projection = Schema::try_from(data.schema().as_ref()).unwrap();
        let values = dataset
            .take(
                &[
                    200, // 200
                    199, // 199
                    39,  // 39
                    40,  // 40
                    199, // 40
                    40,  // 40
                    125, // 125
                ],
                projection,
            )
            .await
            .unwrap();
        assert_eq!(
            RecordBatch::try_new(
                data.schema(),
                vec![
                    Arc::new(Int32Array::from_iter_values([
                        200, 199, 39, 40, 199, 40, 125
                    ])),
                    Arc::new(StringArray::from_iter_values(
                        [200, 199, 39, 40, 199, 40, 125]
                            .iter()
                            .map(|v| format!("str-{v}"))
                    )),
                ],
            )
            .unwrap(),
            values
        );
    }

    /// Nested Arrow JSON must be stored as JSONB by every write path and read
    /// back as Arrow JSON. Maps need file format 2.2.
    #[rstest]
    #[case::struct_json(NestedJson::Struct)]
    #[case::list_struct_json(NestedJson::ListOfStruct)]
    #[case::map_string_json(NestedJson::Map)]
    #[tokio::test]
    async fn test_nested_arrow_json_write_paths(
        #[case] shape: NestedJson,
        #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)]
        data_storage_version: LanceFileVersion,
    ) {
        let write_params = WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        };
        let created = nested_json_batch(shape, &[0, 1], 0);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(created.clone())], created.schema()),
            "memory://",
            Some(write_params.clone()),
        )
        .await
        .unwrap();
        let appended = nested_json_batch(shape, &[2, 3], 0);
        dataset
            .append(
                RecordBatchIterator::new([Ok(appended.clone())], appended.schema()),
                Some(write_params),
            )
            .await
            .unwrap();
        let stored_schema = ArrowSchema::from(dataset.schema());
        assert!(is_json_field(&nested_json_leaf(
            shape,
            stored_schema.field_with_name("payload").unwrap()
        )));

        // Rewrites the row with id 1, JSON payload included, into a new fragment.
        let dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id = 1")
            .unwrap()
            .set("label", "'updated'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;

        // A sub-schema source rewrites the payload column in place: every row of
        // the appended fragment, and one row of the created fragment.
        let source = nested_json_batch(shape, &[0, 2, 3], 100)
            .project(&[0, 2])
            .unwrap();
        let mut merge = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()]).unwrap();
        merge
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing);
        let (dataset, stats) = merge
            .try_build()
            .unwrap()
            .execute_reader(RecordBatchIterator::new(
                [Ok(source.clone())],
                source.schema(),
            ))
            .await
            .unwrap();
        assert_eq!(stats.num_updated_rows, 3);

        let projection = Schema::try_from(created.schema().as_ref()).unwrap();
        let values = dataset
            .take(&[0, 1, 2, 3], projection.clone())
            .await
            .unwrap();
        let values_schema = values.schema();
        let payload_field = values_schema.field_with_name("payload").unwrap();
        assert!(is_arrow_json_field(&nested_json_leaf(shape, payload_field)));
        let ids = values["id"].as_primitive::<arrow_array::types::Int32Type>();
        let labels = values["label"].as_string::<i32>();
        let mut rows = (0..values.num_rows())
            .map(|row| {
                (
                    ids.value(row),
                    labels.value(row).to_string(),
                    nested_json_doc(shape, &values["payload"], row),
                )
            })
            .collect::<Vec<_>>();
        rows.sort();
        let expected = [
            (0, "original", r#"{"v":100}"#),
            (1, "updated", r#"{"v":1}"#),
            (2, "original", r#"{"v":102}"#),
            (3, "original", r#"{"v":103}"#),
        ]
        .map(|(id, label, doc)| (id, label.to_string(), doc.to_string()));
        assert_eq!(rows, expected);

        let empty = dataset.take(&[], projection).await.unwrap();
        assert_eq!(empty.num_rows(), 0);
        assert_eq!(empty.schema(), values_schema);
    }

    #[tokio::test]
    async fn test_take_with_deletion() {
        let data = test_batch(0..120);
        let write_params = WriteParams {
            max_rows_per_file: 40,
            max_rows_per_group: 10,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let mut dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();

        dataset.delete("i in (40, 77, 78, 79)").await.unwrap();

        let projection = Schema::try_from(data.schema().as_ref()).unwrap();
        let values = dataset
            .take(
                &[
                    0,   // 0
                    39,  // 39
                    40,  // 41
                    75,  // 76
                    76,  // 80
                    77,  // 81
                    115, // 119
                ],
                projection,
            )
            .await
            .unwrap();

        assert_eq!(
            RecordBatch::try_new(
                data.schema(),
                vec![
                    Arc::new(Int32Array::from_iter_values([0, 39, 41, 76, 80, 81, 119])),
                    Arc::new(StringArray::from_iter_values(
                        [0, 39, 41, 76, 80, 81, 119]
                            .iter()
                            .map(|v| format!("str-{v}"))
                    )),
                ],
            )
            .unwrap(),
            values
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_take_literal_column_names(#[values(1, 2)] max_rows_per_file: usize) {
        let data = arrow_array::record_batch!(
            ("a", Int64, [1, 2]),
            ("`a`", Int32, [10, 20]),
            ("a`b", Utf8, ["x", "y"]),
            ("`_rowaddr`", Int32, [100, 200])
        )
        .unwrap();
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let dataset = Dataset::write(
            batches,
            "memory://",
            Some(WriteParams {
                max_rows_per_file,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let expected = arrow_array::record_batch!(
            ("a", Int64, [2, 1, 2]),
            ("`a`", Int32, [20, 10, 20]),
            ("a`b", Utf8, ["y", "x", "y"]),
            ("`_rowaddr`", Int32, [200, 100, 200])
        )
        .unwrap();
        let actual = dataset
            .take(&[1, 0, 1], dataset.schema().clone())
            .await
            .unwrap();
        assert_eq!(actual.schema(), expected.schema());
        assert_eq!(actual, expected);
    }

    #[rstest]
    #[tokio::test]
    async fn test_take_with_projection(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let data = test_batch(0..400);
        let write_params = WriteParams {
            data_storage_version: Some(data_storage_version),
            enable_stable_row_ids,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let mut dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();

        assert_eq!(dataset.count_rows(None).await.unwrap(), 400);
        let projection =
            ProjectionRequest::from_sql([("foo", "i"), ("bar", "i*2"), ("offset", "_rowoffset")]);
        let values = dataset
            .take(&[10, 50, 100], projection.clone())
            .await
            .unwrap();

        let expected_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("foo", DataType::Int32, false),
            ArrowField::new("bar", DataType::Int32, false),
            ArrowField::new("offset", DataType::UInt64, false),
        ]));
        assert_eq!(
            RecordBatch::try_new(
                expected_schema,
                vec![
                    Arc::new(Int32Array::from_iter_values([10, 50, 100])),
                    Arc::new(Int32Array::from_iter_values([20, 100, 200])),
                    Arc::new(UInt64Array::from(vec![10, 50, 100])),
                ],
            )
            .unwrap(),
            values
        );

        let values2 = dataset
            .take_rows(&[10, 50, 100], projection.clone())
            .await
            .unwrap();
        assert_eq!(values, values2);

        let empty = RecordBatch::new_empty(values.schema());
        assert_eq!(dataset.take(&[], projection.clone()).await.unwrap(), empty);
        assert_eq!(
            dataset.take_rows(&[], projection.clone()).await.unwrap(),
            empty
        );
        if enable_stable_row_ids {
            dataset.delete("i = 10").await.unwrap();
            assert_eq!(dataset.take_rows(&[10], projection).await.unwrap(), empty);
        }
    }

    #[tokio::test]
    async fn test_take_legacy_blob_input_on_v2_2() {
        let mut metadata = HashMap::new();
        metadata.insert(lance_arrow::BLOB_META_KEY.to_string(), "true".to_string());

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("blob", DataType::LargeBinary, true).with_metadata(metadata),
        ]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(LargeBinaryArray::from(vec![Some(
                b"hello".as_slice(),
            )]))],
        )
        .unwrap();

        let write_params = WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(batch)], schema);
        let dataset = Arc::new(
            Dataset::write(batches, "memory://", Some(write_params))
                .await
                .unwrap(),
        );
        let blobs = dataset.take_blobs_by_indices(&[0], "blob").await.unwrap();
        assert_eq!(
            blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"hello"
        );
    }

    #[tokio::test]
    async fn test_take_blob_v2_from_blob_v2_struct_on_v2_2() {
        let schema = Arc::new(ArrowSchema::new(vec![crate::blob::blob_field(
            "blob", true,
        )]));
        let mut builder = crate::blob::BlobArrayBuilder::new(1);
        builder.push_bytes(b"hello").unwrap();
        let array = builder.finish().unwrap();

        let batch = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
        let write_params = WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(batch)], schema);
        let dataset = crate::dataset::write::InsertBuilder::new("memory://")
            .with_params(&write_params)
            .execute_stream(batches)
            .await
            .unwrap();

        let proj = ProjectionRequest::from_columns(["blob"], dataset.schema());
        let values = dataset.take(&[0u64], proj).await.unwrap();

        let struct_arr = values.column(0).as_struct();
        assert_eq!(struct_arr.fields().len(), 5);
        assert_eq!(struct_arr.fields()[0].name(), "kind");
        assert_eq!(struct_arr.fields()[1].name(), "position");
        assert_eq!(struct_arr.fields()[2].name(), "size");
        assert_eq!(struct_arr.fields()[3].name(), "blob_id");
        assert_eq!(struct_arr.fields()[4].name(), "blob_uri");
    }

    #[tokio::test]
    async fn test_projection_plan_accepts_unloaded_legacy_blob_schema() {
        let mut metadata = HashMap::new();
        metadata.insert(lance_arrow::BLOB_META_KEY.to_string(), "true".to_string());
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("blob", DataType::LargeBinary, true).with_metadata(metadata),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(LargeBinaryArray::from(vec![Some(
                b"hello".as_slice(),
            )]))],
        )
        .unwrap();
        let write_params = WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(batch)], schema);
        let dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();

        let mut projection = dataset.schema().project(&["blob"]).unwrap();
        projection.fields[0].unload();

        let projection = ProjectionRequest::from_schema(projection)
            .into_projection_plan(Arc::new(dataset))
            .unwrap();

        let output_schema = projection.output_schema().unwrap();
        let blob_field = output_schema.field_with_name("blob").unwrap();
        let DataType::Struct(fields) = blob_field.data_type() else {
            panic!("expected blob output schema to be a struct, got {blob_field:?}");
        };
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].name(), "position");
        assert_eq!(fields[1].name(), "size");
    }

    #[rstest]
    #[tokio::test]
    async fn test_take_rowid_rowaddr_with_projection_enable_stable_row_ids_projection_from_sql(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) {
        let data = test_batch(0..400);
        let write_params = WriteParams {
            data_storage_version: Some(data_storage_version),
            enable_stable_row_ids: true,
            max_rows_per_file: 50,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();

        assert_eq!(dataset.count_rows(None).await.unwrap(), 400);
        let projection = ProjectionRequest::from_sql(vec![
            ("foo", "i"),
            ("bar", "i*2"),
            ("_rowid", "_rowid"),
            ("_rowaddr", "_rowaddr"),
        ]);
        let values = dataset
            .take(&[10, 50, 100], projection.clone())
            .await
            .unwrap();
        let expected_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("foo", DataType::Int32, false),
            ArrowField::new("bar", DataType::Int32, false),
            ROW_ID_FIELD.clone(),
            ROW_ADDR_FIELD.clone(),
        ]));
        assert_eq!(
            RecordBatch::try_new(
                expected_schema,
                vec![
                    Arc::new(Int32Array::from_iter_values([10, 50, 100])),
                    Arc::new(Int32Array::from_iter_values([20, 100, 200])),
                    Arc::new(UInt64Array::from_iter_values([10, 50, 100])),
                    Arc::new(UInt64Array::from_iter_values([10, 4294967296, 8589934592])),
                ],
            )
            .unwrap(),
            values
        );

        let values2 = dataset.take_rows(&[10, 50, 100], projection).await.unwrap();
        assert_eq!(values, values2);
    }

    #[rstest]
    #[tokio::test]
    async fn test_take_rowid_rowaddr_with_projection_enable_stable_row_ids_projection_from_columns(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) {
        let data = test_batch(0..400);
        let write_params = WriteParams {
            data_storage_version: Some(data_storage_version),
            enable_stable_row_ids: true,
            max_rows_per_file: 50,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();

        assert_eq!(dataset.count_rows(None).await.unwrap(), 400);
        let projection =
            ProjectionRequest::from_columns(["_rowid", "_rowaddr", "i"], dataset.schema());

        let values = dataset
            .take(&[10, 50, 100], projection.clone())
            .await
            .unwrap();
        let expected_schema = Arc::new(ArrowSchema::new(vec![
            ROW_ID_FIELD.clone(),
            ROW_ADDR_FIELD.clone(),
            ArrowField::new("i", DataType::Int32, false),
        ]));
        assert_eq!(
            RecordBatch::try_new(
                expected_schema.clone(),
                vec![
                    Arc::new(UInt64Array::from_iter_values([10, 50, 100])),
                    Arc::new(UInt64Array::from_iter_values([10, 4294967296, 8589934592])),
                    Arc::new(Int32Array::from_iter_values([10, 50, 100])),
                ],
            )
            .unwrap(),
            values
        );

        let values2 = dataset
            .take_rows(&[10, 50, 100], projection.clone())
            .await
            .unwrap();
        assert_eq!(values, values2);

        let values3 = dataset
            .take(&[50, 100, 10], projection.clone())
            .await
            .unwrap();
        assert_eq!(
            RecordBatch::try_new(
                expected_schema,
                vec![
                    Arc::new(UInt64Array::from_iter_values([50, 100, 10])),
                    Arc::new(UInt64Array::from_iter_values([4294967296, 8589934592, 10])),
                    Arc::new(Int32Array::from_iter_values([50, 100, 10])),
                ],
            )
            .unwrap(),
            values3
        );
        let values4 = dataset.take_rows(&[50, 100, 10], projection).await.unwrap();
        assert_eq!(values3, values4);
    }

    #[rstest]
    #[tokio::test]
    async fn test_take_rowid_rowaddr_with_projection_disable_stable_row_ids_projection_from_sql(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) {
        let data = test_batch(0..400);
        let write_params = WriteParams {
            data_storage_version: Some(data_storage_version),
            enable_stable_row_ids: false,
            max_rows_per_file: 50,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();

        assert_eq!(dataset.count_rows(None).await.unwrap(), 400);
        let projection = ProjectionRequest::from_sql(vec![
            ("foo", "i"),
            ("bar", "i*2"),
            ("_rowid", "_rowid"),
            ("_rowaddr", "_rowaddr"),
        ]);
        let values = dataset
            .take(&[10, 50, 100], projection.clone())
            .await
            .unwrap();
        let expected_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("foo", DataType::Int32, false),
            ArrowField::new("bar", DataType::Int32, false),
            ROW_ID_FIELD.clone(),
            ROW_ADDR_FIELD.clone(),
        ]));
        assert_eq!(
            RecordBatch::try_new(
                expected_schema,
                vec![
                    Arc::new(Int32Array::from_iter_values([10, 50, 100])),
                    Arc::new(Int32Array::from_iter_values([20, 100, 200])),
                    Arc::new(UInt64Array::from_iter_values([10, 4294967296, 8589934592])),
                    Arc::new(UInt64Array::from_iter_values([10, 4294967296, 8589934592])),
                ],
            )
            .unwrap(),
            values
        );

        let values2 = dataset
            .take_rows(&[10, 4294967296, 8589934592], projection)
            .await
            .unwrap();
        assert_eq!(values, values2);
    }

    #[rstest]
    #[tokio::test]
    async fn test_take_rowid_rowaddr_with_projection_disable_stable_row_ids_projection_from_columns(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) {
        let data = test_batch(0..400);
        let write_params = WriteParams {
            data_storage_version: Some(data_storage_version),
            enable_stable_row_ids: false,
            max_rows_per_file: 50,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();

        assert_eq!(dataset.count_rows(None).await.unwrap(), 400);

        let projection =
            ProjectionRequest::from_columns(["_rowid", "_rowaddr", "i"], dataset.schema());
        let values = dataset
            .take(&[10, 50, 100], projection.clone())
            .await
            .unwrap();

        let expected_schema = Arc::new(ArrowSchema::new(vec![
            ROW_ID_FIELD.clone(),
            ROW_ADDR_FIELD.clone(),
            ArrowField::new("i", DataType::Int32, false),
        ]));

        assert_eq!(
            RecordBatch::try_new(
                expected_schema.clone(),
                vec![
                    Arc::new(UInt64Array::from_iter_values([10, 4294967296, 8589934592])),
                    Arc::new(UInt64Array::from_iter_values([10, 4294967296, 8589934592])),
                    Arc::new(Int32Array::from_iter_values([10, 50, 100])),
                ],
            )
            .unwrap(),
            values
        );
        let values2 = dataset
            .take_rows(&[10, 4294967296, 8589934592], projection.clone())
            .await
            .unwrap();
        assert_eq!(values, values2);

        let values3 = dataset
            .take(&[50, 100, 10], projection.clone())
            .await
            .unwrap();
        assert_eq!(
            RecordBatch::try_new(
                expected_schema,
                vec![
                    Arc::new(UInt64Array::from_iter_values([4294967296, 8589934592, 10])),
                    Arc::new(UInt64Array::from_iter_values([4294967296, 8589934592, 10])),
                    Arc::new(Int32Array::from_iter_values([50, 100, 10])),
                ],
            )
            .unwrap(),
            values3
        );
        let values4 = dataset
            .take_rows(&[4294967296, 8589934592, 10], projection)
            .await
            .unwrap();
        assert_eq!(values3, values4);
    }

    #[rstest]
    #[tokio::test]
    async fn test_take_rows_out_of_bound(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) {
        // a dataset with 1 fragment and 400 rows
        let test_ds = TestVectorDataset::new(data_storage_version, false)
            .await
            .unwrap();
        let ds = test_ds.dataset;

        // take the last row of first fragment
        // this triggers the contiguous branch
        let indices = &[(1 << 32) - 1];
        let fut = require_send(ds.take_rows(indices, ds.schema().clone()));
        let err = fut.await.unwrap_err();
        assert!(
            err.to_string().contains("Invalid read params"),
            "{}",
            err.to_string()
        );

        // this triggers the sorted branch, but not contiguous
        let indices = &[(1 << 32) - 3, (1 << 32) - 1];
        let err = ds
            .take_rows(indices, ds.schema().clone())
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("Invalid read params Indices(4294967293,4294967295)"),
            "{}",
            err.to_string()
        );

        // this triggers the catch all branch
        let indices = &[(1 << 32) - 1, (1 << 32) - 3];
        let err = ds
            .take_rows(indices, ds.schema().clone())
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("Invalid read params Indices(4294967293,4294967295)"),
            "{}",
            err.to_string()
        );

        // Repeated maximum offsets must reach bounds validation without overflowing.
        let err = ds
            .take_rows(&[u32::MAX as u64; 2], ds.schema().clone())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("Invalid read params"), "{err}");
        assert!(err.to_string().contains("4294967295"), "{err}");
    }

    #[rstest]
    #[case::contiguous(&[(2, 0)], "rowaddr start: ", "belongs to non-existent fragment: 2")]
    #[case::sorted(&[(0, 0), (2, 0)], "rowaddr ", "belongs to non-existent fragment: 2")]
    #[case::all_missing_sorted(&[(2, 0), (3, 0)], "rowaddr ", "belongs to non-existent fragment: 2")]
    #[case::all_missing_unsorted(
        &[(3, 0), (2, 0)],
        "Unknown fragment id 2 in fragment filter; not part of the current dataset version",
        "Unknown fragment id 2"
    )]
    #[case::all_missing_duplicates(
        &[(3, 0), (2, 0), (3, 0)],
        "Unknown fragment id 2 in fragment filter; not part of the current dataset version",
        "Unknown fragment id 2"
    )]
    #[case::partially_missing_unsorted(
        &[(2, 0), (1, 0)],
        "Unknown fragment id 2 in fragment filter; not part of the current dataset version",
        "Unknown fragment id 2"
    )]
    #[tokio::test]
    async fn test_take_rows_missing_fragments(
        #[case] addresses: &[(u32, u32)],
        #[case] expected_prefix: &str,
        #[case] expected_suffix: &str,
        #[values(false, true)] with_row_address: bool,
    ) {
        let data = test_batch(0..4);
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(data.clone())], data.schema()),
                "memory://",
                Some(WriteParams {
                    max_rows_per_file: 2,
                    enable_stable_row_ids: true,
                    data_storage_version: Some(LanceFileVersion::Stable),
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        assert_eq!(dataset.get_fragments().len(), 2);
        let projection = ProjectionRequest::from(dataset.schema().clone())
            .into_projection_plan(dataset.clone())
            .unwrap();
        let addresses = addresses
            .iter()
            .map(|(fragment_id, offset)| {
                u64::from(RowAddress::new_from_parts(*fragment_id, *offset))
            })
            .collect();
        let error = TakeBuilder::try_new_from_addresses(dataset, addresses, Arc::new(projection))
            .unwrap()
            .with_row_address(with_row_address)
            .execute()
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        let message = error.to_string();
        assert!(
            message.contains(expected_prefix) && message.contains(expected_suffix),
            "expected {expected_prefix:?} and {expected_suffix:?} in {message:?}"
        );
        if expected_prefix == "rowaddr " {
            assert!(
                !message.contains("rowaddr start:"),
                "sorted error unexpectedly contained contiguous prefix: {message:?}"
            );
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_take_rows(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) {
        let data = test_batch(0..400);
        let write_params = WriteParams {
            max_rows_per_file: 40,
            max_rows_per_group: 10,
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let mut dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();

        assert_eq!(dataset.count_rows(None).await.unwrap(), 400);
        let projection = Schema::try_from(data.schema().as_ref()).unwrap();
        let indices = &[
            5_u64 << 32,        // 200
            (4_u64 << 32) + 39, // 199
            39,                 // 39
            1_u64 << 32,        // 40
            (2_u64 << 32) + 20, // 100
        ];
        let values = dataset
            .take_rows(indices, projection.clone())
            .await
            .unwrap();
        assert_eq!(
            RecordBatch::try_new(
                data.schema(),
                vec![
                    Arc::new(Int32Array::from_iter_values([200, 199, 39, 40, 100])),
                    Arc::new(StringArray::from_iter_values(
                        [200, 199, 39, 40, 100].iter().map(|v| format!("str-{v}"))
                    )),
                ],
            )
            .unwrap(),
            values
        );

        // Delete some rows from a fragment
        dataset.delete("i in (199, 100)").await.unwrap();
        dataset.validate().await.unwrap();
        let values = dataset
            .take_rows(indices, projection.clone())
            .await
            .unwrap();
        assert_eq!(
            RecordBatch::try_new(
                data.schema(),
                vec![
                    Arc::new(Int32Array::from_iter_values([200, 39, 40])),
                    Arc::new(StringArray::from_iter_values(
                        [200, 39, 40].iter().map(|v| format!("str-{v}"))
                    )),
                ],
            )
            .unwrap(),
            values
        );

        // Take an empty selection.
        let values = dataset.take_rows(&[], projection).await.unwrap();
        assert_eq!(RecordBatch::new_empty(data.schema()), values);
    }

    #[tokio::test]
    async fn test_take_rows_with_io_parallelism() {
        let data = test_batch(0..400);
        let write_params = WriteParams {
            max_rows_per_file: 40,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let dataset = Arc::new(
            Dataset::write(batches, "memory://", Some(write_params))
                .await
                .unwrap(),
        );
        let projection = Schema::try_from(data.schema().as_ref()).unwrap();
        // Rows from four fragments, out of order.
        let indices = [5_u64 << 32, (4_u64 << 32) + 39, 39, (2_u64 << 32) + 20];

        // One request at a time across all fragments still returns every row.
        let expected = dataset
            .take_rows(&indices, projection.clone())
            .await
            .unwrap();
        let values = dataset
            .take_builder(&indices, projection.clone())
            .unwrap()
            .with_io_parallelism(1)
            .execute()
            .await
            .unwrap();
        assert_eq!(expected, values);

        // The public logical-offset API takes the same path and also handles an
        // empty selection without constructing a scheduler.
        let logical_indices = [399, 0, 199, 40];
        let expected = dataset
            .take(&logical_indices, projection.clone())
            .await
            .unwrap();
        let values = dataset
            .take_with_io_parallelism(&logical_indices, projection.clone(), 1)
            .await
            .unwrap();
        assert_eq!(expected, values);
        // Large caps (including u32::MAX) must work without over-allocating.
        let values = dataset
            .take_with_io_parallelism(&logical_indices, projection.clone(), u32::MAX)
            .await
            .unwrap();
        assert_eq!(expected, values);

        // Sorted multi-fragment selections take the ordered path.
        let sorted_logical_indices = [0, 40, 199, 399];
        let sorted_expected = dataset
            .take(&sorted_logical_indices, projection.clone())
            .await
            .unwrap();
        let sorted_values = dataset
            .take_with_io_parallelism(&sorted_logical_indices, projection.clone(), 1)
            .await
            .unwrap();
        assert_eq!(sorted_expected, sorted_values);

        let empty = dataset
            .take_with_io_parallelism(&[], projection.clone(), 1)
            .await
            .unwrap();
        assert_eq!(empty, dataset.take(&[], projection.clone()).await.unwrap());

        let error = dataset
            .take_with_io_parallelism(&indices, projection.clone(), 0)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("io_parallelism"), "{error}");

        let error = dataset
            .take_builder(&indices, projection.clone())
            .unwrap()
            .with_io_parallelism(0)
            .execute()
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("io_parallelism"), "{error}");

        let error = dataset
            .take_builder(&[], projection)
            .unwrap()
            .with_io_parallelism(0)
            .execute()
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("io_parallelism"), "{error}");
    }

    #[tokio::test]
    async fn test_take_rows_enforces_io_parallelism_across_fragments() {
        let data = test_batch(0..400);
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let mut dataset = Dataset::write(
            batches,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 40,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let active_reads = Arc::new(AtomicUsize::new(0));
        let peak_reads = Arc::new(AtomicUsize::new(0));

        // Increment immediately before the artificial delay and decrement after
        // it. The interval therefore exposes how many data-file GETs the take's
        // scheduler allowed to proceed concurrently.
        let mut completed_policy = ProxyBackendPolicy::new();
        let completed_active = active_reads.clone();
        completed_policy.set_before_policy(
            "complete_take_data_read",
            Arc::new(move |method, path| {
                if method == "get_opts" && path.as_ref().contains("data/") {
                    completed_active.fetch_sub(1, Ordering::SeqCst);
                }
                Ok(())
            }),
        );
        let completed_policy = Arc::new(Mutex::new(completed_policy));
        let mut started_policy = ProxyBackendPolicy::new();
        let started_active = active_reads.clone();
        let started_peak = peak_reads.clone();
        started_policy.set_before_policy(
            "start_take_data_read",
            Arc::new(move |method, path| {
                if method == "get_opts" && path.as_ref().contains("data/") {
                    let active = started_active.fetch_add(1, Ordering::SeqCst) + 1;
                    started_peak.fetch_max(active, Ordering::SeqCst);
                }
                Ok(())
            }),
        );
        let started_policy = Arc::new(Mutex::new(started_policy));
        Arc::make_mut(&mut dataset.table_state.storage).apply_wrapper(&TestBackendWrapper::new(
            |inner| {
                let completed = Arc::new(ProxyBackend::new(inner, completed_policy.clone()));
                let delayed = DelayedBackend::new(
                    completed,
                    DelayConfig {
                        wait_get_per_call: Duration::from_millis(10),
                        ..Default::default()
                    },
                );
                Arc::new(ProxyBackend::new(Arc::new(delayed), started_policy.clone()))
            },
        ));

        let projection = Schema::try_from(data.schema().as_ref()).unwrap();
        // Logical offsets touch all ten fragments in reverse order.
        let indices = (0_u64..10)
            .rev()
            .map(|fragment| fragment * 40)
            .collect::<Vec<_>>();
        let fragment_fanout = dataset
            .table_state
            .storage
            .io_parallelism()
            .min(indices.len());
        let uncapped = dataset.take(&indices, projection.clone()).await.unwrap();
        let uncapped_peak = peak_reads.load(Ordering::SeqCst);
        assert_eq!(active_reads.load(Ordering::SeqCst), 0);
        if fragment_fanout > 2 {
            assert!(
                uncapped_peak > 2,
                "uncapped take must exceed the tested cap, observed {uncapped_peak}"
            );
        } else {
            assert_eq!(uncapped_peak, fragment_fanout);
        }

        peak_reads.store(0, Ordering::SeqCst);
        let capped = dataset
            .take_with_io_parallelism(&indices, projection.clone(), 2)
            .await
            .unwrap();

        assert_eq!(capped, uncapped);
        assert_eq!(active_reads.load(Ordering::SeqCst), 0);
        assert_eq!(peak_reads.load(Ordering::SeqCst), fragment_fanout.min(2));

        // Sorted multi-fragment takes must enforce the same cap.
        let sorted_indices = (0_u64..10)
            .map(|fragment| fragment * 40)
            .collect::<Vec<_>>();
        let sorted_uncapped = dataset
            .take(&sorted_indices, projection.clone())
            .await
            .unwrap();
        peak_reads.store(0, Ordering::SeqCst);
        let sorted_capped = dataset
            .take_with_io_parallelism(&sorted_indices, projection, 2)
            .await
            .unwrap();

        assert_eq!(sorted_capped, sorted_uncapped);
        assert_eq!(active_reads.load(Ordering::SeqCst), 0);
        assert_eq!(peak_reads.load(Ordering::SeqCst), fragment_fanout.min(2));
    }

    #[tokio::test]
    async fn test_take_rows_enforces_io_parallelism_across_data_files_in_fragment() {
        let data = test_batch(0..40);
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let mut dataset = Dataset::write(
            batches,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 40,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // Add three extra column files to the same fragment so a single-fragment
        // take opens and reads four data files concurrently.
        for col_name in ["c1", "c2", "c3"] {
            let extra_schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("i", DataType::Int32, false),
                ArrowField::new(col_name, DataType::Int32, false),
            ]));
            let extra_batch = RecordBatch::try_new(
                extra_schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(0..40)),
                    Arc::new(Int32Array::from_iter_values(100..140)),
                ],
            )
            .unwrap();
            dataset
                .merge(
                    RecordBatchIterator::new([Ok(extra_batch)], extra_schema),
                    "i",
                    "i",
                )
                .await
                .unwrap();
        }
        assert_eq!(dataset.get_fragments().len(), 1);
        assert_eq!(dataset.get_fragments()[0].metadata().files.len(), 4);

        let active_reads = Arc::new(AtomicUsize::new(0));
        let peak_reads = Arc::new(AtomicUsize::new(0));

        let mut completed_policy = ProxyBackendPolicy::new();
        let completed_active = active_reads.clone();
        completed_policy.set_before_policy(
            "complete_single_frag_data_read",
            Arc::new(move |method, path| {
                if method == "get_opts" && path.as_ref().contains("data/") {
                    completed_active.fetch_sub(1, Ordering::SeqCst);
                }
                Ok(())
            }),
        );
        let completed_policy = Arc::new(Mutex::new(completed_policy));
        let mut started_policy = ProxyBackendPolicy::new();
        let started_active = active_reads.clone();
        let started_peak = peak_reads.clone();
        started_policy.set_before_policy(
            "start_single_frag_data_read",
            Arc::new(move |method, path| {
                if method == "get_opts" && path.as_ref().contains("data/") {
                    let active = started_active.fetch_add(1, Ordering::SeqCst) + 1;
                    started_peak.fetch_max(active, Ordering::SeqCst);
                }
                Ok(())
            }),
        );
        let started_policy = Arc::new(Mutex::new(started_policy));
        Arc::make_mut(&mut dataset.table_state.storage).apply_wrapper(&TestBackendWrapper::new(
            |inner| {
                let completed = Arc::new(ProxyBackend::new(inner, completed_policy.clone()));
                let delayed = DelayedBackend::new(
                    completed,
                    DelayConfig {
                        wait_get_per_call: Duration::from_millis(20),
                        ..Default::default()
                    },
                );
                Arc::new(ProxyBackend::new(Arc::new(delayed), started_policy.clone()))
            },
        ));

        let projection = dataset.schema().clone();
        let indices = [20_u64, 0];
        let uncapped = dataset.take(&indices, projection.clone()).await.unwrap();
        let uncapped_peak = peak_reads.load(Ordering::SeqCst);
        assert_eq!(active_reads.load(Ordering::SeqCst), 0);
        assert!(
            uncapped_peak > 2,
            "uncapped multi-file single-fragment take must exceed cap 2, observed {uncapped_peak}"
        );

        peak_reads.store(0, Ordering::SeqCst);
        let capped_two = dataset
            .take_with_io_parallelism(&indices, projection.clone(), 2)
            .await
            .unwrap();
        assert_eq!(capped_two, uncapped);
        assert_eq!(active_reads.load(Ordering::SeqCst), 0);
        assert_eq!(peak_reads.load(Ordering::SeqCst), 2);

        peak_reads.store(0, Ordering::SeqCst);
        let capped_one = dataset
            .take_with_io_parallelism(&indices, projection, 1)
            .await
            .unwrap();
        assert_eq!(capped_one, uncapped);
        assert_eq!(active_reads.load(Ordering::SeqCst), 0);
        assert_eq!(peak_reads.load(Ordering::SeqCst), 1);
    }

    #[rstest]
    #[tokio::test]
    async fn take_scan_dataset(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) {
        use arrow::datatypes::Int32Type;

        let data = test_batch(1..5);
        let write_params = WriteParams {
            max_rows_per_group: 2,
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();

        let projection = Arc::new(dataset.schema().project(&["i"]).unwrap());
        let ranges = [0_u64..3, 1..4, 0..1];
        let range_stream = futures::stream::iter(ranges).map(Ok).boxed();
        let results = dataset
            .take_scan(range_stream, projection.clone(), 10)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let expected_schema = projection.as_ref().into();
        for batch in &results {
            assert_eq!(batch.schema().as_ref(), &expected_schema);
        }
        assert_eq!(results.len(), 3);
        assert_eq!(
            results[0].column(0).as_primitive::<Int32Type>().values(),
            &[1, 2, 3],
        );
        assert_eq!(
            results[1].column(0).as_primitive::<Int32Type>().values(),
            &[2, 3, 4],
        );
        assert_eq!(
            results[2].column(0).as_primitive::<Int32Type>().values(),
            &[1],
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_take_scan_readahead(
        #[values(0, 1)] batch_readahead: usize,
        #[values(false, true)] empty_input: bool,
    ) {
        let data = test_batch(0..4);
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data.clone())], data.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        let ranges = if empty_input { vec![] } else { vec![Ok(0..3)] };
        let mut stream = dataset.take_scan(
            futures::stream::iter(ranges).boxed(),
            Arc::new(dataset.schema().clone()),
            batch_readahead,
        );
        assert_eq!(
            stream.schema().as_ref(),
            &ArrowSchema::from(dataset.schema())
        );

        if batch_readahead == 0 {
            let error = tokio::time::timeout(std::time::Duration::from_millis(100), stream.next())
                .await
                .expect("zero readahead must not hang")
                .unwrap()
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("batch_readahead must be greater than 0, got 0"),
                "{error}"
            );
        } else if !empty_input {
            assert_eq!(stream.next().await.unwrap().unwrap().num_rows(), 3);
        }
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(100), stream.next())
                .await
                .expect("take stream must terminate")
                .is_none()
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_take_rows_with_row_ids(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) {
        let data = test_batch(0..8);
        let write_params = WriteParams {
            max_rows_per_group: 2,
            data_storage_version: Some(data_storage_version),
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let mut dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();

        dataset.delete("i in (1, 2, 3, 7)").await.unwrap();

        let indices = &[0, 4, 6, 5];
        let result = dataset
            .take_rows(indices, dataset.schema().clone())
            .await
            .unwrap();
        assert_eq!(
            RecordBatch::try_new(
                data.schema(),
                vec![
                    Arc::new(Int32Array::from_iter_values(
                        indices.iter().map(|x| *x as i32)
                    )),
                    Arc::new(StringArray::from_iter_values(
                        indices.iter().map(|v| format!("str-{v}"))
                    )),
                ],
            )
            .unwrap(),
            result
        );
    }

    /// An update keeps the old copy of a row under a deletion vector and writes
    /// its id again in a new fragment. Ignoring deletions must still resolve
    /// the id to the live copy, which takes that fragment's deletion vector.
    #[rstest]
    #[case::before_compaction(false)]
    #[case::after_compaction(true)]
    #[tokio::test]
    async fn test_take_rows_ignore_deletions_after_update(#[case] compacted: bool) {
        let data = test_batch(0..8);
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();
        let mut dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("i = 1")
            .unwrap()
            .set("s", "'updated'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        if compacted {
            compact_files(&mut dataset, CompactionOptions::default(), None)
                .await
                .unwrap();
        }
        let dataset = Arc::new(dataset);

        for ignore_deletions in [false, true] {
            let point = dataset
                .take_builder(&[1], dataset.schema().clone())
                .unwrap()
                .with_ignore_deletions(ignore_deletions)
                .execute()
                .await
                .unwrap();
            assert_eq!(point["s"].as_string::<i32>().value(0), "updated");
        }

        let checked = dataset
            .take_rows(&[1, 2], dataset.schema().clone())
            .await
            .unwrap();
        assert_eq!(checked["s"].as_string::<i32>().value(0), "updated");
        let ignored = dataset
            .take_builder(&[1, 2], dataset.schema().clone())
            .unwrap()
            .with_ignore_deletions(true)
            .execute()
            .await
            .unwrap();
        assert_eq!(ignored, checked);
    }

    /// Ignoring deletions resolves and reads the rows without touching a
    /// deletion file, and hands back the deleted rows with their stored values.
    #[tokio::test]
    async fn test_take_rows_ignore_deletions() {
        let data = test_batch(0..8);
        let write_params = WriteParams {
            max_rows_per_group: 2,
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let mut dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();
        dataset.delete("i in (1, 7)").await.unwrap();
        let dataset = Arc::new(dataset);

        let reads_deletion_file = |dataset: &Dataset| {
            dataset
                .table_state
                .storage
                .io_stats_incremental()
                .requests
                .iter()
                .any(|request| request.path.as_ref().contains("_deletions"))
        };
        dataset.table_state.storage.io_stats_incremental();

        let ignored = dataset
            .take_builder(&[0, 1, 7, 4], dataset.schema().clone())
            .unwrap()
            .with_ignore_deletions(true)
            .execute()
            .await
            .unwrap();
        assert_eq!(
            ignored["i"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .values()
                .as_ref(),
            &[0, 1, 7, 4],
            "deleted rows 1 and 7 come back with their stored values"
        );
        assert!(
            !reads_deletion_file(&dataset),
            "ignoring deletions must not read a deletion file"
        );

        let checked = dataset
            .take_rows(&[0, 1, 7, 4], dataset.schema().clone())
            .await
            .unwrap();
        assert_eq!(
            checked["i"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .values()
                .as_ref(),
            &[0, 4]
        );
        assert!(reads_deletion_file(&dataset));
    }

    /// Six rows `i = 0..6` in two fragments of three, with `i = 1` deleted.
    /// The session caches nothing, so every take reads its inputs from storage.
    async fn deleted_row_dataset(enable_stable_row_ids: bool) -> Arc<Dataset> {
        let data = test_batch(0..6);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data.clone())], data.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 3,
                enable_stable_row_ids,
                session: Some(Arc::new(Session::new(0, 0, Default::default()))),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.delete("i = 1").await.unwrap();
        Arc::new(dataset)
    }

    /// The row ID of row `i` in [`deleted_row_dataset`].
    fn deleted_row_dataset_id(enable_stable_row_ids: bool, i: u64) -> u64 {
        if enable_stable_row_ids {
            i
        } else {
            RowAddress::new_from_parts((i / 3) as u32, (i % 3) as u32).into()
        }
    }

    fn i_values(batch: &RecordBatch) -> Vec<i32> {
        batch["i"]
            .as_primitive::<arrow_array::types::Int32Type>()
            .values()
            .to_vec()
    }

    /// Each kind of ID that names no live row, in both row-ID modes. The
    /// default policy keeps its per-mode result, with and without ignored
    /// deletions. The strict policy fails instead of omitting rows.
    #[rstest]
    #[case::deleted(1, false)]
    #[case::unknown_offset((1 << 32) + 3, true)]
    #[case::unknown_fragment(2 << 32, true)]
    #[case::high_id(1 << 63, true)]
    #[tokio::test]
    async fn test_take_rows_missing_row_policy(
        #[case] missing_id: u64,
        #[case] unknown: bool,
        #[values(false, true)] enable_stable_row_ids: bool,
        #[values(false, true)] ignore_deletions: bool,
    ) {
        let dataset = deleted_row_dataset(enable_stable_row_ids).await;
        let id = |i| deleted_row_dataset_id(enable_stable_row_ids, i);
        let ids = [id(0), missing_id, id(5), missing_id];
        let take = || {
            dataset
                .take_builder(&ids, dataset.schema().clone())
                .unwrap()
                .with_ignore_deletions(ignore_deletions)
        };

        let default = take().execute().await;
        if unknown && !enable_stable_row_ids {
            assert!(
                matches!(default, Err(Error::InvalidInput { .. })),
                "{default:?}"
            );
        } else {
            let expected = if ignore_deletions && !unknown {
                vec![0, 1, 5, 1]
            } else {
                vec![0, 5]
            };
            assert_eq!(i_values(default.as_ref().unwrap()), expected);
        }

        let strict = take()
            .with_missing_row_policy(MissingRowPolicy::Error)
            .execute()
            .await
            .unwrap_err();
        assert!(matches!(strict, Error::InvalidInput { .. }), "{strict}");
        let expected = if ignore_deletions {
            "cannot be combined with ignore_deletions".to_string()
        } else if enable_stable_row_ids {
            format!(
                "2 of 4 requested row IDs are deleted or unknown; first missing: [{missing_id}, {missing_id}]"
            )
        } else if unknown {
            default.unwrap_err().to_string()
        } else {
            "take returned 2 of 4 requested rows; the others are deleted".to_string()
        };
        assert!(strict.to_string().contains(&expected), "{strict}");

        if !unknown && !enable_stable_row_ids && !ignore_deletions {
            // An output with one row per address keeps the default's error.
            let take_with_address = |policy| {
                take()
                    .with_row_address(true)
                    .with_missing_row_policy(policy)
                    .execute()
            };
            let default = take_with_address(MissingRowPolicy::Ignore)
                .await
                .unwrap_err();
            let strict = take_with_address(MissingRowPolicy::Error)
                .await
                .unwrap_err();
            assert!(matches!(strict, Error::NotSupported { .. }), "{strict}");
            assert_eq!(strict.to_string(), default.to_string());
        }
    }

    /// For live rows across fragments, the strict policy returns what the
    /// default returns, in request order with duplicates, from the same reads.
    #[rstest]
    #[tokio::test]
    async fn test_take_rows_strict_matches_default(
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let dataset = deleted_row_dataset(enable_stable_row_ids).await;
        let rows = [5, 0, 2, 5, 3];
        let ids = rows.map(|i| deleted_row_dataset_id(enable_stable_row_ids, i));
        let store = &dataset.table_state.storage;
        let take = async |policy| {
            store.io_stats_incremental();
            let batch = dataset
                .take_builder(&ids, dataset.schema().clone())
                .unwrap()
                .with_missing_row_policy(policy)
                .execute()
                .await
                .unwrap();
            let mut reads = store
                .io_stats_incremental()
                .requests
                .iter()
                .map(|request| format!("{request:?}"))
                .collect::<Vec<_>>();
            reads.sort();
            (batch, reads)
        };
        let (default, default_reads) = take(MissingRowPolicy::Ignore).await;
        let (strict, strict_reads) = take(MissingRowPolicy::Error).await;
        assert_eq!(i_values(&default), [5, 0, 2, 5, 3]);
        assert_eq!(strict, default);
        assert_eq!(strict_reads, default_reads);
    }

    #[rstest]
    #[tokio::test]
    async fn test_take_by_addresses_builder(#[values(false, true)] enable_stable_row_ids: bool) {
        let dataset = deleted_row_dataset(enable_stable_row_ids).await;
        let addrs: Vec<u64> = [5u64, 0, 2, 5, 3]
            .into_iter()
            .map(|i| u64::from(RowAddress::new_from_parts((i / 3) as u32, (i % 3) as u32)))
            .collect();

        // Schema projection preserves request order and duplicates.
        let batch = dataset
            .take_by_addresses_builder(&addrs, dataset.schema().clone())
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(i_values(&batch), [5, 0, 2, 5, 3]);

        // SQL expression projection also works via take_by_addresses_builder.
        let expr_batch = dataset
            .take_by_addresses_builder(&addrs, ProjectionRequest::from_sql([("doubled", "i * 2")]))
            .unwrap()
            .with_missing_row_policy(MissingRowPolicy::Error)
            .execute()
            .await
            .unwrap();
        let doubled = expr_batch
            .column_by_name("doubled")
            .unwrap()
            .as_primitive::<arrow_array::types::Int32Type>()
            .values()
            .to_vec();
        assert_eq!(doubled, [10, 0, 4, 10, 6]);

        // Empty selection returns an empty batch with the projected schema.
        let empty = dataset
            .take_by_addresses_builder(&[], dataset.schema().clone())
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(empty.num_rows(), 0);
        assert_eq!(empty.schema().fields().len(), batch.schema().fields().len());

        // Deleted physical address (fragment 0, offset 1 -> i = 1) is omitted under Ignore
        // and rejected under Error.
        let deleted_addr = u64::from(RowAddress::new_from_parts(0, 1));
        let with_deleted = [addrs[1], deleted_addr, addrs[2]];
        let ignored = dataset
            .take_by_addresses_builder(&with_deleted, dataset.schema().clone())
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(i_values(&ignored), [0, 2]);

        let strict_err = dataset
            .take_by_addresses_builder(&with_deleted, dataset.schema().clone())
            .unwrap()
            .with_missing_row_policy(MissingRowPolicy::Error)
            .execute()
            .await
            .unwrap_err();
        assert!(
            matches!(strict_err, Error::InvalidInput { .. }),
            "{strict_err}"
        );
    }
}
