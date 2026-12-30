// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    io::{self, BufReader, BufWriter, Read, Write},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use arrow::ipc::{reader::StreamReader, writer::StreamWriter};
use arrow_array::RecordBatch;
use arrow_schema::{ArrowError, Schema, SchemaRef};
use datafusion::{
    catalog::{TableProvider, streaming::StreamingTable},
    execution::{
        SendableRecordBatchStream, SpillFile, TaskContext, disk_manager::DiskManager,
        memory_pool::MemoryReservation, runtime_env::RuntimeEnv,
    },
    physical_plan::{
        SpillManager,
        metrics::{ExecutionPlanMetricsSet, SpillMetrics},
        stream::RecordBatchStreamAdapter,
        streaming::PartitionStream,
    },
};
use datafusion_common::DataFusionError;
use futures::StreamExt;
use lance_arrow::memory::{MemoryAccumulator, RetainedBatchMemory};
use lance_core::error::LanceOptionExt;
use tracing::Instrument;

/// Traffic from a single Arrow replay spill, excluding in-memory batch replay.
///
/// Bytes include IPC headers, body, and footer. Reads count each consumption,
/// including buffered read-ahead. Physical file/quota lifetime remains managed
/// by the job's DataFusion disk manager and is not counted again here.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReplaySpillUsage {
    /// Files opened for writing; zero when the source remained in memory.
    pub spill_count: u64,
    /// Bytes accepted by successful underlying write calls.
    pub bytes_written: u64,
    /// Bytes returned by underlying file reads, including repeated replay.
    pub bytes_read: u64,
    /// Cumulative underlying write time, excluding blocking-pool queue wait.
    pub write_duration: Duration,
    /// Cumulative underlying read time, excluding blocking-pool queue wait.
    pub read_duration: Duration,
}

/// Explicit replay traffic scope, independent of any session-wide disk manager.
#[derive(Debug, Default)]
pub struct ReplaySpillMetrics {
    spill_count: AtomicU64,
    bytes_written: AtomicU64,
    bytes_read: AtomicU64,
    write_time_ns: AtomicU64,
    read_time_ns: AtomicU64,
}

impl ReplaySpillMetrics {
    /// Snapshot observed traffic. Fields can advance concurrently and are not atomic as a group.
    pub fn snapshot(&self) -> ReplaySpillUsage {
        ReplaySpillUsage {
            spill_count: self.spill_count.load(Ordering::Relaxed),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            write_duration: Duration::from_nanos(self.write_time_ns.load(Ordering::Relaxed)),
            read_duration: Duration::from_nanos(self.read_time_ns.load(Ordering::Relaxed)),
        }
    }
}

struct ReplayWriter {
    inner: Box<dyn Write + Send>,
    metrics: Arc<ReplaySpillMetrics>,
    // A blocking write can outlive the cancelled drain and its provider.
    // Keep the managed file and its quota charge alive until the writer drops.
    _spill_file: Option<Arc<dyn SpillFile>>,
}

impl Write for ReplayWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let start = Instant::now();
        let result = self.inner.write(bytes);
        self.metrics
            .write_time_ns
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if let Ok(count) = result {
            self.metrics
                .bytes_written
                .fetch_add(count as u64, Ordering::Relaxed);
        }
        result
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct ReplayReader {
    inner: std::fs::File,
    metrics: Arc<ReplaySpillMetrics>,
    // Keep the disk charge while a cancelled stream still has a read in flight.
    _spill_file: Option<Arc<dyn SpillFile>>,
}

impl Read for ReplayReader {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let start = Instant::now();
        let result = self.inner.read(bytes);
        self.metrics
            .read_time_ns
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if let Ok(count) = result {
            self.metrics
                .bytes_read
                .fetch_add(count as u64, Ordering::Relaxed);
        }
        result
    }
}

/// Start a spill of Arrow data to a file that can be read later multiple times.
///
/// Up to `memory_limit` bytes of data can be buffered in memory before a spill
/// is created. If the memory limit is never reached before [`SpillSender::finish()`]
/// is called, then the data will simply be kept in memory and no spill will be
/// created.
///
/// `path` is the path to the file that may be created. It should not already
/// exist. It is the responsibility of the caller to delete the file after it is
/// no longer needed.
///
/// The [`SpillSender`] allows you to write batches to the spill.
///
/// The [`SpillReceiver`] can open a [`SendableRecordBatchStream`] that reads
/// batches from the spill. This can be opened before, during, or after batches
/// have been written to the spill.
///
/// Once [`SpillSender`] is dropped, the temporary file is deleted. This will
/// cause the [`SpillReceiver`] to return an error if it is still open.
pub fn create_replay_spill(
    path: std::path::PathBuf,
    schema: Arc<Schema>,
    memory_limit: usize,
) -> (SpillSender, SpillReceiver) {
    let metrics = Arc::new(ReplaySpillMetrics::default());
    let initial_status = WriteStatus::default();
    let (status_sender, status_receiver) = tokio::sync::watch::channel(initial_status);
    let sender = SpillSender {
        memory_limit,
        managed_spill: None,
        path: path.clone(),
        schema: schema.clone(),
        state: SpillState::default(),
        status_sender,
        metrics: metrics.clone(),
    };

    let receiver = SpillReceiver {
        managed_spill: None,
        status_receiver,
        path,
        schema,
        metrics,
    };

    (sender, receiver)
}

enum MaterializedStreamStorage {
    Memory(Arc<[RecordBatch]>),
    Spill {
        manager: SpillManager,
        file: Arc<dyn SpillFile>,
    },
}

/// A fully materialized stream that can be replayed sequentially.
///
/// The materialized batches remain in memory when they fit within the configured limit. Larger
/// inputs are stored in a DataFusion-managed spill file, so temporary-disk accounting and cleanup
/// follow the runtime's resource limits.
pub struct MaterializedStream {
    schema: SchemaRef,
    storage: MaterializedStreamStorage,
}

impl MaterializedStream {
    /// Opens a new stream over the materialized batches.
    ///
    /// Multiple streams may be opened, but callers should consume them sequentially to avoid
    /// multiplying decoded-batch memory and disk IO.
    pub fn read(&self) -> Result<SendableRecordBatchStream, DataFusionError> {
        match &self.storage {
            MaterializedStreamStorage::Memory(batches) => {
                let batches = batches.to_vec();
                Ok(Box::pin(RecordBatchStreamAdapter::new(
                    self.schema.clone(),
                    futures::stream::iter(batches.into_iter().map(Ok)),
                )))
            }
            MaterializedStreamStorage::Spill { manager, file } => {
                manager.read_spill_as_stream_unbuffered(file.clone(), None)
            }
        }
    }
}

/// Fully materializes a stream into replayable memory or managed spill storage.
///
/// When the distinct buffer bytes reported by [`MemoryAccumulator`] exceed `memory_limit`,
/// the entire input goes to a DataFusion-managed spill file. The returned metrics cover
/// the materialization write and exclude subsequent reads.
///
/// # Examples
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_array::RecordBatch;
/// # use arrow_schema::Schema;
/// # use datafusion::execution::{SendableRecordBatchStream, runtime_env::RuntimeEnvBuilder};
/// # use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
/// # use datafusion_common::DataFusionError;
/// # use lance_datafusion::spill::materialize_replayable_stream;
/// # async fn example() -> Result<(), DataFusionError> {
/// let schema = Arc::new(Schema::empty());
/// let source: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
///     schema,
///     futures::stream::empty::<Result<RecordBatch, DataFusionError>>(),
/// ));
/// let runtime = RuntimeEnvBuilder::new().build_arc()?;
/// let (materialized, _metrics) =
///     materialize_replayable_stream(source, runtime, 1024, "example").await?;
///
/// let first_read = materialized.read()?;
/// drop(first_read);
/// let second_read = materialized.read()?;
/// drop(second_read);
/// # Ok(())
/// # }
/// ```
pub async fn materialize_replayable_stream(
    source: SendableRecordBatchStream,
    runtime: Arc<RuntimeEnv>,
    memory_limit: usize,
    request_description: &str,
) -> Result<(MaterializedStream, ExecutionPlanMetricsSet), DataFusionError> {
    materialize_batches(source, runtime, memory_limit, request_description, None).await
}

/// Spills when the buffered data exceeds the stage limit or the pool declines a reservation.
async fn materialize_batches(
    mut source: SendableRecordBatchStream,
    runtime: Arc<RuntimeEnv>,
    memory_limit: usize,
    request_description: &str,
    reservation: Option<&MemoryReservation>,
) -> Result<(MaterializedStream, ExecutionPlanMetricsSet), DataFusionError> {
    let schema = source.schema();
    let metrics = ExecutionPlanMetricsSet::new();
    let spill_metrics = SpillMetrics::new(&metrics, 0);
    let spill_manager = SpillManager::new(runtime, spill_metrics, schema.clone())
        .with_batch_read_buffer_capacity(1);
    let mut buffered_batches = Vec::new();
    let mut buffered_memory = RetainedBatchMemory::default();
    let mut spill_file = spill_manager.create_in_progress_file(request_description)?;
    let mut is_spilled = false;

    while let Some(batch) = source.next().await {
        let batch = batch?;
        if is_spilled {
            spill_file.append_batch(&batch)?;
            continue;
        }

        buffered_memory.record_batch(&batch);
        buffered_batches.push(batch);
        // Preserve the buffer-only limit for callers without a reservation.
        let buffered_bytes = match reservation {
            Some(_) => buffered_memory.total(),
            None => buffered_memory.buffer_bytes(),
        };
        if buffered_bytes > memory_limit
            || reservation.is_some_and(|r| r.try_resize(buffered_bytes).is_err())
        {
            for buffered_batch in buffered_batches.drain(..) {
                spill_file.append_batch(&buffered_batch)?;
            }
            if let Some(reservation) = reservation {
                reservation.free();
            }
            is_spilled = true;
        }
    }

    let storage = if is_spilled {
        match spill_file.finish()? {
            Some(file) => MaterializedStreamStorage::Spill {
                manager: spill_manager,
                file,
            },
            None => MaterializedStreamStorage::Memory(Arc::new([])),
        }
    } else {
        MaterializedStreamStorage::Memory(buffered_batches.into())
    };
    Ok((MaterializedStream { schema, storage }, metrics))
}

/// Fully materializes a stream before replaying it.
///
/// Unlike [`spilling_table_provider_with_job_disk_manager`], this function does not allow replay
/// to begin while the source is still running. It is intended as a pipeline barrier between
/// operators whose non-spillable reservations cannot safely coexist in one memory pool.
/// Inputs exceeding `memory_limit` bytes of distinct Arrow buffers use a managed spill file.
pub async fn materialize_stream(
    source: SendableRecordBatchStream,
    runtime: Arc<RuntimeEnv>,
    memory_limit: usize,
    request_description: &str,
) -> Result<(SendableRecordBatchStream, ExecutionPlanMetricsSet), DataFusionError> {
    let (materialized, metrics) =
        materialize_replayable_stream(source, runtime, memory_limit, request_description).await?;
    let stream = materialized.read()?;
    Ok((stream, metrics))
}

/// Fully materializes a stream like [`materialize_stream`], reserving the batches kept in memory.
///
/// Use a dedicated reservation. Lance resizes it to include distinct buffers and estimated
/// batch and array overhead, then spills the whole stream if the estimate exceeds
/// `memory_limit` or the pool refuses. In-memory replay releases charges as described
/// in [`reserved_batch_stream`].
///
/// # Examples
///
/// ```
/// # use std::sync::Arc;
/// # use datafusion::execution::{SendableRecordBatchStream, runtime_env::RuntimeEnv};
/// # use datafusion::execution::memory_pool::MemoryConsumer;
/// # use datafusion_common::DataFusionError;
/// # use lance_datafusion::spill::materialize_stream_with_reservation;
/// # async fn example(
/// #     source: SendableRecordBatchStream,
/// #     runtime: Arc<RuntimeEnv>,
/// # ) -> Result<(), DataFusionError> {
/// let reservation = MemoryConsumer::new("example").register(&runtime.memory_pool);
/// let (stream, _metrics) =
///     materialize_stream_with_reservation(source, runtime, 1024, "example", reservation).await?;
/// # drop(stream);
/// # Ok(())
/// # }
/// ```
pub async fn materialize_stream_with_reservation(
    source: SendableRecordBatchStream,
    runtime: Arc<RuntimeEnv>,
    memory_limit: usize,
    request_description: &str,
    reservation: MemoryReservation,
) -> Result<(SendableRecordBatchStream, ExecutionPlanMetricsSet), DataFusionError> {
    let (materialized, metrics) = materialize_batches(
        source,
        runtime,
        memory_limit,
        request_description,
        Some(&reservation),
    )
    .await?;
    let stream = match &materialized.storage {
        MaterializedStreamStorage::Memory(batches) => {
            reserved_batch_stream(materialized.schema.clone(), batches.to_vec(), reservation)
        }
        MaterializedStreamStorage::Spill { .. } => materialized.read()?,
    };
    Ok((stream, metrics))
}

/// Streams in-memory `batches`, reducing `reservation` as the consumer finishes with them.
///
/// After yielding a batch, the next poll reduces the reservation to at most the estimated
/// size of the remaining batches, including shared buffers. A partial reservation never
/// grows. Dropping the stream releases the rest. A consumer that keeps a batch across polls
/// must reserve it separately.
///
/// # Examples
///
/// ```
/// # use arrow_array::RecordBatch;
/// # use datafusion::execution::memory_pool::MemoryReservation;
/// # use lance_datafusion::spill::reserved_batch_stream;
/// # fn example(batch: RecordBatch, reservation: MemoryReservation) {
/// let stream = reserved_batch_stream(batch.schema(), vec![batch], reservation);
/// # drop(stream);
/// # }
/// ```
pub fn reserved_batch_stream(
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    reservation: MemoryReservation,
) -> SendableRecordBatchStream {
    let mut bytes_after = RetainedBatchMemory::after_each_drop(&batches).into_iter();
    let mut batches = batches.into_iter();
    let mut bytes_after_yielded = None;
    let batches = std::iter::from_fn(move || {
        if let Some(bytes) = bytes_after_yielded.take() {
            reservation.resize(reservation.size().min(bytes));
        }
        bytes_after_yielded = bytes_after.next();
        batches.next().map(Ok)
    });
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        futures::stream::iter(batches),
    ))
}

/// Wrap a one-shot stream in a replayable provider using a job-local disk manager.
///
/// Up to `memory_limit` bytes are buffered before spilling, and scans can start
/// replaying batches while the source is still draining. Every spill file is
/// charged to `disk_manager`.
/// Sharing that manager with DataFusion execution enforces one aggregate quota
/// across replay and operator spill files. Dropping the provider aborts an
/// unfinished background drain of the source.
///
/// The disk manager must provide local file paths for replay readers. A spill
/// error is returned to the readers without switching to another directory.
///
/// # Examples
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_array::{Int32Array, RecordBatch};
/// # use arrow_schema::{DataType, Field, Schema};
/// # use datafusion::execution::SendableRecordBatchStream;
/// # use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
/// # use futures::TryStreamExt;
/// # use lance_datafusion::exec::provider_to_stream;
/// # use datafusion::execution::disk_manager::DiskManager;
/// # use lance_datafusion::spill::spilling_table_provider_with_job_disk_manager;
/// # #[tokio::main]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
/// let batch = RecordBatch::try_new(
///     schema.clone(),
///     vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
/// )?;
/// let source: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
///     schema,
///     futures::stream::iter(vec![Ok(batch)]),
/// ));
/// let disk_manager = Arc::new(
///     DiskManager::builder()
///         .with_max_temp_directory_size(1024 * 1024)
///         .build()?,
/// );
/// let provider =
///     spilling_table_provider_with_job_disk_manager(source, 0, disk_manager).await?;
/// let replayed: Vec<RecordBatch> = provider_to_stream(provider).await?.try_collect().await?;
/// assert_eq!(replayed.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
/// # Ok(())
/// # }
/// ```
pub async fn spilling_table_provider_with_job_disk_manager(
    source: SendableRecordBatchStream,
    memory_limit: usize,
    disk_manager: Arc<DiskManager>,
) -> Result<Arc<dyn TableProvider>, DataFusionError> {
    spilling_table_provider_with_metrics(
        source,
        memory_limit,
        disk_manager,
        Arc::new(ReplaySpillMetrics::default()),
    )
    .await
}

/// Build a replay provider with explicit operation-owned traffic accounting.
///
/// Shares the quota and lifecycle semantics of
/// [`spilling_table_provider_with_job_disk_manager`]. Retain `metrics` to observe
/// repeated scans and I/O completing after cancellation. Use a fresh handle per
/// operation; no process-global snapshot subtraction is involved.
pub async fn spilling_table_provider_with_metrics(
    mut source: SendableRecordBatchStream,
    memory_limit: usize,
    disk_manager: Arc<DiskManager>,
    metrics: Arc<ReplaySpillMetrics>,
) -> Result<Arc<dyn TableProvider>, DataFusionError> {
    let schema = source.schema();
    let spill_file = disk_manager.create_tmp_file("writing replay spill")?;
    let spill_path = spill_file
        .path()
        .ok_or_else(|| {
            DataFusionError::NotImplemented(
                "replay spills require a DiskManager with local file paths".to_string(),
            )
        })?
        .to_owned();
    let (mut sender, mut receiver) = create_replay_spill(spill_path, schema.clone(), memory_limit);
    sender.metrics = metrics.clone();
    receiver.metrics = metrics;
    sender.managed_spill = Some(spill_file.clone());
    receiver.managed_spill = Some(spill_file);

    // Drain the one-shot source into the spill once, in the background. The spill
    // tees to memory/disk so the first reader can consume batches as they arrive
    // while later readers replay the complete source.
    let drain_handle = lance_core::utils::tokio::spawn(
        async move {
            let mut errored = false;
            while let Some(res) = source.next().await {
                match res {
                    Ok(batch) => {
                        if let Err(e) = sender.write(batch).await {
                            sender.send_error(e);
                            errored = true;
                            break;
                        }
                    }
                    Err(e) => {
                        sender.send_error(e);
                        errored = true;
                        break;
                    }
                }
            }
            // Release upstream execution state before readers can observe completion.
            drop(source);
            // Only finish on a clean drain. Calling finish() after an error would
            // overwrite the original (replayable) error with a generic one, losing
            // the source error's type (e.g. an external error from user code).
            if !errored && let Err(err) = sender.finish().await {
                sender.send_error(err);
            }
            sender
        }
        .in_current_span(),
    );

    let partition = Arc::new(SpillPartition {
        schema: schema.clone(),
        drain_handle: Arc::new(AbortOnDropHandle::new(drain_handle)),
        receiver,
    });
    Ok(Arc::new(StreamingTable::try_new(schema, vec![partition])?))
}

struct AbortOnDropHandle<T> {
    handle: lance_core::utils::tokio::JoinHandle<T>,
}

impl<T> AbortOnDropHandle<T> {
    fn new(handle: lance_core::utils::tokio::JoinHandle<T>) -> Self {
        Self { handle }
    }
}

impl<T> Drop for AbortOnDropHandle<T> {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

/// A [`PartitionStream`] backed by a replayable spill.
///
/// Each call to [`PartitionStream::execute`] opens a fresh stream over the spill,
/// so the partition can be scanned repeatedly. The spill file and the background
/// task draining the source are kept alive for as long as this partition exists.
struct SpillPartition {
    schema: SchemaRef,
    // The sender must outlive its readers. Holding the handle also cancels an
    // incomplete drain once the provider and stream readers are dropped.
    drain_handle: Arc<AbortOnDropHandle<SpillSender>>,
    receiver: SpillReceiver,
}

impl std::fmt::Debug for SpillPartition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpillPartition")
            .field("schema", &self.schema)
            .finish()
    }
}

impl PartitionStream for SpillPartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let stream = self.receiver.read();
        let drain_handle = self.drain_handle.clone();
        let stream = stream.map(move |batch| {
            // The reader may outlive the provider and physical plan.
            let _keep_alive = &drain_handle;
            batch
        });
        Box::pin(RecordBatchStreamAdapter::new(self.schema.clone(), stream))
    }
}

#[derive(Clone)]
pub struct SpillReceiver {
    managed_spill: Option<Arc<dyn SpillFile>>,
    status_receiver: tokio::sync::watch::Receiver<WriteStatus>,
    path: PathBuf,
    schema: Arc<Schema>,
    metrics: Arc<ReplaySpillMetrics>,
}

impl SpillReceiver {
    /// Retain replay traffic accounting independently of sender/reader lifetimes.
    pub fn metrics(&self) -> Arc<ReplaySpillMetrics> {
        self.metrics.clone()
    }
    /// Returns a stream of batches from the spill. The stream will emit
    /// batches as they are written to the spill. If the spill has already
    /// been finished, the stream will emit all batches in the spill.
    ///
    /// The stream will not complete until [`SpillSender::finish()`] is called.
    ///
    /// If the spill has been dropped, an error will be returned.
    pub fn read(&self) -> SendableRecordBatchStream {
        let rx = self.status_receiver.clone();
        let reader = SpillReader::new(
            rx,
            self.path.clone(),
            self.managed_spill.clone(),
            self.metrics.clone(),
        );

        let stream = futures::stream::try_unfold(reader, move |mut reader| async move {
            match reader.read().await {
                Ok(None) => Ok(None),
                Ok(Some(batch)) => Ok(Some((batch, reader))),
                Err(err) => Err(err),
            }
        });

        Box::pin(RecordBatchStreamAdapter::new(self.schema.clone(), stream))
    }
}

struct SpillReader {
    pub batches_read: usize,
    receiver: tokio::sync::watch::Receiver<WriteStatus>,
    state: SpillReaderState,
    managed_spill: Option<Arc<dyn SpillFile>>,
    metrics: Arc<ReplaySpillMetrics>,
}

enum SpillReaderState {
    Buffered { spill_path: PathBuf },
    Reader { reader: AsyncStreamReader },
}

impl SpillReader {
    fn new(
        receiver: tokio::sync::watch::Receiver<WriteStatus>,
        spill_path: PathBuf,
        managed_spill: Option<Arc<dyn SpillFile>>,
        metrics: Arc<ReplaySpillMetrics>,
    ) -> Self {
        Self {
            batches_read: 0,
            receiver,
            state: SpillReaderState::Buffered { spill_path },
            managed_spill,
            metrics,
        }
    }

    /// Waits for the next batch, or for the end of the data.
    ///
    /// Returns the next item of the stream while the data is in memory, and `None`
    /// once it has to be read from the spill file.
    async fn next_buffered(&mut self) -> Result<Option<Option<RecordBatch>>, DataFusionError> {
        let status = self
            .receiver
            .wait_for(|status| {
                status.error.is_some()
                    || status.finished
                    || status.batches_written() > self.batches_read
            })
            .await
            .map_err(|_| {
                DataFusionError::Execution(
                    "Spill has been dropped before reader has finish.".into(),
                )
            })?;

        if let Some(error) = &status.error {
            let mut guard = error.lock().ok().expect_ok()?;
            return Err(DataFusionError::from(&mut (*guard)));
        }

        if let DataLocation::Buffered { batches } = &status.data_location {
            Ok(Some(batches.get(self.batches_read).cloned()))
        } else {
            Ok(None)
        }
    }

    async fn get_reader(&mut self) -> Result<&AsyncStreamReader, ArrowError> {
        if let SpillReaderState::Buffered { spill_path } = &self.state {
            let reader = AsyncStreamReader::open(
                spill_path.clone(),
                self.managed_spill.take(),
                self.metrics.clone(),
            )
            .await?;
            // Skip batches we've already read before the writer started spilling.
            // The read batches were spilled to the file for the benefit of
            // future readers, as the spill is replay-able.
            for _ in 0..self.batches_read {
                reader.read().await?;
            }
            self.state = SpillReaderState::Reader { reader };
        }

        if let SpillReaderState::Reader { reader } = &mut self.state {
            Ok(reader)
        } else {
            unreachable!()
        }
    }

    async fn read(&mut self) -> Result<Option<RecordBatch>, DataFusionError> {
        let batch = match self.next_buffered().await? {
            Some(batch) => batch,
            None => self.get_reader().await?.read().await?,
        };
        if batch.is_some() {
            self.batches_read += 1;
        }
        Ok(batch)
    }
}

/// The sender side of the spill. This is used to write batches to the spill.
///
/// Note: this must be kept alive until after the readers are done reading the
/// spill. Otherwise, they will return an error.
pub struct SpillSender {
    memory_limit: usize,
    managed_spill: Option<Arc<dyn SpillFile>>,
    schema: Arc<Schema>,
    path: PathBuf,
    state: SpillState,
    status_sender: tokio::sync::watch::Sender<WriteStatus>,
    metrics: Arc<ReplaySpillMetrics>,
}

enum SpillState {
    Buffering {
        memory_accumulator: MemoryAccumulator,
    },
    Spilling {
        writer: AsyncStreamWriter,
        batches_written: usize,
    },
    Finished,
    Errored,
}

impl Default for SpillState {
    fn default() -> Self {
        Self::Buffering {
            memory_accumulator: MemoryAccumulator::default(),
        }
    }
}

/// What readers know about the spill. It holds the only list of the buffered
/// batches, which the sender extends in place: publishing a copy of the list for
/// every batch would take time quadratic in the number of batches.
#[derive(Debug, Default)]
struct WriteStatus {
    error: Option<Arc<Mutex<SpillError>>>,
    finished: bool,
    data_location: DataLocation,
}

impl WriteStatus {
    fn batches_written(&self) -> usize {
        match &self.data_location {
            DataLocation::Buffered { batches } => batches.len(),
            DataLocation::Spilled {
                batches_written, ..
            } => *batches_written,
        }
    }
}

#[derive(Debug)]
enum DataLocation {
    Buffered { batches: Vec<RecordBatch> },
    Spilled { batches_written: usize },
}

impl Default for DataLocation {
    fn default() -> Self {
        Self::Buffered {
            batches: Vec::new(),
        }
    }
}

/// A DataFusion error that can be emitted multiple times. We provide the
/// Original error first, and subsequent conversions provide a copy with a
/// string representation of the original error.
#[derive(Debug)]
enum SpillError {
    Original(DataFusionError),
    Copy(DataFusionError),
}

impl From<DataFusionError> for SpillError {
    fn from(err: DataFusionError) -> Self {
        Self::Original(err)
    }
}

impl From<&mut SpillError> for DataFusionError {
    fn from(err: &mut SpillError) -> Self {
        match err {
            SpillError::Original(inner) => {
                let copy = Self::Execution(inner.to_string());
                let original = std::mem::replace(err, SpillError::Copy(copy));
                if let SpillError::Original(inner) = original {
                    inner
                } else {
                    unreachable!()
                }
            }
            SpillError::Copy(Self::Execution(message)) => Self::Execution(message.clone()),
            _ => unreachable!(),
        }
    }
}

impl SpillSender {
    /// Write a batch to the spill.  
    ///  
    /// If there is room in the `memory_limit` then the batch is queued.  
    /// If `memory_limit` is first encountered then all queued batches, and this one,  
    /// will be written to disk as part of this call.  
    /// If we are already spilling then the batch will be written to disk as part of this  
    /// call.
    pub async fn write(&mut self, batch: RecordBatch) -> Result<(), DataFusionError> {
        if let SpillState::Finished = self.state {
            return Err(DataFusionError::Execution(
                "Spill has already been finished".to_string(),
            ));
        }

        if let SpillState::Errored = &self.state {
            return Err(DataFusionError::Execution(
                "Spill has sent an error".to_string(),
            ));
        }

        let (writer, batches_written) = match &mut self.state {
            SpillState::Buffering { memory_accumulator } => {
                memory_accumulator.record_batch(&batch);

                if memory_accumulator.total() > self.memory_limit {
                    let writer = AsyncStreamWriter::open(
                        self.path.clone(),
                        self.schema.clone(),
                        self.managed_spill.clone(),
                        self.metrics.clone(),
                    )
                    .await?;
                    // Readers use the buffered batches until the status says that
                    // the file has them.
                    let buffered = match &self.status_sender.borrow().data_location {
                        DataLocation::Buffered { batches } => batches.clone(),
                        DataLocation::Spilled { .. } => unreachable!(),
                    };
                    let batches_written = buffered.len();
                    for batch in buffered {
                        writer.write(batch).await?;
                    }
                    self.state = SpillState::Spilling {
                        writer,
                        batches_written,
                    };
                    if let SpillState::Spilling {
                        writer,
                        batches_written,
                    } = &mut self.state
                    {
                        (writer, batches_written)
                    } else {
                        unreachable!()
                    }
                } else {
                    self.status_sender
                        .send_modify(|status| match &mut status.data_location {
                            DataLocation::Buffered { batches } => batches.push(batch),
                            DataLocation::Spilled { .. } => unreachable!(),
                        });
                    return Ok(());
                }
            }
            SpillState::Spilling {
                writer,
                batches_written,
            } => (writer, batches_written),
            _ => unreachable!(),
        };

        writer.write(batch).await?;
        *batches_written += 1;
        let data_location = DataLocation::Spilled {
            batches_written: *batches_written,
        };
        self.status_sender
            .send_modify(|status| status.data_location = data_location);

        Ok(())
    }

    /// Send an error to the spill. This will be sent to all readers of the
    /// spill.
    pub fn send_error(&mut self, err: DataFusionError) {
        self.state = SpillState::Errored;
        self.status_sender.send_replace(WriteStatus {
            error: Some(Arc::new(Mutex::new(err.into()))),
            finished: true,
            data_location: DataLocation::default(), // Doesn't matter.
        });
    }

    /// Complete the spill write. This will finalize the Arrow IPC stream file.
    /// The file will remain available for reading until the spill is dropped.
    pub async fn finish(&mut self) -> Result<(), DataFusionError> {
        match std::mem::replace(&mut self.state, SpillState::Finished) {
            SpillState::Buffering { .. } => {}
            SpillState::Spilling { writer, .. } => writer.finish().await?,
            SpillState::Finished => {
                return Err(DataFusionError::Execution(
                    "Spill has already been finished".to_string(),
                ));
            }
            SpillState::Errored => {
                return Err(DataFusionError::Execution(
                    "Spill has sent an error".to_string(),
                ));
            }
        };
        self.status_sender
            .send_modify(|status| status.finished = true);

        Ok(())
    }
}

/// An async wrapper around [`StreamWriter`]. Each call uses [`tokio::task::spawn_blocking`]
/// to spawn a blocking task to write the batch.
struct AsyncStreamWriter {
    writer: Arc<Mutex<TrackedStreamWriter>>,
}

impl AsyncStreamWriter {
    pub async fn open(
        path: PathBuf,
        schema: Arc<Schema>,
        managed_spill: Option<Arc<dyn SpillFile>>,
        metrics: Arc<ReplaySpillMetrics>,
    ) -> Result<Self, ArrowError> {
        let writer = tokio::task::spawn_blocking(move || {
            let writer: Box<dyn Write + Send> = if let Some(spill) = &managed_spill {
                Box::new(
                    spill
                        .open_writer()
                        .map_err(|error| ArrowError::ExternalError(Box::new(error)))?,
                )
            } else {
                Box::new(std::fs::File::create(&path).map_err(ArrowError::from)?)
            };
            metrics.spill_count.fetch_add(1, Ordering::Relaxed);
            TrackedStreamWriter::try_new(
                Box::new(ReplayWriter {
                    inner: writer,
                    metrics,
                    _spill_file: managed_spill,
                }),
                &schema,
            )
        })
        .await
        .unwrap()?;
        let writer = Arc::new(Mutex::new(writer));
        Ok(Self { writer })
    }

    pub async fn write(&self, batch: RecordBatch) -> Result<(), ArrowError> {
        let writer = self.writer.clone();
        tokio::task::spawn_blocking(move || {
            let mut writer = writer.lock().unwrap();
            writer.write(&batch)
        })
        .await
        .unwrap()
    }

    pub async fn finish(self) -> Result<(), ArrowError> {
        let writer = self.writer.clone();
        tokio::task::spawn_blocking(move || {
            let mut writer = writer.lock().unwrap();
            writer.finish()
        })
        .await
        .unwrap()
    }
}

struct TrackedStreamWriter {
    writer: StreamWriter<BufWriter<Box<dyn Write + Send>>>,
}

impl TrackedStreamWriter {
    fn try_new(writer: Box<dyn Write + Send>, schema: &Schema) -> Result<Self, ArrowError> {
        let writer = StreamWriter::try_new(BufWriter::new(writer), schema)?;
        let mut tracked = Self { writer };
        tracked.flush()?;
        Ok(tracked)
    }

    fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        self.writer.write(batch)?;
        self.flush()
    }

    fn finish(&mut self) -> Result<(), ArrowError> {
        self.writer.finish()?;
        self.flush()
    }

    fn flush(&mut self) -> Result<(), ArrowError> {
        self.writer.flush()?;
        Ok(())
    }
}

struct AsyncStreamReader {
    reader: Arc<Mutex<StreamReader<BufReader<ReplayReader>>>>,
}

impl AsyncStreamReader {
    pub async fn open(
        path: PathBuf,
        managed_spill: Option<Arc<dyn SpillFile>>,
        metrics: Arc<ReplaySpillMetrics>,
    ) -> Result<Self, ArrowError> {
        let reader = tokio::task::spawn_blocking(move || {
            let file = std::fs::File::open(&path).map_err(ArrowError::from)?;
            let reader = BufReader::new(ReplayReader {
                inner: file,
                metrics,
                _spill_file: managed_spill,
            });
            StreamReader::try_new(reader, None)
        })
        .await
        .unwrap()?;
        let reader = Arc::new(Mutex::new(reader));
        Ok(Self { reader })
    }

    pub async fn read(&self) -> Result<Option<RecordBatch>, ArrowError> {
        let reader = self.reader.clone();
        tokio::task::spawn_blocking(move || {
            let mut reader = reader.lock().unwrap();
            reader.next()
        })
        .await
        .unwrap()
        .transpose()
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
    use arrow_array::{ArrayRef, Int32Array, RecordBatchIterator, record_batch};
    use arrow_schema::{DataType, Field};
    use datafusion::execution::{
        disk_manager::DiskManagerBuilder,
        memory_pool::{GreedyMemoryPool, MemoryConsumer},
        runtime_env::RuntimeEnvBuilder,
    };
    use futures::{StreamExt, TryStreamExt, poll};
    use lance_core::utils::tempfile::{TempStdFile, TempStdPath};
    use rstest::rstest;
    use tokio::sync::{Barrier, oneshot};

    use super::*;
    use crate::exec::provider_to_stream;
    use crate::utils::reader_to_stream;

    struct DropSignal(Option<oneshot::Sender<()>>);

    impl Drop for DropSignal {
        fn drop(&mut self) {
            if let Some(sender) = self.0.take() {
                let _ = sender.send(());
            }
        }
    }

    #[tokio::test]
    async fn test_materialize_stream_to_managed_spill() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let batches = vec![
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
            )
            .unwrap(),
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(vec![4, 5, 6]))],
            )
            .unwrap(),
        ];
        let source = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(batches.clone().into_iter().map(Ok)),
        ));
        let runtime = RuntimeEnvBuilder::new()
            .with_disk_manager_builder(DiskManagerBuilder::default())
            .build_arc()
            .unwrap();

        let (stream, metrics) =
            materialize_stream(source, runtime.clone(), 0, "test materialization")
                .await
                .unwrap();
        let progress = runtime.disk_manager.spilling_progress();
        assert_eq!(progress.active_files_count, 1);
        assert!(progress.current_bytes > 0);
        assert_eq!(
            metrics
                .clone_inner()
                .iter()
                .filter_map(|metric| match metric.value() {
                    datafusion::physical_plan::metrics::MetricValue::SpillCount(value) => {
                        Some(value.value())
                    }
                    _ => None,
                })
                .sum::<usize>(),
            1
        );

        let replayed = stream.try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(replayed, batches);
        let progress = runtime.disk_manager.spilling_progress();
        assert_eq!(progress.active_files_count, 0);
        assert_eq!(progress.current_bytes, 0);
    }

    #[tokio::test]
    async fn test_materialize_stream_in_memory() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        let source = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(vec![Ok(batch.clone())]),
        ));
        let runtime = RuntimeEnvBuilder::new()
            .with_disk_manager_builder(DiskManagerBuilder::default())
            .build_arc()
            .unwrap();

        let (stream, metrics) =
            materialize_stream(source, runtime.clone(), 1024, "test materialization")
                .await
                .unwrap();
        assert_eq!(
            runtime.disk_manager.spilling_progress().active_files_count,
            0
        );
        assert_eq!(
            metrics
                .clone_inner()
                .iter()
                .filter_map(|metric| match metric.value() {
                    datafusion::physical_plan::metrics::MetricValue::SpillCount(value) => {
                        Some(value.value())
                    }
                    _ => None,
                })
                .sum::<usize>(),
            0
        );
        assert_eq!(stream.try_collect::<Vec<_>>().await.unwrap(), vec![batch]);
    }

    #[rstest]
    #[case::whole_last(&[(0, 1), (1, 1), (0, 2)], 2, false)]
    #[case::whole_first(&[(0, 2), (1, 1), (0, 1)], 2, false)]
    #[case::growing_prefix(&[(0, 1), (0, 2)], 1, true)]
    #[tokio::test]
    async fn test_materialize_stream_overlapping_imports(
        #[case] slices: &[(usize, usize)],
        #[case] memory_limit: usize,
        #[case] should_spill: bool,
    ) {
        let batch = record_batch!(("a", UInt8, vec![1, 2])).unwrap();
        let batches = slices
            .iter()
            .map(|&(offset, len)| batch.slice(offset, len))
            .collect::<Vec<_>>();
        let reader = RecordBatchIterator::new(batches.clone().into_iter().map(Ok), batch.schema());
        let imported =
            ArrowArrayStreamReader::try_new(FFI_ArrowArrayStream::new(Box::new(reader))).unwrap();
        let source = reader_to_stream(Box::new(imported));
        let runtime = RuntimeEnvBuilder::new().build_arc().unwrap();

        let (materialized, _) = materialize_replayable_stream(
            source,
            runtime.clone(),
            memory_limit,
            "overlapping imports",
        )
        .await
        .unwrap();
        assert_eq!(
            runtime.disk_manager.spilling_progress().active_files_count,
            usize::from(should_spill)
        );
        let replayed = materialized.read().unwrap();
        assert_eq!(replayed.try_collect::<Vec<_>>().await.unwrap(), batches);
    }

    #[rstest]
    #[case::in_memory(4096, 4096, false)]
    #[case::pool_refuses(1024, 4096, true)]
    #[case::stage_limit_includes_structures(4096, 1024, true)]
    #[tokio::test]
    async fn test_materialize_stream_with_reservation(
        #[case] pool_size: usize,
        #[case] stage_limit: usize,
        #[case] is_spilled: bool,
    ) {
        // Two 512-byte buffers fit in 1 KiB until the three batches' overhead is included.
        let shared = record_batch!(("a", Int32, (0..128).collect::<Vec<_>>())).unwrap();
        let own = record_batch!(("a", Int32, (128..256).collect::<Vec<_>>())).unwrap();
        let batches = vec![shared.slice(0, 64), shared.slice(64, 64), own];
        let replay_bytes = |batches: &[RecordBatch]| {
            if is_spilled {
                return 0;
            }
            let mut memory = RetainedBatchMemory::default();
            batches.iter().for_each(|batch| memory.record_batch(batch));
            memory.total()
        };
        let source = Box::pin(RecordBatchStreamAdapter::new(
            shared.schema(),
            futures::stream::iter(batches.clone().into_iter().map(Ok)),
        ));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(pool_size)))
            .build_arc()
            .unwrap();
        let pool = runtime.memory_pool.clone();
        let reservation = MemoryConsumer::new("test").register(&pool);

        let (mut stream, _) = materialize_stream_with_reservation(
            source,
            runtime.clone(),
            stage_limit,
            "reserved",
            reservation,
        )
        .await
        .unwrap();
        assert_eq!(
            runtime.disk_manager.spilling_progress().active_files_count,
            usize::from(is_spilled)
        );

        assert_eq!(pool.reserved(), replay_bytes(&batches));
        for (index, batch) in batches.iter().enumerate() {
            assert_eq!(&stream.try_next().await.unwrap().unwrap(), batch);
            // The in-memory reservation still includes the batch just yielded.
            assert_eq!(pool.reserved(), replay_bytes(&batches[index..]));
        }
        assert!(stream.try_next().await.unwrap().is_none());
        assert_eq!(pool.reserved(), 0);
    }

    #[rstest]
    #[tokio::test]
    async fn test_materialize_stream_shared_slices(#[values(false, true)] distinct: bool) {
        let batch = record_batch!(("a", Int32, (0..128).collect::<Vec<_>>())).unwrap();
        let memory_limit = batch["a"].to_data().buffers()[0].capacity();
        let mut batches = (0..128)
            .step_by(32)
            .map(|offset| batch.slice(offset, 32))
            .collect::<Vec<_>>();
        if distinct {
            batches.push(record_batch!(("a", Int32, (0..128).collect::<Vec<_>>())).unwrap());
        }
        let source = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter(batches.clone().into_iter().map(Ok)),
        ));
        let runtime = RuntimeEnvBuilder::new()
            .with_disk_manager_builder(DiskManagerBuilder::default())
            .build_arc()
            .unwrap();

        let (materialized, _) =
            materialize_replayable_stream(source, runtime.clone(), memory_limit, "shared slices")
                .await
                .unwrap();
        assert_eq!(
            matches!(
                materialized.storage,
                MaterializedStreamStorage::Spill { .. }
            ),
            distinct
        );
        assert_eq!(
            runtime.disk_manager.spilling_progress().active_files_count,
            usize::from(distinct)
        );
        assert_eq!(
            materialized
                .read()
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap(),
            batches
        );
    }

    #[tokio::test]
    async fn test_spill() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let batches = [
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
            )
            .unwrap(),
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(vec![4, 5, 6]))],
            )
            .unwrap(),
        ];

        // Create a stream
        let path = TempStdFile::default();
        let (mut spill, receiver) = create_replay_spill(path.to_owned(), schema.clone(), 0);
        let metrics = receiver.metrics();
        assert_eq!(metrics.snapshot(), ReplaySpillUsage::default());

        // We can open a reader prior to writing any data. No batches will be ready.
        let mut stream_before = receiver.read();
        let mut stream_before_next = stream_before.next();
        let poll_res = poll!(&mut stream_before_next);
        assert!(poll_res.is_pending());

        // If we write a batch, the existing reader can now receive it.
        spill.write(batches[0].clone()).await.unwrap();
        let stream_before_batch1 = stream_before_next
            .await
            .expect("Expected a batch")
            .expect("Expected no error");
        assert_eq!(&stream_before_batch1, &batches[0]);
        let mut stream_before_next = stream_before.next();
        let poll_res = poll!(&mut stream_before_next);
        assert!(poll_res.is_pending());

        // We can also open a ready while the spill is being written to. We can
        // retrieve batches written so far immediately.
        let mut stream_during = receiver.read();
        let stream_during_batch1 = stream_during
            .next()
            .await
            .expect("Expected a batch")
            .expect("Expected no error");
        assert_eq!(&stream_during_batch1, &batches[0]);
        let mut stream_during_next = stream_during.next();
        let poll_res = poll!(&mut stream_during_next);
        assert!(poll_res.is_pending());

        // Once we finish the spill, readers can get remaining batches and will
        // reach the end of the stream.
        spill.write(batches[1].clone()).await.unwrap();
        spill.finish().await.unwrap();

        let stream_before_batch2 = stream_before_next
            .await
            .expect("Expected a batch")
            .expect("Expected no error");
        assert_eq!(&stream_before_batch2, &batches[1]);
        assert!(stream_before.next().await.is_none());

        let stream_during_batch2 = stream_during_next
            .await
            .expect("Expected a batch")
            .expect("Expected no error");
        assert_eq!(&stream_during_batch2, &batches[1]);
        assert!(stream_during.next().await.is_none());

        // Can also start a reader after finishing.
        let stream_after = receiver.read();
        let stream_after_batches = stream_after.try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(&stream_after_batches, &batches);

        let usage = metrics.snapshot();
        assert_eq!(usage.spill_count, 1);
        assert_eq!(usage.bytes_written, std::fs::metadata(&path).unwrap().len());
        assert!(
            usage.bytes_read > usage.bytes_written,
            "each replay must count its own reads: {usage:?}"
        );

        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn test_spill_error() {
        // Create a spill
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let path = TempStdFile::default();
        let (mut spill, receiver) =
            create_replay_spill(path.as_ref().to_owned(), schema.clone(), 0);
        let metrics = receiver.metrics();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();

        spill.write(batch.clone()).await.unwrap();

        let mut stream = receiver.read();
        let stream_batch = stream
            .next()
            .await
            .expect("Expected a batch")
            .expect("Expected no error");
        assert_eq!(&stream_batch, &batch);

        spill.send_error(DataFusionError::ResourcesExhausted("🥱".into()));
        let stream_error = stream
            .next()
            .await
            .expect("Expected an error")
            .expect_err("Expected an error");
        assert!(matches!(
            stream_error,
            DataFusionError::ResourcesExhausted(message) if message == "🥱"
        ));

        // If we try to write after sending an error, it should return an error.
        let err = spill.write(batch).await;
        assert!(matches!(
            err,
            Err(DataFusionError::Execution(message)) if message == "Spill has sent an error"
        ));

        // If we try to finish after sending an error, it should return an error.
        let err = spill.finish().await;
        assert!(matches!(
            err,
            Err(DataFusionError::Execution(message)) if message == "Spill has sent an error"
        ));

        // If we try to read after sending an error, it should return an error.
        let mut stream = receiver.read();
        let stream_error = stream
            .next()
            .await
            .expect("Expected an error")
            .expect_err("Expected an error");
        assert!(matches!(
            stream_error,
            DataFusionError::Execution(message) if message.contains("🥱")
        ));

        let usage = metrics.snapshot();
        assert_eq!(usage.spill_count, 1);
        assert!(usage.bytes_written > 0);
        assert!(usage.bytes_read > 0);
        assert!(usage.write_duration > Duration::ZERO);
        assert!(usage.read_duration > Duration::ZERO);

        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn test_spill_buffered() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let path = TempStdPath::default();
        let memory_limit = 1024 * 1024; // 1 MiB
        let (mut spill, receiver) = create_replay_spill(path.clone(), schema.clone(), memory_limit);
        let metrics = receiver.metrics();

        // 0.5 MB batch
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1; (512 * 1024) / 4]))],
        )
        .unwrap();
        spill.write(batch.clone()).await.unwrap();
        assert!(!std::fs::exists(&path).unwrap());

        spill.finish().await.unwrap();
        assert!(!std::fs::exists(&path).unwrap());

        let mut stream = receiver.read();
        let stream_batch = stream
            .next()
            .await
            .expect("Expected a batch")
            .expect("Expected no error");
        assert_eq!(&stream_batch, &batch);
        assert_eq!(metrics.snapshot(), ReplaySpillUsage::default());

        assert!(!std::fs::exists(&path).unwrap());
    }

    #[tokio::test]
    async fn test_buffered_batches_are_listed_once() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let path = TempStdPath::default();
        let (mut spill, receiver) = create_replay_spill(path.clone(), schema.clone(), 1024 * 1024);
        let column: ArrayRef = Arc::new(Int32Array::from(vec![1]));
        let num_batches = 100;
        for _ in 0..num_batches {
            let batch = RecordBatch::try_new(schema.clone(), vec![column.clone()]).unwrap();
            spill.write(batch).await.unwrap();
        }
        // A copy of the list for the readers would make writing n batches take n^2 time.
        assert_eq!(Arc::strong_count(&column), 1 + num_batches);

        spill.finish().await.unwrap();
        for _ in 0..2 {
            let batches: Vec<_> = receiver.read().try_collect().await.unwrap();
            assert_eq!(batches.len(), num_batches);
        }
    }

    #[tokio::test]
    async fn test_spill_while_a_reader_is_behind() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let path = TempStdPath::default();
        let batches: Vec<_> = (0..5)
            .map(|value| {
                let column = Arc::new(Int32Array::from(vec![value; 100]));
                RecordBatch::try_new(schema.clone(), vec![column]).unwrap()
            })
            .collect();
        // Three batches of 400 bytes stay in memory, the fourth moves them to the file.
        let (mut spill, receiver) = create_replay_spill(path.clone(), schema.clone(), 1200);
        let mut behind = receiver.read();
        for batch in &batches[..3] {
            spill.write(batch.clone()).await.unwrap();
        }
        assert!(!std::fs::exists(&path).unwrap());
        assert_eq!(behind.try_next().await.unwrap().as_ref(), batches.first());
        for batch in &batches[3..] {
            spill.write(batch.clone()).await.unwrap();
        }
        assert!(std::fs::exists(&path).unwrap());
        spill.finish().await.unwrap();

        let rest: Vec<_> = behind.try_collect().await.unwrap();
        assert_eq!(rest, batches[1..]);
        let from_start: Vec<_> = receiver.read().try_collect().await.unwrap();
        assert_eq!(from_start, batches);
    }

    #[tokio::test]
    async fn test_spill_buffered_transition() {
        // Starts as buffered, then spills, then finished.
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let path = TempStdPath::default();
        let memory_limit = 1024 * 1024; // 1 MiB
        let (mut spill, receiver) = create_replay_spill(path.clone(), schema.clone(), memory_limit);

        // 0.7 MB batch
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1; (768 * 1024) / 4]))],
        )
        .unwrap();
        spill.write(batch.clone()).await.unwrap();
        assert!(!std::fs::exists(&path).unwrap());

        let mut stream = receiver.read();
        let stream_batch = stream
            .next()
            .await
            .expect("Expected a batch")
            .expect("Expected no error");
        assert_eq!(&stream_batch, &batch);
        assert!(!std::fs::exists(&path).unwrap());

        // 0.5 MB batch
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1; (512 * 1024) / 4]))],
        )
        .unwrap();
        spill.write(batch.clone()).await.unwrap();
        assert!(std::fs::exists(&path).unwrap());

        let stream_batch = stream
            .next()
            .await
            .expect("Expected a batch")
            .expect("Expected no error");
        assert_eq!(&stream_batch, &batch);
        assert!(std::fs::exists(&path).unwrap());

        spill.finish().await.unwrap();

        assert!(stream.next().await.is_none());

        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn test_spilling_table_provider_honors_disk_limit() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1; 1024]))],
        )
        .unwrap();
        let source = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter([Ok(batch)]),
        ));

        let disk_manager = Arc::new(
            DiskManager::builder()
                .with_max_temp_directory_size(64)
                .build()
                .unwrap(),
        );
        let provider =
            spilling_table_provider_with_job_disk_manager(source, 0, disk_manager.clone())
                .await
                .unwrap();
        let error = provider_to_stream(provider)
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("exceeded the allowable limit"),
            "unexpected replay quota error: {message}"
        );
        assert_eq!(
            disk_manager.used_disk_space(),
            0,
            "failed replay spills must release their disk reservation"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_concurrent_quota_errors_release_disk_usage() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1; 1024]))],
        )
        .unwrap();
        let header_size = {
            let mut buffer = Vec::new();
            let writer = StreamWriter::try_new(&mut buffer, &schema).unwrap();
            drop(writer);
            u64::try_from(buffer.len()).unwrap()
        };
        let disk_manager = Arc::new(
            DiskManager::builder()
                .with_max_temp_directory_size(header_size * 2 - 1)
                .build()
                .unwrap(),
        );
        let barrier = Arc::new(Barrier::new(2));
        let source = |batch: RecordBatch| {
            let barrier = barrier.clone();
            Box::pin(RecordBatchStreamAdapter::new(
                schema.clone(),
                futures::stream::once(async move {
                    barrier.wait().await;
                    Ok(batch)
                }),
            )) as SendableRecordBatchStream
        };
        let first = spilling_table_provider_with_job_disk_manager(
            source(batch.clone()),
            0,
            disk_manager.clone(),
        )
        .await
        .unwrap();
        let second =
            spilling_table_provider_with_job_disk_manager(source(batch), 0, disk_manager.clone())
                .await
                .unwrap();
        let collect = |provider| async move {
            provider_to_stream(provider)
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
        };
        let (first_result, second_result) = tokio::join!(collect(first), collect(second));
        assert!(first_result.is_err());
        assert!(second_result.is_err());
        // A drain task publishes its error before it returns, and the spill file's last
        // reference drops with the task on a worker thread, so the release can trail it.
        let released = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while disk_manager.used_disk_space() != 0 {
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
        })
        .await;
        assert!(
            released.is_ok(),
            "concurrent replay quota failures must release their disk reservations, {} bytes still reserved",
            disk_manager.used_disk_space()
        );
    }

    #[tokio::test]
    async fn test_mixed_spill_failure_isolated_from_next_job() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1; 1024]))],
        )
        .unwrap();
        let serialized_size = {
            let mut buffer = Vec::new();
            let mut writer = StreamWriter::try_new(&mut buffer, &schema).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
            drop(writer);
            u64::try_from(buffer.len()).unwrap()
        };
        let source = |batch: RecordBatch| {
            Box::pin(RecordBatchStreamAdapter::new(
                schema.clone(),
                futures::stream::iter([Ok(batch)]),
            )) as SendableRecordBatchStream
        };

        let failed_job_manager = Arc::new(
            DiskManager::builder()
                .with_max_temp_directory_size(serialized_size)
                .build()
                .unwrap(),
        );
        let provider = spilling_table_provider_with_job_disk_manager(
            source(batch.clone()),
            0,
            failed_job_manager.clone(),
        )
        .await
        .unwrap();
        provider_to_stream(provider.clone())
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let operator_spill = failed_job_manager
            .create_tmp_file("testing mixed spill accounting")
            .unwrap();
        let mut writer = operator_spill.open_writer().unwrap();
        let error = writer.write_all(&[0]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("used disk space during the spilling process has exceeded")
        );
        drop(writer);
        drop(operator_spill);
        drop(provider);
        drop(failed_job_manager);

        // A quota error terminates the operation and discards its manager. The
        // next job starts with independent accounting.
        let next_job_manager = Arc::new(
            DiskManager::builder()
                .with_max_temp_directory_size(serialized_size)
                .build()
                .unwrap(),
        );
        assert_eq!(next_job_manager.used_disk_space(), 0);
        let next_provider = spilling_table_provider_with_job_disk_manager(
            source(batch),
            0,
            next_job_manager.clone(),
        )
        .await
        .unwrap();
        provider_to_stream(next_provider.clone())
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        drop(next_provider);
        tokio::task::yield_now().await;
        assert_eq!(next_job_manager.used_disk_space(), 0);
    }

    #[tokio::test]
    async fn test_spilling_table_providers_share_disk_limit() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1; 1024]))],
        )
        .unwrap();
        let serialized_size = {
            let mut buffer = Vec::new();
            let mut writer = StreamWriter::try_new(&mut buffer, &schema).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
            drop(writer);
            u64::try_from(buffer.len()).unwrap()
        };
        let disk_manager = Arc::new(
            DiskManager::builder()
                .with_max_temp_directory_size(serialized_size * 2 - 1)
                .build()
                .unwrap(),
        );

        let source = |batch: RecordBatch| {
            Box::pin(RecordBatchStreamAdapter::new(
                schema.clone(),
                futures::stream::iter([Ok(batch)]),
            )) as SendableRecordBatchStream
        };
        let first = spilling_table_provider_with_job_disk_manager(
            source(batch.clone()),
            0,
            disk_manager.clone(),
        )
        .await
        .unwrap();
        provider_to_stream(first.clone())
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let second =
            spilling_table_provider_with_job_disk_manager(source(batch), 0, disk_manager.clone())
                .await
                .unwrap();
        let error = provider_to_stream(second)
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("exceeded the allowable limit"),
            "unexpected shared replay quota error: {error}"
        );
        drop(first);
    }

    #[tokio::test]
    async fn test_replay_writer_keeps_managed_spill_alive() {
        let batch = arrow_array::record_batch!(("id", Int32, [1, 2, 3])).unwrap();
        let disk_manager = Arc::new(DiskManager::builder().build().unwrap());
        let spill_file = disk_manager
            .create_tmp_file("testing replay writer")
            .unwrap();
        let path = spill_file.path().unwrap().to_owned();
        let writer = AsyncStreamWriter::open(
            path.clone(),
            batch.schema(),
            Some(spill_file),
            Arc::new(ReplaySpillMetrics::default()),
        )
        .await
        .unwrap();

        // When the drain is cancelled, an in-flight blocking write may be
        // the only owner left. Writes still need a live file and quota charge.
        writer.write(batch).await.unwrap();
        let actual_bytes = path.metadata().unwrap().len();
        assert!(actual_bytes > 0);
        assert_eq!(disk_manager.used_disk_space(), actual_bytes);
        drop(writer);
        assert!(!path.exists());
        assert_eq!(disk_manager.used_disk_space(), 0);
    }

    #[tokio::test]
    async fn test_spilling_table_provider_aborts_drain_on_drop() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let (drop_sender, drop_receiver) = oneshot::channel();
        let drop_signal = DropSignal(Some(drop_sender));
        let pending_source = futures::stream::poll_fn(move |_context| {
            let _keep_alive = &drop_signal;
            std::task::Poll::<Option<Result<RecordBatch, DataFusionError>>>::Pending
        });
        let source = Box::pin(RecordBatchStreamAdapter::new(schema, pending_source));

        let disk_manager = Arc::new(
            DiskManager::builder()
                .with_max_temp_directory_size(1024)
                .build()
                .unwrap(),
        );
        let provider = spilling_table_provider_with_job_disk_manager(source, 0, disk_manager)
            .await
            .unwrap();
        tokio::task::yield_now().await;
        drop(provider);

        tokio::time::timeout(std::time::Duration::from_secs(1), drop_receiver)
            .await
            .expect("source drain was not aborted when the replay provider was dropped")
            .expect("source drain drop signal was canceled");
    }
}
