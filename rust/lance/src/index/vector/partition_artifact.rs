// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, HashMap, hash_map::Entry};
use std::mem;
use std::num::{NonZeroU32, NonZeroUsize};
use std::ops::Range;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{UInt8Type, UInt32Type, UInt64Type};
use arrow_array::{Array, FixedSizeListArray, RecordBatch, UInt8Array, UInt64Array};
use arrow_schema::{DataType, Field, Schema as ArrowSchema, SchemaRef};
use futures::{TryStreamExt, stream};
use lance_arrow::FixedSizeListArrayExt;
use lance_core::cache::LanceCache;
use lance_core::datatypes::Schema;
use lance_core::{Error, ROW_ID, Result};
use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_file::version::ConcreteFileVersion;
use lance_file::versions::create_writer;
use lance_file::writer::{FileWriter, FileWriterOptions};
use lance_index::vector::v3::shuffler::{
    ShufflePartition, ShufflePartitionWindow, ShufflePartitionWindowPlan, ShuffleReader,
};
use lance_index::vector::{PART_ID_COLUMN, PQ_CODE_COLUMN};
use lance_io::ReadBatchParams;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Path;
use lance_io::storage::{Storage, StorageOptionsAccessor, StorageParams, StorageRegistry};
use lance_io::stream::{RecordBatchStream, RecordBatchStreamAdapter};
use lance_io::utils::CachedFileSize;
use serde::{Deserialize, Serialize};
use tokio::sync::{OnceCell, mpsc};
use tokio::task::{JoinError, JoinSet};

const MANIFEST_VERSION: u32 = 1;
const MANIFEST_FILE: &str = "manifest.json";
const BUCKET_DIR: &str = "partitions";
/// Limit the number of bucket files and the number of partially filled buffers.
const MAX_BUCKETS: usize = 256;
/// Sort and encode bucket batches at this size without buffering entire partitions.
const BUCKET_BUFFER_ROWS: usize = 32 * 1024;
/// Enough workers to overlap writes with the producer and with each other on local disks.
const DEFAULT_FLUSH_WORKERS: NonZeroUsize = NonZeroUsize::new(8).unwrap();
/// Bound queued full buffers independently of the producer's per-bucket staging.
const FLUSH_QUEUE_PER_WORKER: usize = 4;
/// Small Arrow buffers and per-batch allocations add overhead beyond the row stride.
const WINDOW_ADMISSION_HEADROOM: usize = 1024 * 1024;
// Targets for opt-in compact artifact writing. Encoder workspace and queued
// batches consume additional memory; these are not process-wide RSS limits.
const GROUPED_STAGING_TARGET_BYTES: usize = 128 * 1024 * 1024;
const GROUPED_FILE_CACHE_TARGET_BYTES: usize = 128 * 1024 * 1024;
// The artifact schema has two physical columns (row ID and PQ code).
// Keep the grouped override below the writer default of 8 MiB per column.
const ARTIFACT_DEFAULT_FILE_CACHE_BYTES: usize = 16 * 1024 * 1024;
// This bounds a group's estimated decoded bytes, not process peak RSS.
const GROUPED_WINDOW_MAX_BYTES: usize = 3 * 1024 * 1024;
const GROUPED_WINDOW_MAX_PARTITIONS: usize = 64;
// Leave room for range and segment descriptors and the Arrow slice wrappers.
const WINDOW_RUN_HEADROOM: usize = 512;

#[derive(Debug, Serialize, Deserialize)]
struct ArtifactManifest {
    version: u32,
    num_partitions: usize,
    #[serde(default)]
    metadata_file: Option<String>,
    #[serde(default)]
    total_loss: Option<f64>,
    partitions: Vec<PartitionEntry>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct PartitionEntry {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    num_rows: usize,
    #[serde(default)]
    ranges: Vec<RowRun>,
}

impl PartitionEntry {
    fn append_run(&mut self, offset: u64, num_rows: usize) -> Result<()> {
        self.num_rows = self
            .num_rows
            .checked_add(num_rows)
            .ok_or_else(|| Error::invalid_input("partition artifact row count exceeds usize"))?;
        let num_rows = num_rows as u64;
        if let Some(last) = self.ranges.last_mut()
            && last.offset + last.num_rows == offset
        {
            last.num_rows += num_rows;
        } else {
            self.ranges.push(RowRun { offset, num_rows });
        }
        Ok(())
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct RowRun {
    offset: u64,
    num_rows: u64,
}

fn bucket_path(bucket_id: usize) -> Path {
    Path::from(BUCKET_DIR).join(format!("bucket-{bucket_id:05}.lance"))
}

async fn resolve_store(
    registry: Arc<StorageRegistry>,
    uri: &str,
    storage_options: Option<&HashMap<String, String>>,
) -> Result<(Arc<Storage>, Path)> {
    let params = StorageParams {
        storage_options_accessor: storage_options
            .map(|options| Arc::new(StorageOptionsAccessor::with_static_options(options.clone()))),
        ..Default::default()
    };
    Storage::from_uri_and_params(registry, uri, &params)
        .await
        .map_err(Into::into)
}

/// Write backend-encoded IVF partitions for Lance to consume during index creation.
///
/// Supply a dedicated artifact URI with exclusive access until `finish` completes.
/// The manifest is published after all bucket files are complete. The caller owns
/// the files and can remove the artifact once index creation completes. Use the
/// same Lance version to write and read this temporary artifact. A write failure
/// or cancellation may leave bucket files in the artifact directory.
///
/// # Examples
///
/// ```no_run
/// use arrow_array::RecordBatch;
/// use lance::index::vector::PartitionArtifactBuilder;
///
/// # async fn example(batch: &RecordBatch) -> lance::Result<()> {
/// let mut builder = PartitionArtifactBuilder::try_new("/scratch/ivf-artifact", 8, 16, None).await?;
/// builder.append_batch(batch).await?;
/// let files = builder.finish("metadata.json", None).await?;
/// assert_eq!(files[0], "manifest.json");
/// # Ok(())
/// # }
/// ```
pub struct PartitionArtifactBuilder {
    context: Arc<WriteContext>,
    flush_workers: NonZeroUsize,
    // Explicit staging rows per bucket; `None` keeps the layout's default.
    bucket_buffer_rows: Option<NonZeroUsize>,
    // An in-progress operation owns staging. Cancellation or a write failure
    // drops it, aborts its workers, and makes publishing a partial batch impossible.
    staging: Option<ArtifactStaging>,
}

impl PartitionArtifactBuilder {
    /// Resolve `uri` with the supplied storage options and stage an artifact for
    /// `num_partitions` IVF centroids and `pq_code_width` encoded bytes per row.
    ///
    /// Returns [`Error::NotSupported`] when a process-wide index build policy is
    /// installed. Successful construction closes the policy installation window.
    pub async fn try_new(
        uri: &str,
        num_partitions: usize,
        pq_code_width: usize,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<Self> {
        lance_index::resources::admission::check_unscoped_index_build(
            "IVF partition artifact build",
        )?;
        let (store, root) =
            resolve_store(Arc::new(StorageRegistry::default()), uri, storage_options).await?;
        Self::try_new_with_store(store, root, num_partitions, pq_code_width)
    }

    /// Stage an artifact at `root` using an already-resolved object store.
    /// Partition identifiers range from `0` to `num_partitions - 1`. Both the
    /// partition count and the number of encoded bytes per row must be positive.
    ///
    /// Returns [`Error::NotSupported`] when a process-wide index build policy is
    /// installed. Successful construction closes the policy installation window.
    pub fn try_new_with_store(
        store: Arc<Storage>,
        root: Path,
        num_partitions: usize,
        pq_code_width: usize,
    ) -> Result<Self> {
        lance_index::resources::admission::check_unscoped_index_build(
            "IVF partition artifact build",
        )?;
        if num_partitions == 0 || u32::try_from(num_partitions - 1).is_err() {
            return Err(Error::invalid_input(format!(
                "partition artifact num_partitions={num_partitions} must be positive with UInt32 partition IDs"
            )));
        }
        let code_width = i32::try_from(pq_code_width)
            .ok()
            .filter(|&width| width > 0)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "partition artifact pq_code_width={pq_code_width} must be a positive i32"
                ))
            })?;
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, false),
            Field::new(
                PQ_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    code_width,
                ),
                true,
            ),
        ]));
        let num_buckets = num_partitions.min(MAX_BUCKETS);
        Ok(Self {
            context: Arc::new(WriteContext {
                store,
                root,
                num_partitions,
                code_width,
                grouped_layout: None,
                file_schema: Schema::try_from(arrow_schema.as_ref())?,
                arrow_schema,
            }),
            flush_workers: DEFAULT_FLUSH_WORKERS,
            bucket_buffer_rows: None,
            staging: Some(ArtifactStaging {
                buffers: (0..num_buckets).map(|_| BucketBuffer::default()).collect(),
                workers: None,
            }),
        })
    }

    /// Set the maximum number of concurrent bucket flushes before flushing starts.
    /// The default is eight. Each nonempty bucket has one owner and keeps its write
    /// order regardless of this setting. Use one worker to flush buckets serially.
    pub fn with_flush_workers(mut self, workers: NonZeroUsize) -> Result<Self> {
        if self
            .staging
            .as_ref()
            .is_none_or(|staging| staging.workers.is_some())
        {
            return Err(Error::invalid_input(
                "partition artifact flush workers must be configured before the first flush",
            ));
        }
        self.flush_workers = workers;
        Ok(self)
    }

    /// Set the number of rows staged per bucket before it is sorted and flushed.
    /// The default is 32,768 rows (grouped placement chooses a smaller value).
    ///
    /// A larger buffer writes larger contiguous row ranges per partition, so the
    /// merge reads fewer, larger ranges. The gain flattens once a partition has
    /// only a handful of ranges. The costs are:
    ///
    /// - Staging memory of about `rows * num_buckets * row_bytes`, where
    ///   `num_buckets` is `min(num_partitions, 256)` and `row_bytes` is 12 plus
    ///   the PQ code width. For example, 262,144 rows at 268 bytes per row is
    ///   about 18 GB. This covers staging only: full buffers queued for flush
    ///   workers add up to `flush_workers * 4 * rows * row_bytes`, and encoder
    ///   and writer buffers add more.
    /// - A longer final flush. Partially filled buffers are written when
    ///   [`Self::finish`] is called, after the last append, so that work is not
    ///   overlapped with the producer. In steady state, flushes overlap with the
    ///   producer as long as the flush workers keep up with it.
    ///
    /// An explicit value overrides the buffer size chosen by
    /// [`Self::with_grouped_partitions`].
    ///
    /// Set this before the first nonempty append. This changes the layout of
    /// temporary artifact files, but not the manifest or index format.
    pub fn with_bucket_buffer_rows(mut self, rows: NonZeroUsize) -> Result<Self> {
        if self.staging.as_ref().is_none_or(|staging| {
            staging.workers.is_some() || staging.buffers.iter().any(|b| !b.row_ids.is_empty())
        }) {
            return Err(Error::invalid_input(
                "partition artifact bucket buffer rows must be configured before appending any rows",
            ));
        }
        self.bucket_buffer_rows = Some(rows);
        Ok(self)
    }

    /// Place consecutive partition IDs in the same file, with smaller staging
    /// buffers and per-file caches. The default stripes partition IDs across
    /// files. Grouping works best when encoded rows are distributed across the
    /// IVF centroids; a few neighboring hot partitions can share a single
    /// writer and reduce parallelism.
    ///
    /// Set this before the first nonempty append. This changes the layout of
    /// temporary artifact files, but not the manifest or index format.
    pub fn with_grouped_partitions(mut self) -> Result<Self> {
        if self.staging.as_ref().is_none_or(|staging| {
            staging.workers.is_some() || staging.buffers.iter().any(|b| !b.row_ids.is_empty())
        }) {
            return Err(Error::invalid_input(
                "partition artifact placement must be configured before appending any rows",
            ));
        }
        let context = Arc::get_mut(&mut self.context)
            .ok_or_else(|| Error::internal("artifact writer context is not exclusive"))?;
        let num_buckets = context.num_partitions.min(MAX_BUCKETS);
        let partitions_per_bucket = context.num_partitions / num_buckets;
        let wider_buckets = context.num_partitions % num_buckets;
        let row_bytes = size_of::<u64>() + size_of::<u32>() + context.code_width as usize;
        let rows =
            (GROUPED_STAGING_TARGET_BYTES / num_buckets / row_bytes).clamp(1, BUCKET_BUFFER_ROWS);
        context.grouped_layout = Some(GroupedLayout {
            partitions_per_bucket,
            wider_buckets,
            boundary: (partitions_per_bucket + 1) * wider_buckets,
            buffer_rows: 1 << rows.ilog2(),
            cache_bytes: Some(GROUPED_FILE_CACHE_TARGET_BYTES / num_buckets)
                .filter(|&bytes| bytes < ARTIFACT_DEFAULT_FILE_CACHE_BYTES)
                .map(|bytes| bytes as u64),
        });
        Ok(self)
    }

    /// Append rows with non-null `_rowid` (`UInt64`), `__ivf_part_id` (`UInt32`),
    /// and `__pq_code` (a fixed-size list of `UInt8` with no null values).
    /// Use `_rowid` values from a scan of the same checked-out dataset and vector
    /// column that will be indexed. Emit one entry per eligible vector using the
    /// distance metric, IVF centroids, and PQ codebook supplied to finalization.
    /// Skip null and non-finite vectors. Use the same row ID for each eligible
    /// child of a multivector row.
    ///
    /// Supply codes in row-major order, before Lance transposes them for search.
    /// With 4-bit PQ, pack two codeword IDs per byte in sub-vector order. Put the
    /// even-indexed sub-vector in the low nibble and the following odd-indexed
    /// sub-vector in the high nibble, using zero-based indices. Calls preserve row
    /// order within each partition, including across batches.
    ///
    /// Invalid input leaves the builder ready for another batch. An interrupted
    /// append or a bucket write failure ends the build.
    pub async fn append_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        if self.staging.is_none() {
            return Err(builder_closed());
        }
        let columns = InputColumns::try_from_batch(batch, &self.context)?;
        let mut staging = self.staging.take().ok_or_else(builder_closed)?;
        if let Some(workers) = &mut staging.workers
            && let Some(result) = workers.tasks.try_join_next()
        {
            return Err(worker_exited(Some(result)));
        }
        let width = self.context.code_width as usize;
        let num_buckets = staging.buffers.len();
        let buffer_rows = self.bucket_buffer_rows.map_or_else(
            || {
                self.context
                    .grouped_layout
                    .as_ref()
                    .map_or(BUCKET_BUFFER_ROWS, |layout| layout.buffer_rows)
            },
            NonZeroUsize::get,
        );
        for (row_index, (&row_id, &partition_id)) in columns
            .row_ids
            .iter()
            .zip(columns.partition_ids)
            .enumerate()
        {
            let (bucket_id, multiple_partitions) = match &self.context.grouped_layout {
                Some(layout) => {
                    let bucket_id = layout.bucket(partition_id as usize);
                    (
                        bucket_id,
                        layout.partitions_per_bucket > 1 || bucket_id < layout.wider_buckets,
                    )
                }
                None => {
                    let bucket_id = partition_id as usize % num_buckets;
                    (
                        bucket_id,
                        bucket_id + num_buckets < self.context.num_partitions,
                    )
                }
            };
            let buffer = &mut staging.buffers[bucket_id];
            buffer.row_ids.push(row_id);
            if multiple_partitions {
                buffer.partition_ids.push(partition_id);
            }
            let start = row_index * width;
            buffer
                .codes
                .extend_from_slice(&columns.codes[start..start + width]);
            if buffer.row_ids.len() == buffer_rows {
                staging
                    .flush_bucket(bucket_id, &self.context, self.flush_workers)
                    .await?;
            }
        }
        self.staging = Some(staging);
        Ok(())
    }

    /// Finish all bucket files and publish the manifest. Returns paths relative
    /// to the artifact root, starting with the manifest and then the bucket files
    /// in bucket order. `metadata_file` names caller-owned metadata and is recorded
    /// in the manifest. `total_loss` is the optional finite sum of assignment losses.
    pub async fn finish(
        &mut self,
        metadata_file: &str,
        total_loss: Option<f64>,
    ) -> Result<Vec<String>> {
        if total_loss.is_some_and(|loss| !loss.is_finite()) {
            return Err(Error::invalid_input(
                "partition artifact total_loss must be finite",
            ));
        }
        let mut staging = self.staging.take().ok_or_else(builder_closed)?;
        for bucket_id in 0..staging.buffers.len() {
            staging
                .flush_bucket(bucket_id, &self.context, self.flush_workers)
                .await?;
        }
        let buckets = if let Some(mut workers) = staging.workers {
            workers.senders.clear();
            let mut buckets = BTreeMap::new();
            while let Some(result) = workers.tasks.join_next().await {
                buckets.extend(worker_result(result)?);
            }
            buckets
        } else {
            self.context.check_manifest_absent().await?;
            BTreeMap::new()
        };

        let mut files = Vec::with_capacity(buckets.len() + 1);
        files.push(MANIFEST_FILE.to_owned());
        let mut partitions = (0..self.context.num_partitions)
            .map(|_| PartitionEntry::default())
            .collect::<Vec<_>>();
        for (bucket_id, bucket) in buckets {
            let relative_path = bucket_path(bucket_id).to_string();
            for (partition_id, mut partition) in bucket {
                partition.path = Some(relative_path.clone());
                partitions[partition_id] = partition;
            }
            files.push(relative_path);
        }
        let manifest = ArtifactManifest {
            version: MANIFEST_VERSION,
            num_partitions: partitions.len(),
            metadata_file: Some(metadata_file.to_owned()),
            total_loss,
            partitions,
        };
        let manifest = serde_json::to_vec(&manifest).map_err(|error| {
            Error::internal(format!(
                "cannot serialize partition artifact manifest: {error}"
            ))
        })?;
        self.context
            .store
            .put(&self.context.manifest_path(), &manifest)
            .await?;
        Ok(files)
    }
}

fn builder_closed() -> Error {
    Error::invalid_input("partition artifact builder has already finished or failed")
}

struct InputColumns<'a> {
    row_ids: &'a [u64],
    partition_ids: &'a [u32],
    codes: &'a [u8],
}

impl<'a> InputColumns<'a> {
    fn try_from_batch(batch: &'a RecordBatch, context: &WriteContext) -> Result<Self> {
        let row_ids = batch
            .column_by_name(ROW_ID)
            .and_then(|column| column.as_primitive_opt::<UInt64Type>())
            .filter(|column| column.null_count() == 0)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "partition artifact batch requires a non-null UInt64 '{ROW_ID}' column"
                ))
            })?;
        let partition_ids = batch
            .column_by_name(PART_ID_COLUMN)
            .and_then(|column| column.as_primitive_opt::<UInt32Type>())
            .filter(|column| column.null_count() == 0)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "partition artifact batch requires a non-null UInt32 '{PART_ID_COLUMN}' column"
                ))
            })?;
        let codes = batch.column_by_name(PQ_CODE_COLUMN)
            .and_then(|column| column.as_fixed_size_list_opt())
            .filter(|column| column.value_length() == context.code_width && column.null_count() == 0)
            .and_then(|column| column.values().as_primitive_opt::<UInt8Type>())
            .filter(|values| values.null_count() == 0)
            .ok_or_else(|| Error::invalid_input(format!(
                "partition artifact batch requires a non-null FixedSizeList<UInt8, {}> '{PQ_CODE_COLUMN}' column without null values",
                context.code_width
            )))?;
        // Check the entire batch before dispatching any bucket writes from it.
        if let Some(&partition_id) = partition_ids
            .values()
            .iter()
            .find(|&&id| id as usize >= context.num_partitions)
        {
            return Err(Error::invalid_input(format!(
                "partition artifact batch contains partition id {partition_id}, outside [0, {})",
                context.num_partitions
            )));
        }
        Ok(Self {
            row_ids: row_ids.values(),
            partition_ids: partition_ids.values(),
            codes: codes.values(),
        })
    }
}

struct WriteContext {
    store: Arc<Storage>,
    root: Path,
    num_partitions: usize,
    code_width: i32,
    grouped_layout: Option<GroupedLayout>,
    file_schema: Schema,
    arrow_schema: SchemaRef,
}

struct GroupedLayout {
    partitions_per_bucket: usize,
    wider_buckets: usize,
    boundary: usize,
    buffer_rows: usize,
    cache_bytes: Option<u64>,
}

impl GroupedLayout {
    fn bucket(&self, partition_id: usize) -> usize {
        if partition_id < self.boundary {
            partition_id / (self.partitions_per_bucket + 1)
        } else {
            self.wider_buckets + (partition_id - self.boundary) / self.partitions_per_bucket
        }
    }

    fn first_partition(&self, bucket_id: usize) -> usize {
        bucket_id * self.partitions_per_bucket + bucket_id.min(self.wider_buckets)
    }
}

impl WriteContext {
    fn manifest_path(&self) -> Path {
        self.root.clone().join(MANIFEST_FILE)
    }

    async fn check_manifest_absent(&self) -> Result<()> {
        if self.store.exists(&self.manifest_path()).await? {
            return Err(Error::invalid_input(format!(
                "partition artifact at '{}' already has a manifest",
                self.root
            )));
        }
        Ok(())
    }
}

#[derive(Default)]
struct BucketBuffer {
    row_ids: Vec<u64>,
    // Empty for buckets that can only receive one partition. These buffers can
    // move straight to Arrow without sorting or copying the row IDs and codes.
    partition_ids: Vec<u32>,
    codes: Vec<u8>,
}

struct ArtifactStaging {
    buffers: Vec<BucketBuffer>,
    workers: Option<FlushWorkers>,
}

impl ArtifactStaging {
    async fn flush_bucket(
        &mut self,
        bucket_id: usize,
        context: &Arc<WriteContext>,
        max_workers: NonZeroUsize,
    ) -> Result<()> {
        if self.buffers[bucket_id].row_ids.is_empty() {
            return Ok(());
        }
        let workers = match &mut self.workers {
            Some(workers) => workers,
            workers => {
                context.check_manifest_absent().await?;
                workers.insert(FlushWorkers::new(
                    context,
                    max_workers.get().min(self.buffers.len()),
                ))
            }
        };
        workers
            .send(bucket_id, mem::take(&mut self.buffers[bucket_id]))
            .await
    }
}

type FinishedBuckets = Vec<(usize, HashMap<usize, PartitionEntry>)>;
type WorkerResult = std::result::Result<Result<FinishedBuckets>, JoinError>;

struct FlushWorkers {
    senders: Vec<mpsc::Sender<(usize, BucketBuffer)>>,
    tasks: JoinSet<Result<FinishedBuckets>>,
}

impl FlushWorkers {
    fn new(context: &Arc<WriteContext>, count: usize) -> Self {
        let mut senders = Vec::with_capacity(count);
        let mut tasks = JoinSet::new();
        for _ in 0..count {
            let (sender, receiver) = mpsc::channel(FLUSH_QUEUE_PER_WORKER);
            senders.push(sender);
            tasks.spawn(flush_worker(context.clone(), receiver));
        }
        Self { senders, tasks }
    }

    async fn send(&mut self, bucket_id: usize, buffer: BucketBuffer) -> Result<()> {
        let sender = &self.senders[bucket_id % self.senders.len()];
        tokio::select! {
            biased;
            // A failure in any worker must wake an append blocked by a full queue.
            result = self.tasks.join_next() => Err(worker_exited(result)),
            result = sender.send((bucket_id, buffer)) => {
                if result.is_err() {
                    // The receiver can close before JoinSet observes its task result.
                    return Err(worker_exited(self.tasks.join_next().await));
                }
                Ok(())
            }
        }
    }
}

fn worker_result(result: WorkerResult) -> Result<FinishedBuckets> {
    result.map_err(|error| Error::io(format!("partition artifact flush worker failed: {error}")))?
}

fn worker_exited(result: Option<WorkerResult>) -> Error {
    match result.map(worker_result) {
        Some(Err(error)) => error,
        _ => Error::internal("partition artifact flush worker exited before finalization"),
    }
}

async fn flush_worker(
    context: Arc<WriteContext>,
    mut jobs: mpsc::Receiver<(usize, BucketBuffer)>,
) -> Result<FinishedBuckets> {
    let mut buckets = HashMap::new();
    while let Some((bucket_id, buffer)) = jobs.recv().await {
        let bucket = match buckets.entry(bucket_id) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let mut path = context.root.clone();
                path.extend(bucket_path(bucket_id).parts());
                let writer = create_writer(
                    ConcreteFileVersion::V2_2,
                    context.store.create(&path).await?,
                    context.file_schema.clone(),
                    FileWriterOptions {
                        data_cache_bytes: context
                            .grouped_layout
                            .as_ref()
                            .and_then(|layout| layout.cache_bytes),
                        ..Default::default()
                    },
                )?;
                entry.insert(BucketWriter {
                    writer,
                    num_rows: 0,
                    partitions: HashMap::new(),
                })
            }
        };
        bucket.write(bucket_id, buffer, &context).await?;
    }
    let mut finished = Vec::with_capacity(buckets.len());
    for (bucket_id, mut bucket) in buckets {
        bucket.writer.finish().await?;
        finished.push((bucket_id, bucket.partitions));
    }
    Ok(finished)
}

struct BucketWriter {
    writer: FileWriter,
    num_rows: u64,
    partitions: HashMap<usize, PartitionEntry>,
}

impl BucketWriter {
    async fn write(
        &mut self,
        bucket_id: usize,
        buffer: BucketBuffer,
        context: &WriteContext,
    ) -> Result<()> {
        let BucketBuffer {
            row_ids,
            partition_ids,
            codes,
        } = buffer;
        let num_rows = row_ids.len();
        let end = self.num_rows.checked_add(num_rows as u64).ok_or_else(|| {
            Error::invalid_input(format!(
                "partition artifact bucket {bucket_id} row count exceeds u64"
            ))
        })?;
        let (row_ids, codes) = if partition_ids.is_empty() {
            let partition_id = context
                .grouped_layout
                .as_ref()
                .map_or(bucket_id, |layout| layout.first_partition(bucket_id));
            self.partitions
                .entry(partition_id)
                .or_default()
                .append_run(self.num_rows, num_rows)?;
            (row_ids, codes)
        } else {
            let width = context.code_width as usize;
            let mut permutation = (0..num_rows).collect::<Vec<_>>();
            // Break ties by input position to preserve row order within each partition.
            permutation.sort_unstable_by_key(|&index| (partition_ids[index], index));
            let mut sorted_ids = Vec::with_capacity(num_rows);
            let mut sorted_codes = Vec::with_capacity(codes.len());
            let mut offset = self.num_rows;
            for group in permutation.chunk_by(|&a, &b| partition_ids[a] == partition_ids[b]) {
                let partition = self
                    .partitions
                    .entry(partition_ids[group[0]] as usize)
                    .or_default();
                partition.append_run(offset, group.len())?;
                offset += group.len() as u64;
                for &index in group {
                    sorted_ids.push(row_ids[index]);
                    let start = index * width;
                    sorted_codes.extend_from_slice(&codes[start..start + width]);
                }
            }
            (sorted_ids, sorted_codes)
        };
        let codes =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(codes), context.code_width)?;
        let batch = RecordBatch::try_new(
            context.arrow_schema.clone(),
            vec![Arc::new(UInt64Array::from(row_ids)), Arc::new(codes)],
        )?;
        self.writer.write_batch(&batch).await?;
        self.num_rows = end;
        Ok(())
    }
}

/// Open partition-local streams through the regular windowed IVF build path.
#[derive(Debug)]
pub(super) struct PartitionArtifactShuffleReader {
    scheduler: Arc<ScanScheduler>,
    partitions: Vec<ReadPartition>,
    code_width: i32,
    num_rows: usize,
    total_loss: Option<f64>,
}

#[derive(Debug)]
struct ReadPartition {
    file: Option<Arc<BucketFile>>,
    num_rows: usize,
    ranges: Arc<[Range<u64>]>,
}

#[derive(Debug)]
struct BucketFile {
    path: Path,
    // Concurrent partition windows can read the same bucket. Share its one
    // metadata open without serializing opens for unrelated buckets.
    reader: OnceCell<FileReader>,
}

impl PartitionArtifactShuffleReader {
    pub(super) async fn try_open(
        registry: Arc<StorageRegistry>,
        uri: &str,
        storage_options: Option<&HashMap<String, String>>,
        expected_partitions: usize,
        code_width: i32,
    ) -> Result<Self> {
        let (store, root) = resolve_store(registry, uri, storage_options).await?;
        Self::open(store, root, expected_partitions, code_width).await
    }

    async fn open(
        store: Arc<Storage>,
        root: Path,
        expected_partitions: usize,
        code_width: i32,
    ) -> Result<Self> {
        let manifest_path = root.clone().join(MANIFEST_FILE);
        let corrupt = |message: String| Error::corrupt_file(manifest_path.clone(), message);
        let bytes = store.read_one_all(&manifest_path).await?;
        let manifest: ArtifactManifest = serde_json::from_slice(&bytes)
            .map_err(|error| corrupt(format!("invalid partition artifact manifest: {error}")))?;
        if manifest.version != MANIFEST_VERSION {
            return Err(corrupt(format!(
                "unsupported partition artifact version {}",
                manifest.version
            )));
        }
        if manifest.partitions.len() != manifest.num_partitions {
            return Err(corrupt(format!(
                "partition artifact declares {} partitions, found {} entries",
                manifest.num_partitions,
                manifest.partitions.len()
            )));
        }
        if manifest.num_partitions != expected_partitions {
            return Err(Error::invalid_input(format!(
                "partition artifact has {} partitions, expected {expected_partitions} IVF centroids",
                manifest.num_partitions
            )));
        }
        let mut files = HashMap::new();
        let mut partitions = Vec::with_capacity(manifest.num_partitions);
        let mut num_rows = 0usize;
        for (partition_id, entry) in manifest.partitions.into_iter().enumerate() {
            num_rows = num_rows.checked_add(entry.num_rows).ok_or_else(|| {
                corrupt("partition artifact total row count exceeds usize".to_owned())
            })?;
            let ranges = coalesced_ranges(entry.ranges, entry.num_rows).map_err(|reason| {
                corrupt(format!(
                    "partition artifact partition {partition_id}: {reason}"
                ))
            })?;
            let file = match entry.path {
                None if entry.num_rows == 0 => None,
                Some(relative) if entry.num_rows != 0 => {
                    let file = match files.entry(relative) {
                        Entry::Occupied(entry) => entry.into_mut(),
                        Entry::Vacant(entry) => {
                            let relative = entry.key();
                            let path = Path::parse(relative).ok().filter(|path| {
                                !relative.is_empty() && path.as_ref() == relative && !relative.contains(['%', '\\', ':'])
                            }).ok_or_else(|| corrupt(format!(
                                "partition artifact partition {partition_id} has invalid relative bucket path '{relative}'"
                            )))?;
                            let mut full_path = root.clone();
                            full_path.extend(path.parts());
                            entry.insert(Arc::new(BucketFile {
                                path: full_path,
                                reader: OnceCell::new(),
                            }))
                        }
                    };
                    Some(file.clone())
                }
                _ => {
                    return Err(corrupt(format!(
                        "partition artifact partition {partition_id} has inconsistent bucket path and row count {}",
                        entry.num_rows
                    )));
                }
            };
            partitions.push(ReadPartition {
                file,
                num_rows: entry.num_rows,
                ranges: ranges.into(),
            });
        }

        // Artifact windows already have their own decoded-memory admission. Use
        // provider defaults so tuning whole-table scan concurrency cannot grow
        // the artifact scheduler's I/O queue or read-ahead budget.
        let io_capacity = store.default_io_parallelism();
        let slots = u32::try_from(io_capacity)
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "invalid partition artifact I/O parallelism {io_capacity}"
                ))
            })?;
        let io_budget = SchedulerConfig::max_bandwidth_bytes(io_capacity)
            .min(SchedulerConfig::default_io_buffer_bytes());
        let scheduler =
            ScanScheduler::new_with_io_parallelism(store, SchedulerConfig::new(io_budget), slots);
        Ok(Self {
            scheduler,
            partitions,
            code_width,
            num_rows,
            total_loss: manifest.total_loss,
        })
    }

    pub(super) fn has_grouped_partitions(&self) -> bool {
        // Inspect existing manifest paths instead of adding a layout flag.
        // Striped buckets never put two nearby partition IDs in one file.
        // Empty entries may occur between grouped partitions.
        let mut nonempty = self
            .partitions
            .iter()
            .enumerate()
            .filter_map(|(id, partition)| partition.file.as_ref().map(|file| (id, file)));
        let Some(mut previous) = nonempty.next() else {
            return false;
        };
        nonempty.any(|(id, file)| {
            let grouped =
                id - previous.0 < GROUPED_WINDOW_MAX_PARTITIONS && Arc::ptr_eq(file, previous.1);
            previous = (id, file);
            grouped
        })
    }

    fn partition(&self, partition_id: usize) -> Result<&ReadPartition> {
        self.partitions.get(partition_id).ok_or_else(|| {
            Error::invalid_input(format!(
                "partition artifact partition id {partition_id} is outside [0, {})",
                self.partitions.len()
            ))
        })
    }

    pub(super) fn num_rows(&self) -> usize {
        self.num_rows
    }

    async fn open_bucket(&self, file: &BucketFile) -> Result<FileReader> {
        let reader = FileReader::try_open(
            self.scheduler
                .open_file(&file.path, &CachedFileSize::unknown())
                .await?,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await?;
        let schema = ArrowSchema::from(reader.schema().as_ref());
        let valid_codes = schema.field_with_name(PQ_CODE_COLUMN).is_ok_and(|field| {
            matches!(field.data_type(), DataType::FixedSizeList(child, width)
                if *width == self.code_width && child.data_type() == &DataType::UInt8)
        });
        if schema.fields().len() != 2
            || !valid_codes
            || !schema
                .field_with_name(ROW_ID)
                .is_ok_and(|field| field.data_type() == &DataType::UInt64)
        {
            return Err(Error::corrupt_file(
                file.path.clone(),
                format!(
                    "partition artifact bucket must contain UInt64 '{ROW_ID}' and FixedSizeList<UInt8, {}> '{PQ_CODE_COLUMN}', found {schema:?}",
                    self.code_width
                ),
            ));
        }
        Ok(reader)
    }
}

fn coalesced_ranges(
    runs: Vec<RowRun>,
    expected_rows: usize,
) -> std::result::Result<Vec<Range<u64>>, String> {
    let mut ranges: Vec<Range<u64>> = Vec::with_capacity(runs.len());
    let mut rows = 0u64;
    for run in runs {
        let end = run
            .offset
            .checked_add(run.num_rows)
            .filter(|&end| end > run.offset)
            .ok_or_else(|| {
                format!(
                    "invalid row range at offset {} with {} rows",
                    run.offset, run.num_rows
                )
            })?;
        rows = rows
            .checked_add(run.num_rows)
            .ok_or_else(|| "row count exceeds u64".to_owned())?;
        if let Some(last) = ranges.last_mut() {
            if last.end > run.offset {
                return Err(format!(
                    "row range {}..{end} overlaps or precedes {last:?}",
                    run.offset
                ));
            }
            if last.end == run.offset {
                last.end = end;
                continue;
            }
        }
        ranges.push(run.offset..end);
    }
    if rows != expected_rows as u64 {
        return Err(format!(
            "row ranges contain {rows} rows, expected {expected_rows}"
        ));
    }
    Ok(ranges)
}

fn partition_artifact_read_batch_rows(code_width: usize, memory_limit: Option<u64>) -> u32 {
    let row_bytes = size_of::<u64>().saturating_add(code_width);
    let (byte_bounded_rows, _) =
        lance_index::vector::v3::shuffler::shuffle_read_batch_rows_and_readahead(
            row_bytes,
            memory_limit,
        );
    byte_bounded_rows.min(BUCKET_BUFFER_ROWS as u32).max(1)
}

#[lance_derive::async_trait]
impl ShuffleReader for PartitionArtifactShuffleReader {
    async fn read_partition(
        &self,
        partition_id: usize,
    ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
        let partition = self.partition(partition_id)?;
        let Some(file) = &partition.file else {
            return Ok(None);
        };
        let reader = file
            .reader
            .get_or_try_init(|| self.open_bucket(file))
            .await?;
        // Cap individual decoder batches by both BUCKET_BUFFER_ROWS and the
        // byte-derived row cap so wide PQ codes stay within the decode budget.
        let batch_rows = partition_artifact_read_batch_rows(
            self.code_width as usize,
            lance_core::memory::cgroup_memory_limit_bytes(),
        );
        let stream = reader
            .read_stream(
                ReadBatchParams::Ranges(partition.ranges.clone()),
                batch_rows,
                1,
                FilterExpression::no_filter(),
            )
            .await?;
        Ok(Some(Box::new(RecordBatchStreamAdapter::new(
            stream.schema(),
            stream,
        ))))
    }

    async fn read_partition_bounded(
        &self,
        partition_id: usize,
        budget: lance_index::vector::v3::shuffler::memory::BoundedReadBudget,
    ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
        let partition = self.partition(partition_id)?;
        let Some(file) = &partition.file else {
            return Ok(None);
        };
        let reader = file
            .reader
            .get_or_try_init(|| self.open_bucket(file))
            .await?;
        let schema = Arc::new(arrow_schema::Schema::from(reader.schema().as_ref()));
        let row_bytes = size_of::<u64>().saturating_add(self.code_width as usize);
        Ok(Some(
            lance_index::vector::v3::shuffler::memory::stream_ranges_bounded(
                reader.clone(),
                schema,
                partition.ranges.to_vec(),
                row_bytes,
                Some(BUCKET_BUFFER_ROWS as u32),
                lance_core::memory::cgroup_memory_limit_bytes(),
                budget,
            )?,
        ))
    }

    fn partition_size(&self, partition_id: usize) -> Result<usize> {
        Ok(self.partition(partition_id)?.num_rows)
    }

    fn plan_partition_window(
        &self,
        start_partition_id: usize,
        max_decoded_bytes: usize,
    ) -> Result<ShufflePartitionWindowPlan> {
        if max_decoded_bytes == 0 {
            return Err(Error::invalid_input(
                "max_decoded_bytes must be greater than 0",
            ));
        }
        let start = self.partition(start_partition_id)?;
        let mut end = start_partition_id + 1;
        let mut rows = start.num_rows;
        let row_bytes = size_of::<u64>() + self.code_width as usize;
        let estimate = |rows: usize, runs: usize| {
            if rows == 0 {
                return Ok(0);
            }
            rows.checked_mul(row_bytes)
                .and_then(|bytes| bytes.checked_add(bytes / 4))
                .and_then(|bytes| bytes.checked_add(WINDOW_ADMISSION_HEADROOM))
                .and_then(|bytes| bytes.checked_add(runs.checked_mul(WINDOW_RUN_HEADROOM)?))
                .ok_or_else(|| Error::invalid_input(format!(
                    "partition artifact decoded size exceeds usize for window starting at partition {start_partition_id}"
                )))
        };
        let mut estimated_decoded_bytes = estimate(rows, 0)?;
        let budget = max_decoded_bytes.min(GROUPED_WINDOW_MAX_BYTES);
        // The manifest stores file paths explicitly. Old striped artifacts
        // normally have no adjacent partitions sharing a file, and retain
        // singleton reads. Empty entries do not break same-file continuity.
        if let Some(file) = &start.file
            && estimated_decoded_bytes <= budget
        {
            let mut runs = start.ranges.len();
            let max_entries = self
                .partitions
                .len()
                .saturating_sub(start_partition_id)
                .min(GROUPED_WINDOW_MAX_PARTITIONS);
            for i in start_partition_id + 1..start_partition_id + max_entries {
                let next = &self.partitions[i];
                let Some(next_file) = &next.file else {
                    continue;
                };
                if !Arc::ptr_eq(file, next_file) {
                    break;
                }
                rows += next.num_rows;
                runs += next.ranges.len();
                let bytes = estimate(rows, runs)?;
                if bytes > budget {
                    break;
                }
                estimated_decoded_bytes = bytes;
                end = i + 1;
            }
        }
        Ok(ShufflePartitionWindowPlan {
            partition_range: start_partition_id..end,
            estimated_decoded_bytes,
        })
    }

    async fn read_partition_window(
        &self,
        start_partition_id: usize,
        max_decoded_bytes: usize,
    ) -> Result<ShufflePartitionWindow> {
        let range = self
            .plan_partition_window(start_partition_id, max_decoded_bytes)?
            .partition_range;
        if range.len() == 1 {
            return Ok(ShufflePartitionWindow {
                partition_range: range,
                partitions: vec![ShufflePartition {
                    partition_id: start_partition_id,
                    data: self.read_partition(start_partition_id).await?,
                }],
                materialized_decoded_bytes: None,
            });
        }

        let file = self
            .partition(start_partition_id)?
            .file
            .as_ref()
            .ok_or_else(|| {
                Error::internal("grouped partition window starts with an empty partition")
            })?;
        let mut segments: Vec<_> = range
            .clone()
            .enumerate()
            .flat_map(|(i, partition_id)| {
                self.partitions[partition_id]
                    .ranges
                    .iter()
                    .map(move |range| (range.start, range.end, i))
            })
            .collect();
        segments.sort_unstable();
        let mut runs: Vec<Range<u64>> = Vec::new();
        for &(start, end, _) in &segments {
            if let Some(last) = runs.last_mut() {
                if last.end > start {
                    return Err(Error::corrupt_file(
                        file.path.clone(),
                        format!("partition artifact window {range:?} has overlapping row ranges"),
                    ));
                }
                if last.end == start {
                    last.end = end;
                    continue;
                }
            }
            runs.push(start..end);
        }

        let reader = file
            .reader
            .get_or_try_init(|| self.open_bucket(file))
            .await?;
        let batch_rows = partition_artifact_read_batch_rows(
            self.code_width as usize,
            lance_core::memory::cgroup_memory_limit_bytes(),
        );
        let mut stream = reader
            .read_stream(
                ReadBatchParams::Ranges(runs.into()),
                batch_rows,
                1,
                FilterExpression::no_filter(),
            )
            .await?;
        let schema = stream.schema();
        let mut batches = vec![Vec::new(); range.len()];
        let mut materialized_bytes = 0usize;
        let mut segments = segments.into_iter().peekable();
        let mut consumed = 0;
        while let Some(batch) = stream.try_next().await? {
            // Charge each decoded backing batch once, before splicing it into
            // slices owned by different partitions.
            for array in batch.columns() {
                materialized_bytes = materialized_bytes
                    .checked_add(array.get_array_memory_size())
                    .ok_or_else(|| {
                        Error::internal(
                            "decoded partition artifact window byte count overflows usize",
                        )
                    })?;
            }
            let mut offset = 0;
            while offset < batch.num_rows() {
                let Some(&(start, end, i)) = segments.peek() else {
                    return Err(Error::corrupt_file(
                        file.path.clone(),
                        format!("partition artifact window {range:?} contains extra rows"),
                    ));
                };
                // Manifest range lengths have already been validated against
                // their partition's usize row count in open().
                let segment_rows = (end - start) as usize;
                let take = (segment_rows - consumed).min(batch.num_rows() - offset);
                batches[i].push(batch.slice(offset, take));
                offset += take;
                consumed += take;
                if consumed == segment_rows {
                    segments.next();
                    consumed = 0;
                }
            }
        }
        if segments.peek().is_some() {
            return Err(Error::corrupt_file(
                file.path.clone(),
                format!("partition artifact window {range:?} is missing rows"),
            ));
        }
        let partitions = range
            .clone()
            .zip(batches)
            .map(|(partition_id, batches)| {
                let data = if batches.is_empty() {
                    None
                } else {
                    let stream = RecordBatchStreamAdapter::new(
                        schema.clone(),
                        stream::iter(batches.into_iter().map(Ok)),
                    );
                    Some(Box::new(stream) as Box<dyn RecordBatchStream + Unpin>)
                };
                ShufflePartition { partition_id, data }
            })
            .collect();
        Ok(ShufflePartitionWindow {
            partition_range: range,
            partitions,
            materialized_decoded_bytes: Some(materialized_bytes),
        })
    }

    fn total_loss(&self) -> Option<f64> {
        self.total_loss
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use arrow_array::types::{Float32Type, Int32Type};
    use arrow_array::{
        ArrayRef, Float32Array, Int32Array, ListArray, RecordBatchIterator, UInt32Array,
    };
    use arrow_buffer::{NullBuffer, OffsetBuffer};
    use futures::TryStreamExt;
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::vector::DIST_COL;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::vector::pq::PQBuildParams;
    use lance_linalg::distance::DistanceType;
    use rstest::rstest;
    use tokio::sync::oneshot;

    use super::*;
    use crate::dataset::{Dataset, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::index::loading::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;

    fn codes_for_row(row_id: u64) -> [u8; 2] {
        [(row_id % 251) as u8, (row_id / 251 % 251) as u8]
    }

    fn encoded_batch(row_ids: Vec<u64>, partitions: Vec<u32>) -> RecordBatch {
        let codes = UInt8Array::from_iter_values(row_ids.iter().copied().flat_map(codes_for_row));
        RecordBatch::try_from_iter([
            (ROW_ID, Arc::new(UInt64Array::from(row_ids)) as ArrayRef),
            (PART_ID_COLUMN, Arc::new(UInt32Array::from(partitions))),
            (
                PQ_CODE_COLUMN,
                Arc::new(FixedSizeListArray::try_new_from_values(codes, 2).unwrap()),
            ),
        ])
        .unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn partition_artifact_flush_order_and_bytes_are_deterministic() {
        let store = Arc::new(Storage::memory());
        let serial = Path::from("serial");
        let parallel = Path::from("parallel");
        let row_ids = (0..(2 * BUCKET_BUFFER_ROWS + 8) as u64).collect::<Vec<_>>();
        // Bucket zero contains two partitions. Bucket one has only one because
        // the final bucket cycle contains just partition 256.
        let pattern = [256, 1, 0, 1];
        let partition_ids = row_ids.iter().map(|&id| pattern[id as usize % 4]).collect();
        let batch = encoded_batch(row_ids.clone(), partition_ids);
        let mut artifacts = Vec::new();
        for (root, workers) in [(&serial, 1), (&parallel, 4)] {
            let mut builder =
                PartitionArtifactBuilder::try_new_with_store(store.clone(), root.clone(), 257, 2)
                    .unwrap()
                    .with_flush_workers(NonZeroUsize::new(workers).unwrap())
                    .unwrap();
            builder.append_batch(&batch.slice(0, 7)).await.unwrap();
            builder
                .append_batch(&batch.slice(7, batch.num_rows() - 7))
                .await
                .unwrap();
            let files = builder.finish("metadata.json", Some(42.0)).await.unwrap();
            assert_eq!(
                files,
                [
                    MANIFEST_FILE,
                    "partitions/bucket-00000.lance",
                    "partitions/bucket-00001.lance"
                ]
            );
            let mut contents = Vec::new();
            for file in files {
                let mut path = root.clone();
                path.extend(Path::parse(file).unwrap().parts());
                contents.push(store.read_one_all(&path).await.unwrap());
            }
            artifacts.push(contents);
        }
        assert_eq!(artifacts[0], artifacts[1]);
        let manifest: ArtifactManifest = serde_json::from_slice(&artifacts[0][0]).unwrap();
        assert_eq!(manifest.partitions[1].ranges.len(), 1);
        assert_eq!(
            manifest.partitions[1].ranges[0].num_rows,
            BUCKET_BUFFER_ROWS as u64 + 4
        );
        assert_eq!(manifest.partitions[256].ranges.len(), 2);

        let reader = PartitionArtifactShuffleReader::open(store, parallel, 257, 2)
            .await
            .unwrap();
        for partition in [0, 1, 256] {
            let batches: Vec<_> = reader
                .read_partition(partition)
                .await
                .unwrap()
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let mut output = Vec::new();
            for batch in batches {
                let ids = batch[ROW_ID]
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .values();
                let codes = batch[PQ_CODE_COLUMN]
                    .as_fixed_size_list()
                    .values()
                    .as_any()
                    .downcast_ref::<UInt8Array>()
                    .unwrap()
                    .values();
                let (code_pairs, remainder) = codes.as_chunks::<2>();
                assert!(
                    remainder.is_empty(),
                    "partition {partition} has an incomplete PQ code"
                );
                assert_eq!(
                    code_pairs.len(),
                    ids.len(),
                    "partition {partition} must have one PQ code pair per row"
                );
                for (&id, &code) in ids.iter().zip(code_pairs) {
                    assert_eq!(code, codes_for_row(id));
                    output.push(id);
                }
            }
            let expected: Vec<_> = row_ids
                .iter()
                .copied()
                .filter(|&id| pattern[id as usize % 4] as usize == partition)
                .collect();
            assert_eq!(output, expected, "partition {partition}");
        }
    }

    #[tokio::test]
    async fn partition_artifact_plans_lazy_singleton_windows() {
        let store = Arc::new(Storage::memory());
        let root = Path::from("window-test");
        let mut builder =
            PartitionArtifactBuilder::try_new_with_store(store.clone(), root.clone(), 3, 2)
                .unwrap();
        builder
            .append_batch(&encoded_batch(vec![11, 12, 10], vec![0, 2, 0]))
            .await
            .unwrap();
        builder.finish("metadata.json", Some(1.5)).await.unwrap();

        // Manifest runs can be adjacent even if the current writer coalesces them.
        let manifest_path = root.clone().join(MANIFEST_FILE);
        let mut manifest: ArtifactManifest =
            serde_json::from_slice(&store.read_one_all(&manifest_path).await.unwrap()).unwrap();
        manifest.partitions[0].ranges = vec![
            RowRun {
                offset: 0,
                num_rows: 1,
            },
            RowRun {
                offset: 1,
                num_rows: 1,
            },
        ];
        store
            .put(&manifest_path, &serde_json::to_vec(&manifest).unwrap())
            .await
            .unwrap();

        let reader = PartitionArtifactShuffleReader::open(store, root, 3, 2)
            .await
            .unwrap();
        assert_eq!(reader.total_loss(), Some(1.5));
        let plan = reader.plan_partition_window(0, 1).unwrap();
        assert_eq!(plan.partition_range, 0..1);
        assert_eq!(
            plan.estimated_decoded_bytes,
            20 + 5 + WINDOW_ADMISSION_HEADROOM
        );
        let window = reader.read_partition_window(0, 1).await.unwrap();
        assert_eq!(window.partition_range, plan.partition_range);
        assert_eq!(window.materialized_decoded_bytes, None);
        let mut partitions = window.partitions.into_iter();
        let partition = partitions.next().unwrap();
        assert_eq!(partition.partition_id, 0);
        assert!(partitions.next().is_none());
        let batches: Vec<_> = partition.data.unwrap().try_collect().await.unwrap();
        assert_eq!(
            batches[0][ROW_ID]
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .values()
                .as_ref(),
            [11, 10]
        );

        let plan = reader.plan_partition_window(1, 1).unwrap();
        assert_eq!(plan.partition_range, 1..2);
        assert_eq!(plan.estimated_decoded_bytes, 0);
        let window = reader.read_partition_window(1, 1).await.unwrap();
        assert_eq!(window.partition_range, 1..2);
        assert_eq!(window.partitions.len(), 1);
        assert!(window.partitions[0].data.is_none());
        for (partition, budget, hint) in [(0, 0, "max_decoded_bytes"), (3, 1, "outside [0, 3)")] {
            let error = reader
                .plan_partition_window(partition, budget)
                .err()
                .unwrap();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains(hint));
        }
    }

    #[rstest]
    #[case(257, 0, 1, 2)]
    #[case(513, 0, 2, 3)]
    #[case(4093, 1, 3, 17)]
    #[tokio::test]
    async fn grouped_artifact_window_preserves_rows_and_budget(
        #[case] num_partitions: usize,
        #[case] first: u32,
        #[case] second: u32,
        #[case] next_bucket: u32,
    ) {
        let store = Arc::new(Storage::memory());
        for grouped in [false, true] {
            let root = Path::from(if grouped { "grouped" } else { "striped" });
            let mut writer = PartitionArtifactBuilder::try_new_with_store(
                store.clone(),
                root.clone(),
                num_partitions,
                2,
            )
            .unwrap();
            if grouped {
                writer = writer.with_grouped_partitions().unwrap();
            }
            // 32k+ rows force multiple flush runs, including duplicate IDs
            // and codes from separate appends.
            let ids: Vec<_> = (0..(BUCKET_BUFFER_ROWS * 3) as u64)
                .map(|i| i / 2)
                .collect();
            let base = [first, second, first, next_bucket, second, next_bucket];
            let parts: Vec<_> = (0..ids.len()).map(|i| base[i % base.len()]).collect();
            let input = encoded_batch(ids.clone(), parts.clone());
            for start in (0..ids.len()).step_by(8317) {
                writer
                    .append_batch(&input.slice(start, (ids.len() - start).min(8317)))
                    .await
                    .unwrap();
            }
            writer.finish("metadata.json", Some(3.0)).await.unwrap();

            let reader =
                PartitionArtifactShuffleReader::open(store.clone(), root, num_partitions, 2)
                    .await
                    .unwrap();
            assert_eq!(reader.total_loss(), Some(3.0));
            assert_eq!(reader.has_grouped_partitions(), grouped);
            let start = first as usize;
            let budget = 4 * 1024 * 1024;
            let plan = reader.plan_partition_window(start, budget).unwrap();
            let expected_end = if grouped {
                second as usize + 1
            } else {
                start + 1
            };
            assert_eq!(plan.partition_range, start..expected_end);
            let window = reader.read_partition_window(start, budget).await.unwrap();
            assert_eq!(window.partition_range, plan.partition_range);
            assert_eq!(window.materialized_decoded_bytes.is_some(), grouped);
            if let Some(actual) = window.materialized_decoded_bytes {
                assert!(actual > 0 && actual <= plan.estimated_decoded_bytes);
            }

            for entry in window.partitions {
                let expected: Vec<_> = ids
                    .iter()
                    .zip(&parts)
                    .filter(|(_, p)| **p == entry.partition_id as u32)
                    .map(|(&id, _)| id)
                    .collect();
                let mut output = Vec::new();
                if let Some(mut stream) = entry.data {
                    while let Some(batch) = stream.try_next().await.unwrap() {
                        let codes = batch[PQ_CODE_COLUMN].as_fixed_size_list();
                        for (i, &id) in batch[ROW_ID]
                            .as_primitive::<UInt64Type>()
                            .values()
                            .iter()
                            .enumerate()
                        {
                            let row = codes.value(i);
                            assert_eq!(
                                row.as_primitive::<UInt8Type>().values().as_ref(),
                                codes_for_row(id)
                            );
                            output.push(id);
                        }
                    }
                } else {
                    assert!(expected.is_empty());
                }
                assert_eq!(output, expected);
            }
            let constrained = reader.read_partition_window(start, 1).await.unwrap();
            assert_eq!(constrained.partition_range, start..start + 1);
            assert!(constrained.materialized_decoded_bytes.is_none());
            assert!(constrained.partitions[0].data.is_some());

            // A neighboring bucket's first partition isn't its bucket ID.
            let next = reader
                .read_partition(next_bucket as usize)
                .await
                .unwrap()
                .unwrap();
            let batches: Vec<_> = next.try_collect().await.unwrap();
            let expected: Vec<_> = ids
                .iter()
                .zip(&parts)
                .filter(|(_, p)| **p == next_bucket)
                .map(|(&id, _)| id)
                .collect();
            let rows: Vec<_> = batches
                .iter()
                .flat_map(|b| {
                    b[ROW_ID]
                        .as_primitive::<UInt64Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            assert_eq!(rows, expected);
        }
    }

    #[tokio::test]
    async fn grouped_window_charges_shared_decoded_batch_once() {
        let store = Arc::new(Storage::memory());
        let root = Path::from("shared-page");
        let mut writer =
            PartitionArtifactBuilder::try_new_with_store(store.clone(), root.clone(), 257, 2)
                .unwrap()
                .with_grouped_partitions()
                .unwrap();
        writer
            .append_batch(&encoded_batch(vec![10, 20, 11, 21], vec![0, 1, 0, 1]))
            .await
            .unwrap();
        writer.finish("metadata.json", None).await.unwrap();
        let reader = PartitionArtifactShuffleReader::open(store, root, 257, 2)
            .await
            .unwrap();
        let window = reader
            .read_partition_window(0, GROUPED_WINDOW_MAX_BYTES)
            .await
            .unwrap();
        assert_eq!(window.partition_range, 0..2);
        let charged = window.materialized_decoded_bytes.unwrap();
        let mut slices = 0;
        for entry in window.partitions {
            let batches: Vec<_> = entry.data.unwrap().try_collect().await.unwrap();
            assert_eq!(batches.len(), 1);
            assert_eq!(batches[0].num_rows(), 2);
            slices += batches[0]
                .columns()
                .iter()
                .map(|a| a.get_array_memory_size())
                .sum::<usize>();
        }
        assert!(charged > 0 && charged < slices, "{charged} vs {slices}");
    }

    #[rstest]
    #[case(1, None)]
    #[case(8, None)]
    #[case(16, Some(8 * 1024 * 1024))]
    #[case(4096, Some(512 * 1024))]
    fn grouped_file_cache_does_not_exceed_striped_default(
        #[case] num_partitions: usize,
        #[case] expected_bytes: Option<u64>,
    ) {
        let writer = PartitionArtifactBuilder::try_new_with_store(
            Arc::new(Storage::memory()),
            Path::from("grouped-cache"),
            num_partitions,
            64,
        )
        .unwrap()
        .with_grouped_partitions()
        .unwrap();
        assert_eq!(
            writer.context.grouped_layout.as_ref().unwrap().cache_bytes,
            expected_bytes
        );
    }

    async fn max_ranges_per_partition(buffer_rows: Option<usize>) -> usize {
        // Four partitions share bucket 0 of 256 buckets when num_partitions is 1024.
        let store = Arc::new(Storage::memory());
        let root = Path::from("bucket-buffer-rows");
        let mut builder =
            PartitionArtifactBuilder::try_new_with_store(store.clone(), root.clone(), 1024, 2)
                .unwrap();
        if let Some(rows) = buffer_rows {
            builder = builder
                .with_bucket_buffer_rows(NonZeroUsize::new(rows).unwrap())
                .unwrap();
        }
        let num_rows = 4096u64;
        let row_ids: Vec<u64> = (0..num_rows).collect();
        let partitions = row_ids.iter().map(|&id| (id % 4) as u32 * 256).collect();
        builder
            .append_batch(&encoded_batch(row_ids, partitions))
            .await
            .unwrap();
        builder.finish("metadata.json", None).await.unwrap();
        let mut path = root;
        path.extend(Path::parse(MANIFEST_FILE).unwrap().parts());
        let manifest: ArtifactManifest =
            serde_json::from_slice(&store.read_one_all(&path).await.unwrap()).unwrap();
        manifest
            .partitions
            .iter()
            .map(|partition| partition.ranges.len())
            .max()
            .unwrap()
    }

    #[tokio::test]
    async fn larger_bucket_buffer_gives_fewer_ranges_per_partition() {
        // 4096 rows over 4 partitions in one bucket: 1024 rows per partition.
        // A 256-row buffer flushes 16 times and yields 16 ranges per partition,
        // a 1024-row buffer yields 4, and the default holds all rows in one flush.
        let small = max_ranges_per_partition(Some(256)).await;
        let large = max_ranges_per_partition(Some(1024)).await;
        let default = max_ranges_per_partition(None).await;
        assert_eq!(small, 16);
        assert_eq!(large, 4);
        assert_eq!(default, 1);
    }

    #[tokio::test]
    async fn bucket_buffer_rows_cannot_change_after_append() {
        let mut writer = PartitionArtifactBuilder::try_new_with_store(
            Arc::new(Storage::memory()),
            Path::from("late-buffer-rows"),
            513,
            2,
        )
        .unwrap();
        writer
            .append_batch(&encoded_batch(vec![1], vec![0]))
            .await
            .unwrap();
        let Err(error) = writer.with_bucket_buffer_rows(NonZeroUsize::new(64).unwrap()) else {
            panic!("buffer rows changed")
        };
        assert!(error.to_string().contains("before appending"));
    }

    #[tokio::test]
    async fn grouped_layout_cannot_change_after_append() {
        let mut writer = PartitionArtifactBuilder::try_new_with_store(
            Arc::new(Storage::memory()),
            Path::from("late-config"),
            513,
            2,
        )
        .unwrap();
        writer
            .append_batch(&encoded_batch(vec![1], vec![0]))
            .await
            .unwrap();
        let Err(error) = writer.with_grouped_partitions() else {
            panic!("placement changed")
        };
        assert!(error.to_string().contains("before appending"));
    }

    #[tokio::test]
    async fn partition_artifact_rejects_invalid_batch_before_appending_its_rows() {
        let store = Arc::new(Storage::memory());
        let root = Path::from("invalid-batch");
        let mut builder =
            PartitionArtifactBuilder::try_new_with_store(store.clone(), root.clone(), 2, 2)
                .unwrap();
        let error = builder
            .append_batch(&encoded_batch(vec![10, 11], vec![0, 2]))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("partition id 2"));
        builder
            .append_batch(&encoded_batch(vec![12], vec![0]))
            .await
            .unwrap();
        builder.finish("metadata.json", None).await.unwrap();
        let reader = PartitionArtifactShuffleReader::open(store, root, 2, 2)
            .await
            .unwrap();
        let batches: Vec<_> = reader
            .read_partition(0)
            .await
            .unwrap()
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            batches[0][ROW_ID]
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .values()
                .as_ref(),
            [12]
        );
    }

    #[tokio::test]
    async fn partition_artifact_failed_bucket_write_cannot_publish_a_manifest() {
        let dir = tempfile::tempdir().unwrap();
        // A file where the bucket directory should be makes the actual writer fail.
        std::fs::write(dir.path().join(BUCKET_DIR), []).unwrap();
        let root = Path::from_filesystem_path(dir.path()).unwrap();
        let mut builder =
            PartitionArtifactBuilder::try_new_with_store(Arc::new(Storage::local()), root, 2, 2)
                .unwrap();
        let batch = encoded_batch(vec![10], vec![0]);
        builder.append_batch(&batch).await.unwrap();
        let error = builder.finish("metadata.json", None).await.unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        let retry = builder.finish("metadata.json", None).await.unwrap_err();
        assert!(matches!(retry, Error::InvalidInput { .. }), "{retry}");
        assert!(retry.to_string().contains("already finished or failed"));
        assert!(!dir.path().join(MANIFEST_FILE).exists());
    }

    #[tokio::test]
    async fn partition_artifact_flush_failure_wakes_a_blocked_sender() {
        let (blocked_tx, _blocked_rx) = mpsc::channel(1);
        assert!(blocked_tx.try_send((0, BucketBuffer::default())).is_ok());
        let (failed_tx, _failed_rx) = mpsc::channel(1);
        let (fail, fail_signal) = oneshot::channel();
        let mut workers = FlushWorkers {
            senders: vec![blocked_tx, failed_tx],
            tasks: JoinSet::new(),
        };
        workers.tasks.spawn(async move {
            fail_signal.await.unwrap();
            Err(Error::io("injected worker write error"))
        });
        let mut sending = Box::pin(workers.send(0, BucketBuffer::default()));
        assert!(futures::poll!(&mut sending).is_pending());
        fail.send(()).unwrap();
        let error = tokio::time::timeout(Duration::from_secs(2), sending)
            .await
            .unwrap()
            .unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(error.to_string().contains("injected worker write error"));
    }

    #[tokio::test]
    async fn partition_artifact_rejects_underreported_row_count() {
        let store = Arc::new(Storage::memory());
        let root = Path::from("underreported-rows");
        let manifest = serde_json::json!({
            "version": MANIFEST_VERSION,
            "num_partitions": 1,
            "partitions": [{
                "path": "partitions/bucket-00000.lance",
                "num_rows": 1,
                "ranges": [{"offset": 0, "num_rows": 2}]
            }]
        });
        store
            .put(
                &root.clone().join(MANIFEST_FILE),
                &serde_json::to_vec(&manifest).unwrap(),
            )
            .await
            .unwrap();
        let error = PartitionArtifactShuffleReader::open(store, root, 1, 2)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("row ranges contain 2 rows, expected 1")
        );
    }

    #[rstest]
    #[case::eight_bit(8, 3, 4, None)]
    #[case::four_bit_filtered(4, 3, 4, None)]
    #[case::partition_count_mismatch(8, 2, 4, Some("has 2 partitions, expected 3 IVF centroids"))]
    #[case::too_many_live_entries(8, 3, 7, Some("exceeding the 6 live rows"))]
    #[tokio::test]
    async fn create_ivf_pq_from_partition_artifact(
        #[case] num_bits: usize,
        #[case] artifact_partitions: usize,
        #[case] artifact_rows: usize,
        #[case] expected_error: Option<&str>,
    ) {
        let source_vectors = [
            [1.25, 0.0, 5.25, 0.0],
            [5.25, 0.0, 1.25, 0.0],
            [2.25, 0.0, 7.25, 0.0],
            [7.25, 0.0, 2.25, 0.0],
            [0.0; 4],                  // Masked by the parent validity buffer.
            [f32::NAN, 0.0, 1.0, 0.0], // Non-finite.
            [3.0, 0.0, 4.0, 0.0],      // Deleted below.
        ];
        let vectors = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            4,
            Arc::new(Float32Array::from_iter_values(
                source_vectors.into_iter().flatten(),
            )),
            Some(NullBuffer::from(vec![
                true, true, true, true, false, true, true,
            ])),
        );
        let data = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from_iter_values(0..7)) as ArrayRef,
            ),
            ("vector", Arc::new(vectors)),
        ])
        .unwrap();
        let batches = [Ok(data.slice(0, 4)), Ok(data.slice(4, 3))];
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(batches, data.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: num_bits == 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        dataset.delete("id = 6").await.unwrap();
        assert_eq!(dataset.count_deleted_rows().await.unwrap(), 1);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 6);
        let rows = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        let ids = rows["id"].as_primitive::<Int32Type>().values();
        let scanned_row_ids = rows[ROW_ID].as_primitive::<UInt64Type>().values();
        let mut eligible_row_ids = [0; 4];
        for (&id, &row_id) in ids.iter().zip(scanned_row_ids.iter()) {
            if let Some(eligible_id) = eligible_row_ids.get_mut(id as usize) {
                *eligible_id = row_id;
            }
        }

        // The first two centroids tie. Placing rows in both shows the build
        // used the artifact's assignments.
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from([vec![0.0; 8], vec![100.0; 4]].concat()),
            4,
        )
        .unwrap();
        let num_codewords = 1usize << num_bits;
        let codebook = Float32Array::from_iter_values(
            (0..2).flat_map(|_| (0..num_codewords).flat_map(|code| [code as f32, 0.0])),
        );
        let code_width = if num_bits == 4 { 1 } else { 2 };
        // For PQ4 the correct code for the query is 0x72. Swapping the
        // nibbles makes the code 0x27 from another row the exact match.
        let code_bytes: Vec<u8> = if num_bits == 4 {
            [0x51, 0x15, 0x72, 0x27]
                .into_iter()
                .cycle()
                .take(artifact_rows)
                .collect()
        } else {
            [[1, 5], [5, 1], [2, 7], [7, 2]]
                .into_iter()
                .cycle()
                .take(artifact_rows)
                .flatten()
                .collect()
        };
        let codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from(code_bytes),
            code_width as i32,
        )
        .unwrap();
        let encoded = RecordBatch::try_from_iter([
            (
                ROW_ID,
                Arc::new(UInt64Array::from_iter_values(
                    eligible_row_ids.into_iter().cycle().take(artifact_rows),
                )) as ArrayRef,
            ),
            (
                PART_ID_COLUMN,
                Arc::new(UInt32Array::from_iter_values(
                    [1, 0].into_iter().cycle().take(artifact_rows),
                )),
            ),
            (PQ_CODE_COLUMN, Arc::new(codes)),
        ])
        .unwrap();
        let artifact = tempfile::tempdir().unwrap();
        let uri = artifact.path().to_str().unwrap();
        let mut builder =
            PartitionArtifactBuilder::try_new(uri, artifact_partitions, code_width, None)
                .await
                .unwrap();
        builder.append_batch(&encoded).await.unwrap();
        builder.finish("metadata.json", None).await.unwrap();

        let mut ivf = IvfBuildParams::try_with_centroids(3, Arc::new(centroids)).unwrap();
        ivf.precomputed_partition_artifact_uri = Some(uri.to_owned());
        let pq = PQBuildParams::with_codebook(2, num_bits, Arc::new(codebook));
        let params = VectorIndexParams::with_ivf_pq_params(DistanceType::L2, ivf, pq);
        let built = dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await;
        if let Some(expected_error) = expected_error {
            let error = built.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains(expected_error), "{error}");
            assert!(dataset.load_indices().await.unwrap().is_empty());
            return;
        }
        built.unwrap();
        let indices = dataset.load_indices().await.unwrap();
        let index = dataset
            .open_vector_index("vector", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(index.ivf_model().num_partitions(), 3);
        assert_eq!(index.partition_size(2), 0);
        for (partition, expected) in [
            (0, [eligible_row_ids[1], eligible_row_ids[3]]),
            (1, [eligible_row_ids[0], eligible_row_ids[2]]),
        ] {
            let mut rows = index
                .partition_reader(partition, false, &NoOpMetricsCollector)
                .await
                .unwrap();
            let mut indexed_ids = Vec::new();
            while let Some(batch) = rows.try_next().await.unwrap() {
                indexed_ids.extend_from_slice(batch[ROW_ID].as_primitive::<UInt64Type>().values());
            }
            assert_eq!(indexed_ids, expected);
        }
        let results = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .nearest("vector", &Float32Array::from(vec![2.0, 0.0, 7.0, 0.0]), 1)
            .unwrap()
            .nprobes(3)
            .fast_search()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(results.num_rows(), 1);
        assert_eq!(results["id"].as_primitive::<Int32Type>().value(0), 2);
        // The quantized reconstruction matches exactly. Its original vector
        // is offset from the query, so a flat re-score would be nonzero.
        assert_eq!(
            results[DIST_COL].as_primitive::<Float32Type>().value(0),
            0.0
        );
    }

    #[rstest]
    #[case(false)]
    #[case(true)]
    #[tokio::test]
    async fn create_ivf_pq_from_multivector_partition_artifact(#[case] grouped: bool) {
        // With 257 partitions the grouped writer places partitions 0 and 1
        // in one file, so the full build exercises a materialized window.
        let num_partitions = if grouped { 257 } else { 2 };
        let centroids = Arc::new(
            FixedSizeListArray::try_new_from_values(
                Float32Array::from(vec![1.0, 0.0, 0.0, 1.0]),
                2,
            )
            .unwrap(),
        );
        let vectors = ListArray::new(
            Arc::new(Field::new("item", centroids.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 2].into()),
            centroids.clone(),
            None,
        );
        let data = RecordBatch::try_from_iter([("vector", Arc::new(vectors) as ArrayRef)]).unwrap();
        let schema = data.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.count_rows(None).await.unwrap(), 1);
        let rows = dataset.scan().with_row_id().try_into_batch().await.unwrap();
        let row_id = rows[ROW_ID].as_primitive::<UInt64Type>().value(0);
        let encoded = encoded_batch(vec![row_id, row_id], vec![0, 1]);
        let artifact = tempfile::tempdir().unwrap();
        let uri = artifact.path().to_str().unwrap();
        let mut builder = PartitionArtifactBuilder::try_new(uri, num_partitions, 2, None)
            .await
            .unwrap();
        if grouped {
            builder = builder.with_grouped_partitions().unwrap();
        }
        builder.append_batch(&encoded).await.unwrap();
        builder.finish("metadata.json", None).await.unwrap();

        let centroids = if grouped {
            Arc::new(
                FixedSizeListArray::try_new_from_values(
                    Float32Array::from_iter_values(
                        [1.0, 0.0, 0.0, 1.0]
                            .into_iter()
                            .chain((2..num_partitions).flat_map(|_| [1.0, 0.0])),
                    ),
                    2,
                )
                .unwrap(),
            )
        } else {
            centroids
        };
        let mut ivf = IvfBuildParams::try_with_centroids(num_partitions, centroids).unwrap();
        ivf.precomputed_partition_artifact_uri = Some(uri.to_owned());
        let pq =
            PQBuildParams::with_codebook(2, 8, Arc::new(Float32Array::from(vec![0.0; 256 * 2])));
        let params = VectorIndexParams::with_ivf_pq_params(DistanceType::Cosine, ivf, pq);
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
        let indices = dataset.load_indices().await.unwrap();
        let index = dataset
            .open_vector_index("vector", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(index.ivf_model().num_partitions(), num_partitions);
        for partition in 2..num_partitions {
            assert_eq!(index.partition_size(partition), 0);
        }
        for partition in 0..2 {
            assert_eq!(index.partition_size(partition), 1);
            let mut rows = index
                .partition_reader(partition, false, &NoOpMetricsCollector)
                .await
                .unwrap();
            let row = rows.try_next().await.unwrap().unwrap();
            assert_eq!(
                row[ROW_ID].as_primitive::<UInt64Type>().values().as_ref(),
                [row_id]
            );
        }
    }

    #[tokio::test]
    async fn test_partition_artifact_reader_respects_byte_bounded_batch_cap() {
        // At 512B PQ code width + 8B row_id = 520 B/row:
        // Under 384 MiB cgroup -> target 6 MiB -> <= 12,096 rows (strictly < BUCKET_BUFFER_ROWS=32,768).
        let cap_384m = partition_artifact_read_batch_rows(512, Some(384 * 1024 * 1024));
        assert!(
            cap_384m < BUCKET_BUFFER_ROWS as u32 && cap_384m as usize * 520 <= 6 * 1024 * 1024,
            "unexpected 384 MiB cap: {cap_384m}"
        );
        let cap_uncapped = partition_artifact_read_batch_rows(512, None);
        assert!(
            cap_uncapped < BUCKET_BUFFER_ROWS as u32
                && cap_uncapped as usize * 520 <= 8 * 1024 * 1024,
            "unexpected uncapped cap: {cap_uncapped}"
        );

        // Write 20,000 wide (512B) PQ rows into partition 0 and assert the reader
        // never emits a batch larger than the byte-derived cap.
        let code_width = 512usize;
        let num_rows = 20_000usize;
        let artifact = tempfile::tempdir().unwrap();
        let uri = artifact.path().to_str().unwrap();
        let mut builder = PartitionArtifactBuilder::try_new(uri, 1, code_width, None)
            .await
            .unwrap();
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, false),
            Field::new(PART_ID_COLUMN, DataType::UInt32, false),
            Field::new(
                PQ_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    code_width as i32,
                ),
                true,
            ),
        ]));
        let row_ids = UInt64Array::from_iter_values(0..num_rows as u64);
        let part_ids = UInt32Array::from(vec![0u32; num_rows]);
        let codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from(vec![3u8; num_rows * code_width]),
            code_width as i32,
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(row_ids), Arc::new(part_ids), Arc::new(codes)],
        )
        .unwrap();
        builder.append_batch(&batch).await.unwrap();
        builder.finish("metadata.json", None).await.unwrap();

        let reader = PartitionArtifactShuffleReader::try_open(
            Arc::new(lance_io::storage::StorageRegistry::default()),
            uri,
            None,
            1,
            code_width as i32,
        )
        .await
        .unwrap();
        let mut stream = reader.read_partition(0).await.unwrap().unwrap();
        let mut max_batch_rows = 0usize;
        let mut total_rows = 0usize;
        while let Some(b) = stream.try_next().await.unwrap() {
            max_batch_rows = max_batch_rows.max(b.num_rows());
            total_rows += b.num_rows();
        }
        assert_eq!(total_rows, num_rows);
        let expected_cap = partition_artifact_read_batch_rows(
            code_width,
            lance_core::memory::cgroup_memory_limit_bytes(),
        ) as usize;
        assert!(
            max_batch_rows <= expected_cap,
            "PartitionArtifactShuffleReader emitted {max_batch_rows} rows, exceeding cap {expected_cap}"
        );
    }

    #[tokio::test]
    async fn test_partition_artifact_read_partition_bounded_parity() {
        use datafusion::execution::memory_pool::MemoryPool;
        use lance_index::vector::v3::shuffler::memory::{BoundedReadBudget, MemoryPoolBroker};

        use crate::index::vector::builder::memory_pool::NoGrowMemoryPool;

        let code_width = 64usize;
        let num_rows = 2_000usize;
        let artifact = tempfile::tempdir().unwrap();
        let uri = artifact.path().to_str().unwrap();
        let mut builder = PartitionArtifactBuilder::try_new(uri, 2, code_width, None)
            .await
            .unwrap();
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, false),
            Field::new(PART_ID_COLUMN, DataType::UInt32, false),
            Field::new(
                PQ_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    code_width as i32,
                ),
                true,
            ),
        ]));
        let row_ids = UInt64Array::from_iter_values(0..num_rows as u64);
        let part_ids = UInt32Array::from_iter_values((0..num_rows).map(|r| (r % 2) as u32));
        let codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from_iter_values((0..(num_rows * code_width)).map(|i| (i % 251) as u8)),
            code_width as i32,
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(row_ids), Arc::new(part_ids), Arc::new(codes)],
        )
        .unwrap();
        builder.append_batch(&batch).await.unwrap();
        builder.finish("metadata.json", None).await.unwrap();

        let reader = PartitionArtifactShuffleReader::try_open(
            Arc::new(lance_io::storage::StorageRegistry::default()),
            uri,
            None,
            2,
            code_width as i32,
        )
        .await
        .unwrap();

        let pool = NoGrowMemoryPool::new(16 * 1024);
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
        let broker = MemoryPoolBroker::new(Arc::clone(&pool_dyn), "test_artifact_bounded");

        for pid in 0..2 {
            let expected: Vec<RecordBatch> = reader
                .read_partition(pid)
                .await
                .unwrap()
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let expected_ids: Vec<u64> = expected
                .iter()
                .flat_map(|b| {
                    b[ROW_ID]
                        .as_primitive::<UInt64Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            for budget in [
                BoundedReadBudget::Dynamic {
                    broker: Arc::clone(&broker),
                },
                BoundedReadBudget::PreReserved { budget_bytes: 8192 },
            ] {
                let actual: Vec<RecordBatch> = reader
                    .read_partition_bounded(pid, budget)
                    .await
                    .unwrap()
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                let actual_ids: Vec<u64> = actual
                    .iter()
                    .flat_map(|b| {
                        b[ROW_ID]
                            .as_primitive::<UInt64Type>()
                            .values()
                            .iter()
                            .copied()
                    })
                    .collect();
                assert_eq!(actual_ids, expected_ids, "partition {pid}");
            }
        }
        assert!(pool.peak_reserved() <= 16 * 1024);
        drop(broker);
        assert_eq!(pool.reserved(), 0);
    }
}
