// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shuffler is a component that takes a stream of record batches and shuffles them into
//! the corresponding IVF partitions.

use std::env::VarError;
use std::ops::Range;
use std::sync::{Arc, LazyLock};

use arrow::{array::AsArray, compute::sort_to_indices};
use arrow_array::{Array, RecordBatch, UInt32Array, UInt64Array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use futures::{future::try_join_all, prelude::*};
use lance_arrow::{DataTypeExt, RecordBatchExt, SchemaExt, interleave_batches};
use lance_core::{
    Error, Result,
    cache::LanceCache,
    utils::parse::str_is_truthy,
    utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu},
};
use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_file::version::ConcreteFileVersion;
use lance_file::versions;
use lance_file::writer::FileWriterOptions;
use lance_io::storage::Path;
use lance_io::{
    ReadBatchParams,
    scheduler::{ScanScheduler, SchedulerConfig},
    spill::SpillStore,
    storage::Storage,
    stream::{RecordBatchStream, RecordBatchStreamAdapter},
    utils::CachedFileSize,
};

use crate::vector::{LOSS_METADATA_KEY, PART_ID_COLUMN};

mod files;
use files::{ShuffleFile, ShuffleFiles};

#[doc(hidden)]
pub mod memory;

/// Target decoded size for a contiguous shuffle partition window.
pub const DEFAULT_PARTITION_WINDOW_BYTES: usize = 128 * 1024 * 1024;

const DEFAULT_SHUFFLE_READ_BATCH_BYTES: usize = 8 * 1024 * 1024;
const MIN_CONSTRAINED_SHUFFLE_READ_BATCH_BYTES: usize = 1024 * 1024;
const DEFAULT_SHUFFLE_READ_AHEAD: u32 = 4;

/// Compute byte-bounded `(batch_rows, batch_readahead)` for streaming a shuffle
/// partition before decoder allocation.
///
/// Under constrained cgroups (`< 2 GiB`), targets `(limit / 64).clamp(1 MiB, 8 MiB)`
/// with `readahead = 1`. On larger or uncapped hosts, targets `8 MiB` per
/// decoded batch with `readahead = 4` so streaming singletons never demand a
/// whole-partition Arrow allocation.
#[doc(hidden)]
pub fn shuffle_read_batch_rows_and_readahead(
    row_bytes: usize,
    memory_limit: Option<u64>,
) -> (u32, u32) {
    let (target_bytes, readahead) =
        match lance_core::memory::constrained_cgroup_limit_bytes(memory_limit) {
            Some(limit) => (
                (limit / 64).clamp(
                    MIN_CONSTRAINED_SHUFFLE_READ_BATCH_BYTES as u64,
                    DEFAULT_SHUFFLE_READ_BATCH_BYTES as u64,
                ) as usize,
                1,
            ),
            None => (DEFAULT_SHUFFLE_READ_BATCH_BYTES, DEFAULT_SHUFFLE_READ_AHEAD),
        };
    let raw_rows = (target_bytes / row_bytes.max(1)).max(1);
    let rows = if raw_rows >= 32 {
        (raw_rows / 32) * 32
    } else {
        raw_rows
    };
    (u32::try_from(rows).unwrap_or(u32::MAX), readahead)
}

/// One partition returned by [`ShuffleReader::read_partition_window`].
pub struct ShufflePartition {
    /// Zero-based IVF partition identifier.
    pub partition_id: usize,
    /// Partition rows, or `None` when the partition is empty.
    pub data: Option<Box<dyn RecordBatchStream + Unpin + 'static>>,
}

/// A contiguous range of shuffled partitions read as one I/O window.
pub struct ShufflePartitionWindow {
    /// Half-open range covered by `partitions`.
    pub partition_range: Range<usize>,
    /// One entry per partition in `partition_range`, including empty ones.
    pub partitions: Vec<ShufflePartition>,
    /// Decoded bytes already materialized by the reader, counted once per
    /// backing Arrow allocation. `None` means the returned streams are lazy.
    pub materialized_decoded_bytes: Option<usize>,
}

/// Metadata-only plan for a contiguous shuffle partition window.
pub struct ShufflePartitionWindowPlan {
    /// Half-open partition range that the subsequent read will return.
    pub partition_range: Range<usize>,
    /// Conservative decoded-memory admission charge for the read.
    pub estimated_decoded_bytes: usize,
}

#[lance_derive::async_trait]
/// A reader that can read the shuffled partitions.
pub trait ShuffleReader: Send + Sync {
    /// Read a partition by partition_id
    /// will return Ok(None) if partition_size is 0
    /// check reader.partition_size(partition_id) before calling this function
    async fn read_partition(
        &self,
        partition_id: usize,
    ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>>;

    /// Read a partition in sequential budget-bounded physical range chunks so
    /// decoder scheduling never exceeds the active `MemoryPool` budget.
    #[doc(hidden)]
    async fn read_partition_bounded(
        &self,
        partition_id: usize,
        _budget: memory::BoundedReadBudget,
    ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
        self.read_partition(partition_id).await
    }

    /// Plan a partition window without reading or decoding partition data.
    ///
    /// Readers without a decoded-size estimate use an oversized admission
    /// charge for non-empty partitions so the read runs exclusively.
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
        let end = start_partition_id.checked_add(1).ok_or_else(|| {
            Error::invalid_input(format!(
                "start_partition_id={} cannot be advanced",
                start_partition_id
            ))
        })?;
        let partition_rows = self.partition_size(start_partition_id)?;
        Ok(ShufflePartitionWindowPlan {
            partition_range: start_partition_id..end,
            estimated_decoded_bytes: if partition_rows == 0 { 0 } else { usize::MAX },
        })
    }

    /// Read a contiguous partition window starting at `start_partition_id`.
    ///
    /// Readers that cannot coalesce adjacent partitions return a singleton
    /// window. The byte budget is a decoded-memory target, not an encoded I/O
    /// size. A partition larger than the budget is returned as a singleton.
    async fn read_partition_window(
        &self,
        start_partition_id: usize,
        max_decoded_bytes: usize,
    ) -> Result<ShufflePartitionWindow> {
        if max_decoded_bytes == 0 {
            return Err(Error::invalid_input(
                "max_decoded_bytes must be greater than 0",
            ));
        }
        let end = start_partition_id.checked_add(1).ok_or_else(|| {
            Error::invalid_input(format!(
                "start_partition_id={} cannot be advanced",
                start_partition_id
            ))
        })?;
        let data = if self.partition_size(start_partition_id)? == 0 {
            None
        } else {
            self.read_partition(start_partition_id).await?
        };
        Ok(ShufflePartitionWindow {
            partition_range: start_partition_id..end,
            partitions: vec![ShufflePartition {
                partition_id: start_partition_id,
                data,
            }],
            materialized_decoded_bytes: None,
        })
    }

    /// Get the size of the partition by partition_id
    fn partition_size(&self, partition_id: usize) -> Result<usize>;

    /// Get the total loss,
    /// if the loss is not available, return None,
    /// in such case, the caller should sum up the losses from each batch's metadata.
    /// Must be called after all partitions are read.
    fn total_loss(&self) -> Option<f64>;
}

#[lance_derive::async_trait]
/// A shuffler that can shuffle the incoming stream of record batches into IVF partitions.
/// Returns a IvfShuffleReader that can be used to read the shuffled partitions.
pub trait Shuffler: Send + Sync {
    /// Shuffle the incoming stream of record batches into IVF partitions.
    /// Returns a IvfShuffleReader that can be used to read the shuffled partitions.
    async fn shuffle(
        &self,
        data: Box<dyn RecordBatchStream + Unpin + 'static>,
    ) -> Result<Box<dyn ShuffleReader>>;

    /// Use the session's scratch storage for shuffle files when available.
    /// Shufflers that manage their own storage keep using [`Self::shuffle`].
    ///
    /// ```
    /// # use lance_index::vector::v3::shuffler::Shuffler;
    /// # use lance_io::{spill::LocalSpillStore, stream::RecordBatchStream};
    /// # async fn example(shuffler: &dyn Shuffler, data: Box<dyn RecordBatchStream + Unpin>) -> lance_core::Result<()> {
    /// let store = LocalSpillStore::with_cap(1 << 30)?;
    /// let reader = shuffler.shuffle_with_spill_store(data, Some(&store)).await?;
    /// # Ok(())
    /// # }
    /// ```
    async fn shuffle_with_spill_store(
        &self,
        data: Box<dyn RecordBatchStream + Unpin + 'static>,
        _store: Option<&dyn SpillStore>,
    ) -> Result<Box<dyn ShuffleReader>> {
        self.shuffle(data).await
    }

    /// Shuffle using both an optional session scratch `SpillStore` and an
    /// optional DataFusion `MemoryPool` for spill-on-`try_grow`-error and
    /// pool-derived batch sizing.
    #[doc(hidden)]
    async fn shuffle_with_spill_store_and_memory_pool(
        &self,
        data: Box<dyn RecordBatchStream + Unpin + 'static>,
        store: Option<&dyn SpillStore>,
        _memory_pool: Option<Arc<dyn MemoryPool>>,
    ) -> Result<Box<dyn ShuffleReader>> {
        self.shuffle_with_spill_store(data, store).await
    }
}

/// Where a shuffler writes its partition files, and who removes them afterwards.
///
/// The owning variants pair the directory with its guard in one place so the two
/// cannot drift apart: a shuffler cannot be handed a guard for some directory
/// other than the one it writes into.
enum ScratchDir {
    /// The caller owns `output_dir` and cleans it up, e.g. a subdirectory of a
    /// larger staging area.
    CallerOwned(Path),
    /// The shuffler owns an already-created directory (used by ownership lifetime tests).
    #[cfg(test)]
    ShufflerOwned {
        output_dir: Path,
        guard: Arc<tempfile::TempDir>,
    },
    /// Create a temporary directory lazily only if a path-based shuffle runs
    /// (`spill_store` is `None`). SpillStore-backed shuffles never touch `/tmp`.
    LazyTemp,
}

impl ScratchDir {
    /// Take ownership of `scratch`, deriving the output path from it.
    #[cfg(test)]
    fn owning(scratch: Arc<tempfile::TempDir>) -> Result<Self> {
        Ok(Self::ShufflerOwned {
            output_dir: Path::from_filesystem_path(scratch.path())?,
            guard: scratch,
        })
    }

    /// Resolve a filesystem path and optional ownership guard for path-based
    /// shuffles (`spill_store` is `None`).
    fn resolve_for_path_shuffle(&self) -> Result<(Path, Option<Arc<tempfile::TempDir>>)> {
        match self {
            Self::CallerOwned(output_dir) => Ok((output_dir.clone(), None)),
            #[cfg(test)]
            Self::ShufflerOwned { output_dir, guard } => {
                Ok((output_dir.clone(), Some(guard.clone())))
            }
            Self::LazyTemp => {
                let scratch_dir = tempfile::TempDir::new().map_err(|e| {
                    Error::io(format!(
                        "failed to create a shuffle scratch directory under {}: {}",
                        std::env::temp_dir().display(),
                        e
                    ))
                })?;
                let guard = Arc::new(scratch_dir);
                let output_dir = Path::from_filesystem_path(guard.path())?;
                Ok((output_dir, Some(guard)))
            }
        }
    }

    /// Logical path prefix for diagnostics when backed by a `SpillStore` (never
    /// creates a directory on disk).
    fn diagnostic_dir(&self) -> Path {
        match self {
            Self::CallerOwned(output_dir) => output_dir.clone(),
            #[cfg(test)]
            Self::ShufflerOwned { output_dir, .. } => output_dir.clone(),
            Self::LazyTemp => Path::from("spill"),
        }
    }
}

pub struct IvfShuffler {
    storage: Arc<Storage>,
    scratch: ScratchDir,
    num_partitions: usize,
    format_version: ConcreteFileVersion,
    memory_pool: Option<Arc<dyn MemoryPool>>,

    progress: Arc<dyn crate::progress::IndexBuildProgress>,
}

impl IvfShuffler {
    pub fn new(output_dir: Path, num_partitions: usize) -> Self {
        Self::new_in(ScratchDir::CallerOwned(output_dir), num_partitions)
    }

    fn new_in(scratch: ScratchDir, num_partitions: usize) -> Self {
        Self {
            storage: Arc::new(Storage::local()),
            scratch,
            num_partitions,
            format_version: ConcreteFileVersion::V2_0,
            memory_pool: None,
            progress: crate::progress::noop_progress(),
        }
    }

    pub fn with_format_version(mut self, format_version: ConcreteFileVersion) -> Self {
        self.format_version = format_version;
        self
    }

    pub fn with_progress(mut self, progress: Arc<dyn crate::progress::IndexBuildProgress>) -> Self {
        self.progress = progress;
        self
    }

    #[doc(hidden)]
    pub fn with_memory_pool(mut self, memory_pool: Arc<dyn MemoryPool>) -> Self {
        self.memory_pool = Some(memory_pool);
        self
    }
}

#[lance_derive::async_trait]
impl Shuffler for IvfShuffler {
    async fn shuffle(
        &self,
        data: Box<dyn RecordBatchStream + Unpin + 'static>,
    ) -> Result<Box<dyn ShuffleReader>> {
        self.shuffle_with_spill_store(data, None).await
    }

    async fn shuffle_with_spill_store(
        &self,
        data: Box<dyn RecordBatchStream + Unpin + 'static>,
        spill_store: Option<&dyn SpillStore>,
    ) -> Result<Box<dyn ShuffleReader>> {
        self.shuffle_with_spill_store_and_memory_pool(data, spill_store, self.memory_pool.clone())
            .await
    }

    async fn shuffle_with_spill_store_and_memory_pool(
        &self,
        data: Box<dyn RecordBatchStream + Unpin + 'static>,
        spill_store: Option<&dyn SpillStore>,
        memory_pool: Option<Arc<dyn MemoryPool>>,
    ) -> Result<Box<dyn ShuffleReader>> {
        let num_partitions = self.num_partitions;
        let mut partition_sizes = vec![0; num_partitions];
        let schema = Arc::new(data.schema().without_column(PART_ID_COLUMN));
        let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref())?;
        let estimated_row_bytes = estimate_decoded_row_bytes(&schema)?;

        let pool = memory_pool
            .or_else(|| self.memory_pool.clone())
            .unwrap_or_else(|| {
                memory::default_vector_build_memory_pool(memory::effective_memory_limit_bytes())
            });
        let effective_limit = memory::min_some_u64(
            lance_core::memory::cgroup_memory_limit_bytes(),
            memory::finite_pool_limit_u64(pool.as_ref()),
        );
        let sort_parallelism =
            if lance_core::memory::constrained_cgroup_limit_bytes(effective_limit).is_some() {
                1
            } else {
                get_num_compute_intensive_cpus()
            };
        let broker = memory::MemoryPoolBroker::new(pool, "IvfShuffler");

        let (output_dir, scratch_guard) = if spill_store.is_some() {
            (self.scratch.diagnostic_dir(), None)
        } else {
            self.scratch.resolve_for_path_shuffle()?
        };

        let mut spill_files: Option<Vec<Option<ShuffleFile>>> = if spill_store.is_some() {
            Some((0..num_partitions).map(|_| None).collect())
        } else {
            None
        };

        let mut writers: Vec<Option<lance_file::writer::FileWriter>> = if spill_store.is_some() {
            // Allocate partition spills lazily so empty partitions create zero
            // files and zero file descriptors.
            (0..num_partitions).map(|_| None).collect()
        } else {
            stream::iter(0..num_partitions)
                .map(|partition_id| {
                    let part_path = output_dir
                        .clone()
                        .join(format!("ivf_{}.lance", partition_id));
                    let spill_path = output_dir
                        .clone()
                        .join(format!("ivf_{}.spill", partition_id));
                    let storage = self.storage.clone();
                    let lance_schema = lance_schema.clone();
                    let format_version = self.format_version;
                    async move {
                        let writer = storage.create(&part_path).await?;
                        let file_writer = versions::create_writer(
                            format_version,
                            writer,
                            lance_schema,
                            FileWriterOptions::default(),
                        )?
                        .with_page_metadata_spill(storage.clone(), spill_path);
                        Result::Ok(Some(file_writer))
                    }
                })
                .buffered(self.storage.io_parallelism())
                .try_collect::<Vec<_>>()
                .await?
        };

        let mut parallel_sort_stream = data
            .map(|batch| {
                let broker = broker.clone();
                async move {
                    let batch = batch?;
                    let loss = batch
                        .metadata()
                        .get(LOSS_METADATA_KEY)
                        .map(|s| s.parse::<f64>().unwrap_or_default())
                        .unwrap_or_default();
                    if batch.num_rows() == 0 {
                        return Ok::<
                            (Vec<Vec<RecordBatch>>, f64, Arc<memory::MemoryPoolLease>),
                            Error,
                        >((
                            vec![Vec::new(); num_partitions],
                            loss,
                            Arc::new(broker.empty_lease()),
                        ));
                    }
                    let sort_bytes = batch
                        .get_array_memory_size()
                        .saturating_mul(2)
                        .saturating_add(
                            batch.num_rows().saturating_mul(std::mem::size_of::<u32>()),
                        );
                    let lease = Arc::new(broker.try_acquire(sort_bytes)?);
                    let lease_for_cpu = Arc::clone(&lease);
                    let partition_buffers = spawn_cpu(move || {
                        let _cpu_lease = lease_for_cpu;

                        let part_ids: &UInt32Array = batch[PART_ID_COLUMN].as_primitive();

                        let indices = sort_to_indices(&part_ids, None, None)?;
                        let batch = batch.take(&indices)?;

                        let part_ids: &UInt32Array = batch[PART_ID_COLUMN].as_primitive();
                        let batch = batch.drop_column(PART_ID_COLUMN)?;

                        let mut partition_buffers = vec![Vec::new(); num_partitions];

                        let mut start = 0;
                        while start < batch.num_rows() {
                            let part_id: u32 = part_ids.value(start);
                            let mut end = start + 1;
                            while end < batch.num_rows() && part_ids.value(end) == part_id {
                                end += 1;
                            }

                            let part_batches = &mut partition_buffers[part_id as usize];
                            part_batches.push(batch.slice(start, end - start));
                            start = end;
                        }

                        Ok::<Vec<Vec<RecordBatch>>, Error>(partition_buffers)
                    })
                    .await?;
                    Ok::<(Vec<Vec<RecordBatch>>, f64, Arc<memory::MemoryPoolLease>), Error>((
                        partition_buffers,
                        loss,
                        lease,
                    ))
                }
            })
            .buffered(sort_parallelism);

        let mut total_loss = 0.0;
        let mut num_rows = 0u64;
        while let Some(shuffled) = parallel_sort_stream.next().await {
            let (shuffled, loss, _batch_lease) = shuffled?;
            total_loss += loss;

            if let Some(store) = spill_store {
                let files = spill_files
                    .as_mut()
                    .expect("spill_files initialized when spill_store is Some");
                for (part_id, batches) in shuffled.iter().enumerate() {
                    if batches.is_empty() {
                        continue;
                    }
                    if writers[part_id].is_none() {
                        let mut sf = ShuffleFile::new(
                            output_dir.clone().join(format!("ivf_{}.lance", part_id)),
                        );
                        let object_writer = sf.create(&self.storage, Some(store)).await?;
                        let file_writer = versions::create_writer(
                            self.format_version,
                            object_writer,
                            lance_schema.clone(),
                            FileWriterOptions::default(),
                        )?;
                        files[part_id] = Some(sf);
                        writers[part_id] = Some(file_writer);
                    }
                    let writer = writers[part_id]
                        .as_mut()
                        .expect("partition writer initialized above");
                    let rows = batches.iter().map(|b| b.num_rows()).sum::<usize>();
                    partition_sizes[part_id] += rows;
                    num_rows += rows as u64;
                    writer.write_batches(batches.iter()).await?;
                    writer.spill_page_metadata_if_needed(store).await?;
                }
            } else {
                let mut futs = Vec::new();
                for (part_id, (writer_opt, batches)) in
                    writers.iter_mut().zip(shuffled.iter()).enumerate()
                {
                    if !batches.is_empty() {
                        let rows = batches.iter().map(|b| b.num_rows()).sum::<usize>();
                        partition_sizes[part_id] += rows;
                        num_rows += rows as u64;
                        let writer = writer_opt
                            .as_mut()
                            .expect("path-based partition writer initialized upfront");
                        futs.push(writer.write_batches(batches.iter()));
                    }
                }
                try_join_all(futs).await?;
            }

            self.progress.stage_progress("shuffle", num_rows).await?;
        }

        // Finish and drop all active writers before constructing the reader so
        // every Spill handle satisfies write-before-read.
        for mut writer in writers.into_iter().flatten() {
            writer.finish().await?;
        }

        drop(parallel_sort_stream);
        drop(broker);

        let mut reader = IvfShufflerReader::new(
            self.storage.clone(),
            output_dir,
            partition_sizes,
            total_loss,
        )
        .with_estimated_row_bytes(estimated_row_bytes)
        .with_memory_limit(effective_limit)
        .with_scratch_dir_guard(scratch_guard);
        if let Some(files) = spill_files {
            reader = reader.with_spill_files(files, schema);
        }
        Ok(Box::new(reader))
    }
}

pub struct IvfShufflerReader {
    scheduler: Arc<ScanScheduler>,
    output_dir: Path,
    files: Option<Vec<Option<ShuffleFile>>>,
    empty_schema: Option<Arc<Schema>>,
    partition_sizes: Vec<usize>,
    estimated_row_bytes: Option<usize>,
    memory_limit: Option<u64>,
    loss: f64,
    /// Keeps an owned scratch directory alive for as long as this reader can read
    /// from it. `None` when the directory is owned elsewhere.
    ///
    /// No field of this reader holds an open handle inside the directory: the
    /// partition handles live in the streams `read_partition` returns. On Windows
    /// those streams have to be dropped as well before the directory can go.
    _scratch_dir_guard: Option<Arc<tempfile::TempDir>>,
}

impl IvfShufflerReader {
    pub fn new(
        storage: Arc<Storage>,
        output_dir: Path,
        partition_sizes: Vec<usize>,
        loss: f64,
    ) -> Self {
        let scheduler_config = SchedulerConfig::max_bandwidth(&storage);
        let scheduler = ScanScheduler::new(storage, scheduler_config);
        Self {
            scheduler,
            output_dir,
            files: None,
            empty_schema: None,
            partition_sizes,
            estimated_row_bytes: None,
            memory_limit: None,
            loss,
            _scratch_dir_guard: None,
        }
    }

    fn with_spill_files(
        mut self,
        files: Vec<Option<ShuffleFile>>,
        empty_schema: Arc<Schema>,
    ) -> Self {
        self.files = Some(files);
        self.empty_schema = Some(empty_schema);
        self
    }

    /// Tie the lifetime of an owned scratch directory to this reader. Pass `None`
    /// when the directory is owned elsewhere.
    fn with_scratch_dir_guard(mut self, guard: Option<Arc<tempfile::TempDir>>) -> Self {
        self._scratch_dir_guard = guard;
        self
    }

    fn with_estimated_row_bytes(mut self, estimated_row_bytes: usize) -> Self {
        self.estimated_row_bytes = Some(estimated_row_bytes);
        self
    }

    fn with_memory_limit(mut self, memory_limit: Option<u64>) -> Self {
        self.memory_limit = memory_limit;
        self
    }

    fn effective_memory_limit(&self) -> Option<u64> {
        memory::min_some_u64(
            lance_core::memory::cgroup_memory_limit_bytes(),
            self.memory_limit,
        )
    }

    async fn open_partition_reader(&self, partition_id: usize) -> Result<Option<FileReader>> {
        if let Some(files) = &self.files {
            match &files[partition_id] {
                Some(file) => Ok(Some(file.open(&self.scheduler).await?)),
                None => Ok(None),
            }
        } else {
            let partition_path = self
                .output_dir
                .clone()
                .join(format!("ivf_{}.lance", partition_id));

            Ok(Some(
                FileReader::try_open(
                    self.scheduler
                        .open_file(&partition_path, &CachedFileSize::unknown())
                        .await?,
                    None,
                    Arc::<DecoderPlugins>::default(),
                    &LanceCache::no_cache(),
                    FileReaderOptions::default(),
                )
                .await?,
            ))
        }
    }
}

#[lance_derive::async_trait]
impl ShuffleReader for IvfShufflerReader {
    async fn read_partition(
        &self,
        partition_id: usize,
    ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
        if partition_id >= self.partition_sizes.len() {
            return Ok(None);
        }

        let Some(reader) = self.open_partition_reader(partition_id).await? else {
            let schema = self
                .empty_schema
                .clone()
                .ok_or_else(|| Error::internal("missing schema for empty partition"))?;
            return Ok(Some(Box::new(RecordBatchStreamAdapter::new(
                schema,
                stream::empty(),
            ))));
        };
        let schema: Schema = reader.schema().as_ref().into();
        let row_bytes = self
            .estimated_row_bytes
            .unwrap_or(estimate_decoded_row_bytes(&schema)?);
        let (batch_rows, batch_readahead) =
            shuffle_read_batch_rows_and_readahead(row_bytes, self.effective_memory_limit());
        let stream = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                batch_rows,
                batch_readahead,
                FilterExpression::no_filter(),
            )
            .await?;
        Ok(Some(Box::new(RecordBatchStreamAdapter::new(
            Arc::new(schema),
            stream,
        ))))
    }

    async fn read_partition_bounded(
        &self,
        partition_id: usize,
        budget: memory::BoundedReadBudget,
    ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
        if partition_id >= self.partition_sizes.len() || self.partition_sizes[partition_id] == 0 {
            return Ok(None);
        }

        let Some(reader) = self.open_partition_reader(partition_id).await? else {
            let schema = self
                .empty_schema
                .clone()
                .ok_or_else(|| Error::internal("missing schema for empty partition"))?;
            return Ok(Some(Box::new(RecordBatchStreamAdapter::new(
                schema,
                stream::empty(),
            ))));
        };
        let total_rows = reader.num_rows();
        let schema: Schema = reader.schema().as_ref().into();
        let row_bytes = self
            .estimated_row_bytes
            .unwrap_or(estimate_decoded_row_bytes(&schema)?);
        Ok(Some(memory::stream_ranges_bounded(
            reader,
            Arc::new(schema),
            vec![0..total_rows],
            row_bytes,
            None,
            self.effective_memory_limit(),
            budget,
        )?))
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
        let Some(&partition_rows) = self.partition_sizes.get(start_partition_id) else {
            return Err(Error::invalid_input(format!(
                "start_partition_id={} is out of range [0, {})",
                start_partition_id,
                self.partition_sizes.len()
            )));
        };
        let end_partition_id = start_partition_id.checked_add(1).ok_or_else(|| {
            Error::invalid_input(format!(
                "start_partition_id={} cannot be advanced",
                start_partition_id
            ))
        })?;
        let estimated_decoded_bytes = match (partition_rows, self.estimated_row_bytes) {
            (0, _) => 0,
            (_, Some(estimated_row_bytes)) => {
                conservative_partition_admission_bytes(partition_rows, estimated_row_bytes)?
            }
            (_, None) => usize::MAX,
        };
        Ok(ShufflePartitionWindowPlan {
            partition_range: start_partition_id..end_partition_id,
            estimated_decoded_bytes,
        })
    }

    fn partition_size(&self, partition_id: usize) -> Result<usize> {
        Ok(self.partition_sizes.get(partition_id).copied().unwrap_or(0))
    }

    fn total_loss(&self) -> Option<f64> {
        Some(self.loss)
    }
}

pub struct EmptyReader;

#[lance_derive::async_trait]
impl ShuffleReader for EmptyReader {
    async fn read_partition(
        &self,
        _partition_id: usize,
    ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
        Ok(None)
    }

    fn partition_size(&self, _partition_id: usize) -> Result<usize> {
        Ok(0)
    }

    fn total_loss(&self) -> Option<f64> {
        None
    }
}

/// Create an IVF shuffler. Uses [`TwoFileShuffler`] by default, which writes
/// all data to just two files (data + offsets) instead of one file per partition.
/// Set `LANCE_LEGACY_SHUFFLER=1` to fall back to [`IvfShuffler`], which opens
/// one file per partition.
///
/// An optional `progress` callback can be provided to receive shuffle progress
/// updates.
pub fn create_ivf_shuffler(
    output_dir: Path,
    num_partitions: usize,
    format_version: ConcreteFileVersion,
    progress: Option<Arc<dyn crate::progress::IndexBuildProgress>>,
) -> Box<dyn Shuffler> {
    create_shuffler(
        ScratchDir::CallerOwned(output_dir),
        num_partitions,
        format_version,
        progress,
    )
}

/// Create a shuffler that owns the scratch directory it shuffles into.
///
/// The directory is created here, and the returned shuffler writes into it, so the
/// two cannot disagree. It is removed once the shuffler and every reader that still
/// needs it are dropped, which means callers do not have to hold a guard for the
/// build.
///
/// Use [`create_ivf_shuffler`] instead when the caller already owns the directory,
/// for example a subdirectory of a larger staging area it cleans up itself.
pub fn create_owned_ivf_shuffler(
    num_partitions: usize,
    format_version: ConcreteFileVersion,
    progress: Option<Arc<dyn crate::progress::IndexBuildProgress>>,
) -> Result<Box<dyn Shuffler>> {
    Ok(create_shuffler(
        ScratchDir::LazyTemp,
        num_partitions,
        format_version,
        progress,
    ))
}

fn create_shuffler(
    scratch: ScratchDir,
    num_partitions: usize,
    format_version: ConcreteFileVersion,
    progress: Option<Arc<dyn crate::progress::IndexBuildProgress>>,
) -> Box<dyn Shuffler> {
    let use_legacy = std::env::var("LANCE_LEGACY_SHUFFLER")
        .map(|v| str_is_truthy(&v))
        .unwrap_or(false);
    if use_legacy {
        let mut shuffler =
            IvfShuffler::new_in(scratch, num_partitions).with_format_version(format_version);
        if let Some(progress) = progress {
            shuffler = shuffler.with_progress(progress);
        }
        Box::new(shuffler)
    } else {
        let mut shuffler = TwoFileShuffler::new_in(scratch, num_partitions);
        if let Some(progress) = progress {
            shuffler = shuffler.with_progress(progress);
        }
        Box::new(shuffler)
    }
}

/// Schema of the partition-offsets sidecar written alongside shuffled data.
static OFFSETS_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Arc::new(Schema::new(vec![Field::new(
        "offset",
        DataType::UInt64,
        false,
    )]))
});

const DEFAULT_SHUFFLE_BATCH_BYTES: usize = 128 * 1024 * 1024;
const MIN_CONSTRAINED_SHUFFLE_BATCH_BYTES: usize = 1024 * 1024;

/// Maximum resident size of the preloaded offsets table.
///
/// This covers tens of millions of offsets while bounding the additional memory
/// held for unusually large shuffles. Larger tables are still validated once as
/// a stream and then read on demand.
const DEFAULT_MAX_PRELOADED_OFFSETS_BYTES: usize = 256 * 1024 * 1024;
const MAX_PRELOADED_OFFSETS_BYTES_ENV: &str = "LANCE_SHUFFLE_MAX_PRELOADED_OFFSETS_BYTES";
const DEFAULT_SHUFFLE_READ_BATCH_READAHEAD: u32 = 16;

fn default_shuffle_read_batch_readahead_for_limit(memory_limit: Option<u64>) -> u32 {
    match lance_core::memory::constrained_cgroup_limit_bytes(memory_limit) {
        Some(_) => 1,
        None => DEFAULT_SHUFFLE_READ_BATCH_READAHEAD,
    }
}

fn default_shuffle_batch_bytes_for_limit(memory_limit: Option<u64>) -> usize {
    match lance_core::memory::constrained_cgroup_limit_bytes(memory_limit) {
        Some(limit) => (limit / 16).clamp(
            MIN_CONSTRAINED_SHUFFLE_BATCH_BYTES as u64,
            DEFAULT_SHUFFLE_BATCH_BYTES as u64,
        ) as usize,
        None => DEFAULT_SHUFFLE_BATCH_BYTES,
    }
}

fn default_max_preloaded_offsets_bytes_for_limit(memory_limit: Option<u64>) -> usize {
    match lance_core::memory::constrained_cgroup_limit_bytes(memory_limit) {
        Some(limit) => (limit / 32).min(DEFAULT_MAX_PRELOADED_OFFSETS_BYTES as u64) as usize,
        None => DEFAULT_MAX_PRELOADED_OFFSETS_BYTES,
    }
}

fn parse_max_preloaded_offsets_bytes(
    value: std::result::Result<String, VarError>,
) -> Result<usize> {
    parse_max_preloaded_offsets_bytes_for_limit(
        value,
        lance_core::memory::cgroup_memory_limit_bytes(),
    )
}

fn parse_max_preloaded_offsets_bytes_for_limit(
    value: std::result::Result<String, VarError>,
    memory_limit: Option<u64>,
) -> Result<usize> {
    match value {
        Ok(value) => value.trim().parse::<usize>().map_err(|error| {
            Error::invalid_input(format!(
                "{MAX_PRELOADED_OFFSETS_BYTES_ENV} must be a non-negative integer number of bytes \
                 (0 disables preloading), got {value:?}: {error}"
            ))
        }),
        Err(VarError::NotPresent) => {
            Ok(default_max_preloaded_offsets_bytes_for_limit(memory_limit))
        }
        Err(VarError::NotUnicode(value)) => Err(Error::invalid_input(format!(
            "{MAX_PRELOADED_OFFSETS_BYTES_ENV} must contain a UTF-8 integer number of bytes, got {value:?}"
        ))),
    }
}

/// Number of rows per output batch when streaming sorted data via interleave.
/// Small enough to keep the output chunk's memory footprint modest relative to
/// the accumulated source data.
const SHUFFLE_WRITE_CHUNK_ROWS: usize = 8 * 1024;

/// A shuffler that writes all data to just two files (data + offsets) instead
/// of one file per partition. This avoids hitting OS file descriptor limits
/// when there are many partitions.
///
/// First we accumulate data in memory until we reach the batch size limit.
/// Then we sort the data by partition ID and compute an offset per partition.
/// Then we write the data to a data file and the offsets to an offsets file.
///
/// To read the data back, we read every Nth value from the offsets file to get
/// the start and end of each partition.
///
/// Then we read those ranges from the data file.
pub struct TwoFileShuffler {
    storage: Arc<Storage>,
    scratch: ScratchDir,
    num_partitions: usize,
    explicit_batch_size_bytes: Option<usize>,
    memory_pool: Option<Arc<dyn MemoryPool>>,

    progress: Arc<dyn crate::progress::IndexBuildProgress>,
}

impl TwoFileShuffler {
    pub fn new(output_dir: Path, num_partitions: usize) -> Self {
        Self::new_in(ScratchDir::CallerOwned(output_dir), num_partitions)
    }

    fn new_in(scratch: ScratchDir, num_partitions: usize) -> Self {
        Self {
            storage: Arc::new(Storage::local()),
            scratch,
            num_partitions,
            explicit_batch_size_bytes: None,
            memory_pool: None,
            progress: crate::progress::noop_progress(),
        }
    }

    pub fn with_progress(mut self, progress: Arc<dyn crate::progress::IndexBuildProgress>) -> Self {
        self.progress = progress;
        self
    }

    #[doc(hidden)]
    pub fn with_memory_pool(mut self, memory_pool: Arc<dyn MemoryPool>) -> Self {
        self.memory_pool = Some(memory_pool);
        self
    }

    #[cfg(test)]
    fn with_batch_size_bytes(mut self, batch_size_bytes: usize) -> Self {
        self.explicit_batch_size_bytes = Some(batch_size_bytes);
        self
    }
}

/// `(batch_idx, row_idx)` pairs produced by [`sort_to_interleave_indices`], paired with
/// per-partition row counts.
type InterleaveResult = (Vec<(usize, usize)>, Vec<u64>);

/// Sorts rows from multiple batches by partition ID and returns interleave indices.
///
/// Builds a sort key of `(part_id, batch_idx, row_idx)` for every row across all
/// batches, sorts by `part_id`, then emits `(batch_idx, row_idx)` pairs in that
/// order. This avoids concatenating the full data: only the `UInt32` partition-ID
/// columns are touched here.
///
/// Also returns per-partition row counts (derived from the same sorted keys at no
/// extra cost).
///
/// Returns an error if any partition ID is null or out of range `[0, num_partitions)`.
///
/// `PrimitiveArray::values()` stores a 0 in null slots. Treating those as
/// partition 0 would silently move filtered/invalid rows into the first IVF
/// partition.
fn sort_to_interleave_indices(
    part_id_columns: &[&UInt32Array],
    num_partitions: usize,
) -> Result<InterleaveResult> {
    let total_rows: usize = part_id_columns.iter().map(|a| a.len()).sum();

    // Partition ids are bounded by `num_partitions`, so counting sort orders the
    // rows in O(n + num_partitions) passes instead of sorting n key tuples.
    let mut partition_counts = vec![0u64; num_partitions];
    for (batch_idx, col) in part_id_columns.iter().enumerate() {
        if col.null_count() == 0 {
            for &part_id in col.values() {
                let part_id = part_id as usize;
                if part_id >= num_partitions {
                    return Err(Error::invalid_input(format!(
                        "partition ID {} is out of range [0, {})",
                        part_id, num_partitions
                    )));
                }
                partition_counts[part_id] += 1;
            }
        } else {
            for row_idx in 0..col.len() {
                if col.is_null(row_idx) {
                    return Err(Error::invalid_input(format!(
                        "null partition ID at batch {} row {}",
                        batch_idx, row_idx
                    )));
                }
                let part_id = col.value(row_idx) as usize;
                if part_id >= num_partitions {
                    return Err(Error::invalid_input(format!(
                        "partition ID {} is out of range [0, {})",
                        part_id, num_partitions
                    )));
                }
                partition_counts[part_id] += 1;
            }
        }
    }

    // Prefix sums turn the counts into the first slot of each partition's run,
    // then the scatter pass below consumes them as a write cursor per partition.
    let mut cursors = Vec::with_capacity(num_partitions);
    let mut running = 0usize;
    for &count in partition_counts.iter() {
        cursors.push(running);
        running += count as usize;
    }

    let mut interleave_indices = vec![(0usize, 0usize); total_rows];
    for (batch_idx, col) in part_id_columns.iter().enumerate() {
        for (row_idx, &part_id) in col.values().iter().enumerate() {
            let cursor = &mut cursors[part_id as usize];
            interleave_indices[*cursor] = (batch_idx, row_idx);
            *cursor += 1;
        }
    }

    Ok((interleave_indices, partition_counts))
}

#[lance_derive::async_trait]
impl Shuffler for TwoFileShuffler {
    async fn shuffle(
        &self,
        data: Box<dyn RecordBatchStream + Unpin + 'static>,
    ) -> Result<Box<dyn ShuffleReader>> {
        self.shuffle_with_spill_store(data, None).await
    }

    async fn shuffle_with_spill_store(
        &self,
        data: Box<dyn RecordBatchStream + Unpin + 'static>,
        spill_store: Option<&dyn SpillStore>,
    ) -> Result<Box<dyn ShuffleReader>> {
        self.shuffle_with_spill_store_and_memory_pool(data, spill_store, self.memory_pool.clone())
            .await
    }

    async fn shuffle_with_spill_store_and_memory_pool(
        &self,
        data: Box<dyn RecordBatchStream + Unpin + 'static>,
        spill_store: Option<&dyn SpillStore>,
        memory_pool: Option<Arc<dyn MemoryPool>>,
    ) -> Result<Box<dyn ShuffleReader>> {
        let pool = memory_pool
            .or_else(|| self.memory_pool.clone())
            .unwrap_or_else(|| {
                memory::default_vector_build_memory_pool(memory::effective_memory_limit_bytes())
            });
        let effective_limit = memory::min_some_u64(
            lance_core::memory::cgroup_memory_limit_bytes(),
            memory::finite_pool_limit_u64(pool.as_ref()),
        );
        let mut max_preloaded_offsets_bytes = parse_max_preloaded_offsets_bytes_for_limit(
            std::env::var(MAX_PRELOADED_OFFSETS_BYTES_ENV),
            effective_limit,
        )?;
        if let MemoryLimit::Finite(pool_limit) = pool.memory_limit() {
            max_preloaded_offsets_bytes = max_preloaded_offsets_bytes.min(pool_limit / 8);
        }
        let num_partitions = self.num_partitions;
        // No need to write partition ids since we can infer this from offsets
        let schema = data.schema().without_column(PART_ID_COLUMN);
        let estimated_row_bytes = estimate_decoded_row_bytes(&schema)?;
        let offsets_schema = OFFSETS_SCHEMA.clone();
        let env_batch_bytes = std::env::var("LANCE_SHUFFLE_BATCH_BYTES").ok();
        let batch_size_bytes = memory::resolve_shuffle_batch_bytes(
            pool.as_ref(),
            lance_core::memory::cgroup_memory_limit_bytes(),
            env_batch_bytes.as_deref(),
            self.explicit_batch_size_bytes,
        );

        let (output_dir, scratch_guard) = if spill_store.is_some() {
            (self.scratch.diagnostic_dir(), None)
        } else {
            self.scratch.resolve_for_path_shuffle()?
        };

        let mut files = ShuffleFiles::from(output_dir.clone());
        let writer = files.data.create(&self.storage, spill_store).await?;
        let mut file_writer = versions::v2_1::create_writer(
            writer,
            lance_core::datatypes::Schema::try_from(&schema)?,
            Default::default(),
        )?;
        if spill_store.is_none() {
            let spill_path = output_dir.clone().join("shuffle_data.spill");
            file_writer = file_writer.with_page_metadata_spill(self.storage.clone(), spill_path);
        }

        let writer = files.offsets.create(&self.storage, spill_store).await?;
        let mut offsets_writer = versions::v2_1::create_writer(
            writer,
            lance_core::datatypes::Schema::try_from(offsets_schema.as_ref())?,
            Default::default(),
        )?;
        if spill_store.is_none() {
            let spill_path = output_dir.clone().join("shuffle_offsets.spill");
            offsets_writer =
                offsets_writer.with_page_metadata_spill(self.storage.clone(), spill_path);
        }

        let broker = memory::MemoryPoolBroker::new(pool.clone(), "TwoFileShuffler");
        // Reserve the three unconditional per-partition tables upfront BEFORE
        // allocating them: outer `partition_counts: Vec<u64>`, flush-local
        // `batch_partition_counts: Vec<u64>`, and `sort_to_interleave_indices`
        // `cursors: Vec<usize>` (later replaced by `adjusted_offsets: Vec<u64>`).
        // Kept in a dedicated `Arc` lease that is never shrunk by headroom
        // pressure and is cloned into `spawn_cpu` during sorting.
        let fixed_partition_workspace_bytes = num_partitions.saturating_mul(
            std::mem::size_of::<u64>()
                .saturating_mul(2)
                .saturating_add(std::mem::size_of::<usize>().max(std::mem::size_of::<u64>())),
        );
        let partition_workspace_lease =
            Arc::new(broker.try_acquire(fixed_partition_workspace_bytes)?);

        let ideal_headroom_bytes = SHUFFLE_WRITE_CHUNK_ROWS.saturating_mul(estimated_row_bytes);
        let capped_headroom_bytes = match pool.memory_limit() {
            MemoryLimit::Finite(limit) => ideal_headroom_bytes.min(limit / 4),
            MemoryLimit::Infinite | MemoryLimit::Unknown => ideal_headroom_bytes,
        };
        let min_headroom_bytes = estimated_row_bytes.max(1);
        let mut flush_headroom_lease = broker
            .try_acquire(capped_headroom_bytes)
            .or_else(|_| broker.try_acquire(min_headroom_bytes))
            .unwrap_or_else(|_| broker.empty_lease());

        let mut num_batches: u64 = 0;
        let mut partition_counts: Vec<u64> = vec![0; num_partitions];
        let mut global_row_count: u64 = 0;
        let mut rows_processed: u64 = 0;
        let mut total_loss = 0.0f64;
        let mut accumulated: Vec<RecordBatch> = Vec::new();
        let mut acc_bytes: usize = 0;
        let mut acc_lease = broker.empty_lease();
        let trim_after_flush =
            lance_core::memory::constrained_cgroup_limit_bytes(effective_limit).is_some();
        // Keep flush-time prefix sums so the consumer does not have to re-decode
        // the sidecar. Drop the in-memory copy once it would exceed
        // `max_preloaded_offsets_bytes` or `MemoryPool::try_grow` fails; the
        // sidecar remains the bounded on-demand fallback.
        let mut written_offsets =
            BoundedWrittenOffsets::new_with_broker(max_preloaded_offsets_bytes, broker.clone());

        let mut data = std::pin::pin!(data);
        while let Some(batch) = data.next().await {
            let batch = batch?;
            total_loss += batch
                .metadata()
                .get(LOSS_METADATA_KEY)
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(0.0);
            let total_batch_rows = batch.num_rows();
            if total_batch_rows == 0 {
                continue;
            }
            // Charge the full backing Arrow allocation of every accumulated
            // batch plus its `sort_to_interleave_indices` workspace; never
            // push an uncompacted slice that retains a larger parent buffer.
            let need = batch.get_array_memory_size().saturating_add(
                total_batch_rows.saturating_mul(std::mem::size_of::<(usize, usize)>()),
            );
            let mut shrunk_headroom = false;
            loop {
                match acc_lease.try_grow(need) {
                    Ok(()) => break,
                    Err(err) => {
                        if !accumulated.is_empty() {
                            memory::vector_memory_pool_spill_metrics()
                                .shuffler_try_grow_err_flushes
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let flush_lease =
                                std::mem::replace(&mut acc_lease, broker.empty_lease());
                            let (total_rows, counts) = flush_shuffle_batch(
                                std::mem::take(&mut accumulated),
                                flush_lease,
                                &partition_workspace_lease,
                                &broker,
                                &mut flush_headroom_lease,
                                estimated_row_bytes,
                                &mut file_writer,
                                &mut offsets_writer,
                                offsets_schema.clone(),
                                num_partitions,
                                global_row_count,
                                &mut written_offsets,
                                spill_store,
                                trim_after_flush,
                            )
                            .await?;
                            acc_bytes = 0;
                            for (p, c) in counts.iter().enumerate() {
                                partition_counts[p] += c;
                            }
                            global_row_count += total_rows;
                            rows_processed += total_rows;
                            num_batches += 1;
                            self.progress
                                .stage_progress("shuffle", rows_processed)
                                .await?;
                            continue;
                        }
                        if written_offsets.drop_for_memory_pressure() {
                            continue;
                        }
                        if flush_headroom_lease.reserved_bytes() > min_headroom_bytes {
                            let release = flush_headroom_lease
                                .reserved_bytes()
                                .saturating_sub(min_headroom_bytes);
                            flush_headroom_lease.shrink(release);
                            shrunk_headroom = true;
                            continue;
                        }
                        return Err(err);
                    }
                }
            }

            acc_bytes = acc_bytes.saturating_add(need);
            accumulated.push(batch);

            if shrunk_headroom || acc_bytes >= batch_size_bytes {
                let flush_lease = std::mem::replace(&mut acc_lease, broker.empty_lease());
                let (total_rows, counts) = flush_shuffle_batch(
                    std::mem::take(&mut accumulated),
                    flush_lease,
                    &partition_workspace_lease,
                    &broker,
                    &mut flush_headroom_lease,
                    estimated_row_bytes,
                    &mut file_writer,
                    &mut offsets_writer,
                    offsets_schema.clone(),
                    num_partitions,
                    global_row_count,
                    &mut written_offsets,
                    spill_store,
                    trim_after_flush,
                )
                .await?;
                acc_bytes = 0;
                for (p, c) in counts.iter().enumerate() {
                    partition_counts[p] += c;
                }
                global_row_count += total_rows;
                rows_processed += total_rows;
                num_batches += 1;
                self.progress
                    .stage_progress("shuffle", rows_processed)
                    .await?;
                if shrunk_headroom {
                    let top_up =
                        capped_headroom_bytes.saturating_sub(flush_headroom_lease.reserved_bytes());
                    if top_up > 0 {
                        let _ = flush_headroom_lease.try_grow(top_up);
                    }
                }
            }
        }

        if !accumulated.is_empty() {
            let flush_lease = std::mem::replace(&mut acc_lease, broker.empty_lease());
            let (total_rows, counts) = flush_shuffle_batch(
                accumulated,
                flush_lease,
                &partition_workspace_lease,
                &broker,
                &mut flush_headroom_lease,
                estimated_row_bytes,
                &mut file_writer,
                &mut offsets_writer,
                offsets_schema,
                num_partitions,
                global_row_count,
                &mut written_offsets,
                spill_store,
                trim_after_flush,
            )
            .await?;
            for (p, c) in counts.iter().enumerate() {
                partition_counts[p] += c;
            }
            rows_processed += total_rows;
            num_batches += 1;
            self.progress
                .stage_progress("shuffle", rows_processed)
                .await?;
        }

        // Finish and drop writers before opening Spill readers.
        file_writer.finish().await?;
        offsets_writer.finish().await?;
        drop(file_writer);
        drop(offsets_writer);

        // Extract writer-side offsets and unregister the `"TwoFileShuffler"`
        // consumer BEFORE `TwoFileShuffleReader` registers its `can_spill=false`
        // offsets reservation so the two consumers never coexist in the pool.
        let offset_source = written_offsets.into_offsets();
        drop(flush_headroom_lease);
        drop(partition_workspace_lease);
        drop(acc_lease);
        drop(broker);

        TwoFileShuffleReader::try_new_with_preload_limit_and_pool(
            self.storage.clone(),
            files,
            num_partitions,
            num_batches,
            partition_counts,
            total_loss,
            scratch_guard,
            max_preloaded_offsets_bytes,
            offset_source,
            Some(pool),
        )
        .await
    }
}

/// Sorts `accumulated` batches by partition ID and writes the result to the data
/// and offsets files.
///
/// Returns `(total_rows_written, per_partition_row_counts)`.
#[allow(clippy::too_many_arguments)]
async fn flush_shuffle_batch(
    accumulated: Vec<RecordBatch>,
    acc_lease: memory::MemoryPoolLease,
    partition_workspace_lease: &Arc<memory::MemoryPoolLease>,
    broker: &Arc<memory::MemoryPoolBroker>,
    flush_headroom_lease: &mut memory::MemoryPoolLease,
    estimated_row_bytes: usize,
    file_writer: &mut versions::v2_1::Writer,
    offsets_writer: &mut versions::v2_1::Writer,
    offsets_schema: Arc<Schema>,
    num_partitions: usize,
    global_row_count: u64,
    written_offsets: &mut BoundedWrittenOffsets,
    spill_store: Option<&dyn SpillStore>,
    trim_after_flush: bool,
) -> Result<(u64, Vec<u64>)> {
    // Move the input/sort and fixed partition-table leases inside the blocking
    // CPU closure via `Arc` so dropping/cancelling the outer future never frees
    // the pool reservations before the detached CPU task finishes.
    let acc_lease = Arc::new(acc_lease);
    let lease_for_cpu = Arc::clone(&acc_lease);
    let partition_lease_for_cpu = Arc::clone(partition_workspace_lease);

    // Clone part-id columns into the CPU task (cheap: Arc ref bump, not data copy).
    let part_id_cols: Vec<UInt32Array> = accumulated
        .iter()
        .map(|b| {
            let col: &UInt32Array = b[PART_ID_COLUMN].as_primitive();
            col.clone()
        })
        .collect();

    let np = num_partitions;
    let (interleave_indices, batch_partition_counts) = spawn_cpu(move || {
        let _cpu_lease = lease_for_cpu;
        let _partition_lease = partition_lease_for_cpu;
        sort_to_interleave_indices(&part_id_cols.iter().collect::<Vec<_>>(), np)
    })
    .await?;

    let total_rows = u64::try_from(interleave_indices.len()).map_err(|_| {
        Error::invalid_input(format!(
            "shuffle flush has {} rows, which cannot be represented as u64",
            interleave_indices.len()
        ))
    })?;
    let counted_rows: u64 = batch_partition_counts.iter().sum();
    if counted_rows != total_rows {
        return Err(Error::invalid_input(format!(
            "partition counts sum to {} rows but the flush is interleaving {} rows",
            counted_rows, total_rows
        )));
    }

    // Drop part-id column from source batches before interleaving.
    let source_batches: Vec<RecordBatch> = accumulated
        .into_iter()
        .map(|b| b.drop_column(PART_ID_COLUMN).map_err(Error::from))
        .collect::<Result<_>>()?;

    // Stream sorted output to the data file in pool-bounded chunks so peak
    // memory for the interleave output stays bounded even under tight pools.
    let mut write_chunk_rows = SHUFFLE_WRITE_CHUNK_ROWS;
    let headroom_rows = flush_headroom_lease.reserved_bytes() / estimated_row_bytes.max(1);
    if headroom_rows > 0 && headroom_rows < write_chunk_rows {
        write_chunk_rows = headroom_rows.max(1);
    } else if flush_headroom_lease.reserved_bytes() == 0
        && let Some(avail) = broker.available_budget_hint()
    {
        write_chunk_rows = (avail / estimated_row_bytes.max(1)).clamp(1, SHUFFLE_WRITE_CHUNK_ROWS);
    }
    let mut idx_pos = 0usize;
    while idx_pos < interleave_indices.len() {
        let mut take = write_chunk_rows.min(interleave_indices.len() - idx_pos);
        let need_bytes = take.saturating_mul(estimated_row_bytes.max(1));
        let mut temp_lease = None;
        if need_bytes > flush_headroom_lease.reserved_bytes() {
            loop {
                let extra = take
                    .saturating_mul(estimated_row_bytes.max(1))
                    .saturating_sub(flush_headroom_lease.reserved_bytes());
                if extra == 0 {
                    break;
                }
                match broker.try_acquire(extra) {
                    Ok(lease) => {
                        temp_lease = Some(lease);
                        break;
                    }
                    Err(err) => {
                        if written_offsets.drop_for_memory_pressure() {
                            continue;
                        }
                        if take <= 1 {
                            return Err(err);
                        }
                        take = (take / 2).max(1);
                    }
                }
            }
        }
        let chunk = &interleave_indices[idx_pos..idx_pos + take];
        let out = interleave_batches(&source_batches, chunk)?;
        file_writer.write_batch(&out).await?;
        drop(out);
        drop(temp_lease);
        if let Some(store) = spill_store {
            file_writer.spill_page_metadata_if_needed(store).await?;
        }
        idx_pos += take;
    }

    // Drop source batches and interleave indices before releasing `acc_lease`
    // and retaining offsets.
    drop(source_batches);
    drop(interleave_indices);
    drop(acc_lease);
    if trim_after_flush {
        lance_core::memory::trim_glibc_heap();
    }

    // Compute cumulative end-row offsets (adjusted by global position) and write
    // one offsets batch for this flush group.
    let mut adjusted_offsets = Vec::with_capacity(num_partitions);
    let mut running = 0u64;
    for count in &batch_partition_counts {
        running += count;
        adjusted_offsets.push(global_row_count + running);
    }
    if adjusted_offsets.last().copied() != Some(global_row_count + total_rows) {
        return Err(Error::invalid_input(format!(
            "flush end offset {:?} does not equal global_row_count {} + total_rows {}",
            adjusted_offsets.last(),
            global_row_count,
            total_rows
        )));
    }
    written_offsets.retain(&adjusted_offsets)?;
    let offsets_batch = RecordBatch::try_new(
        offsets_schema,
        vec![Arc::new(UInt64Array::from(adjusted_offsets))],
    )?;
    offsets_writer.write_batch(&offsets_batch).await?;
    if let Some(store) = spill_store {
        offsets_writer.spill_page_metadata_if_needed(store).await?;
    }

    Ok((total_rows, batch_partition_counts))
}

pub struct TwoFileShuffleReader {
    _scheduler: Arc<ScanScheduler>,
    file_reader: FileReader,
    num_partitions: usize,
    num_batches: usize,
    offsets: ShuffleOffsets,
    partition_counts: Vec<u64>,
    _partition_counts_reservation: Option<MemoryReservation>,
    estimated_row_bytes: usize,
    memory_limit: Option<u64>,
    total_loss: f64,
    /// Keeps an owned scratch directory alive for as long as this reader can read
    /// from it. `None` when the directory is owned elsewhere.
    ///
    /// Keep this the last field: fields drop in declaration order, so this reader's
    /// own file handles close before the directory is removed, which is what Windows
    /// needs. Streams returned by `read_partition` hold a clone of the same handle,
    /// so the caller has to drop those too.
    _scratch_dir_guard: Option<Arc<tempfile::TempDir>>,
}

enum ShuffleOffsets {
    Preloaded {
        offsets: Vec<u64>,
        _reservation: Option<MemoryReservation>,
    },
    OnDemand(FileReader),
}

/// How the shuffle reader should obtain partition offsets.
///
/// A writer-side capacity/allocation fallback must stay on-demand through
/// reader construction. Recomputing preload eligibility from logical length
/// would retry `Vec` allocation after the writer already dropped its copy.
enum OffsetPreloadSource {
    /// Writer-side prefix sums. Allocated capacity is already bounded.
    Writer(Vec<u64>),
    /// Writer dropped its copy after a capacity or reservation fallback.
    ForcedOnDemand,
    /// Reopening files without a writer copy. Decide from the byte cap, but
    /// sidecar preload itself must still be fallible and capacity-checked.
    Sidecar,
}

enum PreparedOffsetSource {
    Writer {
        offsets: Vec<u64>,
        reservation: Option<MemoryReservation>,
    },
    ForcedOnDemand,
    Sidecar,
}

/// Ranges of `partition_id`'s rows in the shuffle data file, one per flush
/// group that holds any.
///
/// A partition is usually absent from most groups, and a zero-length range
/// still costs the reader a range entry, so the empty ones are dropped.
fn preloaded_partition_ranges(
    offsets: &[u64],
    num_batches: usize,
    num_partitions: usize,
    partition_id: usize,
) -> Vec<Range<u64>> {
    let mut ranges = Vec::with_capacity(num_batches);
    for batch_idx in 0..num_batches {
        let end_index = batch_idx * num_partitions + partition_id;
        let start = if end_index == 0 {
            0
        } else {
            offsets[end_index - 1]
        };
        let end = offsets[end_index];
        if start < end {
            ranges.push(start..end);
        }
    }
    ranges
}

impl TwoFileShuffleReader {
    pub(super) async fn try_new(
        storage: Arc<Storage>,
        output_dir: Path,
        num_partitions: usize,
        num_batches: u64,
        partition_counts: Vec<u64>,
        total_loss: f64,
        scratch_dir_guard: Option<Arc<tempfile::TempDir>>,
    ) -> Result<Box<dyn ShuffleReader>> {
        Self::try_new_with_preload_limit(
            storage,
            output_dir,
            num_partitions,
            num_batches,
            partition_counts,
            total_loss,
            scratch_dir_guard,
            parse_max_preloaded_offsets_bytes(std::env::var(MAX_PRELOADED_OFFSETS_BYTES_ENV))?,
            OffsetPreloadSource::Sidecar,
        )
        .await
    }

    // The scratch-dir guard has to be a parameter rather than a `with_` setter:
    // this constructor can return `EmptyReader` instead of `Self`, so there is no
    // instance to attach it to afterwards the way `IvfShufflerReader` does.
    #[allow(clippy::too_many_arguments)]
    async fn try_new_with_preload_limit(
        storage: Arc<Storage>,
        files: impl Into<ShuffleFiles>,
        num_partitions: usize,
        num_batches: u64,
        partition_counts: Vec<u64>,
        total_loss: f64,
        scratch_dir_guard: Option<Arc<tempfile::TempDir>>,
        max_preloaded_offsets_bytes: usize,
        offset_source: OffsetPreloadSource,
    ) -> Result<Box<dyn ShuffleReader>> {
        Self::try_new_with_preload_limit_and_pool(
            storage,
            files,
            num_partitions,
            num_batches,
            partition_counts,
            total_loss,
            scratch_dir_guard,
            max_preloaded_offsets_bytes,
            offset_source,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn try_new_with_preload_limit_and_pool(
        storage: Arc<Storage>,
        files: impl Into<ShuffleFiles>,
        num_partitions: usize,
        num_batches: u64,
        partition_counts: Vec<u64>,
        total_loss: f64,
        scratch_dir_guard: Option<Arc<tempfile::TempDir>>,
        max_preloaded_offsets_bytes: usize,
        offset_source: OffsetPreloadSource,
        memory_pool: Option<Arc<dyn MemoryPool>>,
    ) -> Result<Box<dyn ShuffleReader>> {
        if num_batches == 0 {
            return Ok(Box::new(EmptyReader));
        }

        if partition_counts.len() != num_partitions {
            return Err(Error::invalid_input(format!(
                "partition_counts has {} entries, expected num_partitions={}",
                partition_counts.len(),
                num_partitions
            )));
        }

        // Synchronously validate and reserve `partition_counts` and any
        // writer-provided `written_offsets` BEFORE the first `.await`
        // (`files.data.open`) so neither resident vector is held uncharged
        // across delayed I/O or dropped future cancellation.
        let partition_counts_bytes = partition_counts
            .capacity()
            .saturating_mul(std::mem::size_of::<u64>());
        let partition_counts_reservation = if partition_counts_bytes > 0 {
            if let Some(pool) = memory_pool.as_ref() {
                let reservation =
                    MemoryConsumer::new("TwoFileShuffleReader::partition_counts").register(pool);
                reservation
                    .try_grow(partition_counts_bytes)
                    .map_err(|err| Error::External {
                        source: Box::new(err),
                    })?;
                Some(reservation)
            } else {
                None
            }
        } else {
            None
        };

        let num_batches = usize::try_from(num_batches).map_err(|_| {
            Error::invalid_input(format!(
                "num_batches={} cannot be represented as usize",
                num_batches
            ))
        })?;
        let expected_offsets = num_batches.checked_mul(num_partitions).ok_or_else(|| {
            Error::invalid_input(format!(
                "num_batches={} * num_partitions={} overflows usize",
                num_batches, num_partitions
            ))
        })?;

        let prepared_offsets = match offset_source {
            OffsetPreloadSource::Writer(written_offsets) => {
                if written_offsets.len() != expected_offsets {
                    return Err(Error::invalid_input(format!(
                        "writer produced {} offsets, expected num_batches={} * num_partitions={} = {}",
                        written_offsets.len(),
                        num_batches,
                        num_partitions,
                        expected_offsets
                    )));
                }
                if should_preload_offsets(written_offsets.len(), max_preloaded_offsets_bytes)?
                    && should_preload_offsets(
                        written_offsets.capacity(),
                        max_preloaded_offsets_bytes,
                    )?
                {
                    let bytes = written_offsets
                        .capacity()
                        .saturating_mul(std::mem::size_of::<u64>());
                    if let Some(reservation) =
                        try_reserve_preloaded_offsets_in_pool(memory_pool.as_ref(), bytes)
                    {
                        PreparedOffsetSource::Writer {
                            offsets: written_offsets,
                            reservation,
                        }
                    } else {
                        memory::vector_memory_pool_spill_metrics()
                            .offsets_try_grow_err_fallbacks
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        drop(written_offsets);
                        PreparedOffsetSource::ForcedOnDemand
                    }
                } else {
                    // Writer-side copy exceeded the resident-memory bound; drop
                    // it before awaiting file open and stream from sidecar.
                    drop(written_offsets);
                    PreparedOffsetSource::ForcedOnDemand
                }
            }
            OffsetPreloadSource::ForcedOnDemand => PreparedOffsetSource::ForcedOnDemand,
            OffsetPreloadSource::Sidecar => PreparedOffsetSource::Sidecar,
        };

        let scheduler_config = SchedulerConfig::max_bandwidth(&storage);
        let scheduler = ScanScheduler::new(storage, scheduler_config);

        let files = files.into();
        let file_reader = files.data.open(&scheduler).await?;

        let offsets = match prepared_offsets {
            PreparedOffsetSource::Writer {
                offsets: written_offsets,
                reservation,
            } => {
                match ShuffleOffsetsValidator::try_new(
                    expected_offsets,
                    num_partitions,
                    file_reader.num_rows(),
                    &partition_counts,
                    &files.offsets.path,
                    memory_pool.as_ref(),
                ) {
                    Ok(mut validator) => {
                        validator.push(&written_offsets)?;
                        validator.finish()?;
                        // Prefer the prefix sums computed at flush time over a decode
                        // of the ephemeral sidecar.
                        ShuffleOffsets::Preloaded {
                            offsets: written_offsets,
                            _reservation: reservation,
                        }
                    }
                    Err(_) if reservation.is_some() => {
                        // Holding preloaded offsets prevented reserving the
                        // temporary validator counts; release them and retry
                        // via bounded on-demand validation.
                        drop(written_offsets);
                        drop(reservation);
                        memory::vector_memory_pool_spill_metrics()
                            .offsets_try_grow_err_fallbacks
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        load_shuffle_offsets_from_file(
                            &scheduler,
                            &files.offsets,
                            expected_offsets,
                            num_batches,
                            num_partitions,
                            file_reader.num_rows(),
                            &partition_counts,
                            false,
                            max_preloaded_offsets_bytes,
                            memory_pool.as_ref(),
                        )
                        .await?
                    }
                    Err(err) => return Err(err),
                }
            }
            PreparedOffsetSource::ForcedOnDemand => {
                // The writer (or pre-open handoff reservation) already fell
                // back; do not recompute eligibility from logical length and
                // retry a full preload.
                load_shuffle_offsets_from_file(
                    &scheduler,
                    &files.offsets,
                    expected_offsets,
                    num_batches,
                    num_partitions,
                    file_reader.num_rows(),
                    &partition_counts,
                    false,
                    max_preloaded_offsets_bytes,
                    memory_pool.as_ref(),
                )
                .await?
            }
            PreparedOffsetSource::Sidecar => {
                let should_preload_offsets =
                    should_preload_offsets(expected_offsets, max_preloaded_offsets_bytes)?;
                load_shuffle_offsets_from_file(
                    &scheduler,
                    &files.offsets,
                    expected_offsets,
                    num_batches,
                    num_partitions,
                    file_reader.num_rows(),
                    &partition_counts,
                    should_preload_offsets,
                    max_preloaded_offsets_bytes,
                    memory_pool.as_ref(),
                )
                .await?
            }
        };
        let decoded_schema: Schema = file_reader.schema().as_ref().into();
        let estimated_row_bytes = estimate_decoded_row_bytes(&decoded_schema)?;
        let memory_limit = memory::min_some_u64(
            lance_core::memory::cgroup_memory_limit_bytes(),
            memory_pool
                .as_deref()
                .and_then(memory::finite_pool_limit_u64),
        );

        Ok(Box::new(Self {
            _scheduler: scheduler,
            file_reader,
            num_partitions,
            num_batches,
            offsets,
            partition_counts,
            _partition_counts_reservation: partition_counts_reservation,
            estimated_row_bytes,
            memory_limit,
            total_loss,
            _scratch_dir_guard: scratch_dir_guard,
        }))
    }

    fn effective_memory_limit(&self) -> Option<u64> {
        memory::min_some_u64(
            lance_core::memory::cgroup_memory_limit_bytes(),
            self.memory_limit,
        )
    }

    async fn partition_ranges(&self, partition_id: usize) -> Result<Vec<Range<u64>>> {
        if partition_id >= self.num_partitions {
            return Err(Error::invalid_input(format!(
                "partition_id={} is out of range [0, {})",
                partition_id, self.num_partitions
            )));
        }

        match &self.offsets {
            ShuffleOffsets::Preloaded { offsets, .. } => Ok(preloaded_partition_ranges(
                offsets,
                self.num_batches,
                self.num_partitions,
                partition_id,
            )),
            ShuffleOffsets::OnDemand(offsets_reader) => {
                self.read_partition_ranges(offsets_reader, partition_id)
                    .await
            }
        }
    }

    async fn read_partition_ranges(
        &self,
        offsets_reader: &FileReader,
        partition_id: usize,
    ) -> Result<Vec<Range<u64>>> {
        let expected_values = if self.num_partitions == 1 {
            self.num_batches
        } else {
            self.num_batches.checked_mul(2).ok_or_else(|| {
                Error::invalid_input(format!(
                    "num_batches={} overflows on-demand offset count",
                    self.num_batches
                ))
            })? - usize::from(partition_id == 0)
        };
        let mut offset_ranges = Vec::with_capacity(expected_values);
        for batch_idx in 0..self.num_batches {
            let end_index = batch_idx * self.num_partitions + partition_id;
            // With one partition, each group's end is the next group's start.
            // Read that shared offset only once to keep the ranges disjoint.
            if self.num_partitions > 1 && end_index != 0 {
                let start_index = u64::try_from(end_index - 1).map_err(|_| {
                    Error::invalid_input(format!(
                        "offset index {} cannot be represented as u64",
                        end_index - 1
                    ))
                })?;
                offset_ranges.push(start_index..start_index + 1);
            }
            let end_index = u64::try_from(end_index).map_err(|_| {
                Error::invalid_input(format!(
                    "offset index {} cannot be represented as u64",
                    end_index
                ))
            })?;
            offset_ranges.push(end_index..end_index + 1);
        }

        let mut offsets_stream = offsets_reader
            .read_stream(
                ReadBatchParams::Ranges(offset_ranges.into()),
                u32::MAX,
                1,
                FilterExpression::no_filter(),
            )
            .await?;
        let mut offsets = Vec::with_capacity(expected_values);
        while let Some(batch) = offsets_stream.try_next().await? {
            let offset_column = batch
                .column_by_name("offset")
                .and_then(|column| column.as_any().downcast_ref::<UInt64Array>())
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "shuffle_offsets.lance",
                        "required UInt64 column 'offset' is missing from decoded batch",
                    )
                })?;
            offsets.extend_from_slice(offset_column.values());
        }
        if offsets.len() != expected_values {
            return Err(Error::corrupt_file_named(
                "shuffle_offsets.lance",
                format!(
                    "decoded {} on-demand offsets for partition {}, expected {}",
                    offsets.len(),
                    partition_id,
                    expected_values
                ),
            ));
        }

        let mut offsets = offsets.into_iter();
        let mut ranges = Vec::with_capacity(self.num_batches);
        let mut previous_end = 0;
        for batch_idx in 0..self.num_batches {
            let start = if self.num_partitions == 1 || (batch_idx == 0 && partition_id == 0) {
                previous_end
            } else {
                offsets.next().ok_or_else(|| {
                    Error::corrupt_file_named(
                        "shuffle_offsets.lance",
                        format!("missing start offset for partition {}", partition_id),
                    )
                })?
            };
            let end = offsets.next().ok_or_else(|| {
                Error::corrupt_file_named(
                    "shuffle_offsets.lance",
                    format!("missing end offset for partition {}", partition_id),
                )
            })?;
            previous_end = end;
            // Same as the preloaded path: skip the groups this partition has no
            // rows in rather than passing empty ranges to the reader.
            if start < end {
                ranges.push(start..end);
            }
        }
        Ok(ranges)
    }
}

#[cfg(test)]
fn validate_shuffle_offsets(
    offsets: &[u64],
    num_batches: usize,
    num_partitions: usize,
    data_rows: u64,
    partition_counts: &[u64],
    offsets_path: &Path,
) -> Result<()> {
    let expected_offsets = num_batches.checked_mul(num_partitions).ok_or_else(|| {
        Error::invalid_input(format!(
            "num_batches={} * num_partitions={} overflows usize",
            num_batches, num_partitions
        ))
    })?;
    let mut validator = ShuffleOffsetsValidator::try_new(
        expected_offsets,
        num_partitions,
        data_rows,
        partition_counts,
        offsets_path,
        None,
    )?;
    validator.push(offsets)?;
    validator.finish()
}

fn should_preload_offsets(expected_offsets: usize, max_bytes: usize) -> Result<bool> {
    let offsets_bytes = expected_offsets
        .checked_mul(std::mem::size_of::<u64>())
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "expected offset count {} overflows byte-size calculation",
                expected_offsets
            ))
        })?;
    Ok(offsets_bytes <= max_bytes)
}

/// Allocate a Vec for `len` u64 offsets if both the logical size and the
/// allocated capacity fit in `max_bytes`.
///
/// Returns `None` on reservation failure or allocator rounding past the
/// ceiling so the caller can stay on-demand instead of panicking.
fn try_allocate_preloaded_offsets(len: usize, max_bytes: usize) -> Result<Option<Vec<u64>>> {
    if !should_preload_offsets(len, max_bytes)? {
        return Ok(None);
    }
    let mut offsets = Vec::new();
    if offsets.try_reserve_exact(len).is_err()
        || !should_preload_offsets(offsets.capacity(), max_bytes)?
    {
        return Ok(None);
    }
    Ok(Some(offsets))
}

/// Try to reserve `bytes` for preloaded offsets under a dedicated
/// `can_spill = false` consumer in `memory_pool`.
///
/// Returns:
/// - `Some(None)` when no pool is attached or `bytes == 0`.
/// - `Some(Some(res))` when the reservation succeeded.
/// - `None` when `try_grow` rejected the reservation (caller must fall back to
///   `OnDemand`).
fn try_reserve_preloaded_offsets_in_pool(
    memory_pool: Option<&Arc<dyn MemoryPool>>,
    bytes: usize,
) -> Option<Option<MemoryReservation>> {
    let Some(pool) = memory_pool else {
        return Some(None);
    };
    if bytes == 0 {
        return Some(None);
    }
    if let MemoryLimit::Finite(limit) = pool.memory_limit() {
        let avail = limit.saturating_sub(pool.reserved());
        if bytes > avail {
            return None;
        }
    }
    let reservation = MemoryConsumer::new("TwoFileShuffleReader::offsets")
        .with_can_spill(false)
        .register(pool);
    if reservation.try_grow(bytes).is_ok() {
        Some(Some(reservation))
    } else {
        None
    }
}

/// Writer-side prefix sums kept only while their allocated `Vec` capacity
/// fits in `max_bytes` and in the active `MemoryPoolBroker` (if any).
///
/// Once a flush would exceed the bound or `try_grow` fails, the in-memory copy
/// is dropped; the offsets sidecar remains the on-demand fallback. Growth uses
/// [`Vec::try_reserve_exact`] rather than amortized doubling, and the copy
/// is dropped if the allocator still rounds capacity above `max_bytes`.
struct BoundedWrittenOffsets {
    offsets: Option<Vec<u64>>,
    max_bytes: usize,
    lease: Option<memory::MemoryPoolLease>,
}

impl BoundedWrittenOffsets {
    #[cfg(test)]
    fn new(max_bytes: usize) -> Self {
        Self {
            offsets: Some(Vec::new()),
            max_bytes,
            lease: None,
        }
    }

    fn new_with_broker(max_bytes: usize, broker: Arc<memory::MemoryPoolBroker>) -> Self {
        Self {
            offsets: Some(Vec::new()),
            max_bytes,
            lease: Some(broker.empty_lease()),
        }
    }

    /// Drop resident offsets under memory pressure to free pool headroom.
    /// Returns `true` if any bytes were actually released.
    fn drop_for_memory_pressure(&mut self) -> bool {
        let had_offsets = self.offsets.take().is_some();
        let freed = self
            .lease
            .as_mut()
            .map(|lease| {
                let bytes = lease.total_bytes();
                lease.free();
                bytes > 0
            })
            .unwrap_or(false);
        if had_offsets {
            memory::vector_memory_pool_spill_metrics()
                .offsets_try_grow_err_fallbacks
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        freed
    }

    fn retain(&mut self, new_offsets: &[u64]) -> Result<()> {
        let Some(offsets) = self.offsets.as_mut() else {
            return Ok(());
        };
        let new_len = offsets
            .len()
            .checked_add(new_offsets.len())
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "written offset count {} + {} overflows usize",
                    offsets.len(),
                    new_offsets.len()
                ))
            })?;
        if !should_preload_offsets(new_len, self.max_bytes)? {
            self.offsets = None;
            if let Some(lease) = self.lease.as_mut() {
                lease.free();
            }
            return Ok(());
        }
        // Check MemoryPool headroom BEFORE growing the Vec so `try_grow -> Err`
        // falls back cleanly without allocating.
        let required_bytes = new_len.saturating_mul(std::mem::size_of::<u64>());
        if let Some(lease) = self.lease.as_mut()
            && required_bytes > lease.total_bytes()
            && lease.try_resize(required_bytes).is_err()
        {
            self.offsets = None;
            lease.free();
            memory::vector_memory_pool_spill_metrics()
                .offsets_try_grow_err_fallbacks
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
        // `Vec::extend` doubles capacity, which can allocate past `max_bytes`
        // even when `len * size_of::<u64>()` still fits. Reserve exactly and
        // drop if the allocator still rounds above the ceiling.
        if new_len > offsets.capacity()
            && (offsets.try_reserve_exact(new_offsets.len()).is_err()
                || !should_preload_offsets(offsets.capacity(), self.max_bytes)?)
        {
            self.offsets = None;
            if let Some(lease) = self.lease.as_mut() {
                lease.free();
            }
            return Ok(());
        }
        let cap_bytes = offsets
            .capacity()
            .saturating_mul(std::mem::size_of::<u64>());
        if let Some(lease) = self.lease.as_mut()
            && cap_bytes > lease.total_bytes()
            && lease.try_resize(cap_bytes).is_err()
        {
            self.offsets = None;
            lease.free();
            memory::vector_memory_pool_spill_metrics()
                .offsets_try_grow_err_fallbacks
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
        offsets.extend_from_slice(new_offsets);
        Ok(())
    }

    fn into_offsets(mut self) -> OffsetPreloadSource {
        if let Some(lease) = self.lease.as_mut() {
            lease.free();
        }
        match self.offsets {
            Some(offsets) => OffsetPreloadSource::Writer(offsets),
            None => OffsetPreloadSource::ForcedOnDemand,
        }
    }
}

async fn open_shuffle_offsets_reader(
    scheduler: &Arc<ScanScheduler>,
    file: &ShuffleFile,
    expected_offsets: usize,
    num_batches: usize,
    num_partitions: usize,
) -> Result<FileReader> {
    let offsets_reader = file.open(scheduler).await?;
    let offsets_path = &file.path;
    let expected_offsets_u64 = u64::try_from(expected_offsets).map_err(|_| {
        Error::invalid_input(format!(
            "expected offset count {} cannot be represented as u64",
            expected_offsets
        ))
    })?;
    if offsets_reader.num_rows() != expected_offsets_u64 {
        return Err(Error::corrupt_file(
            offsets_path.clone(),
            format!(
                "offset count is {}, expected num_batches={} * num_partitions={} = {}",
                offsets_reader.num_rows(),
                num_batches,
                num_partitions,
                expected_offsets
            ),
        ));
    }
    let offsets_schema = offsets_reader.schema();
    let offset_field = offsets_schema.field("offset").ok_or_else(|| {
        Error::corrupt_file(
            offsets_path.clone(),
            "required non-null UInt64 column 'offset' is missing",
        )
    })?;
    if offset_field.data_type() != DataType::UInt64 || offset_field.nullable {
        return Err(Error::corrupt_file(
            offsets_path.clone(),
            format!(
                "column 'offset' must be non-null UInt64, found {:?} (nullable={})",
                offset_field.data_type(),
                offset_field.nullable
            ),
        ));
    }
    Ok(offsets_reader)
}

const MAX_OFFSETS_VALIDATION_BATCH_ROWS: usize = 1024 * 1024;
const MAX_OFFSETS_VALIDATION_READAHEAD: u32 = 16;
const MIN_OFFSETS_VALIDATION_BATCH_BYTES: usize = 64;

fn reserve_offsets_validation_stream(
    memory_pool: Option<&Arc<dyn MemoryPool>>,
    expected_offsets: usize,
) -> Result<(u32, Option<MemoryReservation>, usize)> {
    if expected_offsets == 0 {
        return Ok((1, None, 0));
    }
    let desired_rows = expected_offsets.clamp(1, MAX_OFFSETS_VALIDATION_BATCH_ROWS);
    let Some(pool) = memory_pool else {
        return Ok((MAX_OFFSETS_VALIDATION_BATCH_ROWS as u32, None, 0));
    };

    let reservation =
        MemoryConsumer::new("TwoFileShuffleReader::offsets_validation_stream").register(pool);
    let aligned_batch_bytes = |rows: usize| -> usize {
        rows.saturating_mul(std::mem::size_of::<u64>())
            .next_multiple_of(MIN_OFFSETS_VALIDATION_BATCH_BYTES)
            .max(MIN_OFFSETS_VALIDATION_BATCH_BYTES)
    };

    let mut batch_rows = match pool.memory_limit() {
        MemoryLimit::Finite(limit) => {
            let avail = limit.saturating_sub(pool.reserved());
            if avail < MIN_OFFSETS_VALIDATION_BATCH_BYTES {
                // Enter the reservation loop at the minimum 64-byte slice so
                // `try_grow` fails closed with DataFusion's `ResourcesExhausted`
                // (or succeeds cleanly without double-charging if memory freed
                // concurrently).
                1
            } else {
                let max_aligned_bytes = (avail / MIN_OFFSETS_VALIDATION_BATCH_BYTES)
                    * MIN_OFFSETS_VALIDATION_BATCH_BYTES;
                let max_rows = (max_aligned_bytes / std::mem::size_of::<u64>()).max(1);
                desired_rows.min(max_rows)
            }
        }
        MemoryLimit::Infinite | MemoryLimit::Unknown => desired_rows,
    };

    loop {
        let reserve_bytes = aligned_batch_bytes(batch_rows);
        match reservation.try_grow(reserve_bytes) {
            Ok(()) => {
                let batch_rows_u32 = u32::try_from(batch_rows).unwrap_or(u32::MAX);
                return Ok((batch_rows_u32, Some(reservation), reserve_bytes));
            }
            Err(err) => {
                if batch_rows > 1 {
                    batch_rows = (batch_rows / 2).max(1);
                } else {
                    return Err(Error::External {
                        source: Box::new(err),
                    });
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn load_shuffle_offsets_from_file(
    scheduler: &Arc<ScanScheduler>,
    file: &ShuffleFile,
    expected_offsets: usize,
    num_batches: usize,
    num_partitions: usize,
    data_rows: u64,
    partition_counts: &[u64],
    preload: bool,
    max_preloaded_offsets_bytes: usize,
    memory_pool: Option<&Arc<dyn MemoryPool>>,
) -> Result<ShuffleOffsets> {
    let offsets_path = &file.path;
    let offsets_reader = open_shuffle_offsets_reader(
        scheduler,
        file,
        expected_offsets,
        num_batches,
        num_partitions,
    )
    .await?;

    // Reserve validator counts and bounded validation stream buffers BEFORE
    // attempting optional preload so preload never starves validation and
    // zero-headroom pools fail closed with `ResourcesExhausted`.
    let mut validator = ShuffleOffsetsValidator::try_new(
        expected_offsets,
        num_partitions,
        data_rows,
        partition_counts,
        offsets_path,
        memory_pool,
    )?;
    let (validation_batch_rows, validation_stream_reservation, reserved_stream_bytes) =
        reserve_offsets_validation_stream(memory_pool, expected_offsets)?;

    let mut offsets_reservation: Option<MemoryReservation> = None;
    let mut offsets = if preload {
        if let Some(allocated) =
            try_allocate_preloaded_offsets(expected_offsets, max_preloaded_offsets_bytes)?
        {
            let cap_bytes = allocated
                .capacity()
                .saturating_mul(std::mem::size_of::<u64>());
            if let Some(reservation) = try_reserve_preloaded_offsets_in_pool(memory_pool, cap_bytes)
            {
                offsets_reservation = reservation;
                Some(allocated)
            } else {
                memory::vector_memory_pool_spill_metrics()
                    .offsets_try_grow_err_fallbacks
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    // Under a MemoryPool, reuse `stream_ranges_bounded` with the pre-reserved
    // validation chunk budget so `lance-encoding`'s structural decoder channel
    // never pre-schedules more rows than the reserved validation budget.
    let mut offsets_stream: Box<dyn RecordBatchStream + Unpin + 'static> = if expected_offsets == 0
    {
        Box::new(RecordBatchStreamAdapter::new(
            OFFSETS_SCHEMA.clone(),
            stream::empty(),
        ))
    } else if memory_pool.is_some() {
        let expected_offsets_u64 = u64::try_from(expected_offsets).map_err(|_| {
            Error::invalid_input(format!(
                "expected offset count {} cannot be represented as u64",
                expected_offsets
            ))
        })?;
        memory::stream_ranges_bounded(
            offsets_reader.clone(),
            OFFSETS_SCHEMA.clone(),
            vec![0..expected_offsets_u64],
            std::mem::size_of::<u64>(),
            Some(validation_batch_rows),
            memory_pool.and_then(|pool| memory::finite_pool_limit_u64(pool.as_ref())),
            memory::BoundedReadBudget::PreReserved {
                budget_bytes: reserved_stream_bytes,
            },
        )?
    } else {
        let raw_stream = offsets_reader
            .read_stream(
                ReadBatchParams::RangeFull,
                MAX_OFFSETS_VALIDATION_BATCH_ROWS as u32,
                MAX_OFFSETS_VALIDATION_READAHEAD,
                FilterExpression::no_filter(),
            )
            .await?;
        Box::new(RecordBatchStreamAdapter::new(
            OFFSETS_SCHEMA.clone(),
            raw_stream,
        ))
    };
    while let Some(batch) = offsets_stream.try_next().await? {
        let mut extra_batch_bytes = 0usize;
        if let Some(res) = validation_stream_reservation.as_ref() {
            let actual_batch_bytes: usize = batch
                .columns()
                .iter()
                .map(|col| col.get_buffer_memory_size())
                .sum();
            if actual_batch_bytes > reserved_stream_bytes {
                let delta = actual_batch_bytes - reserved_stream_bytes;
                if let Err(err) = res.try_grow(delta) {
                    if offsets.is_some() && offsets_reservation.is_some() {
                        offsets = None;
                        drop(offsets_reservation.take());
                        memory::vector_memory_pool_spill_metrics()
                            .offsets_try_grow_err_fallbacks
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if let Err(retry_err) = res.try_grow(delta) {
                            drop(batch);
                            return Err(Error::External {
                                source: Box::new(retry_err),
                            });
                        }
                    } else {
                        drop(batch);
                        return Err(Error::External {
                            source: Box::new(err),
                        });
                    }
                }
                extra_batch_bytes = delta;
            }
        }
        let offset_column = batch
            .column_by_name("offset")
            .and_then(|column| column.as_any().downcast_ref::<UInt64Array>())
            .ok_or_else(|| {
                Error::corrupt_file(
                    offsets_path.clone(),
                    "required UInt64 column 'offset' is missing from decoded batch",
                )
            })?;
        if offset_column.null_count() != 0 {
            return Err(Error::corrupt_file(
                offsets_path.clone(),
                format!(
                    "column 'offset' contains {} null values",
                    offset_column.null_count()
                ),
            ));
        }
        if offset_column.values().len() != offset_column.len() {
            return Err(Error::corrupt_file(
                offsets_path.clone(),
                format!(
                    "offset values buffer length {} does not match array length {}",
                    offset_column.values().len(),
                    offset_column.len()
                ),
            ));
        }
        let decoded = offset_column.values().as_ref();
        validator.push(decoded)?;
        if let Some(offsets) = offsets.as_mut() {
            offsets.extend_from_slice(decoded);
        }
        drop(batch);
        if extra_batch_bytes > 0
            && let Some(res) = validation_stream_reservation.as_ref()
        {
            res.shrink(extra_batch_bytes);
        }
    }
    drop(offsets_stream);
    drop(validation_stream_reservation);
    validator.finish()?;
    Ok(match offsets {
        Some(offsets)
            if should_preload_offsets(offsets.capacity(), max_preloaded_offsets_bytes)? =>
        {
            ShuffleOffsets::Preloaded {
                offsets,
                _reservation: offsets_reservation,
            }
        }
        _ => ShuffleOffsets::OnDemand(offsets_reader),
    })
}

struct ShuffleOffsetsValidator<'a> {
    expected_offsets: usize,
    num_partitions: usize,
    data_rows: u64,
    partition_counts: &'a [u64],
    offsets_path: &'a Path,
    decoded_offsets: usize,
    previous_offset: u64,
    decoded_partition_counts: Vec<u64>,
    _counts_reservation: Option<MemoryReservation>,
}

impl<'a> ShuffleOffsetsValidator<'a> {
    fn try_new(
        expected_offsets: usize,
        num_partitions: usize,
        data_rows: u64,
        partition_counts: &'a [u64],
        offsets_path: &'a Path,
        memory_pool: Option<&Arc<dyn MemoryPool>>,
    ) -> Result<Self> {
        let counts_bytes = num_partitions.saturating_mul(std::mem::size_of::<u64>());
        let counts_reservation = if counts_bytes > 0 {
            if let Some(pool) = memory_pool {
                let reservation =
                    MemoryConsumer::new("TwoFileShuffleReader::offsets_validator_counts")
                        .register(pool);
                reservation
                    .try_grow(counts_bytes)
                    .map_err(|err| Error::External {
                        source: Box::new(err),
                    })?;
                Some(reservation)
            } else {
                None
            }
        } else {
            None
        };
        Ok(Self {
            expected_offsets,
            num_partitions,
            data_rows,
            partition_counts,
            offsets_path,
            decoded_offsets: 0,
            previous_offset: 0,
            decoded_partition_counts: vec![0; num_partitions],
            _counts_reservation: counts_reservation,
        })
    }

    fn push(&mut self, offsets: &[u64]) -> Result<()> {
        for &offset in offsets {
            if self.decoded_offsets >= self.expected_offsets {
                return Err(Error::corrupt_file(
                    self.offsets_path.clone(),
                    format!(
                        "decoded more than the expected {} offsets",
                        self.expected_offsets
                    ),
                ));
            }
            if self.previous_offset > offset {
                return Err(Error::corrupt_file(
                    self.offsets_path.clone(),
                    format!(
                        "offsets are not monotonic at indices {} and {}: {} > {}",
                        self.decoded_offsets - 1,
                        self.decoded_offsets,
                        self.previous_offset,
                        offset
                    ),
                ));
            }

            let partition_id = self.decoded_offsets % self.num_partitions;
            self.decoded_partition_counts[partition_id] = self.decoded_partition_counts
                [partition_id]
                .checked_add(offset - self.previous_offset)
                .ok_or_else(|| {
                    Error::corrupt_file(
                        self.offsets_path.clone(),
                        format!("row count for partition {} overflows u64", partition_id),
                    )
                })?;
            self.previous_offset = offset;
            self.decoded_offsets += 1;
        }
        Ok(())
    }

    fn finish(self) -> Result<()> {
        if self.decoded_offsets != self.expected_offsets {
            return Err(Error::corrupt_file(
                self.offsets_path.clone(),
                format!(
                    "decoded {} offsets, expected {}",
                    self.decoded_offsets, self.expected_offsets
                ),
            ));
        }
        if self.previous_offset != self.data_rows {
            return Err(Error::corrupt_file(
                self.offsets_path.clone(),
                format!(
                    "final offset {} does not match shuffle data row count {}",
                    self.previous_offset, self.data_rows
                ),
            ));
        }
        if let Some((partition_id, (&decoded, &expected))) = self
            .decoded_partition_counts
            .iter()
            .zip(self.partition_counts)
            .enumerate()
            .find(|(_, (decoded, expected))| decoded != expected)
        {
            return Err(Error::corrupt_file(
                self.offsets_path.clone(),
                format!(
                    "offset-derived count {} for partition {} does not match expected count {}; offset-derived counts={:?} expected counts={:?}",
                    decoded,
                    partition_id,
                    expected,
                    self.decoded_partition_counts,
                    self.partition_counts
                ),
            ));
        }
        Ok(())
    }
}

/// Variable-width columns are uncommon in vector shuffle data. This fallback
/// keeps window planning bounded when one is present without claiming an exact
/// decoded size for values that have no fixed Arrow stride.
const VARIABLE_WIDTH_ROW_ESTIMATE_BYTES: usize = 64;
const WINDOW_ADMISSION_FIXED_HEADROOM_BYTES: usize = 1024 * 1024;

fn estimate_decoded_row_bytes(schema: &Schema) -> Result<usize> {
    let mut row_bytes = 0usize;
    for field in schema.fields() {
        let value_bytes = match field.data_type() {
            DataType::Boolean => 1,
            data_type => data_type
                .byte_width_opt()
                .unwrap_or(VARIABLE_WIDTH_ROW_ESTIMATE_BYTES),
        };
        row_bytes = row_bytes.checked_add(value_bytes).ok_or_else(|| {
            Error::invalid_input(format!(
                "decoded row-size estimate overflows usize at field '{}'",
                field.name()
            ))
        })?;
        if field.is_nullable() {
            // Arrow validity is bit-packed. One byte per row is deliberately
            // conservative and also covers small-buffer alignment overhead.
            row_bytes = row_bytes.checked_add(1).ok_or_else(|| {
                Error::invalid_input(format!(
                    "decoded row-size estimate overflows usize at nullable field '{}'",
                    field.name()
                ))
            })?;
        }
    }
    Ok(row_bytes.max(1))
}

fn plan_partition_window_end(
    partition_counts: &[u64],
    start_partition_id: usize,
    estimated_row_bytes: usize,
    max_decoded_bytes: usize,
) -> Result<usize> {
    if max_decoded_bytes == 0 {
        return Err(Error::invalid_input(
            "max_decoded_bytes must be greater than 0",
        ));
    }
    if start_partition_id >= partition_counts.len() {
        return Err(Error::invalid_input(format!(
            "start_partition_id={} is out of range [0, {})",
            start_partition_id,
            partition_counts.len()
        )));
    }

    let mut decoded_bytes = 0usize;
    let mut end_partition_id = start_partition_id;
    while end_partition_id < partition_counts.len() {
        let partition_rows = usize::try_from(partition_counts[end_partition_id]).map_err(|_| {
            Error::invalid_input(format!(
                "partition {} row count {} cannot be represented as usize",
                end_partition_id, partition_counts[end_partition_id]
            ))
        })?;
        let partition_bytes = partition_rows
            .checked_mul(estimated_row_bytes)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "decoded byte estimate overflows for partition {} with {} rows at {} bytes per row",
                    end_partition_id, partition_rows, estimated_row_bytes
                ))
            })?;

        if end_partition_id > start_partition_id
            && partition_bytes > max_decoded_bytes.saturating_sub(decoded_bytes)
        {
            break;
        }
        decoded_bytes = decoded_bytes.checked_add(partition_bytes).ok_or_else(|| {
            Error::invalid_input(format!(
                "decoded window byte estimate overflows at partition {}",
                end_partition_id
            ))
        })?;
        end_partition_id += 1;

        // A partition that exceeds the budget must make progress as a
        // singleton. Otherwise stop as soon as the target has been filled.
        if decoded_bytes >= max_decoded_bytes {
            break;
        }
    }
    Ok(end_partition_id)
}

fn conservative_window_admission_bytes(
    partition_counts: &[u64],
    partition_range: Range<usize>,
    estimated_row_bytes: usize,
) -> Result<usize> {
    let rows = partition_counts[partition_range]
        .iter()
        .try_fold(0usize, |total, count| {
            let count = usize::try_from(*count).map_err(|_| {
                Error::invalid_input(format!(
                    "partition row count {} cannot be represented as usize",
                    count
                ))
            })?;
            total
                .checked_add(count)
                .ok_or_else(|| Error::invalid_input("partition window row count overflows usize"))
        })?;
    if rows == 0 {
        return Ok(0);
    }
    conservative_partition_admission_bytes(rows, estimated_row_bytes)
}

#[doc(hidden)]
pub fn conservative_partition_admission_bytes(
    rows: usize,
    estimated_row_bytes: usize,
) -> Result<usize> {
    let value_bytes = rows.checked_mul(estimated_row_bytes).ok_or_else(|| {
        Error::invalid_input(format!(
            "decoded byte estimate overflows for {} rows at {} bytes per row",
            rows, estimated_row_bytes
        ))
    })?;
    // Arrow buffers and batch/array allocations add a small amount beyond the
    // fixed-width values. Reserve 25% plus fixed headroom before decoding; the
    // charge is reconciled to the allocation-backed size immediately after.
    value_bytes
        .checked_add(value_bytes / 4)
        .and_then(|bytes| bytes.checked_add(WINDOW_ADMISSION_FIXED_HEADROOM_BYTES))
        .ok_or_else(|| Error::invalid_input("partition window admission estimate overflows usize"))
}

type PartitionWindowReadPlan = (Vec<Range<u64>>, Vec<Vec<usize>>);

fn preloaded_window_ranges(
    offsets: &[u64],
    num_batches: usize,
    num_partitions: usize,
    partition_range: Range<usize>,
) -> Result<PartitionWindowReadPlan> {
    let window_len = partition_range.end - partition_range.start;
    let mut ranges = Vec::with_capacity(num_batches);
    let mut group_partition_counts = Vec::with_capacity(num_batches);

    for batch_idx in 0..num_batches {
        let group_base = batch_idx * num_partitions;
        let range_start_index = group_base + partition_range.start;
        let range_start = if range_start_index == 0 {
            0
        } else {
            offsets[range_start_index - 1]
        };
        let range_end = offsets[group_base + partition_range.end - 1];
        if range_start == range_end {
            continue;
        }

        let mut counts = Vec::with_capacity(window_len);
        let mut previous = range_start;
        for partition_id in partition_range.clone() {
            let end = offsets[group_base + partition_id];
            let count = usize::try_from(end - previous).map_err(|_| {
                Error::corrupt_file_named(
                    "shuffle_offsets.lance",
                    format!(
                        "row count {} for flush group {} partition {} cannot be represented as usize",
                        end - previous,
                        batch_idx,
                        partition_id
                    ),
                )
            })?;
            counts.push(count);
            previous = end;
        }
        ranges.push(range_start..range_end);
        group_partition_counts.push(counts);
    }
    Ok((ranges, group_partition_counts))
}

async fn split_partition_window_stream<S>(
    mut stream: S,
    window_len: usize,
    group_partition_counts: &[Vec<usize>],
) -> Result<(Vec<Vec<RecordBatch>>, usize)>
where
    S: Stream<Item = Result<RecordBatch>> + Unpin,
{
    let expected_rows = group_partition_counts
        .iter()
        .flatten()
        .try_fold(0usize, |total, count| total.checked_add(*count))
        .ok_or_else(|| {
            Error::corrupt_file_named("shuffle_data.lance", "window row count overflows usize")
        })?;
    let mut segments = group_partition_counts
        .iter()
        .flat_map(|counts| counts.iter().copied().enumerate())
        .filter(|(_, count)| *count != 0);
    let mut current_segment = segments.next();
    let mut segment_rows_read = 0usize;
    let mut actual_rows = 0usize;
    let mut materialized_decoded_bytes = 0usize;
    let mut partition_batches = vec![Vec::new(); window_len];

    while let Some(batch) = stream.try_next().await? {
        materialized_decoded_bytes =
            batch
                .columns()
                .iter()
                .try_fold(materialized_decoded_bytes, |total, array| {
                    total
                        .checked_add(array.get_array_memory_size())
                        .ok_or_else(|| {
                            Error::internal("decoded partition window byte count overflows usize")
                        })
                })?;
        let mut batch_offset = 0usize;
        while batch_offset < batch.num_rows() {
            let Some((partition_offset, segment_rows)) = current_segment else {
                return Err(Error::corrupt_file_named(
                    "shuffle_data.lance",
                    format!(
                        "decoded more than the expected {} rows for partition window",
                        expected_rows
                    ),
                ));
            };
            let remaining_in_segment = segment_rows - segment_rows_read;
            let rows_to_take = remaining_in_segment.min(batch.num_rows() - batch_offset);
            partition_batches[partition_offset].push(batch.slice(batch_offset, rows_to_take));
            batch_offset += rows_to_take;
            actual_rows = actual_rows.checked_add(rows_to_take).ok_or_else(|| {
                Error::corrupt_file_named(
                    "shuffle_data.lance",
                    "decoded window row count overflows usize",
                )
            })?;
            segment_rows_read += rows_to_take;
            if segment_rows_read == segment_rows {
                current_segment = segments.next();
                segment_rows_read = 0;
            }
        }
    }

    if current_segment.is_some() {
        return Err(Error::corrupt_file_named(
            "shuffle_data.lance",
            format!(
                "decoded {} rows for partition window, expected {}",
                actual_rows, expected_rows
            ),
        ));
    }
    Ok((partition_batches, materialized_decoded_bytes))
}

#[lance_derive::async_trait]
impl ShuffleReader for TwoFileShuffleReader {
    async fn read_partition(
        &self,
        partition_id: usize,
    ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
        if partition_id >= self.num_partitions {
            return Ok(None);
        }
        if self.partition_counts[partition_id] == 0 {
            return Ok(None);
        }

        let ranges = self.partition_ranges(partition_id).await?;
        if ranges.is_empty() {
            return Ok(None);
        }

        let schema: Schema = self.file_reader.schema().as_ref().into();
        let (batch_rows, batch_readahead) = shuffle_read_batch_rows_and_readahead(
            self.estimated_row_bytes,
            self.effective_memory_limit(),
        );
        memory::vector_memory_pool_spill_metrics()
            .shuffle_read_ranges_issued
            .fetch_add(ranges.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let stream = self
            .file_reader
            .read_stream(
                ReadBatchParams::Ranges(ranges.into()),
                batch_rows,
                batch_readahead,
                FilterExpression::no_filter(),
            )
            .await?;
        Ok(Some(Box::new(RecordBatchStreamAdapter::new(
            Arc::new(schema),
            stream,
        ))))
    }

    async fn read_partition_bounded(
        &self,
        partition_id: usize,
        budget: memory::BoundedReadBudget,
    ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
        if partition_id >= self.num_partitions {
            return Ok(None);
        }
        if self.partition_counts[partition_id] == 0 {
            return Ok(None);
        }

        let ranges = self.partition_ranges(partition_id).await?;
        if ranges.is_empty() {
            return Ok(None);
        }

        let schema: Schema = self.file_reader.schema().as_ref().into();
        Ok(Some(memory::stream_ranges_bounded(
            self.file_reader.clone(),
            Arc::new(schema),
            ranges,
            self.estimated_row_bytes,
            None,
            self.effective_memory_limit(),
            budget,
        )?))
    }

    fn plan_partition_window(
        &self,
        start_partition_id: usize,
        max_decoded_bytes: usize,
    ) -> Result<ShufflePartitionWindowPlan> {
        if start_partition_id >= self.num_partitions {
            return Err(Error::invalid_input(format!(
                "start_partition_id={} is out of range [0, {})",
                start_partition_id, self.num_partitions
            )));
        }
        let end_partition_id = match &self.offsets {
            ShuffleOffsets::Preloaded { .. } => plan_partition_window_end(
                &self.partition_counts,
                start_partition_id,
                self.estimated_row_bytes,
                max_decoded_bytes,
            )?,
            ShuffleOffsets::OnDemand(_) => start_partition_id.checked_add(1).ok_or_else(|| {
                Error::invalid_input(format!(
                    "start_partition_id={} cannot be advanced",
                    start_partition_id
                ))
            })?,
        };
        let partition_range = start_partition_id..end_partition_id;
        let estimated_decoded_bytes = conservative_window_admission_bytes(
            &self.partition_counts,
            partition_range.clone(),
            self.estimated_row_bytes,
        )?;
        Ok(ShufflePartitionWindowPlan {
            partition_range,
            estimated_decoded_bytes,
        })
    }

    async fn read_partition_window(
        &self,
        start_partition_id: usize,
        max_decoded_bytes: usize,
    ) -> Result<ShufflePartitionWindow> {
        if max_decoded_bytes == 0 {
            return Err(Error::invalid_input(
                "max_decoded_bytes must be greater than 0",
            ));
        }

        let ShuffleOffsets::Preloaded { offsets, .. } = &self.offsets else {
            // The bounded-memory offsets fallback retains the legacy singleton
            // path because coalescing would otherwise re-read many offset rows.
            let end = start_partition_id.checked_add(1).ok_or_else(|| {
                Error::invalid_input(format!(
                    "start_partition_id={} cannot be advanced",
                    start_partition_id
                ))
            })?;
            let data = self.read_partition(start_partition_id).await?;
            return Ok(ShufflePartitionWindow {
                partition_range: start_partition_id..end,
                partitions: vec![ShufflePartition {
                    partition_id: start_partition_id,
                    data,
                }],
                materialized_decoded_bytes: None,
            });
        };

        let partition_range = self
            .plan_partition_window(start_partition_id, max_decoded_bytes)?
            .partition_range;
        let (ranges, group_partition_counts) = preloaded_window_ranges(
            offsets,
            self.num_batches,
            self.num_partitions,
            partition_range.clone(),
        )?;
        let schema: Schema = self.file_reader.schema().as_ref().into();
        let schema = Arc::new(schema);

        let (partition_batches, materialized_decoded_bytes) = if ranges.is_empty() {
            (vec![Vec::new(); partition_range.len()], 0)
        } else {
            let memory_limit = self.effective_memory_limit();
            let (batch_rows, batch_readahead) =
                if lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some() {
                    shuffle_read_batch_rows_and_readahead(self.estimated_row_bytes, memory_limit)
                } else {
                    (
                        u32::MAX,
                        default_shuffle_read_batch_readahead_for_limit(memory_limit),
                    )
                };
            memory::vector_memory_pool_spill_metrics()
                .shuffle_read_ranges_issued
                .fetch_add(ranges.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let stream = self
                .file_reader
                .read_stream(
                    ReadBatchParams::Ranges(ranges.into()),
                    batch_rows,
                    batch_readahead,
                    FilterExpression::no_filter(),
                )
                .await?;
            split_partition_window_stream(stream, partition_range.len(), &group_partition_counts)
                .await?
        };

        let partitions = partition_range
            .clone()
            .zip(partition_batches)
            .map(|(partition_id, batches)| {
                let data = if batches.is_empty() {
                    None
                } else {
                    let stream = futures::stream::iter(batches.into_iter().map(Ok));
                    Some(
                        Box::new(RecordBatchStreamAdapter::new(schema.clone(), stream))
                            as Box<dyn RecordBatchStream + Unpin + 'static>,
                    )
                };
                ShufflePartition { partition_id, data }
            })
            .collect();

        Ok(ShufflePartitionWindow {
            partition_range,
            partitions,
            materialized_decoded_bytes: Some(materialized_decoded_bytes),
        })
    }

    fn partition_size(&self, partition_id: usize) -> Result<usize> {
        Ok(self
            .partition_counts
            .get(partition_id)
            .copied()
            .unwrap_or(0) as usize)
    }

    fn total_loss(&self) -> Option<f64> {
        Some(self.total_loss)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{Int32Array, RecordBatch, UInt32Array};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use futures::stream;
    use lance_arrow::RecordBatchExt;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_io::spill::LocalSpillStore;
    use lance_io::stream::RecordBatchStreamAdapter;
    use rstest::rstest;

    use crate::vector::{LOSS_METADATA_KEY, PART_ID_COLUMN};

    /// Create a test batch with partition IDs, an int column, and optional loss metadata.
    fn make_batch(part_ids: &[u32], values: &[i32], loss: Option<f64>) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new(PART_ID_COLUMN, DataType::UInt32, false),
            Field::new("val", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt32Array::from(part_ids.to_vec())),
                Arc::new(Int32Array::from(values.to_vec())),
            ],
        )
        .unwrap();
        if let Some(loss_val) = loss {
            batch
                .add_metadata(LOSS_METADATA_KEY.to_owned(), loss_val.to_string())
                .unwrap()
        } else {
            batch
        }
    }

    fn batches_to_stream(
        batches: Vec<RecordBatch>,
    ) -> Box<dyn RecordBatchStream + Unpin + 'static> {
        let schema = batches[0].schema();
        let stream = stream::iter(batches.into_iter().map(Ok));
        Box::new(RecordBatchStreamAdapter::new(schema, stream))
    }

    /// Collect all rows from a partition into a single RecordBatch.
    async fn collect_partition(
        reader: &dyn ShuffleReader,
        partition_id: usize,
    ) -> Option<RecordBatch> {
        let stream = reader.read_partition(partition_id).await.unwrap()?;
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        if batches.is_empty() {
            return None;
        }
        Some(arrow::compute::concat_batches(&batches[0].schema(), &batches).unwrap())
    }

    async fn collect_values(mut stream: Box<dyn RecordBatchStream + Unpin + 'static>) -> Vec<i32> {
        let mut values = Vec::new();
        while let Some(batch) = stream.try_next().await.unwrap() {
            let batch_values: &Int32Array = batch["val"].as_primitive();
            values.extend_from_slice(batch_values.values());
        }
        values
    }

    /// A shuffler that owns its scratch directory has to keep it alive for the
    /// reader it produced, not just for itself: `IvfIndexBuilder` declares
    /// `shuffler` before `shuffle_reader`, so on drop the reader outlives the
    /// shuffler, and it hands reader clones to its sub-builders.
    ///
    /// Both shufflers are covered because `create_shuffler` picks between them on
    /// `LANCE_LEGACY_SHUFFLER`, which no test sets; what this pins is that either
    /// shuffler, once it owns a directory, hands the guard to its reader.
    #[rstest]
    #[case::two_file(false)]
    #[case::legacy(true)]
    #[tokio::test]
    async fn test_owned_scratch_dir_outlives_the_shuffler(#[case] use_legacy: bool) {
        let scratch_dir = Arc::new(tempfile::TempDir::new().unwrap());
        let scratch_path = scratch_dir.path().to_path_buf();
        let scratch = ScratchDir::owning(scratch_dir).unwrap();

        let shuffler: Box<dyn Shuffler> = if use_legacy {
            Box::new(IvfShuffler::new_in(scratch, 2))
        } else {
            Box::new(TwoFileShuffler::new_in(scratch, 2))
        };
        let reader = shuffler
            .shuffle(batches_to_stream(vec![make_batch(
                &[0, 1, 0],
                &[10, 20, 30],
                None,
            )]))
            .await
            .unwrap();

        drop(shuffler);
        assert!(
            scratch_path.is_dir(),
            "dropping the shuffler removed the directory the reader still reads from: {scratch_path:?}"
        );
        let partition = collect_partition(reader.as_ref(), 0).await.unwrap();
        let vals: &Int32Array = partition.column_by_name("val").unwrap().as_primitive();
        let mut values: Vec<i32> = vals.iter().map(|x| x.unwrap()).collect();
        values.sort();
        assert_eq!(values, vec![10, 30]);

        drop(reader);
        assert!(
            !scratch_path.exists(),
            "the scratch directory outlived the last reader holding it: {scratch_path:?}"
        );
    }

    #[tokio::test]
    async fn test_two_file_shuffler_round_trip() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let num_partitions = 3;

        // Partition 0: rows with values 10, 40
        // Partition 1: rows with values 20, 50
        // Partition 2: rows with values 30
        let batch = make_batch(&[0, 1, 2, 0, 1], &[10, 20, 30, 40, 50], None);

        let shuffler = TwoFileShuffler::new(output_dir.clone(), num_partitions);
        let stream = batches_to_stream(vec![batch]);
        let reader = shuffler.shuffle(stream).await.unwrap();

        let storage = Arc::new(Storage::local());
        let scheduler =
            ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(&storage));
        for filename in ["shuffle_data.lance", "shuffle_offsets.lance"] {
            let file_reader = FileReader::try_open(
                scheduler
                    .open_file(
                        &output_dir.clone().join(filename),
                        &CachedFileSize::unknown(),
                    )
                    .await
                    .unwrap(),
                None,
                Arc::<DecoderPlugins>::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            assert_eq!(file_reader.version(), ConcreteFileVersion::V2_1);
        }

        // Verify partition sizes
        assert_eq!(reader.partition_size(0).unwrap(), 2);
        assert_eq!(reader.partition_size(1).unwrap(), 2);
        assert_eq!(reader.partition_size(2).unwrap(), 1);

        // Verify partition 0 data
        let p0 = collect_partition(reader.as_ref(), 0).await.unwrap();
        let vals: &Int32Array = p0.column_by_name("val").unwrap().as_primitive();
        let mut v: Vec<i32> = vals.iter().map(|x| x.unwrap()).collect();
        v.sort();
        assert_eq!(v, vec![10, 40]);

        // Verify partition 1 data
        let p1 = collect_partition(reader.as_ref(), 1).await.unwrap();
        let vals: &Int32Array = p1.column_by_name("val").unwrap().as_primitive();
        let mut v: Vec<i32> = vals.iter().map(|x| x.unwrap()).collect();
        v.sort();
        assert_eq!(v, vec![20, 50]);

        // Verify partition 2 data
        let p2 = collect_partition(reader.as_ref(), 2).await.unwrap();
        let vals: &Int32Array = p2.column_by_name("val").unwrap().as_primitive();
        let v: Vec<i32> = vals.iter().map(|x| x.unwrap()).collect();
        assert_eq!(v, vec![30]);

        // Out of range partition returns None
        assert!(reader.read_partition(3).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_two_file_shuffler_empty_first_batch() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let empty_batch = make_batch(&[], &[], None);
        let data_batch = make_batch(&[1, 0, 1], &[10, 20, 30], None);

        let shuffler = TwoFileShuffler::new(output_dir, 2);
        let stream = batches_to_stream(vec![empty_batch, data_batch]);
        let reader = shuffler.shuffle(stream).await.unwrap();

        assert_eq!(reader.partition_size(0).unwrap(), 1);
        assert_eq!(reader.partition_size(1).unwrap(), 2);

        let expected_schema = ArrowSchema::new(vec![Field::new("val", DataType::Int32, false)]);
        let p0 = collect_partition(reader.as_ref(), 0).await.unwrap();
        assert_eq!(p0.schema().as_ref(), &expected_schema);
        let p0_values: &Int32Array = p0["val"].as_primitive();
        assert_eq!(p0_values.values(), &[20]);

        let p1 = collect_partition(reader.as_ref(), 1).await.unwrap();
        assert_eq!(p1.schema().as_ref(), &expected_schema);
        let p1_values: &Int32Array = p1["val"].as_primitive();
        assert_eq!(p1_values.values(), &[10, 30]);
    }

    #[tokio::test]
    async fn test_two_file_shuffler_empty_partitions() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let num_partitions = 5;

        // Only use partitions 0 and 3, leaving 1, 2, 4 empty
        let batch = make_batch(&[0, 3, 0, 3], &[10, 20, 30, 40], None);

        let shuffler = TwoFileShuffler::new(output_dir, num_partitions);
        let stream = batches_to_stream(vec![batch]);
        let reader = shuffler.shuffle(stream).await.unwrap();

        assert_eq!(reader.partition_size(0).unwrap(), 2);
        assert_eq!(reader.partition_size(1).unwrap(), 0);
        assert_eq!(reader.partition_size(2).unwrap(), 0);
        assert_eq!(reader.partition_size(3).unwrap(), 2);
        assert_eq!(reader.partition_size(4).unwrap(), 0);

        assert!(reader.read_partition(1).await.unwrap().is_none());
        assert!(reader.read_partition(2).await.unwrap().is_none());
        assert!(reader.read_partition(4).await.unwrap().is_none());

        let p0 = collect_partition(reader.as_ref(), 0).await.unwrap();
        assert_eq!(p0.num_rows(), 2);
        let p3 = collect_partition(reader.as_ref(), 3).await.unwrap();
        assert_eq!(p3.num_rows(), 2);
    }

    #[tokio::test]
    async fn test_two_file_shuffler_loss_tracking() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let num_partitions = 2;

        let batch1 = make_batch(&[0, 1], &[10, 20], Some(1.5));
        let batch2 = make_batch(&[0, 1], &[30, 40], Some(2.5));
        let batch3 = make_batch(&[0], &[50], Some(0.25));

        let shuffler = TwoFileShuffler::new(output_dir, num_partitions);
        let stream = batches_to_stream(vec![batch1, batch2, batch3]);
        let reader = shuffler.shuffle(stream).await.unwrap();

        let loss = reader.total_loss().unwrap();
        assert!((loss - 4.25).abs() < 1e-10, "expected 4.25, got {}", loss);
    }

    #[tokio::test]
    async fn test_two_file_shuffler_single_batch() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let num_partitions = 2;

        let batch = make_batch(&[1, 0], &[100, 200], Some(3.0));

        let shuffler = TwoFileShuffler::new(output_dir, num_partitions);
        let stream = batches_to_stream(vec![batch]);
        let reader = shuffler.shuffle(stream).await.unwrap();

        assert_eq!(reader.partition_size(0).unwrap(), 1);
        assert_eq!(reader.partition_size(1).unwrap(), 1);

        let p0 = collect_partition(reader.as_ref(), 0).await.unwrap();
        let vals: &Int32Array = p0.column_by_name("val").unwrap().as_primitive();
        assert_eq!(vals.value(0), 200);

        let p1 = collect_partition(reader.as_ref(), 1).await.unwrap();
        let vals: &Int32Array = p1.column_by_name("val").unwrap().as_primitive();
        assert_eq!(vals.value(0), 100);

        assert!((reader.total_loss().unwrap() - 3.0).abs() < 1e-10);
    }

    #[tokio::test]
    async fn test_two_file_shuffler_multiple_batches() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let num_partitions = 3;

        // Use a very small batch size to force multiple write batches
        // Each i32 is 4 bytes, each u32 is 4 bytes, so ~8 bytes/row.
        // With a small batch_size_bytes, we get multiple rechunked batches.
        let batch1 = make_batch(&[0, 1, 2], &[10, 20, 30], Some(1.0));
        let batch2 = make_batch(&[2, 0, 1], &[40, 50, 60], Some(2.0));
        let batch3 = make_batch(&[1, 2, 0], &[70, 80, 90], Some(3.0));

        let shuffler = TwoFileShuffler::new(output_dir, num_partitions)
            // Set very small batch size to force multiple batches
            .with_batch_size_bytes(16);
        let stream = batches_to_stream(vec![batch1, batch2, batch3]);
        let reader = shuffler.shuffle(stream).await.unwrap();

        // Partition 0 should have values: 10, 50, 90
        assert_eq!(reader.partition_size(0).unwrap(), 3);
        let p0 = collect_partition(reader.as_ref(), 0).await.unwrap();
        let vals: &Int32Array = p0.column_by_name("val").unwrap().as_primitive();
        let mut v: Vec<i32> = vals.iter().map(|x| x.unwrap()).collect();
        v.sort();
        assert_eq!(v, vec![10, 50, 90]);

        // Partition 1 should have values: 20, 60, 70
        assert_eq!(reader.partition_size(1).unwrap(), 3);
        let p1 = collect_partition(reader.as_ref(), 1).await.unwrap();
        let vals: &Int32Array = p1.column_by_name("val").unwrap().as_primitive();
        let mut v: Vec<i32> = vals.iter().map(|x| x.unwrap()).collect();
        v.sort();
        assert_eq!(v, vec![20, 60, 70]);

        // Partition 2 should have values: 30, 40, 80
        assert_eq!(reader.partition_size(2).unwrap(), 3);
        let p2 = collect_partition(reader.as_ref(), 2).await.unwrap();
        let vals: &Int32Array = p2.column_by_name("val").unwrap().as_primitive();
        let mut v: Vec<i32> = vals.iter().map(|x| x.unwrap()).collect();
        v.sort();
        assert_eq!(v, vec![30, 40, 80]);

        assert!((reader.total_loss().unwrap() - 6.0).abs() < 1e-10);
    }

    #[tokio::test]
    async fn test_two_file_shuffler_four_flush_groups_with_empty_partitions() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let num_partitions = 5;

        // Each input batch is flushed independently. Partition 4 is empty in
        // every group, while the other partitions exercise empty ranges at the
        // beginning, middle, and end of individual groups.
        let batch1 = make_batch(&[0, 2], &[10, 20], None);
        let batch2 = make_batch(&[1, 3], &[30, 40], None);
        let batch3 = make_batch(&[0, 3], &[50, 60], None);
        let batch4 = make_batch(&[3], &[70], None);

        let shuffler =
            TwoFileShuffler::new(output_dir.clone(), num_partitions).with_batch_size_bytes(1);
        let reader = shuffler
            .shuffle(batches_to_stream(vec![batch1, batch2, batch3, batch4]))
            .await
            .unwrap();

        let expected = [vec![10, 50], vec![30], vec![20], vec![40, 60, 70]];
        for (partition_id, expected_values) in expected.iter().enumerate() {
            assert_eq!(
                reader.partition_size(partition_id).unwrap(),
                expected_values.len()
            );
            let partition = collect_partition(reader.as_ref(), partition_id)
                .await
                .unwrap();
            let values: &Int32Array = partition["val"].as_primitive();
            assert_eq!(values.values(), expected_values);
        }
        assert_eq!(reader.partition_size(4).unwrap(), 0);
        assert!(reader.read_partition(4).await.unwrap().is_none());

        // Force the bounded-memory fallback and verify its u64 range reads
        // produce the same partition order and empty-partition behavior.
        let fallback_reader = TwoFileShuffleReader::try_new_with_preload_limit(
            Arc::new(Storage::local()),
            output_dir,
            num_partitions,
            4,
            vec![2, 1, 1, 3, 0],
            0.0,
            None,
            0,
            OffsetPreloadSource::Sidecar,
        )
        .await
        .unwrap();
        for (partition_id, expected_values) in expected.iter().enumerate() {
            let partition = collect_partition(fallback_reader.as_ref(), partition_id)
                .await
                .unwrap();
            let values: &Int32Array = partition["val"].as_primitive();
            assert_eq!(values.values(), expected_values);
        }
        assert!(fallback_reader.read_partition(4).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_partition_windows_match_singletons_with_hotspot_and_empty_boundaries() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let num_partitions = 6;

        // Four flush groups, with empty partitions at the beginning, middle,
        // and end. Partition 2 is deliberately much larger than its neighbors.
        let batch1 = make_batch(&[1, 2, 2, 2], &[10, 20, 21, 22], None);
        let batch2 = make_batch(&[2, 2, 4], &[23, 24, 40], None);
        let batch3 = make_batch(&[1, 2, 2], &[11, 25, 26], None);
        let batch4 = make_batch(&[2, 2, 2], &[27, 28, 29], None);
        let reader = TwoFileShuffler::new(output_dir, num_partitions)
            .with_batch_size_bytes(1)
            .shuffle(batches_to_stream(vec![batch1, batch2, batch3, batch4]))
            .await
            .unwrap();

        let mut singleton_values = Vec::with_capacity(num_partitions);
        for partition_id in 0..num_partitions {
            let values = match reader.read_partition(partition_id).await.unwrap() {
                Some(stream) => collect_values(stream).await,
                None => Vec::new(),
            };
            singleton_values.push(values);
        }

        // The decoded schema is one Int32 (4 bytes). A 12-byte target fits the
        // first empty + two-row partition, while the ten-row hotspot is forced
        // into a singleton window.
        let mut next_partition_id = 0;
        let mut ranges = Vec::new();
        let mut admission_bytes = Vec::new();
        let mut window_values = vec![Vec::new(); num_partitions];
        while next_partition_id < num_partitions {
            let plan = reader.plan_partition_window(next_partition_id, 12).unwrap();
            let window = reader
                .read_partition_window(next_partition_id, 12)
                .await
                .unwrap();
            assert_eq!(window.partition_range, plan.partition_range);
            assert!(window.materialized_decoded_bytes.is_some());
            assert_eq!(window.partitions.len(), window.partition_range.len());
            ranges.push(window.partition_range.clone());
            admission_bytes.push(plan.estimated_decoded_bytes);
            next_partition_id = window.partition_range.end;
            for partition in window.partitions {
                if let Some(stream) = partition.data {
                    window_values[partition.partition_id] = collect_values(stream).await;
                }
            }
        }

        assert_eq!(ranges, vec![0..2, 2..3, 3..6]);
        assert!(admission_bytes[1] > admission_bytes[0]);
        assert!(admission_bytes[1] > admission_bytes[2]);
        assert_eq!(window_values, singleton_values);
        assert_eq!(window_values[0], Vec::<i32>::new());
        assert_eq!(window_values[2].len(), 10);
        assert_eq!(window_values[5], Vec::<i32>::new());
    }

    #[rstest]
    #[case::forced(
        OffsetPreloadSource::ForcedOnDemand,
        DEFAULT_MAX_PRELOADED_OFFSETS_BYTES
    )]
    #[case::zero_cap(OffsetPreloadSource::Sidecar, 0)]
    #[tokio::test]
    async fn test_on_demand_offsets_single_partition(
        #[case] offset_source: OffsetPreloadSource,
        #[case] max_preloaded_offsets_bytes: usize,
        #[values(1, 3)] num_batches: usize,
    ) {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let expected_values: Vec<i32> = (1..=num_batches as i32 * 2).map(|v| v * 10).collect();
        let batches = expected_values
            .chunks(2)
            .map(|values| make_batch(&[0, 0], values, None))
            .collect();
        let reader = TwoFileShuffler::new(output_dir.clone(), 1)
            .with_batch_size_bytes(1)
            .shuffle(batches_to_stream(batches))
            .await
            .unwrap();

        let preloaded = collect_partition(reader.as_ref(), 0).await.unwrap();
        let values: &Int32Array = preloaded["val"].as_primitive();
        assert_eq!(values.values(), &expected_values);
        drop(reader);

        let on_demand = TwoFileShuffleReader::try_new_with_preload_limit(
            Arc::new(Storage::local()),
            output_dir,
            1,
            num_batches as u64,
            vec![expected_values.len() as u64],
            0.0,
            None,
            max_preloaded_offsets_bytes,
            offset_source,
        )
        .await
        .unwrap();
        assert_eq!(on_demand.partition_size(0).unwrap(), expected_values.len());
        let partition = collect_partition(on_demand.as_ref(), 0).await.unwrap();
        let values: &Int32Array = partition["val"].as_primitive();
        assert_eq!(values.values(), &expected_values);
    }

    #[tokio::test]
    async fn test_on_demand_offsets_window_falls_back_to_singleton() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let reader = TwoFileShuffler::new(output_dir.clone(), 3)
            .with_batch_size_bytes(1)
            .shuffle(batches_to_stream(vec![
                make_batch(&[0, 1], &[10, 20], None),
                make_batch(&[1, 2], &[30, 40], None),
            ]))
            .await
            .unwrap();
        drop(reader);

        let fallback_reader = TwoFileShuffleReader::try_new_with_preload_limit(
            Arc::new(Storage::local()),
            output_dir.clone(),
            3,
            2,
            vec![1, 2, 1],
            0.0,
            None,
            0,
            OffsetPreloadSource::Sidecar,
        )
        .await
        .unwrap();
        let window = fallback_reader
            .read_partition_window(1, DEFAULT_PARTITION_WINDOW_BYTES)
            .await
            .unwrap();
        assert_eq!(window.partition_range, 1..2);
        assert_eq!(window.partitions.len(), 1);
        assert_eq!(window.partitions[0].partition_id, 1);

        // Writer-side offsets that exceed the byte cap must take the same
        // sidecar on-demand path rather than staying Preloaded.
        let over_limit_reader = TwoFileShuffleReader::try_new_with_preload_limit(
            Arc::new(Storage::local()),
            output_dir,
            3,
            2,
            vec![1, 2, 1],
            0.0,
            None,
            0,
            OffsetPreloadSource::Writer(vec![1, 2, 2, 2, 3, 4]),
        )
        .await
        .unwrap();
        let window = over_limit_reader
            .read_partition_window(1, DEFAULT_PARTITION_WINDOW_BYTES)
            .await
            .unwrap();
        assert_eq!(window.partition_range, 1..2);
        let partition = collect_partition(over_limit_reader.as_ref(), 1)
            .await
            .unwrap();
        let values: &Int32Array = partition["val"].as_primitive();
        assert_eq!(values.values(), &[20, 30]);
    }

    #[test]
    fn test_shuffle_cgroup_defaults_and_env_precedence() {
        assert_eq!(
            default_shuffle_batch_bytes_for_limit(Some(256 * 1024 * 1024)),
            16 * 1024 * 1024
        );
        assert_eq!(
            default_shuffle_batch_bytes_for_limit(Some(2 * 1024 * 1024 * 1024)),
            DEFAULT_SHUFFLE_BATCH_BYTES
        );
        assert_eq!(
            default_shuffle_batch_bytes_for_limit(None),
            DEFAULT_SHUFFLE_BATCH_BYTES
        );
        assert_eq!(
            parse_max_preloaded_offsets_bytes_for_limit(
                Err(VarError::NotPresent),
                Some(256 * 1024 * 1024)
            )
            .unwrap(),
            8 * 1024 * 1024
        );
        assert_eq!(
            parse_max_preloaded_offsets_bytes_for_limit(
                Err(VarError::NotPresent),
                Some(2 * 1024 * 1024 * 1024)
            )
            .unwrap(),
            DEFAULT_MAX_PRELOADED_OFFSETS_BYTES
        );
        assert_eq!(
            parse_max_preloaded_offsets_bytes_for_limit(
                Ok("12345".to_string()),
                Some(256 * 1024 * 1024)
            )
            .unwrap(),
            12345
        );
    }

    #[rstest::rstest]
    #[case::disabled(0, 1)]
    #[case::too_small(47, 1)]
    #[case::exact_fit(48, 3)]
    #[case::raised(536_870_912, 3)]
    #[tokio::test]
    async fn test_shuffle_offset_preload_environment(
        #[case] limit: usize,
        #[case] window_end: usize,
        #[values(false, true)] use_spill: bool,
    ) {
        const CHILD_ENV: &str = "LANCE_TEST_SHUFFLE_OFFSET_PRELOAD_CHILD";
        if std::env::var_os(CHILD_ENV).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    std::thread::current().name().unwrap(),
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .env(MAX_PRELOADED_OFFSETS_BYTES_ENV, limit.to_string())
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child test failed: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
            return;
        }
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let shuffler = TwoFileShuffler::new(output_dir.clone(), 3).with_batch_size_bytes(1);
        let data = batches_to_stream(vec![
            make_batch(&[0, 1], &[10, 20], None),
            make_batch(&[1, 2], &[30, 40], None),
        ]);
        let reader = if use_spill {
            let store = LocalSpillStore::new().unwrap();
            let reader = shuffler
                .shuffle_with_spill_store(data, Some(&store))
                .await
                .unwrap();
            assert_eq!(store.metrics().snapshot().files_created, 2);
            reader
        } else {
            shuffler.shuffle(data).await.unwrap()
        };

        assert_eq!(reader.partition_size(0).unwrap(), 1);
        assert_eq!(reader.partition_size(1).unwrap(), 2);
        assert_eq!(reader.partition_size(2).unwrap(), 1);
        let p1 = collect_partition(reader.as_ref(), 1).await.unwrap();
        let values: &Int32Array = p1["val"].as_primitive();
        assert_eq!(values.values(), &[20, 30]);
        let window = reader
            .read_partition_window(0, DEFAULT_PARTITION_WINDOW_BYTES)
            .await
            .unwrap();
        assert_eq!(window.partition_range, 0..window_end);

        // Only the path-backed shuffle can be reopened by directory.
        if use_spill {
            return;
        }
        let reopened = TwoFileShuffleReader::try_new(
            Arc::new(Storage::local()),
            output_dir,
            3,
            2,
            vec![1, 2, 1],
            0.0,
            None,
        )
        .await
        .unwrap();
        let window = reopened
            .read_partition_window(0, DEFAULT_PARTITION_WINDOW_BYTES)
            .await
            .unwrap();
        assert_eq!(window.partition_range, 0..window_end);
        let p1 = collect_partition(reopened.as_ref(), 1).await.unwrap();
        let values: &Int32Array = p1["val"].as_primitive();
        assert_eq!(values.values(), &[20, 30]);
    }

    #[rstest::rstest]
    #[case::unset(None, 256 * 1024 * 1024)]
    #[case::disabled(Some("0"), 0)]
    #[case::raised(Some("536870912"), 512 * 1024 * 1024)]
    #[case::whitespace(Some(" 48 "), 48)]
    fn test_parse_max_preloaded_offsets_bytes(
        #[case] value: Option<&str>,
        #[case] expected: usize,
    ) {
        assert_eq!(
            parse_max_preloaded_offsets_bytes(value.map(str::to_owned).ok_or(VarError::NotPresent))
                .unwrap(),
            expected
        );
    }

    #[rstest::rstest]
    #[case::empty("")]
    #[case::negative("-1")]
    #[case::suffix("512MiB")]
    #[case::overflow("18446744073709551616")]
    fn test_parse_max_preloaded_offsets_bytes_rejects_invalid(#[case] value: &str) {
        let error = parse_max_preloaded_offsets_bytes(Ok(value.to_owned())).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        let message = error.to_string();
        assert!(message.contains(MAX_PRELOADED_OFFSETS_BYTES_ENV));
        assert!(message.contains(&format!("{value:?}")));
    }

    #[tokio::test]
    async fn test_forced_on_demand_does_not_repreload_when_logical_size_fits() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let reader = TwoFileShuffler::new(output_dir.clone(), 3)
            .with_batch_size_bytes(1)
            .shuffle(batches_to_stream(vec![
                make_batch(&[0, 1], &[10, 20], None),
                make_batch(&[1, 2], &[30, 40], None),
            ]))
            .await
            .unwrap();
        drop(reader);

        // Logical table is 2 batches * 3 partitions * 8 bytes = 48 bytes, well
        // under the default 256 MiB cap. ForcedOnDemand must still stay
        // on-demand instead of retrying a full sidecar preload.
        let forced = TwoFileShuffleReader::try_new_with_preload_limit(
            Arc::new(Storage::local()),
            output_dir.clone(),
            3,
            2,
            vec![1, 2, 1],
            0.0,
            None,
            DEFAULT_MAX_PRELOADED_OFFSETS_BYTES,
            OffsetPreloadSource::ForcedOnDemand,
        )
        .await
        .unwrap();
        let forced_plan = forced
            .plan_partition_window(0, DEFAULT_PARTITION_WINDOW_BYTES)
            .unwrap();
        assert_eq!(
            forced_plan.partition_range,
            0..1,
            "ForcedOnDemand must not re-preload from the sidecar"
        );

        let sidecar = TwoFileShuffleReader::try_new_with_preload_limit(
            Arc::new(Storage::local()),
            output_dir,
            3,
            2,
            vec![1, 2, 1],
            0.0,
            None,
            DEFAULT_MAX_PRELOADED_OFFSETS_BYTES,
            OffsetPreloadSource::Sidecar,
        )
        .await
        .unwrap();
        let sidecar_plan = sidecar
            .plan_partition_window(0, DEFAULT_PARTITION_WINDOW_BYTES)
            .unwrap();
        assert!(
            sidecar_plan.partition_range.end > 1,
            "sidecar reopen with room under the cap should preload and coalesce"
        );
    }

    #[test]
    fn test_window_planning_uses_decoded_bytes_and_isolates_hotspot() {
        let partition_counts = [0, 2, 10, 0, 1, 0];
        assert_eq!(
            plan_partition_window_end(&partition_counts, 0, 4, 12).unwrap(),
            2
        );
        assert_eq!(
            plan_partition_window_end(&partition_counts, 2, 4, 12).unwrap(),
            3
        );
        assert_eq!(
            plan_partition_window_end(&partition_counts, 3, 4, 12).unwrap(),
            6
        );

        let error = plan_partition_window_end(&partition_counts, 0, 4, 0).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("must be greater than 0"));
    }

    #[tokio::test]
    async fn legacy_shuffler_uses_schema_estimate_for_parallel_admission() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let part_ids = vec![0; 32];
        let values = (0..32).collect::<Vec<_>>();
        let reader = IvfShuffler::new(output_dir, 2)
            .shuffle(batches_to_stream(vec![make_batch(
                &part_ids, &values, None,
            )]))
            .await
            .unwrap();

        let non_empty = reader.plan_partition_window(0, 128 * 1024 * 1024).unwrap();
        assert_eq!(non_empty.partition_range, 0..1);
        assert_eq!(
            non_empty.estimated_decoded_bytes,
            32 * 4 + 32 * 4 / 4 + WINDOW_ADMISSION_FIXED_HEADROOM_BYTES
        );
        assert_ne!(non_empty.estimated_decoded_bytes, usize::MAX);

        let empty = reader.plan_partition_window(1, 128 * 1024 * 1024).unwrap();
        assert_eq!(empty.partition_range, 1..2);
        assert_eq!(empty.estimated_decoded_bytes, 0);
    }

    #[test]
    fn test_preloaded_window_ranges_coalesce_each_nonempty_flush_group() {
        // Three groups x five partitions. Window [1, 4) is empty in the last
        // group, so only two ranges are submitted.
        let offsets = [1, 3, 3, 4, 4, 4, 4, 6, 7, 8, 9, 9, 9, 9, 10];
        let (ranges, counts) = preloaded_window_ranges(&offsets, 3, 5, 1..4).unwrap();
        assert_eq!(ranges, vec![1..4, 4..7]);
        assert_eq!(counts, vec![vec![2, 0, 1], vec![0, 2, 1]]);
    }

    #[tokio::test]
    async fn test_partition_window_split_rejects_short_and_extra_rows() {
        let data = make_batch(&[0, 0, 0, 0, 0], &[10, 20, 30, 40, 50], None)
            .drop_column(PART_ID_COLUMN)
            .unwrap();
        let group_counts = vec![vec![1, 2], vec![0, 1]];

        let short_stream = stream::iter(vec![Ok(data.slice(0, 3))]);
        let error = split_partition_window_stream(short_stream, 2, &group_counts)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(
            error
                .to_string()
                .contains("decoded 3 rows for partition window, expected 4"),
            "unexpected error: {error}"
        );

        let extra_stream = stream::iter(vec![Ok(data)]);
        let error = split_partition_window_stream(extra_stream, 2, &group_counts)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(
            error
                .to_string()
                .contains("decoded more than the expected 4 rows"),
            "unexpected error: {error}"
        );
    }

    #[tokio::test]
    async fn test_partition_window_split_propagates_stream_error() {
        let injected = Error::io("injected window read failure");
        let error = split_partition_window_stream(stream::iter(vec![Err(injected)]), 1, &[vec![1]])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::IO { .. }));
        assert!(error.to_string().contains("injected window read failure"));
    }

    #[test]
    fn test_validate_shuffle_offsets_rejects_truncated_offsets() {
        let offsets_path = Path::from("shuffle_offsets.lance");
        let offsets = [2, 2, 3, 3, 3, 6, 6, 7, 8, 8, 8];
        let error =
            validate_shuffle_offsets(&offsets, 3, 4, 10, &[3, 3, 1, 3], &offsets_path).unwrap_err();

        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(
            error
                .to_string()
                .contains("decoded 11 offsets, expected 12"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_validate_shuffle_offsets_rejects_non_monotonic_offsets() {
        let offsets_path = Path::from("shuffle_offsets.lance");
        let offsets = [2, 2, 3, 3, 3, 2, 6, 7, 8, 8, 8, 10];
        let error =
            validate_shuffle_offsets(&offsets, 3, 4, 10, &[3, 3, 1, 3], &offsets_path).unwrap_err();

        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(
            error
                .to_string()
                .contains("offsets are not monotonic at indices 4 and 5: 3 > 2"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_validate_shuffle_offsets_rejects_data_boundary_mismatch() {
        let offsets_path = Path::from("shuffle_offsets.lance");
        let offsets = [2, 2, 3, 3, 3, 6, 6, 7, 8, 8, 8, 11];
        let error =
            validate_shuffle_offsets(&offsets, 3, 4, 10, &[3, 3, 1, 4], &offsets_path).unwrap_err();

        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(
            error
                .to_string()
                .contains("final offset 11 does not match shuffle data row count 10"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_validate_shuffle_offsets_checks_partition_counts() {
        let offsets_path = Path::from("shuffle_offsets.lance");
        let offsets = [2, 2, 3, 3, 3, 6, 6, 7, 8, 8, 8, 10];
        let error =
            validate_shuffle_offsets(&offsets, 3, 4, 10, &[3, 2, 1, 4], &offsets_path).unwrap_err();

        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(
            error
                .to_string()
                .contains("offset-derived count 3 for partition 1 does not match expected count 2"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_should_preload_offsets_enforces_byte_limit_and_checks_overflow() {
        assert!(should_preload_offsets(4, 4 * std::mem::size_of::<u64>()).unwrap());
        assert!(!should_preload_offsets(5, 4 * std::mem::size_of::<u64>()).unwrap());

        let error = should_preload_offsets(usize::MAX, usize::MAX).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("overflows byte-size calculation"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_try_allocate_preloaded_offsets_is_fallible_and_capacity_checked() {
        let elem = std::mem::size_of::<u64>();
        let allocated = try_allocate_preloaded_offsets(4, 4 * elem)
            .unwrap()
            .expect("logical size fits");
        assert!(allocated.capacity() * elem <= 4 * elem);

        assert!(
            try_allocate_preloaded_offsets(5, 4 * elem)
                .unwrap()
                .is_none(),
            "logical size above the cap must stay on-demand"
        );
    }

    fn assert_allocated_bytes_within_limit(written: &BoundedWrittenOffsets, max_bytes: usize) {
        let Some(offsets) = written.offsets.as_ref() else {
            return;
        };
        let allocated = offsets
            .capacity()
            .checked_mul(std::mem::size_of::<u64>())
            .expect("capacity * size_of::<u64> overflows");
        assert!(
            allocated <= max_bytes,
            "allocated {allocated} bytes exceeds cap {max_bytes} (len={}, capacity={})",
            offsets.len(),
            offsets.capacity()
        );
    }

    #[test]
    fn test_bounded_written_offsets_drops_copy_at_byte_limit() {
        let max_bytes = 2 * std::mem::size_of::<u64>();
        let mut written = BoundedWrittenOffsets::new(max_bytes);
        written.retain(&[1, 2]).unwrap();
        assert_eq!(written.offsets.as_deref(), Some(&[1, 2][..]));
        assert_allocated_bytes_within_limit(&written, max_bytes);

        written.retain(&[3]).unwrap();
        assert!(
            written.offsets.is_none(),
            "exceeding the preload cap must drop the in-memory copy"
        );

        written.retain(&[4]).unwrap();
        assert!(
            written.offsets.is_none(),
            "a dropped copy must stay dropped"
        );
        assert!(matches!(
            written.into_offsets(),
            OffsetPreloadSource::ForcedOnDemand
        ));
    }

    #[test]
    fn test_bounded_written_offsets_allocated_capacity_stays_within_limit() {
        // 3 u64s = 24 bytes. A first retain of 2 typically allocates capacity 2.
        // A second retain of 1 still fits by length (24 bytes) but amortized
        // doubling would grow capacity to 4 = 32 bytes, past the ceiling.
        let max_bytes = 3 * std::mem::size_of::<u64>();
        let mut written = BoundedWrittenOffsets::new(max_bytes);
        written.retain(&[1, 2]).unwrap();
        assert_eq!(written.offsets.as_deref(), Some(&[1, 2][..]));
        assert_allocated_bytes_within_limit(&written, max_bytes);

        written.retain(&[3]).unwrap();
        if let Some(offsets) = written.offsets.as_ref() {
            assert_eq!(offsets.as_slice(), &[1, 2, 3]);
        }
        assert_allocated_bytes_within_limit(&written, max_bytes);

        // Filling the cap in a single retain must also keep allocated bytes
        // at or below the ceiling.
        let mut written = BoundedWrittenOffsets::new(max_bytes);
        written.retain(&[1, 2, 3]).unwrap();
        assert_eq!(written.offsets.as_deref(), Some(&[1, 2, 3][..]));
        assert_allocated_bytes_within_limit(&written, max_bytes);
    }

    #[tokio::test]
    async fn test_two_file_shuffler_multi_batch_single_flush() {
        // All three batches fit within the default batch_size_bytes, so they
        // accumulate and are interleaved in a single flush group. This exercises
        // the cross-batch interleave path.
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let num_partitions = 3;

        let batch1 = make_batch(&[0, 1, 2], &[10, 20, 30], None);
        let batch2 = make_batch(&[2, 0, 1], &[40, 50, 60], None);
        let batch3 = make_batch(&[1, 2, 0], &[70, 80, 90], None);

        // Large batch_size_bytes so all three batches flush together.
        let shuffler =
            TwoFileShuffler::new(output_dir, num_partitions).with_batch_size_bytes(1024 * 1024);
        let stream = batches_to_stream(vec![batch1, batch2, batch3]);
        let reader = shuffler.shuffle(stream).await.unwrap();

        assert_eq!(reader.partition_size(0).unwrap(), 3);
        assert_eq!(reader.partition_size(1).unwrap(), 3);
        assert_eq!(reader.partition_size(2).unwrap(), 3);

        let p0 = collect_partition(reader.as_ref(), 0).await.unwrap();
        let vals: &Int32Array = p0.column_by_name("val").unwrap().as_primitive();
        let mut v: Vec<i32> = vals.iter().map(|x| x.unwrap()).collect();
        v.sort();
        assert_eq!(v, vec![10, 50, 90]);

        let p1 = collect_partition(reader.as_ref(), 1).await.unwrap();
        let vals: &Int32Array = p1.column_by_name("val").unwrap().as_primitive();
        let mut v: Vec<i32> = vals.iter().map(|x| x.unwrap()).collect();
        v.sort();
        assert_eq!(v, vec![20, 60, 70]);

        let p2 = collect_partition(reader.as_ref(), 2).await.unwrap();
        let vals: &Int32Array = p2.column_by_name("val").unwrap().as_primitive();
        let mut v: Vec<i32> = vals.iter().map(|x| x.unwrap()).collect();
        v.sort();
        assert_eq!(v, vec![30, 40, 80]);
    }

    #[tokio::test]
    async fn test_two_file_shuffler_out_of_range_partition_id() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());

        // Row with partition ID 5 is out of range for num_partitions=3.
        let batch = make_batch(&[0, 5, 1], &[10, 20, 30], None);

        let shuffler = TwoFileShuffler::new(output_dir, 3);
        let stream = batches_to_stream(vec![batch]);
        let Err(err) = shuffler.shuffle(stream).await else {
            panic!("expected an error for out-of-range partition ID");
        };
        assert!(
            err.to_string().contains("partition ID 5 is out of range"),
            "unexpected error: {err}"
        );
    }

    /// CI failed `test_ann_with_deletion` with:
    /// `offset-derived count 127 for partition 0 does not match expected count 126`
    /// on a 512-row IVF shuffle into 4 partitions. This is that exact histogram.
    #[tokio::test]
    async fn test_two_file_shuffler_uneven_512_rows_four_partitions() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let num_partitions = 4;

        let mut part_ids = Vec::with_capacity(512);
        part_ids.extend(std::iter::repeat_n(0u32, 126));
        part_ids.extend(std::iter::repeat_n(1u32, 130));
        part_ids.extend(std::iter::repeat_n(2u32, 128));
        part_ids.extend(std::iter::repeat_n(3u32, 128));
        let values: Vec<i32> = (0..512).collect();
        let batch = make_batch(&part_ids, &values, None);

        let shuffler = TwoFileShuffler::new(output_dir, num_partitions);
        let reader = shuffler
            .shuffle(batches_to_stream(vec![batch]))
            .await
            .unwrap();

        assert_eq!(reader.partition_size(0).unwrap(), 126);
        assert_eq!(reader.partition_size(1).unwrap(), 130);
        assert_eq!(reader.partition_size(2).unwrap(), 128);
        assert_eq!(reader.partition_size(3).unwrap(), 128);

        let p0 = collect_partition(reader.as_ref(), 0).await.unwrap();
        assert_eq!(p0.num_rows(), 126);
        let p1 = collect_partition(reader.as_ref(), 1).await.unwrap();
        assert_eq!(p1.num_rows(), 130);
    }

    /// A partition that only appears in some flush groups used to get one
    /// zero-length range per group it is absent from, and those reach the file
    /// reader as real range entries.
    #[test]
    fn test_preloaded_partition_ranges_skip_empty_groups() {
        // Three partitions, four flush groups. Offsets are cumulative row
        // counts per (group, partition): partition 1 holds rows in group 1 only.
        let offsets = vec![
            1u64, 1, 2, // group 0: p0 one row, p1 none, p2 one row
            2, 4, 4, // group 1: p0 none, p1 two rows, p2 none
            5, 5, 5, // group 2: p0 one row, nothing else
            5, 5, 6, // group 3: p2 one row
        ];

        let p1 = preloaded_partition_ranges(&offsets, 4, 3, 1);
        assert_eq!(p1, vec![2..4], "partition 1 spans group 1 only");

        let p0 = preloaded_partition_ranges(&offsets, 4, 3, 0);
        assert_eq!(p0, vec![0..1, 4..5], "partition 0 spans groups 0 and 2");
        assert!(
            p0.iter()
                .chain(p1.iter())
                .all(|range| range.start < range.end),
            "no zero-length range should survive: {p0:?} {p1:?}"
        );
    }

    /// Two non-empty batches in one flush group: the bucketing has to keep each
    /// row with its own batch, so a partition's rows come out batch by batch and
    /// in row order within a batch. A wrong bucket offset would move values into
    /// the neighbouring partition while leaving every partition size intact.
    #[tokio::test]
    async fn test_two_file_shuffler_groups_two_batches_by_partition() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());

        let batch1 = make_batch(&[1, 0, 2], &[10, 20, 30], None);
        let batch2 = make_batch(&[2, 1, 0], &[40, 50, 60], None);

        let shuffler = TwoFileShuffler::new(output_dir, 3);
        let reader = shuffler
            .shuffle(batches_to_stream(vec![batch1, batch2]))
            .await
            .unwrap();

        let expected = [vec![20, 60], vec![10, 50], vec![30, 40]];
        for (partition_id, expected_values) in expected.iter().enumerate() {
            assert_eq!(reader.partition_size(partition_id).unwrap(), 2);
            let partition = collect_partition(reader.as_ref(), partition_id)
                .await
                .unwrap();
            let values: &Int32Array = partition["val"].as_primitive();
            assert_eq!(
                values.values(),
                expected_values,
                "partition {partition_id} holds the wrong rows"
            );
        }
    }

    /// Nullable `__ivf_part_id` must not be treated as partition 0 via `values()`.
    #[tokio::test]
    async fn test_two_file_shuffler_rejects_null_partition_ids() {
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new(PART_ID_COLUMN, DataType::UInt32, true),
            Field::new("val", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt32Array::from(vec![Some(0), None, Some(1)])),
                Arc::new(Int32Array::from(vec![10, 20, 30])),
            ],
        )
        .unwrap();

        let shuffler = TwoFileShuffler::new(output_dir, 2);
        let Err(err) = shuffler.shuffle(batches_to_stream(vec![batch])).await else {
            panic!("expected an error for null partition IDs");
        };
        assert!(
            err.to_string().contains("null partition ID"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_default_shuffle_read_batch_readahead_for_limit() {
        const TWO_GIB: u64 = 2 * 1024 * 1024 * 1024;
        assert_eq!(default_shuffle_read_batch_readahead_for_limit(None), 16);
        assert_eq!(default_shuffle_read_batch_readahead_for_limit(Some(0)), 1);
        assert_eq!(
            default_shuffle_read_batch_readahead_for_limit(Some(384 * 1024 * 1024)),
            1
        );
        assert_eq!(
            default_shuffle_read_batch_readahead_for_limit(Some(TWO_GIB - 1)),
            1
        );
        assert_eq!(
            default_shuffle_read_batch_readahead_for_limit(Some(TWO_GIB)),
            16
        );
        assert_eq!(
            default_shuffle_read_batch_readahead_for_limit(Some(8 * 1024 * 1024 * 1024)),
            16
        );
    }

    #[tokio::test]
    async fn test_ivf_shuffler_reader_respects_byte_bounded_batch_cap() {
        use arrow_array::{FixedSizeListArray, UInt8Array};
        use lance_arrow::FixedSizeListArrayExt;

        // Verify byte-derived cap calculation under 384 MiB cgroup vs uncapped.
        let (rows_384m, ra_384m) =
            shuffle_read_batch_rows_and_readahead(520, Some(384 * 1024 * 1024));
        assert_eq!(ra_384m, 1);
        assert!(rows_384m <= 12_096 && rows_384m % 32 == 0);
        let (rows_uncapped, ra_uncapped) = shuffle_read_batch_rows_and_readahead(520, None);
        assert_eq!(ra_uncapped, 4);
        assert!(rows_uncapped <= 16_128 && rows_uncapped % 32 == 0);

        // Write a wide 512B code partition with more rows than one byte-bounded batch
        // and verify IvfShufflerReader::read_partition never emits a full-partition batch.
        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let code_width = 512usize;
        let num_rows = 20_000usize;
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new(PART_ID_COLUMN, DataType::UInt32, false),
            Field::new(
                "codes",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    code_width as i32,
                ),
                true,
            ),
        ]));
        let part_ids = UInt32Array::from(vec![0u32; num_rows]);
        let codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from(vec![7u8; num_rows * code_width]),
            code_width as i32,
        )
        .unwrap();
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(part_ids), Arc::new(codes)]).unwrap();

        let shuffler = IvfShuffler::new(output_dir, 1);
        let reader = shuffler
            .shuffle(batches_to_stream(vec![batch]))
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
        let (expected_cap, _) = shuffle_read_batch_rows_and_readahead(
            code_width,
            lance_core::memory::cgroup_memory_limit_bytes(),
        );
        assert!(
            max_batch_rows <= expected_cap as usize,
            "IvfShufflerReader emitted {max_batch_rows} rows, exceeding cap {expected_cap}"
        );
    }

    #[test]
    fn test_sort_to_interleave_indices_non_null_sliced_and_all_valid_buffer() {
        use arrow::buffer::{NullBuffer, ScalarBuffer};

        // Plain non-null array.
        let col0 = UInt32Array::from(vec![2, 0, 2, 1]);
        // Sliced array with non-zero offset: elements [1, 3, 0] from backing buffer.
        let backing = UInt32Array::from(vec![99, 1, 3, 0, 88]);
        let col1 = backing.slice(1, 3);
        // Non-null array carrying an explicit all-valid NullBuffer (null_count() == 0).
        let values = ScalarBuffer::from(vec![3u32, 1, 0]);
        let all_valid = NullBuffer::new_valid(values.len());
        let col2 = UInt32Array::new(values, Some(all_valid));
        assert_eq!(col2.null_count(), 0);
        assert!(col2.nulls().is_some());

        let (indices, counts) = sort_to_interleave_indices(&[&col0, &col1, &col2], 4).unwrap();
        assert_eq!(counts, vec![3, 3, 2, 2]);
        assert_eq!(
            indices,
            vec![
                (0, 1),
                (1, 2),
                (2, 2), // partition 0
                (0, 3),
                (1, 0),
                (2, 1), // partition 1
                (0, 0),
                (0, 2), // partition 2
                (1, 1),
                (2, 0), // partition 3
            ]
        );
    }

    #[test]
    fn test_sort_to_interleave_indices_null_error() {
        let col0 = UInt32Array::from(vec![Some(0), Some(1)]);
        let col1 = UInt32Array::from(vec![Some(1), None, Some(0)]);
        let err = sort_to_interleave_indices(&[&col0, &col1], 2).unwrap_err();
        assert!(
            err.to_string()
                .contains("null partition ID at batch 1 row 1"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_sort_to_interleave_indices_out_of_range_error() {
        // Non-null fast path.
        let col = UInt32Array::from(vec![0, 3, 1]);
        let err = sort_to_interleave_indices(&[&col], 3).unwrap_err();
        assert!(
            err.to_string()
                .contains("partition ID 3 is out of range [0, 3)"),
            "unexpected error: {err}"
        );

        // Nullable fallback path (out-of-range occurs before null).
        let col_nullable = UInt32Array::from(vec![Some(0), Some(4), None]);
        let err = sort_to_interleave_indices(&[&col_nullable], 3).unwrap_err();
        assert!(
            err.to_string()
                .contains("partition ID 4 is out of range [0, 3)"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_sort_to_interleave_indices_empty_and_single_partition() {
        let (indices, counts) = sort_to_interleave_indices(&[], 3).unwrap();
        assert!(indices.is_empty());
        assert_eq!(counts, vec![0, 0, 0]);

        let empty = UInt32Array::from(Vec::<u32>::new());
        let (indices, counts) = sort_to_interleave_indices(&[&empty], 2).unwrap();
        assert!(indices.is_empty());
        assert_eq!(counts, vec![0, 0]);

        let col0 = UInt32Array::from(vec![0, 0]);
        let col1 = UInt32Array::from(vec![0]);
        let (indices, counts) = sort_to_interleave_indices(&[&col0, &col1], 1).unwrap();
        assert_eq!(counts, vec![3]);
        assert_eq!(indices, vec![(0, 0), (0, 1), (1, 0)]);
    }

    #[tokio::test]
    async fn test_owned_shuffler_spill_store_lazy_dir_and_cleanup() {
        let spill_parent = tempfile::TempDir::new().unwrap();
        let store = LocalSpillStore::new()
            .unwrap()
            .with_parent_dir(spill_parent.path());
        let metrics = store.metrics();

        let shuffler = create_owned_ivf_shuffler(4, ConcreteFileVersion::V2_1, None).unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new(PART_ID_COLUMN, DataType::UInt32, false),
            Field::new("val", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from(vec![0, 2, 0, 3, 2])),
                Arc::new(Int32Array::from(vec![10, 20, 30, 40, 50])),
            ],
        )
        .unwrap();
        let stream: Box<dyn RecordBatchStream + Unpin + 'static> =
            Box::new(lance_io::stream::RecordBatchStreamAdapter::new(
                schema,
                futures::stream::iter(vec![Ok(batch)]),
            ));
        let reader = shuffler
            .shuffle_with_spill_store(stream, Some(&store))
            .await
            .unwrap();
        // Below 256 KiB metadata threshold: exactly 2 spill files (data + offsets), 0 local temp dirs.
        // Offsets are preloaded into RAM for tiny shuffles, so only the data spill remains live.
        assert_eq!(metrics.snapshot().files_created, 2);
        assert_eq!(metrics.snapshot().live_files, 1);
        assert_eq!(reader.partition_size(0).unwrap(), 2);
        assert_eq!(reader.partition_size(1).unwrap(), 0);
        assert_eq!(reader.partition_size(2).unwrap(), 2);
        assert_eq!(reader.partition_size(3).unwrap(), 1);
        assert!(reader.read_partition(1).await.unwrap().is_none());

        let p0_batches: Vec<RecordBatch> = reader
            .read_partition(0)
            .await
            .unwrap()
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let p0_vals: Vec<i32> = p0_batches
            .iter()
            .flat_map(|b| {
                b.column_by_name("val")
                    .unwrap()
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(p0_vals, vec![10, 30]);

        drop(reader);
        let usage = metrics.snapshot();
        assert_eq!(usage.live_files, 0, "{usage:?}");
        assert_eq!(usage.charged_bytes, 0, "{usage:?}");
    }

    #[tokio::test]
    async fn test_legacy_ivf_shuffler_spill_store_lazy_partitions_and_disk_cap() {
        let spill_parent = tempfile::TempDir::new().unwrap();
        let store = LocalSpillStore::new()
            .unwrap()
            .with_parent_dir(spill_parent.path());
        let metrics = store.metrics();

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new(PART_ID_COLUMN, DataType::UInt32, false),
            Field::new("val", DataType::Int32, false),
        ]));
        // Only partitions 1 and 5 receive rows out of 8 partitions.
        let batch1 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from(vec![1, 5, 1])),
                Arc::new(Int32Array::from(vec![100, 500, 101])),
            ],
        )
        .unwrap();
        let batch2 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from(vec![5])),
                Arc::new(Int32Array::from(vec![501])),
            ],
        )
        .unwrap();

        let shuffler = IvfShuffler::new_in(ScratchDir::LazyTemp, 8);
        let stream: Box<dyn RecordBatchStream + Unpin + 'static> =
            Box::new(lance_io::stream::RecordBatchStreamAdapter::new(
                schema.clone(),
                futures::stream::iter(vec![Ok(batch1.clone()), Ok(batch2)]),
            ));
        let reader = shuffler
            .shuffle_with_spill_store(stream, Some(&store))
            .await
            .unwrap();

        // Lazy per-partition allocation: only the 2 non-empty partitions allocate spill files.
        assert_eq!(metrics.snapshot().files_created, 2);
        assert_eq!(metrics.snapshot().live_files, 2);
        for pid in 0..8 {
            match pid {
                1 => {
                    assert_eq!(reader.partition_size(pid).unwrap(), 2);
                    let batches: Vec<RecordBatch> = reader
                        .read_partition(pid)
                        .await
                        .unwrap()
                        .unwrap()
                        .try_collect()
                        .await
                        .unwrap();
                    let vals: Vec<i32> = batches
                        .iter()
                        .flat_map(|b| {
                            b.column_by_name("val")
                                .unwrap()
                                .as_primitive::<arrow_array::types::Int32Type>()
                                .values()
                                .iter()
                                .copied()
                        })
                        .collect();
                    assert_eq!(vals, vec![100, 101]);
                }
                5 => {
                    assert_eq!(reader.partition_size(pid).unwrap(), 2);
                    let batches: Vec<RecordBatch> = reader
                        .read_partition(pid)
                        .await
                        .unwrap()
                        .unwrap()
                        .try_collect()
                        .await
                        .unwrap();
                    let vals: Vec<i32> = batches
                        .iter()
                        .flat_map(|b| {
                            b.column_by_name("val")
                                .unwrap()
                                .as_primitive::<arrow_array::types::Int32Type>()
                                .values()
                                .iter()
                                .copied()
                        })
                        .collect();
                    assert_eq!(vals, vec![500, 501]);
                }
                _ => {
                    assert_eq!(reader.partition_size(pid).unwrap(), 0);
                    let empty_batches: Vec<RecordBatch> = reader
                        .read_partition(pid)
                        .await
                        .unwrap()
                        .unwrap()
                        .try_collect()
                        .await
                        .unwrap();
                    assert!(empty_batches.is_empty());
                }
            }
        }
        drop(reader);
        assert_eq!(metrics.snapshot().live_files, 0);
        assert_eq!(metrics.snapshot().charged_bytes, 0);

        // Zero-byte disk cap fails with DiskCapExceeded and leaves 0 live files.
        let capped = LocalSpillStore::with_cap(0).unwrap();
        let capped_metrics = capped.metrics();
        let shuffler = IvfShuffler::new_in(ScratchDir::LazyTemp, 8);
        let stream: Box<dyn RecordBatchStream + Unpin + 'static> =
            Box::new(lance_io::stream::RecordBatchStreamAdapter::new(
                schema,
                futures::stream::iter(vec![Ok(batch1)]),
            ));
        let Err(err) = shuffler
            .shuffle_with_spill_store(stream, Some(&capped))
            .await
        else {
            panic!("expected DiskCapExceeded");
        };
        assert!(
            matches!(err, Error::DiskCapExceeded { cap_bytes: 0, .. }),
            "unexpected error: {err:?}"
        );
        assert_eq!(capped_metrics.snapshot().live_files, 0);
        assert_eq!(capped_metrics.snapshot().charged_bytes, 0);
    }

    #[tokio::test]
    async fn test_two_file_shuffler_memory_pool_reactive_flush_offsets_and_bounded_read() {
        use datafusion_execution::memory_pool::MemoryPool;

        use crate::vector::v3::shuffler::memory::{
            BoundedReadBudget, MemoryPoolBroker, NoGrowMemoryPool, VectorMemoryPoolSpillMetrics,
        };

        let dir = TempStrDir::default();
        let output_dir = Path::from(dir.as_ref());
        let num_partitions = 8usize;

        // Create several input batches with empty-partition gaps (partitions 6 & 7 empty)
        // and one empty input batch to confirm empty-batch semantics are preserved.
        let mut input_batches = Vec::new();
        let mut expected_by_part: Vec<Vec<i32>> = vec![Vec::new(); num_partitions];
        for b in 0..10 {
            let mut pids = Vec::new();
            let mut vals = Vec::new();
            for r in 0..128 {
                let pid = ((b * 128 + r) % 6) as u32;
                let val = b * 1000 + r;
                pids.push(pid);
                vals.push(val);
                expected_by_part[pid as usize].push(val);
            }
            input_batches.push(make_batch(&pids, &vals, None));
        }
        // Append an empty batch.
        input_batches.push(make_batch(&[], &[], None));

        // Use a tight finite pool (32 KiB) so `TwoFileShuffler` must reactively
        // flush via `try_grow -> Err` AND `BoundedWrittenOffsets` falls back to
        // the offsets sidecar file.
        let before = VectorMemoryPoolSpillMetrics::global().snapshot();
        let pool = NoGrowMemoryPool::new(32 * 1024);
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();

        let shuffler = TwoFileShuffler::new(output_dir.clone(), num_partitions)
            .with_batch_size_bytes(64 * 1024 * 1024)
            .with_memory_pool(Arc::clone(&pool_dyn));
        let reader = shuffler
            .shuffle(batches_to_stream(input_batches))
            .await
            .unwrap();

        let after = VectorMemoryPoolSpillMetrics::global().snapshot();
        assert!(
            after.shuffler_try_grow_err_flushes > before.shuffler_try_grow_err_flushes,
            "expected reactive shuffler try_grow -> Err flushes: before={before:?}, after={after:?}"
        );
        assert!(
            pool.peak_reserved() <= 32 * 1024,
            "peak reserved {} exceeded 32 KiB limit",
            pool.peak_reserved()
        );

        // Verify parity for BOTH `read_partition` and `read_partition_bounded`
        // under `Dynamic` and `PreReserved` budgets.
        let read_broker = MemoryPoolBroker::new(Arc::clone(&pool_dyn), "test_bounded_read");
        for (pid, expected) in expected_by_part.iter().enumerate() {
            assert_eq!(reader.partition_size(pid).unwrap(), expected.len());
            if expected.is_empty() {
                assert!(reader.read_partition(pid).await.unwrap().is_none());
                for budget in [
                    BoundedReadBudget::Dynamic {
                        broker: Arc::clone(&read_broker),
                    },
                    BoundedReadBudget::PreReserved { budget_bytes: 2048 },
                ] {
                    assert!(
                        reader
                            .read_partition_bounded(pid, budget)
                            .await
                            .unwrap()
                            .is_none()
                    );
                }
                continue;
            }

            let baseline_batches: Vec<RecordBatch> = reader
                .read_partition(pid)
                .await
                .unwrap()
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let baseline_vals: Vec<i32> = baseline_batches
                .iter()
                .flat_map(|b| {
                    b.column_by_name("val")
                        .unwrap()
                        .as_primitive::<arrow_array::types::Int32Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            assert_eq!(&baseline_vals, expected);

            for budget in [
                BoundedReadBudget::Dynamic {
                    broker: Arc::clone(&read_broker),
                },
                BoundedReadBudget::PreReserved { budget_bytes: 2048 },
            ] {
                let bounded_batches: Vec<RecordBatch> = reader
                    .read_partition_bounded(pid, budget)
                    .await
                    .unwrap()
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                let bounded_vals: Vec<i32> = bounded_batches
                    .iter()
                    .flat_map(|b| {
                        b.column_by_name("val")
                            .unwrap()
                            .as_primitive::<arrow_array::types::Int32Type>()
                            .values()
                            .iter()
                            .copied()
                    })
                    .collect();
                assert_eq!(
                    &bounded_vals, expected,
                    "parity mismatch on partition {pid}"
                );
            }
        }

        drop(read_broker);
        drop(reader);
        assert_eq!(
            pool.reserved(),
            0,
            "all pool reservations must be freed on reader drop"
        );
    }

    #[tokio::test]
    async fn test_two_file_shuffler_offsets_fallback_and_reader_handoff_no_coexistence() {
        use datafusion_execution::memory_pool::{MemoryConsumer, MemoryPool};

        use crate::vector::v3::shuffler::memory::{NoGrowMemoryPool, VectorMemoryPoolSpillMetrics};

        // Case A: Offsets fit cleanly in pool -> `"TwoFileShuffler"` broker drops
        // BEFORE `"TwoFileShuffleReader::offsets"` registers, and dropping reader
        // returns pool.reserved() to 0.
        let dir_fit = TempStrDir::default();
        let pool_fit = NoGrowMemoryPool::new(512 * 1024);
        let pool_fit_dyn: Arc<dyn MemoryPool> = pool_fit.clone();
        let reader_fit = TwoFileShuffler::new(Path::from(dir_fit.as_ref()), 4)
            .with_memory_pool(Arc::clone(&pool_fit_dyn))
            .shuffle(batches_to_stream(vec![make_batch(
                &[0, 1, 2, 3],
                &[1, 2, 3, 4],
                None,
            )]))
            .await
            .unwrap();
        // Preloaded offsets (4 partitions * 1 batch = 32 bytes) are tracked on pool.
        assert!(pool_fit.reserved() > 0);
        drop(reader_fit);
        assert_eq!(pool_fit.reserved(), 0);

        // Case B: Contended pool where offsets fit the static `pool / 32` preload
        // budget (`512 * 8 = 4096 <= 8192`) and fixed partition tables (`512 * 24 = 12 KiB`)
        // fit, while remaining headroom (`3072 B`) is below the 4 KiB offsets
        // reservation -> `BoundedWrittenOffsets::retain` deterministically hits
        // `try_grow -> Err`, falls back to sidecar, and increments
        // `offsets_try_grow_err_fallbacks`.
        let dir_fb = TempStrDir::default();
        let before = VectorMemoryPoolSpillMetrics::global().snapshot();
        let pool_fb = NoGrowMemoryPool::new(256 * 1024);
        let pool_fb_dyn: Arc<dyn MemoryPool> = pool_fb.clone();
        let contender = MemoryConsumer::new("offsets-fallback-contender").register(&pool_fb_dyn);
        let num_parts = 512usize; // 512 * 8 = 4 KiB <= 256 KiB / 32 (8 KiB), > 3072 B free
        let fixed_table_bytes = num_parts
            * (std::mem::size_of::<u64>() * 2
                + std::mem::size_of::<usize>().max(std::mem::size_of::<u64>()));
        contender
            .try_grow(256 * 1024 - fixed_table_bytes - 3072)
            .unwrap();
        // Single 2-row batch covering partitions 0 and `num_parts - 1`: one
        // flush produces 512 offsets (4 KiB > 3,072 B writer headroom) so
        // `BoundedWrittenOffsets::retain` deterministically falls back to
        // sidecar, while post-handoff headroom (`15,360 B`) comfortably covers
        // `partition_counts` (4 KiB) + validator counts (4 KiB) + 4 KiB page.
        let batches = vec![make_batch(
            &[0, (num_parts - 1) as u32],
            &[0, (num_parts - 1) as i32],
            None,
        )];
        let reader_fb = TwoFileShuffler::new(Path::from(dir_fb.as_ref()), num_parts)
            .with_memory_pool(Arc::clone(&pool_fb_dyn))
            .shuffle(batches_to_stream(batches))
            .await
            .unwrap();
        let after = VectorMemoryPoolSpillMetrics::global().snapshot();
        assert!(
            after.offsets_try_grow_err_fallbacks > before.offsets_try_grow_err_fallbacks,
            "expected offsets fallback: before={before:?}, after={after:?}"
        );
        assert_eq!(reader_fb.partition_size(0).unwrap(), 1);
        assert_eq!(reader_fb.partition_size(num_parts - 1).unwrap(), 1);
        // Reader must keep `partition_counts` (`512 * 8 = 4,096 B`) charged in
        // the pool for its entire lifetime even when offsets fell back to disk.
        assert_eq!(
            pool_fb.reserved(),
            contender.size() + num_parts * std::mem::size_of::<u64>()
        );
        drop(reader_fb);
        assert_eq!(pool_fb.reserved(), contender.size());
        drop(contender);
        assert_eq!(pool_fb.reserved(), 0);

        // Case C: Writer-provided offsets must be reserved synchronously BEFORE
        // the first `.await` (`files.data.open`), remain charged while suspended
        // on I/O, release cleanly on future cancellation, and fall back to
        // on-demand immediately before `.await` when the pool rejects offsets.
        let dir_handoff = TempStrDir::default();
        let dir_handoff_path = Path::from(dir_handoff.as_ref());
        let seed_reader = TwoFileShuffler::new(dir_handoff_path.clone(), 4)
            .shuffle(batches_to_stream(vec![make_batch(
                &[0, 1, 2, 3],
                &[10, 20, 30, 40],
                None,
            )]))
            .await
            .unwrap();
        drop(seed_reader);

        let waker = futures::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);

        // C1: Suspended open charges both `partition_counts` and `written_offsets`;
        // cancelling the suspended future frees both reservations cleanly.
        let pool_c1 = NoGrowMemoryPool::new(512 * 1024);
        let pool_c1_dyn: Arc<dyn MemoryPool> = pool_c1.clone();
        let counts_c1 = vec![1u64; 4];
        let offsets_c1 = vec![1u64, 2, 3, 4];
        let counts_bytes = counts_c1.capacity() * std::mem::size_of::<u64>();
        let offsets_bytes = offsets_c1.capacity() * std::mem::size_of::<u64>();
        let mut fut_c1 = Box::pin(TwoFileShuffleReader::try_new_with_preload_limit_and_pool(
            Arc::new(Storage::local()),
            dir_handoff_path.clone(),
            4,
            1,
            counts_c1,
            0.0,
            None,
            64 * 1024,
            OffsetPreloadSource::Writer(offsets_c1),
            Some(Arc::clone(&pool_c1_dyn)),
        ));
        assert!(
            fut_c1.as_mut().poll(&mut cx).is_pending(),
            "expected reader open to suspend on first poll"
        );
        assert_eq!(pool_c1.reserved(), counts_bytes + offsets_bytes);
        drop(fut_c1);
        assert_eq!(pool_c1.reserved(), 0);

        // C2: When pool rejects `written_offsets` before `.await` while still
        // having headroom for validator counts + bounded validation stream,
        // offsets are dropped immediately and reader finishes via bounded
        // on-demand validation with peak strictly inside the pool limit.
        let dir_c2 = TempStrDir::default();
        let dir_c2_path = Path::from(dir_c2.as_ref());
        let seed_batches_c2: Vec<RecordBatch> = (0..16)
            .map(|b| {
                make_batch(
                    &[0, 1, 2, 3],
                    &[b * 4, b * 4 + 1, b * 4 + 2, b * 4 + 3],
                    None,
                )
            })
            .collect();
        let seed_c2 = TwoFileShuffler::new(dir_c2_path.clone(), 4)
            .with_batch_size_bytes(1)
            .shuffle(batches_to_stream(seed_batches_c2))
            .await
            .unwrap();
        drop(seed_c2);
        let mut offsets_c2: Vec<u64> = Vec::with_capacity(256); // 2,048 B cap > 992 B free
        offsets_c2.extend(1..=64);
        let pool_c2 = NoGrowMemoryPool::new(4096);
        let pool_c2_dyn: Arc<dyn MemoryPool> = pool_c2.clone();
        let contender_c2 = MemoryConsumer::new("handoff-reject-contender").register(&pool_c2_dyn);
        contender_c2.try_grow(4096 - 1024).unwrap(); // 1,024 B free: 32 B counts + 32 B validator + 512 B page
        let before_c2 = VectorMemoryPoolSpillMetrics::global().snapshot();
        let mut fut_c2 = Box::pin(TwoFileShuffleReader::try_new_with_preload_limit_and_pool(
            Arc::new(Storage::local()),
            dir_c2_path,
            4,
            16,
            vec![16u64; 4],
            0.0,
            None,
            64 * 1024,
            OffsetPreloadSource::Writer(offsets_c2),
            Some(Arc::clone(&pool_c2_dyn)),
        ));
        assert!(
            fut_c2.as_mut().poll(&mut cx).is_pending(),
            "expected reader open to suspend on first poll"
        );
        assert_eq!(pool_c2.reserved(), contender_c2.size() + counts_bytes);
        assert!(
            VectorMemoryPoolSpillMetrics::global()
                .snapshot()
                .offsets_try_grow_err_fallbacks
                > before_c2.offsets_try_grow_err_fallbacks
        );
        let reader_c2 = fut_c2.await.unwrap();
        assert_eq!(reader_c2.partition_size(0).unwrap(), 16);
        let expected_c2_min_peak =
            contender_c2.size() + 2 * counts_bytes + 64 * std::mem::size_of::<u64>();
        assert!(
            pool_c2.peak_reserved() >= expected_c2_min_peak,
            "validation peak {} must include partition_counts + validator counts + 512 B stream buffer (>= {})",
            pool_c2.peak_reserved(),
            expected_c2_min_peak
        );
        assert!(
            pool_c2.peak_reserved() <= 4096,
            "validation peak {} exceeded 4096 B pool",
            pool_c2.peak_reserved()
        );
        assert_eq!(pool_c2.reserved(), contender_c2.size() + counts_bytes);
        drop(reader_c2);
        assert_eq!(pool_c2.reserved(), contender_c2.size());
        drop(contender_c2);
        assert_eq!(pool_c2.reserved(), 0);

        // C3: When contender + `partition_counts` consume the entire pool
        // leaving zero headroom for validator counts, reader open must fail
        // closed with `ResourcesExhausted` and release all reservations.
        let pool_c3 = NoGrowMemoryPool::new(1024);
        let pool_c3_dyn: Arc<dyn MemoryPool> = pool_c3.clone();
        let contender_c3 = MemoryConsumer::new("validation-oom-contender").register(&pool_c3_dyn);
        contender_c3.try_grow(1024 - counts_bytes).unwrap();
        let err_c3 = TwoFileShuffleReader::try_new_with_preload_limit_and_pool(
            Arc::new(Storage::local()),
            dir_handoff_path.clone(),
            4,
            1,
            vec![1u64; 4],
            0.0,
            None,
            64 * 1024,
            OffsetPreloadSource::Writer(vec![1u64, 2, 3, 4]),
            Some(Arc::clone(&pool_c3_dyn)),
        )
        .await
        .err()
        .expect("zero validation headroom must fail closed with ResourcesExhausted");
        assert!(
            err_c3.to_string().contains("Resources exhausted"),
            "expected ResourcesExhausted on zero validation headroom, got: {err_c3}"
        );
        assert!(pool_c3.peak_reserved() <= 1024);
        assert_eq!(pool_c3.reserved(), contender_c3.size());
        drop(contender_c3);
        assert_eq!(pool_c3.reserved(), 0);

        // C3b: When `partition_counts` and validator counts both succeed but
        // fewer than 64 B remain for the validation stream reservation, reader
        // open must fail closed with `ResourcesExhausted` and release both
        // validator counts and `partition_counts`.
        let pool_c3b = NoGrowMemoryPool::new(1024);
        let pool_c3b_dyn: Arc<dyn MemoryPool> = pool_c3b.clone();
        let contender_c3b =
            MemoryConsumer::new("validation-stream-oom-contender").register(&pool_c3b_dyn);
        contender_c3b
            .try_grow(1024 - 2 * counts_bytes - 32)
            .unwrap();
        let err_c3b = TwoFileShuffleReader::try_new_with_preload_limit_and_pool(
            Arc::new(Storage::local()),
            dir_handoff_path,
            4,
            1,
            vec![1u64; 4],
            0.0,
            None,
            64 * 1024,
            OffsetPreloadSource::ForcedOnDemand,
            Some(Arc::clone(&pool_c3b_dyn)),
        )
        .await
        .err()
        .expect("sub-64B validation stream headroom must fail closed with ResourcesExhausted");
        assert!(
            err_c3b.to_string().contains("Resources exhausted"),
            "expected ResourcesExhausted on sub-64B stream headroom, got: {err_c3b}"
        );
        assert_eq!(
            pool_c3b.peak_reserved(),
            contender_c3b.size() + 2 * counts_bytes,
            "expected partition_counts + validator counts to succeed before stream OOM"
        );
        assert_eq!(pool_c3b.reserved(), contender_c3b.size());
        drop(contender_c3b);
        assert_eq!(pool_c3b.reserved(), 0);

        // C4: Multi-chunk bounded validation when the sidecar (`128 KiB` =
        // 64 batches * 256 partitions) exceeds the entire pool (`64 KiB`) and
        // validation stream headroom (`32 KiB`). `stream_ranges_bounded` must
        // issue sequential bounded range chunks without exceeding the pool.
        let dir_c4 = TempStrDir::default();
        let dir_c4_path = Path::from(dir_c4.as_ref());
        let num_parts_c4 = 256usize;
        let num_batches_c4 = 64usize;
        let seed_batches_c4: Vec<RecordBatch> = (0..num_batches_c4 as i32)
            .map(|b| {
                make_batch(
                    &[0, 1, 2, (num_parts_c4 - 1) as u32],
                    &[b * 4, b * 4 + 1, b * 4 + 2, b * 4 + 3],
                    None,
                )
            })
            .collect();
        let seed_c4 = TwoFileShuffler::new(dir_c4_path.clone(), num_parts_c4)
            .with_batch_size_bytes(1)
            .shuffle(batches_to_stream(seed_batches_c4))
            .await
            .unwrap();
        drop(seed_c4);
        let mut counts_c4 = vec![0u64; num_parts_c4];
        counts_c4[0] = num_batches_c4 as u64;
        counts_c4[1] = num_batches_c4 as u64;
        counts_c4[2] = num_batches_c4 as u64;
        counts_c4[num_parts_c4 - 1] = num_batches_c4 as u64;
        let counts_bytes_c4 = num_parts_c4 * std::mem::size_of::<u64>();
        let stream_budget_c4 = 32 * 1024usize;
        let pool_c4 = NoGrowMemoryPool::new(64 * 1024);
        let pool_c4_dyn: Arc<dyn MemoryPool> = pool_c4.clone();
        let contender_c4 =
            MemoryConsumer::new("validation-multichunk-contender").register(&pool_c4_dyn);
        contender_c4
            .try_grow(64 * 1024 - 2 * counts_bytes_c4 - stream_budget_c4)
            .unwrap();
        let before_c4 = VectorMemoryPoolSpillMetrics::global().snapshot();
        let reader_c4 = TwoFileShuffleReader::try_new_with_preload_limit_and_pool(
            Arc::new(Storage::local()),
            dir_c4_path,
            num_parts_c4,
            num_batches_c4 as u64,
            counts_c4,
            0.0,
            None,
            64 * 1024,
            OffsetPreloadSource::ForcedOnDemand,
            Some(Arc::clone(&pool_c4_dyn)),
        )
        .await
        .unwrap();
        let after_c4 = VectorMemoryPoolSpillMetrics::global().snapshot();
        assert!(
            after_c4.shuffle_read_ranges_issued >= before_c4.shuffle_read_ranges_issued + 4,
            "expected >= 4 sequential bounded range chunks for 128 KiB sidecar under 32 KiB stream budget: before={}, after={}",
            before_c4.shuffle_read_ranges_issued,
            after_c4.shuffle_read_ranges_issued
        );
        assert_eq!(reader_c4.partition_size(0).unwrap(), num_batches_c4);
        assert_eq!(
            reader_c4.partition_size(num_parts_c4 - 1).unwrap(),
            num_batches_c4
        );
        assert!(
            pool_c4.peak_reserved() >= contender_c4.size() + 2 * counts_bytes_c4 + stream_budget_c4,
            "expected peak {} to cover contender + counts + validator + 32 KiB chunk",
            pool_c4.peak_reserved()
        );
        assert!(
            pool_c4.peak_reserved() <= 64 * 1024,
            "multi-chunk validation peak {} exceeded 64 KiB pool",
            pool_c4.peak_reserved()
        );
        assert_eq!(pool_c4.reserved(), contender_c4.size() + counts_bytes_c4);
        drop(reader_c4);
        assert_eq!(pool_c4.reserved(), contender_c4.size());
        drop(contender_c4);
        assert_eq!(pool_c4.reserved(), 0);
    }

    #[tokio::test]
    async fn test_ivf_shuffler_memory_pool_and_bounded_read_parity() {
        use datafusion_execution::memory_pool::MemoryPool;

        use crate::vector::v3::shuffler::memory::{
            BoundedReadBudget, MemoryPoolBroker, NoGrowMemoryPool,
        };

        let dir = TempStrDir::default();
        let pool = NoGrowMemoryPool::new(64 * 1024);
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();

        let shuffler =
            IvfShuffler::new(Path::from(dir.as_ref()), 4).with_memory_pool(Arc::clone(&pool_dyn));
        let batches = vec![
            make_batch(&[0, 1, 2, 3, 0, 1], &[10, 20, 30, 40, 50, 60], None),
            make_batch(&[2, 3, 0, 2], &[70, 80, 90, 100], None),
        ];
        let reader = shuffler.shuffle(batches_to_stream(batches)).await.unwrap();
        assert!(pool.peak_reserved() <= 64 * 1024);

        let broker = MemoryPoolBroker::new(Arc::clone(&pool_dyn), "test_ivf_bounded_read");
        for pid in 0..4 {
            let expected: Vec<RecordBatch> = reader
                .read_partition(pid)
                .await
                .unwrap()
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let expected_rows: usize = expected.iter().map(RecordBatch::num_rows).sum();
            for budget in [
                BoundedReadBudget::Dynamic {
                    broker: Arc::clone(&broker),
                },
                BoundedReadBudget::PreReserved { budget_bytes: 128 },
            ] {
                let actual: Vec<RecordBatch> = reader
                    .read_partition_bounded(pid, budget)
                    .await
                    .unwrap()
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                let actual_rows: usize = actual.iter().map(RecordBatch::num_rows).sum();
                assert_eq!(actual_rows, expected_rows, "partition {pid}");
            }
        }
        drop(broker);
        drop(reader);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn test_shuffler_zero_row_batches_oversized_slicing_and_fail_closed() {
        use datafusion_execution::memory_pool::MemoryPool;

        use crate::vector::v3::shuffler::memory::NoGrowMemoryPool;

        // 1. Zero-row batches preserve loss without accumulating empty batches,
        //    and multi-batch inputs under a tight pool flush cleanly via
        //    `try_grow -> Err` without retaining uncharged parent slices.
        let dir = TempStrDir::default();
        let pool = NoGrowMemoryPool::new(4 * 1024);
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
        let mut batches = vec![make_batch(&[], &[], Some(2.5))];
        for chunk in 0..8 {
            let pids: Vec<u32> = (0..32).map(|i| ((chunk * 32 + i) % 4) as u32).collect();
            let vals: Vec<i32> = (0..32).map(|i| chunk * 32 + i).collect();
            batches.push(make_batch(
                &pids,
                &vals,
                if chunk == 0 { Some(1.5) } else { None },
            ));
        }
        batches.push(make_batch(&[], &[], Some(0.5)));
        let reader = TwoFileShuffler::new(Path::from(dir.as_ref()), 4)
            .with_memory_pool(Arc::clone(&pool_dyn))
            .shuffle(batches_to_stream(batches))
            .await
            .unwrap();
        assert!((reader.total_loss().unwrap() - 4.5).abs() < 1e-6);
        assert!(pool.peak_reserved() <= 4 * 1024);
        let mut total_rows = 0usize;
        for pid in 0..4 {
            total_rows += reader.partition_size(pid).unwrap();
        }
        assert_eq!(total_rows, 256);
        drop(reader);
        assert_eq!(pool.reserved(), 0);

        // 2. A batch that fits in the pool only after shrinking flush headroom
        //    (e.g. ~14 KiB batch under a 16 KiB pool with 4 KiB flush headroom)
        //    is charged its full exact backing bytes, flushed immediately, and
        //    never leaves an uncharged parent slice in `accumulated`.
        let dir_headroom = TempStrDir::default();
        let headroom_pool = NoGrowMemoryPool::new(16 * 1024);
        let headroom_pool_dyn: Arc<dyn MemoryPool> = headroom_pool.clone();
        // 512 rows * (8 B data + 16 B interleave) = ~12.3 KiB > 12 KiB free
        // after 4 KiB flush headroom, but fits cleanly once headroom shrinks.
        let pids_h: Vec<u32> = (0..512).map(|i| (i % 4) as u32).collect();
        let vals_h: Vec<i32> = (0..512).collect();
        let b1 = make_batch(&pids_h, &vals_h, None);
        let b2 = make_batch(&pids_h, &vals_h, None);
        let reader_h = TwoFileShuffler::new(Path::from(dir_headroom.as_ref()), 4)
            .with_memory_pool(Arc::clone(&headroom_pool_dyn))
            .shuffle(batches_to_stream(vec![b1, b2]))
            .await
            .unwrap();
        assert!(headroom_pool.peak_reserved() <= 16 * 1024);
        let total_h: usize = (0..4).map(|p| reader_h.partition_size(p).unwrap()).sum();
        assert_eq!(total_h, 1024);
        drop(reader_h);
        assert_eq!(headroom_pool.reserved(), 0);

        // 3. A single batch whose full backing allocation exceeds the pool
        //    fails closed with `ResourcesExhausted` (zero uncharged slicing,
        //    zero leaks) in both `TwoFileShuffler` and legacy `IvfShuffler`.
        let oversized_pool = NoGrowMemoryPool::new(4 * 1024);
        let oversized_pool_dyn: Arc<dyn MemoryPool> = oversized_pool.clone();
        let pids_big: Vec<u32> = (0..256).map(|i| (i % 4) as u32).collect();
        let vals_big: Vec<i32> = (0..256).collect();
        let dir_oversized = TempStrDir::default();
        let err_oversized = TwoFileShuffler::new(Path::from(dir_oversized.as_ref()), 4)
            .with_memory_pool(Arc::clone(&oversized_pool_dyn))
            .shuffle(batches_to_stream(vec![make_batch(
                &pids_big, &vals_big, None,
            )]))
            .await
            .err()
            .expect("expected ResourcesExhausted for oversized single batch");
        assert!(
            err_oversized.to_string().contains("Resources exhausted"),
            "expected ResourcesExhausted from TwoFileShuffler, got: {err_oversized}"
        );
        assert_eq!(oversized_pool.reserved(), 0);

        let tiny_pool = NoGrowMemoryPool::new(1);
        let tiny_pool_dyn: Arc<dyn MemoryPool> = tiny_pool.clone();
        let dir_two = TempStrDir::default();
        let err_two = TwoFileShuffler::new(Path::from(dir_two.as_ref()), 2)
            .with_memory_pool(Arc::clone(&tiny_pool_dyn))
            .shuffle(batches_to_stream(vec![make_batch(&[0, 1], &[1, 2], None)]))
            .await
            .err()
            .expect("expected ResourcesExhausted from TwoFileShuffler");
        assert!(
            err_two.to_string().contains("Resources exhausted"),
            "expected ResourcesExhausted from TwoFileShuffler, got: {err_two}"
        );
        assert_eq!(tiny_pool.reserved(), 0);

        // 4. Unconditional fixed per-partition sort tables (3 * num_partitions *
        //    8 B = 96 KiB for 4,096 partitions on 64-bit) must be reserved
        //    before allocation rather than capped at `pool / 4`: a 64 KiB pool
        //    fails closed with `ResourcesExhausted` and zero uncharged tables.
        let tables_pool = NoGrowMemoryPool::new(64 * 1024);
        let tables_pool_dyn: Arc<dyn MemoryPool> = tables_pool.clone();
        let dir_tables = TempStrDir::default();
        let err_tables = TwoFileShuffler::new(Path::from(dir_tables.as_ref()), 4096)
            .with_memory_pool(Arc::clone(&tables_pool_dyn))
            .shuffle(batches_to_stream(vec![make_batch(&[0, 1], &[1, 2], None)]))
            .await
            .err()
            .expect("4,096-partition fixed tables (96 KiB) must fail closed under 64 KiB pool");
        assert!(
            err_tables.to_string().contains("Resources exhausted"),
            "expected ResourcesExhausted for fixed partition workspace, got: {err_tables}"
        );
        assert_eq!(tables_pool.reserved(), 0);
        assert!(tables_pool.peak_reserved() <= 64 * 1024);

        let dir_legacy = TempStrDir::default();
        let err_legacy = IvfShuffler::new(Path::from(dir_legacy.as_ref()), 2)
            .with_memory_pool(Arc::clone(&tiny_pool_dyn))
            .shuffle(batches_to_stream(vec![make_batch(&[0, 1], &[1, 2], None)]))
            .await
            .err()
            .expect("expected ResourcesExhausted from IvfShuffler");
        assert!(
            err_legacy.to_string().contains("Resources exhausted"),
            "expected ResourcesExhausted from IvfShuffler, got: {err_legacy}"
        );
        assert_eq!(tiny_pool.reserved(), 0);
    }
}
