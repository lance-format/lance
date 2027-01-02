// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Disk-based shuffle a stream of [RecordBatch] into each IVF partition.
//!
//! 1. write the entire stream to a file
//! 2. count the number of rows in each partition
//! 3. read the data back into memory and shuffle into grouped vectors
//!
//! Problems for the future:
//! 1. while groupby column will stay the same, we may want to include extra data columns in the future
//! 2. shuffling into memory is fast but we should add disk buffer to support bigger datasets

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use arrow::array::{
    ArrayBuilder, FixedSizeListBuilder, StructBuilder, UInt8Builder, UInt32Builder, UInt64Builder,
};
use arrow::buffer::{OffsetBuffer, ScalarBuffer};
use arrow::compute::sort_to_indices;
use arrow::datatypes::UInt32Type;
use arrow_array::{Array, RecordBatch, UInt32Array, cast::AsArray, types::UInt64Type};
use arrow_array::{FixedSizeListArray, UInt8Array};
use arrow_array::{ListArray, StructArray, UInt64Array};
use arrow_schema::{DataType, Field, Fields};
use futures::stream::repeat_with;
use futures::{FutureExt, Stream, StreamExt, TryStreamExt, stream};
use lance_arrow::RecordBatchExt;
use lance_core::cache::LanceCache;
use lance_core::utils::address::RowAddress;
use lance_core::utils::futures::StreamOnDropExt;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, ROW_ID, Result, datatypes::Schema};
use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
use lance_file::reader::{FileReader as Lancev2FileReader, FileReaderOptions};
use lance_file::version::ConcreteFileVersion;
use lance_file::versions;
use lance_file::versions::v1::reader::FileReader as V1FileReader;
use lance_file::versions::v1::writer::FileWriter as V1FileWriter;
use lance_file::writer::FileWriterOptions;
use lance_io::ReadBatchParams;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_io::stream::RecordBatchStream;
use lance_io::utils::CachedFileSize;
use lance_table::format::SelfDescribingFileReader;
use lance_table::io::manifest::ManifestDescribing;
use log::info;

use crate::vector::PART_ID_COLUMN;
use crate::vector::ivf::IvfTransformer;
use crate::vector::transform::Transformer;

const UNSORTED_BUFFER: &str = "unsorted.lance";
const SHUFFLE_BATCH_SIZE: usize = 1024;

/// Returns the temp dir path plus a guard whose `Drop` removes the directory.
fn get_temp_dir() -> Result<(Path, tempfile::TempDir)> {
    let dir = tempfile::TempDir::new()?;
    let tmp_dir_path =
        Path::from_filesystem_path(dir.path()).map_err(|e| Error::io_source(Box::new(e)))?;
    Ok((tmp_dir_path, dir))
}

/// A builder for a partition of data
///
/// After we sort a batch of data into partitions we append those slices into this builder.
///
/// The builder is pre-allocated and so this extend operation should only be a memcpy
#[derive(Debug)]
struct PartitionBuilder {
    builder: StructBuilder,
}

// Fork of arrow_array::builder::make_builder that handles FixedSizeList >_<
//
// Not really suitable for upstreaming because FixedSizeListBuilder<Box<dyn ArrayBuilder>> is
// awkward and the entire make_builder function needs some overhaul (dyn ArrayBuilder should have
// an extend(array: &dyn Array) method).
fn make_builder(datatype: &DataType, capacity: usize) -> Box<dyn ArrayBuilder> {
    if let DataType::FixedSizeList(inner, dim) = datatype {
        let inner_builder =
            arrow_array::builder::make_builder(inner.data_type(), capacity * (*dim) as usize);
        Box::new(FixedSizeListBuilder::new(inner_builder, *dim))
    } else {
        arrow_array::builder::make_builder(datatype, capacity)
    }
}

// Fork of StructBuilder::from_fields that handles FixedSizeList >_<
fn from_fields(fields: impl Into<Fields>, capacity: usize) -> StructBuilder {
    let fields = fields.into();
    let mut builders = Vec::with_capacity(fields.len());
    for field in &fields {
        builders.push(make_builder(field.data_type(), capacity));
    }
    StructBuilder::new(fields, builders)
}

impl PartitionBuilder {
    fn new(schema: &arrow_schema::Schema, initial_capacity: usize) -> Self {
        let builder = from_fields(schema.fields.clone(), initial_capacity);
        Self { builder }
    }

    fn extend(&mut self, batch: &RecordBatch) {
        for _ in 0..batch.num_rows() {
            self.builder.append(true);
        }
        let schema = batch.schema_ref();
        for (field_idx, (col, field)) in batch.columns().iter().zip(schema.fields()).enumerate() {
            match field.data_type() {
                DataType::UInt32 => {
                    let col = col.as_any().downcast_ref::<UInt32Array>().unwrap();
                    self.builder
                        .field_builder::<UInt32Builder>(field_idx)
                        .unwrap()
                        .append_slice(col.values());
                }
                DataType::UInt64 => {
                    let col = col.as_any().downcast_ref::<UInt64Array>().unwrap();
                    self.builder
                        .field_builder::<UInt64Builder>(field_idx)
                        .unwrap()
                        .append_slice(col.values());
                }
                DataType::FixedSizeList(inner, _) => {
                    let col = col.as_any().downcast_ref::<FixedSizeListArray>().unwrap();
                    match inner.data_type() {
                        DataType::UInt8 => {
                            let values =
                                col.values().as_any().downcast_ref::<UInt8Array>().unwrap();
                            let fsl_builder = self
                                .builder
                                .field_builder::<FixedSizeListBuilder<Box<dyn ArrayBuilder>>>(
                                    field_idx,
                                )
                                .unwrap();
                            // TODO: Upstream an append_many to FSL builder
                            for _ in 0..col.len() {
                                fsl_builder.append(true);
                            }
                            fsl_builder
                                .values()
                                .as_any_mut()
                                .downcast_mut::<UInt8Builder>()
                                .unwrap()
                                .append_slice(values.values());
                        }
                        _ => panic!("Unexpected fixed size list item type in shuffled file"),
                    }
                }
                _ => panic!("Unexpected column type in shuffled file"),
            }
        }
    }

    // Convert the partition builder into a list array with 1 row
    fn finish(mut self) -> Result<ListArray> {
        let struct_array = Arc::new(self.builder.finish());

        let item_field = Arc::new(Field::new("item", struct_array.data_type().clone(), true));

        Ok(ListArray::try_new(
            item_field,
            OffsetBuffer::new(ScalarBuffer::<i32>::from(vec![
                0,
                struct_array.len() as i32,
            ])),
            struct_array,
            None,
        )?)
    }
}

struct PartitionListBuilder {
    partitions: Vec<Option<PartitionBuilder>>,
    partition_sizes: Vec<u64>,
}

impl PartitionListBuilder {
    fn new(partition_sizes: Vec<u64>) -> Self {
        Self {
            partitions: Vec::default(),
            partition_sizes,
        }
    }

    fn extend(&mut self, batch: &RecordBatch) {
        if batch.num_rows() == 0 {
            return;
        }

        if self.partitions.is_empty() {
            let schema = batch.schema();
            self.partitions = Vec::from_iter(self.partition_sizes.iter().map(|part_size| {
                if *part_size == 0 {
                    None
                } else {
                    Some(PartitionBuilder::new(schema.as_ref(), *part_size as usize))
                }
            }))
        }

        let part_ids = batch[PART_ID_COLUMN].as_primitive::<UInt32Type>();

        let part_id = part_ids.value(0) as usize;

        let builder = &mut self.partitions[part_id];
        builder
            .as_mut()
            .expect("partition size was zero but received data for partition")
            .extend(batch);
    }

    fn finish(self) -> Result<Vec<ListArray>> {
        self.partitions
            .into_iter()
            .filter_map(|builder| builder.map(|builder| builder.finish()))
            .collect()
    }
}

/// A precomputed row-id to IVF partition lookup.
///
/// Row ids are logical, `(fragment_id << 32) | row_offset`, so [`PartitionMap`]
/// can index most of them directly and answer a lookup without hashing. This
/// matters for index builds that supply precomputed partitions for a very large
/// table, where the lookup runs once per row.
pub trait PartitionLookup: Clone + Send + Sync + 'static {
    /// Whether the lookup contains no partitions at all.
    fn is_empty(&self) -> bool;

    /// Return the partition for `row_id`, or `None` when it has none.
    fn get(&self, row_id: u64) -> Option<u32>;
}

impl PartitionLookup for HashMap<u64, u32> {
    fn is_empty(&self) -> bool {
        Self::is_empty(self)
    }

    fn get(&self, row_id: u64) -> Option<u32> {
        Self::get(self, &row_id).copied()
    }
}

/// Row offsets up to this many rows past the last recorded one stay dense.
///
/// A fragment starts with no rows, so this slack is what lets the first offsets
/// of an ordinary fragment index directly.
const MAX_DENSE_GAP: usize = 1024;

/// A dense fragment may span at most this many offsets per assigned row.
///
/// The dense layout costs one `u32` per offset of the span, while the sparse one
/// costs a `HashMap` entry per assigned row, so a factor of two keeps the span
/// cheaper than the map it would replace.
///
/// Basing the limit on assigned rows rather than on the span already allocated is
/// what stops regularly spaced row ids from staying dense: with the span as the
/// base, every accepted gap raised the next limit, and seven assignments could
/// ask for a gigabyte (see `test_partition_map_switches_to_sparse_for_sparse_ids`).
const DENSE_SPAN_PER_ROW: usize = 2;

/// The rows of one fragment, indexed by row offset.
#[derive(Debug, Clone, Default)]
struct DenseRows {
    /// One entry per row offset, `u32::MAX` for offsets without a partition.
    rows: Vec<u32>,
    /// Offsets in `rows` that hold a partition. Re-inserting an offset does not
    /// count twice, so duplicates cannot raise the span limit.
    assigned: usize,
}

impl DenseRows {
    /// Insert one offset, returning a sparse map when the span would outgrow the
    /// rows it holds.
    ///
    /// The decision is made before the resize: `Vec::resize` allocates the whole
    /// span, which is unbounded for a logical row id.
    fn insert(&mut self, offset: u32, partition: u32) -> Option<HashMap<u32, u32>> {
        let index = offset as usize;
        if let Some(slot) = self.rows.get_mut(index) {
            if *slot == u32::MAX {
                self.assigned += 1;
            }
            *slot = partition;
            return None;
        }

        let span_limit = self
            .assigned
            .saturating_mul(DENSE_SPAN_PER_ROW)
            .saturating_add(MAX_DENSE_GAP);
        if index >= span_limit {
            let mut entries: HashMap<u32, u32> = self
                .rows
                .iter()
                .enumerate()
                .filter_map(|(offset, value)| {
                    (*value != u32::MAX).then_some((offset as u32, *value))
                })
                .collect();
            entries.insert(offset, partition);
            return Some(entries);
        }

        self.rows.resize(index + 1, u32::MAX);
        self.rows[index] = partition;
        self.assigned += 1;
        None
    }

    #[inline]
    fn get(&self, offset: u32) -> Option<u32> {
        let partition = *self.rows.get(offset as usize)?;
        (partition != u32::MAX).then_some(partition)
    }
}

/// The partitions recorded for the rows of one fragment.
#[derive(Debug, Clone)]
enum FragmentRows {
    /// One entry per row offset up to the highest assigned one.
    Dense(DenseRows),
    /// Only the offsets that have a partition. Used once the offsets are too
    /// sparse to index directly, see [`DENSE_SPAN_PER_ROW`].
    Sparse(HashMap<u32, u32>),
}

impl Default for FragmentRows {
    fn default() -> Self {
        Self::Dense(DenseRows::default())
    }
}

impl FragmentRows {
    fn insert(&mut self, offset: u32, partition: u32) {
        match self {
            Self::Sparse(entries) => {
                entries.insert(offset, partition);
            }
            Self::Dense(dense) => {
                if let Some(entries) = dense.insert(offset, partition) {
                    *self = Self::Sparse(entries);
                }
            }
        }
    }

    #[inline]
    fn get(&self, offset: u32) -> Option<u32> {
        match self {
            Self::Dense(dense) => dense.get(offset),
            Self::Sparse(entries) => entries.get(&offset).copied(),
        }
    }
}

/// Fragment ids up to this value get a slot in the direct index.
///
/// Fragment ids are dense from 0, so one `Vec` per id is a small fixed cost. A
/// partition file that names a much higher fragment is not from
/// `compute_partitions`, or is corrupt; those fragments go to `overflow` so that
/// a stray id cannot allocate one slot per id of its value.
const MAX_DIRECT_FRAGMENT: u32 = 1 << 20;

/// A row-id to IVF partition map, dense for compact row ids.
///
/// Row ids encode a physical address, `(fragment_id << 32) | row_offset`, so a
/// fragment is indexed directly: one `u32` per row plus one `Vec` per fragment,
/// 4 bytes per row instead of a `HashMap` entry per row. `u32::MAX` marks a row
/// without a precomputed partition.
///
/// Both parts of the id can be sparse in practice, and either one indexing its
/// span would allocate far more than the rows it describes:
///
/// - A fragment whose offsets are too spread out keeps only the offsets it has,
///   in a `HashMap`. The dense span may be at most `DENSE_SPAN_PER_ROW` offsets
///   per assigned row plus a fixed slack, measured on assigned offsets rather
///   than on the span already allocated.
/// - A fragment id past `MAX_DIRECT_FRAGMENT` (2^20) is keyed in `overflow`
///   instead of growing `fragments`.
///
/// The direct layout stays the common case, and every layout answers a lookup in
/// constant time.
#[derive(Debug, Clone, Default)]
pub struct PartitionMap {
    /// The rows of each fragment, indexed by fragment id.
    fragments: Vec<FragmentRows>,
    /// The rows of fragments whose id is too high to index directly.
    overflow: HashMap<u32, FragmentRows>,
}

impl PartitionMap {
    /// Create an empty map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert one `row_id -> partition` pair.
    ///
    /// `partition` must not be `u32::MAX`. That value is reserved as the "no
    /// partition" marker, so such a row would read back as missing.
    pub fn insert(&mut self, row_id: u64, partition: u32) {
        debug_assert_ne!(
            partition,
            u32::MAX,
            "u32::MAX is reserved as the 'no partition' marker"
        );
        let address = RowAddress::from(row_id);
        let offset = address.row_offset();
        self.rows_mut(address.fragment_id())
            .insert(offset, partition);
    }

    fn rows_mut(&mut self, fragment: u32) -> &mut FragmentRows {
        if fragment < MAX_DIRECT_FRAGMENT {
            let index = fragment as usize;
            if self.fragments.len() <= index {
                self.fragments.resize_with(index + 1, FragmentRows::default);
            }
            &mut self.fragments[index]
        } else {
            self.overflow.entry(fragment).or_default()
        }
    }

    /// Return the partition for `row_id`, or `None` when it has none.
    #[inline]
    pub fn get(&self, row_id: u64) -> Option<u32> {
        let address = RowAddress::from(row_id);
        let fragment = address.fragment_id();
        let rows = if fragment < MAX_DIRECT_FRAGMENT {
            self.fragments.get(fragment as usize)?
        } else {
            self.overflow.get(&fragment)?
        };
        rows.get(address.row_offset())
    }

    /// Whether the map contains no partitions at all.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.fragments.is_empty() && self.overflow.is_empty()
    }

    /// Append every `(row_id, partition)` pair from one partitions-file batch.
    ///
    /// The partitions file calls the column `row_id`; this is distinct from the
    /// dataset's `_rowid` column, which is why [`ROW_ID`] is not used here.
    pub fn extend_from_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        let row_ids = batch
            .column_by_name("row_id")
            .and_then(|column| column.as_primitive_opt::<UInt64Type>())
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "malformed precomputed partitions file: expected a UInt64 'row_id' column, \
                     got schema {}",
                    batch.schema()
                ))
            })?;
        let partitions = batch
            .column_by_name("partition")
            .and_then(|column| column.as_primitive_opt::<UInt32Type>())
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "malformed precomputed partitions file: expected a UInt32 'partition' column, \
                     got schema {}",
                    batch.schema()
                ))
            })?;
        // Both columns are read through their values buffers, which ignore
        // validity, so a null would become whatever the buffer happens to hold.
        // Reject nulls rather than assign a row to an arbitrary partition.
        if row_ids.null_count() > 0 || partitions.null_count() > 0 {
            return Err(Error::invalid_input(format!(
                "malformed precomputed partitions file: nulls are not allowed \
                 ('row_id' has {}, 'partition' has {})",
                row_ids.null_count(),
                partitions.null_count()
            )));
        }
        for (row_id, partition) in row_ids.values().iter().zip(partitions.values().iter()) {
            // `u32::MAX` is the marker for "no partition" inside the map, so a
            // row that carries it would be dropped by the shuffle as missing and
            // silently shrink the index. Reject it where the file is read.
            if *partition == u32::MAX {
                return Err(Error::invalid_input(format!(
                    "malformed precomputed partitions file: partition {partition} for \
                     row_id {row_id} is the reserved 'no partition' marker"
                )));
            }
            self.insert(*row_id, *partition);
        }
        Ok(())
    }

    /// Build a map from a stream of `(row_id, partition)` record batches.
    pub async fn from_stream(stream: impl RecordBatchStream + Unpin + 'static) -> Result<Self> {
        let mut map = Self::new();
        let mut stream = stream;
        while let Some(batch) = stream.try_next().await? {
            map.extend_from_batch(&batch)?;
        }
        Ok(map)
    }
}

impl PartitionLookup for PartitionMap {
    fn is_empty(&self) -> bool {
        Self::is_empty(self)
    }

    fn get(&self, row_id: u64) -> Option<u32> {
        Self::get(self, row_id)
    }
}

/// Disk-based shuffle for a stream of [RecordBatch] into each IVF partition.
/// Sub-quantizer will be applied if provided.
///
/// Parameters
/// ----------
///   *data*: input data stream.
///   *column*: column name of the vector column.
///   *ivf*: IVF model.
///   *num_partitions*: number of IVF partitions.
///   *num_sub_vectors*: number of PQ sub-vectors.
///
/// Returns
/// -------
///   `Result<Vec<impl Stream<Item = Result<RecordBatch>>>>`: a vector of streams
///   of shuffled partitioned data. Each stream corresponds to a partition and
///   is sorted within the stream. Consumer of these streams is expected to merge
///   the streams into a single stream by k-list merge algo.
///
/// This keeps the original `HashMap` lookup for compatibility. New callers
/// should prefer [`shuffle_dataset_with_partition_map`].
#[allow(clippy::too_many_arguments)]
pub async fn shuffle_dataset(
    data: impl RecordBatchStream + Unpin + 'static,
    ivf: Arc<IvfTransformer>,
    precomputed_partitions: Option<HashMap<u64, u32>>,
    num_partitions: u32,
    shuffle_partition_batches: usize,
    shuffle_partition_concurrency: usize,
    precomputed_shuffle_buffers: Option<(Path, Vec<String>)>,
) -> Result<Vec<impl Stream<Item = Result<RecordBatch>>>> {
    shuffle_dataset_impl(
        data,
        ivf,
        precomputed_partitions,
        num_partitions,
        shuffle_partition_batches,
        shuffle_partition_concurrency,
        precomputed_shuffle_buffers,
    )
    .await
}

/// Same as [`shuffle_dataset`], but uses a [`PartitionMap`] for the precomputed
/// row-id to partition lookup.
#[allow(clippy::too_many_arguments)]
pub async fn shuffle_dataset_with_partition_map(
    data: impl RecordBatchStream + Unpin + 'static,
    ivf: Arc<IvfTransformer>,
    precomputed_partitions: Option<PartitionMap>,
    num_partitions: u32,
    shuffle_partition_batches: usize,
    shuffle_partition_concurrency: usize,
    precomputed_shuffle_buffers: Option<(Path, Vec<String>)>,
) -> Result<Vec<impl Stream<Item = Result<RecordBatch>>>> {
    shuffle_dataset_impl(
        data,
        ivf,
        precomputed_partitions,
        num_partitions,
        shuffle_partition_batches,
        shuffle_partition_concurrency,
        precomputed_shuffle_buffers,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn shuffle_dataset_impl<P: PartitionLookup>(
    data: impl RecordBatchStream + Unpin + 'static,
    ivf: Arc<IvfTransformer>,
    precomputed_partitions: Option<P>,
    num_partitions: u32,
    shuffle_partition_batches: usize,
    shuffle_partition_concurrency: usize,
    precomputed_shuffle_buffers: Option<(Path, Vec<String>)>,
) -> Result<Vec<impl Stream<Item = Result<RecordBatch>>>> {
    // step 1: either use precomputed shuffle files or write shuffle data to a file
    let shuffler = if let Some((path, buffers)) = precomputed_shuffle_buffers {
        info!("Precomputed shuffle files provided, skip calculation of IVF partition.");
        let mut shuffler = IvfShuffler::try_new(num_partitions, Some(path), true, None)?;
        shuffler.set_unsorted_buffers(&buffers);

        shuffler
    } else {
        info!(
            "Calculating IVF partitions for vectors (num_partitions={}, precomputed_partitions={})",
            num_partitions,
            precomputed_partitions.is_some()
        );
        let mut shuffler = IvfShuffler::try_new(num_partitions, None, true, None)?;

        let precomputed_partitions = precomputed_partitions.map(Arc::new);
        let stream = data
            .zip(repeat_with(move || ivf.clone()))
            .map(move |(b, ivf)| {
                // If precomputed_partitions map is provided, use it
                // for fast partitions.
                let partition_map = precomputed_partitions.clone();

                lance_core::utils::tokio::spawn(async move {
                    let mut batch = b?;

                    if let Some(partition_map) = partition_map.as_ref()
                        && !partition_map.is_empty()
                    {
                        let row_ids = batch
                            .column_by_name(ROW_ID)
                            .ok_or(Error::index("column does not exist".to_string()))?;
                        let part_ids = UInt32Array::from_iter(
                            row_ids
                                .as_primitive::<UInt64Type>()
                                .values()
                                .iter()
                                .map(|row_id| partition_map.get(*row_id)),
                        );
                        let part_ids = UInt32Array::from(part_ids);
                        batch = batch
                            .try_with_column(
                                Field::new(PART_ID_COLUMN, part_ids.data_type().clone(), true),
                                Arc::new(part_ids.clone()),
                            )
                            .expect("failed to add part id column");

                        if part_ids.null_count() > 0 {
                            info!(
                                "Filter out rows without valid partition IDs: null_count={}",
                                part_ids.null_count()
                            );
                            let indices = UInt32Array::from_iter(
                                part_ids
                                    .iter()
                                    .enumerate()
                                    .filter_map(|(idx, v)| v.map(|_| idx as u32)),
                            );
                            assert_eq!(indices.len(), batch.num_rows() - part_ids.null_count());
                            batch = batch.take(&indices)?;
                        }
                    }
                    ivf.transform(&batch)
                })
            })
            .buffer_unordered(get_num_compute_intensive_cpus())
            .map(|res| match res {
                Ok(Ok(batch)) => Ok(batch),
                Ok(Err(err)) => Err(err),
                Err(join_err) => Err(Error::execution(join_err.to_string())),
            })
            .boxed();

        let start = std::time::Instant::now();
        shuffler.write_unsorted_stream(stream).await?;
        info!(
            "wrote partition assignment to unsorted tmp file in {:?}",
            start.elapsed()
        );

        shuffler
    };

    // step 2: stream in the shuffle data in chunks and write sorted chunks out
    let start = std::time::Instant::now();
    let partition_files = shuffler
        .write_partitioned_shuffles(shuffle_partition_batches, shuffle_partition_concurrency)
        .await?;
    info!("created sorted chunks in {:?}", start.elapsed());

    // step 3: load the sorted chunks, consumers are expect to be responsible for merging the streams
    let start = std::time::Instant::now();
    let streams =
        IvfShuffler::load_partitioned_shuffles(&shuffler.output_dir, partition_files).await?;
    info!("merged partitioned shuffles in {:?}", start.elapsed());

    // Clone the temp-dir guard into each returned stream so the shuffle
    // files are removed only after the consumer drops every stream.
    let temp_dir_guard = shuffler.owned_temp_dir.clone();
    let guarded_streams = streams
        .into_iter()
        .map(|stream| {
            let guard = temp_dir_guard.clone();
            stream.on_drop(move || drop(guard))
        })
        .collect::<Vec<_>>();

    Ok(guarded_streams)
}

pub async fn shuffle_vectors(
    unsorted_filenames: Vec<String>,
    dir_path: Path,
    ivf_centroids: FixedSizeListArray,
    shuffle_output_root_filename: &str,
) -> Result<Vec<String>> {
    let num_partitions = ivf_centroids.len() as u32;
    let shuffle_partition_batches = SHUFFLE_BATCH_SIZE * 10;
    let shuffle_partition_concurrency = 2;
    let mut shuffler = IvfShuffler::try_new(
        num_partitions,
        Some(dir_path),
        false,
        Some(shuffle_output_root_filename.to_string()),
    )?;

    shuffler.set_unsorted_buffers(&unsorted_filenames);

    let partition_files = shuffler
        .write_partitioned_shuffles(shuffle_partition_batches, shuffle_partition_concurrency)
        .await?;

    Ok(partition_files)
}

#[derive(Clone)]
pub struct IvfShuffler {
    unsorted_buffers: Vec<String>,

    num_partitions: u32,

    output_dir: Path,

    // `Some` for an auto-created `output_dir`; cleanup runs when the last
    // clone of this `Arc` is dropped. `None` when the caller owns cleanup.
    owned_temp_dir: Option<Arc<tempfile::TempDir>>,

    // whether the lance file is v1 (legacy) or v2
    is_legacy: bool,

    shuffle_output_root_filename: String,

    format_version: ConcreteFileVersion,
}

/// Represents a range of batches in a file that should be shuffled
struct ShuffleInput {
    // the idx of the file in IvfShuffler::unsorted_buffers
    file_idx: usize,
    // the start index of the batch in the file
    start: usize,
    // the end index of the batch in the file
    end: usize,
}

/// Count one batch's partition ids into `partition_sizes`. The ids can come
/// from a precomputed partitions file or shuffle buffer, so an id past
/// `num_partitions` is an input error, not an index panic in the counting task.
fn count_partition_ids(
    part_ids: &UInt32Array,
    num_partitions: u32,
    partition_sizes: &mut [u64],
) -> Result<()> {
    for &part_id in part_ids.values() {
        let Some(size) = partition_sizes.get_mut(part_id as usize) else {
            return Err(Error::invalid_input(format!(
                "precomputed partition id {part_id} is out of range [0, {num_partitions})"
            )));
        };
        *size += 1;
    }
    Ok(())
}

/// Translate a batch range into the row range to read from a v2 unsorted buffer.
///
/// The last batch of a file is partial whenever the row count is not a multiple of
/// [`SHUFFLE_BATCH_SIZE`], so the end has to be clamped: `ReadBatchParams::Range`
/// rejects a range that runs past the file (`valid_given_len` requires `end <= len`).
fn shuffle_row_range(reader: &Lancev2FileReader, start: usize, end: usize) -> Range<usize> {
    let num_rows = reader.metadata().num_rows as usize;
    (start * SHUFFLE_BATCH_SIZE)..std::cmp::min(end * SHUFFLE_BATCH_SIZE, num_rows)
}

impl IvfShuffler {
    pub fn try_new(
        num_partitions: u32,
        output_dir: Option<Path>,
        is_legacy: bool,
        shuffle_output_root_filename: Option<String>,
    ) -> Result<Self> {
        let (output_dir, owned_temp_dir) = match output_dir {
            Some(output_dir) => (output_dir, None),
            None => {
                let (path, dir) = get_temp_dir()?;
                (path, Some(Arc::new(dir)))
            }
        };

        let shuffle_output_root_filename = match shuffle_output_root_filename {
            Some(shuffle_output_root_filename) => shuffle_output_root_filename,
            None => "sorted".to_string(),
        };

        Ok(Self {
            num_partitions,
            output_dir,
            owned_temp_dir,
            unsorted_buffers: vec![],
            is_legacy,
            shuffle_output_root_filename,
            format_version: ConcreteFileVersion::V2_0,
        })
    }

    pub fn with_format_version(mut self, format_version: ConcreteFileVersion) -> Self {
        self.format_version = format_version;
        self
    }

    /// Set the unsorted buffers to be shuffled.
    pub fn set_unsorted_buffers(&mut self, unsorted_buffers: &[impl ToString]) {
        self.unsorted_buffers = unsorted_buffers.iter().map(|x| x.to_string()).collect();
    }

    pub async fn write_unsorted_stream(
        &mut self,
        data: impl Stream<Item = Result<RecordBatch>>,
    ) -> Result<()> {
        let storage = Storage::local();
        let path = self.output_dir.clone().join(UNSORTED_BUFFER);
        let writer = storage.create(&path).await?;

        let mut data = Box::pin(data.peekable());
        let schema = match data.as_mut().peek_mut().await {
            Some(Ok(batch)) => batch.schema(),
            Some(Err(err)) => {
                // Using Error::Stop as dummy value to take the error out.
                return Err(std::mem::replace(err, Error::Stop));
            }
            None => {
                return Err(Error::invalid_input_source("data must not be empty".into()));
            }
        };

        // validate the schema,
        // we need to have row ID and partition ID column
        schema
            .column_with_name(ROW_ID)
            .ok_or(Error::io("row ID column not found".to_owned()))?;
        schema
            .column_with_name(PART_ID_COLUMN)
            .ok_or(Error::io("partition ID column not found".to_owned()))?;

        info!("Writing unsorted data to disk at {}", path);
        info!("with schema: {:?}", schema);

        let mut file_writer = V1FileWriter::<ManifestDescribing>::with_object_writer(
            writer,
            Schema::try_from(schema.as_ref())?,
            &Default::default(),
        )?;

        let mut batches_processed = 0;
        while let Some(batch) = data.next().await {
            if batches_processed % 1000 == 0 {
                info!("Partition assignment progress {}/?", batches_processed);
            }
            batches_processed += 1;
            file_writer.write(&[batch?]).await?;
        }

        file_writer.finish().await?;

        self.set_unsorted_buffers(&[UNSORTED_BUFFER]);

        Ok(())
    }

    async fn total_batches(&self) -> Result<Vec<usize>> {
        let mut total_batches = vec![];
        for buffer in &self.unsorted_buffers {
            let storage = Storage::local();
            let path = self.output_dir.clone().join(buffer.as_str());

            if self.is_legacy {
                let reader = V1FileReader::try_new_self_described(&storage, &path, None).await?;
                total_batches.push(reader.num_batches());
            } else {
                let scheduler_config = SchedulerConfig::max_bandwidth(&storage);
                let scheduler = ScanScheduler::new(storage.into(), scheduler_config);
                let file = scheduler
                    .open_file(&path, &CachedFileSize::unknown())
                    .await?;
                let cache = lance_core::cache::LanceCache::with_capacity(128 * 1024 * 1024);

                let reader = Lancev2FileReader::try_open(
                    file,
                    None,
                    Default::default(),
                    &cache,
                    FileReaderOptions::default(),
                )
                .await?;
                // A trailing partial batch still holds rows, so round up. The two
                // readers below clamp their range to `num_rows` to stay inside the file.
                let num_batches = reader
                    .metadata()
                    .num_rows
                    .div_ceil(SHUFFLE_BATCH_SIZE as u64);
                total_batches.push(num_batches as usize);
            }
        }
        Ok(total_batches)
    }

    async fn count_partition_size(&self, inputs: &[ShuffleInput]) -> Result<Vec<u64>> {
        let storage = Storage::local();
        let mut partition_sizes = vec![0; self.num_partitions as usize];
        let scheduler = ScanScheduler::new(
            Arc::new(storage.clone()),
            SchedulerConfig::max_bandwidth(&storage),
        );

        for &ShuffleInput {
            file_idx,
            start,
            end,
        } in inputs
        {
            let file_name = &self.unsorted_buffers[file_idx];
            let path = self.output_dir.clone().join(file_name.as_str());

            if self.is_legacy {
                let reader = V1FileReader::try_new_self_described(&storage, &path, None).await?;
                let lance_schema = reader
                    .schema()
                    .project(&[PART_ID_COLUMN])
                    .expect("part id should exist");

                let mut stream = stream::iter(start..end)
                    .map(|i| reader.read_batch(i as i32, .., &lance_schema))
                    .buffer_unordered(16);

                while let Some(batch) = stream.next().await {
                    let batch = batch?;
                    let part_ids: &UInt32Array = batch
                        .column_by_name(PART_ID_COLUMN)
                        .expect("Partition ID column not found")
                        .as_primitive();
                    count_partition_ids(part_ids, self.num_partitions, &mut partition_sizes)?;
                }
            } else {
                let file = scheduler
                    .open_file(&path, &CachedFileSize::unknown())
                    .await?;
                let reader = Lancev2FileReader::try_open(
                    file,
                    None,
                    Default::default(),
                    &LanceCache::no_cache(),
                    FileReaderOptions::default(),
                )
                .await?;
                let mut stream = reader
                    .read_stream(
                        lance_io::ReadBatchParams::Range(shuffle_row_range(&reader, start, end)),
                        SHUFFLE_BATCH_SIZE as u32,
                        16,
                        FilterExpression::no_filter(),
                    )
                    .await
                    .unwrap();

                while let Some(batch) = stream.next().await {
                    let batch = batch?;
                    let part_ids: &UInt32Array = batch
                        .column_by_name(PART_ID_COLUMN)
                        .expect("Partition ID column not found")
                        .as_primitive();
                    count_partition_ids(part_ids, self.num_partitions, &mut partition_sizes)?;
                }
            }
        }

        Ok(partition_sizes)
    }

    async fn shuffle_to_partitions(
        &self,
        inputs: &[ShuffleInput],
        partition_size: Vec<u64>,
        num_batches_to_sort: usize,
    ) -> Result<Vec<ListArray>> {
        info!("Shuffling into memory");

        let mut num_processed = 0;
        let mut partitions_builder = PartitionListBuilder::new(partition_size);

        for &ShuffleInput {
            file_idx,
            start,
            end,
        } in inputs
        {
            let storage = Storage::local();
            let file_name = &self.unsorted_buffers[file_idx];
            let path = self.output_dir.clone().join(file_name.as_str());
            let mut _reader_handle = None;

            let mut stream = if self.is_legacy {
                _reader_handle =
                    Some(V1FileReader::try_new_self_described(&storage, &path, None).await?);

                stream::iter(start..end)
                    .map(|i| {
                        let reader = _reader_handle.as_ref().unwrap();
                        reader.read_batch(i as i32, ReadBatchParams::RangeFull, reader.schema())
                    })
                    .buffered(16)
                    .boxed()
            } else {
                let scheduler_config = SchedulerConfig::max_bandwidth(&storage);
                let scheduler = ScanScheduler::new(Arc::new(storage), scheduler_config);
                let file = scheduler
                    .open_file(&path, &CachedFileSize::unknown())
                    .await?;
                let reader = Lancev2FileReader::try_open(
                    file,
                    None,
                    Default::default(),
                    &LanceCache::no_cache(),
                    FileReaderOptions::default(),
                )
                .await?;
                reader
                    .read_stream(
                        lance_io::ReadBatchParams::Range(shuffle_row_range(&reader, start, end)),
                        SHUFFLE_BATCH_SIZE as u32,
                        16,
                        FilterExpression::no_filter(),
                    )
                    .await?
                    .boxed()
            };

            while let Some(batch) = stream.next().await {
                if num_processed % 100 == 0 {
                    info!("Shuffle Progress {}/{}", num_processed, num_batches_to_sort);
                }
                num_processed += 1;

                let mut batch = batch?;

                if batch.num_rows() == 0 {
                    continue;
                }

                if let Some((row_id_idx, _)) = batch.schema().column_with_name("row_id") {
                    batch = batch.rename_column(row_id_idx, ROW_ID)?;
                }

                let part_ids: &UInt32Array = batch[PART_ID_COLUMN].as_primitive();
                let indices = sort_to_indices(&part_ids, None, None)?;
                let batch = batch.take(&indices)?;

                let sorted_part_ids: &UInt32Array = batch[PART_ID_COLUMN].as_primitive();

                let mut start = 0;
                let mut prev_id = sorted_part_ids.value(0);
                for (idx, part_id) in sorted_part_ids.values().iter().enumerate() {
                    if *part_id != prev_id {
                        partitions_builder.extend(&batch.slice(start, idx - start));
                        start = idx;
                        prev_id = *part_id;
                    }
                }
                partitions_builder.extend(&batch.slice(start, sorted_part_ids.len() - start));
            }
        }

        partitions_builder.finish()
    }

    pub async fn write_partitioned_shuffles(
        &self,
        batches_per_partition: usize,
        concurrent_jobs: usize,
    ) -> Result<Vec<String>> {
        let num_batches = self.total_batches().await?;
        let total_batches = num_batches.iter().sum();
        info!(
            "Sorting unsorted data into sorted chunks (batches_per_chunk={} concurrent_jobs={})",
            batches_per_partition, concurrent_jobs
        );
        stream::iter((0..total_batches).step_by(batches_per_partition))
            .zip(stream::repeat(num_batches))
            .map(|(i, num_batches)| {
                let this = self.clone();
                lance_core::utils::tokio::spawn(async move {
                    // first, calculate which files and ranges needs to be processed
                    let start = i;
                    let end = std::cmp::min(i + batches_per_partition, total_batches);
                    let num_batches_to_sort = end - start;
                    let mut input = vec![];

                    let mut cumulative_size = 0;
                    for (file_idx, partition_size) in num_batches.iter().enumerate() {
                        let cur_start = cumulative_size;
                        let cur_end = cumulative_size + partition_size;

                        cumulative_size += partition_size;

                        let should_include_file = start < cur_end && end > cur_start;

                        if !should_include_file {
                            continue;
                        }

                        // the current part doesn't overlap with the current batch
                        if start >= cur_end {
                            continue;
                        }

                        let local_start = start.saturating_sub(cur_start);
                        let local_end = std::cmp::min(end - cur_start, *partition_size);

                        input.push(ShuffleInput {
                            file_idx,
                            start: local_start,
                            end: local_end,
                        });
                    }

                    // second, count the number of rows in each partition
                    let size_counts = this.count_partition_size(&input).await?;

                    // third, shuffle the data into each partition
                    let shuffled = this
                        .shuffle_to_partitions(&input, size_counts, num_batches_to_sort)
                        .await?;

                    // finally, write the shuffled data to disk
                    let storage = Storage::local();
                    let output_file = format!("{}_{}.lance", this.shuffle_output_root_filename, i);
                    let path = this.output_dir.clone().join(output_file.clone());
                    let writer = storage.create(&path).await?;

                    info!(
                        "Chunk loaded into memory and sorted, writing to disk at {}",
                        path
                    );

                    let sorted_file_schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
                        "partitions",
                        shuffled.first().unwrap().data_type().clone(),
                        true,
                    )]));
                    let lance_schema = Schema::try_from(sorted_file_schema.as_ref())?;
                    let mut file_writer = versions::create_writer(
                        this.format_version,
                        writer,
                        lance_schema,
                        FileWriterOptions::default(),
                    )?;

                    for partition_and_idx in shuffled.into_iter().enumerate() {
                        let (idx, partition) = partition_and_idx;
                        if idx % 1000 == 0 {
                            info!("Writing partition {}/{}", idx, this.num_partitions);
                        }
                        let batch = RecordBatch::try_new(
                            sorted_file_schema.clone(),
                            vec![Arc::new(partition)],
                        )?;
                        file_writer.write_batch(&batch).await?;
                    }

                    file_writer.finish().await?;

                    Ok(output_file) as Result<String>
                })
                .map(|join_res| join_res.unwrap())
            })
            .buffered(concurrent_jobs)
            .try_collect()
            .await
    }

    pub async fn load_partitioned_shuffles(
        basedir: &Path,
        files: Vec<String>,
    ) -> Result<Vec<impl Stream<Item = Result<RecordBatch>> + use<>>> {
        if files.is_empty() {
            return Ok(Vec::new());
        }

        let storage = Arc::new(Storage::local());
        let scheduler_config = SchedulerConfig::max_bandwidth(&storage);
        Self::load_partitioned_shuffles_with_store(basedir, files, storage, scheduler_config).await
    }

    async fn load_partitioned_shuffles_with_store(
        basedir: &Path,
        files: Vec<String>,
        storage: Arc<Storage>,
        scheduler_config: SchedulerConfig,
    ) -> Result<Vec<impl Stream<Item = Result<RecordBatch>> + use<>>> {
        if files.is_empty() {
            return Ok(Vec::new());
        }

        let concurrency = storage.io_parallelism().clamp(1, files.len());

        stream::iter(files)
            .map(|file| {
                let path = basedir.clone().join(file);
                let storage = storage.clone();
                async move {
                    // Keep a dedicated ScanScheduler per shuffle file so sparse
                    // partition streams cannot deadlock on shared byte backpressure.
                    let scan_scheduler = ScanScheduler::new(storage, scheduler_config);
                    let file_scheduler = scan_scheduler
                        .open_file(&path, &CachedFileSize::unknown())
                        .await?;
                    let reader = lance_file::reader::FileReader::try_open(
                        file_scheduler,
                        None,
                        Arc::<DecoderPlugins>::default(),
                        &LanceCache::no_cache(),
                        FileReaderOptions::default(),
                    )
                    .await?;
                    let stream = reader
                        .read_stream(
                            ReadBatchParams::RangeFull,
                            /*batch_size=*/ 1,
                            /*batch_readahead=*/ 32,
                            FilterExpression::no_filter(),
                        )
                        .await?
                        .and_then(|batch| {
                            let list_array = batch
                                .column(0)
                                .as_any()
                                .downcast_ref::<ListArray>()
                                .expect("ListArray expected");
                            let struct_array = list_array
                                .values()
                                .as_any()
                                .downcast_ref::<StructArray>()
                                .expect("StructArray expected")
                                .clone();
                            let batch: RecordBatch = struct_array.into();
                            std::future::ready(Ok(batch))
                        });

                    Ok(stream)
                }
            })
            .buffered(concurrency)
            .try_collect()
            .await
    }
}

#[cfg(test)]
mod test {
    use arrow_array::{
        FixedSizeListArray, UInt8Array, UInt64Array,
        types::{UInt8Type, UInt32Type},
    };
    use arrow_schema::DataType;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::ROW_ID_FIELD;
    use lance_io::stream::RecordBatchStreamAdapter;
    use rand::RngCore;

    use crate::vector::PQ_CODE_COLUMN;

    use super::*;

    fn make_schema(pq_dim: u32) -> Arc<arrow_schema::Schema> {
        Arc::new(arrow_schema::Schema::new(vec![
            ROW_ID_FIELD.clone(),
            arrow_schema::Field::new(PART_ID_COLUMN, DataType::UInt32, true),
            arrow_schema::Field::new(
                PQ_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(arrow_schema::Field::new("item", DataType::UInt8, true)),
                    pq_dim as i32,
                ),
                false,
            ),
        ]))
    }

    fn make_stream_and_shuffler(
        include_empty_batches: bool,
    ) -> (impl RecordBatchStream, IvfShuffler) {
        let schema = make_schema(32);

        let schema2 = schema.clone();

        let stream =
            stream::iter(0..if include_empty_batches { 101 } else { 100 }).map(move |idx| {
                if include_empty_batches && idx == 100 {
                    return Ok(RecordBatch::try_new(
                        schema2.clone(),
                        vec![
                            Arc::new(UInt64Array::from_iter_values([])),
                            Arc::new(UInt32Array::from_iter_values([])),
                            Arc::new(
                                FixedSizeListArray::try_new_from_values(
                                    Arc::new(UInt8Array::from_iter_values([])) as Arc<dyn Array>,
                                    32,
                                )
                                .unwrap(),
                            ),
                        ],
                    )
                    .unwrap());
                }
                let start_idx = idx * (SHUFFLE_BATCH_SIZE as u64);
                let end_idx = (idx + 1) * (SHUFFLE_BATCH_SIZE as u64);
                let row_ids = Arc::new(UInt64Array::from_iter(start_idx..end_idx));

                let part_id = Arc::new(UInt32Array::from_iter(
                    (start_idx..end_idx).map(|_| idx as u32),
                ));

                let values = Arc::new(UInt8Array::from_iter(
                    (0..32 * SHUFFLE_BATCH_SIZE).map(|_| idx as u8),
                ));
                let pq_codes = Arc::new(
                    FixedSizeListArray::try_new_from_values(values as Arc<dyn Array>, 32).unwrap(),
                );

                Ok(
                    RecordBatch::try_new(schema2.clone(), vec![row_ids, part_id, pq_codes])
                        .unwrap(),
                )
            });

        let stream = RecordBatchStreamAdapter::new(schema, stream);

        let shuffler = IvfShuffler::try_new(100, None, true, None).unwrap();

        (stream, shuffler)
    }

    #[tokio::test]
    async fn test_missing_unsorted_buffer_returns_error() {
        let mut shuffler = IvfShuffler::try_new(1, None, false, None).unwrap();
        shuffler.set_unsorted_buffers(&["missing.lance"]);

        shuffler.total_batches().await.unwrap_err();
    }

    fn check_batch(batch: RecordBatch, idx: usize, num_rows: usize) {
        let row_ids = batch
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<UInt64Type>();
        let part_ids = batch
            .column_by_name(PART_ID_COLUMN)
            .unwrap()
            .as_primitive::<UInt32Type>();
        let pq_codes = batch
            .column_by_name(PQ_CODE_COLUMN)
            .unwrap()
            .as_fixed_size_list()
            .values()
            .as_primitive::<UInt8Type>();

        assert_eq!(row_ids.len(), num_rows);
        assert_eq!(part_ids.len(), num_rows);
        assert_eq!(pq_codes.len(), num_rows * 32);

        for i in 0..num_rows {
            assert_eq!(part_ids.value(i), idx as u32);
        }

        for v in pq_codes.values() {
            assert_eq!(*v, idx as u8);
        }
    }

    /// Partition ids come from the caller's buffers, so one past the shuffler's
    /// partition count is an input error in both buffer formats.
    #[rstest::rstest]
    #[tokio::test]
    async fn test_shuffler_rejects_out_of_range_partition_ids(#[values(false, true)] legacy: bool) {
        // Four rows with partition ids 0..4, shuffled into two partitions.
        let (dir_path, _temp_dir) = get_temp_dir().unwrap();
        let mut shuffler = IvfShuffler::try_new(2, Some(dir_path.clone()), legacy, None).unwrap();
        if legacy {
            let schema = make_schema(32);
            let codes = FixedSizeListArray::try_new_from_values(
                Arc::new(UInt8Array::from_iter_values(0..128)) as Arc<dyn Array>,
                32,
            )
            .unwrap();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(UInt64Array::from_iter_values(0..4)),
                    Arc::new(UInt32Array::from_iter_values(0..4)),
                    Arc::new(codes),
                ],
            )
            .unwrap();
            let stream =
                RecordBatchStreamAdapter::new(schema, stream::once(async move { Ok(batch) }));
            shuffler.write_unsorted_stream(stream).await.unwrap();
        } else {
            write_v2_unsorted_buffer(&dir_path, "unsorted.lance", 4, 4, 32).await;
            shuffler.set_unsorted_buffers(&["unsorted.lance"]);
        }
        let err = shuffler.write_partitioned_shuffles(2, 1).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(
            err.to_string()
                .contains("precomputed partition id 2 is out of range [0, 2)"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn test_shuffler_single_partition() {
        let (stream, mut shuffler) = make_stream_and_shuffler(false);

        shuffler.write_unsorted_stream(stream).await.unwrap();
        let partition_files = shuffler.write_partitioned_shuffles(100, 1).await.unwrap();

        assert_eq!(partition_files.len(), 1);

        let mut result_stream =
            IvfShuffler::load_partitioned_shuffles(&shuffler.output_dir, partition_files)
                .await
                .unwrap();

        let mut num_batches = 0;
        let mut stream = result_stream.pop().unwrap();

        while let Some(item) = stream.next().await {
            check_batch(item.unwrap(), num_batches, SHUFFLE_BATCH_SIZE);
            num_batches += 1;
        }

        assert_eq!(num_batches, 100);
    }

    #[tokio::test]
    async fn test_shuffler_single_partition_with_empty_batch() {
        let (stream, mut shuffler) = make_stream_and_shuffler(true);

        shuffler.write_unsorted_stream(stream).await.unwrap();
        let partition_files = shuffler.write_partitioned_shuffles(101, 1).await.unwrap();

        assert_eq!(partition_files.len(), 1);

        let mut result_stream =
            IvfShuffler::load_partitioned_shuffles(&shuffler.output_dir, partition_files)
                .await
                .unwrap();

        let mut num_batches = 0;
        let mut stream = result_stream.pop().unwrap();

        while let Some(item) = stream.next().await {
            check_batch(item.unwrap(), num_batches, SHUFFLE_BATCH_SIZE);
            num_batches += 1;
        }

        assert_eq!(num_batches, 100);
    }

    #[tokio::test]
    async fn test_shuffler_multiple_partition() {
        let (stream, mut shuffler) = make_stream_and_shuffler(false);

        shuffler.write_unsorted_stream(stream).await.unwrap();
        let partition_files = shuffler.write_partitioned_shuffles(1, 100).await.unwrap();

        assert_eq!(partition_files.len(), 100);

        let mut result_stream =
            IvfShuffler::load_partitioned_shuffles(&shuffler.output_dir, partition_files)
                .await
                .unwrap();

        let mut num_batches = 0;
        result_stream.reverse();

        while let Some(mut stream) = result_stream.pop() {
            while let Some(item) = stream.next().await {
                check_batch(item.unwrap(), num_batches, SHUFFLE_BATCH_SIZE);
                num_batches += 1
            }
        }

        assert_eq!(num_batches, 100);
    }

    #[tokio::test]
    async fn test_shuffler_multi_buffer_single_partition() {
        let (stream, mut shuffler) = make_stream_and_shuffler(false);
        shuffler.write_unsorted_stream(stream).await.unwrap();

        // set the same buffer twice we should get double the data
        shuffler.set_unsorted_buffers(&[UNSORTED_BUFFER, UNSORTED_BUFFER]);

        let partition_files = shuffler.write_partitioned_shuffles(200, 1).await.unwrap();

        assert_eq!(partition_files.len(), 1);

        let mut result_stream =
            IvfShuffler::load_partitioned_shuffles(&shuffler.output_dir, partition_files)
                .await
                .unwrap();

        let mut num_batches = 0;
        result_stream.reverse();

        while let Some(mut stream) = result_stream.pop() {
            while let Some(item) = stream.next().await {
                check_batch(item.unwrap(), num_batches, 2048);
                num_batches += 1
            }
        }

        assert_eq!(num_batches, 100);
    }

    #[tokio::test]
    async fn test_shuffler_multi_buffer_multi_partition() {
        let (stream, mut shuffler) = make_stream_and_shuffler(false);
        shuffler.write_unsorted_stream(stream).await.unwrap();

        // set the same buffer twice we should get double the data
        shuffler.set_unsorted_buffers(&[UNSORTED_BUFFER, UNSORTED_BUFFER]);

        let partition_files = shuffler.write_partitioned_shuffles(1, 32).await.unwrap();
        assert_eq!(partition_files.len(), 200);

        let mut result_stream =
            IvfShuffler::load_partitioned_shuffles(&shuffler.output_dir, partition_files)
                .await
                .unwrap();

        let mut num_batches = 0;
        result_stream.reverse();

        while let Some(mut stream) = result_stream.pop() {
            while let Some(item) = stream.next().await {
                check_batch(item.unwrap(), num_batches % 100, SHUFFLE_BATCH_SIZE);
                num_batches += 1
            }
        }

        assert_eq!(num_batches, 200);
    }

    fn make_big_stream_and_shuffler(
        num_batches: u32,
        num_partitions: u32,
        pq_dim: u32,
    ) -> (impl RecordBatchStream, IvfShuffler) {
        let schema = make_schema(pq_dim);

        let schema2 = schema.clone();

        let stream = stream::iter(0..num_batches).map(move |idx| {
            let mut rng = rand::rng();
            let row_ids = Arc::new(UInt64Array::from_iter(
                (idx * 1024..(idx + 1) * 1024).map(u64::from),
            ));

            let part_id = Arc::new(UInt32Array::from_iter(
                (idx * 1024..(idx + 1) * 1024).map(|_| rng.next_u32() % num_partitions),
            ));

            let values = Arc::new(UInt8Array::from_iter((0..pq_dim * 1024).map(|_| idx as u8)));
            let pq_codes = Arc::new(
                FixedSizeListArray::try_new_from_values(values as Arc<dyn Array>, pq_dim as i32)
                    .unwrap(),
            );

            Ok(RecordBatch::try_new(schema2.clone(), vec![row_ids, part_id, pq_codes]).unwrap())
        });

        let stream = RecordBatchStreamAdapter::new(schema, stream);

        let shuffler = IvfShuffler::try_new(num_partitions, None, true, None).unwrap();

        (stream, shuffler)
    }

    // Change NUM_BATCHES = 1000 * 1024 and NUM_PARTITIONS to 35000 to test 1B shuffle
    const NUM_BATCHES: u32 = 100;
    const NUM_PARTITIONS: u32 = 1000;
    const PQ_DIM: u32 = 48;
    const BATCHES_PER_PARTITION: u32 = 10200;
    const NUM_CONCURRENT_JOBS: u32 = 16;

    #[test_log::test(tokio::test(flavor = "multi_thread"))]
    async fn test_big_shuffle() {
        let (stream, mut shuffler) =
            make_big_stream_and_shuffler(NUM_BATCHES, NUM_PARTITIONS, PQ_DIM);

        shuffler.write_unsorted_stream(stream).await.unwrap();
        let partition_files = shuffler
            .write_partitioned_shuffles(
                BATCHES_PER_PARTITION as usize,
                NUM_CONCURRENT_JOBS as usize,
            )
            .await
            .unwrap();

        let expected_num_part_files = NUM_BATCHES.div_ceil(BATCHES_PER_PARTITION);

        assert_eq!(partition_files.len(), expected_num_part_files as usize);

        let mut result_stream =
            IvfShuffler::load_partitioned_shuffles(&shuffler.output_dir, partition_files)
                .await
                .unwrap();

        let mut num_batches = 0;
        result_stream.reverse();

        while let Some(mut stream) = result_stream.pop() {
            while (stream.next().await).is_some() {
                num_batches += 1
            }
        }

        assert_eq!(num_batches, NUM_PARTITIONS * expected_num_part_files);
    }

    // Auto-created shuffler temp dir must be removed once the shuffler and
    // its returned streams are dropped.
    #[tokio::test]
    async fn test_shuffler_cleans_up_auto_temp_dir() {
        let (stream, mut shuffler) = make_stream_and_shuffler(false);

        // Snapshot the path without cloning the `Arc` — a clone here would
        // block cleanup on drop.
        let temp_dir_path = shuffler
            .owned_temp_dir
            .as_ref()
            .expect("shuffler built with output_dir = None should own a TempDir guard")
            .path()
            .to_path_buf();

        assert!(
            temp_dir_path.is_dir(),
            "auto-created shuffler temp dir should exist while shuffler is alive: {:?}",
            temp_dir_path,
        );

        shuffler.write_unsorted_stream(stream).await.unwrap();
        let partition_files = shuffler.write_partitioned_shuffles(100, 1).await.unwrap();
        assert_eq!(partition_files.len(), 1);

        assert!(
            temp_dir_path.join("unsorted.lance").is_file(),
            "shuffler should have written unsorted.lance into its working dir: {:?}",
            temp_dir_path,
        );
        assert!(
            temp_dir_path.join("sorted_0.lance").is_file(),
            "shuffler should have written sorted_0.lance into its working dir: {:?}",
            temp_dir_path,
        );

        let mut result_streams =
            IvfShuffler::load_partitioned_shuffles(&shuffler.output_dir, partition_files)
                .await
                .unwrap();

        while let Some(mut s) = result_streams.pop() {
            while let Some(item) = s.next().await {
                let _ = item.unwrap();
            }
        }
        drop(result_streams);
        // Dropping the shuffler releases the last `Arc<TempDir>`, which
        // removes the on-disk directory.
        drop(shuffler);

        assert!(
            !temp_dir_path.exists(),
            "auto-created shuffler temp dir should be removed once the IvfShuffler and \
             its returned streams are dropped, but it still exists: {:?}",
            temp_dir_path,
        );
    }

    /// Write a v2 unsorted buffer holding `num_rows` rows, the shape
    /// `shuffle_vectors` receives from a caller that transformed the vectors itself.
    async fn write_v2_unsorted_buffer(
        dir_path: &Path,
        filename: &str,
        num_rows: usize,
        num_partitions: u32,
        pq_dim: u32,
    ) {
        let schema = make_schema(pq_dim);
        let writer = Storage::local()
            .create(&dir_path.clone().join(filename))
            .await
            .unwrap();
        let mut file_writer = versions::create_writer(
            ConcreteFileVersion::V2_0,
            writer,
            Schema::try_from(schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();

        let row_ids = Arc::new(UInt64Array::from_iter_values(0..num_rows as u64));
        let part_ids = Arc::new(UInt32Array::from_iter_values(
            (0..num_rows).map(|i| (i % num_partitions as usize) as u32),
        ));
        let values = Arc::new(UInt8Array::from_iter_values(
            (0..num_rows * pq_dim as usize).map(|i| i as u8),
        ));
        let pq_codes = Arc::new(
            FixedSizeListArray::try_new_from_values(values as Arc<dyn Array>, pq_dim as i32)
                .unwrap(),
        );
        let batch = RecordBatch::try_new(schema, vec![row_ids, part_ids, pq_codes]).unwrap();

        file_writer.write_batch(&batch).await.unwrap();
        file_writer.finish().await.unwrap();
    }

    /// `total_batches` used to divide the row count by `SHUFFLE_BATCH_SIZE`, so a
    /// v2 buffer whose length is not a multiple of it lost the trailing rows, and one
    /// shorter than a single batch produced no output at all while the caller went on
    /// to commit an index claiming to cover every fragment.
    #[rstest::rstest]
    #[case::partial_trailing_batch(SHUFFLE_BATCH_SIZE * 2 + 7)]
    #[case::shorter_than_one_batch(300)]
    #[case::exact_multiple(SHUFFLE_BATCH_SIZE * 2)]
    #[test_log::test(tokio::test(flavor = "multi_thread"))]
    async fn test_v2_shuffle_keeps_every_row(#[case] num_rows: usize) {
        const NUM_PARTITIONS: u32 = 4;
        const PQ_DIM: u32 = 32;
        const UNSORTED: &str = "unsorted_v2.lance";

        let (dir_path, _temp_dir) = get_temp_dir().unwrap();
        write_v2_unsorted_buffer(&dir_path, UNSORTED, num_rows, NUM_PARTITIONS, PQ_DIM).await;

        let mut shuffler =
            IvfShuffler::try_new(NUM_PARTITIONS, Some(dir_path.clone()), false, None).unwrap();
        shuffler.set_unsorted_buffers(&[UNSORTED]);

        let partition_files = shuffler
            .write_partitioned_shuffles(SHUFFLE_BATCH_SIZE * 10, 1)
            .await
            .unwrap();
        assert!(
            !partition_files.is_empty(),
            "{num_rows} rows produced no shuffle output"
        );

        let mut result_streams =
            IvfShuffler::load_partitioned_shuffles(&shuffler.output_dir, partition_files)
                .await
                .unwrap();

        let mut shuffled_rows = 0;
        result_streams.reverse();
        while let Some(mut stream) = result_streams.pop() {
            while let Some(batch) = stream.next().await {
                shuffled_rows += batch.unwrap().num_rows();
            }
        }

        assert_eq!(
            shuffled_rows, num_rows,
            "shuffle dropped rows from the trailing batch"
        );
    }

    fn assert_send<T: Send>(v: T) -> T {
        v
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_load_partitioned_shuffles_empty() {
        let (dir_path, _temp_dir) = get_temp_dir().unwrap();
        let streams = assert_send(IvfShuffler::load_partitioned_shuffles(&dir_path, vec![]))
            .await
            .unwrap();
        assert!(streams.is_empty());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_load_partitioned_shuffles_order_and_concurrent_poll() {
        const NUM_PARTITIONS: u32 = 4;
        const PQ_DIM: u32 = 16;
        const NUM_FILES: usize = 12; // > DEFAULT_LOCAL_IO_PARALLELISM (8)
        const UNSORTED: &str = "unsorted_order.lance";

        let (dir_path, _temp_dir) = get_temp_dir().unwrap();
        write_v2_unsorted_buffer(
            &dir_path,
            UNSORTED,
            SHUFFLE_BATCH_SIZE * NUM_FILES,
            NUM_PARTITIONS,
            PQ_DIM,
        )
        .await;

        let mut shuffler =
            IvfShuffler::try_new(NUM_PARTITIONS, Some(dir_path.clone()), false, None).unwrap();
        shuffler.set_unsorted_buffers(&[UNSORTED]);

        let partition_files = shuffler.write_partitioned_shuffles(1, 2).await.unwrap();
        assert_eq!(partition_files.len(), NUM_FILES);

        // Single-file check.
        let single_file = vec![partition_files[0].clone()];
        let mut single_streams = assert_send(IvfShuffler::load_partitioned_shuffles(
            &shuffler.output_dir,
            single_file,
        ))
        .await
        .unwrap();
        assert_eq!(single_streams.len(), 1);
        let mut single_row_ids = Vec::new();
        while let Some(batch) = single_streams[0].next().await {
            let batch = batch.unwrap();
            let ids = batch
                .column_by_name(ROW_ID)
                .unwrap()
                .as_primitive::<UInt64Type>();
            single_row_ids.extend_from_slice(ids.values());
        }
        assert!(!single_row_ids.is_empty());

        // Reverse input order so order mismatches cannot hide behind sorted names.
        let mut reversed_files = partition_files.clone();
        reversed_files.reverse();

        // Collect expected row ids per file sequentially.
        let mut expected_row_ids = Vec::with_capacity(NUM_FILES);
        for file in &reversed_files {
            let mut streams =
                IvfShuffler::load_partitioned_shuffles(&shuffler.output_dir, vec![file.clone()])
                    .await
                    .unwrap();
            let mut ids = Vec::new();
            while let Some(batch) = streams[0].next().await {
                let batch = batch.unwrap();
                let col = batch
                    .column_by_name(ROW_ID)
                    .unwrap()
                    .as_primitive::<UInt64Type>();
                ids.extend_from_slice(col.values());
            }
            expected_row_ids.push(ids);
        }

        // Open all files concurrently with per-file ScanSchedulers and poll interleaved.
        let mut streams = assert_send(IvfShuffler::load_partitioned_shuffles(
            &shuffler.output_dir,
            reversed_files,
        ))
        .await
        .unwrap();
        assert_eq!(streams.len(), NUM_FILES);

        let mut actual_row_ids = vec![Vec::new(); NUM_FILES];
        let mut active = NUM_FILES;
        let mut done = [false; NUM_FILES];
        while active > 0 {
            for (i, stream) in streams.iter_mut().enumerate() {
                if done[i] {
                    continue;
                }
                match stream.next().await {
                    Some(Ok(batch)) => {
                        let col = batch
                            .column_by_name(ROW_ID)
                            .unwrap()
                            .as_primitive::<UInt64Type>();
                        actual_row_ids[i].extend_from_slice(col.values());
                    }
                    Some(Err(e)) => panic!("unexpected error reading stream {i}: {e}"),
                    None => {
                        done[i] = true;
                        active -= 1;
                    }
                }
            }
        }

        assert_eq!(actual_row_ids, expected_row_ids);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_load_partitioned_shuffles_missing_file_error() {
        const NUM_PARTITIONS: u32 = 2;
        const PQ_DIM: u32 = 8;
        const UNSORTED: &str = "unsorted_err.lance";

        let (dir_path, _temp_dir) = get_temp_dir().unwrap();
        write_v2_unsorted_buffer(
            &dir_path,
            UNSORTED,
            SHUFFLE_BATCH_SIZE * 2,
            NUM_PARTITIONS,
            PQ_DIM,
        )
        .await;

        let mut shuffler =
            IvfShuffler::try_new(NUM_PARTITIONS, Some(dir_path.clone()), false, None).unwrap();
        shuffler.set_unsorted_buffers(&[UNSORTED]);

        let mut files = shuffler.write_partitioned_shuffles(1, 1).await.unwrap();
        files.push("does_not_exist.lance".to_string());

        let result = IvfShuffler::load_partitioned_shuffles(&shuffler.output_dir, files).await;
        assert!(result.is_err());
    }

    async fn write_sparse_shuffle_file(
        dir_path: &Path,
        filename: &str,
        partition_ids: &[u32],
        rows_per_partition: usize,
        pq_dim: u32,
        row_id_base: u64,
    ) {
        let row_schema = make_schema(pq_dim);
        let item_field = Arc::new(Field::new(
            "item",
            DataType::Struct(row_schema.fields().clone()),
            true,
        ));
        let sorted_file_schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "partitions",
            DataType::List(item_field.clone()),
            true,
        )]));

        let writer = Storage::local()
            .create(&dir_path.clone().join(filename))
            .await
            .unwrap();
        let mut file_writer = versions::create_writer(
            ConcreteFileVersion::V2_0,
            writer,
            Schema::try_from(sorted_file_schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();

        for (p_idx, &part_id) in partition_ids.iter().enumerate() {
            let start = row_id_base + (p_idx * rows_per_partition) as u64;
            let row_ids = Arc::new(UInt64Array::from_iter_values(
                start..start + rows_per_partition as u64,
            ));
            let part_ids = Arc::new(UInt32Array::from_iter_values(std::iter::repeat_n(
                part_id,
                rows_per_partition,
            )));
            let values = Arc::new(UInt8Array::from_iter_values(
                (0..rows_per_partition * pq_dim as usize).map(|i| (i + p_idx) as u8),
            ));
            let pq_codes = Arc::new(
                FixedSizeListArray::try_new_from_values(values as Arc<dyn Array>, pq_dim as i32)
                    .unwrap(),
            );
            let struct_array = StructArray::from(
                RecordBatch::try_new(row_schema.clone(), vec![row_ids, part_ids, pq_codes])
                    .unwrap(),
            );
            let offsets = OffsetBuffer::new(vec![0i32, rows_per_partition as i32].into());
            let list_array =
                ListArray::new(item_field.clone(), offsets, Arc::new(struct_array), None);
            let batch =
                RecordBatch::try_new(sorted_file_schema.clone(), vec![Arc::new(list_array)])
                    .unwrap();
            file_writer.write_batch(&batch).await.unwrap();
        }

        file_writer.finish().await.unwrap();
    }

    // Regression test for sparse partition merges under the standard scheduler:
    // empty partitions are omitted so later-partition streams hold completed
    // readahead reads at low local row priorities while the merger advances only
    // the earliest-partition stream. Sharing one ScanScheduler byte budget can
    // deadlock once those unconsumed reads fill the budget.
    #[tokio::test(flavor = "multi_thread")]
    async fn test_load_partitioned_shuffles_sparse_partitions_no_deadlock() {
        const PQ_DIM: u32 = 32;
        const ROWS_PER_PARTITION: usize = 128; // ~5 KiB/partition before encoding
        const PARTITIONS_PER_FILE: u32 = 48; // > batch_readahead (32)
        const IO_BUFFER_BYTES: u64 = 64 * 1024; // small enough to exhaust with readahead

        let (dir_path, _temp_dir) = get_temp_dir().unwrap();
        let file_specs: [(String, u32); 4] = [
            ("sparse_0.lance".to_string(), 0),
            ("sparse_1.lance".to_string(), 100),
            ("sparse_2.lance".to_string(), 200),
            ("sparse_3.lance".to_string(), 300),
        ];

        for (file_idx, (filename, base_part_id)) in file_specs.iter().enumerate() {
            let part_ids: Vec<u32> = (*base_part_id..*base_part_id + PARTITIONS_PER_FILE).collect();
            write_sparse_shuffle_file(
                &dir_path,
                filename,
                &part_ids,
                ROWS_PER_PARTITION,
                PQ_DIM,
                (file_idx as u64) * 100_000,
            )
            .await;
        }

        let files: Vec<String> = file_specs.iter().map(|(f, _)| f.clone()).collect();
        let storage = Arc::new(Storage::local());
        let scheduler_config = SchedulerConfig {
            io_buffer_size_bytes: IO_BUFFER_BYTES,
            use_lite_scheduler: Some(false),
        };

        let merge_future = async {
            let mut streams = IvfShuffler::load_partitioned_shuffles_with_store(
                &dir_path,
                files,
                storage,
                scheduler_config,
            )
            .await
            .unwrap();

            // Prime every stream by peeking its first non-empty partition,
            // which starts readahead on all streams before draining stream 0.
            let mut heads: Vec<Option<(u32, RecordBatch)>> = Vec::with_capacity(streams.len());
            for stream in &mut streams {
                let head = stream.next().await.transpose().unwrap().map(|batch| {
                    let part_id = batch
                        .column_by_name(PART_ID_COLUMN)
                        .unwrap()
                        .as_primitive::<UInt32Type>()
                        .value(0);
                    (part_id, batch)
                });
                heads.push(head);
            }

            let mut last_part_id = None;
            let mut total_batches = 0usize;
            let mut total_rows = 0usize;

            // Merge strictly in global partition ID order.
            loop {
                let next_idx = heads
                    .iter()
                    .enumerate()
                    .filter_map(|(i, h)| h.as_ref().map(|(pid, _)| (i, *pid)))
                    .min_by_key(|(_, pid)| *pid)
                    .map(|(i, _)| i);

                let Some(idx) = next_idx else {
                    break;
                };

                let (part_id, batch) = heads[idx].take().unwrap();
                if let Some(prev) = last_part_id {
                    assert!(
                        part_id >= prev,
                        "merged partitions out of order: {part_id} < {prev}"
                    );
                }
                last_part_id = Some(part_id);
                total_batches += 1;
                total_rows += batch.num_rows();

                heads[idx] = streams[idx].next().await.transpose().unwrap().map(|b| {
                    let pid = b
                        .column_by_name(PART_ID_COLUMN)
                        .unwrap()
                        .as_primitive::<UInt32Type>()
                        .value(0);
                    (pid, b)
                });
            }

            (total_batches, total_rows)
        };

        let (total_batches, total_rows) =
            tokio::time::timeout(std::time::Duration::from_secs(10), merge_future)
                .await
                .expect("sparse partition merge timed out (possible scheduler deadlock)");

        let expected_batches = file_specs.len() * PARTITIONS_PER_FILE as usize;
        assert_eq!(total_batches, expected_batches);
        assert_eq!(total_rows, expected_batches * ROWS_PER_PARTITION);
    }

    fn partition_row_id(fragment: u32, offset: u32) -> u64 {
        ((fragment as u64) << 32) | u64::from(offset)
    }

    fn partition_batch(row_ids: Vec<u64>, partitions: Vec<u32>) -> RecordBatch {
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("row_id", DataType::UInt64, false),
            arrow_schema::Field::new("partition", DataType::UInt32, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from(row_ids)),
                Arc::new(UInt32Array::from(partitions)),
            ],
        )
        .unwrap()
    }

    #[test]
    fn test_partition_map_insert_and_get() {
        let mut map = PartitionMap::new();
        assert!(map.is_empty());

        map.insert(partition_row_id(0, 0), 1);
        map.insert(partition_row_id(0, 2), 3);
        map.insert(partition_row_id(2, 1), 5);

        assert!(!map.is_empty());
        assert_eq!(map.get(partition_row_id(0, 0)), Some(1));
        assert_eq!(map.get(partition_row_id(0, 1)), None);
        assert_eq!(map.get(partition_row_id(0, 2)), Some(3));
        assert_eq!(map.get(partition_row_id(1, 0)), None);
        assert_eq!(map.get(partition_row_id(2, 1)), Some(5));
        assert_eq!(map.get(partition_row_id(3, 0)), None);
    }

    /// `PartitionMap` must answer exactly what the `HashMap` lookup it replaced
    /// answered, in both layouts.
    #[rstest::rstest]
    #[case::dense(vec![0, 1, 3, 7])]
    #[case::sparse(vec![0, 3, 7, 1_000_000])]
    fn test_partition_map_matches_hashmap(#[case] offsets: Vec<u32>) {
        let mut dense = PartitionMap::new();
        let mut sparse = HashMap::new();
        for fragment in 0..4 {
            for &offset in &offsets {
                let row_id = partition_row_id(fragment, offset);
                let partition = offset % 16;
                dense.insert(row_id, partition);
                sparse.insert(row_id, partition);
            }
        }

        let mut probes: Vec<u32> = offsets
            .iter()
            .flat_map(|offset| [offset.saturating_sub(1), *offset, offset + 1])
            .collect();
        probes.sort_unstable();
        probes.dedup();

        for fragment in 0..5 {
            for &offset in &probes {
                let row_id = partition_row_id(fragment, offset);
                assert_eq!(
                    dense.get(row_id),
                    sparse.get(&row_id).copied(),
                    "mismatch at fragment={fragment} offset={offset}"
                );
            }
        }
    }

    #[test]
    fn test_partition_map_keeps_dense_for_compact_offsets() {
        let mut map = PartitionMap::new();
        for offset in 0..(MAX_DENSE_GAP as u32 * 2) {
            map.insert(partition_row_id(0, offset), offset % 7);
        }

        assert!(matches!(map.fragments[0], FragmentRows::Dense(_)));
        assert_eq!(map.get(partition_row_id(0, 5)), Some(5));
    }

    #[test]
    fn test_partition_map_switches_to_sparse_for_wide_offsets() {
        let mut map = PartitionMap::new();
        // A single logical row id, not a billion rows: allocating the span would
        // ask for ~4 GiB.
        map.insert(1_000_000_000, 0);

        let FragmentRows::Sparse(entries) = &map.fragments[0] else {
            panic!("a lone high offset must not allocate its span");
        };
        assert_eq!(entries.len(), 1);
        assert_eq!(map.get(1_000_000_000), Some(0));
        assert_eq!(map.get(999_999_999), None);
    }

    // The fragment half of the id is a span too: a stray id must not make the
    // map allocate one slot per fragment id of its value.
    #[test]
    fn test_partition_map_keys_high_fragment_ids_off_the_direct_index() {
        let mut map = PartitionMap::new();
        map.insert(u64::MAX, 3);

        assert!(map.fragments.is_empty(), "the direct index must stay empty");
        assert_eq!(map.overflow.len(), 1);
        assert_eq!(map.get(u64::MAX), Some(3));
        // Same fragment, one offset lower.
        assert_eq!(map.get(u64::MAX - 1), None);
    }

    #[test]
    fn test_partition_map_switching_to_sparse_keeps_dense_entries() {
        let mut map = PartitionMap::new();
        map.insert(partition_row_id(0, 0), 1);
        map.insert(partition_row_id(0, 2), 3);
        map.insert(partition_row_id(0, 1 << 30), 5);

        assert!(matches!(map.fragments[0], FragmentRows::Sparse(_)));
        assert_eq!(map.get(partition_row_id(0, 0)), Some(1));
        assert_eq!(map.get(partition_row_id(0, 1)), None);
        assert_eq!(map.get(partition_row_id(0, 2)), Some(3));
        assert_eq!(map.get(partition_row_id(0, 1 << 30)), Some(5));
    }

    // A low starting offset followed by regularly spaced sparse ones used to stay
    // dense: the limit grew with the allocated span, so each accepted gap raised
    // the next one and these seven assignments asked for ~1.2 GiB.
    #[test]
    fn test_partition_map_switches_to_sparse_for_sparse_ids() {
        let offsets = [1023, 9215, 74751, 599039, 4793343, 38347775, 306783231];
        let mut map = PartitionMap::new();
        for (partition, offset) in offsets.iter().enumerate() {
            map.insert(partition_row_id(0, *offset), partition as u32);
        }

        let FragmentRows::Sparse(entries) = &map.fragments[0] else {
            panic!("regularly spaced row ids must not allocate their span");
        };
        assert_eq!(entries.len(), offsets.len());
        for (partition, offset) in offsets.iter().enumerate() {
            assert_eq!(
                map.get(partition_row_id(0, *offset)),
                Some(partition as u32)
            );
        }
        assert_eq!(map.get(partition_row_id(0, 1024)), None);
    }

    #[test]
    fn test_partition_map_switches_to_sparse_for_uniformly_spaced_ids() {
        let mut map = PartitionMap::new();
        for offset in 0..1_000u32 {
            map.insert(partition_row_id(0, offset * 1_000), offset);
        }

        assert!(matches!(map.fragments[0], FragmentRows::Sparse(_)));
        assert_eq!(map.get(partition_row_id(0, 0)), Some(0));
        assert_eq!(map.get(partition_row_id(0, 999_000)), Some(999));
        assert_eq!(map.get(partition_row_id(0, 1)), None);
    }

    // Re-inserting an offset must not let duplicates raise the span the dense
    // layout is allowed to keep.
    #[test]
    fn test_partition_map_span_limit_counts_assigned_offsets() {
        let mut map = PartitionMap::new();
        for _ in 0..100 {
            for offset in 0..10u32 {
                map.insert(partition_row_id(0, offset), 1);
            }
        }

        // 10 assigned offsets allow a span of 10 * 2 + 1024, not 1000 * 2 + 1024.
        map.insert(partition_row_id(0, 2_000), 2);

        assert!(matches!(map.fragments[0], FragmentRows::Sparse(_)));
        assert_eq!(map.get(partition_row_id(0, 9)), Some(1));
        assert_eq!(map.get(partition_row_id(0, 2_000)), Some(2));
    }

    #[test]
    fn test_partition_map_extend_from_batch() {
        let mut map = PartitionMap::new();
        map.extend_from_batch(&partition_batch(
            vec![partition_row_id(0, 1), partition_row_id(1, 0)],
            vec![2, 4],
        ))
        .unwrap();

        assert_eq!(map.get(partition_row_id(0, 1)), Some(2));
        assert_eq!(map.get(partition_row_id(0, 0)), None);
        assert_eq!(map.get(partition_row_id(1, 0)), Some(4));
    }

    #[test]
    fn test_partition_map_rejects_wrong_row_id_type() {
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("row_id", DataType::Int64, false),
            arrow_schema::Field::new("partition", DataType::UInt32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(arrow_array::Int64Array::from(vec![1i64])),
                Arc::new(UInt32Array::from(vec![0u32])),
            ],
        )
        .unwrap();

        let err = PartitionMap::new().extend_from_batch(&batch).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        let msg = err.to_string();
        assert!(
            msg.contains("row_id") && msg.contains("Int64"),
            "got: {msg}"
        );
    }

    #[test]
    fn test_partition_map_rejects_wrong_partition_type() {
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("row_id", DataType::UInt64, false),
            arrow_schema::Field::new("partition", DataType::Float32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from(vec![1u64])),
                Arc::new(arrow_array::Float32Array::from(vec![0.0f32])),
            ],
        )
        .unwrap();

        let err = PartitionMap::new().extend_from_batch(&batch).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        let msg = err.to_string();
        assert!(
            msg.contains("partition") && msg.contains("Float32"),
            "got: {msg}"
        );
    }

    #[test]
    fn test_partition_map_rejects_reserved_partition() {
        let err = PartitionMap::new()
            .extend_from_batch(&partition_batch(
                vec![partition_row_id(0, 4)],
                vec![u32::MAX],
            ))
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        let msg = err.to_string();
        assert!(
            msg.contains(&u32::MAX.to_string()) && msg.contains("reserved"),
            "the error must name the reserved value: {msg}"
        );
    }

    #[test]
    fn test_partition_map_rejects_nulls() {
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("row_id", DataType::UInt64, true),
            arrow_schema::Field::new("partition", DataType::UInt32, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from(vec![Some(1u64), None])),
                Arc::new(UInt32Array::from(vec![Some(0u32), Some(1u32)])),
            ],
        )
        .unwrap();

        let err = PartitionMap::new().extend_from_batch(&batch).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        assert!(err.to_string().contains("'row_id' has 1"), "got: {err}");
    }

    #[tokio::test]
    async fn test_partition_map_from_stream_merges_and_overwrites() {
        let first = partition_batch(
            vec![partition_row_id(0, 0), partition_row_id(0, 2)],
            vec![1, 2],
        );
        let second = partition_batch(
            vec![partition_row_id(0, 0), partition_row_id(1, 1)],
            vec![3, 4],
        );
        let schema = first.schema();
        let stream =
            RecordBatchStreamAdapter::new(schema, stream::iter(vec![Ok(first), Ok(second)]));

        let map = PartitionMap::from_stream(stream).await.unwrap();
        // A later batch overwrites an earlier partition for the same row id.
        assert_eq!(map.get(partition_row_id(0, 0)), Some(3));
        assert_eq!(map.get(partition_row_id(0, 2)), Some(2));
        assert_eq!(map.get(partition_row_id(1, 1)), Some(4));
        assert_eq!(map.get(partition_row_id(2, 0)), None);
    }
}
