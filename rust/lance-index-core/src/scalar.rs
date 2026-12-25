// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Abstract scalar index traits and types for Lance index plugins

use crate::remapping::{RowAddrTranslator, materialize_remap};
use crate::resources::IndexBuildResources;
use arrow_array::{ArrayRef, BooleanArray, RecordBatch, UInt32Array, UInt64Array};
use arrow_schema::{DataType, Field, Schema, SchemaRef, SortOptions};
use bytes::Bytes;
use datafusion_common::scalar::ScalarValue;
use datafusion_execution::SendableRecordBatchStream;
use datafusion_expr::Expr;
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use lance_core::cache::WeakLanceCache;
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_derive::async_trait;
use lance_io::stream::{RecordBatchStream, RecordBatchStreamAdapter};
use lance_select::{NullableRowAddrSet, RowAddrTreeMap, RowSetOps};
use roaring::{RoaringBitmap, RoaringTreemap};
use serde::Serialize;
use std::collections::HashMap;
use std::fmt::Debug;
use std::pin::Pin;
use std::sync::LazyLock;
use std::{any::Any, sync::Arc};

use crate::metrics::MetricsCollector;
use crate::{Index, IndexParams, IndexType};

/// Metadata about a single file within an index segment.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct IndexFile {
    /// Path relative to the index directory (e.g., "index.idx", "auxiliary.idx")
    pub path: String,
    /// Size of the file in bytes
    pub size_bytes: u64,
}

pub const LANCE_SCALAR_INDEX: &str = "__lance_scalar_index";

/// Builtin index types supported by the Lance library
///
/// This is primarily for convenience to avoid a bunch of string
/// constants and provide some auto-complete.  This type should not
/// be used in the manifest as plugins cannot add new entries.
#[derive(Debug, Clone, PartialEq, Eq, DeepSizeOf)]
pub enum BuiltinIndexType {
    BTree,
    Bitmap,
    LabelList,
    NGram,
    ZoneMap,
    BloomFilter,
    RTree,
    Inverted,
    Fm,
    MinHashLsh,
}

impl BuiltinIndexType {
    pub fn as_str(&self) -> &str {
        match self {
            Self::BTree => "btree",
            Self::Bitmap => "bitmap",
            Self::LabelList => "labellist",
            Self::NGram => "ngram",
            Self::ZoneMap => "zonemap",
            Self::Inverted => "inverted",
            Self::BloomFilter => "bloomfilter",
            Self::RTree => "rtree",
            Self::Fm => "fm",
            Self::MinHashLsh => "minhashlsh",
        }
    }
}

impl TryFrom<IndexType> for BuiltinIndexType {
    type Error = Error;

    fn try_from(value: IndexType) -> Result<Self> {
        match value {
            IndexType::BTree => Ok(Self::BTree),
            IndexType::Bitmap => Ok(Self::Bitmap),
            IndexType::LabelList => Ok(Self::LabelList),
            IndexType::NGram => Ok(Self::NGram),
            IndexType::ZoneMap => Ok(Self::ZoneMap),
            IndexType::Inverted => Ok(Self::Inverted),
            IndexType::BloomFilter => Ok(Self::BloomFilter),
            IndexType::RTree => Ok(Self::RTree),
            IndexType::Fm => Ok(Self::Fm),
            IndexType::MinHashLsh => Ok(Self::MinHashLsh),
            _ => Err(Error::index("Invalid index type".to_string())),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScalarIndexParams {
    /// The type of index to create
    ///
    /// Plugins may add additional index types.  Index type lookup is case-insensitive.
    pub index_type: String,
    /// The parameters to train the index
    ///
    /// This should be a JSON string.  The contents of the JSON string will be specific to the
    /// index type.  If not set, then default parameters will be used for the index type.
    pub params: Option<String>,
}

impl Default for ScalarIndexParams {
    fn default() -> Self {
        Self {
            index_type: BuiltinIndexType::BTree.as_str().to_string(),
            params: None,
        }
    }
}

impl ScalarIndexParams {
    /// Creates a new ScalarIndexParams from one of the builtin index types
    pub fn for_builtin(index_type: BuiltinIndexType) -> Self {
        Self {
            index_type: index_type.as_str().to_string(),
            params: None,
        }
    }

    /// Create a new ScalarIndexParams with the given index type
    pub fn new(index_type: String) -> Self {
        Self {
            index_type,
            params: None,
        }
    }

    /// Set the parameters for the index
    pub fn with_params<ParamsType: Serialize>(mut self, params: &ParamsType) -> Self {
        self.params = Some(serde_json::to_string(params).unwrap());
        self
    }
}

impl IndexParams for ScalarIndexParams {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn index_name(&self) -> &str {
        LANCE_SCALAR_INDEX
    }
}

/// Trait for storing an index (or parts of an index) into storage
#[async_trait]
pub trait IndexWriter: Send {
    /// Writes a record batch into the file, returning the 0-based index of the batch in the file
    ///
    /// E.g. if this is the third time this is called this method will return 2
    async fn write_record_batch(&mut self, batch: RecordBatch) -> Result<u64>;
    /// Write an already-accounted batch while retaining its parent owners
    /// through buffering, CPU work, and destination I/O. The default refuses
    /// this mode rather than dropping ownership before an ordinary write.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use arrow_array::RecordBatch;
    /// # use lance_core::Result;
    /// # use lance_index_core::scalar::IndexWriter;
    /// async fn write(writer: &mut dyn IndexWriter, owner: Arc<dyn Send + Sync>, batch: RecordBatch) -> Result<u64> {
    ///     writer.write_record_batch_with_resources(owner, batch).await
    /// }
    /// ```
    async fn write_record_batch_with_resources(
        &mut self,
        _input_owner: Arc<dyn Send + Sync>,
        _batch: RecordBatch,
    ) -> Result<u64> {
        Err(Error::not_supported(
            "index writer does not support resource-aware record batches",
        ))
    }

    /// Adds a global buffer and returns its index.
    async fn add_global_buffer(&mut self, _data: Bytes) -> Result<u32> {
        Err(Error::not_supported(
            "global buffers are not supported by this index writer",
        ))
    }
    /// Write an admitted global buffer, retaining its backing through destination I/O.
    /// Stores without resource-aware global buffers reject before writing.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use bytes::Bytes;
    /// # use lance_core::Result;
    /// # use lance_index_core::scalar::IndexWriter;
    /// async fn write(writer: &mut dyn IndexWriter, owner: Arc<dyn Send + Sync>, bytes: Bytes) -> Result<u32> {
    ///     writer.add_global_buffer_with_resources(owner, bytes).await
    /// }
    /// ```
    async fn add_global_buffer_with_resources(
        &mut self,
        _input_owner: Arc<dyn Send + Sync>,
        _data: Bytes,
    ) -> Result<u32> {
        Err(Error::not_supported(
            "index writer does not support resource-aware global buffers",
        ))
    }
    /// Finishes writing the file and closes the file
    async fn finish(&mut self) -> Result<IndexFile>;
    /// Finishes writing the file and closes the file with additional metadata
    async fn finish_with_metadata(
        &mut self,
        metadata: HashMap<String, String>,
    ) -> Result<IndexFile>;

    /// Append one global buffer from independently accounted byte chunks.
    /// Chunk boundaries do not change the stored bytes. Implementations must
    /// preserve each chunk's owners through its write and reject further use
    /// after failure or cancellation. The default declines streaming support.
    ///
    /// ```
    /// # use bytes::Bytes;
    /// # use futures::stream::BoxStream;
    /// # use lance_core::{Result, utils::tokio::MemoryOwned};
    /// # use lance_index_core::scalar::IndexWriter;
    /// # async fn example(writer: &mut dyn IndexWriter,
    /// # chunks: BoxStream<'static, Result<MemoryOwned<Bytes>>>) -> Result<()> {
    /// let index = writer.add_global_buffer_stream_with_resources(chunks).await?;
    /// # let _ = index;
    /// # Ok(())
    /// # }
    /// ```
    async fn add_global_buffer_stream_with_resources(
        &mut self,
        _chunks: futures::stream::BoxStream<
            'static,
            Result<lance_core::utils::tokio::MemoryOwned<Bytes>>,
        >,
    ) -> Result<u32> {
        Err(Error::not_supported(
            "index writer has no owned streaming global-buffer implementation",
        ))
    }
}

/// Prepared byte-range access to one binary value in an immutable index file.
#[async_trait]
pub trait IndexBinaryReader: std::fmt::Debug + Send + Sync {
    /// The exact payload length, available without reading the payload.
    fn len(&self) -> u64;

    /// Whether the value has no payload bytes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read value-relative ranges in input order, including overlaps/empties.
    /// Returned buffers may share I/O backing; visible lengths are not retained
    /// allocation bounds. Preparation metadata is reused between calls.
    async fn read_slices(&self, slices: &[std::ops::Range<u64>]) -> Result<Vec<Bytes>>;
}

/// Trait for reading an index (or parts of an index) from storage
#[async_trait]
pub trait IndexReader: Send + Sync {
    /// Bind an [`IoStatsRecorder`](lance_core::utils::io_stats::IoStatsRecorder)
    /// to a copy of this immutable reader so I/O performed through the returned
    /// handle is attributed to `stats` without affecting other callers sharing
    /// `self`.
    ///
    /// Implementations without a scoped scheduler may return `None` to fall back
    /// to the existing reader.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_core::utils::io_stats::IoStatsRecorder;
    /// # use lance_index_core::scalar::IndexReader;
    /// # fn bind(reader: &dyn IndexReader, stats: Arc<dyn IoStatsRecorder>) -> Option<Arc<dyn IndexReader>> {
    /// reader.with_io_stats(stats)
    /// # }
    /// ```
    fn with_io_stats(
        &self,
        _stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> Option<Arc<dyn IndexReader>> {
        None
    }

    /// Return this immutable file's optional, bounded metadata cache namespace.
    ///
    /// Auxiliary metadata can use this tier independently of index payload
    /// eviction. The weak handle must not retain a request's I/O scope. Readers
    /// without a separate metadata tier return `None`; callers keep their normal
    /// fallback. A disabled cache is still a supported tier, without retention.
    ///
    /// ```
    /// # use lance_index_core::scalar::IndexReader;
    /// # fn example(reader: &dyn IndexReader) {
    /// if let Some(file_metadata) = reader.metadata_cache() {
    ///     // Reuse the existing file namespace for immutable metadata loaders.
    ///     # drop(file_metadata);
    /// }
    /// # }
    /// ```
    fn metadata_cache(&self) -> Option<WeakLanceCache> {
        None
    }

    /// Admit decoder scratch, copies and output in this reader's payload pool.
    /// The caller must establish the bound before reading. An ordinary reader
    /// or a reader that cannot preserve the reservation returns `None`.
    #[doc(hidden)]
    fn with_decode_budget(&self, _bytes: u64) -> Result<Option<Arc<dyn IndexReader>>> {
        Ok(None)
    }

    /// Optionally prepare byte reads for one binary value without reading its payload.
    ///
    /// `row` is relative to the named column. `None` requests ordinary decoding;
    /// the default does not issue I/O. Handles retain the current I/O scope and
    /// must not be cached across requests with different statistics/priority.
    ///
    /// ```
    /// # use lance_index_core::scalar::IndexReader;
    /// # async fn example(reader: &dyn IndexReader) -> lance_core::Result<()> {
    /// if let Some(value) = reader.try_prepare_binary_value("positions", 0).await? {
    ///     let _tail = value.read_slices(&[value.len().saturating_sub(8)..value.len()]).await?;
    /// }
    /// # Ok(()) }
    /// ```
    async fn try_prepare_binary_value(
        &self,
        _column: &str,
        _row: u64,
    ) -> Result<Option<Arc<dyn IndexBinaryReader>>> {
        Ok(None)
    }

    /// Read the n-th record batch from the file
    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch>;
    /// Read several record batches, returning one batch per entry of
    /// `batch_numbers`, in the order requested.
    ///
    /// The default implementation issues one read per batch, costing a request
    /// per batch, with in-flight requests capped at
    /// [`get_num_compute_intensive_cpus`] rather than growing with the whole
    /// request. Readers whose batches sit on predictable row ranges override
    /// this to fold them into a single [`Self::read_ranges`] call, so that
    /// neighbouring batches share a request.
    async fn read_record_batches(
        &self,
        batch_numbers: &[u64],
        batch_size: u64,
    ) -> Result<Vec<RecordBatch>> {
        let futures: Vec<_> = batch_numbers
            .iter()
            .map(|n| self.read_record_batch(*n, batch_size))
            .collect();
        futures::stream::iter(futures)
            .buffered(get_num_compute_intensive_cpus())
            .try_collect()
            .await
    }
    /// Read several record batches with an optional column projection.
    ///
    /// Readers that support range-based column projection override this to skip
    /// reading unprojected columns (e.g. `values` on fully-matched BTree pages).
    async fn read_record_batches_projected(
        &self,
        batch_numbers: &[u64],
        batch_size: u64,
        _projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        self.read_record_batches(batch_numbers, batch_size).await
    }
    /// Reads a global buffer by index.
    async fn read_global_buffer(&self, _index: u32) -> Result<Bytes> {
        Err(Error::not_supported(
            "global buffers are not supported by this index reader",
        ))
    }
    /// Read the range of rows from the file.
    /// If projection is Some, only return the columns in the projection,
    /// nested columns like Some(&["x.y"]) are not supported.
    /// If projection is None, return all columns.
    async fn read_range(
        &self,
        range: std::ops::Range<usize>,
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch>;
    /// Estimates the bytes reading `ranges` (sorted and disjoint) of
    /// `projection` (as for [`Self::read_ranges`]) loads and decodes, for
    /// sizing a reservation of the read memory budget. The default returns 0
    /// for a reader that cannot estimate, so its reads reserve nothing.
    async fn estimate_read(
        &self,
        _ranges: &[std::ops::Range<usize>],
        _projection: Option<&[&str]>,
    ) -> Result<u64> {
        Ok(0)
    }
    /// Read multiple ranges and concatenate into a single batch.
    /// Default impl runs `read_range`s in parallel via `try_join_all`.
    async fn read_ranges(
        &self,
        ranges: &[std::ops::Range<usize>],
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        if ranges.is_empty() {
            return self.read_range(0..0, projection).await;
        }
        let futures = ranges
            .iter()
            .map(|r| self.read_range(r.clone(), projection));
        let batches = futures::future::try_join_all(futures).await?;
        let schema = batches[0].schema();
        Ok(arrow_select::concat::concat_batches(&schema, &batches)?)
    }
    /// Read a range of rows as a stream of record batches.
    ///
    /// This allows the caller to process rows incrementally without loading the
    /// entire range into memory at once.
    ///
    /// Every batch except the last holds exactly `batch_size` rows; the last one
    /// holds the remainder. `batch_readahead` bounds how many batches may be
    /// decoded ahead of the consumer.
    ///
    /// The default implementation falls back to [`Self::read_range`] and slices
    /// the result into `batch_size` chunks.
    async fn read_range_stream(
        &self,
        range: std::ops::Range<usize>,
        projection: Option<&[&str]>,
        batch_size: u64,
        _batch_readahead: u32,
    ) -> Result<Pin<Box<dyn RecordBatchStream>>> {
        let batch = self.read_range(range, projection).await?;
        let schema = batch.schema();
        let batch_size = (batch_size as usize).max(1);
        let chunks = (0..batch.num_rows())
            .step_by(batch_size)
            .map(move |start| Ok(batch.slice(start, batch_size.min(batch.num_rows() - start))))
            .collect::<Vec<_>>();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(chunks),
        )))
    }
    /// Stream every record batch of the file in order, sized like
    /// [`Self::read_record_batch`].
    ///
    /// The `n`-th item of the returned stream is identical to
    /// `read_record_batch(n, batch_size)`, so callers that need every batch
    /// (index updates, remaps, prewarming) get one sequential pass over the file
    /// instead of one random read per batch. `batch_readahead` bounds how many
    /// batches may be read ahead of the consumer.
    ///
    /// The default implementation issues one `read_record_batch` per batch,
    /// `batch_readahead` at a time.
    async fn read_record_batch_stream(
        self: Arc<Self>,
        batch_size: u64,
        batch_readahead: u32,
    ) -> Result<Pin<Box<dyn RecordBatchStream>>>
    where
        Self: 'static,
    {
        let num_batches = self.num_batches(batch_size).await;
        let schema: Arc<Schema> = Arc::new(self.schema().into());
        let reader = self.clone();
        let stream = futures::stream::iter(0..num_batches as u64)
            .map(move |n| {
                let reader = reader.clone();
                async move { reader.read_record_batch(n, batch_size).await }
            })
            .buffered(batch_readahead.max(1) as usize);
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
    /// A copy of this reader whose streams end a batch before its decoded rows
    /// exceed `bytes`, so batches can be shorter than requested. A single row
    /// above the limit is a batch of its own.
    ///
    /// Returns `None` if this reader cannot limit its batches by size.
    fn with_batch_size_bytes(&self, _bytes: u64) -> Option<Arc<dyn IndexReader>> {
        None
    }
    /// Whether the decoder behind this reader splits batches before their i32
    /// offsets overflow.
    ///
    /// Callers streaming rows of unbounded size (e.g. large posting lists) may
    /// request multi-row batches only when this returns `true`: a decoder that
    /// splits by row count alone can overflow its i32 offsets within a single
    /// batch. When it returns `false`, such callers should request one row per
    /// batch instead, which still reads the file in one sequential pass.
    fn guarantees_byte_splitting(&self) -> bool {
        false
    }
    /// Return the number of batches in the file
    async fn num_batches(&self, batch_size: u64) -> u32;
    /// Return the number of rows in the file
    fn num_rows(&self) -> usize;
    /// Return the metadata of the file
    fn schema(&self) -> &lance_core::datatypes::Schema;
    /// Best-effort on-disk byte size of the file when the reader already knows it
    /// without extra I/O, else `None`. Used to size prewarm chunks.
    fn file_size_bytes(&self) -> Option<u64> {
        None
    }
    /// Estimated in-memory byte footprint retained by keeping this reader alive.
    ///
    /// Used to weight cached remote readers in [`lance_core::cache::LanceCache`]
    /// so retained metadata and page-scheduler state stay bounded by the cache
    /// capacity. Returns `None` by default so legacy or custom readers without
    /// a complete retained-size estimate remain query scoped instead of being
    /// admitted with an understated weight.
    fn retained_size_bytes(&self) -> Option<usize> {
        None
    }
}

/// Trait abstracting I/O away from index logic
///
/// Scalar indices are currently serialized as indexable arrow record batches stored in
/// named "files".  The index store is responsible for serializing and deserializing
/// these batches into file data (e.g. as .lance files or .parquet files, etc.)
#[async_trait]
pub trait IndexStore: std::fmt::Debug + Send + Sync + DeepSizeOf {
    fn as_any(&self) -> &dyn Any;
    fn clone_arc(&self) -> Arc<dyn IndexStore>;

    /// Return whether this store has the same live storage binding as `other`.
    ///
    /// `true` means cached indices holding [`IndexReader`]s created through `other` are safe to
    /// reuse through this store. `false` means they must be reopened through
    /// [`IndexStore::open_index_file`]. Implementations should return `true` only when readers,
    /// credentials, and connection handles are interchangeable between both stores. The
    /// conservative default prevents custom stores from accidentally reusing a store-bound
    /// index.
    ///
    /// ```
    /// use lance_index_core::scalar::IndexStore;
    ///
    /// fn can_reuse_cached_index(
    ///     current_store: &dyn IndexStore,
    ///     cached_store: &dyn IndexStore,
    /// ) -> bool {
    ///     current_store.is_same_storage_binding(cached_store)
    /// }
    /// ```
    fn is_same_storage_binding(&self, _other: &dyn IndexStore) -> bool {
        false
    }

    /// Whether keeping an index reader alive can pin a local file descriptor.
    /// Stores that open persistent local file handles should opt in so wide
    /// merges can release their readers between reads.
    fn readers_may_pin_local_files(&self) -> bool {
        false
    }

    /// Whether [`IndexReader`]s opened through this store may be cached in
    /// `cache` for reuse across queries by stores with the same storage binding.
    ///
    /// Defaults to `false` so custom or request-scoped stores (which may tie
    /// credentials, leases, or lifetimes to a single request) are never
    /// retained in a shared cache unless the store explicitly opts in.
    /// Implementations that opt in should return `false` for local stores that
    /// may pin OS file descriptors, stores scoped by [`Self::with_io_buffer_size`]
    /// or non-default [`Self::with_io_priority`], and caches that share backing
    /// storage with a cache strongly retained by the store.
    fn can_cache_readers_in(&self, _cache: &lance_core::cache::WeakLanceCache) -> bool {
        false
    }

    /// Suggested I/O parallelism for the store
    fn io_parallelism(&self) -> usize;

    /// Create a new file and return a writer to store data in the file
    async fn new_index_file(&self, name: &str, schema: Arc<Schema>)
    -> Result<Box<dyn IndexWriter>>;

    /// Create an output file using the operation's encoding, scratch, and I/O
    /// allowances. Unsupported stores decline before creating output.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use arrow_schema::Schema;
    /// # use lance_core::Result;
    /// # use lance_index_core::{scalar::IndexStore, resources::IndexBuildResources};
    /// async fn create(store: &dyn IndexStore, schema: Arc<Schema>, resources: Arc<IndexBuildResources>) -> Result<()> {
    ///     let writer = store.new_index_file_with_resources("pages.lance", schema, resources).await?;
    ///     drop(writer);
    ///     Ok(())
    /// }
    /// ```
    async fn new_index_file_with_resources(
        &self,
        _name: &str,
        _schema: Arc<Schema>,
        _resources: Arc<IndexBuildResources>,
    ) -> Result<Box<dyn IndexWriter>> {
        Err(Error::not_supported(
            "index store does not support resource-aware output files",
        ))
    }

    /// Open an existing file for retrieval
    async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>>;

    /// Open an existing file for retrieval, attributing both file-open metadata
    /// reads and subsequent reads on the returned reader to `stats`.
    ///
    /// The default implementation opens via [`Self::open_index_file`] and binds
    /// `stats` onto the returned reader when supported.
    async fn open_index_file_with_io_stats(
        &self,
        name: &str,
        stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> Result<Arc<dyn IndexReader>> {
        let reader = self.open_index_file(name).await?;
        Ok(reader.with_io_stats(stats).unwrap_or(reader))
    }

    /// Open an existing file while attributing any cold file-open metadata I/O
    /// to `open_stats`, returning an **unbound** reader safe to share/cache
    /// across unrelated future callers.
    ///
    /// Callers that also want their own subsequent reads attributed should bind
    /// their recorder via [`IndexReader::with_io_stats`] on the returned handle.
    async fn open_index_file_recording_open(
        &self,
        name: &str,
        _open_stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> Result<Arc<dyn IndexReader>> {
        self.open_index_file(name).await
    }

    /// Return a store that submits its I/O at the given base priority.
    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore>;

    /// Return a store whose reads work against a budget of `bytes` rather than the store's
    /// own, for a caller that needs to hold less data in flight than the store would.
    ///
    /// The budget is what bounds a read's memory: a whole-file read is scheduled eagerly, so
    /// its outstanding bytes are capped by the budget, not by how far ahead of the consumer
    /// it reads. The cap is soft — the scheduler goes over it rather than stall a read — and
    /// it is per store, so a caller reading several at once holds one budget per store unless
    /// it narrows each.
    ///
    /// The budget lives in the scheduler, so unlike [`IndexStore::with_io_priority`] this
    /// cannot share the original's — expect an implementation to build one, and call this
    /// per scope, not per request. Do not cache the result:
    /// [`IndexStore::is_same_storage_binding`] compares storage, not budgets. A store that
    /// prefetches nothing may return itself, but must say so explicitly, since a caller
    /// that silently gets no bound cannot tell.
    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore>;

    /// Return a scope whose index writers use at most `bytes` of configured
    /// column buffering per file. A single Arrow row and encoding scratch may
    /// exceed that buffer, so callers must separately bound their batches.
    /// Unsupported stores return an error rather than silently ignoring a cap.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use lance_core::Result;
    /// use lance_index_core::scalar::IndexStore;
    /// fn bounded_writers(store: &dyn IndexStore) -> Result<Arc<dyn IndexStore>> {
    ///     store.with_write_buffer_size(8 << 20)
    /// }
    /// ```
    fn with_write_buffer_size(&self, bytes: u64) -> Result<Arc<dyn IndexStore>> {
        Err(Error::not_supported(format!(
            "index store does not support a writer buffer of {bytes} bytes"
        )))
    }

    /// Copy a range of batches from an index file from this store to another
    ///
    /// This is often useful when remapping or updating
    async fn copy_index_file(&self, name: &str, dest_store: &dyn IndexStore) -> Result<IndexFile>;

    /// Copy an index file from this store to a new name in another store, leaving the source intact
    async fn copy_index_file_to(
        &self,
        name: &str,
        new_name: &str,
        dest_store: &dyn IndexStore,
    ) -> Result<IndexFile> {
        if name == new_name {
            self.copy_index_file(name, dest_store).await
        } else {
            Err(Error::not_supported(format!(
                "copying index file {name} to {new_name} is not supported by this index store"
            )))
        }
    }

    /// Copy a named file and report observable transfer boundaries. Stores without
    /// byte-level visibility use their ordinary copy operation.
    async fn copy_index_file_to_with_observer(
        &self,
        name: &str,
        new_name: &str,
        dest_store: &dyn IndexStore,
        _observer: Option<&dyn lance_io::storage::CopyObserver>,
    ) -> Result<IndexFile> {
        self.copy_index_file_to(name, new_name, dest_store).await
    }

    /// Rename an index file
    async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile>;

    /// Delete an index file (used in the tmp spill store to keep tmp size down)
    async fn delete_index_file(&self, name: &str) -> Result<()>;

    /// List all files in the index directory with their sizes.
    ///
    /// Returns a list of (relative_path, size_bytes) tuples.
    /// Used to capture file metadata after index creation/modification.
    async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>>;
}

/// Different scalar indices may support different kinds of queries
///
/// For example, a btree index can support a wide range of queries (e.g. x > 7)
/// while an index based on FTS only supports queries like "x LIKE 'foo'"
///
/// This trait is used when we need an object that can represent any kind of query
///
/// Note: if you are implementing this trait for a query type then you probably also
/// need to implement the scalar query parser trait to create instances of your query at parse time.
pub trait AnyQuery: std::fmt::Debug + Any + Send + Sync {
    /// Cast the query as Any to allow for downcasting
    fn as_any(&self) -> &dyn Any;
    /// Format the query as a string for display purposes
    fn format(&self, col: &str) -> String;
    /// Convert the query to a datafusion expression
    fn to_expr(&self, col: String) -> Expr;
    /// Compare this query to another query
    fn dyn_eq(&self, other: &dyn AnyQuery) -> bool;
    /// Whether every index answering this query reports the rows where the
    /// predicate is SQL NULL in the `nulls` set of its [`SearchResult`].
    ///
    /// Reporting those rows as FALSE instead keeps the result exact under
    /// `WHERE`, which drops NULL and FALSE rows alike, but `NOT` would turn them
    /// into TRUE. The planner only pushes `NOT` down to queries that return
    /// `true` here.
    fn reports_null_rows(&self) -> bool {
        true
    }
}

impl PartialEq for dyn AnyQuery {
    fn eq(&self, other: &Self) -> bool {
        self.dyn_eq(other)
    }
}

/// The result of a search operation against a scalar index
#[derive(Debug, PartialEq)]
pub enum SearchResult {
    /// The exact row ids that satisfy the query
    Exact(NullableRowAddrSet),
    /// Any row id satisfying the query will be in this set but not every
    /// row id in this set will satisfy the query, a further recheck step
    /// is needed
    AtMost(NullableRowAddrSet),
    /// All of the given row ids satisfy the query but there may be more
    ///
    /// No scalar index actually returns this today but it can arise from
    /// boolean operations (e.g. NOT(AtMost(x)) == AtLeast(NOT(x)))
    AtLeast(NullableRowAddrSet),
}

impl SearchResult {
    pub fn exact(row_ids: impl Into<RowAddrTreeMap>) -> Self {
        Self::Exact(NullableRowAddrSet::new(row_ids.into(), Default::default()))
    }

    pub fn at_most(row_ids: impl Into<RowAddrTreeMap>) -> Self {
        Self::AtMost(NullableRowAddrSet::new(row_ids.into(), Default::default()))
    }

    pub fn at_least(row_ids: impl Into<RowAddrTreeMap>) -> Self {
        Self::AtLeast(NullableRowAddrSet::new(row_ids.into(), Default::default()))
    }

    pub fn with_nulls(self, nulls: impl Into<RowAddrTreeMap>) -> Self {
        match self {
            Self::Exact(row_ids) => Self::Exact(row_ids.with_nulls(nulls.into())),
            Self::AtMost(row_ids) => Self::AtMost(row_ids.with_nulls(nulls.into())),
            Self::AtLeast(row_ids) => Self::AtLeast(row_ids.with_nulls(nulls.into())),
        }
    }

    pub fn row_addrs(&self) -> &NullableRowAddrSet {
        match self {
            Self::Exact(row_addrs) => row_addrs,
            Self::AtMost(row_addrs) => row_addrs,
            Self::AtLeast(row_addrs) => row_addrs,
        }
    }

    pub fn is_exact(&self) -> bool {
        matches!(self, Self::Exact(_))
    }
}

/// Brief information about an index that was created
pub struct CreatedIndex {
    /// The details of the index that was created
    ///
    /// These should be stored somewhere as they will be needed to
    /// load the index later.
    pub index_details: prost_types::Any,
    /// The version of the index that was created
    ///
    /// This can be used to determine if a reader is able to load the index.
    pub index_version: u32,
    /// List of files and their sizes for this index
    ///
    /// This enables skipping HEAD calls when opening indices and provides
    /// visibility into index storage size via describe_indices().
    pub files: Vec<IndexFile>,
}

/// The ordering that training data must satisfy
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainingOrdering {
    /// The input will arrive sorted by the value column in ascending order
    Values,
    /// The input will arrive sorted by the address column in ascending order
    Addresses,
    /// The input will arrive in an arbitrary order
    None,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainingCriteria {
    pub ordering: TrainingOrdering,
    pub needs_row_ids: bool,
    pub needs_row_addrs: bool,
}

impl TrainingCriteria {
    pub fn new(ordering: TrainingOrdering) -> Self {
        Self {
            ordering,
            needs_row_ids: false,
            needs_row_addrs: false,
        }
    }

    pub fn with_row_id(mut self) -> Self {
        self.needs_row_ids = true;
        self
    }

    pub fn with_row_addr(mut self) -> Self {
        self.needs_row_addrs = true;
        self
    }
}

/// The criteria that specifies how to update an index
pub struct UpdateCriteria {
    /// If true, then we need to read the old data to update the index
    ///
    /// This should be avoided if possible but is left in for some legacy paths
    pub requires_old_data: bool,
    /// The criteria required for data (both old and new)
    pub data_criteria: TrainingCriteria,
}

/// Filter used when merging existing scalar-index rows during update.
///
/// Pruning entries outside the output coverage saves space. Within retained
/// fragments, a merge must exclude entries replaced by the training stream.
/// Once the merged index advances its dataset version, queries no longer mask
/// the old entries for overlays incorporated by the merge.
#[derive(Debug, Clone)]
pub enum OldIndexDataFilter {
    /// Keeps track of which fragments are still valid and which are no longer valid.
    Fragments {
        to_keep: RoaringBitmap,
        to_remove: RoaringBitmap,
    },
    /// Keep addresses in retained fragments except for offsets in `deleted_rows`,
    /// which include both deletions and rows replaced by overlays.
    RowAddresses {
        to_keep: RoaringBitmap,
        to_remove: RoaringBitmap,
        deleted_rows: RowAddrTreeMap,
    },
    /// Keep old rows whose identifier is in this exact allow-list, used for id-domain
    /// indexes when stable row id is enabled.
    RowIds(RowAddrTreeMap),
}

impl OldIndexDataFilter {
    /// Whether the allow-list is empty, so the entire source index can be skipped.
    ///
    /// ```
    /// use lance_index_core::scalar::OldIndexDataFilter;
    ///
    /// let filter = OldIndexDataFilter::RowIds(Default::default());
    /// assert!(filter.has_empty_allowlist());
    /// ```
    pub fn has_empty_allowlist(&self) -> bool {
        match self {
            Self::Fragments { to_keep, .. } | Self::RowAddresses { to_keep, .. } => {
                to_keep.is_empty()
            }
            Self::RowIds(ids) => ids.is_empty(),
        }
    }

    /// Build a boolean mask that keeps only row IDs selected by this filter.
    pub fn filter_row_ids(&self, row_ids: &UInt64Array) -> BooleanArray {
        match self {
            Self::Fragments { to_keep, .. } => row_ids
                .iter()
                .map(|id| id.map(|id| to_keep.contains((id >> 32) as u32)))
                .collect(),
            Self::RowIds(valid_row_ids) => row_ids
                .iter()
                .map(|id| id.map(|id| valid_row_ids.contains(id)))
                .collect(),
            Self::RowAddresses {
                to_keep,
                deleted_rows,
                ..
            } => row_ids
                .iter()
                .map(|address| {
                    address.map(|address| {
                        to_keep.contains(RowAddress::from(address).fragment_id())
                            && !deleted_rows.contains(address)
                    })
                })
                .collect(),
        }
    }

    /// Apply this filter in place to a set of existing (old) row ids/addresses,
    /// retaining only the rows the filter selects to keep. Used by index types
    /// that merge old postings directly (e.g. bitmap) instead of re-scanning a
    /// row-id array through [`Self::filter_row_ids`].
    pub fn retain_old_rows(&self, rows: &mut RowAddrTreeMap) {
        match self {
            Self::Fragments { to_keep, .. } => rows.retain_fragments(to_keep.iter()),
            Self::RowIds(valid_row_ids) => *rows &= valid_row_ids,
            Self::RowAddresses {
                to_keep,
                deleted_rows,
                ..
            } => {
                rows.retain_fragments(to_keep.iter());
                *rows -= deleted_rows;
            }
        }
    }
}

impl UpdateCriteria {
    pub fn requires_old_data(data_criteria: TrainingCriteria) -> Self {
        Self {
            requires_old_data: true,
            data_criteria,
        }
    }

    pub fn only_new_data(data_criteria: TrainingCriteria) -> Self {
        Self {
            requires_old_data: false,
            data_criteria,
        }
    }
}

/// Execution-time options for scalar index searches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchOptions {
    /// Preserve rows where the query evaluates to NULL.
    ///
    /// Callers may disable this only when NULL rows cannot affect the final
    /// result, such as a top-level filter whose NULL results will be discarded.
    track_nulls: bool,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self { track_nulls: true }
    }
}

impl SearchOptions {
    /// Configure whether searches preserve rows where the query evaluates to
    /// NULL. When disabled, implementations return only TRUE rows.
    pub fn with_track_nulls(mut self, track_nulls: bool) -> Self {
        self.track_nulls = track_nulls;
        self
    }

    /// Whether searches preserve rows where the query evaluates to NULL.
    pub fn track_nulls(&self) -> bool {
        self.track_nulls
    }
}

/// Column of a [`ScalarIndex::lookup`] batch holding, for each match, the
/// position in the looked-up keys of the key that matched.
pub const LOOKUP_KEY_INDEX: &str = "key_index";

static LOOKUP_ROW_ID_SCHEMA: LazyLock<SchemaRef> =
    LazyLock::new(|| lookup_schema_with_row_column(ROW_ID));
static LOOKUP_ROW_ADDR_SCHEMA: LazyLock<SchemaRef> =
    LazyLock::new(|| lookup_schema_with_row_column(ROW_ADDR));

fn lookup_schema_with_row_column(row_column: &str) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(LOOKUP_KEY_INDEX, DataType::UInt32, false),
        Field::new(row_column, DataType::UInt64, false),
    ]))
}

/// The schema of the batches [`ScalarIndex::lookup`] streams.
///
/// The second column is the matched row, named [`ROW_ADDR`] when the index
/// reports row addresses (see [`ScalarIndex::results_are_row_addresses`]) and
/// [`ROW_ID`] otherwise.
pub fn lookup_schema(results_are_row_addresses: bool) -> SchemaRef {
    if results_are_row_addresses {
        LOOKUP_ROW_ADDR_SCHEMA.clone()
    } else {
        LOOKUP_ROW_ID_SCHEMA.clone()
    }
}

/// Build one [`ScalarIndex::lookup`] batch: match `i` pairs the key at
/// position `key_indices[i]` with row `rows[i]`.
pub fn lookup_batch(
    results_are_row_addresses: bool,
    key_indices: Vec<u32>,
    rows: Vec<u64>,
) -> Result<RecordBatch> {
    Ok(RecordBatch::try_new(
        lookup_schema(results_are_row_addresses),
        vec![
            Arc::new(UInt32Array::from(key_indices)),
            Arc::new(UInt64Array::from(rows)),
        ],
    )?)
}

/// Downcast an [`Arc<dyn ScalarIndex>`] to a concrete [`Arc<T>`] without cloning
/// `T`, preserving the original `Arc` allocation and any weak references to it.
///
/// Returns `Err(index)` with the original handle if the concrete type is not `T`.
pub fn downcast_scalar_index<T: ScalarIndex + 'static>(
    index: Arc<dyn ScalarIndex>,
) -> std::result::Result<Arc<T>, Arc<dyn ScalarIndex>> {
    if index.as_any().is::<T>() {
        let any: Arc<dyn std::any::Any + Send + Sync> = index;
        Ok(any
            .downcast::<T>()
            .expect("ScalarIndex concrete type verified via is::<T>()"))
    } else {
        Err(index)
    }
}

/// A trait for a scalar index, a structure that can determine row ids that satisfy scalar queries
#[async_trait]
pub trait ScalarIndex: Send + Sync + std::fmt::Debug + Index + DeepSizeOf {
    /// Search the scalar index
    ///
    /// Returns all row ids that satisfy the query, these row ids are not necessarily ordered
    async fn search(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult>;

    /// Search the scalar index with execution-time options.
    ///
    /// Index implementations that do not need the options can rely on this
    /// default implementation. The default preserves the behavior of
    /// [`Self::search`].
    async fn search_with_options(
        &self,
        query: &dyn AnyQuery,
        _options: SearchOptions,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        self.search(query, metrics).await
    }

    /// Return a superset of matching fragment IDs in this segment's current
    /// physical address domain. An empty bitmap proves no match within the
    /// segment's coverage. Return `None` when the query cannot be answered.
    ///
    /// The caller accounts for index coverage and changes since index creation.
    async fn candidate_fragment_ids(
        &self,
        _query: &dyn AnyQuery,
        _metrics: &dyn MetricsCollector,
    ) -> Result<Option<RoaringBitmap>> {
        Ok(None)
    }

    /// This index as an [`OrderedScalarIndex`], or `None` when it cannot
    /// stream rows in key order.
    fn as_ordered(&self) -> Option<&dyn OrderedScalarIndex> {
        None
    }

    /// Find the rows whose indexed value equals each of `keys`.
    ///
    /// Streams one row per match in batches with [`lookup_schema`]: the
    /// key's position in `keys` and the matched row. A key matching several
    /// rows yields one match per row, a key matching nothing yields none, and
    /// matches come in no particular order. A key matches exactly the rows
    /// `search` returns for an equality query on it, so for floats `-0.0`
    /// and `0.0` compare equal and NaN matches NaN. A null key never matches,
    /// not even a null indexed value. `keys` must have the index's value type.
    ///
    /// Like [`Self::search`], the rows may include deleted rows, so callers
    /// must filter them, and any fragment-reuse remapping the index was loaded
    /// with is already applied.
    ///
    /// Indices that cannot answer exact-equality lookups return
    /// [`Error::NotSupported`], which is the default.
    fn lookup<'a>(
        &'a self,
        _keys: ArrayRef,
        _metrics: &'a dyn MetricsCollector,
    ) -> Result<BoxStream<'a, Result<RecordBatch>>> {
        Err(Error::not_supported(format!(
            "{} index does not support key lookup",
            self.index_type()
        )))
    }

    /// Returns true if this index reports matches as physical row addresses
    /// (`fragment_id << 32 | offset`) rather than row ids
    fn results_are_row_addresses(&self) -> bool {
        false
    }

    /// Returns true if the remap operation is supported.
    ///
    /// Deprecated: new index implementations should report remap support from
    /// persisted metadata through their scalar index plugin, so callers can
    /// decide without opening the index. This instance-level check remains for
    /// existing implementations; returning `false` keeps the index on the
    /// safe fallback path during maintenance. The default is `true` because an
    /// index that does not override this method may still be remappable.
    #[deprecated(
        note = "report remap support from persisted metadata through the scalar index plugin instead"
    )]
    fn can_remap(&self) -> bool {
        true
    }

    /// Remap the row ids, creating a new remapped version of this index in `dest_store`
    ///
    /// Legacy remapping API using an in-memory mapping. Retained for existing
    /// callers and plugins; new tagged fragment reuse maintenance goes through
    /// [`Self::remap_streaming`], whose default implementation prepares a
    /// complete in-memory mapping and calls this method once.
    async fn remap(
        &self,
        mapping: &RowAddrRemap,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex>;

    /// The fragments whose row addresses this index's files may hold, or
    /// `None` when the index cannot tell.
    ///
    /// Only the in-memory fallback of [`Self::remap_streaming`] reads it: an
    /// address left out of the mapping it prepares stays unchanged through
    /// [`Self::remap`], so the fallback maps every address of every listed
    /// fragment explicitly, and declines when the list is unknown. An
    /// implementation that overrides this must list every fragment its files
    /// can hold addresses for, including fragments the index no longer claims
    /// in its declared coverage (a retired source, or one withdrawn after an
    /// in-place rewrite). Not needed by indices that implement
    /// `remap_streaming` themselves.
    fn stored_fragments(&self) -> Option<RoaringBitmap> {
        None
    }

    /// Remap the row ids through a translator whose payload may need reads,
    /// creating a new remapped version of this index in `dest_store`.
    ///
    /// The default implementation keeps existing indices working: a
    /// synchronous translator is handed to [`Self::remap`] as it is, and a
    /// batch translator is first materialized into a complete in-memory
    /// mapping ([`materialize_remap`], bounded by the translator's budget and
    /// requiring [`Self::stored_fragments`]) before one call to
    /// [`Self::remap`]. That fallback costs the mapping's memory and reads the
    /// index once more; it declines with a
    /// [`RemapUnavailable`](crate::remapping::RemapUnavailable) it cannot
    /// prove a complete mapping within budget. Built-in indices override this
    /// to translate one unit of work at a time (a page, a partition, a spill
    /// batch) without any map sized to the source rows.
    async fn remap_streaming(
        &self,
        translator: &RowAddrTranslator,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        match translator {
            RowAddrTranslator::Sync(mapping) => self.remap(mapping.as_ref(), dest_store).await,
            RowAddrTranslator::Batch(remapper) => {
                let mapping =
                    materialize_remap(remapper.as_ref(), self.stored_fragments().as_ref()).await?;
                self.remap(&mapping, dest_store).await
            }
        }
    }

    /// Add the new data into the index, creating an updated version of the index in `dest_store`
    ///
    /// If `old_data_filter` is provided, old index data will be filtered before
    /// merge according to the chosen filter mode.
    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<OldIndexDataFilter>,
    ) -> Result<CreatedIndex>;

    /// Update with the caller's shared build resources. The default declines a
    /// bounded request before polling input, preserving existing plugin APIs.
    async fn update_with_resources(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<OldIndexDataFilter>,
        resources: Arc<IndexBuildResources>,
    ) -> Result<CreatedIndex> {
        resources.require_unbounded("scalar update")?;
        self.update(new_data, dest_store, old_data_filter).await
    }

    /// Translate addresses under the same resource allowance as the enclosing
    /// operation. Unsupported bounded maintenance fails before materialization.
    async fn remap_streaming_with_resources(
        &self,
        translator: &RowAddrTranslator,
        dest_store: &dyn IndexStore,
        resources: Arc<IndexBuildResources>,
    ) -> Result<CreatedIndex> {
        resources.require_unbounded("scalar remap")?;
        self.remap_streaming(translator, dest_store).await
    }

    /// Returns the criteria that will be used to update the index
    fn update_criteria(&self) -> UpdateCriteria;

    /// Derive the index parameters from the current index
    ///
    /// This returns a ScalarIndexParams that can be used to recreate an index
    /// with the same configuration on another dataset.
    fn derive_index_params(&self) -> Result<ScalarIndexParams>;

    /// Returns the value type expected by [`Self::update`], when the index has
    /// a durable type contract for its training data.
    ///
    /// Wrapper indices use this to transform new data to the same type as the
    /// loaded index instead of inferring a potentially different type from an
    /// update batch. Index types without such a contract may return `None`.
    fn training_data_type(&self) -> Option<DataType> {
        None
    }

    /// Whether the stored keys are all null, including an index with no keys.
    ///
    /// Return `false` when this cannot be established. Wrapper indices can use
    /// a positive answer to retrain an empty target with a newly inferred type.
    /// This describes stored keys, without applying dataset deletions.
    ///
    /// ```
    /// # use lance_index_core::scalar::ScalarIndex;
    /// # async fn example(index: &dyn ScalarIndex) -> lance_core::Result<()> {
    /// let is_all_null = index.is_all_null().await?;
    /// # Ok(())
    /// # }
    /// ```
    async fn is_all_null(&self) -> Result<bool> {
        Ok(false)
    }

    /// Global `[min, max]` of the indexed column from index metadata, without a
    /// scan, or `None` if this index type cannot supply a sound bound. When
    /// `Some`, the range is a superset of live values (conservative under
    /// deletes): safe to prune with, not guaranteed tight.
    fn value_range(&self) -> Option<(ScalarValue, ScalarValue)> {
        None
    }
}

/// A [`ScalarIndex`] that streams rows in key order, reached through
/// [`ScalarIndex::as_ordered`].
pub trait OrderedScalarIndex: ScalarIndex {
    /// Stream the rows that satisfy `query` in the key order of `options`, or
    /// every row, null keys included, when `query` is `None`.
    ///
    /// Each batch has two columns: the key, then the row identifier that
    /// [`ScalarIndex::search`] returns, named `_rowaddr` when
    /// [`ScalarIndex::results_are_row_addresses`] is true and `_rowid`
    /// otherwise. A query yields only the rows where it is true, so null keys
    /// appear only for `IS NULL` and for a range unbounded at both ends, which
    /// is true for every row. The order of rows with equal keys is up to the
    /// index.
    ///
    /// The stream is complete and exact: it yields every matching row once.
    /// It has no limit, so a consumer that stops reading early owns that
    /// truncation and must not report what it read as the full answer.
    /// Dropping the stream stops further index reads.
    ///
    /// An index that finds its files out of key order returns
    /// [`Error::NotSupported`].
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use arrow_schema::SortOptions;
    /// # use futures::StreamExt;
    /// # use lance_index_core::metrics::NoOpMetricsCollector;
    /// # use lance_index_core::scalar::ScalarIndex;
    /// # async fn test(index: &dyn ScalarIndex) -> lance_core::Result<()> {
    /// if let Some(index) = index.as_ordered() {
    ///     let options = SortOptions { descending: true, nulls_first: false };
    ///     let mut stream = index.search_ordered(None, options, Arc::new(NoOpMetricsCollector))?;
    ///     let largest_keys = stream.next().await;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    fn search_ordered(
        &self,
        query: Option<&dyn AnyQuery>,
        options: SortOptions,
        metrics: Arc<dyn MetricsCollector>,
    ) -> Result<SendableRecordBatchStream>;

    /// Stream rows satisfying `query` in `options` order, optionally starting at
    /// or before `resume_after` (an inclusive key-order resume bound, including
    /// `ScalarValue::is_null()` for null keys).
    ///
    /// This is a sound page-pruning optimization orthogonal to `query`: it never
    /// skips any row whose key is equal to or after `resume_after` in `options`
    /// order, and callers apply exact row-level tie filtering (e.g. `_rowaddr >
    /// last_row_addr`) downstream. Implementations that do not support key-based
    /// seeking default to [`Self::search_ordered`].
    fn search_ordered_from(
        &self,
        query: Option<&dyn AnyQuery>,
        options: SortOptions,
        resume_after: Option<&ScalarValue>,
        metrics: Arc<dyn MetricsCollector>,
    ) -> Result<SendableRecordBatchStream> {
        let _ = resume_after;
        self.search_ordered(query, options, metrics)
    }
}

/// Abstraction over any type that can remap row IDs during index loading.
///
/// This decouples scalar index plugins from the table-level frag reuse index type.
/// The frag reuse index implements this trait, but callers may also supply custom
/// implementations for testing or other remapping strategies.
pub trait RowIdRemapper: Send + Sync + std::fmt::Debug {
    /// Remap a single row id.  Returns `None` if the row was deleted.
    fn remap_row_id(&self, row_id: u64) -> Option<u64>;
    /// Remap all addresses in a [`RowAddrTreeMap`], dropping deleted rows.
    fn remap_row_addrs_tree_map(&self, row_addrs: &RowAddrTreeMap) -> RowAddrTreeMap;
    /// Remap all row ids in a [`RoaringTreemap`], dropping deleted rows.
    fn remap_row_ids_roaring_tree_map(&self, row_ids: &RoaringTreemap) -> RoaringTreemap;
    /// Remap the row-id column at `row_id_idx` inside `batch`, dropping deleted rows.
    fn remap_row_ids_record_batch(
        &self,
        batch: RecordBatch,
        row_id_idx: usize,
    ) -> Result<RecordBatch>;
}
