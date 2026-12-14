// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt::Debug,
    io::Cursor,
    ops::Range,
    pin::Pin,
    sync::{Arc, OnceLock, RwLock},
};

use arrow_array::{RecordBatchIterator, RecordBatchReader};
use arrow_schema::{DataType, Schema as ArrowSchema};
use byteorder::{ByteOrder, LittleEndian, ReadBytesExt};
use bytes::{Bytes, BytesMut};
use futures::{Stream, StreamExt, stream::BoxStream};
use lance_arrow::RecordBatchExt;
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_derive::async_trait;
pub use lance_encoding::decoder::FilterExpression;
use lance_encoding::{
    EncodingsIo,
    decoder::{
        ColumnInfo, CoreFieldDecoderStrategy, DecoderConfig, DecoderPlugins, ListReadMode,
        PageEncoding, PageInfo, ReadBatchTask, RequestedRows, ReusableStructuralScheduler,
        SchedulerDecoderConfig, StructuralPageSchedulerPool, ValuePredicate, schedule_and_decode,
        schedule_and_decode_blocking,
    },
    encoder::EncodedBatch,
};
use log::debug;
use object_store::path::Path;
use prost::Message;

use lance_core::{
    Error, Result,
    cache::{CacheKey, CacheKeySchema, KeyBuilder, LanceCache},
    datatypes::{BLOB_V2_DESC_LANCE_FIELD, Field, Schema, first_decimal32_or_decimal64_field},
};
use lance_encoding::encodings::logical::primitive::MiniBlockBuffers;
use lance_encoding::format::metadata::page_layout;
use lance_encoding::format::pb as pbenc;
use lance_encoding::format::pb21 as pbenc21;
use lance_io::{
    ReadBatchParams,
    scheduler::FileScheduler,
    stream::{RecordBatchStream, RecordBatchStreamAdapter},
};

use crate::{
    datatypes::{Fields, FieldsWithMeta},
    format::{MAGIC, pb, pbfile},
    io::LanceEncodingsIo,
    version::ConcreteFileVersion,
    versions,
};

mod binary_slices;
pub(crate) mod chunked_read;
mod observed_tail;
mod read_estimate;
pub(crate) mod single_get;
pub(crate) mod structural;

#[cfg(test)]
mod blocking_list_tests;

pub use read_estimate::{ReadEstimate, ReadEstimates};

/// Default chunk size for reading large pages (8MiB)
/// Pages larger than this will be split into multiple chunks during read
pub const DEFAULT_READ_CHUNK_SIZE: u64 = 8 * 1024 * 1024;

// For now, we don't use global buffers for anything other than schema.  If we
// use these later we should make them lazily loaded and then cached once loaded.
//
// We store their position / length for debugging purposes
#[derive(Debug, Clone, Copy, DeepSizeOf)]
pub struct BufferDescriptor {
    pub position: u64,
    pub size: u64,
}

impl BufferDescriptor {
    pub(crate) fn checked_range(&self, buffer_index: usize, file_len: u64) -> Result<Range<u64>> {
        let end = self.position.checked_add(self.size).ok_or_else(|| {
            Error::invalid_input_source(
                format!(
                    "Global buffer {} range overflows: position={}, size={}",
                    buffer_index, self.position, self.size
                )
                .into(),
            )
        })?;
        if self.position > file_len {
            return Err(Error::invalid_input_source(
                format!(
                    "Global buffer {} position {} is outside file of size {}",
                    buffer_index, self.position, file_len
                )
                .into(),
            ));
        }
        if end > file_len {
            return Err(Error::invalid_input_source(
                format!(
                    "Global buffer {} range {}..{} is outside file of size {}",
                    buffer_index, self.position, end, file_len
                )
                .into(),
            ));
        }
        Ok(self.position..end)
    }
}

/// Statistics summarize some of the file metadata for quick summary info
#[derive(Debug)]
pub struct FileStatistics {
    /// Statistics about each of the columns in the file
    pub columns: Vec<ColumnStatistics>,
}

/// Summary information describing a column
#[derive(Debug)]
pub struct ColumnStatistics {
    /// The number of pages in the column
    pub num_pages: usize,
    /// The total number of data & metadata bytes in the column
    ///
    /// This is the compressed on-disk size
    pub size_bytes: u64,
}

// TODO: Caching
#[derive(Debug)]
pub struct CachedFileMetadata {
    /// The schema of the file
    pub file_schema: Arc<Schema>,
    /// The column metadatas
    pub column_metadatas: Vec<pbfile::ColumnMetadata>,
    pub column_infos: Vec<Arc<ColumnInfo>>,
    /// The number of rows in the file
    pub num_rows: u64,
    pub file_buffers: Vec<BufferDescriptor>,
    /// The number of bytes contained in the data page section of the file
    pub num_data_bytes: u64,
    /// The number of bytes contained in the column metadata (not including buffers
    /// referenced by the metadata)
    pub num_column_metadata_bytes: u64,
    /// The number of bytes contained in global buffers
    pub num_global_buffer_bytes: u64,
    /// The number of bytes contained in the CMO and GBO tables
    pub num_footer_bytes: u64,
    /// The major version number stored in the file footer.
    pub major_version: u16,
    /// The minor version number stored in the file footer.
    pub minor_version: u16,
    pub version: ConcreteFileVersion,
    /// The actual total file size in bytes, as reported by the object store.
    pub file_size_bytes: u64,
    /// User global buffers (index >= 1) whose bytes were already captured by the
    /// tail read that `read_all_metadata` performs at open, keyed by buffer index.
    ///
    /// All global buffers are laid out contiguously starting at the schema, so on
    /// small/medium files they land inside the captured tail window. Retaining
    /// those bytes lets `read_global_buffer` serve them with zero additional I/O.
    /// The bytes are copied out of the tail (rather than sliced) so the much
    /// larger tail allocation can be dropped — we only hold what we will serve.
    ///
    /// The schema (buffer 0) is excluded: it is already decoded at open and is
    /// not fetched through `read_global_buffer`. Buffers that fall outside the
    /// window (large files) are absent here and fall back to a dedicated read.
    pub retained_global_buffers: BTreeMap<u32, Bytes>,
}

impl CachedFileMetadata {
    /// Total file size in bytes.
    pub fn file_size(&self) -> u64 {
        self.file_size_bytes
    }

    /// Return a cloned `CachedFileMetadata` with `retained_global_buffers` cleared.
    ///
    /// Callers that eagerly decode all required global buffers at open time can
    /// drop the retained raw byte copies so live readers and metadata caches do
    /// not hold duplicate buffers in RAM.
    pub fn without_retained_global_buffers(&self) -> Arc<Self> {
        Arc::new(Self {
            file_schema: self.file_schema.clone(),
            column_metadatas: self.column_metadatas.clone(),
            column_infos: self.column_infos.clone(),
            num_rows: self.num_rows,
            file_buffers: self.file_buffers.clone(),
            num_data_bytes: self.num_data_bytes,
            num_column_metadata_bytes: self.num_column_metadata_bytes,
            num_global_buffer_bytes: self.num_global_buffer_bytes,
            num_footer_bytes: self.num_footer_bytes,
            major_version: self.major_version,
            minor_version: self.minor_version,
            version: self.version,
            file_size_bytes: self.file_size_bytes,
            retained_global_buffers: BTreeMap::new(),
        })
    }
}

fn column_metadata_deep_size(column_metadatas: &[pbfile::ColumnMetadata]) -> usize {
    column_metadatas
        .iter()
        .map(|cm| cm.encoded_len() * 4)
        .sum::<usize>()
        + std::mem::size_of_val(column_metadatas)
}

impl DeepSizeOf for CachedFileMetadata {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        let schema_size = self.file_schema.deep_size_of_children(context);

        let buffers_size: usize = self
            .file_buffers
            .iter()
            .map(|fb| fb.deep_size_of_children(context))
            .sum();

        // column_metadatas is Vec<pbfile::ColumnMetadata> (protobuf generated,
        // does not implement DeepSizeOf). We use prost::Message::encoded_len()
        // as a proxy for in-memory size. The decoded representation is typically
        // several times larger than the wire format due to heap-allocated
        // repeated/string/bytes fields, so we apply a 4x multiplier.
        let column_metadatas_size = column_metadata_deep_size(self.column_metadatas.as_slice());

        // column_infos is Vec<Arc<ColumnInfo>>. Each ColumnInfo contains
        // page_infos (with protobuf PageEncoding), buffer offsets, and a
        // column-level ColumnEncoding protobuf.
        let column_infos_size = self.column_infos.deep_size_of_children(context);

        // Global buffer bytes retained for zero-IO reads (copied out of the tail).
        let retained_buffers_size = self.retained_global_buffers.deep_size_of_children(context);

        schema_size
            + buffers_size
            + column_metadatas_size
            + column_infos_size
            + retained_buffers_size
    }
}

/// Lightweight file metadata used to locate per-column metadata on demand.
///
/// This contains the file-level schema, row count, global buffer descriptors,
/// and column metadata offset table. Unlike [`CachedFileMetadata`], it does not
/// hold decoded metadata for every column.
#[derive(Debug, DeepSizeOf)]
pub struct FileMetadataIndex {
    pub(crate) file_schema: Arc<Schema>,
    /// Only a schema read from the file descriptor establishes the stored column layout.
    pub(crate) has_stored_schema: bool,
    pub(crate) num_rows: u64,
    pub(crate) file_buffers: Vec<BufferDescriptor>,
    pub(crate) column_metadata_offsets: Arc<[(u64, u64)]>,
    pub(crate) num_columns: u32,
    pub(crate) version: ConcreteFileVersion,
    pub(crate) file_size_bytes: u64,
    pub(crate) retained_global_buffers: BTreeMap<u32, Bytes>,
    /// The part of the column metadata region that the tail read at open
    /// captured, with the file offset of its first byte.
    ///
    /// Column metadata is written contiguously right before the offsets table,
    /// so on small and medium files the whole region sits inside the tail
    /// window and the lazy loader can decode a column without another request.
    /// `None` when the window ends before the region starts.
    pub(crate) retained_column_metadata: Option<(u64, Bytes)>,
}

impl FileMetadataIndex {
    /// Returns the total size of the file in bytes.
    pub fn file_size(&self) -> u64 {
        self.file_size_bytes
    }

    /// Returns the number of physical columns in the file.
    pub fn num_columns(&self) -> u32 {
        self.num_columns
    }

    /// Load decoded metadata for distinct physical columns in the requested order.
    /// Each [`ColumnInfo::index`] remains the column's index in the file. Pass
    /// the same `path` and `cache` used to open the projected reader to share
    /// its per-column metadata cache.
    pub async fn read_column_infos(
        &self,
        io: &dyn EncodingsIo,
        path: &Path,
        cache: &LanceCache,
        column_indices: &[u32],
    ) -> Result<Vec<Arc<ColumnInfo>>> {
        self.validate_column_indices(column_indices)?;
        let decode_column = versions::read_projection(self.version)?
            .indexed_column_decoder()
            .ok_or_else(|| {
                Error::not_supported(format!(
                    "Indexed column metadata is unavailable for file version {}",
                    self.version
                ))
            })?;
        let cache = cache.with_key_prefix(path.as_ref());
        FileMetadataProvider::load_indexed_column_infos(
            self,
            io,
            &cache,
            column_indices,
            decode_column,
        )
        .await
    }

    fn validate_column_indices(&self, column_indices: &[u32]) -> Result<()> {
        let mut seen = BTreeSet::new();
        for &index in column_indices {
            if !seen.insert(index) {
                return Err(Error::invalid_input(format!(
                    "The projection specified the column index {index} more than once"
                )));
            }
            if index >= self.num_columns {
                return Err(Error::invalid_input(format!(
                    "The projection specified the column index {index} but there are only {} columns in the file",
                    self.num_columns
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
struct CachedColumnMetadata {
    column_metadata: pbfile::ColumnMetadata,
    column_info: Arc<ColumnInfo>,
}

impl DeepSizeOf for CachedColumnMetadata {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        column_metadata_deep_size(std::slice::from_ref(&self.column_metadata))
            + self.column_info.deep_size_of_children(context)
    }
}

#[derive(Debug, Clone)]
struct ColumnMetadataCacheKey {
    column_index: u32,
}

impl CacheKey for ColumnMetadataCacheKey {
    type ValueType = CachedColumnMetadata;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!("column_metadata/{}", self.column_index))
    }

    fn type_name() -> &'static str {
        "ColumnMetadata"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.file.column-metadata-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u32(self.column_index);
    }
}

impl CachedFileMetadata {
    pub fn version(&self) -> ConcreteFileVersion {
        self.version
    }
}

/// Selecting columns from a lance file requires specifying both the
/// index of the column and the data type of the column
///
/// Partly, this is because it is not strictly required that columns
/// be read into the same type.  For example, a string column may be
/// read as a string, large_string or string_view type.
///
/// A read will only succeed if the decoder for a column is capable
/// of decoding into the requested type.
///
/// Note that this should generally be limited to different in-memory
/// representations of the same semantic type.  An encoding could
/// theoretically support "casting" (e.g. int to string, etc.) but
/// there is little advantage in doing so here.
///
/// Note: in order to specify a projection the user will need some way
/// to figure out the column indices.  In the table format we do this
/// using field IDs and keeping track of the field id->column index mapping.
///
/// If users are not using the table format then they will need to figure
/// out some way to do this themselves.
#[derive(Debug, Clone, PartialEq)]
pub struct ReaderProjection {
    /// The data types (schema) of the selected columns.  The names
    /// of the schema are arbitrary and ignored.
    pub schema: Arc<Schema>,
    /// The indices of the columns to load.
    ///
    /// The content of this vector depends on the file version.
    ///
    /// In Lance File Version 2.0 we need ids for structural fields as
    /// well as leaf fields:
    ///
    ///   - Primitive: the index of the column in the schema
    ///   - List: the index of the list column in the schema
    ///     followed by the column indices of the children
    ///   - FixedSizeList (of primitive): the index of the column in the schema
    ///     (this case is not nested)
    ///   - FixedSizeList (of non-primitive): not yet implemented
    ///   - Dictionary: same as primitive
    ///   - Struct: the index of the struct column in the schema
    ///     followed by the column indices of the children
    ///
    ///   In other words, this should be a DFS listing of the desired schema.
    ///
    /// In Lance File Version 2.1 and later, ordinary structural fields are
    /// transparent. Each leaf, Blob, or packed struct has one physical index.
    ///
    /// For example, if the goal is to load:
    ///
    ///   x: int32
    ///   y: `struct<z: int32, w: string>`
    ///   z: `list<int32>`
    ///
    /// and the schema originally used to store the data was:
    ///
    ///   a: `struct<x: int32>`
    ///   b: int64
    ///   y: `struct<z: int32, c: int64, w: string>`
    ///   z: `list<int32>`
    ///
    /// Then the column_indices should be:
    ///
    /// - 2.0: [1, 3, 4, 6, 7, 8]
    /// - 2.1: [0, 2, 4, 5]
    pub column_indices: Vec<u32>,
}

impl ReaderProjection {
    /// Returns whether this projection is selective enough to benefit from
    /// loading column metadata through the file's metadata index.
    ///
    /// The caller must already have selected a file format that supports indexed
    /// metadata. This method only evaluates the projection shape and selectivity.
    /// The reader verifies any opaque fields against the stored schema at open.
    pub fn prefers_indexed_metadata(&self, total_columns: usize) -> bool {
        FileMetadataProvider::projection_matches_indexed_metadata(self)
            && self.column_indices.len().saturating_mul(4) < total_columns
    }

    /// Whether the projection includes a blob or packed struct, whose stored
    /// layout must be checked before using indexed metadata.
    pub fn has_opaque_fields(&self) -> bool {
        self.schema
            .fields_pre_order()
            .any(|field| field.is_blob() || field.is_packed_struct())
    }
}

/// File Reader Options that can control reading behaviors, such as whether to enable caching on repetition indices
#[derive(Clone, Debug)]
pub struct FileReaderOptions {
    pub decoder_config: DecoderConfig,
    /// Size of chunks when reading large pages. Pages larger than this
    /// will be read in multiple chunks to control memory usage.
    /// Default: 8MB (DEFAULT_READ_CHUNK_SIZE)
    pub read_chunk_size: u64,
    /// If set, the reader will produce batches whose total size in bytes
    /// is approximately this value. The row-based `batch_size` remains an
    /// independent upper bound, and the limit reached first determines the batch size.
    ///
    /// This can be set at the dataset level (via `ReadParams::file_reader_options`)
    /// to provide a default for all scans, or at the scanner level (via
    /// `Scanner::batch_size_bytes`) to override per scan.
    pub batch_size_bytes: Option<u64>,
}

impl Default for FileReaderOptions {
    fn default() -> Self {
        Self {
            decoder_config: DecoderConfig::default(),
            read_chunk_size: DEFAULT_READ_CHUNK_SIZE,
            batch_size_bytes: None,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedProjection {
    pub column_infos: Vec<Arc<ColumnInfo>>,
    pub decoder_projection: ReaderProjection,
}

#[derive(Debug, Clone)]
pub(crate) enum FileMetadataProvider {
    Full(Arc<CachedFileMetadata>),
    Indexed(Arc<FileMetadataIndex>),
}

/// Executable projection behavior selected by an exact file-version module.
///
/// The shared reader invokes this behavior but never interprets a version or
/// accepted-grammar profile.
#[async_trait]
pub(crate) trait ReadProjection: Debug + Send + Sync {
    fn validate_indexed(
        &self,
        projection: &ReaderProjection,
        metadata_index: &FileMetadataIndex,
    ) -> Result<()>;

    fn indexed_column_decoder(&self) -> Option<structural::DecodeColumn> {
        None
    }

    fn read_length(&self, prepared: &PreparedProjection) -> Result<u64>;

    async fn prepare(
        &self,
        metadata_provider: &FileMetadataProvider,
        projection: &ReaderProjection,
        io: &Arc<dyn EncodingsIo>,
        cache: &Arc<LanceCache>,
    ) -> Result<(PreparedProjection, u64)>;
}

const MAX_CACHED_PROJECTIONS: usize = 16;

#[derive(Debug)]
struct CachedProjectionPlan {
    projection: ReaderProjection,
    prepared: PreparedProjection,
    read_len: u64,
    output_schema: Option<Arc<ArrowSchema>>,
    arrow_schema: Arc<ArrowSchema>,
    /// Pre-built reusable structural scheduler for v2.1+ structural/planar files.
    /// `None` for legacy v2.0 files.
    scheduler: Option<Arc<ReusableStructuralScheduler>>,
    /// Lazily computed exact-aligned single-page index for `O(cols * log(pages))`
    /// single-GET range reads (`None` for nested/Blob/v2.0 projections).
    single_get_index: OnceLock<Option<single_get::SingleGetIndex>>,
}

impl CachedProjectionPlan {
    fn single_get_index(&self) -> Option<&single_get::SingleGetIndex> {
        self.single_get_index
            .get_or_init(|| {
                if self.output_schema.is_none() && self.scheduler.is_some() {
                    single_get::SingleGetIndex::try_build(
                        &self.prepared.decoder_projection.schema,
                        &self.prepared.column_infos,
                        &self.prepared.decoder_projection.column_indices,
                        self.read_len,
                    )
                } else {
                    None
                }
            })
            .as_ref()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct DecodeEngine {
    pub scheduler: Arc<dyn EncodingsIo>,
    pub base_projection: ReaderProjection,
    pub metadata_provider: FileMetadataProvider,
    pub read_projection: Arc<dyn ReadProjection>,
    pub decoder_plugins: Arc<DecoderPlugins>,
    pub cache: Arc<LanceCache>,
    pub options: FileReaderOptions,
    /// Shared per-file pool of lazily initialized page schedulers reused across
    /// all projections and reads on this reader.
    page_pool: Arc<StructuralPageSchedulerPool>,
    /// Lazily cached plan for `base_projection` (lock-free fast path).
    base_plan: Arc<OnceLock<Arc<CachedProjectionPlan>>>,
    /// Bounded cache of non-base projection plans keyed by structural
    /// `ReaderProjection` equality.
    projection_plans: Arc<RwLock<Vec<Arc<CachedProjectionPlan>>>>,
}

/// A projection-scoped reader for a current-format Lance file.
///
/// This reader fixes a base projection at construction time. All later reads
/// must stay within that projection, which lets the reader load only the column
/// metadata needed by the base projection when opening from a [`FileMetadataIndex`].
/// It intentionally does not expose APIs that require synchronous access to full
/// file metadata.
#[derive(Debug, Clone)]
pub struct ProjectedFileReader {
    core: DecodeEngine,
}

/// A current-format Lance file reader backed by fully decoded metadata.
#[derive(Debug, Clone)]
pub struct FileReader {
    pub(crate) core: DecodeEngine,
    pub(crate) metadata: Arc<CachedFileMetadata>,
}

pub(crate) fn tasks_to_record_batch_stream_with_schema(
    arrow_schema: Arc<ArrowSchema>,
    tasks: Pin<Box<dyn Stream<Item = ReadBatchTask> + Send>>,
    batch_readahead: u32,
) -> Pin<Box<dyn RecordBatchStream>> {
    let batches = tasks
        .map(|task| task.task)
        .buffered(batch_readahead as usize)
        .boxed();
    Box::pin(RecordBatchStreamAdapter::new(arrow_schema, batches))
}

pub(crate) enum RawFileMetadataOpen {
    Legacy {
        major_version: u16,
        minor_version: u16,
    },
    Current {
        version: ConcreteFileVersion,
        metadata: RawFileMetadata,
    },
}

pub(crate) struct RawFileMetadata {
    pub file_schema: Arc<Schema>,
    pub column_metadatas: Vec<pbfile::ColumnMetadata>,
    pub num_rows: u64,
    pub file_buffers: Vec<BufferDescriptor>,
    pub num_data_bytes: u64,
    pub num_column_metadata_bytes: u64,
    pub num_global_buffer_bytes: u64,
    pub num_footer_bytes: u64,
    pub footer: Footer,
    pub file_size_bytes: u64,
    pub retained_global_buffers: BTreeMap<u32, Bytes>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Footer {
    #[allow(dead_code)]
    pub column_meta_start: u64,
    // We don't use this today because we always load metadata for every column
    // and don't yet support "metadata projection"
    #[allow(dead_code)]
    pub column_meta_offsets_start: u64,
    pub global_buff_offsets_start: u64,
    pub num_global_buffers: u32,
    pub num_columns: u32,
    pub major_version: u16,
    pub minor_version: u16,
}

/// Size in bytes of the current-format file footer, excluding metadata tables.
pub const FOOTER_LEN: usize = 40;

// The reader combines a projection's columns into rectangular batches, so they
// must all have the same length.  Returns that common length, or a descriptive
// error (naming each column's length) when they differ. Ordinary files always
// pass; only files written with `FileWriter::write_column` whose columns ended up
// unequal can fail, and those must be read separately.
pub(crate) fn normalize_dense_page_rows(encoded_rows: u64, row_scale: u64) -> Result<u64> {
    if row_scale == 0 || !encoded_rows.is_multiple_of(row_scale) {
        return Err(Error::invalid_input(format!(
            "dense page row count {encoded_rows} is not divisible by fixed-size-list row scale {row_scale}"
        )));
    }
    Ok(encoded_rows / row_scale)
}

pub(crate) fn normalized_column_num_rows(info: &ColumnInfo, dense_row_scale: u64) -> Result<u64> {
    info.page_infos.iter().try_fold(0_u64, |rows, page| {
        // Sparse planar pages carry their row scale in the page layout. Stable
        // structural pages and dense planar pages use the projection's scale.
        let page_rows = match &page.encoding {
            PageEncoding::Structural(_) => {
                normalize_dense_page_rows(page.num_rows, dense_row_scale)?
            }
            PageEncoding::Planar(layout) => match layout.sparse() {
                Some(sparse) => sparse.row_count_and_scale(page.num_rows)?.0,
                None => normalize_dense_page_rows(page.num_rows, dense_row_scale)?,
            },
            _ => page.num_rows,
        };
        rows.checked_add(page_rows)
            .ok_or_else(|| Error::invalid_input_source("Column row count overflows u64".into()))
    })
}

pub(crate) fn verify_uniform_lengths(field_lengths: &[(&str, u64)]) -> Result<u64> {
    let first = field_lengths.first().map_or(0, |&(_, len)| len);
    if field_lengths.iter().all(|&(_, len)| len == first) {
        return Ok(first);
    }
    let columns = field_lengths
        .iter()
        .map(|(name, len)| format!("{name}={len}"))
        .collect::<Vec<_>>()
        .join(", ");
    Err(Error::invalid_input(format!(
        "cannot read columns of differing lengths together ({columns}); \
         read each column (or equal-length group) separately"
    )))
}

fn descriptor_child_matches(field: &Field, expected: &Field) -> bool {
    field.id == -1
        && field.parent_id == -1
        && field.name == expected.name
        && field.logical_type == expected.logical_type
        && field.children.is_empty()
}

/// A Blob v2 descriptor struct whose children were split off by the footer
/// reconstruction. Legacy Blob v1 columns are stored as plain binary fields,
/// so the struct type check keeps them from receiving Blob v2 children.
fn is_childless_blob_v2_descriptor(field: &Field) -> bool {
    field.is_blob()
        && field.children.is_empty()
        && field.logical_type == BLOB_V2_DESC_LANCE_FIELD.logical_type
}

fn attach_blob_descriptor_children(
    fields: &mut [Field],
    descriptor_children: &mut VecDeque<Vec<Field>>,
) {
    for field in fields {
        if is_childless_blob_v2_descriptor(field) {
            if let Some(children) = descriptor_children.pop_front() {
                field.children = children;
            }
        } else {
            attach_blob_descriptor_children(&mut field.children, descriptor_children);
        }
    }
}

/// Blob descriptor children historically use anonymous field IDs in the file
/// descriptor. Reconstruct their tree shape before applying ordinary schema
/// projection rules. This interprets the existing footer representation and
/// does not add persisted metadata or alter the file grammar.
///
/// The function is idempotent: a schema whose Blob fields already have
/// children is returned unchanged. It takes ownership so decoding a footer
/// does not clone a schema that is about to be wrapped in an `Arc` anyway.
pub(crate) fn normalize_blob_footer_schema(mut schema: Schema) -> Schema {
    let expected = &BLOB_V2_DESC_LANCE_FIELD.children;
    let missing_descriptor_count = schema
        .fields_pre_order()
        .filter(|field| is_childless_blob_v2_descriptor(field))
        .count();
    if missing_descriptor_count == 0 {
        return schema;
    }
    let mut descriptor_children = VecDeque::with_capacity(missing_descriptor_count);
    let mut field_index = 0;
    while descriptor_children.len() < missing_descriptor_count
        && field_index + expected.len() <= schema.fields.len()
    {
        if schema.fields[field_index..field_index + expected.len()]
            .iter()
            .zip(expected)
            .all(|(field, expected)| descriptor_child_matches(field, expected))
        {
            descriptor_children.push_back(
                schema
                    .fields
                    .drain(field_index..field_index + expected.len())
                    .collect(),
            );
        } else {
            field_index += 1;
        }
    }
    attach_blob_descriptor_children(&mut schema.fields, &mut descriptor_children);
    schema
}

impl FileReader {
    pub fn with_scheduler(&self, scheduler: Arc<dyn EncodingsIo>) -> Self {
        Self {
            core: self.core.with_scheduler(scheduler),
            metadata: self.metadata.clone(),
        }
    }

    /// Returns a clone of this reader whose I/O is additionally recorded into
    /// `stats`, on top of the scheduler's global accounting.
    ///
    /// All cached metadata is shared with `self`, so no file is re-opened and
    /// only a few `Arc` clones are performed.  If the underlying I/O service
    /// does not support per-scope statistics (e.g. an in-memory scheduler), the
    /// returned reader is an ordinary, uninstrumented clone.
    pub fn with_io_stats(
        &self,
        stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> Self {
        match self.core.scheduler.with_io_stats(stats) {
            Some(scheduler) => self.with_scheduler(scheduler),
            None => self.clone(),
        }
    }

    /// Returns a clone of this reader whose I/O merges requested byte ranges
    /// that are at most `gap` bytes apart into one request, instead of those
    /// within the object store's block size.
    ///
    /// Each range is cut back out of the merged request and decoded as
    /// before, so reads return the same data at every gap; a wider gap reads
    /// the bytes between the ranges too, in fewer requests. All cached
    /// metadata is shared with `self`. If the underlying I/O service does not
    /// coalesce requests (e.g. an in-memory scheduler), the returned reader is
    /// an ordinary clone.
    pub fn with_coalesce_gap(&self, gap: u64) -> Self {
        match self.core.scheduler.with_coalesce_gap(gap) {
            Some(scheduler) => self.with_scheduler(scheduler),
            None => self.clone(),
        }
    }

    /// Returns a clone of this reader whose I/O turns the byte ranges of each
    /// request into the reads `planner` plans (see
    /// [`lance_core::utils::request_planner`]), instead of merging ranges
    /// within the object store's block size.
    ///
    /// Reads return the same data as before; only the number and size of
    /// the requests change. All cached metadata is shared with `self`. If the
    /// underlying I/O service does not coalesce requests (e.g. an in-memory
    /// scheduler), the returned reader is an ordinary clone.
    pub fn with_request_planner(
        &self,
        planner: Arc<lance_core::utils::request_planner::RequestPlanner>,
    ) -> Self {
        match self.core.scheduler.with_request_planner(planner) {
            Some(scheduler) => self.with_scheduler(scheduler),
            None => self.clone(),
        }
    }

    pub fn num_rows(&self) -> u64 {
        self.core.num_rows()
    }

    /// The number of rows stored in a single physical column.
    ///
    /// For ordinary (rectangular) files every column has the same length, equal
    /// to [`num_rows`](Self::num_rows). Files written with
    /// [`FileWriter::write_column`](crate::writer::FileWriter::write_column)
    /// may have columns of differing lengths; this returns the length of one
    /// such column, derived by summing its pages' row counts. Errors if
    /// `column_index` is out of bounds.
    pub fn column_num_rows(&self, column_index: usize) -> Result<u64> {
        let column = self
            .metadata
            .column_metadatas
            .get(column_index)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "column index {} is out of bounds (file has {} columns)",
                    column_index,
                    self.metadata.column_metadatas.len()
                ))
            })?;
        Ok(column.pages.iter().map(|page| page.length).sum())
    }

    pub fn metadata(&self) -> &Arc<CachedFileMetadata> {
        &self.metadata
    }

    fn statistics_from_column_metadata(
        column_metadatas: &[pbfile::ColumnMetadata],
    ) -> FileStatistics {
        let column_stats = column_metadatas
            .iter()
            .map(|col_metadata| {
                let num_pages = col_metadata.pages.len();
                let size_bytes = col_metadata
                    .pages
                    .iter()
                    .map(|page| page.buffer_sizes.iter().sum::<u64>())
                    .sum::<u64>();
                ColumnStatistics {
                    num_pages,
                    size_bytes,
                }
            })
            .collect();

        FileStatistics {
            columns: column_stats,
        }
    }

    pub fn file_statistics(&self) -> FileStatistics {
        Self::statistics_from_column_metadata(&self.metadata().column_metadatas)
    }

    pub async fn read_global_buffer(&self, index: u32) -> Result<Bytes> {
        self.core.read_global_buffer(index).await
    }

    async fn read_tail(scheduler: &FileScheduler) -> Result<(Bytes, u64)> {
        let file_size = scheduler.reader().size_u64().await?;
        if file_size == 0 {
            return Err(Error::corrupt_file(
                scheduler.reader().path().clone(),
                "Invalid format: data file is empty",
            ));
        }
        let read_size = scheduler.metadata_read_size();
        if read_size < FOOTER_LEN {
            return Err(Error::invalid_input(format!(
                "metadata read size {read_size} is smaller than the {FOOTER_LEN}-byte footer"
            )));
        }
        let begin = file_size.saturating_sub(read_size as u64);
        let range = begin..file_size;
        let tail_bytes = match scheduler.try_submit_single_range_sync(&range) {
            Some(res) => res?,
            None => chunked_read::read_range_chunked_scheduler(scheduler, range, 0).await?,
        };
        scheduler.observe_file_tail(file_size, &tail_bytes);
        Ok((tail_bytes, file_size))
    }

    async fn read_range_from_tail_or_scheduler(
        tail_bytes: &Bytes,
        tail_offset: u64,
        scheduler: &FileScheduler,
        range: Range<u64>,
    ) -> Result<Bytes> {
        if range.start > range.end {
            return Err(Error::corrupt_file_named(
                "footer",
                format!(
                    "Invalid byte range {}..{}: start is after end",
                    range.start, range.end
                ),
            ));
        }
        let tail_end = tail_offset + tail_bytes.len() as u64;
        if range.start >= tail_offset && range.end <= tail_end {
            let rel_start = (range.start - tail_offset) as usize;
            let rel_end = (range.end - tail_offset) as usize;
            Ok(tail_bytes.slice(rel_start..rel_end))
        } else {
            chunked_read::read_range_chunked_scheduler(scheduler, range, 0).await
        }
    }

    fn retained_global_buffers_from_tail(
        gbo_table: &[BufferDescriptor],
        tail_bytes: &Bytes,
        tail_offset: u64,
        file_len: u64,
    ) -> Result<BTreeMap<u32, Bytes>> {
        let tail_end = tail_offset
            .checked_add(tail_bytes.len() as u64)
            .ok_or_else(|| Error::invalid_input_source("Tail byte range overflows".into()))?;
        let mut retained_buffers = BTreeMap::new();
        for (index, buffer) in gbo_table.iter().enumerate().skip(1) {
            let range = buffer.checked_range(index, file_len)?;
            if range.start >= tail_offset && range.end <= tail_end {
                let rel_start = (range.start - tail_offset) as usize;
                let rel_end = (range.end - tail_offset) as usize;
                let bytes = Bytes::copy_from_slice(&tail_bytes[rel_start..rel_end]);
                retained_buffers.insert(index as u32, bytes);
            }
        }
        Ok(retained_buffers)
    }

    fn retained_column_metadata_from_tail(
        footer: &Footer,
        tail_bytes: &Bytes,
        tail_offset: u64,
    ) -> Option<(u64, Bytes)> {
        let start = footer.column_meta_start.max(tail_offset);
        let end = footer.column_meta_offsets_start;
        if start >= end || end > tail_offset + tail_bytes.len() as u64 {
            return None;
        }
        let rel_start = (start - tail_offset) as usize;
        let rel_end = (end - tail_offset) as usize;
        // Copied rather than sliced so the cached index does not pin the whole tail
        // buffer, as `retained_global_buffers_from_tail` does.
        Some((
            start,
            Bytes::copy_from_slice(&tail_bytes[rel_start..rel_end]),
        ))
    }

    // Checks to make sure the footer is written correctly and returns the
    // position of the file descriptor (which comes from the footer)
    pub(crate) fn decode_footer(footer_bytes: &Bytes) -> Result<Footer> {
        let len = footer_bytes.len();
        if len < FOOTER_LEN {
            return Err(Error::invalid_input(format!(
                "does not have sufficient data, len: {}, bytes: {:?}",
                len, footer_bytes
            )));
        }
        let mut cursor = Cursor::new(footer_bytes.slice(len - FOOTER_LEN..));

        let column_meta_start = cursor.read_u64::<LittleEndian>()?;
        let column_meta_offsets_start = cursor.read_u64::<LittleEndian>()?;
        let global_buff_offsets_start = cursor.read_u64::<LittleEndian>()?;
        let num_global_buffers = cursor.read_u32::<LittleEndian>()?;
        let num_columns = cursor.read_u32::<LittleEndian>()?;
        let major_version = cursor.read_u16::<LittleEndian>()?;
        let minor_version = cursor.read_u16::<LittleEndian>()?;

        let magic_bytes = footer_bytes.slice(len - 4..);
        if magic_bytes.as_ref() != MAGIC {
            return Err(Error::invalid_input(format!(
                "file does not appear to be a Lance file (invalid magic: {:?}, expected {:?})",
                magic_bytes.as_ref(),
                MAGIC
            )));
        }
        Ok(Footer {
            column_meta_start,
            column_meta_offsets_start,
            global_buff_offsets_start,
            num_global_buffers,
            num_columns,
            major_version,
            minor_version,
        })
    }

    /// Validates the footer offsets against each other and the file length.
    ///
    /// A footer is read from the file, so none of its offsets can be trusted.  A valid
    /// file lays out `[data][column metadata][CMO table][GBO table][footer]`.
    pub(crate) fn validate_footer(footer: &Footer, file_len: u64) -> Result<()> {
        if footer.column_meta_start > footer.column_meta_offsets_start {
            return Err(Error::corrupt_file_named(
                "footer",
                format!(
                    "Column metadata start {} is after the column metadata offsets table start {}",
                    footer.column_meta_start, footer.column_meta_offsets_start
                ),
            ));
        }
        if footer.column_meta_offsets_start > footer.global_buff_offsets_start {
            return Err(Error::corrupt_file_named(
                "footer",
                format!(
                    "Column metadata offsets table start {} is after the global buffer offsets table start {}",
                    footer.column_meta_offsets_start, footer.global_buff_offsets_start
                ),
            ));
        }
        if footer.global_buff_offsets_start > file_len {
            return Err(Error::corrupt_file_named(
                "footer",
                format!(
                    "Global buffer offsets table start {} is beyond the file size {}",
                    footer.global_buff_offsets_start, file_len
                ),
            ));
        }
        Ok(())
    }

    fn current_file_version(footer: &Footer) -> Result<ConcreteFileVersion> {
        let version =
            ConcreteFileVersion::from_footer_numbers(footer.major_version, footer.minor_version)?;
        match version {
            ConcreteFileVersion::V1 => Err(Error::version_conflict(
                "Attempt to use the lance v2 reader to read a legacy file".to_string(),
                footer.major_version,
                footer.minor_version,
            )),
            ConcreteFileVersion::V2_0
            | ConcreteFileVersion::V2_1
            | ConcreteFileVersion::V2_2
            | ConcreteFileVersion::V2_3 => Ok(version),
        }
    }

    // TODO: Once we have coalesced I/O we should only read the column metadatas that we need
    fn read_all_column_metadata(
        column_metadata_bytes: Bytes,
        footer: &Footer,
    ) -> Result<Vec<pbfile::ColumnMetadata>> {
        // cmo == column_metadata_offsets
        let cmo_table_size = 16 * footer.num_columns as usize;
        if column_metadata_bytes.len() < cmo_table_size {
            return Err(Error::invalid_input(format!(
                "column metadata region has {} bytes but CMO table needs {} bytes for {} columns",
                column_metadata_bytes.len(),
                cmo_table_size,
                footer.num_columns
            )));
        }
        let cmo_table = column_metadata_bytes.slice(column_metadata_bytes.len() - cmo_table_size..);
        Self::decode_column_metadata_from_parts(&column_metadata_bytes, cmo_table, footer)
    }

    pub(crate) fn decode_column_metadata_from_parts(
        column_metadata_bytes: &[u8],
        cmo_table: Bytes,
        footer: &Footer,
    ) -> Result<Vec<pbfile::ColumnMetadata>> {
        let column_metadata_start = footer.column_meta_start;
        let column_metadata_offsets = Self::decode_cmo_table(cmo_table, footer)?;

        column_metadata_offsets
            .iter()
            .map(|(position, length)| {
                let normalized_position =
                    usize::try_from(*position - column_metadata_start).map_err(|_| {
                        Error::corrupt_file_named(
                            "column_metadata",
                            "Column metadata position exceeds usize::MAX",
                        )
                    })?;
                let normalized_len = usize::try_from(*length).map_err(|_| {
                    Error::corrupt_file_named(
                        "column_metadata",
                        "Column metadata length exceeds usize::MAX",
                    )
                })?;
                let normalized_end = normalized_position
                    .checked_add(normalized_len)
                    .ok_or_else(|| {
                        Error::corrupt_file_named(
                            "column_metadata",
                            "Column metadata end overflows usize",
                        )
                    })?;
                if normalized_end > column_metadata_bytes.len() {
                    return Err(Error::corrupt_file_named(
                        "column_metadata",
                        format!(
                            "Column metadata range {normalized_position}..{normalized_end} is outside the {} bytes of column metadata",
                            column_metadata_bytes.len()
                        ),
                    ));
                }
                Ok(pbfile::ColumnMetadata::decode(
                    &column_metadata_bytes[normalized_position..normalized_end],
                )?)
            })
            .collect::<Result<Vec<_>>>()
    }

    pub(crate) fn decode_cmo_table(cmo_table: Bytes, footer: &Footer) -> Result<Arc<[(u64, u64)]>> {
        let expected_size = 16 * footer.num_columns as usize;
        if cmo_table.len() != expected_size {
            return Err(Error::invalid_input(format!(
                "column metadata offset table has {} bytes but expected {} bytes for {} columns",
                cmo_table.len(),
                expected_size,
                footer.num_columns
            )));
        }

        let mut offsets = Vec::with_capacity(footer.num_columns as usize);
        for col_idx in 0..footer.num_columns {
            let offset = (col_idx * 16) as usize;
            let position = LittleEndian::read_u64(&cmo_table[offset..offset + 8]);
            let length = LittleEndian::read_u64(&cmo_table[offset + 8..offset + 16]);
            let end = position.checked_add(length).ok_or_else(|| {
                Error::invalid_input(format!(
                    "column metadata range overflows for column index {}, position={}, length={}",
                    col_idx, position, length
                ))
            })?;
            if position < footer.column_meta_start || end > footer.column_meta_offsets_start {
                return Err(Error::invalid_input(format!(
                    "column metadata range for column index {} is outside metadata region: position={}, length={}, metadata_start={}, cmo_start={}",
                    col_idx,
                    position,
                    length,
                    footer.column_meta_start,
                    footer.column_meta_offsets_start
                )));
            }
            offsets.push((position, length));
        }

        Ok(Arc::from(offsets))
    }

    async fn optimistic_tail_read(
        data: &Bytes,
        start_pos: u64,
        scheduler: &FileScheduler,
        file_len: u64,
    ) -> Result<Bytes> {
        let num_bytes_needed = file_len.checked_sub(start_pos).ok_or_else(|| {
            Error::invalid_input_source(
                format!(
                    "Tail read position {} is outside file of size {}",
                    start_pos, file_len
                )
                .into(),
            )
        })?;
        let num_bytes_needed = isize::try_from(num_bytes_needed).map_err(|_| {
            Error::invalid_input(format!(
                "File tail {start_pos}..{file_len} exceeds the maximum buffer size"
            ))
        })? as usize;
        if data.len() >= num_bytes_needed {
            Ok(data.slice((data.len() - num_bytes_needed)..))
        } else {
            let missing_range = start_pos..file_len - data.len() as u64;
            let missing_bytes = match scheduler.try_submit_single_range_sync(&missing_range) {
                Some(res) => res?,
                None => {
                    chunked_read::read_range_chunked_scheduler(scheduler, missing_range, 0).await?
                }
            };
            let mut combined = BytesMut::with_capacity(num_bytes_needed);
            // `extend` with a `Bytes` iterator copies one byte at a time.
            combined.extend_from_slice(&missing_bytes);
            combined.extend_from_slice(data);
            Ok(combined.freeze())
        }
    }

    pub(crate) fn do_decode_gbo_table(
        gbo_bytes: &Bytes,
        footer: &Footer,
    ) -> Result<Vec<BufferDescriptor>> {
        let mut global_bufs_cursor = Cursor::new(gbo_bytes);

        let expected_bytes = (footer.num_global_buffers as usize)
            .checked_mul(16)
            .ok_or_else(|| {
                Error::corrupt_file_named(
                    "footer",
                    format!(
                        "Global buffer count {} overflows the table size",
                        footer.num_global_buffers
                    ),
                )
            })?;
        if gbo_bytes.len() < expected_bytes {
            return Err(Error::corrupt_file_named(
                "footer",
                format!(
                    "Global buffer offsets table has {} bytes but {} buffers need {} bytes",
                    gbo_bytes.len(),
                    footer.num_global_buffers,
                    expected_bytes
                ),
            ));
        }

        let mut global_buffers = Vec::with_capacity(footer.num_global_buffers as usize);
        for _ in 0..footer.num_global_buffers {
            let buf_pos = global_bufs_cursor.read_u64::<LittleEndian>()?;
            let buf_size = global_bufs_cursor.read_u64::<LittleEndian>()?;
            global_buffers.push(BufferDescriptor {
                position: buf_pos,
                size: buf_size,
            });
        }

        Ok(global_buffers)
    }

    pub(crate) fn validate_gbo_table(
        gbo_table: &[BufferDescriptor],
        file_len: u64,
        version: ConcreteFileVersion,
    ) -> Result<()> {
        versions::validate_global_buffers(version, gbo_table)?;
        for (buffer_index, buffer) in gbo_table.iter().enumerate() {
            buffer.checked_range(buffer_index, file_len)?;
        }
        Ok(())
    }

    async fn decode_gbo_table(
        tail_bytes: &Bytes,
        file_len: u64,
        scheduler: &FileScheduler,
        footer: &Footer,
        version: ConcreteFileVersion,
    ) -> Result<Vec<BufferDescriptor>> {
        // This could, in theory, trigger another IOP but the GBO table should never be large
        // enough for that to happen
        let gbo_bytes = Self::optimistic_tail_read(
            tail_bytes,
            footer.global_buff_offsets_start,
            scheduler,
            file_len,
        )
        .await?;
        let gbo_table = Self::do_decode_gbo_table(&gbo_bytes, footer)?;
        Self::validate_gbo_table(&gbo_table, file_len, version)?;
        Ok(gbo_table)
    }

    pub(crate) fn decode_schema(
        schema_bytes: Bytes,
        version: ConcreteFileVersion,
    ) -> Result<(u64, lance_core::datatypes::Schema)> {
        let file_descriptor = pb::FileDescriptor::decode(schema_bytes)?;
        let pb_schema = file_descriptor.schema.ok_or_else(|| {
            Error::corrupt_file_named("file_descriptor", "File descriptor is missing its schema")
        })?;
        let num_rows = file_descriptor.length;
        let fields_with_meta = FieldsWithMeta {
            fields: Fields(pb_schema.fields),
            metadata: pb_schema.metadata,
        };
        let schema = normalize_blob_footer_schema(Schema::try_from(fields_with_meta)?);
        if let Some(message) = Self::decimal32_and_decimal64_violation(&schema, version) {
            return Err(Error::corrupt_file_named("file_descriptor", message));
        }
        Ok((num_rows, schema))
    }

    /// The schema spec makes a file below version 2.3 whose schema holds a
    /// `decimal:32` or `decimal:64` field, at any depth, invalid. Returns the error
    /// message for such a file, so each caller can name the file it knows about.
    fn decimal32_and_decimal64_violation(
        schema: &Schema,
        version: ConcreteFileVersion,
    ) -> Option<String> {
        match version {
            ConcreteFileVersion::V2_3 => None,
            ConcreteFileVersion::V1
            | ConcreteFileVersion::V2_0
            | ConcreteFileVersion::V2_1
            | ConcreteFileVersion::V2_2 => first_decimal32_or_decimal64_field(schema).map(|field| {
                format!(
                    "File version {version} has field '{}' of logical type '{}', which requires \
                     file version 2.3 or later",
                    field.name,
                    field.logical_type.as_str()
                )
            }),
        }
    }

    pub(crate) async fn read_raw_metadata_for_dispatch(
        scheduler: &FileScheduler,
    ) -> Result<RawFileMetadataOpen> {
        let (tail_bytes, file_len) = Self::read_tail(scheduler).await?;
        let tail_offset = file_len - tail_bytes.len() as u64;
        let footer = Self::decode_footer(&tail_bytes).map_err(|error| {
            Error::corrupt_file(scheduler.reader().path().clone(), error.to_string())
        })?;
        let version =
            ConcreteFileVersion::from_footer_numbers(footer.major_version, footer.minor_version)?;
        if version == ConcreteFileVersion::V1 {
            return Ok(RawFileMetadataOpen::Legacy {
                major_version: footer.major_version,
                minor_version: footer.minor_version,
            });
        }
        Self::validate_footer(&footer, file_len)?;

        let gbo_table =
            Self::decode_gbo_table(&tail_bytes, file_len, scheduler, &footer, version).await?;
        if gbo_table.is_empty() {
            return Err(Error::internal(
                "File did not contain any global buffers, schema expected".to_string(),
            ));
        }
        let schema_start = gbo_table[0].position;
        let schema_size = gbo_table[0].size;
        let num_footer_bytes = file_len.checked_sub(schema_start).ok_or_else(|| {
            Error::invalid_input_source(
                format!(
                    "Schema position {} is outside file of size {}",
                    schema_start, file_len
                )
                .into(),
            )
        })?;
        let all_metadata_bytes =
            Self::optimistic_tail_read(&tail_bytes, schema_start, scheduler, file_len).await?;
        let schema_size = usize::try_from(schema_size).map_err(|_| {
            Error::corrupt_file_named(
                "footer",
                format!("Schema buffer size {schema_size} is too large"),
            )
        })?;
        if schema_size > all_metadata_bytes.len() {
            return Err(Error::corrupt_file_named(
                "footer",
                format!(
                    "Schema buffer of {schema_size} bytes at {schema_start} extends beyond the file"
                ),
            ));
        }
        let schema_bytes = all_metadata_bytes.slice(0..schema_size);
        let (num_rows, schema) = Self::decode_schema(schema_bytes, version)?;

        if footer.column_meta_start < schema_start {
            return Err(Error::corrupt_file_named(
                "footer",
                format!(
                    "Column metadata start {} precedes the schema at {}",
                    footer.column_meta_start, schema_start
                ),
            ));
        }
        let column_metadata_start = usize::try_from(footer.column_meta_start - schema_start)
            .map_err(|_| {
                Error::corrupt_file_named("footer", "Column metadata start is too large")
            })?;
        let column_metadata_end = usize::try_from(footer.global_buff_offsets_start - schema_start)
            .map_err(|_| Error::corrupt_file_named("footer", "Column metadata end is too large"))?;
        if column_metadata_start > column_metadata_end
            || column_metadata_end > all_metadata_bytes.len()
        {
            return Err(Error::corrupt_file_named(
                "footer",
                format!(
                    "Column metadata region {column_metadata_start}..{column_metadata_end} is outside the {} bytes after the schema",
                    all_metadata_bytes.len()
                ),
            ));
        }
        let column_metadata_bytes =
            all_metadata_bytes.slice(column_metadata_start..column_metadata_end);
        let column_metadatas = Self::read_all_column_metadata(column_metadata_bytes, &footer)?;

        let num_global_buffer_bytes = gbo_table
            .iter()
            .fold(0u64, |total, buf| total.saturating_add(buf.size));
        let num_data_bytes = footer
            .column_meta_start
            .saturating_sub(num_global_buffer_bytes);
        let num_column_metadata_bytes = footer
            .global_buff_offsets_start
            .saturating_sub(footer.column_meta_start);
        // The tail read above already pulled in any global buffer that lives within
        // the captured window. Copy those user buffers (index >= 1; the schema at 0
        // is decoded above and never fetched via read_global_buffer) out of the tail
        // so read_global_buffer can serve them without I/O. We copy rather than slice
        // so the much larger tail allocation can be released once decoding is done.
        let retained_global_buffers = Self::retained_global_buffers_from_tail(
            &gbo_table,
            &tail_bytes,
            tail_offset,
            file_len,
        )?;

        Ok(RawFileMetadataOpen::Current {
            version,
            metadata: RawFileMetadata {
                file_schema: Arc::new(schema),
                column_metadatas,
                num_rows,
                file_buffers: gbo_table,
                num_data_bytes,
                num_column_metadata_bytes,
                num_global_buffer_bytes,
                num_footer_bytes,
                footer,
                file_size_bytes: file_len,
                retained_global_buffers,
            },
        })
    }

    async fn read_schema_buffer(
        scheduler: &FileScheduler,
        tail: &Bytes,
        file_len: u64,
        buffer: &BufferDescriptor,
        version: ConcreteFileVersion,
    ) -> Result<(u64, Schema)> {
        let bytes = Self::read_range_from_tail_or_scheduler(
            tail,
            file_len - tail.len() as u64,
            scheduler,
            buffer.checked_range(0, file_len)?,
        )
        .await?;
        Self::decode_schema(bytes, version)
    }

    async fn read_current_footer(
        scheduler: &FileScheduler,
        tail: &Bytes,
        file_len: u64,
    ) -> Result<(Footer, ConcreteFileVersion, Vec<BufferDescriptor>)> {
        let footer = Self::decode_footer(tail).map_err(|error| {
            Error::corrupt_file(scheduler.reader().path().clone(), error.to_string())
        })?;
        let version = Self::current_file_version(&footer)?;
        Self::validate_footer(&footer, file_len)?;
        let buffers = Self::decode_gbo_table(tail, file_len, scheduler, &footer, version).await?;
        if buffers.is_empty() {
            return Err(Error::internal(
                "File did not contain any global buffers, schema expected".to_string(),
            ));
        }
        Ok((footer, version, buffers))
    }

    /// Reads only the file schema, without loading column metadata or user global
    /// buffers. Returns a version conflict for a legacy file.
    pub async fn read_schema(scheduler: &FileScheduler) -> Result<Schema> {
        Ok(Self::read_schema_and_global_buffers(scheduler).await?.0)
    }

    /// Reads the schema and the validated locations of the global buffers in one
    /// footer lookup. A caller can range-read part of a buffer without opening
    /// the file's columns. Buffer zero describes the schema itself.
    pub async fn read_schema_and_global_buffers(
        scheduler: &FileScheduler,
    ) -> Result<(Schema, Vec<BufferDescriptor>)> {
        let (tail, file_len) = Self::read_tail(scheduler).await?;
        // A short legacy file may not even have room for a current-format footer.
        if tail.len() < FOOTER_LEN
            && tail.ends_with(MAGIC)
            && let (0, minor @ 0..=2) = lance_io::utils::read_version(&tail)?
        {
            return Err(Error::version_conflict(
                "Cannot read a legacy file schema with the current-format reader".to_string(),
                0,
                minor,
            ));
        }
        let (_, version, buffers) = Self::read_current_footer(scheduler, &tail, file_len).await?;
        let (_, schema) =
            Self::read_schema_buffer(scheduler, &tail, file_len, &buffers[0], version).await?;
        Ok((schema, buffers))
    }

    async fn read_raw_metadata_index_with_known_schema(
        scheduler: &FileScheduler,
        known_schema: Option<(Arc<Schema>, u64)>,
    ) -> Result<FileMetadataIndex> {
        let (tail_bytes, file_len) = Self::read_tail(scheduler).await?;
        let tail_offset = file_len - tail_bytes.len() as u64;
        let (footer, file_version, gbo_table) =
            Self::read_current_footer(scheduler, &tail_bytes, file_len).await?;
        let has_stored_schema = known_schema.is_none();
        let (file_schema, num_rows) = match known_schema {
            Some((file_schema, num_rows)) => {
                // The caller's schema skips the file's descriptor, so apply the
                // same file version rule `decode_schema` applies to it.
                if let Some(message) =
                    Self::decimal32_and_decimal64_violation(&file_schema, file_version)
                {
                    return Err(Error::corrupt_file(
                        scheduler.reader().path().clone(),
                        message,
                    ));
                }
                (file_schema, num_rows)
            }
            None => {
                let (num_rows, schema) = Self::read_schema_buffer(
                    scheduler,
                    &tail_bytes,
                    file_len,
                    &gbo_table[0],
                    file_version,
                )
                .await?;
                (Arc::new(schema), num_rows)
            }
        };

        let cmo_table = Self::read_range_from_tail_or_scheduler(
            &tail_bytes,
            tail_offset,
            scheduler,
            footer.column_meta_offsets_start..footer.global_buff_offsets_start,
        )
        .await?;
        let column_metadata_offsets = Self::decode_cmo_table(cmo_table, &footer)?;

        let retained_global_buffers = Self::retained_global_buffers_from_tail(
            &gbo_table,
            &tail_bytes,
            tail_offset,
            file_len,
        )?;
        let retained_column_metadata =
            Self::retained_column_metadata_from_tail(&footer, &tail_bytes, tail_offset);

        Ok(FileMetadataIndex {
            file_schema,
            has_stored_schema,
            num_rows,
            file_buffers: gbo_table,
            column_metadata_offsets,
            num_columns: footer.num_columns,
            version: file_version,
            file_size_bytes: file_len,
            retained_global_buffers,
            retained_column_metadata,
        })
    }

    /// Reads the lightweight metadata index from a file.
    ///
    /// This reads the file schema from the schema global buffer. Use
    /// [`Self::read_metadata_index_with_schema`] when the caller already has
    /// the schema and row count from a higher-level metadata source.
    pub(crate) async fn read_raw_metadata_index(
        scheduler: &FileScheduler,
    ) -> Result<FileMetadataIndex> {
        Self::read_raw_metadata_index_with_known_schema(scheduler, None).await
    }

    /// Reads the metadata index without fetching the schema global buffer.
    ///
    /// Use this when the caller already has the file schema and physical row
    /// count from an enclosing metadata layer, such as a dataset manifest.
    pub(crate) async fn read_raw_metadata_index_with_schema(
        scheduler: &FileScheduler,
        file_schema: Arc<Schema>,
        num_rows: u64,
    ) -> Result<FileMetadataIndex> {
        Self::read_raw_metadata_index_with_known_schema(scheduler, Some((file_schema, num_rows)))
            .await
    }

    pub(crate) fn validate_projection(
        projection: &ReaderProjection,
        metadata: &CachedFileMetadata,
    ) -> Result<()> {
        if projection.schema.fields.is_empty() {
            return Err(Error::invalid_input(
                "Attempt to read zero columns from the file, at least one column must be specified"
                    .to_string(),
            ));
        }
        let mut column_indices_seen = BTreeSet::new();
        for column_index in &projection.column_indices {
            if !column_indices_seen.insert(*column_index) {
                return Err(Error::invalid_input(format!(
                    "The projection specified the column index {} more than once",
                    column_index
                )));
            }
            if *column_index >= metadata.column_infos.len() as u32 {
                return Err(Error::invalid_input(format!(
                    "The projection specified the column index {} but there are only {} columns in the file",
                    column_index,
                    metadata.column_infos.len()
                )));
            }
        }
        Ok(())
    }

    // The actual decoder needs all the column infos that make up a type.  In other words, if
    // the first type in the schema is Struct<i32, i32> then the decoder will need 3 column infos.
    //
    // This is a file reader concern because the file reader needs to support late projection of columns
    // and so it will need to figure this out anyways.
    //
    // It's a bit of a tricky process though because the number of column infos may depend on the
    // encoding.  Considering the above example, if we wrote it with a packed encoding, then there would
    // only be a single column in the file (and not 3).
    //
    // At the moment this method words because our rules are simple and we just repeat them here.  See
    // Self::default_projection for a similar problem.  In the future this is something the encodings
    // registry will need to figure out.
    fn collect_columns_from_projection(
        &self,
        _projection: &ReaderProjection,
    ) -> Result<Vec<Arc<ColumnInfo>>> {
        Ok(self.metadata.column_infos.clone())
    }

    #[allow(clippy::too_many_arguments)]
    async fn do_read_range(
        column_infos: Vec<Arc<ColumnInfo>>,
        io: Arc<dyn EncodingsIo>,
        cache: Arc<LanceCache>,
        num_rows: u64,
        decoder_plugins: Arc<DecoderPlugins>,
        range: Range<u64>,
        batch_size: u32,
        projection: ReaderProjection,
        filter: FilterExpression,
        decoder_config: DecoderConfig,
        batch_size_bytes: Option<u64>,
    ) -> Result<BoxStream<'static, ReadBatchTask>> {
        debug!(
            "Reading range {:?} with batch_size {} from file with {} rows and {} columns into schema with {} columns",
            range,
            batch_size,
            num_rows,
            column_infos.len(),
            projection.schema.fields.len(),
        );

        let config = SchedulerDecoderConfig {
            batch_size,
            cache,
            decoder_plugins,
            io,
            decoder_config,
            batch_size_bytes,
        };

        let requested_rows = RequestedRows::Ranges(vec![range]);

        schedule_and_decode(
            column_infos,
            requested_rows,
            filter,
            projection.column_indices,
            projection.schema,
            config,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn do_take_rows(
        column_infos: Vec<Arc<ColumnInfo>>,
        io: Arc<dyn EncodingsIo>,
        cache: Arc<LanceCache>,
        decoder_plugins: Arc<DecoderPlugins>,
        indices: Vec<u64>,
        batch_size: u32,
        projection: ReaderProjection,
        filter: FilterExpression,
        decoder_config: DecoderConfig,
        batch_size_bytes: Option<u64>,
    ) -> Result<BoxStream<'static, ReadBatchTask>> {
        debug!(
            "Taking {} rows with span {:?}, batch_size {} and columns {:?}",
            indices.len(),
            indices
                .first()
                .zip(indices.last())
                .map(|(&start, &end)| start..=end),
            batch_size,
            column_infos.iter().map(|ci| ci.index).collect::<Vec<_>>()
        );

        let config = SchedulerDecoderConfig {
            batch_size,
            cache,
            decoder_plugins,
            io,
            decoder_config,
            batch_size_bytes,
        };

        let requested_rows = RequestedRows::Indices(indices);

        schedule_and_decode(
            column_infos,
            requested_rows,
            filter,
            projection.column_indices,
            projection.schema,
            config,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn do_read_ranges(
        column_infos: Vec<Arc<ColumnInfo>>,
        io: Arc<dyn EncodingsIo>,
        cache: Arc<LanceCache>,
        decoder_plugins: Arc<DecoderPlugins>,
        ranges: Vec<Range<u64>>,
        batch_size: u32,
        projection: ReaderProjection,
        filter: FilterExpression,
        decoder_config: DecoderConfig,
        batch_size_bytes: Option<u64>,
    ) -> Result<BoxStream<'static, ReadBatchTask>> {
        let num_rows = ranges.iter().map(|r| r.end - r.start).sum::<u64>();
        debug!(
            "Taking {} ranges ({} rows) with span {:?}, batch_size {} and columns {:?}",
            ranges.len(),
            num_rows,
            ranges
                .first()
                .zip(ranges.last())
                .map(|(first, last)| first.start..last.end),
            batch_size,
            column_infos.iter().map(|ci| ci.index).collect::<Vec<_>>()
        );

        let config = SchedulerDecoderConfig {
            batch_size,
            cache,
            decoder_plugins,
            io,
            decoder_config,
            batch_size_bytes,
        };

        let requested_rows = RequestedRows::Ranges(ranges);

        schedule_and_decode(
            column_infos,
            requested_rows,
            filter,
            projection.column_indices,
            projection.schema,
            config,
        )
        .await
    }

    fn take_rows_blocking(
        &self,
        indices: Vec<u64>,
        batch_size: u32,
        projection: ReaderProjection,
        filter: FilterExpression,
    ) -> Result<Box<dyn RecordBatchReader + Send + 'static>> {
        let column_infos = self.collect_columns_from_projection(&projection)?;
        debug!(
            "Taking {} rows with span {:?}, batch_size {} and columns {:?}",
            indices.len(),
            indices
                .first()
                .zip(indices.last())
                .map(|(&start, &end)| start..=end),
            batch_size,
            column_infos.iter().map(|ci| ci.index).collect::<Vec<_>>()
        );

        let config = SchedulerDecoderConfig {
            batch_size,
            cache: self.core.cache.clone(),
            decoder_plugins: self.core.decoder_plugins.clone(),
            io: self.core.scheduler.clone(),
            decoder_config: self.core.options.decoder_config.clone(),
            batch_size_bytes: self.core.options.batch_size_bytes,
        };

        let requested_rows = RequestedRows::Indices(indices);

        schedule_and_decode_blocking(
            column_infos,
            requested_rows,
            filter,
            projection.column_indices,
            projection.schema,
            config,
        )
    }

    fn read_ranges_blocking(
        &self,
        ranges: Vec<Range<u64>>,
        batch_size: u32,
        projection: ReaderProjection,
        filter: FilterExpression,
    ) -> Result<Box<dyn RecordBatchReader + Send + 'static>> {
        let column_infos = self.collect_columns_from_projection(&projection)?;
        let num_rows = ranges.iter().map(|r| r.end - r.start).sum::<u64>();
        debug!(
            "Taking {} ranges ({} rows) with span {:?}, batch_size {} and columns {:?}",
            ranges.len(),
            num_rows,
            ranges
                .first()
                .zip(ranges.last())
                .map(|(first, last)| first.start..last.end),
            batch_size,
            column_infos.iter().map(|ci| ci.index).collect::<Vec<_>>()
        );

        let config = SchedulerDecoderConfig {
            batch_size,
            cache: self.core.cache.clone(),
            decoder_plugins: self.core.decoder_plugins.clone(),
            io: self.core.scheduler.clone(),
            decoder_config: self.core.options.decoder_config.clone(),
            batch_size_bytes: self.core.options.batch_size_bytes,
        };

        let requested_rows = RequestedRows::Ranges(ranges);

        schedule_and_decode_blocking(
            column_infos,
            requested_rows,
            filter,
            projection.column_indices,
            projection.schema,
            config,
        )
    }

    fn read_range_blocking(
        &self,
        range: Range<u64>,
        batch_size: u32,
        projection: ReaderProjection,
        filter: FilterExpression,
    ) -> Result<Box<dyn RecordBatchReader + Send + 'static>> {
        let column_infos = self.collect_columns_from_projection(&projection)?;
        let num_rows = self.core.num_rows();

        debug!(
            "Reading range {:?} with batch_size {} from file with {} rows and {} columns into schema with {} columns",
            range,
            batch_size,
            num_rows,
            column_infos.len(),
            projection.schema.fields.len(),
        );

        let config = SchedulerDecoderConfig {
            batch_size,
            cache: self.core.cache.clone(),
            decoder_plugins: self.core.decoder_plugins.clone(),
            io: self.core.scheduler.clone(),
            decoder_config: self.core.options.decoder_config.clone(),
            batch_size_bytes: self.core.options.batch_size_bytes,
        };

        let requested_rows = RequestedRows::Ranges(vec![range]);

        schedule_and_decode_blocking(
            column_infos,
            requested_rows,
            filter,
            projection.column_indices,
            projection.schema,
            config,
        )
    }

    pub(crate) fn read_prepared_blocking(
        &self,
        params: ReadBatchParams,
        batch_size: u32,
        prepared: PreparedProjection,
        read_len: u64,
        filter: FilterExpression,
    ) -> Result<Box<dyn RecordBatchReader + Send + 'static>> {
        let projection = prepared.decoder_projection;
        let verify_bound = |params: &ReadBatchParams, bound: u64, inclusive: bool| {
            if bound > read_len || (bound == read_len && inclusive) {
                Err(Error::invalid_input(format!(
                    "cannot read {params:?} from columns with {read_len} rows"
                )))
            } else {
                Ok(())
            }
        };
        match &params {
            ReadBatchParams::Indices(indices) => {
                for index in indices {
                    match index {
                        None => return Err(Error::invalid_input("Null value in indices array")),
                        Some(index) => verify_bound(&params, index as u64, true)?,
                    }
                }
                let indices = indices.iter().map(|index| index.unwrap() as u64).collect();
                self.take_rows_blocking(indices, batch_size, projection, filter)
            }
            ReadBatchParams::Range(range) => {
                verify_range_order(&params, range.start as u64, range.end as u64)?;
                verify_bound(&params, range.end as u64, false)?;
                self.read_range_blocking(
                    range.start as u64..range.end as u64,
                    batch_size,
                    projection,
                    filter,
                )
            }
            ReadBatchParams::Ranges(ranges) => {
                let mut ranges_u64 = Vec::with_capacity(ranges.len());
                for range in ranges.as_ref() {
                    verify_range_order(&params, range.start, range.end)?;
                    verify_bound(&params, range.end, false)?;
                    ranges_u64.push(range.start..range.end);
                }
                self.read_ranges_blocking(ranges_u64, batch_size, projection, filter)
            }
            ReadBatchParams::RangeFrom(range) => {
                verify_bound(&params, range.start as u64, true)?;
                self.read_range_blocking(
                    range.start as u64..read_len,
                    batch_size,
                    projection,
                    filter,
                )
            }
            ReadBatchParams::RangeTo(range) => {
                verify_bound(&params, range.end as u64, false)?;
                self.read_range_blocking(0..range.end as u64, batch_size, projection, filter)
            }
            ReadBatchParams::RangeFull => {
                self.read_range_blocking(0..read_len, batch_size, projection, filter)
            }
        }
    }

    pub fn schema(&self) -> &Arc<Schema> {
        self.core.schema()
    }
}

impl FileMetadataProvider {
    pub(crate) fn version(&self) -> ConcreteFileVersion {
        match self {
            Self::Full(metadata) => metadata.version,
            Self::Indexed(metadata_index) => metadata_index.version,
        }
    }

    pub(crate) fn num_rows(&self) -> u64 {
        match self {
            Self::Full(metadata) => metadata.num_rows,
            Self::Indexed(metadata_index) => metadata_index.num_rows,
        }
    }

    pub(crate) fn schema(&self) -> &Arc<Schema> {
        match self {
            Self::Full(metadata) => &metadata.file_schema,
            Self::Indexed(metadata_index) => &metadata_index.file_schema,
        }
    }

    pub(crate) fn file_buffers(&self) -> &Vec<BufferDescriptor> {
        match self {
            Self::Full(metadata) => &metadata.file_buffers,
            Self::Indexed(metadata_index) => &metadata_index.file_buffers,
        }
    }

    pub(crate) fn retained_global_buffers(&self) -> &BTreeMap<u32, Bytes> {
        match self {
            Self::Full(metadata) => &metadata.retained_global_buffers,
            Self::Indexed(metadata_index) => &metadata_index.retained_global_buffers,
        }
    }

    fn file_size(&self) -> u64 {
        match self {
            Self::Full(metadata) => metadata.file_size_bytes,
            Self::Indexed(metadata_index) => metadata_index.file_size_bytes,
        }
    }

    pub(crate) fn file_statistics(&self) -> Option<FileStatistics> {
        let metadata = match self {
            Self::Full(metadata) => metadata,
            Self::Indexed(_) => return None,
        };
        Some(FileReader::statistics_from_column_metadata(
            &metadata.column_metadatas,
        ))
    }

    pub(crate) fn projection_matches_indexed_metadata(projection: &ReaderProjection) -> bool {
        if projection.schema.fields.is_empty() {
            return false;
        }

        projection
            .schema
            .fields
            .iter()
            .map(structural::physical_column_count)
            .sum::<usize>()
            == projection.column_indices.len()
    }

    pub(crate) fn validate_indexed_projection_structure(
        projection: &ReaderProjection,
        metadata_index: &FileMetadataIndex,
    ) -> Result<()> {
        if projection.schema.fields.is_empty() {
            return Err(Error::invalid_input(
                "Attempt to read zero columns from the file, at least one column must be specified"
                    .to_string(),
            ));
        }
        metadata_index.validate_column_indices(&projection.column_indices)
    }

    pub(crate) fn indexed_projection_error(
        projection: &ReaderProjection,
        metadata_index: &FileMetadataIndex,
    ) -> Error {
        Error::not_supported(format!(
            "lazy column metadata loading requires a V2.1+ structural projection whose physical-column count matches the projection; got file version {:?}, {} schema fields, and {} column indices",
            metadata_index.version,
            projection.schema.fields.len(),
            projection.column_indices.len()
        ))
    }

    fn column_metadata_range(
        metadata_index: &FileMetadataIndex,
        column_index: u32,
    ) -> Result<Range<u64>> {
        let (position, length) = metadata_index
            .column_metadata_offsets
            .get(column_index as usize)
            .copied()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "The projection specified the column index {} but there are only {} columns in the file",
                    column_index, metadata_index.num_columns
                ))
            })?;
        let end = position.checked_add(length).ok_or_else(|| {
            Error::invalid_input(format!(
                "column metadata range overflows for column index {}, position={}, length={}",
                column_index, position, length
            ))
        })?;
        Ok(position..end)
    }

    /// The column metadata bytes for `range` when the tail read at open already
    /// holds them, so no request is needed to decode the column.
    fn retained_column_metadata(
        metadata_index: &FileMetadataIndex,
        range: &Range<u64>,
    ) -> Option<Bytes> {
        let (start, bytes) = metadata_index.retained_column_metadata.as_ref()?;
        let end = start + bytes.len() as u64;
        (range.start >= *start && range.end <= end)
            .then(|| bytes.slice((range.start - start) as usize..(range.end - start) as usize))
    }

    pub(crate) async fn load_indexed_column_infos<F>(
        metadata_index: &FileMetadataIndex,
        io: &dyn EncodingsIo,
        cache: &LanceCache,
        column_indices: &[u32],
        decode_column: F,
    ) -> Result<Vec<Arc<ColumnInfo>>>
    where
        F: Fn(u32, &pbfile::ColumnMetadata) -> Result<Arc<ColumnInfo>>,
    {
        let mut column_infos = vec![None; column_indices.len()];
        let mut retained_columns = Vec::new();
        let mut missing_columns = Vec::new();

        for (result_index, column_index) in column_indices.iter().copied().enumerate() {
            let cache_key = ColumnMetadataCacheKey { column_index };
            if let Some(cached) = cache.get_with_key(&cache_key).await {
                column_infos[result_index] = Some(cached.column_info.clone());
                continue;
            }
            let range = Self::column_metadata_range(metadata_index, column_index)?;
            match Self::retained_column_metadata(metadata_index, &range) {
                Some(bytes) => retained_columns.push((result_index, column_index, bytes)),
                None => missing_columns.push((result_index, column_index, range)),
            }
        }

        missing_columns.sort_by_key(|(_, _, range)| range.start);
        let fetched_bytes = if missing_columns.is_empty() {
            Vec::new()
        } else {
            let ranges = missing_columns
                .iter()
                .map(|(_, _, range)| range.clone())
                .collect::<Vec<_>>();
            io.submit_request(ranges, 0).await?
        };
        let fetched_columns = missing_columns
            .into_iter()
            .zip(fetched_bytes)
            .map(|((result_index, column_index, _), bytes)| (result_index, column_index, bytes));
        for (result_index, column_index, bytes) in
            retained_columns.into_iter().chain(fetched_columns)
        {
            let column_metadata = pbfile::ColumnMetadata::decode(bytes)?;
            let column_info = decode_column(column_index, &column_metadata)?;
            let cached = Arc::new(CachedColumnMetadata {
                column_metadata,
                column_info: column_info.clone(),
            });
            let cache_key = ColumnMetadataCacheKey { column_index };
            cache.insert_with_key(&cache_key, cached).await;
            column_infos[result_index] = Some(column_info);
        }

        column_infos
            .into_iter()
            .enumerate()
            .map(|(idx, column_info)| {
                column_info.ok_or_else(|| {
                    Error::internal(format!(
                        "lazy metadata loader did not load requested projection column at position {}",
                        idx
                    ))
                })
            })
            .collect()
    }
}

/// Rejects a range whose start is past its end. The decoder computes row counts as
/// `end - start`, so a reversed range would underflow.
fn verify_range_order(params: &ReadBatchParams, start: u64, end: u64) -> Result<()> {
    if start > end {
        return Err(Error::invalid_input(format!(
            "cannot read {params:?}: reversed range {start}..{end}"
        )));
    }
    Ok(())
}

fn params_to_requested_rows(params: &ReadBatchParams, read_len: u64) -> Result<RequestedRows> {
    let verify_bound = |params: &ReadBatchParams, bound: u64, inclusive: bool| {
        if bound > read_len || (bound == read_len && inclusive) {
            Err(Error::invalid_input(format!(
                "cannot read {params:?} from columns with {read_len} rows"
            )))
        } else {
            Ok(())
        }
    };
    match params {
        ReadBatchParams::Indices(indices) => {
            for idx in indices {
                match idx {
                    None => {
                        return Err(Error::invalid_input("Null value in indices array"));
                    }
                    Some(idx) => {
                        verify_bound(params, idx as u64, true)?;
                    }
                }
            }
            let indices = indices.iter().map(|idx| idx.unwrap() as u64).collect();
            Ok(RequestedRows::Indices(indices))
        }
        ReadBatchParams::Range(range) => {
            verify_range_order(params, range.start as u64, range.end as u64)?;
            verify_bound(params, range.end as u64, false)?;
            Ok(RequestedRows::Ranges(vec![
                range.start as u64..range.end as u64,
            ]))
        }
        ReadBatchParams::Ranges(ranges) => {
            let mut ranges_u64 = Vec::with_capacity(ranges.len());
            for range in ranges.as_ref() {
                verify_range_order(params, range.start, range.end)?;
                verify_bound(params, range.end, false)?;
                ranges_u64.push(range.start..range.end);
            }
            Ok(RequestedRows::Ranges(ranges_u64))
        }
        ReadBatchParams::RangeFrom(range) => {
            verify_bound(params, range.start as u64, true)?;
            Ok(RequestedRows::Ranges(vec![range.start as u64..read_len]))
        }
        ReadBatchParams::RangeTo(range) => {
            verify_bound(params, range.end as u64, false)?;
            Ok(RequestedRows::Ranges(vec![0..range.end as u64]))
        }
        ReadBatchParams::RangeFull => Ok(RequestedRows::Ranges(vec![0..read_len])),
    }
}

fn projections_match(a: &ReaderProjection, b: &ReaderProjection) -> bool {
    a.column_indices == b.column_indices
        && (Arc::ptr_eq(&a.schema, &b.schema)
            || (a.schema == b.schema && a.schema.metadata == b.schema.metadata))
}

impl DecodeEngine {
    /// What reading `ranges` of `projection` loads. A page that a range covers
    /// only in part is read only in part, so each overlapping page counts in
    /// proportion to the rows read from it.
    async fn estimate_read(
        &self,
        ranges: &[Range<u64>],
        projection: &ReaderProjection,
        decoded_widths: &BTreeMap<i32, f64>,
    ) -> Result<ReadEstimates> {
        let (prepared, read_len) = self
            .read_projection
            .prepare(
                &self.metadata_provider,
                projection,
                &self.scheduler,
                &self.cache,
            )
            .await?;
        let projection = &prepared.decoder_projection;
        let mut leaves = Vec::new();
        let list_structure = &self.options.decoder_config.list_structure;
        let mut field_columns = Vec::new();
        for field in &projection.schema.fields {
            let start = leaves.len();
            leaf_columns(
                std::slice::from_ref(field),
                list_structure,
                false,
                Some(1.0),
                &mut leaves,
            );
            field_columns.push((field.id, start..leaves.len()));
        }
        // 2.0 files with nested fields do not have one column per leaf, so
        // their columns get no per-leaf facts.
        if leaves.len() != projection.column_indices.len() {
            leaves.clear();
        }
        // With full metadata the prepared columns are every column of the file;
        // the projection's column indices are the ones read.
        let estimate_columns = |positions: Range<usize>| {
            let columns = positions.filter_map(|position| {
                let leaf = leaves.get(position);
                if leaf.is_some_and(|leaf| leaf.structure_only) {
                    return None;
                }
                let row_width = leaf.and_then(|leaf| leaf.row_width);
                let index = projection.column_indices[position] as usize;
                Some((prepared.column_infos.get(index)?, row_width))
            });
            estimate_read_in_ranges(columns, ranges, read_len, self.scheduler.coalesce_gap())
        };
        if leaves.is_empty() || field_columns.is_empty() || !list_structure.is_empty() {
            return Ok(estimate_columns(0..projection.column_indices.len()).into());
        }

        let selected_rows: u64 = ranges
            .iter()
            .map(|range| range.end.min(read_len).saturating_sub(range.start))
            .sum();
        // Round per field in both estimates so a width changes only the
        // decoded portion, regardless of which fields have estimates.
        let mut total = ReadEstimates::default();
        for (field_id, positions) in field_columns {
            let baseline = estimate_columns(positions);
            let mut estimates = ReadEstimates::from(baseline);
            if baseline.unknown_bytes > 0
                && let Some(width) = decoded_widths.get(&field_id)
            {
                // A width describes the entire projected field, including any
                // fixed-width children. Keep the metadata's decoded floor.
                let decoded = (selected_rows as f64 * width).ceil();
                if !decoded.is_finite() || decoded >= u64::MAX as f64 || decoded < 0.0 {
                    return Err(Error::invalid_input(format!(
                        "Decoded width {width} for field {field_id} cannot size {selected_rows} rows"
                    )));
                }
                estimates.with_widths = Some(ReadEstimate {
                    bytes: baseline.bytes,
                    decoded_bytes: baseline.known_decoded_bytes().max(decoded as u64),
                    unknown_bytes: 0,
                });
            }
            total = total.try_add(estimates)?;
        }
        Ok(total)
    }

    pub(crate) fn try_new(
        scheduler: Arc<dyn EncodingsIo>,
        base_projection: ReaderProjection,
        decoder_plugins: Arc<DecoderPlugins>,
        metadata_provider: FileMetadataProvider,
        read_projection: Arc<dyn ReadProjection>,
        cache: Arc<LanceCache>,
        options: FileReaderOptions,
    ) -> Result<Self> {
        let page_pool = Arc::new(StructuralPageSchedulerPool::new_with_file_scoped_cache(
            cache.clone(),
        ));
        Ok(Self {
            scheduler,
            base_projection,
            metadata_provider,
            read_projection,
            decoder_plugins,
            cache,
            options,
            page_pool,
            base_plan: Arc::new(OnceLock::new()),
            projection_plans: Arc::new(RwLock::new(Vec::new())),
        })
    }

    pub(crate) fn with_scheduler(&self, scheduler: Arc<dyn EncodingsIo>) -> Self {
        Self {
            scheduler,
            base_projection: self.base_projection.clone(),
            metadata_provider: self.metadata_provider.clone(),
            read_projection: self.read_projection.clone(),
            decoder_plugins: self.decoder_plugins.clone(),
            cache: self.cache.clone(),
            options: self.options.clone(),
            page_pool: self.page_pool.clone(),
            base_plan: self.base_plan.clone(),
            projection_plans: self.projection_plans.clone(),
        }
    }

    fn build_plan(
        &self,
        original_projection: ReaderProjection,
        prepared: PreparedProjection,
        read_len: u64,
        output_schema: Option<Arc<ArrowSchema>>,
    ) -> Result<Arc<CachedProjectionPlan>> {
        let is_structural = prepared
            .column_infos
            .first()
            .is_some_and(|col| col.is_structural());
        let scheduler = if is_structural {
            Some(Arc::new(ReusableStructuralScheduler::try_new(
                prepared.decoder_projection.schema.as_ref(),
                &prepared.decoder_projection.column_indices,
                &prepared.column_infos,
                &self.options.decoder_config,
                &self.page_pool,
            )?))
        } else {
            None
        };
        let arrow_schema = match (&output_schema, &scheduler) {
            (Some(out), _) => out.clone(),
            (None, Some(sched)) => sched.arrow_schema().clone(),
            (None, None) => Arc::new(ArrowSchema::from(
                prepared.decoder_projection.schema.as_ref(),
            )),
        };
        Ok(Arc::new(CachedProjectionPlan {
            projection: original_projection,
            prepared,
            read_len,
            output_schema,
            arrow_schema,
            scheduler,
            single_get_index: OnceLock::new(),
        }))
    }

    fn lookup_cached_plan(
        &self,
        projection: Option<&ReaderProjection>,
    ) -> (bool, Option<Arc<CachedProjectionPlan>>) {
        let is_base = match projection {
            None => true,
            Some(proj) => projections_match(proj, &self.base_projection),
        };
        if is_base {
            return (true, self.base_plan.get().cloned());
        }
        let proj = projection.unwrap();
        let plans = self.projection_plans.read().unwrap();
        let found = plans
            .iter()
            .find(|plan| projections_match(proj, &plan.projection))
            .cloned();
        (false, found)
    }

    fn store_cached_plan(&self, is_base: bool, plan: Arc<CachedProjectionPlan>) {
        if is_base {
            let _ = self.base_plan.set(plan);
            return;
        }
        let mut plans = self.projection_plans.write().unwrap();
        if plans
            .iter()
            .any(|existing| projections_match(&plan.projection, &existing.projection))
        {
            return;
        }
        if plans.len() >= MAX_CACHED_PROJECTIONS {
            plans.remove(0);
        }
        plans.push(plan);
    }

    async fn resolve_plan(
        &self,
        projection: Option<ReaderProjection>,
        expand_blobs: bool,
    ) -> Result<Arc<CachedProjectionPlan>> {
        let (is_base, cached) = self.lookup_cached_plan(projection.as_ref());
        if let Some(plan) = cached {
            return Ok(plan);
        }
        let original = projection.unwrap_or_else(|| self.base_projection.clone());
        let mut expanded = original.clone();
        let output_schema = if expand_blobs {
            expanded.expand_blob_descriptors(self.schema())?
        } else {
            None
        };
        let (prepared, read_len) = self
            .read_projection
            .prepare(
                &self.metadata_provider,
                &expanded,
                &self.scheduler,
                &self.cache,
            )
            .await?;
        let plan = self.build_plan(original, prepared, read_len, output_schema)?;
        self.store_cached_plan(is_base, plan.clone());
        Ok(plan)
    }

    fn resolve_plan_sync(
        &self,
        metadata: &Arc<CachedFileMetadata>,
        projection: Option<ReaderProjection>,
    ) -> Result<Arc<CachedProjectionPlan>> {
        let (is_base, cached) = self.lookup_cached_plan(projection.as_ref());
        if let Some(plan) = cached {
            return Ok(plan);
        }
        let original = projection.unwrap_or_else(|| self.base_projection.clone());
        let mut expanded = original.clone();
        let output_schema = expanded.expand_blob_descriptors(self.schema())?;
        FileReader::validate_projection(&expanded, metadata)?;
        let prepared = PreparedProjection {
            column_infos: metadata.column_infos.clone(),
            decoder_projection: expanded,
        };
        let read_len = self.read_projection.read_length(&prepared)?;
        let plan = self.build_plan(original, prepared, read_len, output_schema)?;
        self.store_cached_plan(is_base, plan.clone());
        Ok(plan)
    }

    async fn read_plan_tasks(
        &self,
        plan: &CachedProjectionPlan,
        params: ReadBatchParams,
        batch_size: u32,
        filter: FilterExpression,
    ) -> Result<Pin<Box<dyn Stream<Item = ReadBatchTask> + Send>>> {
        let tasks = if let Some(scheduler) = &plan.scheduler {
            let requested_rows = params_to_requested_rows(&params, plan.read_len)?;
            let filter = if matches!(params, ReadBatchParams::Indices(_)) {
                FilterExpression::no_filter()
            } else {
                filter
            };
            scheduler
                .schedule_and_decode(
                    requested_rows,
                    filter,
                    batch_size,
                    self.options.batch_size_bytes,
                    self.scheduler.clone(),
                )
                .await?
        } else {
            self.read_prepared_tasks(
                params,
                batch_size,
                plan.prepared.clone(),
                plan.read_len,
                filter,
            )
            .await?
        };
        let Some(output) = plan.output_schema.clone() else {
            return Ok(tasks);
        };
        Ok(tasks
            .map(move |task| {
                let output = output.clone();
                ReadBatchTask {
                    num_rows: task.num_rows,
                    task: Box::pin(async move { Ok(task.task.await?.project_by_schema(&output)?) }),
                }
            })
            .boxed())
    }

    async fn read_stream_for_projection(
        &self,
        params: ReadBatchParams,
        batch_size: u32,
        batch_readahead: u32,
        projection: Option<ReaderProjection>,
        filter: FilterExpression,
        prefer_inline_decode: bool,
    ) -> Result<Pin<Box<dyn RecordBatchStream>>> {
        let plan = self.resolve_plan(projection, true).await?;
        if plan.output_schema.is_none()
            && let Some(scheduler) = &plan.scheduler
        {
            let requested_rows = params_to_requested_rows(&params, plan.read_len)?;
            let effective_filter = if matches!(params, ReadBatchParams::Indices(_)) {
                FilterExpression::no_filter()
            } else {
                filter
            };
            // Exact single-page-per-column single-GET fast path: when every
            // projected column has exactly one page matching a contiguous row
            // range within max_iop_size and gap budget, fetch the whole span
            // in one range GET and serve detached buffers from memory.
            let io_for_decode: Arc<dyn EncodingsIo> = if single_get::single_get_range_enabled()
                && effective_filter.is_noop()
                && let RequestedRows::Ranges(ref ranges) = requested_rows
                && ranges.len() == 1
                && let Some(single_get_index) = plan.single_get_index()
            {
                let max_span = (*lance_io::object_store::DEFAULT_MAX_IOP_SIZE)
                    .min(self.options.read_chunk_size)
                    .min(single_get::SINGLE_GET_HARD_MAX_SPAN_BYTES);
                if let Some(span) = single_get_index.plan_span(
                    ranges[0].clone(),
                    max_span,
                    single_get::SINGLE_GET_MAX_WASTE_BYTES,
                ) {
                    let fetched = self.scheduler.submit_request(vec![span.clone()], 0).await?;
                    let data = fetched.into_iter().next().ok_or_else(|| {
                        Error::internal("single-GET range read returned no bytes".to_string())
                    })?;
                    Arc::new(single_get::SliceEncodingsIo::new(span.start, data))
                } else {
                    self.scheduler.clone()
                }
            } else {
                self.scheduler.clone()
            };
            // The opt-in applies the existing inline scheduling check to the
            // whole request. Each decode still uses the caller's batch size.
            let direct_decode_rows = if prefer_inline_decode {
                u32::try_from(requested_rows.num_rows()).unwrap_or(batch_size)
            } else {
                batch_size
            };
            if scheduler.can_decode_direct(
                &requested_rows,
                direct_decode_rows,
                self.options.batch_size_bytes,
            ) {
                tracing::trace!(
                    preferred = prefer_inline_decode,
                    rows = requested_rows.num_rows(),
                    batch_size,
                    "selected direct structural decode"
                );
                let batches = scheduler
                    .schedule_and_decode_direct(
                        requested_rows,
                        effective_filter,
                        batch_size,
                        self.options.batch_size_bytes,
                        io_for_decode,
                    )
                    .await?;
                return Ok(Box::pin(RecordBatchStreamAdapter::new(
                    plan.arrow_schema.clone(),
                    batches,
                )));
            }
            let tasks = scheduler
                .schedule_and_decode(
                    requested_rows,
                    effective_filter,
                    batch_size,
                    self.options.batch_size_bytes,
                    io_for_decode,
                )
                .await?;
            return Ok(tasks_to_record_batch_stream_with_schema(
                plan.arrow_schema.clone(),
                tasks,
                batch_readahead,
            ));
        }
        let tasks = self
            .read_plan_tasks(&plan, params, batch_size, filter)
            .await?;
        Ok(tasks_to_record_batch_stream_with_schema(
            plan.arrow_schema.clone(),
            tasks,
            batch_readahead,
        ))
    }

    fn num_rows(&self) -> u64 {
        self.metadata_provider.num_rows()
    }

    fn schema(&self) -> &Arc<Schema> {
        self.metadata_provider.schema()
    }

    pub(crate) async fn read_global_buffer(&self, index: u32) -> Result<Bytes> {
        let file_buffers = self.metadata_provider.file_buffers();
        let buffer_desc = file_buffers.get(index as usize).ok_or_else(|| {
            Error::invalid_input(format!(
                "request for global buffer at index {} but there were only {} global buffers in the file",
                index,
                file_buffers.len()
            ))
        })?;

        if let Some(bytes) = self.metadata_provider.retained_global_buffers().get(&index) {
            return Ok(bytes.clone());
        }

        let range =
            buffer_desc.checked_range(index as usize, self.metadata_provider.file_size())?;
        chunked_read::read_range_chunked_io(&self.scheduler, range, 0).await
    }

    async fn read_range(
        &self,
        range: Range<u64>,
        batch_size: u32,
        prepared: PreparedProjection,
        filter: FilterExpression,
    ) -> Result<BoxStream<'static, ReadBatchTask>> {
        FileReader::do_read_range(
            prepared.column_infos,
            self.scheduler.clone(),
            self.cache.clone(),
            self.num_rows(),
            self.decoder_plugins.clone(),
            range,
            batch_size,
            prepared.decoder_projection,
            filter,
            self.options.decoder_config.clone(),
            self.options.batch_size_bytes,
        )
        .await
    }

    async fn take_rows(
        &self,
        indices: Vec<u64>,
        batch_size: u32,
        prepared: PreparedProjection,
    ) -> Result<BoxStream<'static, ReadBatchTask>> {
        FileReader::do_take_rows(
            prepared.column_infos,
            self.scheduler.clone(),
            self.cache.clone(),
            self.decoder_plugins.clone(),
            indices,
            batch_size,
            prepared.decoder_projection,
            FilterExpression::no_filter(),
            self.options.decoder_config.clone(),
            self.options.batch_size_bytes,
        )
        .await
    }

    async fn read_ranges(
        &self,
        ranges: Vec<Range<u64>>,
        batch_size: u32,
        prepared: PreparedProjection,
        filter: FilterExpression,
    ) -> Result<BoxStream<'static, ReadBatchTask>> {
        FileReader::do_read_ranges(
            prepared.column_infos,
            self.scheduler.clone(),
            self.cache.clone(),
            self.decoder_plugins.clone(),
            ranges,
            batch_size,
            prepared.decoder_projection,
            filter,
            self.options.decoder_config.clone(),
            self.options.batch_size_bytes,
        )
        .await
    }

    pub(crate) async fn read_prepared_tasks(
        &self,
        params: ReadBatchParams,
        batch_size: u32,
        prepared: PreparedProjection,
        read_len: u64,
        filter: FilterExpression,
    ) -> Result<Pin<Box<dyn Stream<Item = ReadBatchTask> + Send>>> {
        let verify_bound = |params: &ReadBatchParams, bound: u64, inclusive: bool| {
            if bound > read_len || (bound == read_len && inclusive) {
                Err(Error::invalid_input(format!(
                    "cannot read {params:?} from columns with {read_len} rows"
                )))
            } else {
                Ok(())
            }
        };
        match &params {
            ReadBatchParams::Indices(indices) => {
                for idx in indices {
                    match idx {
                        None => {
                            return Err(Error::invalid_input("Null value in indices array"));
                        }
                        Some(idx) => {
                            verify_bound(&params, idx as u64, true)?;
                        }
                    }
                }
                let indices = indices.iter().map(|idx| idx.unwrap() as u64).collect();
                self.take_rows(indices, batch_size, prepared).await
            }
            ReadBatchParams::Range(range) => {
                verify_range_order(&params, range.start as u64, range.end as u64)?;
                verify_bound(&params, range.end as u64, false)?;
                self.read_range(
                    range.start as u64..range.end as u64,
                    batch_size,
                    prepared,
                    filter,
                )
                .await
            }
            ReadBatchParams::Ranges(ranges) => {
                let mut ranges_u64 = Vec::with_capacity(ranges.len());
                for range in ranges.as_ref() {
                    verify_range_order(&params, range.start, range.end)?;
                    verify_bound(&params, range.end, false)?;
                    ranges_u64.push(range.start..range.end);
                }
                self.read_ranges(ranges_u64, batch_size, prepared, filter)
                    .await
            }
            ReadBatchParams::RangeFrom(range) => {
                verify_bound(&params, range.start as u64, true)?;
                self.read_range(range.start as u64..read_len, batch_size, prepared, filter)
                    .await
            }
            ReadBatchParams::RangeTo(range) => {
                verify_bound(&params, range.end as u64, false)?;
                self.read_range(0..range.end as u64, batch_size, prepared, filter)
                    .await
            }
            ReadBatchParams::RangeFull => {
                self.read_range(0..read_len, batch_size, prepared, filter)
                    .await
            }
        }
    }
}

impl ProjectedFileReader {
    /// Returns a clone of this reader using a different scheduler.
    pub fn with_scheduler(&self, scheduler: Arc<dyn EncodingsIo>) -> Self {
        Self {
            core: self.core.with_scheduler(scheduler),
        }
    }

    /// Returns a clone of this reader whose I/O is additionally recorded into
    /// `stats`, as [`FileReader::with_io_stats`] does.
    pub fn with_io_stats(
        &self,
        stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> Self {
        match self.core.scheduler.with_io_stats(stats) {
            Some(scheduler) => self.with_scheduler(scheduler),
            None => self.clone(),
        }
    }

    /// Returns the number of rows in the file.
    pub fn num_rows(&self) -> u64 {
        self.core.num_rows()
    }

    /// Returns the file schema visible to this reader.
    pub fn schema(&self) -> &Arc<Schema> {
        self.core.schema()
    }

    /// Returns file statistics when this reader has full file metadata.
    pub fn file_statistics(&self) -> Option<FileStatistics> {
        self.core.metadata_provider.file_statistics()
    }

    #[cfg(test)]
    pub(crate) fn metadata_index(&self) -> Option<&Arc<FileMetadataIndex>> {
        match &self.core.metadata_provider {
            FileMetadataProvider::Indexed(metadata_index) => Some(metadata_index),
            FileMetadataProvider::Full(_) => None,
        }
    }

    /// Reads a global buffer by index.
    pub async fn read_global_buffer(&self, index: u32) -> Result<Bytes> {
        self.core.read_global_buffer(index).await
    }
}

impl FileReader {
    #[cfg(test)]
    fn scheduler(&self) -> Arc<dyn EncodingsIo> {
        self.core.scheduler.clone()
    }

    pub async fn try_open(
        scheduler: FileScheduler,
        base_projection: Option<ReaderProjection>,
        decoder_plugins: Arc<DecoderPlugins>,
        cache: &LanceCache,
        options: FileReaderOptions,
    ) -> Result<Self> {
        match Self::try_open_for_dispatch(
            scheduler,
            base_projection,
            decoder_plugins,
            cache,
            options,
        )
        .await?
        {
            versions::OpenedFileReader::V1 {
                major_version,
                minor_version,
            } => Err(Error::version_conflict(
                "Attempt to use the Lance current-format reader to read a v1 file".to_string(),
                major_version,
                minor_version,
            )),
            versions::OpenedFileReader::Current(reader) => Ok(reader),
        }
    }

    pub async fn try_open_for_dispatch(
        scheduler: FileScheduler,
        base_projection: Option<ReaderProjection>,
        decoder_plugins: Arc<DecoderPlugins>,
        cache: &LanceCache,
        options: FileReaderOptions,
    ) -> Result<versions::OpenedFileReader> {
        let scheduler = if options.decoder_config.list_structure.is_empty() {
            scheduler
        } else {
            scheduler
                .with_block_size(0)
                .with_metadata_read_size(FOOTER_LEN)?
        };
        let metadata = match Self::read_raw_metadata_for_dispatch(&scheduler).await? {
            RawFileMetadataOpen::Legacy {
                major_version,
                minor_version,
            } => {
                return Ok(versions::OpenedFileReader::V1 {
                    major_version,
                    minor_version,
                });
            }
            RawFileMetadataOpen::Current { version, metadata } => {
                Arc::new(versions::finish_metadata(version, metadata)?)
            }
        };
        let path = scheduler.reader().path().clone();
        let io = Arc::new(
            LanceEncodingsIo::new(scheduler).with_read_chunk_size(options.read_chunk_size),
        );
        Self::try_open_with_file_metadata(
            io,
            path,
            base_projection,
            decoder_plugins,
            metadata,
            cache,
            options,
        )
        .await
        .map(versions::OpenedFileReader::Current)
    }

    pub async fn try_open_with_file_metadata(
        scheduler: Arc<dyn EncodingsIo>,
        path: Path,
        base_projection: Option<ReaderProjection>,
        decoder_plugins: Arc<DecoderPlugins>,
        metadata: Arc<CachedFileMetadata>,
        cache: &LanceCache,
        options: FileReaderOptions,
    ) -> Result<Self> {
        if metadata.version == ConcreteFileVersion::V1 {
            return Err(Error::version_conflict(
                "Attempt to use the Lance current-format reader with v1 metadata".to_string(),
                metadata.major_version,
                metadata.minor_version,
            ));
        }
        let read_projection = versions::read_projection(metadata.version)?;
        let has_explicit_projection = base_projection.is_some();
        let base_projection = base_projection.unwrap_or_else(|| {
            versions::reader_projection_from_whole_schema(&metadata.file_schema, metadata.version)
        });
        if has_explicit_projection {
            Self::validate_projection(&base_projection, &metadata)?;
        }
        let cache = Arc::new(cache.with_key_prefix(path.as_ref()));
        let core = DecodeEngine::try_new(
            scheduler,
            base_projection,
            decoder_plugins,
            FileMetadataProvider::Full(metadata.clone()),
            read_projection,
            cache,
            options,
        )?;
        Ok(Self { core, metadata })
    }

    pub async fn read_all_metadata(scheduler: &FileScheduler) -> Result<CachedFileMetadata> {
        match Self::read_raw_metadata_for_dispatch(scheduler).await? {
            RawFileMetadataOpen::Legacy {
                major_version,
                minor_version,
            } => Err(Error::version_conflict(
                "Attempt to use the Lance current-format reader to read v1 metadata".to_string(),
                major_version,
                minor_version,
            )),
            RawFileMetadataOpen::Current { version, metadata } => {
                versions::finish_metadata(version, metadata)
            }
        }
    }

    pub async fn read_metadata_index(scheduler: &FileScheduler) -> Result<FileMetadataIndex> {
        let index = Self::read_raw_metadata_index(scheduler).await?;
        versions::finish_metadata_index(index)
    }

    pub async fn read_metadata_index_with_schema(
        scheduler: &FileScheduler,
        file_schema: Arc<Schema>,
        num_rows: u64,
    ) -> Result<FileMetadataIndex> {
        let index =
            Self::read_raw_metadata_index_with_schema(scheduler, file_schema, num_rows).await?;
        versions::finish_metadata_index(index)
    }

    pub fn version(&self) -> ConcreteFileVersion {
        self.metadata.version
    }

    /// Release any raw global buffers retained from the initial tail read on
    /// both `self.metadata` and the internal metadata provider.
    ///
    /// Subsequent `read_global_buffer` calls transparently fall back to
    /// reading from the underlying scheduler.
    pub fn clear_retained_global_buffers(&mut self) {
        if self.metadata.retained_global_buffers.is_empty() {
            return;
        }
        let stripped = self.metadata.without_retained_global_buffers();
        self.metadata = stripped.clone();
        if matches!(self.core.metadata_provider, FileMetadataProvider::Full(_)) {
            self.core.metadata_provider = FileMetadataProvider::Full(stripped);
        }
    }

    /// Estimates what reading `ranges` (sorted and disjoint) of `projection`
    /// loads.
    pub async fn estimate_read(
        &self,
        ranges: &[Range<u64>],
        projection: Option<ReaderProjection>,
    ) -> Result<ReadEstimate> {
        let projection = projection.unwrap_or_else(|| self.core.base_projection.clone());
        Ok(self
            .core
            .estimate_read(ranges, &projection, &BTreeMap::new())
            .await?
            .baseline)
    }

    pub async fn read_tasks(
        &self,
        params: ReadBatchParams,
        batch_size: u32,
        projection: Option<ReaderProjection>,
        filter: FilterExpression,
    ) -> Result<Pin<Box<dyn Stream<Item = ReadBatchTask> + Send>>> {
        Box::pin(async move {
            let plan = self.core.resolve_plan(projection, true).await?;
            self.core
                .read_plan_tasks(&plan, params, batch_size, filter)
                .await
        })
        .await
    }

    pub async fn read_stream_projected(
        &self,
        params: ReadBatchParams,
        batch_size: u32,
        batch_readahead: u32,
        projection: ReaderProjection,
        filter: FilterExpression,
    ) -> Result<Pin<Box<dyn RecordBatchStream>>> {
        Box::pin(self.core.read_stream_for_projection(
            params,
            batch_size,
            batch_readahead,
            Some(projection),
            filter,
            false,
        ))
        .await
    }

    /// Prefer inline decode for a small structural read, even when it spans
    /// multiple output batches. The regular batch limits and decoder options
    /// still apply. Larger requests use the normal parallel decode path.
    #[doc(hidden)]
    pub async fn read_stream_projected_with_inline_decode(
        &self,
        params: ReadBatchParams,
        batch_size: u32,
        batch_readahead: u32,
        projection: ReaderProjection,
        filter: FilterExpression,
    ) -> Result<Pin<Box<dyn RecordBatchStream>>> {
        Box::pin(self.core.read_stream_for_projection(
            params,
            batch_size,
            batch_readahead,
            Some(projection),
            filter,
            true,
        ))
        .await
    }

    pub fn read_stream_projected_blocking(
        &self,
        params: ReadBatchParams,
        batch_size: u32,
        projection: Option<ReaderProjection>,
        filter: FilterExpression,
    ) -> Result<Box<dyn RecordBatchReader + Send + 'static>> {
        let plan = self.core.resolve_plan_sync(self.metadata(), projection)?;
        let reader = if let Some(scheduler) = &plan.scheduler {
            let requested_rows = params_to_requested_rows(&params, plan.read_len)?;
            scheduler.schedule_and_decode_blocking(
                requested_rows,
                filter,
                batch_size,
                self.core.scheduler.clone(),
            )?
        } else {
            self.read_prepared_blocking(
                params,
                batch_size,
                plan.prepared.clone(),
                plan.read_len,
                filter,
            )?
        };
        let Some(output) = plan.output_schema.clone() else {
            return Ok(reader);
        };
        let schema = output.clone();
        Ok(Box::new(RecordBatchIterator::new(
            reader.map(move |batch| batch?.project_by_schema(&output)),
            schema,
        )))
    }

    pub async fn read_stream(
        &self,
        params: ReadBatchParams,
        batch_size: u32,
        batch_readahead: u32,
        filter: FilterExpression,
    ) -> Result<Pin<Box<dyn RecordBatchStream>>> {
        Box::pin(self.core.read_stream_for_projection(
            params,
            batch_size,
            batch_readahead,
            None,
            filter,
            false,
        ))
        .await
    }
}

impl ProjectedFileReader {
    pub async fn try_open(
        scheduler: FileScheduler,
        base_projection: Option<ReaderProjection>,
        decoder_plugins: Arc<DecoderPlugins>,
        cache: &LanceCache,
        options: FileReaderOptions,
    ) -> Result<Self> {
        let scheduler = if options.decoder_config.list_structure.is_empty() {
            scheduler
        } else {
            scheduler
                .with_block_size(0)
                .with_metadata_read_size(FOOTER_LEN)?
        };
        let base_projection = base_projection.ok_or_else(|| {
            Error::invalid_input("ProjectedReader requires an explicit base projection")
        })?;
        let metadata_index = Arc::new(FileReader::read_metadata_index(&scheduler).await?);
        let path = scheduler.reader().path().clone();
        let io = Arc::new(
            LanceEncodingsIo::new(scheduler).with_read_chunk_size(options.read_chunk_size),
        );
        Self::try_open_with_metadata_index(
            io,
            path,
            Some(base_projection),
            decoder_plugins,
            metadata_index,
            cache,
            options,
        )
        .await
    }

    pub async fn try_open_with_metadata_index(
        scheduler: Arc<dyn EncodingsIo>,
        path: Path,
        base_projection: Option<ReaderProjection>,
        decoder_plugins: Arc<DecoderPlugins>,
        metadata_index: Arc<FileMetadataIndex>,
        cache: &LanceCache,
        options: FileReaderOptions,
    ) -> Result<Self> {
        if metadata_index.version == ConcreteFileVersion::V1 {
            return Err(Error::version_conflict(
                "Attempt to use the Lance projected current-format reader with v1 metadata"
                    .to_string(),
                0,
                2,
            ));
        }
        let base_projection = base_projection.ok_or_else(|| {
            Error::invalid_input("ProjectedReader requires an explicit base projection")
        })?;
        let read_projection = versions::read_projection(metadata_index.version)?;
        read_projection.validate_indexed(&base_projection, &metadata_index)?;
        let cache = Arc::new(cache.with_key_prefix(path.as_ref()));
        let core = DecodeEngine::try_new(
            scheduler,
            base_projection,
            decoder_plugins,
            FileMetadataProvider::Indexed(metadata_index),
            read_projection,
            cache,
            options,
        )?;
        Ok(Self { core })
    }

    pub async fn try_open_with_file_metadata(
        scheduler: Arc<dyn EncodingsIo>,
        path: Path,
        base_projection: Option<ReaderProjection>,
        decoder_plugins: Arc<DecoderPlugins>,
        metadata: Arc<CachedFileMetadata>,
        cache: &LanceCache,
        options: FileReaderOptions,
    ) -> Result<Self> {
        if metadata.version == ConcreteFileVersion::V1 {
            return Err(Error::version_conflict(
                "Attempt to use the Lance projected current-format reader with v1 metadata"
                    .to_string(),
                metadata.major_version,
                metadata.minor_version,
            ));
        }
        let read_projection = versions::read_projection(metadata.version)?;
        let has_explicit_projection = base_projection.is_some();
        let base_projection = base_projection.unwrap_or_else(|| {
            versions::reader_projection_from_whole_schema(&metadata.file_schema, metadata.version)
        });
        if has_explicit_projection {
            FileReader::validate_projection(&base_projection, &metadata)?;
        }
        let cache = Arc::new(cache.with_key_prefix(path.as_ref()));
        let core = DecodeEngine::try_new(
            scheduler,
            base_projection,
            decoder_plugins,
            FileMetadataProvider::Full(metadata),
            read_projection,
            cache,
            options,
        )?;
        Ok(Self { core })
    }

    pub fn version(&self) -> ConcreteFileVersion {
        self.core.metadata_provider.version()
    }

    /// Estimates what reading `ranges` (sorted and disjoint) of `projection`
    /// loads.
    pub async fn estimate_read(
        &self,
        ranges: &[Range<u64>],
        projection: Option<ReaderProjection>,
    ) -> Result<ReadEstimate> {
        let projection = projection.unwrap_or_else(|| self.core.base_projection.clone());
        Ok(self
            .core
            .estimate_read(ranges, &projection, &BTreeMap::new())
            .await?
            .baseline)
    }

    /// Estimate a read with and without decoded bytes per row supplied for
    /// top-level fields. Widths are keyed by field ID in the supplied projection.
    #[doc(hidden)]
    pub async fn estimate_read_with_decoded_widths(
        &self,
        ranges: &[Range<u64>],
        projection: ReaderProjection,
        decoded_widths: &BTreeMap<i32, f64>,
    ) -> Result<ReadEstimates> {
        self.core
            .estimate_read(ranges, &projection, decoded_widths)
            .await
    }

    pub async fn read_tasks(
        &self,
        params: ReadBatchParams,
        batch_size: u32,
        projection: Option<ReaderProjection>,
        filter: FilterExpression,
    ) -> Result<Pin<Box<dyn Stream<Item = ReadBatchTask> + Send>>> {
        Box::pin(async move {
            let expand_blobs = matches!(
                &self.core.metadata_provider,
                FileMetadataProvider::Indexed(index) if index.has_stored_schema
            );
            let plan = self.core.resolve_plan(projection, expand_blobs).await?;
            self.core
                .read_plan_tasks(&plan, params, batch_size, filter)
                .await
        })
        .await
    }

    /// Runs [`CoreFieldDecoderStrategy::rows_that_may_match`] on the single field of `projection`.
    pub async fn rows_that_may_match(
        &self,
        projection: &ReaderProjection,
        ranges: &[Range<u64>],
        predicate: &dyn ValuePredicate,
    ) -> Result<Option<Vec<Range<u64>>>> {
        let [field] = projection.schema.fields.as_slice() else {
            return Err(Error::invalid_input(format!(
                "rows_that_may_match needs a projection of one field, got {} fields",
                projection.schema.fields.len()
            )));
        };
        let (prepared, _) = self
            .core
            .read_projection
            .prepare(
                &self.core.metadata_provider,
                projection,
                &self.core.scheduler,
                &self.core.cache,
            )
            .await?;
        let column_info = prepared
            .decoder_projection
            .column_indices
            .first()
            .and_then(|column_index| prepared.column_infos.get(*column_index as usize))
            .ok_or_else(|| {
                Error::internal(format!(
                    "no column metadata was prepared for field {}",
                    field.name
                ))
            })?;
        CoreFieldDecoderStrategy::from_decoder_config(&self.core.options.decoder_config)
            .rows_that_may_match(
                field,
                column_info.clone(),
                ranges,
                predicate,
                self.core.scheduler.clone(),
                self.core.cache.clone(),
            )
            .await
    }
}

/// What the estimate needs to know about one leaf column.
#[derive(Clone, Copy)]
struct LeafColumn {
    /// Read for list structure only, so its values' pages are skipped.
    structure_only: bool,
    /// Decoded bytes per row, where the type fixes it.
    row_width: Option<f64>,
}

/// Each leaf column of `fields`, in column order. The enclosing fields pass
/// down whether they are read for list structure only, and how many values
/// of `fields` each row holds, which fixed-size lists multiply and other
/// lists leave unknown.
fn leaf_columns(
    fields: &[lance_core::datatypes::Field],
    list_structure: &BTreeMap<i32, ListReadMode>,
    structure_only: bool,
    values_per_row: Option<f64>,
    columns: &mut Vec<LeafColumn>,
) {
    for field in fields {
        let data_type = field.data_type();
        let structure_only = structure_only || list_structure.contains_key(&field.id);
        if field.children.is_empty() || field.is_blob() || field.is_packed_struct() {
            let width = (field.children.is_empty() && !field.is_blob())
                .then(|| fixed_width(&data_type))
                .flatten();
            columns.push(LeafColumn {
                structure_only,
                row_width: values_per_row.zip(width).map(|(n, width)| n * width),
            });
        } else {
            let values_per_row = match data_type {
                DataType::FixedSizeList(_, size) => values_per_row.map(|n| n * size as f64),
                DataType::Struct(_) => values_per_row,
                _ => None,
            };
            leaf_columns(
                &field.children,
                list_structure,
                structure_only,
                values_per_row,
                columns,
            );
        }
    }
}

/// The decoded bytes of one value of `data_type`, if every value takes the same.
fn fixed_width(data_type: &DataType) -> Option<f64> {
    match data_type {
        DataType::Boolean => Some(0.125),
        DataType::FixedSizeBinary(width) => Some(*width as f64),
        DataType::FixedSizeList(item, size) => {
            fixed_width(item.data_type()).map(|width| width * *size as f64)
        }
        _ => data_type.primitive_width().map(|width| width as f64),
    }
}

/// What reading `ranges` (sorted and disjoint) of `columns` loads, walking
/// each column's pages and the ranges together.
///
/// A range loads the encoded units holding its rows: whole chunks of a
/// mini-block page, after the page's chunk metadata, repetition index and
/// dictionary; a proportional share of other pages. Parts at most
/// `coalesce_gap` bytes apart are read together with the bytes between them.
fn estimate_read_in_ranges<'a>(
    columns: impl Iterator<Item = (&'a Arc<ColumnInfo>, Option<f64>)>,
    ranges: &[Range<u64>],
    num_rows: u64,
    coalesce_gap: u64,
) -> ReadEstimate {
    debug_assert!(
        ranges.windows(2).all(|pair| pair[0].end <= pair[1].start),
        "ranges must be sorted and disjoint: {ranges:?}"
    );
    let mut bytes = 0.0;
    let mut decoded_bytes = 0.0;
    let mut unknown_bytes = 0.0;
    for (column, row_width) in columns {
        // Pages count their column's own values, such as a fixed-size list's
        // items, so scale them to the file's rows; a page's starting row (its
        // priority) is already in rows.
        let column_rows: u64 = column.page_infos.iter().map(|page| page.num_rows).sum();
        if column_rows == 0 || num_rows == 0 {
            continue;
        }
        let values_per_row = column_rows as f64 / num_rows as f64;
        // Older files leave the priority at zero, so fall back to counting rows
        // from the first page.
        let mut next_start = 0.0;
        // The first range that may overlap the current page or a later one.
        let mut first_range = 0;
        for page in column.page_infos.iter() {
            let page_rows = page.num_rows as f64 / values_per_row;
            let start = if page.priority > 0 {
                page.priority as f64
            } else {
                next_start
            };
            let end = start + page_rows;
            next_start = end;
            // Pages are in row order: none past the last range is read.
            if ranges.last().is_none_or(|last| last.end as f64 <= start) {
                break;
            }
            if page.num_rows == 0 {
                continue;
            }
            while first_range < ranges.len() && ranges[first_range].end as f64 <= start {
                first_range += 1;
            }
            let overlapping: Vec<(f64, f64)> = ranges[first_range..]
                .iter()
                .take_while(|range| (range.start as f64) < end)
                .map(|range| ((range.start as f64).max(start), (range.end as f64).min(end)))
                .filter(|(from, to)| from < to)
                .collect();
            if overlapping.is_empty() {
                continue;
            }
            let page_bytes: u64 = page
                .buffer_offsets_and_sizes
                .iter()
                .map(|(_, size)| size)
                .sum();
            let page_bytes = page_bytes as f64;
            // The parts of the page the ranges load, in page byte offsets.
            let (fixed, loaded): (f64, Vec<(f64, f64)>) = match mini_block_chunks(page) {
                Some((num_chunks, data_bytes)) => {
                    // Chunks are assumed to hold equal shares of the page's rows.
                    let rows_per_chunk = page_rows / num_chunks as f64;
                    let chunk_bytes = data_bytes as f64 / num_chunks as f64;
                    let loaded = overlapping
                        .iter()
                        .map(|(from, to)| {
                            let first = ((from - start) / rows_per_chunk).floor();
                            let last = ((to - start) / rows_per_chunk)
                                .ceil()
                                .min(num_chunks as f64);
                            (first * chunk_bytes, last * chunk_bytes)
                        })
                        .collect();
                    (page_bytes - data_bytes as f64, loaded)
                }
                None => {
                    let bytes_per_row = page_bytes / page_rows;
                    let loaded = overlapping
                        .iter()
                        .map(|(from, to)| {
                            ((from - start) * bytes_per_row, (to - start) * bytes_per_row)
                        })
                        .collect();
                    (0.0, loaded)
                }
            };
            let mut units = 0.0;
            let mut loaded_end: Option<f64> = None;
            for (from, to) in loaded {
                let from = loaded_end.map_or(from, |end| from.max(end));
                if to <= from {
                    continue;
                }
                units += to - from;
                // The bytes between two loaded parts are read too when the
                // parts are close enough to be read together.
                if let Some(end) = loaded_end
                    && from - end <= coalesce_gap as f64
                {
                    units += from - end;
                }
                loaded_end = Some(to);
            }
            // The frozen 2.0 and unstable 2.3 encodings read more around a range
            // than its rows; allow one coalescing gap per range for them.
            if !matches!(page.encoding, PageEncoding::Structural(_)) {
                units += (overlapping.len() as u64).saturating_mul(coalesce_gap) as f64;
            }
            let loaded = (fixed + units).min(page_bytes);
            bytes += loaded;
            let rows: f64 = overlapping.iter().map(|(from, to)| to - from).sum();
            decoded_bytes += match row_width {
                Some(row_width) => rows * row_width,
                None => {
                    unknown_bytes += loaded;
                    loaded
                }
            };
        }
    }
    ReadEstimate {
        bytes: bytes.ceil() as u64,
        decoded_bytes: decoded_bytes.ceil() as u64,
        unknown_bytes: unknown_bytes.ceil() as u64,
    }
}

/// The number of chunks of a mini-block page and the size of its chunk data,
/// or `None` for other layouts.
fn mini_block_chunks(page: &PageInfo) -> Option<(u64, u64)> {
    let buffers = mini_block_buffers(page)?;
    Some((buffers.num_chunks(), buffers.chunk_data.1))
}

/// A mini-block page's buffers, read as its scheduler reads them.
fn mini_block_buffers(page: &PageInfo) -> Option<MiniBlockBuffers> {
    let PageEncoding::Structural(layout) = &page.encoding else {
        return None;
    };
    let Some(page_layout::Layout::MiniBlockLayout(mini_block)) = &layout.layout else {
        return None;
    };
    MiniBlockBuffers::try_new(&page.buffer_offsets_and_sizes, mini_block).ok()
}

/// Inspects a page and returns a String describing the page's encoding
pub fn describe_encoding(page: &pbfile::column_metadata::Page) -> String {
    if let Some(encoding) = &page.encoding {
        if let Some(style) = &encoding.location {
            match style {
                pbfile::encoding::Location::Indirect(indirect) => {
                    format!(
                        "IndirectEncoding(pos={},size={})",
                        indirect.buffer_location, indirect.buffer_length
                    )
                }
                pbfile::encoding::Location::Direct(direct) => {
                    let encoding_any =
                        prost_types::Any::decode(Bytes::from(direct.encoding.clone()))
                            .expect("failed to deserialize encoding as protobuf");
                    if encoding_any.type_url == "/lance.encodings.ArrayEncoding" {
                        let encoding = encoding_any.to_msg::<pbenc::ArrayEncoding>();
                        match encoding {
                            Ok(encoding) => {
                                format!("{:#?}", encoding)
                            }
                            Err(err) => {
                                format!("Unsupported(decode_err={})", err)
                            }
                        }
                    } else if encoding_any.type_url == "/lance.encodings21.PageLayout" {
                        let encoding = encoding_any.to_msg::<pbenc21::PageLayout>();
                        match encoding {
                            Ok(encoding) => {
                                format!("{:#?}", encoding)
                            }
                            Err(err) => {
                                format!("Unsupported(decode_err={})", err)
                            }
                        }
                    } else if encoding_any.type_url == "/lance.encodings23.PlanarLayout" {
                        match encoding_any.to_msg::<lance_encoding::format::pb23::PlanarLayout>() {
                            Ok(encoding) => format!("{encoding:#?}"),
                            Err(err) => format!("Unsupported(decode_err={err})"),
                        }
                    } else {
                        format!("Unrecognized(type_url={})", encoding_any.type_url)
                    }
                }
                pbfile::encoding::Location::None(_) => "NoEncodingDescription".to_string(),
            }
        } else {
            "MISSING STYLE".to_string()
        }
    } else {
        "MISSING".to_string()
    }
}

pub trait EncodedBatchReaderExt {
    fn try_from_mini_lance(bytes: Bytes, schema: &Schema) -> Result<Self>
    where
        Self: Sized;
    fn try_from_self_described_lance(bytes: Bytes) -> Result<Self>
    where
        Self: Sized;
}

impl EncodedBatchReaderExt for EncodedBatch {
    fn try_from_mini_lance(bytes: Bytes, schema: &Schema) -> Result<Self>
    where
        Self: Sized,
    {
        let footer = FileReader::decode_footer(&bytes)?;
        let file_version = FileReader::current_file_version(&footer)?;
        FileReader::validate_footer(&footer, bytes.len() as u64)?;
        // The file has no descriptor of its own, so check the caller's schema.
        if let Some(message) = FileReader::decimal32_and_decimal64_violation(schema, file_version) {
            return Err(Error::corrupt_file_named("mini-lance file", message));
        }
        let projection = versions::reader_projection_from_whole_schema(schema, file_version);

        // Next, read the metadata for the columns
        // This is both the column metadata and the CMO table
        let column_metadata_start = footer.column_meta_start as usize;
        let column_metadata_end = footer.global_buff_offsets_start as usize;
        let column_metadata_bytes = bytes.slice(column_metadata_start..column_metadata_end);
        let column_metadatas =
            FileReader::read_all_column_metadata(column_metadata_bytes, &footer)?;

        let page_table = versions::decode_column_metadata(file_version, &column_metadatas)?;

        Ok(Self {
            data: bytes,
            num_rows: page_table
                .first()
                .map(|col| col.page_infos.iter().map(|page| page.num_rows).sum::<u64>())
                .unwrap_or(0),
            page_table,
            top_level_columns: projection.column_indices,
            schema: Arc::new(schema.clone()),
        })
    }

    fn try_from_self_described_lance(bytes: Bytes) -> Result<Self>
    where
        Self: Sized,
    {
        let footer = FileReader::decode_footer(&bytes)?;
        let file_version = FileReader::current_file_version(&footer)?;

        let file_len = bytes.len() as u64;
        FileReader::validate_footer(&footer, file_len)?;
        let gbo_table = FileReader::do_decode_gbo_table(
            &bytes.slice(footer.global_buff_offsets_start as usize..),
            &footer,
        )?;
        FileReader::validate_gbo_table(&gbo_table, file_len, file_version)?;
        if gbo_table.is_empty() {
            return Err(Error::internal(
                "File did not contain any global buffers, schema expected".to_string(),
            ));
        }
        let schema_range = gbo_table[0].checked_range(0, file_len)?;
        let schema_start = schema_range.start as usize;
        let schema_end = schema_range.end as usize;

        let schema_bytes = bytes.slice(schema_start..schema_end);
        let (_, schema) = FileReader::decode_schema(schema_bytes, file_version)?;
        let projection = versions::reader_projection_from_whole_schema(&schema, file_version);

        // Next, read the metadata for the columns
        // This is both the column metadata and the CMO table
        let column_metadata_start = footer.column_meta_start as usize;
        let column_metadata_end = footer.global_buff_offsets_start as usize;
        let column_metadata_bytes = bytes.slice(column_metadata_start..column_metadata_end);
        let column_metadatas =
            FileReader::read_all_column_metadata(column_metadata_bytes, &footer)?;

        let page_table = versions::decode_column_metadata(file_version, &column_metadatas)?;

        Ok(Self {
            data: bytes,
            num_rows: page_table
                .first()
                .map(|col| col.page_infos.iter().map(|page| page.num_rows).sum::<u64>())
                .unwrap_or(0),
            page_table,
            top_level_columns: projection.column_indices,
            schema: Arc::new(schema),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{BTreeMap, HashMap},
        pin::Pin,
        process::Command,
        sync::{Arc, Mutex},
    };

    use arrow_array::{
        Array, ArrayRef, Date32Array, Date64Array, Decimal32Array, DictionaryArray,
        DurationNanosecondArray, FixedSizeListArray, Float32Array, Int8Array, Int16Array,
        Int32Array, Int64Array, LargeBinaryArray, ListArray, RecordBatch, RecordBatchIterator,
        StringArray, StructArray, Time32SecondArray, Time64NanosecondArray,
        TimestampMicrosecondArray, TimestampNanosecondArray, UInt8Array, UInt16Array, UInt32Array,
        UInt64Array,
        builder::{ListBuilder, StringBuilder},
        cast::AsArray,
        types::{Float32Type, Float64Type, Int8Type, Int32Type, UInt8Type, UInt32Type, UInt64Type},
    };
    use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
    use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema};
    use arrow_select::concat::concat_batches;
    use bytes::Bytes;
    use futures::{StreamExt, prelude::stream::TryStreamExt};
    use lance_arrow::{BLOB_META_KEY, RecordBatchExt};
    use lance_core::{ArrowResult, cache::LanceCache, datatypes::Schema};
    use lance_datagen::{ArrayGeneratorExt, BatchCount, ByteCount, RowCount, array, gen_batch};
    use lance_encoding::format::pb23::{self, compressive_encoding::Compression};
    use lance_encoding::{
        constants::{
            COMPRESSION_META_KEY, MINICHUNK_SIZE_META_KEY, STRUCTURAL_ENCODING_FULLZIP,
            STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_MINIBLOCK,
            STRUCTURAL_ENCODING_SPARSE,
        },
        decoder::{
            DecodeBatchScheduler, DecoderPlugins, EncodedBatchLayout, FilterExpression,
            PageEncoding, ReadBatchTask, decode_batch,
        },
        encoder::{EncodedBatch, EncodingOptions, encode_batch},
        encodings::logical::primitive::miniblock::MAX_MINIBLOCK_VALUES,
        format::metadata::{self, page_layout::Layout},
    };
    use lance_io::{
        ReadBatchParams, scheduler::IoStats, stream::RecordBatchStream, utils::CachedFileSize,
    };
    use log::debug;
    use prost::Message;
    use rstest::rstest;
    use tokio::sync::mpsc;

    use crate::reader::{
        EncodedBatchReaderExt, FileReader, FileReaderOptions, ProjectedFileReader, ReaderProjection,
    };
    use crate::testing::{FsFixture, WrittenFile, open_lance_file, test_cache, write_lance_file};
    use crate::version::{ConcreteFileVersion, LanceFileVersion};
    use crate::versions;
    use crate::writer::{FileWriterOptions, PAGE_BUFFER_ALIGNMENT};
    use lance_encoding::decoder::DecoderConfig;

    async fn open_integer_bitpacking_file(fs: &FsFixture) -> FileReader {
        let scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        FileReader::try_open(
            scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap()
    }

    fn chunked_file_value_compression(
        encoding: &PageEncoding,
    ) -> &metadata::compressive_encoding::Compression {
        match encoding {
            PageEncoding::Planar(layout) => {
                use lance_encoding::format::pb23::value_plane::Codec;
                let Some(Codec::Chunked(values)) = layout
                    .values
                    .as_ref()
                    .and_then(|plane| plane.codec.as_ref())
                else {
                    panic!("expected planar chunked values in {layout:?}");
                };
                values
                    .compression
                    .as_ref()
                    .unwrap()
                    .compression
                    .as_ref()
                    .unwrap()
            }
            PageEncoding::Structural(layout) => {
                let Some(metadata::page_layout::Layout::MiniBlockLayout(layout)) =
                    layout.layout.as_ref()
                else {
                    panic!("expected structural mini-block values in {layout:?}");
                };
                layout
                    .value_compression
                    .as_ref()
                    .unwrap()
                    .compression
                    .as_ref()
                    .unwrap()
            }
            PageEncoding::Legacy(_) => panic!("expected mini-block values"),
        }
    }

    async fn read_integer_bitpacking_file(
        reader: &FileReader,
        params: ReadBatchParams,
    ) -> RecordBatch {
        let stream = reader
            .read_stream(params, 941, 2, FilterExpression::no_filter())
            .await
            .unwrap();
        let schema = stream.schema();
        concat_batches(&schema, &stream.try_collect::<Vec<_>>().await.unwrap()).unwrap()
    }

    #[tokio::test]
    async fn test_integer_bitpacking_file_physical_types() {
        let narrow = || (0..283).map(|i| (i * 5 % 11) as i64 - 5);
        // High cardinality keeps the default writer from using dictionary indices for 64-bit values.
        let stride = || -141i64..142;
        let base = 1_700_000_000_000_000i64;
        let arrays: Vec<(&str, ArrayRef)> = vec![
            (
                "i8",
                Arc::new(Int8Array::from(
                    narrow().map(|v| v as i8).collect::<Vec<_>>(),
                )),
            ),
            (
                "i16",
                Arc::new(Int16Array::from(
                    narrow().map(|v| v as i16).collect::<Vec<_>>(),
                )),
            ),
            (
                "i32",
                Arc::new(Int32Array::from(
                    narrow().map(|v| v as i32).collect::<Vec<_>>(),
                )),
            ),
            (
                "i64",
                Arc::new(Int64Array::from(stride().collect::<Vec<_>>())),
            ),
            (
                "u8",
                Arc::new(UInt8Array::from(
                    narrow().map(|v| (240 + v) as u8).collect::<Vec<_>>(),
                )),
            ),
            (
                "u16",
                Arc::new(UInt16Array::from(
                    narrow().map(|v| (60_000 + v) as u16).collect::<Vec<_>>(),
                )),
            ),
            (
                "u32",
                Arc::new(UInt32Array::from(
                    narrow()
                        .map(|v| (3_000_000_000 + v) as u32)
                        .collect::<Vec<_>>(),
                )),
            ),
            (
                "u64",
                Arc::new(UInt64Array::from(
                    stride().map(|v| (base + v) as u64).collect::<Vec<_>>(),
                )),
            ),
            (
                "date32",
                Arc::new(Date32Array::from(
                    narrow().map(|v| v as i32).collect::<Vec<_>>(),
                )),
            ),
            (
                "date64",
                Arc::new(Date64Array::from(
                    stride().map(|v| 86_400_000 * v).collect::<Vec<_>>(),
                )),
            ),
            (
                "time32",
                Arc::new(Time32SecondArray::from(
                    narrow().map(|v| (40_000 + v) as i32).collect::<Vec<_>>(),
                )),
            ),
            (
                "time64",
                Arc::new(Time64NanosecondArray::from(
                    stride().map(|v| 40_000_000_000 + v).collect::<Vec<_>>(),
                )),
            ),
            (
                "duration",
                Arc::new(DurationNanosecondArray::from(stride().collect::<Vec<_>>())),
            ),
            (
                "timestamp_ns",
                Arc::new(
                    TimestampNanosecondArray::from(
                        stride().map(|v| base * 1000 + v).collect::<Vec<_>>(),
                    )
                    .with_timezone("UTC"),
                ),
            ),
            (
                "timestamp_us",
                Arc::new(TimestampMicrosecondArray::from(
                    stride().map(|v| base + v).collect::<Vec<_>>(),
                )),
            ),
        ];
        let batch = RecordBatch::try_from_iter(arrays).unwrap();
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch.clone())].into_iter(), batch.schema()),
            &fs,
            ConcreteFileVersion::V2_3,
            FileWriterOptions::default(),
        )
        .await;
        let reader = open_integer_bitpacking_file(&fs).await;
        for (column, field) in reader
            .metadata()
            .column_infos
            .iter()
            .zip(batch.schema().fields())
        {
            for page in column.page_infos.iter() {
                let metadata::compressive_encoding::Compression::IntegerBitpacking(desc) =
                    chunked_file_value_compression(&page.encoding)
                else {
                    panic!(
                        "{} did not select integer bitpacking: {:?}",
                        field.name(),
                        page.encoding
                    );
                };
                assert_eq!(
                    Some(desc.bits_per_value as usize / 8),
                    field.data_type().primitive_width()
                );
            }
        }
        let actual = read_integer_bitpacking_file(&reader, ReadBatchParams::RangeFull).await;
        assert_eq!(actual.columns(), batch.columns());
    }

    #[rstest]
    #[case::dense(false)]
    #[case::sparse(true)]
    #[tokio::test]
    async fn test_integer_bitpacking_file_scan_range_take(#[case] sparse: bool) {
        use lance_encoding::format::pb23;
        let mut field = Field::new("id", DataType::Int64, true);
        if sparse {
            field = field.with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )]));
        }
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        const BATCH_ROWS: usize = 2317;
        let batches = (0..3)
            .map(|batch_id| {
                let rows = batch_id * BATCH_ROWS..(batch_id + 1) * BATCH_ROWS;
                let validity =
                    NullBuffer::from(rows.clone().map(|i| i % 113 != 0).collect::<Vec<_>>());
                let values = rows
                    .map(|i| {
                        let value = 1_700_000_000_000i64 + i as i64 * 100 + (i % 7) as i64;
                        if i == 93 {
                            value.wrapping_add(i64::MIN)
                        } else {
                            value
                        }
                    })
                    .collect::<Vec<_>>();
                let array = Int64Array::new(values.into(), Some(validity));
                RecordBatch::try_new(schema.clone(), vec![Arc::new(array)]).unwrap()
            })
            .collect::<Vec<_>>();
        let expected = concat_batches(&schema, &batches).unwrap();
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
            &fs,
            ConcreteFileVersion::V2_3,
            FileWriterOptions {
                data_cache_bytes: Some(1),
                ..Default::default()
            },
        )
        .await;
        let reader = open_integer_bitpacking_file(&fs).await;
        let file = fs.object_store.read_one_all(&fs.tmp_path).await.unwrap();
        let pages = &reader.metadata().column_infos[0].page_infos;
        assert_eq!(pages.len(), 3);
        let max_chunk_values = (*MAX_MINIBLOCK_VALUES).min(1024);
        for page in pages.iter() {
            let PageEncoding::Planar(layout) = &page.encoding else {
                panic!("expected planar pages")
            };
            assert_eq!(layout.sparse().is_some(), sparse);
            assert!(matches!(
                chunked_file_value_compression(&page.encoding),
                metadata::compressive_encoding::Compression::IntegerBitpacking(_)
            ));
            let Some(pb23::value_plane::Codec::Chunked(values)) =
                layout.values.as_ref().unwrap().codec.as_ref()
            else {
                panic!()
            };
            assert_eq!(values.levels.is_some(), !sparse);

            let (offset, size) = page.buffer_offsets_and_sizes[0];
            let (words, remainder) =
                file[offset as usize..(offset + size) as usize].as_chunks::<4>();
            assert!(remainder.is_empty());
            let (last, nonfinal) = words.split_last().unwrap();
            let mut remaining = BATCH_ROWS as u64;
            for word in nonfinal {
                let count = 1_u64 << (u32::from_le_bytes(*word) & 15);
                assert!(
                    count <= max_chunk_values,
                    "chunk count {count} exceeds {max_chunk_values}"
                );
                remaining = remaining.checked_sub(count).unwrap();
            }
            assert_eq!(u32::from_le_bytes(*last) & 15, 0);
            assert!(
                (1..=max_chunk_values).contains(&remaining),
                "invalid tail count {remaining}"
            );
        }
        let all = read_integer_bitpacking_file(&reader, ReadBatchParams::RangeFull).await;
        assert_eq!(all.columns(), expected.columns());
        let selection = 1019..(BATCH_ROWS + 1072);
        let range =
            read_integer_bitpacking_file(&reader, ReadBatchParams::Range(selection.clone())).await;
        assert_eq!(
            range.columns(),
            expected.slice(selection.start, selection.len()).columns()
        );
        let points =
            UInt32Array::from(vec![0, 1, 93, 113, 513, 1023, 1024, 2316, 2317, 4471, 6950]);
        let taken =
            read_integer_bitpacking_file(&reader, ReadBatchParams::Indices(points.clone())).await;
        assert_eq!(
            taken.column(0),
            &arrow_select::take::take(expected.column(0), &points, None).unwrap()
        );
    }

    #[tokio::test]
    async fn test_integer_bitpacking_file_selection_accounts_for_levels() {
        // The 19 values span 44 bits. With no levels, the Flat and FOR chunk data
        // both round up to 192 bytes. With definition levels, Flat needs 256
        // bytes while FOR still fits in 192.
        let extreme = (1i64 << 43) - 1;
        let values = Int64Array::from(
            (0..19)
                .map(|row| match row {
                    1 => Some(-extreme),
                    2 => Some(extreme),
                    // Keep the definition stream large enough to cross a buffer boundary.
                    row if row > 3 && row % 2 == 0 => None,
                    _ => Some(i64::from(row)),
                })
                .collect::<Vec<_>>(),
        );
        let batch = RecordBatch::try_from_iter([("id", Arc::new(values) as ArrayRef)]).unwrap();
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch.clone())].into_iter(), batch.schema()),
            &fs,
            ConcreteFileVersion::V2_3,
            FileWriterOptions::default(),
        )
        .await;
        let reader = open_integer_bitpacking_file(&fs).await;
        let page = &reader.metadata().column_infos[0].page_infos[0];
        assert!(
            matches!(
                chunked_file_value_compression(&page.encoding),
                metadata::compressive_encoding::Compression::IntegerBitpacking(_)
            ),
            "unexpected page encoding {:?}",
            page.encoding
        );
        assert_eq!(page.buffer_offsets_and_sizes[1].1.next_multiple_of(64), 192);
        let actual = read_integer_bitpacking_file(&reader, ReadBatchParams::RangeFull).await;
        assert_eq!(actual.columns(), batch.columns());
    }

    #[rstest]
    #[case::full_width(ConcreteFileVersion::V2_3, "random", None, "flat")]
    #[case::existing_bitpacking(ConcreteFileVersion::V2_3, "narrow", None, "inline")]
    #[case::explicit_none(ConcreteFileVersion::V2_3, "stride", Some("none"), "flat")]
    // Integer bitpacking stores a constant stride in a few bytes per chunk,
    // well below what zstd produces for the same page.
    #[case::explicit_zstd(ConcreteFileVersion::V2_3, "stride", Some("zstd"), "integer")]
    #[case::v2_0(ConcreteFileVersion::V2_0, "stride", None, "legacy")]
    #[case::v2_1(ConcreteFileVersion::V2_1, "stride", None, "inline")]
    #[case::v2_2(ConcreteFileVersion::V2_2, "stride", None, "inline")]
    #[tokio::test]
    async fn test_integer_bitpacking_file_fallback(
        #[case] version: ConcreteFileVersion,
        #[case] workload: &str,
        #[case] compression: Option<&str>,
        #[case] expected_codec: &str,
    ) {
        use metadata::compressive_encoding::Compression;
        let mut state = 0x432f_27b0_d619_50bau64;
        let values = (0..2048)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                match workload {
                    "random" => state,
                    "narrow" => state & 2047,
                    "stride" => 1_700_000_000_000_000 + 177 * i,
                    _ => unreachable!(),
                }
            })
            .collect::<Vec<_>>();
        let mut field = Field::new("values", DataType::UInt64, false);
        if let Some(compression) = compression {
            field = field.with_metadata(HashMap::from([(
                lance_encoding::constants::COMPRESSION_META_KEY.to_string(),
                compression.to_string(),
            )]));
        }
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(UInt64Array::from(values))])
            .unwrap();
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch.clone())].into_iter(), schema),
            &fs,
            version,
            FileWriterOptions::default(),
        )
        .await;
        let reader = open_integer_bitpacking_file(&fs).await;
        assert_eq!(reader.metadata().version, version);
        for page in reader.metadata().column_infos[0].page_infos.iter() {
            let actual_codec = if matches!(page.encoding, PageEncoding::Legacy(_)) {
                "legacy"
            } else {
                match chunked_file_value_compression(&page.encoding) {
                    Compression::Flat(_) => "flat",
                    Compression::InlineBitpacking(_) => "inline",
                    Compression::General(_) => "general",
                    Compression::IntegerBitpacking(_) => "integer",
                    other => panic!("unexpected compression {other:?}"),
                }
            };
            assert_eq!(actual_codec, expected_codec);
        }
        let actual = read_integer_bitpacking_file(&reader, ReadBatchParams::RangeFull).await;
        assert_eq!(actual.columns(), batch.columns());
    }

    fn footer_version(bytes: &[u8]) -> (u16, u16) {
        let version_start = bytes.len() - 8;
        (
            u16::from_le_bytes([bytes[version_start], bytes[version_start + 1]]),
            u16::from_le_bytes([bytes[version_start + 2], bytes[version_start + 3]]),
        )
    }

    #[rstest]
    #[tokio::test]
    async fn repeated_variable_values_across_pages(
        #[values(
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Binary,
            DataType::LargeBinary
        )]
        data_type: DataType,
    ) {
        let batches = (0..4)
            .map(|page| {
                let values = StringArray::from_iter((0..128).map(|row| {
                    if row % 13 == 0 {
                        return None;
                    }
                    Some(match page {
                        0 => "left".to_owned(),
                        1 if row % 2 == 0 => String::new(),
                        1 => "dictionary entry β".to_owned(),
                        2 => "right".to_owned(),
                        _ => format!("unique value {row}"),
                    })
                }));
                let array = arrow_cast::cast(&values, &data_type).unwrap();
                RecordBatch::try_from_iter([("payload", array)]).unwrap()
            })
            .collect::<Vec<_>>();
        let schema = batches[0].schema();
        let expected = concat_batches(&schema, &batches).unwrap();
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions {
                data_cache_bytes: Some(1),
                ..Default::default()
            },
        )
        .await;
        let reader = FileReader::try_open(
            fs.scheduler
                .open_file(&fs.tmp_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let pages = &reader.metadata().column_infos[0].page_infos;
        assert_eq!(pages.len(), 4);
        let layouts = pages
            .iter()
            .map(|page| match &page.encoding {
                PageEncoding::Structural(layout) => layout.layout.as_ref().unwrap(),
                other => panic!("unexpected page encoding: {other:?}"),
            })
            .collect::<Vec<_>>();
        assert!(matches!(layouts[0], Layout::ConstantLayout(_)));
        assert!(
            matches!(layouts[1], Layout::MiniBlockLayout(layout) if layout.dictionary.is_some())
        );
        assert!(matches!(layouts[2], Layout::ConstantLayout(_)));
        assert!(
            matches!(layouts[3], Layout::MiniBlockLayout(layout) if layout.dictionary.is_none())
        );

        // The first read bridges three pages. The second reaches a page without
        // a direct decode plan and must preserve the already prepared dictionary.
        for end in [350, 500] {
            let range = 64..end;
            let batch = reader
                .read_stream(
                    ReadBatchParams::Range(range.clone()),
                    range.len() as u32,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert_eq!(batch.len(), 1);
            assert_eq!(
                batch[0].column(0),
                expected.slice(range.start, range.len()).column(0)
            );
        }
    }

    #[tokio::test]
    async fn constant_list_leaves_across_pages() {
        let batches = ["", "β"].map(|scalar| {
            let mut list = ListBuilder::new(StringBuilder::new());
            list.append(false);
            list.append(true);
            list.values().append_value(scalar);
            list.values().append_null();
            list.values().append_value(scalar);
            list.append(true);
            RecordBatch::try_from_iter([("payload", Arc::new(list.finish()) as _)]).unwrap()
        });
        let schema = batches[0].schema();
        let expected = concat_batches(&schema, &batches).unwrap();
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions {
                data_cache_bytes: Some(1),
                ..Default::default()
            },
        )
        .await;
        let batches = crate::testing::read_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FilterExpression::no_filter(),
        )
        .await;
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].column(0), expected.column(0));
    }

    #[rstest]
    #[tokio::test]
    async fn test_list_structure_multiple_pages_omit_payload(
        #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)]
        version: ConcreteFileVersion,
        #[values(
            lance_encoding::decoder::ListReadMode::Length,
            lance_encoding::decoder::ListReadMode::NonEmpty
        )]
        mode: lance_encoding::decoder::ListReadMode,
    ) {
        let payloads = (1..=3)
            .map(|seed| {
                let mut state = seed * 0x9E37_79B9_u64;
                (0..4096)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state as u8
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let item = Arc::new(Field::new("item", DataType::LargeBinary, true));
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "images",
            DataType::List(item.clone()),
            true,
        )]));
        let batches = payloads
            .iter()
            .map(|payload| {
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(ListArray::new(
                        item.clone(),
                        OffsetBuffer::new(vec![0_i32, 1].into()),
                        Arc::new(arrow_array::LargeBinaryArray::from_iter_values([payload])),
                        None,
                    )) as arrow_array::ArrayRef],
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let fs = FsFixture::default();
        let written = write_lance_file(
            RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
            &fs,
            version,
            FileWriterOptions {
                data_cache_bytes: Some(1),
                max_page_bytes: Some(4096),
                ..Default::default()
            },
        )
        .await;
        let raw = fs.object_store.read_one_all(&fs.tmp_path).await.unwrap();
        let payload_ranges = payloads
            .iter()
            .map(|payload| {
                let start = raw
                    .windows(payload.len())
                    .position(|bytes| bytes == payload)
                    .expect("inline uncompressed fixture payload");
                start as u64..(start + payload.len()) as u64
            })
            .collect::<Vec<_>>();
        fs.object_store.io_stats_incremental();
        let scheduler = fs
            .scheduler
            .open_reader(fs.object_store.open(&fs.tmp_path).await.unwrap().into());
        let field_id = written.schema.field("images").unwrap().id;
        let cache = test_cache();
        let options = FileReaderOptions {
            decoder_config: DecoderConfig {
                list_structure: Arc::new(BTreeMap::from([(field_id, mode)])),
                cache_repetition_index: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let reader = FileReader::try_open(
            scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &cache,
            options,
        )
        .await
        .unwrap();
        assert!(
            reader.metadata().column_infos[0].page_infos.len() >= 2,
            "must exercise initialization across page gaps"
        );
        let batches = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                1,
                2,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
        for batch in batches {
            assert_eq!(batch.column(0).as_list::<i32>().value_length(0), 1);
        }
        let stats = fs.object_store.io_stats_incremental();
        assert!(stats.read_iops > 0);
        for request in stats.requests {
            if let Some(range) = request.range {
                assert!(
                    !payload_ranges
                        .iter()
                        .any(|payload| range.start < payload.end && payload.start < range.end),
                    "metadata initialization or data read crossed a payload: {range:?}"
                );
            } else {
                assert_eq!(request.method, "head");
            }
        }
        let cached_batches = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                1,
                2,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(
            cached_batches
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>(),
            3
        );
        assert_eq!(
            fs.object_store.io_stats_incremental().read_iops,
            0,
            "repeated structural reads should reuse cached metadata without retaining payloads"
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_list_structure_long_rows(
        #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)]
        version: ConcreteFileVersion,
        #[values(false, true)] nested_struct: bool,
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
    ) {
        // The middle list crosses chunk boundaries. Unique fixed-width payloads
        // also exercise omission without relying on binary length headers.
        let mut state = 0x9E37_79B9_u64;
        let payloads = (0..3000)
            .map(|_| {
                (0..32)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state as u8
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let leaf_field = Arc::new(Field::new("item", DataType::FixedSizeBinary(32), false));
        let leaf: arrow_array::ArrayRef =
            Arc::new(arrow_array::FixedSizeBinaryArray::try_from_iter(payloads.iter()).unwrap());
        let (field, values): (_, arrow_array::ArrayRef) = if nested_struct {
            let fields: Fields = vec![leaf_field].into();
            (
                Arc::new(Field::new("item", DataType::Struct(fields.clone()), false)),
                Arc::new(arrow_array::StructArray::new(fields, vec![leaf], None)),
            )
        } else {
            (leaf_field, leaf)
        };
        let lists = Arc::new(ListArray::new(
            field,
            OffsetBuffer::new(vec![0_i32, 0, 1, 2050, 2050, 2700, 3000].into()),
            values,
            Some(NullBuffer::from(vec![false, true, true, true, true, true])),
        ));
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("items", lists.data_type().clone(), true).with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                structural_encoding.to_string(),
            )])),
        ]));
        let batch = RecordBatch::try_new(schema.clone(), vec![lists]).unwrap();
        let fs = FsFixture::default();
        let written = write_lance_file(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &fs,
            version,
            FileWriterOptions::default(),
        )
        .await;
        let raw = fs.object_store.read_one_all(&fs.tmp_path).await.unwrap();
        let payload_ranges = [0, 1024, 2999].map(|index| {
            let start = raw
                .windows(32)
                .position(|bytes| bytes == payloads[index])
                .unwrap();
            start as u64..(start + 32) as u64
        });
        fs.object_store.io_stats_incremental();
        let scheduler = fs
            .scheduler
            .open_reader(fs.object_store.open(&fs.tmp_path).await.unwrap().into());
        let options = FileReaderOptions {
            decoder_config: DecoderConfig {
                list_structure: Arc::new(BTreeMap::from([(
                    written.schema.field("items").unwrap().id,
                    lance_encoding::decoder::ListReadMode::Length,
                )])),
                ..Default::default()
            },
            ..Default::default()
        };
        let reader = FileReader::try_open(
            scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            options,
        )
        .await
        .unwrap();
        for page in reader.metadata().column_infos[0].page_infos.iter() {
            let layout = match &page.encoding {
                PageEncoding::Structural(layout) => layout.as_ref().clone(),
                PageEncoding::Planar(layout) => layout.dense_execution_layout().unwrap(),
                PageEncoding::Legacy(_) => panic!("expected current-format fixture"),
            };
            assert!(
                matches!(
                    (structural_encoding, layout.layout),
                    (
                        STRUCTURAL_ENCODING_FULLZIP,
                        Some(metadata::page_layout::Layout::FullZipLayout(_))
                    ) | (
                        STRUCTURAL_ENCODING_MINIBLOCK,
                        Some(metadata::page_layout::Layout::MiniBlockLayout(_))
                    )
                ),
                "fixture must exercise the requested page encoding"
            );
        }
        for indices in [vec![0, 2, 3, 5], vec![1, 2, 4]] {
            let batches = reader
                .read_stream(
                    lance_io::ReadBatchParams::Indices(UInt32Array::from(indices.clone())),
                    1,
                    2,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let actual = batches
                .iter()
                .flat_map(|batch| {
                    let lists = batch.column(0).as_list::<i32>();
                    (0..lists.len())
                        .map(|row| lists.is_valid(row).then(|| lists.value_length(row)))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let lengths = [None, Some(1), Some(2049), Some(0), Some(650), Some(300)];
            assert_eq!(
                actual,
                indices
                    .iter()
                    .map(|i| lengths[*i as usize])
                    .collect::<Vec<_>>()
            );
        }
        let stats = fs.object_store.io_stats_incremental();
        assert!(stats.read_iops > 0);
        for request in stats.requests {
            if let Some(range) = request.range {
                assert!(
                    !payload_ranges
                        .iter()
                        .any(|payload| { range.start < payload.end && payload.start < range.end }),
                    "selected list read fixed-width payload: {range:?}"
                );
            } else {
                assert_eq!(request.method, "head");
            }
        }
    }

    /// A nullable list of nullable lists whose inner list is long enough to cross chunks.
    fn dense_repetition_index_batch(long_list_len: i32) -> RecordBatch {
        let metadata = HashMap::from([
            (
                STRUCTURAL_ENCODING_META_KEY.to_owned(),
                STRUCTURAL_ENCODING_MINIBLOCK.to_owned(),
            ),
            ("lance-encoding:compression".to_owned(), "none".to_owned()),
        ]);
        let values =
            Int32Array::from_iter((0..long_list_len + 6).map(|i| (i % 41 != 0).then_some(i)));
        let inner = ListArray::new(
            Arc::new(Field::new("item", DataType::Int32, true).with_metadata(metadata.clone())),
            OffsetBuffer::new(
                vec![
                    0,
                    0,
                    2,
                    long_list_len + 2,
                    long_list_len + 2,
                    long_list_len + 3,
                    long_list_len + 6,
                ]
                .into(),
            ),
            Arc::new(values),
            Some(NullBuffer::from(vec![false, true, true, true, true, true])),
        );
        let inner_field = Arc::new(Field::new("item", inner.data_type().clone(), true));
        let lists = ListArray::new(
            inner_field,
            OffsetBuffer::new(vec![0, 0, 1, 2, 4, 4, 5, 6].into()),
            Arc::new(inner),
            Some(NullBuffer::from(vec![
                false, true, true, true, true, true, true,
            ])),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("lists", lists.data_type().clone(), true).with_metadata(metadata),
        ]));
        RecordBatch::try_new(schema, vec![Arc::new(lists)]).unwrap()
    }

    #[rstest]
    #[case::flat_fallback(ConcreteFileVersion::V2_3, 2201, false)]
    #[case::packed(ConcreteFileVersion::V2_3, 19003, true)]
    #[case::stable_v2_1(ConcreteFileVersion::V2_1, 19003, false)]
    #[case::stable_v2_2(ConcreteFileVersion::V2_2, 19003, false)]
    #[tokio::test]
    async fn test_dense_repetition_index_nested_file_reads(
        #[case] version: ConcreteFileVersion,
        #[case] long_list_len: i32,
        #[case] is_packed: bool,
    ) {
        let batch = dense_repetition_index_batch(long_list_len);
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &fs,
            version,
            FileWriterOptions::default(),
        )
        .await;
        let reader = FileReader::try_open(
            fs.scheduler
                .open_file(&fs.tmp_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let pages = &reader.metadata().column_infos[0].page_infos;
        assert_eq!(pages.len(), 1);
        let page = &pages[0];
        let chunk_word_bytes = if version == ConcreteFileVersion::V2_1 {
            2
        } else {
            4
        };
        let num_chunks = page.buffer_offsets_and_sizes[0].1 / chunk_word_bytes;
        assert!(num_chunks > 1, "the long list must cross chunks");
        let index_size = page.buffer_offsets_and_sizes[2].1;
        match &page.encoding {
            PageEncoding::Planar(layout) => {
                let Some(pb23::value_plane::Codec::Chunked(chunked)) =
                    layout.values.as_ref().unwrap().codec.as_ref()
                else {
                    panic!("expected Dense MiniBlock");
                };
                let levels = chunked.levels.as_ref().unwrap();
                assert_eq!(levels.repetition_index_depth, 1);
                assert_eq!(levels.repetition_index.is_some(), is_packed);
                let execution = layout.dense_execution_layout().unwrap();
                let Some(metadata::page_layout::Layout::MiniBlockLayout(miniblock)) =
                    execution.layout
                else {
                    panic!("expected dense MiniBlock execution metadata");
                };
                assert_eq!(
                    miniblock.repetition_index.as_deref(),
                    levels.repetition_index.as_ref()
                );
            }
            PageEncoding::Structural(layout) => {
                let Some(metadata::page_layout::Layout::MiniBlockLayout(levels)) =
                    layout.layout.as_ref()
                else {
                    panic!("expected stable MiniBlock");
                };
                assert_eq!(levels.repetition_index_depth, 1);
                assert!(levels.repetition_index.is_none());
            }
            _ => panic!("expected a mini-block page"),
        }
        if is_packed {
            assert!((1..num_chunks * 16).contains(&index_size));
        } else {
            assert_eq!(index_size, num_chunks * 16);
        }

        // The long list at row 3 crosses both trailer and preamble boundaries.
        // Range and take must preserve its contents, null inner lists and empty lists.
        let indices = arrow_array::PrimitiveArray::<UInt32Type>::from(vec![0, 1, 3, 4, 6]);
        for (selection, expected) in [
            (ReadBatchParams::RangeFull, batch.clone()),
            (ReadBatchParams::Range(3..5), batch.slice(3, 2)),
            (
                ReadBatchParams::Indices(indices.clone()),
                arrow_select::take::take_record_batch(&batch, &indices).unwrap(),
            ),
        ] {
            let actual = reader
                .read_stream(selection, 2, 2, FilterExpression::no_filter())
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert_eq!(
                &concat_batches(&actual[0].schema(), &actual).unwrap()["lists"],
                &expected["lists"]
            );
        }
    }

    /// Corrupts the flat repetition index of a written file in place and reopens it.
    ///
    /// Patching the on-disk bytes keeps the real page layout, buffer alignment and file
    /// size, so the reader is exercised against a file a writer could have produced.
    async fn read_corrupt_flat_index_file(
        corrupt_index: impl FnOnce(&mut Vec<u64>, u64),
    ) -> lance_core::Error {
        let batch = dense_repetition_index_batch(2201);
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &fs,
            ConcreteFileVersion::V2_3,
            FileWriterOptions::default(),
        )
        .await;
        let reader = FileReader::try_open(
            fs.scheduler
                .open_file(&fs.tmp_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let pages = &reader.metadata().column_infos[0].page_infos;
        assert_eq!(pages.len(), 1);
        let page = &pages[0];
        let PageEncoding::Planar(layout) = &page.encoding else {
            panic!("expected Planar metadata");
        };
        let Some(pb23::value_plane::Codec::Chunked(values)) =
            layout.values.as_ref().unwrap().codec.as_ref()
        else {
            panic!("expected dense MiniBlock metadata");
        };
        let levels = values.levels.as_ref().unwrap();
        assert_eq!(levels.repetition_index_depth, 1);
        // The fixture keeps the flat u64 index, so its stride is depth + 1.
        assert!(levels.repetition_index.is_none());
        assert!(values.dictionary.is_none());
        let buffers = &page.buffer_offsets_and_sizes;
        let num_chunks = buffers[0].1 / 4;
        let (index_start, index_bytes) = buffers[2];
        assert!(num_chunks >= 2);
        assert_eq!(index_bytes, num_chunks * 16);

        let mut file = fs
            .object_store
            .read_one_all(&fs.tmp_path)
            .await
            .unwrap()
            .to_vec();
        let mut words = file[index_start as usize..(index_start + index_bytes) as usize]
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_le_bytes)
            .collect::<Vec<_>>();
        corrupt_index(&mut words, page.num_rows);
        for (position, word) in words.iter().enumerate() {
            let offset = index_start as usize + position * 8;
            file[offset..offset + 8].copy_from_slice(&word.to_le_bytes());
        }
        fs.object_store
            .put(&fs.tmp_path, &Bytes::from(file))
            .await
            .unwrap();

        let reader = FileReader::try_open(
            fs.scheduler
                .open_file(&fs.tmp_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        async {
            reader
                .read_stream(
                    ReadBatchParams::RangeFull,
                    8,
                    1,
                    FilterExpression::no_filter(),
                )
                .await?
                .try_collect::<Vec<_>>()
                .await
        }
        .await
        .expect_err("a corrupt flat repetition index must fail")
    }

    #[rstest]
    #[case::zero_row_chunk(
        |words: &mut Vec<u64>, _| {
            words.fill(0);
            words[0] = 1;
        },
        "invalid row mapping for chunk 1"
    )]
    #[case::row_end_overflow(
        |words: &mut Vec<u64>, _| {
            words.fill(0);
            words[..2].copy_from_slice(&[u64::MAX, 1]);
        },
        "invalid row mapping for chunk 0"
    )]
    #[case::prefix_overflow(
        |words: &mut Vec<u64>, _| {
            words.fill(0);
            words[0] = 1;
            words[2] = u64::MAX;
        },
        "invalid row mapping for chunk 1"
    )]
    #[case::preamble_underflow(
        |words: &mut Vec<u64>, _| {
            words.fill(0);
            words[1] = 1;
        },
        "invalid row mapping for chunk 1"
    )]
    #[case::final_trailer(
        |words: &mut Vec<u64>, rows| {
            // Every chunk continues the previous list, so every chunk still starts a
            // row, but the page ends inside a list instead of on a row boundary.
            words.fill(0);
            for word in words.chunks_mut(2) {
                word[1] = 1;
            }
            words[0] = rows - 1;
        },
        "final trailer=true"
    )]
    #[tokio::test]
    async fn test_dense_repetition_index_rejects_corrupt_flat_index(
        #[case] corrupt_index: fn(&mut Vec<u64>, u64),
        #[case] expected_error: &str,
    ) {
        let error = read_corrupt_flat_index_file(corrupt_index).await;
        assert!(
            matches!(error, lance_core::Error::CorruptFile { .. }),
            "{error}"
        );
        assert!(error.to_string().contains(expected_error), "{error}");
    }

    #[rstest]
    #[case::dictionary(true)]
    #[case::max_levels_with_empty_lists(false)]
    #[tokio::test]
    async fn test_dense_repetition_index_metadata_only(#[case] has_dictionary: bool) {
        let (num_rows, offsets, values): (_, _, arrow_array::ArrayRef) = if has_dictionary {
            let num_rows = 8192;
            let values = StringArray::from_iter_values(
                (0..num_rows).map(|i| ["spring", "summer", "autumn", "winter"][i as usize % 4]),
            );
            (
                num_rows,
                (0..=num_rows).collect::<Vec<_>>(),
                Arc::new(values),
            )
        } else {
            // Every row contributes a repetition level, even empty lists. Two
            // different values keep the page on the dense value path.
            let num_rows = i32::from(u16::MAX);
            let mut offsets = vec![0; (num_rows - 1) as usize];
            offsets.extend([1, 2]);
            (num_rows, offsets, Arc::new(Int32Array::from(vec![7, 13])))
        };
        let field = Arc::new(Field::new("item", values.data_type().clone(), false));
        let lists = ListArray::new(field, OffsetBuffer::new(offsets.into()), values, None);
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("lists", lists.data_type().clone(), false).with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_owned(),
                STRUCTURAL_ENCODING_MINIBLOCK.to_owned(),
            )])),
        ]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(lists)]).unwrap();
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch.clone())], schema),
            &fs,
            ConcreteFileVersion::V2_3,
            FileWriterOptions::default(),
        )
        .await;
        // Use the normal local reader directly so a small fixture does not
        // arrive in its entirety during file open.
        let scheduler = fs
            .scheduler
            .open_reader(fs.object_store.open(&fs.tmp_path).await.unwrap().into());
        let reader = FileReader::try_open(
            scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let pages = &reader.metadata().column_infos[0].page_infos;
        assert_eq!(pages.len(), 1);
        let page = &pages[0];
        let PageEncoding::Planar(layout) = &page.encoding else {
            panic!("expected Planar");
        };
        let Some(pb23::value_plane::Codec::Chunked(chunked)) =
            layout.values.as_ref().unwrap().codec.as_ref()
        else {
            panic!("expected Dense MiniBlock");
        };
        let levels = chunked.levels.as_ref().unwrap();
        assert_eq!(chunked.dictionary.is_some(), has_dictionary);
        assert_eq!(levels.repetition_index_depth, 1);
        let num_chunks = page.buffer_offsets_and_sizes[0].1 / 4;
        if has_dictionary {
            assert!(num_chunks > 1);
            assert!(page.buffer_offsets_and_sizes[2].1 > 0);
        } else {
            assert_eq!(num_chunks, 1);
        }
        let Some(Compression::Constant(constant)) = levels
            .repetition_index
            .as_ref()
            .unwrap()
            .compression
            .as_ref()
        else {
            panic!("expected metadata-only Constant");
        };
        let expected = (num_rows as u32 / num_chunks as u32).to_le_bytes();
        assert_eq!(constant.value.as_deref().unwrap(), expected);
        let index_ordinal = 2 + usize::from(has_dictionary);
        assert_eq!(page.buffer_offsets_and_sizes.len(), index_ordinal + 1);
        assert_eq!(page.buffer_offsets_and_sizes[index_ordinal].1, 0);

        fs.object_store.io_stats_incremental();
        let start = num_rows as usize - 3;
        let actual = reader
            .read_stream(
                ReadBatchParams::Range(start..num_rows as usize),
                3,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(&actual[0]["lists"], &batch.slice(start, 3)["lists"]);
        let stats = fs.object_store.io_stats_incremental();
        let reads_buffer = |ordinal: usize| {
            let (offset, size) = page.buffer_offsets_and_sizes[ordinal];
            stats.requests.iter().any(|request| {
                request
                    .range
                    .as_ref()
                    .is_some_and(|range| range.start <= offset && offset + size <= range.end)
            })
        };
        assert!(reads_buffer(0), "cold read must initialize chunk metadata");
        if has_dictionary {
            assert!(reads_buffer(2), "cold read must initialize the dictionary");
        }
        assert!(
            stats
                .requests
                .iter()
                .all(|req| req.range.as_ref().is_none_or(|r| !r.is_empty()))
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_fsl_struct_with_list_first_roundtrip(
        #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)]
        version: ConcreteFileVersion,
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)]
        structural_encoding: &str,
    ) {
        // The struct retains its first child's repdef, so a list must come before
        // the primitive sibling to reach fixed-size-list decimation with repetition levels.
        let struct_fields = Fields::from(vec![
            Field::new(
                "values",
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                true,
            ),
            Field::new("id", DataType::Int32, false),
        ]);
        let data_type = DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Struct(struct_fields), true)),
            2,
        );
        let data = gen_batch()
            .col(
                "items",
                array::rand_type(&data_type).with_metadata(HashMap::from([(
                    STRUCTURAL_ENCODING_META_KEY.to_string(),
                    structural_encoding.to_string(),
                )])),
            )
            .into_reader_rows(RowCount::from(8), BatchCount::from(1));
        let fs = FsFixture::default();
        let written = write_lance_file(data, &fs, version, FileWriterOptions::default()).await;

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let actual = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                8,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let actual = concat_batches(&actual[0].schema(), &actual).unwrap();
        let expected = concat_batches(&written.data[0].schema(), &written.data).unwrap();
        assert_eq!(actual.column(0).to_data(), expected.column(0).to_data());
    }

    #[rstest::rstest]
    #[case("nullable")]
    #[case("rle")]
    #[case("dictionary")]
    #[case("binary_range")]
    #[case("binary_delta")]
    #[case("vector_dictionary")]
    #[case("tensor_zstd")]
    #[case("tensor_axis-on_zstd")]
    #[case("tensor_axis-auto_zstd")]
    #[case("tensor_axis-off_zstd")]
    #[case("tensor_axis-auto_dense_lz4")]
    #[case("tensor_axis-auto_noise_zstd")]
    #[case("tensor_axis-auto_noise_dense_lz4")]
    #[tokio::test]
    async fn sparse_file_writer_reader_scan_range_and_take_roundtrip(#[case] kind: &str) {
        let fs = FsFixture::default();
        let sparse_metadata = HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_SPARSE.to_string(),
        )]);
        let value_field =
            Field::new("values", DataType::Int32, true).with_metadata(sparse_metadata.clone());
        let item_field = Arc::new(Field::new("item", DataType::Int32, true));
        let list_field = Field::new("items", DataType::List(item_field.clone()), true)
            .with_metadata(sparse_metadata);
        let arrow_schema = Arc::new(ArrowSchema::new(vec![value_field, list_field]));
        let list = ListArray::try_new(
            item_field,
            OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2, 2, 2, 3, 3, 5])),
            Arc::new(Int32Array::from(vec![
                Some(1),
                None,
                Some(3),
                Some(4),
                Some(5),
            ])),
            Some(NullBuffer::from(vec![true, false, true, true, true, true])),
        )
        .unwrap();
        let mut batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![
                    Some(10),
                    None,
                    Some(30),
                    Some(40),
                    None,
                    Some(60),
                ])),
                Arc::new(list),
            ],
        )
        .unwrap();
        if matches!(kind, "rle" | "dictionary") {
            let counts = (0..2048).map(|i| {
                if kind == "rle" {
                    i / 128 + 1
                } else {
                    [1, 31, 127][i % 3]
                }
            });
            let mut offsets = vec![0_i32];
            for count in counts {
                offsets.push(offsets.last().unwrap() + count as i32);
            }
            let values = Int32Array::from_iter_values(0..*offsets.last().unwrap());
            let list = ListArray::try_new(
                Arc::new(Field::new("item", DataType::Int32, true)),
                OffsetBuffer::new(ScalarBuffer::from(offsets)),
                Arc::new(values),
                None,
            )
            .unwrap();
            batch = RecordBatch::try_new(
                arrow_schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(0..2048)),
                    Arc::new(list),
                ],
            )
            .unwrap();
        }
        if kind.starts_with("binary_") {
            let metadata = HashMap::from([
                (
                    STRUCTURAL_ENCODING_META_KEY.to_string(),
                    STRUCTURAL_ENCODING_SPARSE.to_string(),
                ),
                ("lance-encoding:compression".to_string(), "none".to_string()),
                (
                    "lance-encoding:dict-divisor".to_string(),
                    "100000".to_string(),
                ),
            ]);
            let values = Arc::new(StringArray::from_iter_values((0..2048).map(|i| {
                let len = if kind == "binary_range" {
                    8
                } else {
                    [4, 10, 5, 8][i % 4]
                };
                char::from(b'a' + (i % 26) as u8).to_string().repeat(len)
            })));
            let item =
                Arc::new(Field::new("item", DataType::Utf8, true).with_metadata(metadata.clone()));
            let lists = ListArray::try_new(
                item.clone(),
                OffsetBuffer::new(ScalarBuffer::from((0..=2048).collect::<Vec<i32>>())),
                values.clone(),
                None,
            )
            .unwrap();
            batch = RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![
                    Field::new("values", DataType::Utf8, true).with_metadata(metadata.clone()),
                    Field::new("items", DataType::List(item), true).with_metadata(metadata),
                ])),
                vec![values, Arc::new(lists)],
            )
            .unwrap();
        }
        if kind == "vector_dictionary" || kind.starts_with("tensor_") {
            let rows = if kind.starts_with("tensor_") {
                32
            } else {
                2048
            };
            let mut vectors = Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                64,
                Arc::new(Float32Array::from(
                    (0..rows * 64)
                        .map(|i| (i % 7 != 0).then_some((i % (17 * 64)) as f32 / 10.0))
                        .collect::<Vec<_>>(),
                )),
                Some(NullBuffer::from(
                    (0..rows).map(|i| i % 8 != 0).collect::<Vec<_>>(),
                )),
            ));
            let mut metadata = HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )]);
            if kind == "tensor_zstd" {
                metadata.insert("lance-encoding:axis-delta".into(), "off".into());
                vectors = Arc::new(FixedSizeListArray::new(
                    Arc::new(Field::new("item", DataType::Int32, true)),
                    64,
                    Arc::new(arrow_array::Int32Array::from(
                        (0..rows * 64)
                            .map(|i| (i % 7 != 0).then_some(i % (17 * 64)))
                            .collect::<Vec<_>>(),
                    )),
                    Some(NullBuffer::from(
                        (0..rows).map(|i| i % 8 != 0).collect::<Vec<_>>(),
                    )),
                ));
            }
            if kind.starts_with("tensor_") {
                metadata.insert(
                    "lance-encoding:compression".to_string(),
                    if kind.ends_with("lz4") { "lz4" } else { "zstd" }.to_string(),
                );
                metadata.insert(
                    "lance-encoding:compression-level".to_string(),
                    "3".to_string(),
                );
            }
            if kind.contains("axis-") {
                let mode = kind
                    .split('_')
                    .nth(1)
                    .unwrap()
                    .strip_prefix("axis-")
                    .unwrap();
                metadata.insert(
                    "lance-encoding:axis-delta".into(),
                    if mode == "off" {
                        "off".into()
                    } else {
                        format!("{mode}:1")
                    },
                );
                metadata.insert(
                    "ARROW:extension:name".into(),
                    "arrow.fixed_shape_tensor".into(),
                );
                metadata.insert(
                    "ARROW:extension:metadata".into(),
                    r#"{"shape":[16,16,3]}"#.into(),
                );
                if kind.contains("dense") {
                    metadata.insert(STRUCTURAL_ENCODING_META_KEY.into(), "fullzip".into());
                }
                let mut noise = 137_u32;
                vectors = Arc::new(FixedSizeListArray::new(
                    Arc::new(Field::new("item", DataType::Int32, true)),
                    768,
                    Arc::new(arrow_array::Int32Array::from(
                        (0..rows * 768)
                            .map(|i| {
                                if kind.contains("noise") {
                                    noise ^= noise << 13;
                                    noise ^= noise >> 17;
                                    noise ^= noise << 5;
                                    noise as i32
                                } else {
                                    (i * 131) - 100_000
                                }
                            })
                            .collect::<Vec<_>>(),
                    )),
                    Some(NullBuffer::from(
                        (0..rows).map(|i| i % 8 != 0).collect::<Vec<_>>(),
                    )),
                ));
            }
            let item = Arc::new(
                Field::new("item", vectors.data_type().clone(), true)
                    .with_metadata(metadata.clone()),
            );
            let lists = Arc::new(ListArray::new(
                item.clone(),
                OffsetBuffer::new(ScalarBuffer::from((0..=rows).collect::<Vec<i32>>())),
                vectors.clone(),
                None,
            ));
            batch = RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![
                    Field::new("values", vectors.data_type().clone(), true)
                        .with_metadata(metadata.clone()),
                    Field::new("items", DataType::List(item), false).with_metadata(metadata),
                ])),
                vec![vectors, lists],
            )
            .unwrap();
        }
        let input = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        write_lance_file(
            input,
            &fs,
            ConcreteFileVersion::V2_3,
            FileWriterOptions::default(),
        )
        .await;

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(file_reader.metadata().column_infos.len(), 2);
        if kind.starts_with("tensor_") {
            for column in &file_reader.metadata().column_infos {
                for page in column.page_infos.iter() {
                    let PageEncoding::Planar(layout) = &page.encoding else {
                        panic!("expected Planar page")
                    };
                    let Some(lance_encoding::format::pb23::value_plane::Codec::Zipped(values)) =
                        layout.values.as_ref().and_then(|v| v.codec.as_ref())
                    else {
                        panic!("expected zipped tensors")
                    };
                    if kind.contains("noise") {
                        assert!(matches!(
                            values.compression.as_ref().unwrap().compression,
                            Some(metadata::compressive_encoding::Compression::FixedSizeList(
                                _
                            ))
                        ));
                        assert!(matches!(
                            values.addressing,
                            Some(lance_encoding::format::pb23::zipped_values::Addressing::BitsPerValue(_))
                        ));
                        continue;
                    }
                    let Some(metadata::compressive_encoding::Compression::General(general)) =
                        &values.compression.as_ref().unwrap().compression
                    else {
                        panic!("expected generally compressed tensors");
                    };
                    assert_eq!(
                        matches!(
                            general.values.as_ref().unwrap().compression,
                            Some(metadata::compressive_encoding::Compression::AxisDelta(_))
                        ),
                        kind.contains("axis-on") || kind.contains("axis-auto")
                    );
                }
            }
        }
        if kind == "vector_dictionary" {
            for column in &file_reader.metadata().column_infos {
                for page in column.page_infos.iter() {
                    let PageEncoding::Planar(layout) = &page.encoding else {
                        panic!("expected Planar vector page");
                    };
                    let Some(lance_encoding::format::pb23::value_plane::Codec::Chunked(values)) =
                        layout.values.as_ref().and_then(|v| v.codec.as_ref())
                    else {
                        panic!("expected dictionary vector indices");
                    };
                    let dictionary = values.dictionary.as_ref().unwrap();
                    assert!((1..1024).contains(&dictionary.num_items));
                    assert!(dictionary.encoding().is_ok());
                }
            }
        }
        if matches!(kind, "rle" | "dictionary") {
            let PageEncoding::Planar(layout) =
                &file_reader.metadata().column_infos[1].page_infos[0].encoding
            else {
                panic!("expected structural page")
            };
            let Some(sparse) = layout.sparse() else {
                panic!("expected sparse page")
            };
            let counts = sparse
                .layers
                .iter()
                .find_map(|layer| {
                    if let Some(
                        lance_encoding::format::pb23::sparse_structural_layer::Layer::List(list),
                    ) = &layer.layer
                    {
                        list.counts.as_ref()
                    } else {
                        None
                    }
                })
                .unwrap();
            assert!(
                matches!(
                    (kind, &counts.compression),
                    (
                        "rle",
                        Some(metadata::compressive_encoding::Compression::Rle(_))
                    ) | (
                        "dictionary",
                        Some(metadata::compressive_encoding::Compression::Dictionary(_))
                    )
                ),
                "unexpected count codec: {counts:?}"
            );
        }
        if kind.starts_with("binary_") {
            for column in &file_reader.metadata().column_infos {
                let PageEncoding::Planar(layout) = &column.page_infos[0].encoding else {
                    panic!("expected structural page")
                };
                let Some(lance_encoding::format::pb23::value_plane::Codec::Chunked(values)) =
                    layout.values.as_ref().and_then(|v| v.codec.as_ref())
                else {
                    panic!("expected chunked values")
                };
                let Some(metadata::compressive_encoding::Compression::Variable(variable)) =
                    &values.compression.as_ref().unwrap().compression
                else {
                    panic!("expected variable values")
                };
                let offsets = &variable.offsets.as_ref().unwrap().compression;
                if kind == "binary_range" {
                    assert!(matches!(
                        offsets,
                        Some(metadata::compressive_encoding::Compression::Range(_))
                    ));
                } else {
                    assert!(matches!(
                        offsets,
                        Some(metadata::compressive_encoding::Compression::MonotonicDelta(
                            _
                        ))
                    ));
                }
            }
        }
        assert!(
            file_reader
                .metadata()
                .column_infos
                .iter()
                .flat_map(|column| column.page_infos.iter())
                .all(|page| {
                    matches!(
                        &page.encoding,
                        PageEncoding::Planar(layout)
                            if layout.structure.is_some() && layout.values.is_some()
                    )
                })
        );

        let scan = file_reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                1024,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(
            arrow_select::concat::concat_batches(&batch.schema(), &scan).unwrap(),
            batch
        );

        let range = file_reader
            .read_stream(
                lance_io::ReadBatchParams::Range(1..5),
                1024,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(range, vec![batch.slice(1, 4)]);

        let indices = UInt32Array::from(vec![0, 3, 5]);
        let take = file_reader
            .read_stream(
                lance_io::ReadBatchParams::Indices(indices.clone()),
                1024,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(take, vec![batch.take(&indices).unwrap()]);
    }

    #[tokio::test]
    async fn full_int8_dictionary_v2_2_roundtrip() {
        let fs = FsFixture::default();
        let values = Arc::new(StringArray::from(
            (0..=i8::MAX)
                .map(|value| format!("value-{value}"))
                .collect::<Vec<_>>(),
        ));
        let keys = Int8Array::from((0..=i8::MAX).collect::<Vec<_>>());
        let dictionary = Arc::new(DictionaryArray::<Int8Type>::new(keys, values));
        let arrow_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "dictionary",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            true,
        )]));
        let batch = RecordBatch::try_new(arrow_schema.clone(), vec![dictionary]).unwrap();

        write_lance_file(
            RecordBatchIterator::new([Ok(batch.clone())], arrow_schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let actual = file_reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                1024,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        assert_eq!(actual, vec![batch]);
    }

    async fn create_some_file(fs: &FsFixture, version: ConcreteFileVersion) -> WrittenFile {
        let location_type = DataType::Struct(Fields::from(vec![
            Field::new("x", DataType::Float64, true),
            Field::new("y", DataType::Float64, true),
        ]));
        let categories_type = DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));

        let mut reader = gen_batch()
            .col("score", array::rand::<Float64Type>())
            .col("location", array::rand_type(&location_type))
            .col("categories", array::rand_type(&categories_type))
            .col("binary", array::rand_type(&DataType::Binary));
        if version == ConcreteFileVersion::V2_0 {
            reader = reader.col("large_bin", array::rand_type(&DataType::LargeBinary));
        }
        let reader = reader.into_reader_rows(RowCount::from(1000), BatchCount::from(100));

        write_lance_file(reader, fs, version, FileWriterOptions::default()).await
    }

    /// A dictionary's stored bytes say nothing reliable about what its values
    /// decode to: the dictionary can be compressed, and values repeat unevenly.
    /// So a dictionary page's decoded size is left unknown, for the scan to
    /// measure.
    #[rstest]
    #[tokio::test]
    async fn test_estimate_read_leaves_dictionary_pages_unknown(
        #[values(ConcreteFileVersion::V2_1, ConcreteFileVersion::V2_2)]
        version: ConcreteFileVersion,
    ) {
        const ROWS: usize = 8192;
        // 100 distinct compressible 512-byte strings.
        let values: Vec<String> = (0..ROWS)
            .map(|row| format!("{:03}", row % 100).repeat(171)[..512].to_string())
            .collect();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "text",
            DataType::Utf8,
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(StringArray::from(values))])
            .unwrap();
        let fs = FsFixture::default();
        let data = RecordBatchIterator::new(vec![Ok(batch)], schema);
        write_lance_file(data, &fs, version, FileWriterOptions::default()).await;
        let file_reader = open_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FileReaderOptions::default(),
        )
        .await;
        assert!(
            file_reader.metadata().column_infos[0]
                .page_infos
                .iter()
                .any(|page| super::mini_block_buffers(page)
                    .is_some_and(|buffers| buffers.dictionary.is_some())),
            "{version:?}: the column is not dictionary encoded"
        );
        let estimate = file_reader
            .estimate_read(&[0..ROWS as u64], None)
            .await
            .unwrap();
        assert!(estimate.unknown_bytes > 0, "{version:?} {estimate:?}");
        assert_eq!(
            estimate.unknown_bytes, estimate.decoded_bytes,
            "{version:?} {estimate:?}"
        );
    }

    /// Fixed-width values decode to their width however they are stored, so
    /// only the strings' decoded size is left unknown.
    #[rstest]
    #[tokio::test]
    async fn test_estimate_read_knows_fixed_width_decoded_size(
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        const ROWS: u64 = 4096;
        let fs = FsFixture::default();
        let data = gen_batch()
            .col("constant", array::fill::<arrow_array::types::Int64Type>(7))
            .col("vector", array::rand_vec::<Float32Type>(8.into()))
            .col("flag", array::cycle::<Int8Type>(vec![0, 1]))
            .col("digest", array::rand_fsb(16))
            .col("text", array::rand_utf8(16.into(), false))
            .into_reader_rows(RowCount::from(ROWS), BatchCount::from(1));
        write_lance_file(data, &fs, version, FileWriterOptions::default()).await;
        let file_reader = open_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FileReaderOptions::default(),
        )
        .await;
        for rows in [0..ROWS, 100..1100] {
            let estimate = file_reader
                .estimate_read(std::slice::from_ref(&rows), None)
                .await
                .unwrap();
            let fixed = (rows.end - rows.start) * (8 + 8 * 4 + 1 + 16);
            assert_eq!(
                estimate.decoded_bytes - estimate.unknown_bytes,
                fixed,
                "{version:?} {estimate:?}"
            );
            assert!(estimate.unknown_bytes > 0, "{version:?} {estimate:?}");
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_estimate_read(
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        const ROWS: u64 = 64 * 1024;
        const BIG_BYTES_PER_ROW: u64 = 1024;
        const DIMENSION: u32 = 128;
        const POINTS_PER_ROW: u64 = 16;
        let point = DataType::Struct(Fields::from(vec![Field::new("x", DataType::Int64, true)]));
        let points_type = DataType::FixedSizeList(
            Arc::new(Field::new("item", point, true)),
            POINTS_PER_ROW as i32,
        );
        let fs = FsFixture::default();
        // Fixed-size lists of structs are written from 2.2 on.
        let with_points = !matches!(
            version,
            ConcreteFileVersion::V2_0 | ConcreteFileVersion::V2_1
        );
        let mut data = gen_batch()
            .col("small", array::step::<Int32Type>())
            .col(
                "big",
                array::rand_fixedbin(ByteCount::from(BIG_BYTES_PER_ROW), true),
            )
            .col("vector", array::rand_vec::<Float32Type>(DIMENSION.into()));
        if with_points {
            data = data.col("points", array::rand_type(&points_type)).col(
                "images",
                array::rand_list_any(array::rand_fixedbin(ByteCount::from(256), true), false),
            );
        }
        let data = data.into_reader_rows(RowCount::from(ROWS / 16), BatchCount::from(16));
        let written_file = write_lance_file(data, &fs, version, FileWriterOptions::default()).await;
        let file_reader = open_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FileReaderOptions::default(),
        )
        .await;
        let field_id_mapping = written_file
            .field_id_mapping
            .iter()
            .copied()
            .collect::<BTreeMap<_, _>>();
        let projection = |column: &str| {
            versions::reader_projection_from_field_ids(
                file_reader.metadata().version(),
                &written_file.schema.project(&[column]).unwrap(),
                &field_id_mapping,
            )
            .unwrap()
        };
        let estimate = |ranges: Vec<std::ops::Range<u64>>, column: &str| {
            let projection = projection(column);
            let file_reader = &file_reader;
            async move {
                file_reader
                    .estimate_read(&ranges, Some(projection))
                    .await
                    .unwrap()
                    .bytes
            }
        };

        // Random binary does not compress, so the big column is its raw size.
        let big = estimate(vec![0..ROWS], "big").await;
        assert!(
            (ROWS * BIG_BYTES_PER_ROW..ROWS * BIG_BYTES_PER_ROW * 11 / 10).contains(&big),
            "{big}"
        );
        // A projection is charged only for its own columns.
        let small = estimate(vec![0..ROWS], "small").await;
        assert!(small < ROWS * 8, "{small}");
        // Partly read pages count in proportion to the rows read.
        let half = estimate(vec![0..ROWS / 4, ROWS / 2..ROWS * 3 / 4], "big").await;
        assert!(half.abs_diff(big / 2) < big / 20, "{half} vs {big}");
        // Vectors are estimated by row like any column.
        let vector_bytes = ROWS * DIMENSION as u64 * 4;
        let vector = estimate(vec![0..ROWS], "vector").await;
        assert!(
            (vector_bytes..vector_bytes * 11 / 10).contains(&vector),
            "{vector}"
        );
        let half = estimate(vec![0..ROWS / 4, ROWS / 2..ROWS * 3 / 4], "vector").await;
        assert!(
            half.abs_diff(vector / 2) < vector / 20,
            "{half} vs {vector}"
        );
        assert_eq!(estimate(vec![], "big").await, 0);
        // Many scattered ranges cost what they cost one at a time.
        let scattered: Vec<_> = (0..ROWS).step_by(97).map(|row| row..row + 13).collect();
        let mut one_at_a_time = 0;
        for range in &scattered {
            one_at_a_time += estimate(vec![range.clone()], "big").await;
        }
        let together = estimate(scattered.clone(), "big").await;
        assert!(
            together.abs_diff(one_at_a_time) <= scattered.len() as u64,
            "{together} vs {one_at_a_time}"
        );
        if !with_points {
            return;
        }
        // A fixed-size list of structs stores its children per item.
        let points_bytes = ROWS * POINTS_PER_ROW * 8;
        let points = estimate(vec![0..ROWS], "points").await;
        assert!(
            (points_bytes..points_bytes * 13 / 10).contains(&points),
            "{points}"
        );
        let half = estimate(vec![0..ROWS / 4, ROWS / 2..ROWS * 3 / 4], "points").await;
        assert!(
            half.abs_diff(points / 2) < points / 20,
            "{half} vs {points}"
        );

        // A list read for its structure only skips its values' pages.
        let images = estimate(vec![0..ROWS], "images").await;
        let options = FileReaderOptions {
            decoder_config: DecoderConfig {
                list_structure: Arc::new(BTreeMap::from([(
                    written_file.schema.field("images").unwrap().id,
                    lance_encoding::decoder::ListReadMode::Length,
                )])),
                ..Default::default()
            },
            ..Default::default()
        };
        let structure_reader =
            open_lance_file(&fs, Arc::<DecoderPlugins>::default(), options).await;
        let structure = structure_reader
            .estimate_read(&[0..ROWS], Some(projection("images")))
            .await
            .unwrap()
            .bytes;
        assert!(structure < images / 20, "{structure} vs {images}");
        assert_eq!(
            structure_reader
                .estimate_read(&[0..ROWS], Some(projection("big")))
                .await
                .unwrap()
                .bytes,
            big
        );
    }

    async fn create_wide_direct_file(fs: &FsFixture, num_columns: usize) -> WrittenFile {
        let mut reader = gen_batch();
        for column_idx in 0..num_columns {
            reader = reader.col(format!("c{column_idx}"), array::step::<Int32Type>());
        }
        let reader = reader.into_reader_rows(RowCount::from(1000), BatchCount::from(100));

        write_lance_file(
            reader,
            fs,
            ConcreteFileVersion::V2_1,
            FileWriterOptions::default(),
        )
        .await
    }

    async fn create_wide_fixed_size_list_file(fs: &FsFixture, num_columns: usize) -> WrittenFile {
        let data_type =
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4);
        let mut reader = gen_batch();
        for column_idx in 0..num_columns {
            reader = reader.col(
                format!("c{column_idx}"),
                array::rand_type(&data_type).with_random_nulls(0.1),
            );
        }
        let reader = reader.into_reader_rows(RowCount::from(64), BatchCount::from(4));

        write_lance_file(
            reader,
            fs,
            ConcreteFileVersion::V2_1,
            FileWriterOptions::default(),
        )
        .await
    }

    async fn create_wide_structural_file(fs: &FsFixture, num_groups: usize) -> WrittenFile {
        let struct_type = DataType::Struct(Fields::from(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Int32, true),
        ]));
        let list_type = DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
        let mut reader = gen_batch();
        for group_idx in 0..num_groups {
            reader = reader
                .col(
                    format!("s{group_idx}"),
                    array::rand_type(&struct_type).with_random_nulls(0.5),
                )
                .col(
                    format!("l{group_idx}"),
                    array::rand_type(&list_type).with_random_nulls(0.5),
                );
        }
        let reader = reader.into_reader_rows(RowCount::from(64), BatchCount::from(4));

        write_lance_file(
            reader,
            fs,
            ConcreteFileVersion::V2_1,
            FileWriterOptions::default(),
        )
        .await
    }

    type Transformer = Box<dyn Fn(&RecordBatch) -> RecordBatch>;

    async fn verify_expected(
        expected: &[RecordBatch],
        mut actual: Pin<Box<dyn RecordBatchStream>>,
        read_size: u32,
        transform: Option<Transformer>,
    ) {
        let mut remaining = expected.iter().map(|batch| batch.num_rows()).sum::<usize>() as u32;
        let mut expected_iter = expected.iter().map(|batch| {
            if let Some(transform) = &transform {
                transform(batch)
            } else {
                batch.clone()
            }
        });
        let mut next_expected = expected_iter.next().unwrap().clone();
        while let Some(actual) = actual.next().await {
            let mut actual = actual.unwrap();
            let mut rows_to_verify = actual.num_rows() as u32;
            let expected_length = remaining.min(read_size);
            assert_eq!(expected_length, rows_to_verify);

            while rows_to_verify > 0 {
                let next_slice_len = (next_expected.num_rows() as u32).min(rows_to_verify);
                assert_eq!(
                    next_expected.slice(0, next_slice_len as usize),
                    actual.slice(0, next_slice_len as usize)
                );
                remaining -= next_slice_len;
                rows_to_verify -= next_slice_len;
                if remaining > 0 {
                    if next_slice_len == next_expected.num_rows() as u32 {
                        next_expected = expected_iter.next().unwrap().clone();
                    } else {
                        next_expected = next_expected.slice(
                            next_slice_len as usize,
                            next_expected.num_rows() - next_slice_len as usize,
                        );
                    }
                }
                if rows_to_verify > 0 {
                    actual = actual.slice(
                        next_slice_len as usize,
                        actual.num_rows() - next_slice_len as usize,
                    );
                }
            }
        }
        assert_eq!(remaining, 0);
    }

    async fn collect_read_tasks(
        tasks: Pin<Box<dyn futures::Stream<Item = ReadBatchTask> + Send>>,
        readahead: usize,
    ) -> Vec<RecordBatch> {
        tasks
            .map(|task| task.task)
            .buffered(readahead)
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
    }

    /// Writes `batch` to a fresh file, overwrites `patch` bytes at `patch_offset`
    /// into the single occurrence of `pattern`, and reads the file back with the
    /// default reader configuration.
    async fn read_file_with_mutated_bytes(
        version: LanceFileVersion,
        batch: RecordBatch,
        pattern: &[u8],
        patch_offset: usize,
        patch: &[u8],
    ) -> lance_core::Result<Vec<RecordBatch>> {
        let fs = FsFixture::default();
        let schema = batch.schema();
        write_lance_file(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &fs,
            version.resolve(),
            FileWriterOptions::default(),
        )
        .await;

        let mut bytes = fs
            .object_store
            .read_one_all(&fs.tmp_path)
            .await
            .unwrap()
            .to_vec();
        let matches = bytes
            .windows(pattern.len())
            .enumerate()
            .filter_map(|(position, window)| (window == pattern).then_some(position))
            .collect::<Vec<_>>();
        assert_eq!(
            matches.len(),
            1,
            "expected the byte pattern to appear exactly once in the file"
        );
        let patch_start = matches[0] + patch_offset;
        bytes[patch_start..patch_start + patch.len()].copy_from_slice(patch);
        fs.object_store.put(&fs.tmp_path, &bytes).await.unwrap();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        file_reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                1024,
                16,
                FilterExpression::no_filter(),
            )
            .await?
            .try_collect::<Vec<_>>()
            .await
    }

    #[tokio::test]
    async fn test_reader_rejects_excess_miniblock_row_counts() {
        let batch =
            arrow_array::record_batch!(("id", UInt64, (0..2048_u64).collect::<Vec<_>>())).unwrap();
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            &fs,
            ConcreteFileVersion::V2_1,
            FileWriterOptions::default(),
        )
        .await;

        let mut bytes = fs
            .object_store
            .read_one_all(&fs.tmp_path)
            .await
            .unwrap()
            .to_vec();
        // V2.1 places this column's first mini-block metadata word at byte zero.
        // The issue's mutation makes its non-final item count exceed the page total.
        bytes[0] ^= 0xf7;
        fs.object_store.put(&fs.tmp_path, &bytes).await.unwrap();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let result = file_reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                1024,
                16,
                FilterExpression::no_filter(),
            )
            .await;
        let error = match result {
            Ok(stream) => stream
                .try_collect::<Vec<_>>()
                .await
                .expect_err("excess mini-block row counts must fail the read"),
            Err(error) => error,
        };
        assert!(
            matches!(error, lance_core::Error::CorruptFile { .. }),
            "expected CorruptFile, got: {error}"
        );
        assert!(
            error.to_string().contains("exceeding items_in_page"),
            "unexpected message: {error}"
        );
    }

    /// A corrupt file whose variable-width offsets point outside the value bytes
    /// must fail with a typed error under the default reader configuration
    /// (`validate_on_decode` disabled) instead of materializing values outside
    /// the data buffer.
    ///
    /// Uses a dictionary-encoded string column because its values page stores
    /// the offsets verbatim, so flipping the tail offset in the file reaches the
    /// Arrow conversion boundary without being rejected by an intermediate
    /// decompressor.
    #[rstest]
    #[tokio::test]
    async fn test_default_reader_rejects_out_of_bounds_variable_width_offsets(
        #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2, LanceFileVersion::V2_3)]
        version: LanceFileVersion,
    ) {
        use arrow_array::{Array, DictionaryArray, Int32Array, StringArray};

        let values = StringArray::from(vec!["alpha", "beta", "gamma"]);
        let indices = Int32Array::from((0..300).map(|i| i % 3).collect::<Vec<i32>>());
        let dictionary = DictionaryArray::new(indices, Arc::new(values));
        let arrow_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "category",
            dictionary.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(arrow_schema, vec![Arc::new(dictionary)]).unwrap();

        // The dictionary values page stores the value offsets as plain
        // little-endian i32s ending with [5, 9, 14] (2.1 also stores the leading
        // zero, 2.2+ omits it).  If a future encoding change stops storing these
        // offsets verbatim this lookup fails loudly and the test needs a new
        // byte pattern.  The patch rewrites the tail offset so it points far
        // beyond the value bytes.
        let offsets_tail_pattern = [5_i32, 9, 14]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<u8>>();
        let error = read_file_with_mutated_bytes(
            version,
            batch,
            &offsets_tail_pattern,
            8,
            &100_000_i32.to_le_bytes(),
        )
        .await
        .expect_err("out-of-bounds offsets must fail the read");
        assert!(
            matches!(error, lance_core::Error::CorruptFile { .. }),
            "expected CorruptFile, got: {error}"
        );
        assert!(
            error
                .to_string()
                .contains("failed to decode column 'category' (id 0)"),
            "expected column context, got: {error}"
        );
        assert!(
            error.to_string().contains("out of bounds"),
            "unexpected message: {error}"
        );
    }

    /// Storage dictionaries expand their values through `DataBlockBuilder`
    /// before the final Arrow layout validation.  Corrupt dictionary offsets
    /// must therefore fail at the append boundary instead of reaching a slice
    /// operation with a decreasing range.
    #[rstest]
    #[tokio::test]
    async fn test_default_reader_rejects_non_monotonic_storage_dictionary_offsets(
        #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2, LanceFileVersion::V2_3)]
        version: LanceFileVersion,
    ) {
        use arrow_array::StringArray;

        let metadata = HashMap::from([
            (
                "lance-encoding:dict-size-ratio".to_string(),
                "0.99".to_string(),
            ),
            (
                "lance-encoding:dict-values-compression".to_string(),
                "none".to_string(),
            ),
        ]);
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("category", DataType::Utf8, false).with_metadata(metadata),
        ]));
        let values = (0..300)
            .map(|index| match index % 3 {
                0 => "alpha",
                1 => "beta",
                _ => "gamma",
            })
            .collect::<Vec<_>>();
        let batch =
            RecordBatch::try_new(arrow_schema, vec![Arc::new(StringArray::from(values))]).unwrap();

        let offsets_tail_pattern = [5_i32, 9, 14]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<u8>>();
        let error = read_file_with_mutated_bytes(
            version,
            batch,
            &offsets_tail_pattern,
            4,
            &2_i32.to_le_bytes(),
        )
        .await
        .expect_err("non-monotonic dictionary offsets must fail the read");
        assert!(
            matches!(error, lance_core::Error::CorruptFile { .. }),
            "expected CorruptFile, got: {error}"
        );
        assert!(
            error.to_string().contains("decreases"),
            "unexpected message: {error}"
        );
    }

    /// Same contract as the test above, but for a plain (non-dictionary) string
    /// column: the mini-block chunk stores chunk-relative value offsets that are
    /// used to slice the chunk, so a corrupt tail offset must surface as a typed
    /// error from the chunk decompressor instead of a panic in the decode task.
    #[rstest]
    #[tokio::test]
    async fn test_default_reader_rejects_out_of_bounds_miniblock_offsets(
        #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2, LanceFileVersion::V2_3)]
        version: LanceFileVersion,
    ) {
        use arrow_array::StringArray;

        let arrow_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "strings",
            DataType::Utf8,
            false,
        )]));
        let batch = RecordBatch::try_new(
            arrow_schema,
            vec![Arc::new(StringArray::from(vec!["alpha", "beta", "gamma"]))],
        )
        .unwrap();

        // For ["alpha", "beta", "gamma"] the chunk stores LE i32 offsets
        // [16, 21, 25, 30] (chunk-relative: a 16-byte offsets region precedes
        // the value bytes).  The patch rewrites the tail offset to point far
        // past the chunk.
        let chunk_offsets_pattern = [16_i32, 21, 25, 30]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<u8>>();
        let error = read_file_with_mutated_bytes(
            version,
            batch,
            &chunk_offsets_pattern,
            12,
            &100_000_i32.to_le_bytes(),
        )
        .await
        .expect_err("an out-of-bounds chunk offset must fail the read");
        assert!(
            matches!(error, lance_core::Error::CorruptFile { .. }),
            "expected CorruptFile, got: {error}"
        );
        assert!(
            error.to_string().contains("out of bounds"),
            "unexpected message: {error}"
        );
    }

    #[tokio::test]
    async fn test_read_legacy_wrapped_bitpacked_levels() {
        use arrow_array::{Array, Float16Array, Int64Array, LargeListArray};

        let fs = FsFixture::default();
        fs.object_store
            .put(
                &fs.tmp_path,
                include_bytes!("../../../test_data/v6.0.1/wrapped_bitpacked_levels.lance"),
            )
            .await
            .unwrap();
        let file = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        for batch_size in [128, 2048, 8192] {
            for range in [0..70065, 60..72, 65530..65550, 70060..70065] {
                let batches = reader
                    .read_stream(
                        lance_io::ReadBatchParams::Range(range.clone()),
                        batch_size,
                        1,
                        FilterExpression::no_filter(),
                    )
                    .await
                    .unwrap()
                    .try_collect::<Vec<_>>()
                    .await
                    .unwrap();
                let mut row = range.start;
                for batch in batches {
                    let ids = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    let vectors = batch
                        .column(1)
                        .as_any()
                        .downcast_ref::<LargeListArray>()
                        .unwrap();
                    for i in 0..batch.num_rows() {
                        assert_eq!(ids.value(i), row as i64);
                        assert_eq!(vectors.is_null(i), (64..70064).contains(&row));
                        if vectors.is_valid(i) {
                            let value = vectors.value(i);
                            let value = value.as_any().downcast_ref::<Float16Array>().unwrap();
                            assert_eq!(value.len(), 2048);
                            for (j, scalar) in value.values().iter().enumerate() {
                                assert_eq!(scalar.to_f32(), j as f32);
                            }
                        }
                        row += 1;
                    }
                }
                assert_eq!(row, range.end);
            }
        }
    }

    #[tokio::test]
    async fn test_round_trip() {
        let fs = FsFixture::default();

        let WrittenFile { data, .. } = create_some_file(&fs, ConcreteFileVersion::V2_0).await;

        let file_size = fs.object_store.size(&fs.tmp_path).await.unwrap();
        let footer = fs
            .object_store
            .open(&fs.tmp_path)
            .await
            .unwrap()
            .get_range_u64(file_size - 8..file_size)
            .await
            .unwrap();
        assert_eq!(footer_version(&footer), (0, 3));
        assert_eq!(
            crate::determine_file_version(
                &fs.object_store,
                &fs.tmp_path,
                Some(usize::try_from(file_size).unwrap())
            )
            .await
            .unwrap(),
            ConcreteFileVersion::V2_0
        );

        for read_size in [32, 1024, 1024 * 1024] {
            let file_scheduler = fs
                .scheduler
                .open_file(&fs.tmp_path, &CachedFileSize::unknown())
                .await
                .unwrap();
            let file_reader = FileReader::try_open(
                file_scheduler,
                None,
                Arc::<DecoderPlugins>::default(),
                &test_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();

            assert_eq!(
                (
                    file_reader.metadata().major_version,
                    file_reader.metadata().minor_version
                ),
                (0, 3)
            );
            let schema = file_reader.schema();
            assert_eq!(schema.metadata.get("foo").unwrap(), "bar");

            let batch_stream = file_reader
                .read_stream(
                    lance_io::ReadBatchParams::RangeFull,
                    read_size,
                    16,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap();

            verify_expected(&data, batch_stream, read_size, None).await;
        }
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_encoded_batch_round_trip(
        // TODO: Add V2_1 (currently fails)
        #[values(ConcreteFileVersion::V2_0)] version: ConcreteFileVersion,
    ) {
        let data = gen_batch()
            .col("x", array::rand::<Int32Type>())
            .col("y", array::rand_utf8(ByteCount::from(16), false))
            .into_batch_rows(RowCount::from(10000))
            .unwrap();

        let lance_schema = Arc::new(Schema::try_from(data.schema().as_ref()).unwrap());

        let encoding_options = EncodingOptions {
            cache_bytes_per_column: 4096,
            max_page_bytes: 32 * 1024 * 1024,
            keep_original_array: true,
            buffer_alignment: 64,
        };

        let encoding_strategy = crate::versions::v2_0::encoding_strategy();

        let encoded_batch = encode_batch(
            &data,
            lance_schema.clone(),
            encoding_strategy.as_ref(),
            &encoding_options,
        )
        .await
        .unwrap();

        // Test self described
        let bytes = versions::encode_self_described_batch(version, &encoded_batch).unwrap();
        assert_eq!(footer_version(&bytes), (2, 0));

        let decoded_batch = EncodedBatch::try_from_self_described_lance(bytes).unwrap();

        let decoded = decode_batch(
            &decoded_batch,
            &FilterExpression::no_filter(),
            Arc::<DecoderPlugins>::default(),
            false,
            EncodedBatchLayout::Array,
            None,
        )
        .await
        .unwrap();

        assert_eq!(data, decoded);

        // Test mini
        let bytes = versions::encode_mini_batch(version, &encoded_batch).unwrap();
        assert_eq!(footer_version(&bytes), (2, 0));
        let decoded_batch =
            EncodedBatch::try_from_mini_lance(bytes, lance_schema.as_ref()).unwrap();
        let decoded = decode_batch(
            &decoded_batch,
            &FilterExpression::no_filter(),
            Arc::<DecoderPlugins>::default(),
            false,
            EncodedBatchLayout::Array,
            None,
        )
        .await
        .unwrap();

        assert_eq!(data, decoded);
    }

    #[rstest]
    #[test_log::test(tokio::test)]
    async fn test_projection(
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2
        )]
        version: ConcreteFileVersion,
    ) {
        let fs = FsFixture::default();

        let written_file = create_some_file(&fs, version).await;
        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();

        let field_id_mapping = written_file
            .field_id_mapping
            .iter()
            .copied()
            .collect::<BTreeMap<_, _>>();

        let empty_projection = ReaderProjection {
            column_indices: Vec::default(),
            schema: Arc::new(Schema::default()),
        };

        for columns in [
            vec!["score"],
            vec!["location"],
            vec!["categories"],
            vec!["score.x"],
            vec!["score", "categories"],
            vec!["score", "location"],
            vec!["location", "categories"],
            vec!["score.y", "location", "categories"],
        ] {
            debug!("Testing round trip with projection {:?}", columns);
            // We can specify the projection as part of the read operation via read_stream_projected
            let file_reader = FileReader::try_open(
                file_scheduler.clone(),
                None,
                Arc::<DecoderPlugins>::default(),
                &test_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();

            let projected_schema = written_file.schema.project(&columns).unwrap();
            let projection = versions::reader_projection_from_field_ids(
                file_reader.metadata().version(),
                &projected_schema,
                &field_id_mapping,
            )
            .unwrap();
            // Both ways of building a projection must agree, so reading the file
            // once per open mode covers both.
            assert_eq!(
                projection,
                versions::reader_projection_from_column_names(
                    file_reader.metadata().version(),
                    &written_file.schema,
                    &columns,
                )
                .unwrap()
            );

            let batch_stream = file_reader
                .read_stream_projected(
                    lance_io::ReadBatchParams::RangeFull,
                    1024,
                    16,
                    projection.clone(),
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap();

            let projection_arrow = ArrowSchema::from(projection.schema.as_ref());
            verify_expected(
                &written_file.data,
                batch_stream,
                1024,
                Some(Box::new(move |batch: &RecordBatch| {
                    batch.project_by_schema(&projection_arrow).unwrap()
                })),
            )
            .await;

            // We can also specify the projection as a base projection when we open the file
            let file_reader = FileReader::try_open(
                file_scheduler.clone(),
                Some(projection.clone()),
                Arc::<DecoderPlugins>::default(),
                &test_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();

            let batch_stream = file_reader
                .read_stream(
                    lance_io::ReadBatchParams::RangeFull,
                    1024,
                    16,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap();

            let projection_arrow = ArrowSchema::from(projection.schema.as_ref());
            verify_expected(
                &written_file.data,
                batch_stream,
                1024,
                Some(Box::new(move |batch: &RecordBatch| {
                    batch.project_by_schema(&projection_arrow).unwrap()
                })),
            )
            .await;

            assert!(
                file_reader
                    .read_stream_projected(
                        lance_io::ReadBatchParams::RangeFull,
                        1024,
                        16,
                        empty_projection.clone(),
                        FilterExpression::no_filter(),
                    )
                    .await
                    .is_err()
            );
        }

        assert!(
            FileReader::try_open(
                file_scheduler.clone(),
                Some(empty_projection),
                Arc::<DecoderPlugins>::default(),
                &test_cache(),
                FileReaderOptions::default(),
            )
            .await
            .is_err()
        );

        let arrow_schema = ArrowSchema::new(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Int32, true),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        let projection_with_dupes = ReaderProjection {
            column_indices: vec![0, 0],
            schema: Arc::new(schema),
        };

        assert!(
            FileReader::try_open(
                file_scheduler.clone(),
                Some(projection_with_dupes),
                Arc::<DecoderPlugins>::default(),
                &test_cache(),
                FileReaderOptions::default(),
            )
            .await
            .is_err()
        );
    }

    #[tokio::test]
    async fn test_lazy_reader_direct_projection_matches_eager_reader() {
        let fs = FsFixture::default();
        let written_file = create_wide_direct_file(&fs, 16).await;

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let projection = versions::reader_projection_from_column_names(
            ConcreteFileVersion::V2_1,
            &written_file.schema,
            &["c10"],
        )
        .unwrap();

        let eager_reader = FileReader::try_open(
            file_scheduler.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let expected = eager_reader
            .read_stream_projected(
                lance_io::ReadBatchParams::RangeFull,
                127,
                16,
                projection.clone(),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let cache = test_cache();
        let lazy_reader = ProjectedFileReader::try_open(
            file_scheduler,
            Some(projection.clone()),
            Arc::<DecoderPlugins>::default(),
            &cache,
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let tasks = lazy_reader
            .read_tasks(
                lance_io::ReadBatchParams::RangeFull,
                127,
                None,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let actual = collect_read_tasks(tasks, 16).await;

        assert_eq!(expected, actual);
    }

    #[tokio::test]
    async fn test_lazy_reader_loads_only_requested_column_metadata() {
        let fs = FsFixture::default();
        let written_file = create_wide_direct_file(&fs, 512).await;

        let projection = versions::reader_projection_from_column_names(
            ConcreteFileVersion::V2_1,
            &written_file.schema,
            &["c0"],
        )
        .unwrap();
        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let lazy_reader = ProjectedFileReader::try_open(
            file_scheduler,
            Some(projection.clone()),
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let selected_column = projection.column_indices[0] as usize;
        let requested_metadata_bytes = lazy_reader
            .metadata_index()
            .unwrap()
            .column_metadata_offsets[selected_column]
            .1;
        let total_metadata_bytes = lazy_reader
            .metadata_index()
            .unwrap()
            .column_metadata_offsets
            .iter()
            .map(|(_, length)| *length)
            .sum::<u64>();
        assert!(
            total_metadata_bytes > 8 * fs.object_store.block_size() as u64,
            "test file metadata is too small to prove lazy loading: {total_metadata_bytes} bytes"
        );

        fs.object_store.io_stats_incremental();
        let tasks = lazy_reader
            .read_tasks(
                lance_io::ReadBatchParams::Range(0..0),
                1024,
                Some(projection.clone()),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let batches = collect_read_tasks(tasks, 1).await;
        assert!(batches.is_empty());

        let stats = fs.object_store.io_stats_incremental();
        assert!(
            stats.read_bytes < total_metadata_bytes / 2,
            "lazy read fetched too much metadata: read {} bytes, requested column metadata is {} bytes, total column metadata is {} bytes",
            stats.read_bytes,
            requested_metadata_bytes,
            total_metadata_bytes
        );

        fs.object_store.io_stats_incremental();
        let tasks = lazy_reader
            .read_tasks(
                lance_io::ReadBatchParams::Range(0..0),
                1024,
                Some(projection),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let batches = collect_read_tasks(tasks, 1).await;
        assert!(batches.is_empty());

        let stats = fs.object_store.io_stats_incremental();
        assert_eq!(
            stats.read_iops, 0,
            "cached column metadata should avoid repeat metadata I/O"
        );
        assert_eq!(
            stats.read_bytes, 0,
            "cached column metadata should avoid repeat metadata reads"
        );
    }

    #[tokio::test]
    async fn test_lazy_reader_serves_column_metadata_from_tail() {
        let fs = FsFixture::default();
        // Few columns: the whole column metadata region lands inside the tail
        // read performed at open, so decoding a column needs no request.
        let written_file = create_wide_direct_file(&fs, 2).await;

        let projection = versions::reader_projection_from_column_names(
            ConcreteFileVersion::V2_1,
            &written_file.schema,
            &["c1"],
        )
        .unwrap();
        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let lazy_reader = ProjectedFileReader::try_open(
            file_scheduler,
            Some(projection.clone()),
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        fs.object_store.io_stats_incremental();
        let tasks = lazy_reader
            .read_tasks(
                lance_io::ReadBatchParams::Range(0..0),
                1024,
                Some(projection),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let batches = collect_read_tasks(tasks, 1).await;
        assert!(batches.is_empty());

        let stats = fs.object_store.io_stats_incremental();
        assert_eq!(
            stats.read_iops, 0,
            "column metadata already captured by the tail read must not be fetched again"
        );
    }

    #[tokio::test]
    async fn test_lazy_reader_fetches_only_columns_outside_the_tail() {
        let fs = FsFixture::default();
        // Many columns: the column metadata region outgrows the tail read, so the
        // retained window starts inside it. Columns before the window need a
        // request, columns inside it do not.
        let written_file = create_wide_direct_file(&fs, 128).await;

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let metadata_index = FileReader::read_metadata_index(&file_scheduler)
            .await
            .unwrap();
        let (window_start, window) = metadata_index
            .retained_column_metadata
            .as_ref()
            .expect("the tail must reach into the column metadata region");
        let offsets = &metadata_index.column_metadata_offsets;
        let (first_position, first_length) = offsets[0];
        let (last_position, last_length) = offsets[offsets.len() - 1];
        assert!(
            first_position + first_length <= *window_start,
            "c0 must lie before the retained window to be fetched"
        );
        assert!(
            last_position >= *window_start
                && last_position + last_length <= window_start + window.len() as u64,
            "the last column must lie inside the retained window"
        );

        let projection = versions::reader_projection_from_column_names(
            ConcreteFileVersion::V2_1,
            &written_file.schema,
            &["c0", "c127"],
        )
        .unwrap();
        let eager_reader = FileReader::try_open(
            file_scheduler.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let expected = eager_reader
            .read_stream_projected(
                lance_io::ReadBatchParams::RangeFull,
                127,
                16,
                projection.clone(),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let lazy_reader = ProjectedFileReader::try_open(
            file_scheduler,
            Some(projection.clone()),
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        fs.object_store.io_stats_incremental();
        let tasks = lazy_reader
            .read_tasks(
                lance_io::ReadBatchParams::Range(0..0),
                127,
                Some(projection),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        assert!(collect_read_tasks(tasks, 1).await.is_empty());
        let stats = fs.object_store.io_stats_incremental();
        assert_eq!(
            stats.read_iops, 1,
            "only the column outside the tail window needs a request"
        );
        assert_eq!(
            stats.read_bytes, first_length,
            "the request must cover exactly the uncovered column's metadata"
        );

        let tasks = lazy_reader
            .read_tasks(
                lance_io::ReadBatchParams::RangeFull,
                127,
                None,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        assert_eq!(expected, collect_read_tasks(tasks, 16).await);
    }

    #[rstest]
    #[case::legacy_blob(ConcreteFileVersion::V2_1, true)]
    #[case::blob_v2_2(ConcreteFileVersion::V2_2, true)]
    #[case::blob_v2_3(ConcreteFileVersion::V2_3, true)]
    #[case::packed_struct(ConcreteFileVersion::V2_3, false)]
    #[tokio::test]
    async fn test_lazy_reader_loads_only_selected_opaque_column_metadata(
        #[case] version: ConcreteFileVersion,
        #[case] is_blob: bool,
    ) {
        const TARGET_INDEX: usize = 37;
        const NUM_COLUMNS: usize = 80;
        let payloads = [Some(b"first".as_slice()), None, Some(b"second".as_slice())];
        let (field, values): (Field, ArrayRef) = match (is_blob, version) {
            (true, ConcreteFileVersion::V2_1) => (
                Field::new("target", DataType::LargeBinary, true)
                    .with_metadata(HashMap::from([(BLOB_META_KEY.to_string(), "true".into())])),
                Arc::new(LargeBinaryArray::from(payloads.to_vec())),
            ),
            (true, _) => (
                prepared_blob_field("target"),
                Arc::new(prepared_blob_array(&payloads)),
            ),
            (false, _) => {
                let fields = Fields::from(vec![
                    Field::new("left", DataType::Int32, false),
                    Field::new("right", DataType::Int32, false),
                ]);
                let packed = StructArray::new(
                    fields.clone(),
                    vec![
                        Arc::new(Int32Array::from(vec![2, 5, 8])),
                        Arc::new(Int32Array::from(vec![1, 3, 7])),
                    ],
                    None,
                );
                (
                    Field::new("target", DataType::Struct(fields), false).with_metadata(
                        HashMap::from([("lance-encoding:packed".into(), "true".into())]),
                    ),
                    Arc::new(packed),
                )
            }
        };
        let mut columns = (0..NUM_COLUMNS - 1)
            .map(|column| Field::new(format!("c{column}"), DataType::Int32, false))
            .collect::<Vec<_>>();
        columns.insert(TARGET_INDEX, field);
        let filler = Arc::new(Int32Array::from(vec![100, 101, 102])) as ArrayRef;
        let mut arrays = vec![filler; NUM_COLUMNS - 1];
        arrays.insert(TARGET_INDEX, values.clone());
        let schema = Arc::new(ArrowSchema::new(columns));
        let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            version,
            FileWriterOptions::default(),
        )
        .await;

        // Read only the footer initially so the tail cannot satisfy a column read.
        let file = fs.object_store.open(&fs.tmp_path).await.unwrap();
        let scheduler = fs
            .scheduler
            .open_reader(file.into())
            .with_block_size(0)
            .with_metadata_read_size(super::FOOTER_LEN)
            .unwrap();
        fs.object_store.io_stats_incremental();
        let index = Arc::new(FileReader::read_metadata_index(&scheduler).await.unwrap());
        let mut projection =
            versions::reader_projection_from_column_names(version, &index.file_schema, &["target"])
                .unwrap();
        assert_eq!(projection.column_indices, [TARGET_INDEX as u32]);
        let field = &mut Arc::make_mut(&mut projection.schema).fields[0];
        field.name = "output".into();
        field.id = 0;

        let io = Arc::new(crate::LanceEncodingsIo::new(scheduler));
        let reader = ProjectedFileReader::try_open_with_metadata_index(
            io.clone(),
            (*fs.tmp_path).clone(),
            Some(projection.clone()),
            Arc::<DecoderPlugins>::default(),
            index.clone(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let tasks = reader
            .read_tasks(
                ReadBatchParams::RangeFull,
                1024,
                None,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let batches = collect_read_tasks(tasks, 1).await;
        let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
        let actual = &batch["output"];
        if is_blob && version != ConcreteFileVersion::V2_1 {
            assert_descriptor(actual.as_struct(), &[Some(5), None, Some(6)], 1);
        } else {
            assert_eq!(actual.to_data(), values.to_data());
        }
        assert_eq!(batch.num_rows(), 3);

        let (offset, length) = index.column_metadata_offsets[TARGET_INDEX];
        let metadata_start = index.column_metadata_offsets[0].0;
        let (last_offset, last_length) = index.column_metadata_offsets[NUM_COLUMNS - 1];
        let stats = fs.object_store.io_stats_incremental();
        let ranges = stats
            .requests
            .into_iter()
            .filter_map(|request| request.range)
            .filter(|range| range.start < last_offset + last_length && range.end > metadata_start)
            .collect::<Vec<_>>();
        assert_eq!(ranges, [offset..offset + length]);

        if !is_blob {
            for reorder in [false, true] {
                let mut incomplete = projection.clone();
                let children = &mut Arc::make_mut(&mut incomplete.schema).fields[0].children;
                if reorder {
                    children.swap(0, 1);
                } else {
                    children.truncate(1);
                }
                let error = ProjectedFileReader::try_open_with_metadata_index(
                    io.clone(),
                    (*fs.tmp_path).clone(),
                    Some(incomplete),
                    Arc::<DecoderPlugins>::default(),
                    index.clone(),
                    &test_cache(),
                    FileReaderOptions::default(),
                )
                .await
                .unwrap_err();
                assert!(matches!(error, lance_core::Error::NotSupported { .. }));
                assert!(
                    error
                        .to_string()
                        .contains("stored layout of physical column 37")
                );
            }
        }
    }

    async fn assert_lazy_projection_matches_eager_and_reads_metadata_subset(
        fs: &FsFixture,
        projection: ReaderProjection,
        shape: &str,
    ) -> Vec<RecordBatch> {
        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let eager_reader = FileReader::try_open(
            file_scheduler.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let expected = eager_reader
            .read_stream_projected(
                lance_io::ReadBatchParams::RangeFull,
                127,
                16,
                projection.clone(),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let cache = test_cache();
        let lazy_reader = ProjectedFileReader::try_open(
            file_scheduler,
            Some(projection.clone()),
            Arc::<DecoderPlugins>::default(),
            &cache,
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let metadata_index = lazy_reader.metadata_index().unwrap();
        let requested_metadata_bytes = projection
            .column_indices
            .iter()
            .map(|column_index| metadata_index.column_metadata_offsets[*column_index as usize].1)
            .sum::<u64>();
        let total_metadata_bytes = metadata_index
            .column_metadata_offsets
            .iter()
            .map(|(_, length)| *length)
            .sum::<u64>();
        assert!(total_metadata_bytes > requested_metadata_bytes * 8);

        fs.object_store.io_stats_incremental();
        let tasks = lazy_reader
            .read_tasks(
                lance_io::ReadBatchParams::Range(0..0),
                127,
                None,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        assert!(collect_read_tasks(tasks, 1).await.is_empty());
        let metadata_stats = fs.object_store.io_stats_incremental();
        assert!(
            metadata_stats.read_bytes < total_metadata_bytes / 2,
            "lazy {shape} read fetched too much metadata: read {} bytes, requested column metadata is {} bytes, total column metadata is {} bytes",
            metadata_stats.read_bytes,
            requested_metadata_bytes,
            total_metadata_bytes
        );

        let tasks = lazy_reader
            .read_tasks(
                lance_io::ReadBatchParams::RangeFull,
                127,
                None,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let actual = collect_read_tasks(tasks, 16).await;
        assert_eq!(expected, actual);
        actual
    }

    #[tokio::test]
    async fn test_lazy_reader_fixed_size_list_projection_matches_eager_reader() {
        let fs = FsFixture::default();
        let written_file = create_wide_fixed_size_list_file(&fs, 512).await;
        let projection = versions::reader_projection_from_column_names(
            ConcreteFileVersion::V2_1,
            &written_file.schema,
            &["c17", "c509"],
        )
        .unwrap();
        assert!(projection.prefers_indexed_metadata(512));
        assert_lazy_projection_matches_eager_and_reads_metadata_subset(
            &fs,
            projection,
            "fixed-size-list",
        )
        .await;
    }

    #[tokio::test]
    async fn test_v2_0_rejects_indexed_metadata_reader() {
        let fs = FsFixture::default();
        let written_file = create_some_file(&fs, ConcreteFileVersion::V2_0).await;
        let projection = versions::reader_projection_from_column_names(
            ConcreteFileVersion::V2_0,
            &written_file.schema,
            &["score"],
        )
        .unwrap();
        assert!(projection.prefers_indexed_metadata(100));

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let err = ProjectedFileReader::try_open(
            file_scheduler,
            Some(projection),
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, lance_core::Error::NotSupported { .. }),
            "expected V2.0 indexed metadata open to fail, got {err:?}"
        );
    }

    #[tokio::test]
    async fn test_lazy_reader_nested_projection_compacts_physical_columns() {
        let fs = FsFixture::default();
        let written_file = create_wide_structural_file(&fs, 128).await;
        let projection = versions::reader_projection_from_column_names(
            ConcreteFileVersion::V2_1,
            &written_file.schema,
            &["s97.y", "l4", "s3"],
        )
        .unwrap();

        assert_eq!(
            projection
                .schema
                .fields
                .iter()
                .map(|field| field.name.as_str())
                .collect::<Vec<_>>(),
            vec!["s97", "l4", "s3"]
        );
        assert_eq!(projection.schema.fields[0].children.len(), 1);
        assert_eq!(projection.schema.fields[0].children[0].name, "y");
        assert_eq!(projection.schema.fields[2].children.len(), 2);
        assert_eq!(projection.column_indices.len(), 4);
        assert!(
            projection
                .column_indices
                .windows(2)
                .any(|indices| indices[0] > indices[1]),
            "the projection must reorder physical columns to exercise compact remapping"
        );
        assert!(projection.prefers_indexed_metadata(128 * 4));
        let actual = assert_lazy_projection_matches_eager_and_reads_metadata_subset(
            &fs, projection, "nested",
        )
        .await;
        assert!(
            actual
                .iter()
                .flat_map(|batch| batch.columns())
                .any(|column| column.null_count() > 0),
            "the structural projection must exercise nullable arrays"
        );
    }

    #[rstest]
    #[case::before_metadata_region(90, 5)]
    #[case::after_metadata_region(190, 20)]
    fn test_decode_cmo_table_rejects_out_of_range_offsets(
        #[case] position: u64,
        #[case] length: u64,
    ) {
        let mut cmo_table = [0; 16];
        cmo_table[0..8].copy_from_slice(&position.to_le_bytes());
        cmo_table[8..16].copy_from_slice(&length.to_le_bytes());
        let footer = super::Footer {
            column_meta_start: 100,
            column_meta_offsets_start: 200,
            global_buff_offsets_start: 200,
            num_global_buffers: 0,
            num_columns: 1,
            major_version: 2,
            minor_version: 1,
        };

        let err = FileReader::decode_cmo_table(Bytes::copy_from_slice(&cmo_table), &footer)
            .expect_err("out-of-range CMO entries must be rejected");
        assert!(
            matches!(err, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );
    }

    #[rstest]
    #[case::blob(BLOB_META_KEY)]
    #[case::packed_struct("lance-encoding:packed")]
    #[tokio::test]
    async fn test_lazy_reader_rejects_opaque_projection(#[case] metadata_key: &str) {
        let fs = FsFixture::default();
        let written_file = create_some_file(&fs, ConcreteFileVersion::V2_1).await;

        let ordinary_projection = versions::reader_projection_from_column_names(
            ConcreteFileVersion::V2_1,
            &written_file.schema,
            &["location.x"],
        )
        .unwrap();
        assert_eq!(ordinary_projection.schema.fields[0].children.len(), 1);
        assert!(ordinary_projection.prefers_indexed_metadata(100));

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let err = ProjectedFileReader::try_open(
            file_scheduler.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );

        let mut projection = ordinary_projection;
        Arc::make_mut(&mut projection.schema).fields[0]
            .metadata
            .insert(metadata_key.to_string(), "true".to_string());
        // A matching count is only a prefilter. The file's column layout
        // rejects the forged marker even when the projection claims one column.
        assert!(projection.prefers_indexed_metadata(100));

        let err = ProjectedFileReader::try_open(
            file_scheduler.clone(),
            Some(projection.clone()),
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, lance_core::Error::NotSupported { .. }),
            "expected NotSupported for {metadata_key}, got {err:?}"
        );
        assert!(err.to_string().contains("stored layout of physical column"));

        let index = projection.column_indices[0];
        for (indices, message) in [
            (vec![index, index], "more than once"),
            (vec![u32::MAX], "columns in the file"),
        ] {
            let invalid = ReaderProjection {
                schema: projection.schema.clone(),
                column_indices: indices,
            };
            let error = ProjectedFileReader::try_open(
                file_scheduler.clone(),
                Some(invalid),
                Arc::<DecoderPlugins>::default(),
                &test_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap_err();
            assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    // The projection-length validation lives in `DecodeEngine`, shared by the
    // eager and the lazy (indexed) metadata providers. The indexed provider loads
    // only the projected columns and renumbers them 0..N, so this checks that the
    // renumbered `column_infos`/`column_indices` still line up for the length
    // check: a mismatched-length projection is rejected through
    // `ProjectedFileReader`, and a single short column resolves to its own length.
    #[tokio::test]
    async fn test_lazy_reader_validates_unequal_length_projection() {
        use arrow_array::Int32Array;
        use lance_io::ReadBatchParams;

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("c", DataType::Int32, true),
        ]));
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        let fs = FsFixture::default();
        let mut writer = versions::v2_1::create_writer(
            fs.object_store.create(&fs.tmp_path).await.unwrap(),
            lance_schema.clone(),
            FileWriterOptions::default(),
        )
        .unwrap();
        // "a" has 5 rows, "c" has 1 -- an unequal-length file.
        writer
            .write_column(0, Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])))
            .await
            .unwrap();
        writer
            .write_column(1, Arc::new(Int32Array::from(vec![100])))
            .await
            .unwrap();
        writer.finish().await.unwrap();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let cache = test_cache();
        let open_indexed = |names: &[&str]| {
            let projection = versions::reader_projection_from_column_names(
                ConcreteFileVersion::V2_1,
                &lance_schema,
                names,
            )
            .unwrap();
            ProjectedFileReader::try_open(
                file_scheduler.clone(),
                Some(projection),
                Arc::<DecoderPlugins>::default(),
                &cache,
                FileReaderOptions::default(),
            )
        };

        // A mismatched-length projection [a, c] (5 vs 1) is rejected at read time,
        // through the indexed provider's renumbered column infos.
        let lazy = open_indexed(&["a", "c"]).await.unwrap();
        // (`read_tasks` yields a stream, which is not `Debug`, so match rather
        // than `unwrap_err`.)
        let err = match lazy
            .read_tasks(
                ReadBatchParams::RangeFull,
                1024,
                None,
                FilterExpression::no_filter(),
            )
            .await
        {
            Ok(_) => panic!("expected the mismatched-length projection to be rejected"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("a=5") && err.contains("c=1"),
            "error should name each column's length, got: {err}"
        );

        // A single short column resolves to its own length (1), not the file's
        // longest column.
        let lazy = open_indexed(&["c"]).await.unwrap();
        let tasks = lazy
            .read_tasks(
                ReadBatchParams::RangeFull,
                1024,
                None,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let batches = collect_read_tasks(tasks, 16).await;
        let values: Vec<Option<i32>> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(values, vec![Some(100)]);
    }

    #[test_log::test(tokio::test)]
    async fn test_compressing_buffer() {
        let fs = FsFixture::default();

        let written_file = create_some_file(&fs, ConcreteFileVersion::V2_0).await;
        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();

        // We can specify the projection as part of the read operation via read_stream_projected
        let file_reader = FileReader::try_open(
            file_scheduler.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let mut projection = written_file.schema.project(&["score"]).unwrap();
        for field in projection.fields.iter_mut() {
            field
                .metadata
                .insert("lance:compression".to_string(), "zstd".to_string());
        }
        let projection = ReaderProjection {
            column_indices: projection.fields.iter().map(|f| f.id as u32).collect(),
            schema: Arc::new(projection),
        };

        let batch_stream = file_reader
            .read_stream_projected(
                lance_io::ReadBatchParams::RangeFull,
                1024,
                16,
                projection.clone(),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();

        let projection_arrow = Arc::new(ArrowSchema::from(projection.schema.as_ref()));
        verify_expected(
            &written_file.data,
            batch_stream,
            1024,
            Some(Box::new(move |batch: &RecordBatch| {
                batch.project_by_schema(&projection_arrow).unwrap()
            })),
        )
        .await;
    }

    #[tokio::test]
    async fn test_read_all() {
        let fs = FsFixture::default();
        let WrittenFile { data, .. } = create_some_file(&fs, ConcreteFileVersion::V2_0).await;
        let total_rows = data.iter().map(|batch| batch.num_rows()).sum::<usize>();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let batches = file_reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                total_rows as u32,
                16,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), total_rows);
    }

    /// The writer cuts a column into many small pages when its buffer is
    /// small (or, for nested columns, when the rep/def levels of a page hit
    /// the mini-block budget). Reading them must not cost one request per page.
    #[rstest]
    #[tokio::test]
    async fn binary_slices_file_reader_crosses_pages_and_preserves_fallback(
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
        #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)] encoding: &str,
    ) {
        let values = (0..6).map(|row| vec![b'a' + row; 8192]).collect::<Vec<_>>();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::UInt32, false),
            Field::new("payload", DataType::LargeBinary, false).with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_owned(),
                encoding.to_owned(),
            )])),
        ]));
        let batches = values
            .chunks(2)
            .enumerate()
            .map(|(batch, values)| {
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(UInt32Array::from(vec![
                            batch as u32 * 2,
                            batch as u32 * 2 + 1,
                        ])),
                        Arc::new(LargeBinaryArray::from_iter_values(values)),
                    ],
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
            &fs,
            version,
            FileWriterOptions {
                data_cache_bytes: Some(1),
                ..Default::default()
            },
        )
        .await;
        let scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert!(reader.metadata().column_infos[1].page_infos.len() >= 2);
        fs.object_store.io_stats_incremental();
        let slices = [120..137, 0..0, 3..11, 5..9];
        for row in [0, 2, 5] {
            let selected = reader.try_prepare_binary_value(1, row).await.unwrap();
            if encoding == STRUCTURAL_ENCODING_MINIBLOCK && version != ConcreteFileVersion::V2_0 {
                let value = selected.expect("current binary mini-block must support byte reads");
                assert_eq!(value.len(), values[row as usize].len() as u64);
                let before = fs.object_store.io_stats_snapshot();
                let again = reader
                    .try_prepare_binary_value(1, row)
                    .await
                    .unwrap()
                    .unwrap();
                let after = fs.object_store.io_stats_snapshot();
                assert_eq!(again.len(), value.len());
                assert_eq!(
                    before.read_iops, after.read_iops,
                    "cached preparation must not issue metadata reads"
                );
                assert_eq!(before.read_bytes, after.read_bytes);
                let selected = value.read_slices(&slices).await.unwrap();
                let tail = value
                    .read_slices(&[value.len() - 1..value.len()])
                    .await
                    .unwrap();
                assert_eq!(tail[0].as_ref(), &values[row as usize][8191..]);
                for (bytes, slice) in selected.iter().zip(&slices) {
                    assert_eq!(
                        bytes.as_ref(),
                        &values[row as usize][slice.start as usize..slice.end as usize]
                    );
                }
            } else {
                assert!(
                    selected.is_none(),
                    "unsupported layouts must request ordinary decoding"
                );
            }
        }
        let stats = fs.object_store.io_stats_incremental();
        assert!(
            stats.read_bytes < 8192,
            "byte selections must not read a complete value: {}",
            stats.read_bytes
        );
        let error = reader.try_prepare_binary_value(2, 0).await.unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("physical columns"));
        let error = reader.try_prepare_binary_value(1, 6).await.unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("outside physical column"));
        // The optional reader must leave ordinary scanning and unsupported
        // encodings intact, including values on either side of page boundaries.
        let batches = reader
            .read_stream(
                ReadBatchParams::RangeFull,
                100,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let actual = concat_batches(&batches[0].schema(), &batches).unwrap();
        for (row, value) in values.iter().enumerate() {
            assert_eq!(actual["payload"].as_binary::<i64>().value(row), value);
        }
    }

    #[tokio::test]
    async fn binary_slices_file_reader_uses_physical_column_row_domain() {
        let schema = ArrowSchema::new(vec![
            Field::new("short", DataType::Int32, false),
            Field::new("payload", DataType::LargeBinary, false).with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_owned(),
                STRUCTURAL_ENCODING_MINIBLOCK.to_owned(),
            )])),
        ]);
        let fs = FsFixture::default();
        let mut writer = versions::v2_3::create_writer(
            fs.object_store.create(&fs.tmp_path).await.unwrap(),
            Schema::try_from(&schema).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        writer
            .write_column(0, Arc::new(Int32Array::from(vec![1])))
            .await
            .unwrap();
        let values = [vec![b'a'; 1024], vec![b'b'; 1024], vec![b'c'; 1024]];
        writer
            .write_column(1, Arc::new(LargeBinaryArray::from_iter_values(&values)))
            .await
            .unwrap();
        writer.finish().await.unwrap();
        let scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(reader.column_num_rows(0).unwrap(), 1);
        assert_eq!(reader.column_num_rows(1).unwrap(), 3);
        let error = reader.try_prepare_binary_value(0, 1).await.unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("outside physical column"));
        let selected = reader
            .try_prepare_binary_value(1, 2)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(selected.len(), 1024);
        let selected = selected.read_slices(&[4..12]).await.unwrap();
        assert_eq!(selected[0].as_ref(), &values[2][4..12]);
        let error = reader.try_prepare_binary_value(1, 3).await.unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("outside physical column"));
    }

    #[tokio::test]
    async fn test_inline_projected_read_preserves_decode_batch_size() {
        let fs = FsFixture::default();
        let input = arrow_array::record_batch!(
            ("value", Utf8, ["a", "bb", "ccc", "dddd", "e", "ff"]),
            ("other", Int32, [0, 1, 2, 3, 4, 5])
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(input.clone())], input.schema()),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;
        let scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            scheduler,
            None,
            Arc::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let projection = versions::reader_projection_from_column_names(
            reader.version(),
            reader.schema(),
            &["value"],
        )
        .unwrap();
        let mut batches = reader
            .read_stream_projected_with_inline_decode(
                ReadBatchParams::Ranges(vec![0..2, 3..6].into()),
                2,
                2,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let expected = input.project(&[0]).unwrap();
        for batch in [
            expected.slice(0, 2),
            expected.slice(3, 2),
            expected.slice(5, 1),
        ] {
            assert_eq!(batches.try_next().await.unwrap(), Some(batch));
        }
        assert!(batches.try_next().await.unwrap().is_none());
        assert!(batches.try_next().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_read_batches_page_reads_into_one_request() {
        let fs = FsFixture::default();
        // Every batch is 40 KiB of values, so the 64 KiB buffer flushes a page
        // after every second batch.
        let reader = gen_batch()
            .col("x", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(10_000), BatchCount::from(10));
        write_lance_file(
            reader,
            &fs,
            ConcreteFileVersion::V2_1,
            FileWriterOptions {
                data_cache_bytes: Some(64 * 1024),
                ..Default::default()
            },
        )
        .await;

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let num_pages = file_reader.metadata().column_infos[0].page_infos.len();
        assert!(
            num_pages > 4,
            "the writer must cut several pages, got {num_pages}"
        );

        let read_all = || async {
            file_reader
                .read_stream(
                    lance_io::ReadBatchParams::RangeFull,
                    100_000,
                    16,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
        };
        // The first read also initializes the page metadata; the cache keeps
        // it, so the second read is data I/O only.
        read_all().await;
        fs.object_store.io_stats_incremental();
        let batches = read_all().await;
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            100_000
        );
        let stats = fs.object_store.io_stats_incremental();
        assert_eq!(
            stats.read_iops, 1,
            "{num_pages} adjacent pages must be read together, not one request each"
        );
    }

    /// Read `ranges` of every column through a clone of `reader` that merges
    /// requested byte ranges at most `gap` bytes apart (the store's block size
    /// when `None`), returning the batch and the requests the read made.
    async fn read_ranges_with_gap(
        reader: &FileReader,
        ranges: &[std::ops::Range<u64>],
        gap: Option<u64>,
    ) -> (RecordBatch, u64) {
        let stats = IoStats::new();
        let mut reader = reader.with_io_stats(stats.recorder());
        if let Some(gap) = gap {
            reader = reader.with_coalesce_gap(gap);
        }
        let batches = reader
            .read_stream(
                lance_io::ReadBatchParams::Ranges(ranges.into()),
                u32::MAX,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
        (batch, stats.snapshot().iops)
    }

    /// A reader's coalescing gap changes only the requests that a read of
    /// scattered rows makes: every gap returns the same batch, a wider gap
    /// makes no more requests than a narrower one, and a gap that covers the
    /// file makes at most one request per column page.
    #[rstest]
    #[case::v2_0(ConcreteFileVersion::V2_0)]
    #[case::v2_2(ConcreteFileVersion::V2_2)]
    #[tokio::test]
    async fn test_coalesce_gap_keeps_ranges_reads(#[case] version: ConcreteFileVersion) {
        const PAGES: u32 = 4;
        const PAGE_ROWS: u64 = 1024;
        let fs = FsFixture::default();
        let codes =
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, true)), 64);
        let reader = gen_batch()
            .col("x", array::step::<Int32Type>())
            .col("codes", array::rand_type(&codes))
            .into_reader_rows(RowCount::from(PAGE_ROWS), BatchCount::from(PAGES));
        // Without a cache, every written batch is a page of each column.
        let WrittenFile { data, .. } = write_lance_file(
            reader,
            &fs,
            version,
            FileWriterOptions {
                data_cache_bytes: Some(1),
                ..Default::default()
            },
        )
        .await;
        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let num_pages = file_reader
            .metadata()
            .column_infos
            .iter()
            .map(|column| column.page_infos.len() as u64)
            .sum::<u64>();
        assert!(
            num_pages >= 2 * u64::from(PAGES),
            "the writer must cut a page of each column per batch, got {num_pages}"
        );

        // Single rows 97 apart, a run across the end of the first page and
        // a run inside a page.
        let rows = (0..PAGE_ROWS * u64::from(PAGES))
            .filter(|row| {
                row.is_multiple_of(97) || (1020..1030).contains(row) || (3000..3003).contains(row)
            })
            .collect::<Vec<_>>();
        let mut ranges: Vec<std::ops::Range<u64>> = Vec::new();
        for &row in &rows {
            match ranges.last_mut() {
                Some(last) if last.end == row => last.end += 1,
                _ => ranges.push(row..row + 1),
            }
        }
        let indices = UInt32Array::from_iter_values(rows.iter().map(|&row| row as u32));
        let expected = concat_batches(&data[0].schema(), &data)
            .unwrap()
            .take(&indices)
            .unwrap();

        // The first read also initializes the page metadata; the cache keeps
        // it, so the reads below are data I/O only.
        let (baseline, _) = read_ranges_with_gap(&file_reader, &ranges, None).await;
        assert_eq!(baseline.columns(), expected.columns());
        let mut requests = Vec::new();
        for gap in [0, 64 * 1024, 256 * 1024, 1024 * 1024, u64::MAX] {
            let (batch, gap_requests) =
                read_ranges_with_gap(&file_reader, &ranges, Some(gap)).await;
            assert_eq!(batch, baseline, "gap={gap}");
            requests.push(gap_requests);
        }
        assert!(
            requests.windows(2).all(|pair| pair[1] <= pair[0]),
            "{requests:?}"
        );
        let covering = requests[requests.len() - 1];
        assert!(
            covering <= num_pages,
            "{covering} requests for {num_pages} column pages"
        );
        if version == ConcreteFileVersion::V2_0 {
            // Each run of each column is its own request at gap 0.
            assert!(requests[0] > covering, "{requests:?}");
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_take_batches_column_reads_into_one_request(
        #[values(ConcreteFileVersion::V2_0, ConcreteFileVersion::V2_1)]
        version: ConcreteFileVersion,
    ) {
        let fs = FsFixture::default();
        // 16 int32 columns of 256 rows: one 1 KiB page each, written back to
        // back, so one row's reads sit within the local 4 KiB block size.
        let mut generator = gen_batch();
        for i in 0..16 {
            generator = generator.col(format!("c{i}"), array::step::<Int32Type>());
        }
        write_lance_file(
            generator.into_reader_rows(RowCount::from(256), BatchCount::from(1)),
            &fs,
            version,
            FileWriterOptions::default(),
        )
        .await;

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let take = |row: u32| {
            let file_reader = &file_reader;
            async move {
                file_reader
                    .read_stream(
                        lance_io::ReadBatchParams::Indices(UInt32Array::from(vec![row])),
                        1,
                        1,
                        FilterExpression::no_filter(),
                    )
                    .await
                    .unwrap()
                    .try_collect::<Vec<_>>()
                    .await
                    .unwrap()
            }
        };
        // The first take also initializes the page metadata; the cache keeps
        // it, so the second take is data I/O only.
        take(3).await;
        fs.object_store.io_stats_incremental();
        let batches = take(200).await;
        let stats = fs.object_store.io_stats_incremental();
        assert_eq!(
            stats.read_iops, 1,
            "one row across 16 adjacent column pages must be one request, not one per column"
        );
        assert_eq!(batches[0].num_columns(), 16);
        for column in batches[0].columns() {
            assert_eq!(column.as_primitive::<Int32Type>().value(0), 200);
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_blocking_take(
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2
        )]
        version: ConcreteFileVersion,
    ) {
        let fs = FsFixture::default();
        let WrittenFile { data, schema, .. } = create_some_file(&fs, version).await;
        let total_rows = data.iter().map(|batch| batch.num_rows()).sum::<usize>();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler.clone(),
            Some(
                versions::reader_projection_from_column_names(version, &schema, &["score"])
                    .unwrap(),
            ),
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let batches = tokio::task::spawn_blocking(move || {
            file_reader
                .read_stream_projected_blocking(
                    lance_io::ReadBatchParams::Indices(UInt32Array::from(vec![0, 1, 2, 3, 4])),
                    total_rows as u32,
                    None,
                    FilterExpression::no_filter(),
                )
                .unwrap()
                .collect::<ArrowResult<Vec<_>>>()
                .unwrap()
        })
        .await
        .unwrap();

        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 5);
        assert_eq!(batches[0].num_columns(), 1);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_drop_in_progress() {
        let fs = FsFixture::default();
        let WrittenFile { data, .. } = create_some_file(&fs, ConcreteFileVersion::V2_0).await;
        let total_rows = data.iter().map(|batch| batch.num_rows()).sum::<usize>();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let mut batches = file_reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                (total_rows / 10) as u32,
                16,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();

        drop(file_reader);

        let batch = batches.next().await.unwrap().unwrap();
        assert!(batch.num_rows() > 0);

        // Drop in-progress scan
        drop(batches);
    }

    #[tokio::test]
    async fn drop_while_scheduling() {
        // This is a bit of a white-box test, pokes at the internals.  We want to
        // test the case where the read stream is dropped before the scheduling
        // thread finishes.  We can't do that in a black-box fashion because the
        // scheduling thread runs in the background and there is no easy way to
        // pause / gate it.

        // It's a regression for a bug where the scheduling thread would panic
        // if the stream was dropped before it finished.

        let fs = FsFixture::default();
        let written_file = create_some_file(&fs, ConcreteFileVersion::V2_0).await;
        let total_rows = written_file
            .data
            .iter()
            .map(|batch| batch.num_rows())
            .sum::<usize>();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let projection = versions::reader_projection_from_whole_schema(
            &written_file.schema,
            ConcreteFileVersion::V2_0,
        );
        let column_infos = file_reader.metadata().column_infos.clone();
        let mut decode_scheduler = DecodeBatchScheduler::try_new(
            &projection.schema,
            &projection.column_indices,
            &column_infos,
            &vec![],
            total_rows as u64,
            Arc::<DecoderPlugins>::default(),
            file_reader.scheduler(),
            test_cache(),
            &FilterExpression::no_filter(),
            &DecoderConfig::default(),
        )
        .await
        .unwrap();

        let range = 0..total_rows as u64;

        let (tx, rx) = mpsc::unbounded_channel();

        // Simulate the stream / decoder being dropped
        drop(rx);

        // Scheduling should not panic
        decode_scheduler.schedule_range(
            range,
            &FilterExpression::no_filter(),
            tx,
            file_reader.scheduler(),
        )
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_read_empty_range() {
        // Setting the log facade's maximum level affects every test in the process.
        const CHILD_ENV: &str = "LANCE_TEST_EMPTY_FILE_READ_DEBUG_CHILD";
        if std::env::var_os(CHILD_ENV).is_none() {
            let output = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    std::thread::current().name().unwrap(),
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success(),
                "child test failed: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
            return;
        }

        const READER_TARGET: &str = "lance_file::reader";
        struct ReaderLogger(Mutex<Vec<String>>);
        static LOGGER: ReaderLogger = ReaderLogger(Mutex::new(Vec::new()));
        impl log::Log for ReaderLogger {
            fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
                metadata.target() == READER_TARGET && metadata.level() == log::Level::Debug
            }

            fn log(&self, record: &log::Record<'_>) {
                if self.enabled(record.metadata()) {
                    self.0.lock().unwrap().push(record.args().to_string());
                }
            }

            fn flush(&self) {}
        }
        log::set_logger(&LOGGER).unwrap();
        log::set_max_level(log::LevelFilter::Debug);
        assert!(log::log_enabled!(target: READER_TARGET, log::Level::Debug));

        let fs = FsFixture::default();
        let version = ConcreteFileVersion::V2_0;
        let WrittenFile { data, schema, .. } = create_some_file(&fs, version).await;
        let row_count = data.iter().map(RecordBatch::num_rows).sum::<usize>() as u64;
        let projection =
            versions::reader_projection_from_column_names(version, &schema, &["score"]).unwrap();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            Some(projection),
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let score = data[0].project(&[0]).unwrap();
        let expected_schema = score.schema();
        let expected_index_row = score.slice(4, 1);
        let expected_rows =
            concat_batches(&expected_schema, &[score.slice(0, 2), score.slice(4, 2)]).unwrap();
        for (params, expected) in [
            (ReadBatchParams::Range(0..0), &[][..]),
            (ReadBatchParams::Ranges(Arc::new([])), &[]),
            (
                ReadBatchParams::Ranges(Arc::new([row_count..row_count])),
                &[],
            ),
            (
                ReadBatchParams::Indices(UInt32Array::from(Vec::<u32>::new())),
                &[],
            ),
            (
                ReadBatchParams::Indices(UInt32Array::from(vec![4])),
                std::slice::from_ref(&expected_index_row),
            ),
            (
                ReadBatchParams::Ranges(Arc::new([0..2, 4..6])),
                std::slice::from_ref(&expected_rows),
            ),
            (
                ReadBatchParams::Ranges(Arc::new([0..2, 2..2, 4..6])),
                std::slice::from_ref(&expected_rows),
            ),
        ] {
            let stream = file_reader
                .read_stream(params.clone(), 1024, 16, FilterExpression::no_filter())
                .await
                .unwrap();
            assert_eq!(stream.schema(), expected_schema, "{params:?}");
            assert_eq!(
                stream.try_collect::<Vec<_>>().await.unwrap(),
                expected,
                "{params:?}"
            );

            let file_reader = file_reader.clone();
            let expected_schema = expected_schema.clone();
            let (batches, params) = tokio::task::spawn_blocking(move || {
                let reader = file_reader
                    .read_stream_projected_blocking(
                        params.clone(),
                        1024,
                        None,
                        FilterExpression::no_filter(),
                    )
                    .unwrap();
                assert_eq!(reader.schema(), expected_schema, "{params:?}");
                (reader.collect::<ArrowResult<Vec<_>>>().unwrap(), params)
            })
            .await
            .unwrap();
            assert_eq!(batches, expected, "{params:?}");
        }

        let past_end = row_count + 1;
        let params = ReadBatchParams::Ranges(Arc::new([past_end..past_end]));
        let async_error = file_reader
            .read_stream(params.clone(), 1024, 16, FilterExpression::no_filter())
            .await
            .map(drop)
            .unwrap_err();
        let blocking_error = tokio::task::spawn_blocking(move || {
            file_reader
                .read_stream_projected_blocking(params, 1024, None, FilterExpression::no_filter())
                .map(drop)
                .unwrap_err()
        })
        .await
        .unwrap();
        for error in [async_error, blocking_error] {
            assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
            assert!(error.to_string().contains("cannot read"), "{error}");
        }

        let messages = LOGGER.0.lock().unwrap();
        // The single-index selection logs once for each reader API.
        assert_eq!(
            messages
                .iter()
                .filter(|message| message.starts_with("Taking 1 rows with span Some(4..=4),"))
                .count(),
            2,
            "{messages:?}"
        );
    }

    #[rstest]
    #[case::v2_0(ConcreteFileVersion::V2_0)]
    #[case::v2_1(ConcreteFileVersion::V2_1)]
    #[case::v2_2(ConcreteFileVersion::V2_2)]
    #[tokio::test]
    async fn test_read_reversed_range(#[case] version: ConcreteFileVersion) {
        let fs = FsFixture::default();
        create_some_file(&fs, version).await;
        let file_reader = Arc::new(
            FileReader::try_open(
                fs.scheduler
                    .open_file(&fs.tmp_path, &CachedFileSize::unknown())
                    .await
                    .unwrap(),
                None,
                Arc::<DecoderPlugins>::default(),
                &test_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap(),
        );

        // Built as struct literals because clippy rejects a literal reversed range.
        let reversed = std::ops::Range { start: 7, end: 3 };
        for params in [
            ReadBatchParams::Range(reversed.clone()),
            ReadBatchParams::Ranges(Arc::new([0..2, reversed.start as u64..reversed.end as u64])),
        ] {
            let async_error = file_reader
                .read_stream(params.clone(), 1024, 16, FilterExpression::no_filter())
                .await
                .map(drop)
                .unwrap_err();
            let file_reader = file_reader.clone();
            let blocking_params = params.clone();
            let blocking_error = tokio::task::spawn_blocking(move || {
                file_reader
                    .read_stream_projected_blocking(
                        blocking_params,
                        1024,
                        None,
                        FilterExpression::no_filter(),
                    )
                    .map(drop)
                    .unwrap_err()
            })
            .await
            .unwrap();
            for error in [async_error, blocking_error] {
                assert!(
                    matches!(error, lance_core::Error::InvalidInput { .. }),
                    "{params:?}: {error}"
                );
                assert!(error.to_string().contains("reversed range"), "{error}");
            }
        }
    }

    #[rstest]
    #[case::small_budget(1024 * 1024, false)]
    #[case::medium_budget(4 * 1024 * 1024, true)]
    #[case::large_budget(16 * 1024 * 1024, true)]
    #[tokio::test]
    async fn test_byte_sized_read_plans_sparse_utf8_ranges(
        #[case] target: u64,
        #[case] grows_first_batch: bool,
    ) {
        let fs = FsFixture::default();
        let strings =
            StringArray::from_iter_values((0..8192).map(|row| format!("{row:04x}-row-{row:04x}")));
        let field = Field::new("text", DataType::Utf8, false).with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
        )]));
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let input = RecordBatch::try_new(schema.clone(), vec![Arc::new(strings)]).unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(input)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let reader = FileReader::try_open(
            fs.scheduler
                .open_file(&fs.tmp_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions {
                batch_size_bytes: Some(target),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let ranges = (0..8192)
            .step_by(2)
            .map(|row| row..row + 1)
            .collect::<Vec<_>>();
        let batches = reader
            .read_stream(
                ReadBatchParams::Ranges(ranges.into()),
                8192,
                4,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let first = &batches[0];
        let capacity = first.column(0).get_buffer_memory_size();
        // Repeated chunk selections can now be sized before decoding, allowing
        // the first batch to grow beyond the 128-row probe when its buffers fit.
        if grows_first_batch {
            assert!(
                first.num_rows() > 128,
                "first batch had {} rows and retained {capacity} B",
                first.num_rows()
            );
        } else {
            assert_eq!(
                first.num_rows(),
                128,
                "first batch capacity was {capacity} B"
            );
        }
        assert!(capacity <= target as usize);
        let output = concat_batches(&batches[0].schema(), &batches).unwrap();
        let expected = StringArray::from_iter_values(
            (0..8192)
                .step_by(2)
                .map(|row| format!("{row:04x}-row-{row:04x}")),
        );
        assert_eq!(output.column(0).as_string::<i32>(), &expected);
    }

    #[tokio::test]
    async fn test_reused_reader_keeps_decoded_byte_budget_for_zstd_miniblocks() {
        let fs = FsFixture::default();
        // Unique prefixes avoid dictionary encoding while the suffix compresses well.
        let suffix = "x".repeat(252);
        let strings =
            StringArray::from_iter_values((0..1024).map(|row| format!("{row:04x}{suffix}")));
        let field = Field::new("text", DataType::Utf8, false).with_metadata(HashMap::from([
            (
                STRUCTURAL_ENCODING_META_KEY.to_owned(),
                STRUCTURAL_ENCODING_MINIBLOCK.to_owned(),
            ),
            (COMPRESSION_META_KEY.to_owned(), "zstd".to_owned()),
            (MINICHUNK_SIZE_META_KEY.to_owned(), "4096".to_owned()),
        ]));
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let input = RecordBatch::try_new(schema.clone(), vec![Arc::new(strings)]).unwrap();
        let range = 128..896;
        let expected = input.slice(range.start, range.len());
        write_lance_file(
            RecordBatchIterator::new([Ok(input)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let target = 160 * 1024;
        let mut reader = FileReader::try_open(
            fs.scheduler
                .open_file(&fs.tmp_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions {
                batch_size_bytes: Some(target),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let pages = &reader.metadata().column_infos[0].page_infos;
        assert_eq!(pages.len(), 1);
        let metadata::compressive_encoding::Compression::General(compression) =
            chunked_file_value_compression(&pages[0].encoding)
        else {
            panic!("expected general-purpose compression on the mini-block values");
        };
        assert_eq!(
            compression.compression.as_ref().unwrap().scheme(),
            metadata::CompressionScheme::CompressionAlgorithmZstd
        );
        assert!(pages[0].buffer_offsets_and_sizes[1].1 < target / 4);

        // Keep the pool's cache active so an unpooled read would reread the page's chunk index.
        reader.core.cache = Arc::new(LanceCache::no_cache());
        let cold_stats = IoStats::new();
        let warm_stats = IoStats::new();
        for stats in [&cold_stats, &warm_stats] {
            let batches = reader
                .with_io_stats(stats.recorder())
                .read_stream(
                    ReadBatchParams::Range(range.clone()),
                    1024,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            // The 128-row probe can grow to 256 rows with the decoded byte estimate.
            // Using compressed sizes would admit all 768 rows at once.
            assert_eq!(batches[0].num_rows(), 256);
            let output = concat_batches(&batches[0].schema(), &batches).unwrap();
            assert_eq!(output.columns(), expected.columns());
        }
        assert!(reader.core.base_plan.get().unwrap().scheduler.is_some());
        let cold_bytes = cold_stats.snapshot().bytes_read;
        let warm_bytes = warm_stats.snapshot().bytes_read;
        assert!(
            warm_bytes < cold_bytes,
            "expected the reused scheduler to skip reading the chunk index ({warm_bytes} vs {cold_bytes} bytes read)"
        );
    }

    #[tokio::test]
    async fn test_single_get_index_built_lazily() {
        let _guard = super::single_get::tests::ENV_LOCK.lock().await;
        let fs = FsFixture::default();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "x",
            DataType::UInt64,
            false,
        )]));
        let values = UInt64Array::from_iter_values(0..64);
        let input = RecordBatch::try_new(schema.clone(), vec![Arc::new(values)]).unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(input)], schema.clone()),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap();
        let projected = ProjectedFileReader::try_open(
            fs.scheduler
                .open_file(&fs.tmp_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            Some(ReaderProjection {
                schema: Arc::new(lance_schema),
                column_indices: vec![0],
            }),
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let tasks = projected
            .read_tasks(
                ReadBatchParams::Range(0..1),
                16,
                None,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let batches: Vec<_> = tasks
            .map(|t| t.task)
            .buffered(1)
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        let projected_plan = projected.core.base_plan.get().unwrap();
        assert!(projected_plan.scheduler.is_some());
        assert!(
            projected_plan.single_get_index.get().is_none(),
            "read_tasks should not eagerly build SingleGetIndex"
        );

        let reader = FileReader::try_open(
            fs.scheduler
                .open_file(&fs.tmp_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        // Indices and multi-range stream reads do not qualify for single-GET.
        let indices_batches: Vec<_> = reader
            .read_stream(
                ReadBatchParams::Indices(arrow_array::UInt32Array::from(vec![0, 5])),
                16,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            indices_batches
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>(),
            2
        );
        let plan = reader.core.base_plan.get().unwrap();
        assert!(plan.scheduler.is_some());
        assert!(
            plan.single_get_index.get().is_none(),
            "Indices read_stream should not initialize SingleGetIndex"
        );

        let multi_range_batches: Vec<_> = reader
            .read_stream(
                ReadBatchParams::Ranges(Arc::from([0..2, 10..12])),
                16,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            multi_range_batches
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>(),
            4
        );
        assert!(
            plan.single_get_index.get().is_none(),
            "multi-range read_stream should not initialize SingleGetIndex"
        );

        // A single contiguous range read lazily initializes and caches the index.
        let range_batches: Vec<_> = reader
            .read_stream(
                ReadBatchParams::Range(0..4),
                16,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            range_batches
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>(),
            4
        );
        let first_ptr = plan
            .single_get_index
            .get()
            .expect("contiguous range read_stream should initialize SingleGetIndex")
            .as_ref()
            .expect("flat single-page column should build SingleGetIndex")
            as *const super::single_get::SingleGetIndex;

        let second_batches: Vec<_> = reader
            .read_stream(
                ReadBatchParams::Range(4..8),
                16,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            second_batches
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>(),
            4
        );
        let second_ptr = plan.single_get_index.get().unwrap().as_ref().unwrap()
            as *const super::single_get::SingleGetIndex;
        assert!(std::ptr::eq(first_ptr, second_ptr));
    }

    async fn write_file_with_global_buffer(fs: &FsFixture, buffer: Bytes) {
        let lance_schema =
            lance_core::datatypes::Schema::try_from(&ArrowSchema::new(vec![Field::new(
                "foo",
                DataType::Int32,
                true,
            )]))
            .unwrap();

        let mut file_writer = versions::v2_1::create_writer(
            fs.object_store.create(&fs.tmp_path).await.unwrap(),
            lance_schema,
            FileWriterOptions::default(),
        )
        .unwrap();

        let buf_index = file_writer.add_global_buffer(buffer).await.unwrap();
        assert_eq!(buf_index, 1);

        file_writer.finish().await.unwrap();
    }

    #[test]
    fn test_decode_footer_reports_actual_magic_bytes_on_mismatch() {
        // decode_footer only reads the trailing FOOTER_LEN bytes, so a buffer of
        // zeros with a bad 4-byte magic at the end is enough to trigger the check.
        let mut footer_bytes = vec![0u8; super::FOOTER_LEN];
        let bad_magic = b"BAD!";
        let len = footer_bytes.len();
        footer_bytes[len - 4..].copy_from_slice(bad_magic);

        let error = FileReader::decode_footer(&Bytes::from(footer_bytes))
            .expect_err("footer with wrong magic must fail to decode");

        let message = error.to_string();
        assert!(
            message.contains(&format!("{:?}", bad_magic.as_slice())),
            "error should report the bytes actually read, got: {message}"
        );
        assert!(
            message.contains(&format!("{:?}", super::MAGIC)),
            "error should still report the expected magic, got: {message}"
        );
    }

    #[test]
    fn test_validate_footer_rejects_out_of_order_offsets() {
        let footer = crate::reader::Footer {
            column_meta_start: 300,
            column_meta_offsets_start: 200,
            global_buff_offsets_start: 400,
            num_global_buffers: 1,
            num_columns: 1,
            major_version: 2,
            minor_version: 2,
        };
        let error = FileReader::validate_footer(&footer, 1024)
            .expect_err("out-of-order footer offsets must fail");
        assert!(
            error
                .to_string()
                .contains("is after the column metadata offsets table start"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_validate_footer_rejects_offset_past_end() {
        let footer = crate::reader::Footer {
            column_meta_start: 100,
            column_meta_offsets_start: 200,
            global_buff_offsets_start: 2048,
            num_global_buffers: 1,
            num_columns: 1,
            major_version: 2,
            minor_version: 2,
        };
        let error =
            FileReader::validate_footer(&footer, 1024).expect_err("offset past the file end");
        assert!(
            error.to_string().contains("beyond the file size"),
            "unexpected error: {error}"
        );
    }

    fn prepared_blob_field(name: &str) -> Field {
        Field::new(
            name,
            DataType::Struct(
                vec![
                    Field::new("kind", DataType::UInt8, true),
                    Field::new("data", DataType::LargeBinary, true),
                    Field::new("uri", DataType::Utf8, true),
                    Field::new("blob_id", DataType::UInt32, true),
                    Field::new("blob_size", DataType::UInt64, true),
                    Field::new("position", DataType::UInt64, true),
                ]
                .into(),
            ),
            true,
        )
        .with_metadata(HashMap::from([(
            lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
            lance_arrow::BLOB_V2_EXT_NAME.to_string(),
        )]))
    }

    fn prepared_blob_array(payloads: &[Option<&'static [u8]>]) -> StructArray {
        let blob_fields = Fields::from(vec![
            Field::new("kind", DataType::UInt8, true),
            Field::new("data", DataType::LargeBinary, true),
            Field::new("uri", DataType::Utf8, true),
            Field::new("blob_id", DataType::UInt32, true),
            Field::new("blob_size", DataType::UInt64, true),
            Field::new("position", DataType::UInt64, true),
        ]);
        let nulls = NullBuffer::from(payloads.iter().map(Option::is_some).collect::<Vec<_>>());
        StructArray::try_new(
            blob_fields,
            vec![
                Arc::new(UInt8Array::from(vec![0; payloads.len()])),
                Arc::new(LargeBinaryArray::from(payloads.to_vec())),
                Arc::new(StringArray::from(vec![None::<&str>; payloads.len()])),
                Arc::new(UInt32Array::from(vec![0; payloads.len()])),
                Arc::new(UInt64Array::from(vec![0; payloads.len()])),
                Arc::new(UInt64Array::from(vec![0; payloads.len()])),
            ],
            Some(nulls),
        )
        .unwrap()
    }

    /// Writes a v2.2 file with two top-level Blob v2 columns and one nested Blob
    /// v2 column (in the prepared writer layout), plus optional legacy Blob v1
    /// and ordinary `id` columns.
    async fn write_blob_v2_raw_file(fs: &FsFixture, has_legacy_blob: bool, has_id: bool) {
        use arrow_array::ArrayRef;

        let blob_a = prepared_blob_array(&[Some(b"first".as_ref()), None, Some(b"".as_ref())]);
        let blob_b =
            prepared_blob_array(&[Some(b"second".as_ref()), Some(b"third".as_ref()), None]);
        let nested =
            prepared_blob_array(&[Some(b"nested-0".as_ref()), None, Some(b"nested-2".as_ref())]);
        let info = StructArray::try_new(
            Fields::from(vec![prepared_blob_field("payload")]),
            vec![Arc::new(nested) as ArrayRef],
            None,
        )
        .unwrap();

        let mut fields = Vec::new();
        let mut columns: Vec<ArrayRef> = Vec::new();
        if has_legacy_blob {
            fields.push(
                Field::new("legacy", DataType::LargeBinary, true).with_metadata(HashMap::from([(
                    BLOB_META_KEY.to_string(),
                    "true".to_string(),
                )])),
            );
            columns.push(Arc::new(LargeBinaryArray::from(vec![
                Some(b"legacy".as_ref()),
                Some(b"".as_ref()),
                None,
            ])));
        }
        if has_id {
            fields.push(Field::new("id", DataType::Int32, false));
            columns.push(Arc::new(Int32Array::from(vec![1, 2, 3])));
        }
        fields.push(prepared_blob_field("blob_a"));
        fields.push(prepared_blob_field("blob_b"));
        fields.push(Field::new(
            "info",
            DataType::Struct(Fields::from(vec![prepared_blob_field("payload")])),
            true,
        ));
        columns.push(Arc::new(blob_a));
        columns.push(Arc::new(blob_b));
        columns.push(Arc::new(info));
        let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns).unwrap();
        let schema = batch.schema();
        write_lance_file(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;
    }

    fn descriptor_sizes(descriptor: &StructArray) -> Vec<Option<u64>> {
        descriptor
            .column_by_name("size")
            .unwrap()
            .as_primitive::<UInt64Type>()
            .iter()
            .collect()
    }

    fn descriptor_kinds(descriptor: &StructArray) -> Vec<Option<u8>> {
        descriptor
            .column_by_name("kind")
            .unwrap()
            .as_primitive::<UInt8Type>()
            .iter()
            .collect()
    }

    fn descriptor_blob_ids(descriptor: &StructArray) -> Vec<Option<u32>> {
        descriptor
            .column_by_name("blob_id")
            .unwrap()
            .as_primitive::<UInt32Type>()
            .iter()
            .collect()
    }

    fn assert_descriptor(descriptor: &StructArray, sizes: &[Option<u64>], null_row: usize) {
        assert_eq!(descriptor_sizes(descriptor), sizes);
        assert_eq!(
            descriptor_kinds(descriptor),
            sizes.iter().map(|size| size.map(|_| 0)).collect::<Vec<_>>()
        );
        assert_eq!(
            descriptor_blob_ids(descriptor),
            sizes.iter().map(|size| size.map(|_| 0)).collect::<Vec<_>>()
        );
        assert_eq!(descriptor.null_count(), 1);
        assert!(descriptor.is_null(null_row));
    }

    #[rstest]
    #[case::blob_only(false, false)]
    #[case::with_ordinary_column(false, true)]
    #[case::with_legacy_blob(true, false)]
    #[tokio::test]
    async fn test_raw_reader_reads_blob_v2_descriptor_children(
        #[case] has_legacy_blob: bool,
        #[case] has_id: bool,
    ) {
        let fs = FsFixture::default();
        write_blob_v2_raw_file(&fs, has_legacy_blob, has_id).await;

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        // The anonymous descriptor children must stay under their Blob parents
        // instead of being promoted to top-level fields.
        let schema = reader.schema();
        let expected_top_level = 3 + usize::from(has_legacy_blob) + usize::from(has_id);
        assert_eq!(schema.fields.len(), expected_top_level, "{schema:?}");
        let mut expected_names = Vec::new();
        if has_legacy_blob {
            expected_names.push("legacy");
        }
        if has_id {
            expected_names.push("id");
        }
        expected_names.extend(["blob_a", "blob_b", "info"]);
        assert_eq!(
            schema
                .fields
                .iter()
                .map(|field| field.name.as_str())
                .collect::<Vec<_>>(),
            expected_names
        );
        if has_legacy_blob {
            let legacy = schema.field("legacy").unwrap();
            assert!(legacy.is_blob());
            assert!(!legacy.is_blob_v2());
            assert!(legacy.children.is_empty());
        }
        for name in ["blob_a", "blob_b"] {
            let blob = schema.field(name).unwrap();
            assert!(blob.is_blob_v2());
            assert!(blob.parent_id == -1);
            assert_eq!(
                blob.children.len(),
                lance_core::datatypes::BLOB_V2_DESC_LANCE_FIELD
                    .children
                    .len()
            );
        }
        let info = schema.field("info").unwrap();
        assert_eq!(info.children.len(), 1);
        let payload = &info.children[0];
        assert_eq!(payload.name, "payload");
        assert_eq!(payload.parent_id, info.id);
        assert!(payload.is_blob_v2());
        assert_eq!(
            payload.children.len(),
            lance_core::datatypes::BLOB_V2_DESC_LANCE_FIELD
                .children
                .len()
        );

        let batches = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                1024,
                16,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
        assert_eq!(batch.num_rows(), 3);
        assert_eq!(batch.num_columns(), expected_top_level);
        if has_legacy_blob {
            let legacy = batch["legacy"].as_binary::<i64>();
            assert_eq!(
                legacy.iter().collect::<Vec<_>>(),
                vec![Some(b"legacy".as_ref()), Some(b"".as_ref()), None]
            );
        }
        if has_id {
            assert_eq!(
                batch["id"]
                    .as_primitive::<Int32Type>()
                    .iter()
                    .collect::<Vec<_>>(),
                vec![Some(1), Some(2), Some(3)]
            );
        }

        let blob_a = batch["blob_a"].as_struct();
        let blob_b = batch["blob_b"].as_struct();
        let nested = batch["info"]
            .as_struct()
            .column_by_name("payload")
            .unwrap()
            .as_struct();
        assert_descriptor(blob_a, &[Some(5), None, Some(0)], 1);
        assert_descriptor(blob_b, &[Some(6), Some(5), None], 2);
        assert_descriptor(nested, &[Some(8), None, Some(8)], 1);

        // An explicit projection of a top-level Blob and the nested Blob must
        // decode the same descriptor values as the default projection.
        let projection = versions::reader_projection_from_column_names(
            ConcreteFileVersion::V2_2,
            schema,
            &["blob_b", "info.payload"],
        )
        .unwrap();
        let projected = reader
            .read_stream_projected(
                lance_io::ReadBatchParams::RangeFull,
                1024,
                16,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let projected = concat_batches(&projected[0].schema(), &projected).unwrap();
        assert_eq!(projected.num_columns(), 2);
        assert_eq!(projected["blob_b"].to_data(), batch["blob_b"].to_data());
        assert_eq!(
            projected["info"]
                .as_struct()
                .column_by_name("payload")
                .unwrap()
                .to_data(),
            batch["info"]
                .as_struct()
                .column_by_name("payload")
                .unwrap()
                .to_data()
        );
    }

    #[rstest]
    #[case::non_contiguous("blob_b", vec!["kind", "size"], [Some(6), Some(5), None])]
    #[case::nested_reordered("info.payload", vec!["size", "kind"], [Some(8), None, Some(8)])]
    #[case::size_only("blob_a", vec!["size"], [Some(5), None, Some(0)])]
    #[tokio::test]
    async fn test_raw_reader_projects_blob_descriptor_subfields(
        #[case] field: &str,
        #[case] children: Vec<&str>,
        #[case] expected_sizes: [Option<u64>; 3],
        #[values("eager", "blocking", "indexed")] read_mode: &str,
    ) {
        let fs = FsFixture::default();
        write_blob_v2_raw_file(&fs, false, true).await;
        let scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_schema = FileReader::read_schema(&scheduler).await.unwrap();
        let paths: Vec<_> = std::iter::once("id".to_owned())
            .chain(children.iter().map(|child| format!("{field}.{child}")))
            .collect();
        let projection = versions::reader_projection_from_column_names(
            ConcreteFileVersion::V2_2,
            &file_schema,
            &paths.iter().map(String::as_str).collect::<Vec<_>>(),
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::from(projection.schema.as_ref()));
        let params = lance_io::ReadBatchParams::RangeFull;
        let batches = if read_mode == "indexed" {
            let reader = ProjectedFileReader::try_open(
                scheduler,
                Some(projection),
                Arc::<DecoderPlugins>::default(),
                &test_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            let tasks = reader
                .read_tasks(params, 2, None, FilterExpression::no_filter())
                .await
                .unwrap();
            collect_read_tasks(tasks, 1).await
        } else {
            let reader = FileReader::try_open(
                scheduler,
                None,
                Arc::<DecoderPlugins>::default(),
                &test_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            if read_mode == "blocking" {
                tokio::task::spawn_blocking(move || {
                    reader
                        .read_stream_projected_blocking(
                            params,
                            2,
                            Some(projection),
                            FilterExpression::no_filter(),
                        )
                        .unwrap()
                        .collect::<ArrowResult<Vec<_>>>()
                        .unwrap()
                })
                .await
                .unwrap()
            } else {
                reader
                    .read_stream_projected(params, 2, 1, projection, FilterExpression::no_filter())
                    .await
                    .unwrap()
                    .try_collect::<Vec<_>>()
                    .await
                    .unwrap()
            }
        };
        let batch = concat_batches(&schema, &batches).unwrap();
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values().as_ref(),
            &[1, 2, 3]
        );
        let blob = batch.column_by_qualified_name(field).unwrap().as_struct();
        assert_eq!(blob.column_names(), children);
        assert_eq!(descriptor_sizes(blob), expected_sizes);
        for (row, size) in expected_sizes.iter().enumerate() {
            assert_eq!(blob.is_null(row), size.is_none());
        }
        if children.contains(&"kind") {
            assert_eq!(
                descriptor_kinds(blob),
                expected_sizes.map(|size| size.map(|_| 0))
            );
        }
    }

    #[test]
    fn test_decode_schema_rejects_missing_schema() {
        use prost::Message;

        let descriptor = crate::format::pb::FileDescriptor {
            length: 0,
            schema: None,
        };
        let error = FileReader::decode_schema(
            Bytes::from(descriptor.encode_to_vec()),
            ConcreteFileVersion::V2_1,
        )
        .expect_err("a file descriptor without a schema must fail");
        assert!(
            error.to_string().contains("missing its schema"),
            "unexpected error: {error}"
        );
    }

    /// The schema spec makes a file below version 2.3 whose schema holds a
    /// `decimal:32` or `decimal:64` field, at any depth, invalid.
    #[rstest]
    #[case::v2_0(ConcreteFileVersion::V2_0, true)]
    #[case::v2_2(ConcreteFileVersion::V2_2, true)]
    #[case::v2_3(ConcreteFileVersion::V2_3, false)]
    fn test_decode_schema_rejects_decimal32_and_decimal64_below_v2_3(
        #[case] version: ConcreteFileVersion,
        #[case] is_rejected: bool,
    ) {
        let item = Arc::new(Field::new("item", DataType::Decimal32(9, 2), true));
        let schema = Schema::try_from(&ArrowSchema::new(vec![Field::new(
            "d",
            DataType::FixedSizeList(item, 2),
            true,
        )]))
        .unwrap();
        let fields_with_meta = crate::datatypes::FieldsWithMeta::from(&schema);
        let descriptor = crate::format::pb::FileDescriptor {
            length: 0,
            schema: Some(crate::format::pb::Schema {
                fields: fields_with_meta.fields.0,
                metadata: fields_with_meta.metadata,
            }),
        };
        let result = FileReader::decode_schema(Bytes::from(descriptor.encode_to_vec()), version);
        if is_rejected {
            let error = result.unwrap_err();
            assert!(
                matches!(error, lance_core::Error::CorruptFile { .. }),
                "{version}: {error}"
            );
            assert!(
                error
                    .to_string()
                    .contains("which requires file version 2.3 or later"),
                "{version}: {error}"
            );
        } else {
            result.unwrap();
        }
    }

    /// A caller-supplied schema, taken from the manifest, skips the file's own
    /// descriptor, so the file version rule has to apply to it as well.
    #[rstest]
    #[case::v2_2(ConcreteFileVersion::V2_2, true)]
    #[case::v2_3(ConcreteFileVersion::V2_3, false)]
    #[tokio::test]
    async fn test_known_schema_rejects_decimal32_and_decimal64_below_v2_3(
        #[case] version: ConcreteFileVersion,
        #[case] is_rejected: bool,
    ) {
        // A 2.2 file cannot hold Decimal32, so that case writes Int32 values and only
        // the known schema says Decimal32.
        let values: ArrayRef = match version {
            ConcreteFileVersion::V2_3 => Arc::new(
                Decimal32Array::from(vec![1, 2, 3])
                    .with_precision_and_scale(9, 2)
                    .unwrap(),
            ),
            _ => Arc::new(Int32Array::from(vec![1, 2, 3])),
        };
        let batch = RecordBatch::try_from_iter([("d", values)]).unwrap();
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            &fs,
            version,
            FileWriterOptions::default(),
        )
        .await;
        let known_schema = Arc::new(
            Schema::try_from(&ArrowSchema::new(vec![Field::new(
                "d",
                DataType::Decimal32(9, 2),
                true,
            )]))
            .unwrap(),
        );
        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let result =
            FileReader::read_metadata_index_with_schema(&file_scheduler, known_schema, 3).await;
        if !is_rejected {
            result.unwrap();
            return;
        }
        let error = result.expect_err("a 2.2 file cannot hold a Decimal32 field");
        assert!(
            matches!(error, lance_core::Error::CorruptFile { .. }),
            "{error}"
        );
        assert!(
            error
                .to_string()
                .contains("which requires file version 2.3 or later"),
            "{error}"
        );
    }

    /// Every entry point that decodes a file's own schema passes that file's footer version
    /// to the Decimal32/Decimal64 rule: a 2.3 file relabelled 2.2 is rejected by each.
    #[rstest]
    #[case::read_all_metadata("read_all_metadata")]
    #[case::read_schema("read_schema")]
    #[case::read_metadata_index("read_metadata_index")]
    #[case::self_described_lance("self_described_lance")]
    #[tokio::test]
    async fn test_file_version_from_footer_rejects_decimal32_below_v2_3(#[case] entry: &str) {
        let values: ArrayRef = Arc::new(
            Decimal32Array::from(vec![1, 2, 3])
                .with_precision_and_scale(9, 2)
                .unwrap(),
        );
        let batch = RecordBatch::try_from_iter([("d", values)]).unwrap();
        let fs = FsFixture::default();
        write_lance_file(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            &fs,
            ConcreteFileVersion::V2_3,
            FileWriterOptions::default(),
        )
        .await;
        // The footer ends with the major and minor version (u16 each) and the magic.
        let mut bytes = fs
            .object_store
            .read_one_all(&fs.tmp_path)
            .await
            .unwrap()
            .to_vec();
        let minor = bytes.len() - 6;
        assert_eq!(u16::from_le_bytes([bytes[minor], bytes[minor + 1]]), 3);
        bytes[minor..minor + 2].copy_from_slice(&2_u16.to_le_bytes());
        fs.object_store.put(&fs.tmp_path, &bytes).await.unwrap();

        let scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let error = match entry {
            "read_all_metadata" => FileReader::read_all_metadata(&scheduler).await.err(),
            "read_schema" => FileReader::read_schema(&scheduler).await.err(),
            "read_metadata_index" => FileReader::read_metadata_index(&scheduler).await.err(),
            "self_described_lance" => {
                EncodedBatch::try_from_self_described_lance(Bytes::from(bytes.clone())).err()
            }
            other => panic!("unknown entry point {other}"),
        }
        .expect("a 2.2 footer cannot carry a Decimal32 field");
        assert!(
            matches!(error, lance_core::Error::CorruptFile { .. }),
            "{entry}: {error}"
        );
        assert!(
            error.to_string().contains("File version 2.2 has field 'd'"),
            "{entry}: {error}"
        );
    }

    /// An out-of-range or non-canonical `decimal:32` stored by another writer fails to
    /// open with a schema error rather than a panic in `Field::data_type`.
    #[rstest]
    #[case::precision_beyond_width("decimal:32:10:2")]
    #[case::signed_width("decimal:+32:9:2")]
    fn test_decode_schema_rejects_invalid_decimal32_logical_type(#[case] logical_type: &str) {
        let schema = Schema::try_from(&ArrowSchema::new(vec![Field::new(
            "d",
            DataType::Decimal32(9, 2),
            true,
        )]))
        .unwrap();
        let mut fields_with_meta = crate::datatypes::FieldsWithMeta::from(&schema);
        fields_with_meta.fields.0[0].logical_type = logical_type.to_string();
        let descriptor = crate::format::pb::FileDescriptor {
            length: 0,
            schema: Some(crate::format::pb::Schema {
                fields: fields_with_meta.fields.0,
                metadata: fields_with_meta.metadata,
            }),
        };
        let error = FileReader::decode_schema(
            Bytes::from(descriptor.encode_to_vec()),
            ConcreteFileVersion::V2_3,
        )
        .expect_err("an invalid Decimal32 logical type must fail to open");
        assert!(
            matches!(error, lance_core::Error::Schema { .. }),
            "{logical_type}: {error}"
        );
        assert!(
            error.to_string().contains("Invalid logical type"),
            "{logical_type}: {error}"
        );
    }

    /// A mini-lance file has no schema of its own, so the caller's schema gets the
    /// file version rule.
    #[tokio::test]
    async fn test_mini_lance_rejects_decimal32_and_decimal64_below_v2_3() {
        let data = arrow_array::record_batch!(("d", Int32, [1, 2, 3])).unwrap();
        let int_schema = Arc::new(Schema::try_from(data.schema().as_ref()).unwrap());
        let encoding_options = EncodingOptions {
            cache_bytes_per_column: 4096,
            max_page_bytes: 32 * 1024 * 1024,
            keep_original_array: true,
            buffer_alignment: 64,
        };
        let encoded_batch = encode_batch(
            &data,
            int_schema,
            crate::versions::v2_0::encoding_strategy().as_ref(),
            &encoding_options,
        )
        .await
        .unwrap();
        let bytes = versions::encode_mini_batch(ConcreteFileVersion::V2_0, &encoded_batch).unwrap();
        let decimal_schema = Schema::try_from(&ArrowSchema::new(vec![Field::new(
            "d",
            DataType::Decimal32(9, 2),
            true,
        )]))
        .unwrap();
        let error = EncodedBatch::try_from_mini_lance(bytes, &decimal_schema)
            .expect_err("a 2.0 file cannot hold a Decimal32 field");
        assert!(
            matches!(error, lance_core::Error::CorruptFile { .. }),
            "{error}"
        );
        assert!(
            error
                .to_string()
                .contains("which requires file version 2.3 or later"),
            "{error}"
        );
    }

    #[test]
    fn test_decode_gbo_table_rejects_impossible_buffer_count() {
        let footer = crate::reader::Footer {
            column_meta_start: 0,
            column_meta_offsets_start: 0,
            global_buff_offsets_start: 0,
            num_global_buffers: u32::MAX,
            num_columns: 0,
            major_version: 2,
            minor_version: 2,
        };
        let error = FileReader::do_decode_gbo_table(&Bytes::new(), &footer)
            .expect_err("an impossible global buffer count must fail before allocating");
        assert!(
            error
                .to_string()
                .contains("Global buffer offsets table has"),
            "unexpected error: {error}"
        );
    }

    #[derive(Clone, Copy, Debug)]
    enum MetadataReadPath {
        Full,
        Indexed,
        Schema,
    }

    #[derive(Clone, Copy, Debug)]
    enum InvalidGboDescriptor {
        Unaligned,
        PastEof,
        Overflowing,
    }

    #[rstest]
    #[case::schema_past_eof(
        MetadataReadPath::Schema,
        InvalidGboDescriptor::PastEof,
        "outside file"
    )]
    #[case::full_unaligned(MetadataReadPath::Full, InvalidGboDescriptor::Unaligned, "not aligned")]
    #[case::full_past_eof(MetadataReadPath::Full, InvalidGboDescriptor::PastEof, "outside file")]
    #[case::full_overflowing(
        MetadataReadPath::Full,
        InvalidGboDescriptor::Overflowing,
        "overflows"
    )]
    #[case::indexed_unaligned(
        MetadataReadPath::Indexed,
        InvalidGboDescriptor::Unaligned,
        "not aligned"
    )]
    #[case::indexed_past_eof(
        MetadataReadPath::Indexed,
        InvalidGboDescriptor::PastEof,
        "outside file"
    )]
    #[case::indexed_overflowing(
        MetadataReadPath::Indexed,
        InvalidGboDescriptor::Overflowing,
        "overflows"
    )]
    #[tokio::test]
    async fn test_metadata_rejects_invalid_gbo_descriptor(
        #[case] read_path: MetadataReadPath,
        #[case] invalid_descriptor: InvalidGboDescriptor,
        #[case] expected_message: &str,
    ) {
        let fs = FsFixture::default();
        write_file_with_global_buffer(&fs, Bytes::from_static(b"hello")).await;

        let mut file_bytes = fs
            .object_store
            .read_one_all(&fs.tmp_path)
            .await
            .unwrap()
            .to_vec();
        let file_len = file_bytes.len() as u64;
        let footer = FileReader::decode_footer(&Bytes::copy_from_slice(&file_bytes)).unwrap();
        let gbo_table_start = usize::try_from(footer.global_buff_offsets_start).unwrap();
        let alignment = PAGE_BUFFER_ALIGNMENT as u64;
        let (position, size) = match invalid_descriptor {
            InvalidGboDescriptor::Unaligned => (1, 0),
            InvalidGboDescriptor::PastEof => (((file_len + alignment) / alignment) * alignment, 0),
            InvalidGboDescriptor::Overflowing => (u64::MAX - (u64::MAX % alignment), alignment),
        };
        file_bytes[gbo_table_start..gbo_table_start + 8].copy_from_slice(&position.to_le_bytes());
        file_bytes[gbo_table_start + 8..gbo_table_start + 16].copy_from_slice(&size.to_le_bytes());
        fs.object_store
            .put(&fs.tmp_path, &file_bytes)
            .await
            .unwrap();

        let scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let error = match read_path {
            MetadataReadPath::Schema => FileReader::read_schema(&scheduler).await.map(|_| ()),
            MetadataReadPath::Full => FileReader::read_all_metadata(&scheduler).await.map(|_| ()),
            MetadataReadPath::Indexed => FileReader::read_metadata_index(&scheduler)
                .await
                .map(|_| ()),
        }
        .expect_err("invalid GBO descriptor must fail before metadata I/O");

        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput, got {error:?}"
        );
        assert!(
            error.to_string().contains(expected_message),
            "unexpected error: {error}"
        );
    }

    /// A global buffer that fits inside the tail region captured at open is served
    /// from memory with no additional I/O.  A buffer larger than that window cannot
    /// fit and falls back to a dedicated read.  Both must round-trip correctly.
    #[rstest]
    #[case::within_tail_window(true)]
    #[case::outside_tail_window(false)]
    #[tokio::test]
    async fn test_read_global_buffer(#[case] within_window: bool) {
        let fs = FsFixture::default();

        let block_size = fs.object_store.block_size();
        let buffer = if within_window {
            Bytes::from_static(b"hello")
        } else {
            Bytes::from(vec![7u8; 2 * block_size])
        };
        let expected_read_iops = if within_window { 0 } else { 1 };

        write_file_with_global_buffer(&fs, buffer.clone()).await;

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        // The user buffer should be retained only when it fits the tail window, and
        // the schema (buffer 0) is never retained.
        let retained = &file_reader.metadata().retained_global_buffers;
        assert!(!retained.contains_key(&0), "schema must not be retained");
        assert_eq!(retained.contains_key(&1), within_window);

        // Reset the IO counters so we only measure the read_global_buffer call.
        fs.object_store.io_stats_incremental();

        let buf = file_reader.read_global_buffer(1).await.unwrap();
        assert_eq!(buf, buffer);

        let stats = fs.object_store.io_stats_incremental();
        assert_eq!(stats.read_iops, expected_read_iops);
    }

    #[tokio::test]
    async fn test_clear_retained_global_buffers_releases_tail_copy_and_falls_back() {
        use lance_core::deepsize::DeepSizeOf;
        let fs = FsFixture::default();
        let block_size = fs.object_store.block_size();
        // Keep total file size > block_size so ObjectStore does not wrap it in
        // SmallReader (which caches the full file), while setting a larger tail
        // read window so global buffer 1 is still retained at open time.
        let buffer = Bytes::from(vec![42u8; block_size + 256]);
        write_file_with_global_buffer(&fs, buffer.clone()).await;

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap()
            .with_metadata_read_size(4 * block_size)
            .unwrap();
        let mut file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        assert!(
            file_reader
                .metadata()
                .retained_global_buffers
                .contains_key(&1)
        );
        let size_before = file_reader.metadata().deep_size_of();
        fs.object_store.io_stats_incremental();
        assert_eq!(file_reader.read_global_buffer(1).await.unwrap(), buffer);
        assert_eq!(fs.object_store.io_stats_incremental().read_iops, 0);

        file_reader.clear_retained_global_buffers();
        assert!(file_reader.metadata().retained_global_buffers.is_empty());
        assert!(file_reader.metadata().deep_size_of() < size_before);

        assert_eq!(file_reader.read_global_buffer(1).await.unwrap(), buffer);
        assert_eq!(fs.object_store.io_stats_incremental().read_iops, 1);
    }

    /// A file whose only global buffer is the schema (i.e. a plain data file, the
    /// common case) must retain nothing — there is no user buffer to serve.
    #[tokio::test]
    async fn test_read_global_buffer_no_user_buffers() {
        let fs = FsFixture::default();
        create_some_file(&fs, ConcreteFileVersion::V2_1).await;

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let metadata = file_reader.metadata();
        assert_eq!(metadata.file_buffers.len(), 1, "expected only the schema");
        assert!(
            metadata.retained_global_buffers.is_empty(),
            "a file with no user global buffers must retain nothing"
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_deep_size_of_includes_column_metadata(
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        // Regression test: CachedFileMetadata::deep_size_of must account for
        // column_metadatas and column_infos, otherwise the moka cache weigher
        // dramatically underestimates entry sizes and never evicts, causing
        // unbounded memory growth on random-access workloads.
        use lance_core::deepsize::DeepSizeOf;

        let fs = FsFixture::default();
        let _written = create_some_file(&fs, version).await;
        let cache = test_cache();
        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &cache,
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let metadata = file_reader.metadata();
        let deep_size = metadata.deep_size_of();

        // The file has multiple columns (score, location, categories, binary,
        // maybe large_bin). The deep_size_of must be substantially more than
        // just the schema — it should include column_metadatas + column_infos.
        // A naive implementation that ignores these fields reports < 1 KB;
        // a correct one should report at least several KB for this test file.
        assert!(
            deep_size > 1024,
            "deep_size_of ({deep_size}) is suspiciously small — \
             column_metadatas and column_infos may not be accounted for"
        );

        // Verify column_metadatas is non-empty (sanity check).
        assert!(
            !metadata.column_metadatas.is_empty(),
            "Expected non-empty column_metadatas"
        );

        // Verify the size scales with the number of columns: a file with more
        // columns should have a larger deep_size_of.
        let num_columns = metadata.column_metadatas.len();
        assert!(
            deep_size > num_columns * 50,
            "deep_size_of ({deep_size}) should scale with column count ({num_columns})"
        );
    }

    #[tokio::test]
    async fn test_read_global_buffer_out_of_range() {
        let fs = FsFixture::default();

        write_file_with_global_buffer(&fs, Bytes::from_static(b"hello")).await;

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        // The file has two global buffers (schema at 0, "hello" at 1); index 2 is
        // out of range and must surface a descriptive error rather than panicking.
        let err = file_reader.read_global_buffer(2).await.unwrap_err();
        assert!(
            matches!(err, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput, got: {err:?}"
        );
        let msg = err.to_string();
        assert!(msg.contains('2'), "error should mention the index: {msg}");
    }

    // Exercises the projection length-validation walk in isolation, feeding
    // synthetic per-column lengths so we can reach cases no current writer can
    // actually produce -- in particular a struct whose children diverge in
    // length, which the decoders would otherwise panic on or misread.
    #[rstest]
    fn test_validate_struct_child_lengths(#[values(false, true)] is_structural: bool) {
        let run = |dt: DataType, indices: &[u32], lengths: Vec<u64>| -> lance_core::Result<u64> {
            let arrow = ArrowSchema::new(vec![Field::new("s", dt, true)]);
            let schema = Schema::try_from(&arrow).unwrap();
            if is_structural {
                versions::v2_1::test_projection_length(&schema, indices, &lengths)
            } else {
                versions::v2_0::test_projection_length(&schema, indices, &lengths)
            }
        };

        let struct_ty = || {
            DataType::Struct(Fields::from(vec![
                Field::new("a", DataType::Int32, true),
                Field::new("b", DataType::Int32, true),
            ]))
        };

        // In 2.1 a struct contributes no column of its own (just its two leaves);
        // in 2.0 it also has its own column first.
        let (indices, equal, unequal): (&[u32], Vec<u64>, Vec<u64>) = if is_structural {
            (&[0, 1], vec![5, 5], vec![5, 3])
        } else {
            (&[0, 1, 2], vec![5, 5, 5], vec![5, 5, 3])
        };

        assert_eq!(run(struct_ty(), indices, equal).unwrap(), 5);

        let err = run(struct_ty(), indices, unequal).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("differing lengths") && msg.contains('b'),
            "expected a child-length error naming 'b', got: {msg}"
        );
    }

    #[test]
    fn test_validate_fixed_size_list_struct_row_scale() {
        let fixed_size_list = DataType::FixedSizeList(
            Arc::new(Field::new(
                "item",
                DataType::Struct(Fields::from(vec![Field::new("x", DataType::Int32, true)])),
                true,
            )),
            2,
        );
        let arrow = ArrowSchema::new(vec![Field::new("points", fixed_size_list, true)]);
        let schema = Schema::try_from(&arrow).unwrap();

        assert_eq!(
            versions::v2_1::test_projection_length(&schema, &[0], &[4]).unwrap(),
            2
        );

        let err = versions::v2_1::test_projection_length(&schema, &[0], &[3]).unwrap_err();
        assert!(matches!(err, lance_core::Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains("dense page row count 3 is not divisible by fixed-size-list row scale 2"),
            "expected an invalid row-scale error, got: {err}"
        );
    }

    #[test]
    fn test_validate_v2_0_unloaded_blob_projection_is_opaque() {
        let metadata = HashMap::from([(BLOB_META_KEY.to_string(), "true".to_string())]);
        let arrow = ArrowSchema::new(vec![
            Field::new("blob", DataType::LargeBinary, true).with_metadata(metadata),
        ]);
        let mut schema = Schema::try_from(&arrow).unwrap();
        schema.fields[0].unload();
        let projection = ReaderProjection {
            schema: Arc::new(schema),
            column_indices: vec![0],
        };
        let rows = versions::v2_0::test_projection_length(
            &projection.schema,
            &projection.column_indices,
            &[3],
        )
        .unwrap();

        assert_eq!(rows, 3);
    }

    #[test]
    fn test_validate_length_list_and_empty_struct() {
        let validate = |dt: DataType,
                        is_structural: bool,
                        indices: &[u32],
                        lengths: Vec<u64>|
         -> lance_core::Result<u64> {
            let arrow = ArrowSchema::new(vec![Field::new("f", dt, true)]);
            let schema = Schema::try_from(&arrow).unwrap();
            if is_structural {
                versions::v2_1::test_projection_length(&schema, indices, &lengths)
            } else {
                versions::v2_0::test_projection_length(&schema, indices, &lengths)
            }
        };

        // A list's items have a different cardinality than its rows; that gap
        // must not be flagged as a mismatch. In 2.0 the list is an offsets column
        // (rows) plus an items column (item count); in 2.1 it is a single column
        // whose page rows are the top-level row count.
        let list_ty = DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
        assert_eq!(
            validate(list_ty.clone(), false, &[0, 1], vec![5, 17]).unwrap(),
            5
        );
        assert_eq!(validate(list_ty, true, &[0], vec![5]).unwrap(), 5);

        // A list of structs: the struct's children sit below the list boundary, so
        // their (item-count) lengths must NOT be compared against the list's row
        // count. In 2.0 each field has a column [list, struct, a, b] = [6, 6, 29,
        // 29]; the list resolves to its own row count (6) and the struct's longer
        // children are not flagged. (Regression: this previously errored because
        // the nested struct's children were checked against the struct's count.)
        let list_of_struct = DataType::List(Arc::new(Field::new(
            "item",
            DataType::Struct(Fields::from(vec![
                Field::new("a", DataType::Int32, true),
                Field::new("b", DataType::Int32, true),
            ])),
            true,
        )));
        assert_eq!(
            validate(
                list_of_struct.clone(),
                false,
                &[0, 1, 2, 3],
                vec![6, 6, 29, 29]
            )
            .unwrap(),
            6
        );
        // In 2.1 only the two leaves carry columns; still no false mismatch.
        assert_eq!(
            validate(list_of_struct, true, &[0, 1], vec![29, 29]).unwrap(),
            29
        );

        // An empty struct contributes a single column and validates to its length.
        let empty_struct = DataType::Struct(Fields::empty());
        assert_eq!(
            validate(empty_struct.clone(), false, &[0], vec![9]).unwrap(),
            9
        );
        assert_eq!(validate(empty_struct, true, &[0], vec![9]).unwrap(), 9);
    }

    #[rstest]
    #[case::v2_2(ConcreteFileVersion::V2_2)]
    #[case::v2_3(ConcreteFileVersion::V2_3)]
    #[tokio::test]
    async fn test_reusable_scheduler_rich_types_and_rotating_projections(
        #[case] version: ConcreteFileVersion,
    ) {
        use arrow_array::{
            BooleanArray, FixedSizeListArray, Float32Array, Float64Array, Int32Array, Int64Array,
            ListArray, StringArray, StructArray, UInt32Array,
        };
        use arrow_buffer::OffsetBuffer;
        use arrow_select::take::take_record_batch;
        use lance_core::cache::LanceCache;
        use lance_io::scheduler::IoStats;

        let num_rows = 256usize;
        let ids = Arc::new(Int64Array::from_iter_values(0..num_rows as i64));
        let rle_vals = Arc::new(Int32Array::from_iter((0..num_rows).map(|i| {
            if i % 11 == 0 {
                None
            } else {
                Some((i / 8) as i32)
            }
        })));
        let floats = Arc::new(Float64Array::from_iter((0..num_rows).map(|i| {
            if i % 7 == 0 {
                None
            } else {
                Some(i as f64 * 0.25)
            }
        })));
        let strings = Arc::new(StringArray::from_iter((0..num_rows).map(|i| {
            if i % 13 == 0 {
                None
            } else {
                Some(format!("val-{i:04}"))
            }
        })));
        let all_null = Arc::new(Int32Array::from(vec![None; num_rows]));
        let fsl_values = Arc::new(Float32Array::from_iter_values(
            (0..num_rows * 4).map(|i| i as f32 * 0.5),
        ));
        let fsl_item = Arc::new(Field::new("item", DataType::Float32, true));
        let fsl =
            Arc::new(FixedSizeListArray::try_new(fsl_item.clone(), 4, fsl_values, None).unwrap());
        let struct_fields = Fields::from(vec![
            Field::new("flag", DataType::Boolean, true),
            Field::new("tag", DataType::Utf8, true),
        ]);
        let nested_struct = Arc::new(
            StructArray::try_new(
                struct_fields.clone(),
                vec![
                    Arc::new(BooleanArray::from_iter(
                        (0..num_rows).map(|i| (i % 5 != 0).then_some(i % 2 == 0)),
                    )),
                    Arc::new(StringArray::from_iter(
                        (0..num_rows).map(|i| (i % 9 != 0).then_some(format!("t{i}"))),
                    )),
                ],
                None,
            )
            .unwrap(),
        );
        let mut list_offsets = Vec::with_capacity(num_rows + 1);
        let mut list_items = Vec::new();
        list_offsets.push(0i32);
        for i in 0..num_rows {
            for j in 0..(i % 4) {
                list_items.push((i * 10 + j) as i32);
            }
            list_offsets.push(list_items.len() as i32);
        }
        let list_item = Arc::new(Field::new("item", DataType::Int32, true));
        let nested_list = Arc::new(
            ListArray::try_new(
                list_item.clone(),
                OffsetBuffer::new(list_offsets.into()),
                Arc::new(Int32Array::from(list_items)),
                None,
            )
            .unwrap(),
        );

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("rle", DataType::Int32, true),
            Field::new("flt", DataType::Float64, true),
            Field::new("str", DataType::Utf8, true),
            Field::new("empty", DataType::Int32, true),
            Field::new("vec", DataType::FixedSizeList(fsl_item, 4), false),
            Field::new("meta", DataType::Struct(struct_fields), false),
            Field::new("nums", DataType::List(list_item), false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                ids,
                rle_vals,
                floats,
                strings,
                all_null,
                fsl,
                nested_struct,
                nested_list,
            ],
        )
        .unwrap();

        let fs = FsFixture::default();
        let writer = fs.object_store.create(&fs.tmp_path).await.unwrap();
        let mut writer = versions::create_writer(
            version,
            writer,
            Schema::try_from(schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader_cache = LanceCache::with_capacity(4 * 1024 * 1024);
        let reader = FileReader::try_open(
            file_scheduler.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            &reader_cache,
            FileReaderOptions {
                decoder_config: DecoderConfig {
                    inline_scheduling: Some(true),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();

        let take_rows =
            |rows: &[u32]| take_record_batch(&batch, &UInt32Array::from(rows.to_vec())).unwrap();

        // First async 1-row take initializes page schedulers.
        let first_stats = IoStats::new();
        let first_batches: Vec<RecordBatch> = reader
            .with_io_stats(first_stats.recorder())
            .read_stream(
                ReadBatchParams::Indices(UInt32Array::from(vec![17])),
                1024,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            concat_batches(&schema, &first_batches).unwrap(),
            take_rows(&[17])
        );

        // Second async 1-row take reuses initialized page schedulers (strictly fewer bytes).
        let second_stats = IoStats::new();
        let mut second_stream = reader
            .with_io_stats(second_stats.recorder())
            .read_stream(
                ReadBatchParams::Indices(UInt32Array::from(vec![201])),
                1024,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let second_batch = second_stream.next().await.unwrap().unwrap();
        assert_eq!(
            concat_batches(&schema, &[second_batch]).unwrap(),
            take_rows(&[201])
        );
        assert!(second_stream.next().await.is_none());
        assert!(
            second_stream.next().await.is_none(),
            "polling the direct stream again after EOF must return None"
        );
        assert!(
            second_stats.snapshot().bytes_read < first_stats.snapshot().bytes_read,
            "reused page schedulers should avoid re-reading page metadata ({} vs {})",
            second_stats.snapshot().bytes_read,
            first_stats.snapshot().bytes_read
        );

        // Blocking take + multi-row take must execute cleanly on a non-runtime
        // blocking thread and match exact rows across all rich types.
        let blocking_reader = reader.clone();
        let blocking_batches: Vec<RecordBatch> = tokio::task::spawn_blocking(move || {
            blocking_reader
                .read_stream_projected_blocking(
                    ReadBatchParams::Indices(UInt32Array::from(vec![0, 11, 13, 128, 255])),
                    1024,
                    None,
                    FilterExpression::no_filter(),
                )
                .unwrap()
                .collect::<std::result::Result<Vec<_>, _>>()
                .unwrap()
        })
        .await
        .unwrap();
        assert_eq!(
            concat_batches(&schema, &blocking_batches).unwrap(),
            take_rows(&[0, 11, 13, 128, 255])
        );

        // Rotating projections share the same PageSchedulerPool and return exact columns.
        // Also verify that reopening the same file with the same `LanceCache` reuses
        // file-scoped page metadata (`PageDataCacheKey`) without re-reading it from disk.
        let cold_reader = FileReader::try_open(
            file_scheduler.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::with_capacity(4 * 1024 * 1024),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let reopened_reader = FileReader::try_open(
            file_scheduler.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            &reader_cache,
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let overlapping_cols = &["id", "str", "meta"][..];
        let proj_overlap = versions::reader_projection_from_column_names(
            reader.version(),
            reader.schema(),
            overlapping_cols,
        )
        .unwrap();
        let cold_proj_stats = IoStats::new();
        let _cold_projected: Vec<RecordBatch> = cold_reader
            .with_io_stats(cold_proj_stats.recorder())
            .read_stream_projected(
                ReadBatchParams::Indices(UInt32Array::from(vec![42, 99])),
                1024,
                1,
                proj_overlap.clone(),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let warm_proj_stats = IoStats::new();
        let warm_projection_stream = reader
            .with_io_stats(warm_proj_stats.recorder())
            .read_stream_projected(
                ReadBatchParams::Indices(UInt32Array::from(vec![42, 99])),
                1024,
                1,
                proj_overlap.clone(),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();

        // Reopening can replace the retention slots while the first stream still
        // owns its read state. Both streams must return their projected rows.
        let entries_before_reopen = reader_cache.stats().await.num_entries;
        let hits_before_reopen = reader_cache.diagnostics().activity.hits;
        let reopened_proj_stats = IoStats::new();
        let reopened_projected: Vec<RecordBatch> = reopened_reader
            .with_io_stats(reopened_proj_stats.recorder())
            .read_stream_projected(
                ReadBatchParams::Indices(UInt32Array::from(vec![42, 99])),
                1024,
                1,
                proj_overlap,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert!(
            reopened_proj_stats.snapshot().bytes_read < cold_proj_stats.snapshot().bytes_read,
            "reopened reader sharing file-scoped LanceCache should reuse cached page metadata ({} vs {})",
            reopened_proj_stats.snapshot().bytes_read,
            cold_proj_stats.snapshot().bytes_read
        );

        assert!(reader_cache.diagnostics().activity.hits > hits_before_reopen);
        assert_eq!(
            reader_cache.stats().await.num_entries,
            entries_before_reopen,
            "reopening a file should reuse its page retention slots"
        );

        let warm_projected: Vec<RecordBatch> = warm_projection_stream.try_collect().await.unwrap();
        let overlap_col_indices: Vec<usize> = overlapping_cols
            .iter()
            .map(|name| schema.index_of(name).unwrap())
            .collect();
        let expected_overlap = take_rows(&[42, 99]).project(&overlap_col_indices).unwrap();
        for batches in [&warm_projected, &reopened_projected] {
            assert_eq!(
                concat_batches(&expected_overlap.schema(), batches).unwrap(),
                expected_overlap
            );
        }
        assert!(
            warm_proj_stats.snapshot().bytes_read < cold_proj_stats.snapshot().bytes_read,
            "overlapping projection should reuse pooled page schedulers across projections ({} vs {})",
            warm_proj_stats.snapshot().bytes_read,
            cold_proj_stats.snapshot().bytes_read
        );

        let second_cols = &["rle", "vec", "nums"][..];
        let second_proj = versions::reader_projection_from_column_names(
            reader.version(),
            reader.schema(),
            second_cols,
        )
        .unwrap();
        let second_projected: Vec<RecordBatch> = reader
            .read_stream_projected(
                ReadBatchParams::Indices(UInt32Array::from(vec![42, 99])),
                1024,
                1,
                second_proj,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let second_col_indices: Vec<usize> = second_cols
            .iter()
            .map(|name| schema.index_of(name).unwrap())
            .collect();
        let expected_second = take_rows(&[42, 99]).project(&second_col_indices).unwrap();
        assert_eq!(
            concat_batches(&expected_second.schema(), &second_projected).unwrap(),
            expected_second
        );
    }

    #[tokio::test]
    async fn test_projection_cache_distinguishes_schema_metadata() {
        use arrow_array::{Int64Array, UInt32Array};
        use lance_core::cache::LanceCache;

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![10, 20, 30])),
                Arc::new(Int64Array::from(vec![100, 200, 300])),
            ],
        )
        .unwrap();

        let fs = FsFixture::default();
        let writer = fs.object_store.create(&fs.tmp_path).await.unwrap();
        let mut writer = versions::create_writer(
            ConcreteFileVersion::V2_2,
            writer,
            Schema::try_from(schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::with_capacity(1024 * 1024),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let base_proj = versions::reader_projection_from_column_names(
            reader.version(),
            reader.schema(),
            &["a"],
        )
        .unwrap();

        let mut schema_v1 = base_proj.schema.as_ref().clone();
        schema_v1
            .metadata
            .insert("projection_tag".to_string(), "v1".to_string());
        let proj_v1 = ReaderProjection {
            schema: Arc::new(schema_v1),
            column_indices: base_proj.column_indices.clone(),
        };

        let mut schema_v2 = base_proj.schema.as_ref().clone();
        schema_v2
            .metadata
            .insert("projection_tag".to_string(), "v2".to_string());
        let proj_v2 = ReaderProjection {
            schema: Arc::new(schema_v2),
            column_indices: base_proj.column_indices,
        };

        let stream1 = reader
            .read_stream_projected(
                ReadBatchParams::Indices(UInt32Array::from(vec![0])),
                16,
                1,
                proj_v1.clone(),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        assert_eq!(
            stream1
                .schema()
                .metadata()
                .get("projection_tag")
                .map(String::as_str),
            Some("v1")
        );
        let batches1: Vec<RecordBatch> = stream1.try_collect().await.unwrap();
        assert_eq!(batches1[0].num_rows(), 1);

        let stream2 = reader
            .read_stream_projected(
                ReadBatchParams::Indices(UInt32Array::from(vec![1])),
                16,
                1,
                proj_v2.clone(),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        assert_eq!(
            stream2
                .schema()
                .metadata()
                .get("projection_tag")
                .map(String::as_str),
            Some("v2")
        );
        let batches2: Vec<RecordBatch> = stream2.try_collect().await.unwrap();
        assert_eq!(batches2[0].num_rows(), 1);

        // Blocking path must also preserve top-level schema metadata per projection.
        let blocking_reader = reader.clone();
        let (blocking_tag_1, blocking_tag_2) = tokio::task::spawn_blocking(move || {
            let r1 = blocking_reader
                .read_stream_projected_blocking(
                    ReadBatchParams::Indices(UInt32Array::from(vec![0])),
                    16,
                    Some(proj_v1),
                    FilterExpression::no_filter(),
                )
                .unwrap();
            let t1 = r1.schema().metadata().get("projection_tag").cloned();
            let r2 = blocking_reader
                .read_stream_projected_blocking(
                    ReadBatchParams::Indices(UInt32Array::from(vec![1])),
                    16,
                    Some(proj_v2),
                    FilterExpression::no_filter(),
                )
                .unwrap();
            let t2 = r2.schema().metadata().get("projection_tag").cloned();
            (t1, t2)
        })
        .await
        .unwrap();
        assert_eq!(blocking_tag_1.as_deref(), Some("v1"));
        assert_eq!(blocking_tag_2.as_deref(), Some("v2"));
    }
}
