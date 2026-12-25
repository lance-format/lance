// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt::Debug,
    io::Cursor,
    ops::Range,
    pin::Pin,
    sync::{
        Arc, OnceLock, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};

use arrow_array::{RecordBatch, RecordBatchReader};
use arrow_schema::{DataType, Schema as ArrowSchema};
use byteorder::{ByteOrder, LittleEndian, ReadBytesExt};
use bytes::{Bytes, BytesMut};
use futures::{Stream, StreamExt, stream::BoxStream};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_derive::async_trait;
pub use lance_encoding::decoder::FilterExpression;
use lance_encoding::{
    EncodingsIo,
    decoder::{
        ColumnInfo, DecoderConfig, DecoderPlugins, ListReadMode, PageEncoding, PageInfo,
        ReadBatchTask, RequestedRows, ReusableStructuralScheduler, SchedulerDecoderConfig,
        StructuralPageSchedulerPool, byte_view_schema, schedule_and_decode_blocking,
    },
    encoder::EncodedBatch,
};
use lance_io::storage::Path;
use log::debug;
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
mod cursor_text;
mod decode_dispatch;
mod error_context;
mod index_decode_budget;
mod metadata_budget;
mod observed_tail;
mod read_estimate;
pub(crate) mod single_get;
pub(crate) mod structural;
mod unit_pages;

#[cfg(test)]
mod blocking_list_tests;

pub(crate) use error_context::{file_context, with_file_context};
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
            .structural_column_decoder()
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
        .map_err(|error| with_file_context(path, error))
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
    ///
    /// On a whole-page backend (`file+direct://` or a backend configured with
    /// `with_whole_page_reads(true)`), the effective read chunk size is
    /// `read_chunk_size.max(max_iop_size)`. Raising smaller values to the
    /// backend's `max_iop_size` avoids splitting adjacent chunks that the
    /// scheduler immediately re-coalesces into one physical read and then
    /// reassembles with an extra `concat_chunks` memory copy. The per-request
    /// physical I/O size remains capped by the backend's `max_iop_size`;
    /// values larger than `max_iop_size` are honored as the logical chunk
    /// size. On other backends the explicit value is used as-is.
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

    fn structural_column_decoder(&self) -> Option<structural::DecodeColumn> {
        None
    }

    /// How this version maps a field to physical columns: whether the field has
    /// its own column, and whether its children have columns.
    fn field_column_shape(&self) -> fn(&Field) -> (bool, bool) {
        structural::field_column_shape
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

#[derive(Debug)]
pub(crate) struct AdmittedFlatReadScope {
    pub(crate) projection: ReaderProjection,
    pub(crate) disjoint_ranges: Box<[Range<u64>]>,
    pub(crate) max_selected_rows: u64,
    pub(crate) max_range_count: usize,
    pub(crate) consumed: AtomicBool,
}

#[derive(Debug, Clone)]
pub(crate) struct DecodeEngine {
    path: Arc<Path>,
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
    /// Optional explicit V2.0 codec memory pool cap (independent of `options.batch_size_bytes`).
    v20_codec_pool_budget: Option<u64>,
    /// Single-read projection and row-range contract for `FileReader::admit_flat_index_ranges`.
    pub(crate) admitted_flat_scope: Option<Arc<AdmittedFlatReadScope>>,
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
    unit_pages: Option<Arc<unit_pages::UnitPages>>,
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
        metadata_reservation: Option<Arc<dyn Send + Sync>>,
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

    /// Reserve a caller-sized decode budget from this structural reader's payload pool.
    /// Returns `None` if the I/O handle cannot preserve pre-admission.
    #[doc(hidden)]
    pub fn with_decode_budget(&self, bytes: u64) -> Result<Option<Self>> {
        if matches!(
            self.version(),
            ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0
        ) || self.core.admitted_flat_scope.is_some()
        {
            return Ok(None);
        }
        let Some(scheduler) = self.core.scheduler.with_decode_budget(bytes)? else {
            return Ok(None);
        };
        let mut reader = self.with_scheduler(scheduler);
        // Plans and page schedulers built while decoding can retain allocations.
        // Keep them on the reader that owns the decode reservation.
        reader.core.base_plan = Arc::default();
        reader.core.projection_plans = Arc::default();
        reader.core.page_pool = Arc::new(StructuralPageSchedulerPool::new_with_file_scoped_cache(
            reader.core.cache.clone(),
        ));
        Ok(Some(reader))
    }

    /// Reserve caller-sized workspace from the file's payload pool.
    #[doc(hidden)]
    pub fn reserve_payload_workspace(&self, bytes: u64) -> Result<Option<Arc<dyn Send + Sync>>> {
        self.core.scheduler.reserve_payload_workspace(bytes)
    }

    /// Reserve scratch and retained output overhead before assembling a fresh
    /// Arrow batch for a flat admitted read. The caller keeps all source batches
    /// live while the copy runs. The read-wide lease covers row-proportional
    /// copies and indices.
    #[doc(hidden)]
    pub fn assemble_decode_batch(
        &self,
        inputs: usize,
        assemble: impl FnOnce() -> Result<RecordBatch>,
    ) -> Result<RecordBatch> {
        let reservation = self.core.scheduler.reserve_decode_batch(inputs)?;
        reservation.finish(assemble()?)
    }

    /// Attach the read's pre-admitted decode reservation to an assembled batch.
    #[doc(hidden)]
    pub fn retain_decode_reservation(&self, batch: RecordBatch) -> Result<RecordBatch> {
        lance_encoding::decoder::retain_batch_reservation(
            batch,
            self.core.scheduler.decode_reservation(),
        )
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

    /// Returns a clone of this reader with another
    /// [`FileReaderOptions::batch_size_bytes`]. All cached metadata is shared
    /// with `self`.
    pub fn with_batch_size_bytes(&self, bytes: u64) -> Self {
        let mut reader = self.clone();
        reader.core.options.batch_size_bytes = Some(bytes);
        reader
    }

    /// The decoded byte target of a batch, see [`FileReaderOptions::batch_size_bytes`].
    pub fn batch_size_bytes(&self) -> Option<u64> {
        self.core.options.batch_size_bytes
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
    pub(crate) fn read_all_column_metadata(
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
        for (col_idx, entry) in cmo_table.as_chunks::<16>().0.iter().enumerate() {
            let position = LittleEndian::read_u64(&entry[..8]);
            let length = LittleEndian::read_u64(&entry[8..]);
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

    fn index_metadata_workspace(columns: &Bytes, footer: &Footer) -> Result<u64> {
        let offset_bytes = footer.num_columns as usize * 16;
        let offset_start = columns.len().checked_sub(offset_bytes).ok_or_else(|| {
            Error::corrupt_file_named("column metadata", "missing column offset table")
        })?;
        let offsets = Self::decode_cmo_table(columns.slice(offset_start..), footer)?;
        offsets.iter().try_fold(0u64, |bytes, &(start, len)| {
            // decode_cmo_table has checked that each range fits the metadata region.
            let start = (start - footer.column_meta_start) as usize;
            let column = columns.get(start..start + len as usize).ok_or_else(|| {
                Error::corrupt_file_named("column metadata", "column exceeds the metadata section")
            })?;
            bytes
                .checked_add(metadata_budget::index_column_workspace(column)?)
                .ok_or_else(|| {
                    Error::backpressure("index column metadata allocation bound overflow")
                })
        })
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
        let gbo_bytes = if scheduler.has_payload_read_budget() {
            let cmo_size = u64::from(footer.num_columns) * 16;
            let gbo_size = u64::from(footer.num_global_buffers) * 16;
            let footer_start = file_len - FOOTER_LEN as u64;
            if footer.column_meta_offsets_start.checked_add(cmo_size)
                != Some(footer.global_buff_offsets_start)
                || footer.global_buff_offsets_start.checked_add(gbo_size) != Some(footer_start)
            {
                return Err(Error::corrupt_file_named(
                    "footer",
                    "offset table sizes disagree with the footer counts",
                ));
            }
            Self::read_range_from_tail_or_scheduler(
                tail_bytes,
                file_len - tail_bytes.len() as u64,
                scheduler,
                footer.global_buff_offsets_start..footer_start,
            )
            .await?
        } else {
            let footer_start = file_len - FOOTER_LEN as u64;
            let expected_bytes = u64::from(footer.num_global_buffers)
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
            let gbo_end = footer
                .global_buff_offsets_start
                .checked_add(expected_bytes)
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "footer",
                        format!(
                            "Global buffer offset table end overflows: {} + {}",
                            footer.global_buff_offsets_start, expected_bytes
                        ),
                    )
                })?;
            if gbo_end > footer_start {
                return Err(Error::corrupt_file_named(
                    "footer",
                    format!(
                        "Global buffer offset table {}..{} extends beyond footer start {}",
                        footer.global_buff_offsets_start, gbo_end, footer_start
                    ),
                ));
            }
            Self::read_range_from_tail_or_scheduler(
                tail_bytes,
                file_len - tail_bytes.len() as u64,
                scheduler,
                footer.global_buff_offsets_start..gbo_end,
            )
            .await?
        };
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
        if scheduler.has_payload_read_budget() && version != ConcreteFileVersion::V2_2 {
            return Err(Error::backpressure(
                "admitted index metadata requires the Lance v2.2 layout",
            ));
        }

        // Decoding the GBO retains a Vec. The CMO parser converts an exact
        // Vec to an Arc slice, which can coexist with that Vec during the copy.
        let table_bytes = u64::from(footer.num_global_buffers)
            * std::mem::size_of::<BufferDescriptor>() as u64
            + u64::from(footer.num_columns) * 2 * std::mem::size_of::<(u64, u64)>() as u64;
        let table_reservation = scheduler.reserve_payload_workspace(table_bytes)?;
        let gbo_table =
            Self::decode_gbo_table(&tail_bytes, file_len, scheduler, &footer, version).await?;
        if gbo_table.is_empty() {
            return Err(Error::internal(
                "File did not contain any global buffers, schema expected".to_string(),
            ));
        }
        let schema_start = gbo_table[0].position;
        let num_footer_bytes = file_len.checked_sub(schema_start).ok_or_else(|| {
            Error::invalid_input_source(
                format!(
                    "Schema position {} is outside file of size {}",
                    schema_start, file_len
                )
                .into(),
            )
        })?;
        let (num_rows, schema, column_metadata_bytes, schema_reservation) = if scheduler
            .has_payload_read_budget()
        {
            let schema_range = gbo_table[0].checked_range(0, file_len)?;
            if schema_range.end > footer.column_meta_start {
                return Err(Error::corrupt_file_named(
                    "footer",
                    "schema buffer overlaps the column metadata",
                ));
            }
            let schema_bytes = Self::read_range_from_tail_or_scheduler(
                &tail_bytes,
                tail_offset,
                scheduler,
                schema_range,
            )
            .await?;
            let schema_reservation = scheduler.reserve_payload_workspace(
                metadata_budget::index_schema_workspace(&schema_bytes)?,
            )?;
            let (num_rows, schema) = Self::decode_schema(schema_bytes, version)?;
            let columns = Self::read_range_from_tail_or_scheduler(
                &tail_bytes,
                tail_offset,
                scheduler,
                footer.column_meta_start..footer.global_buff_offsets_start,
            )
            .await?;
            (num_rows, schema, columns, schema_reservation)
        } else {
            const MAX_OPTIMISTIC_METADATA_TAIL_BYTES: u64 = 1024 * 1024;
            let schema_range = gbo_table[0].checked_range(0, file_len)?;
            if footer.column_meta_start < schema_start {
                return Err(Error::corrupt_file_named(
                    "footer",
                    format!(
                        "Column metadata start {} precedes the schema at {}",
                        footer.column_meta_start, schema_start
                    ),
                ));
            }
            if footer.column_meta_start > footer.global_buff_offsets_start {
                return Err(Error::corrupt_file_named(
                    "footer",
                    format!(
                        "Column metadata start {} exceeds global buffer offset table start {}",
                        footer.column_meta_start, footer.global_buff_offsets_start
                    ),
                ));
            }
            let can_optimistically_read_tail = schema_range.end == footer.column_meta_start
                && (num_footer_bytes <= tail_bytes.len() as u64
                    || num_footer_bytes <= MAX_OPTIMISTIC_METADATA_TAIL_BYTES);
            if can_optimistically_read_tail {
                let all_metadata_bytes =
                    Self::optimistic_tail_read(&tail_bytes, schema_start, scheduler, file_len)
                        .await?;
                let schema_size = usize::try_from(gbo_table[0].size).map_err(|_| {
                    Error::corrupt_file_named(
                        "footer",
                        format!("Schema buffer size {} is too large", gbo_table[0].size),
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

                let column_metadata_start =
                    usize::try_from(footer.column_meta_start - schema_start).map_err(|_| {
                        Error::corrupt_file_named("footer", "Column metadata start is too large")
                    })?;
                let column_metadata_end =
                    usize::try_from(footer.global_buff_offsets_start - schema_start).map_err(
                        |_| Error::corrupt_file_named("footer", "Column metadata end is too large"),
                    )?;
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
                (
                    num_rows,
                    schema,
                    all_metadata_bytes.slice(column_metadata_start..column_metadata_end),
                    None,
                )
            } else {
                let schema_bytes = Self::read_range_from_tail_or_scheduler(
                    &tail_bytes,
                    tail_offset,
                    scheduler,
                    schema_range,
                )
                .await?;
                let (num_rows, schema) = Self::decode_schema(schema_bytes, version)?;
                let columns = Self::read_range_from_tail_or_scheduler(
                    &tail_bytes,
                    tail_offset,
                    scheduler,
                    footer.column_meta_start..footer.global_buff_offsets_start,
                )
                .await?;
                (num_rows, schema, columns, None)
            }
        };
        let column_reservation = if scheduler.has_payload_read_budget() {
            let bytes = Self::index_metadata_workspace(&column_metadata_bytes, &footer)?;
            scheduler.reserve_payload_workspace(bytes)?
        } else {
            None
        };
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
        let retained_global_buffers = if scheduler.has_payload_read_budget() {
            // These are fetched again on demand through the admitted I/O
            // scope. Do not create an uncharged cache copy of leased bytes.
            BTreeMap::new()
        } else {
            Self::retained_global_buffers_from_tail(&gbo_table, &tail_bytes, tail_offset, file_len)?
        };

        let metadata_reservation = table_reservation.map(|table_reservation| {
            Arc::new((table_reservation, schema_reservation, column_reservation))
                as Arc<dyn Send + Sync>
        });
        Ok(RawFileMetadataOpen::Current {
            version,
            metadata_reservation,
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

    /// Read the schema under the file's payload budget. Keep the returned owner
    /// alive while using the decoded schema.
    #[doc(hidden)]
    pub async fn read_admitted_schema(
        scheduler: &FileScheduler,
    ) -> Result<(Schema, Arc<dyn Send + Sync>)> {
        if !scheduler.has_payload_read_budget() {
            return Err(Error::invalid_input(
                "admitted schema read requires a payload budget",
            ));
        }
        let scheduler = scheduler.with_metadata_read_size(FOOTER_LEN)?;
        let (tail, file_size) = Self::read_tail(&scheduler).await?;
        let footer = Self::decode_footer(&tail)?;
        let table_owner = scheduler
            .reserve_payload_workspace(u64::from(footer.num_global_buffers) * 32 + 8192)?;
        let (_, version, tables) = Self::read_current_footer(&scheduler, &tail, file_size).await?;
        let range = tables[0].checked_range(0, file_size)?;
        let schema_bytes = scheduler.submit_single(range, 0).await?;
        let schema_owner = scheduler
            .reserve_payload_workspace(metadata_budget::index_schema_workspace(&schema_bytes)?)?;
        let (_, schema) = Self::decode_schema(schema_bytes, version)?;
        Ok((schema, Arc::new((table_owner, schema_owner))))
    }

    /// Reads the schema and the validated locations of the global buffers in one
    /// footer lookup. A caller can range-read part of a buffer without opening
    /// the file's columns. Buffer zero describes the schema itself.
    pub async fn read_schema_and_global_buffers(
        scheduler: &FileScheduler,
    ) -> Result<(Schema, Vec<BufferDescriptor>)> {
        let (schema, buffers, _, _) = Self::read_schema_layout(scheduler)
            .await
            .map_err(file_context(scheduler))?;
        Ok((schema, buffers))
    }

    pub(crate) async fn read_schema_layout(
        scheduler: &FileScheduler,
    ) -> Result<(Schema, Vec<BufferDescriptor>, ConcreteFileVersion, Footer)> {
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
        let (footer, version, buffers) =
            Self::read_current_footer(scheduler, &tail, file_len).await?;
        let (_, schema) =
            Self::read_schema_buffer(scheduler, &tail, file_len, &buffers[0], version).await?;
        Ok((schema, buffers, version, footer))
    }

    async fn read_raw_metadata_index_with_known_schema(
        scheduler: &FileScheduler,
        known_schema: Option<(Arc<Schema>, u64)>,
    ) -> Result<FileMetadataIndex> {
        if scheduler.has_payload_read_budget() {
            return Err(Error::invalid_input(
                "budgeted metadata must be opened through FileReader to retain its reservation",
            ));
        }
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

        let (retained_global_buffers, retained_column_metadata) =
            if scheduler.has_payload_read_budget() {
                (BTreeMap::new(), None)
            } else {
                (
                    Self::retained_global_buffers_from_tail(
                        &gbo_table,
                        &tail_bytes,
                        tail_offset,
                        file_len,
                    )?,
                    Self::retained_column_metadata_from_tail(&footer, &tail_bytes, tail_offset),
                )
            };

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

    pub(crate) fn num_columns(&self) -> usize {
        match self {
            Self::Full(metadata) => metadata.column_infos.len(),
            Self::Indexed(metadata_index) => metadata_index.num_columns as usize,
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamMode {
    Default,
    PreferInline,
    ByteViews,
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
            .await
            .map_err(|error| with_file_context(&self.path, error))?;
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

    #[allow(clippy::too_many_arguments)]
    fn try_new(
        scheduler: Arc<dyn EncodingsIo>,
        path: Path,
        base_projection: ReaderProjection,
        decoder_plugins: Arc<DecoderPlugins>,
        metadata_provider: FileMetadataProvider,
        read_projection: Arc<dyn ReadProjection>,
        cache: &LanceCache,
        options: FileReaderOptions,
    ) -> Result<Self> {
        let cache = Arc::new(cache.with_key_prefix(path.as_ref()));
        let page_pool = Arc::new(StructuralPageSchedulerPool::new_with_file_scoped_cache(
            cache.clone(),
        ));
        Ok(Self {
            path: Arc::new(path),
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
            v20_codec_pool_budget: None,
            admitted_flat_scope: None,
        })
    }

    pub(crate) fn with_scheduler(&self, scheduler: Arc<dyn EncodingsIo>) -> Self {
        Self {
            path: self.path.clone(),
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
            v20_codec_pool_budget: self.v20_codec_pool_budget,
            admitted_flat_scope: self.admitted_flat_scope.clone(),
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
            Some(Arc::new(
                ReusableStructuralScheduler::try_new(
                    prepared.decoder_projection.schema.as_ref(),
                    &prepared.decoder_projection.column_indices,
                    &prepared.column_infos,
                    &self.options.decoder_config,
                    &self.page_pool,
                )
                .map_err(|e| with_file_context(&self.path, e))?,
            ))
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

    fn require_decode_budget(&self) -> Result<()> {
        if self.scheduler.has_payload_read_budget() && self.scheduler.decode_reservation().is_none()
        {
            return Err(Error::backpressure(
                "an admitted file read requires a decode workspace reservation",
            ));
        }
        Ok(())
    }

    fn validate_admitted_projection(&self, projection: Option<&ReaderProjection>) -> Result<()> {
        if let Some(scope) = &self.admitted_flat_scope {
            let effective = projection.unwrap_or(&self.base_projection);
            if !projections_match(effective, &scope.projection) {
                return Err(Error::backpressure(
                    "admitted flat index reader cannot read a different projection",
                ));
            }
        }
        Ok(())
    }

    fn consume_admitted_flat_read(
        &self,
        requested_rows: &RequestedRows,
        filter_is_noop: bool,
        mode: StreamMode,
    ) -> Result<()> {
        let Some(scope) = &self.admitted_flat_scope else {
            return Ok(());
        };
        if mode == StreamMode::ByteViews {
            return Err(Error::backpressure(
                "admitted flat index reader does not size byte-view conversion",
            ));
        }
        if !filter_is_noop {
            return Err(Error::backpressure(
                "admitted flat index reader does not size filter evaluation",
            ));
        }
        let RequestedRows::Ranges(ranges) = requested_rows else {
            return Err(Error::backpressure(
                "admitted flat index reader requires row-range reads",
            ));
        };
        if ranges.len() > scope.max_range_count {
            return Err(Error::backpressure(
                "admitted flat index reader requested more ranges than admitted",
            ));
        }
        let mut selected_rows = 0u64;
        let mut previous_end = 0;
        for range in ranges {
            if range.is_empty() {
                continue;
            }
            // Admission sizes the union of selected rows within each page.
            if range.start < previous_end {
                return Err(Error::backpressure(
                    "admitted flat index reader requires sorted, non-overlapping ranges",
                ));
            }
            previous_end = range.end;
            selected_rows = selected_rows
                .checked_add(range.end - range.start)
                .ok_or_else(|| {
                    Error::backpressure("admitted flat index read row count overflow")
                })?;
            let idx = scope
                .disjoint_ranges
                .partition_point(|admitted| admitted.end <= range.start);
            let contained = scope
                .disjoint_ranges
                .get(idx)
                .is_some_and(|admitted| range.start >= admitted.start && range.end <= admitted.end);
            if !contained {
                return Err(Error::backpressure(
                    "admitted flat index reader requested rows outside the admitted ranges",
                ));
            }
        }
        if selected_rows > scope.max_selected_rows {
            return Err(Error::backpressure(
                "admitted flat index reader requested more rows than admitted",
            ));
        }
        if scope.consumed.swap(true, Ordering::AcqRel) {
            return Err(Error::backpressure(
                "admitted flat index reader reservation has already been consumed",
            ));
        }
        Ok(())
    }

    async fn resolve_plan(
        &self,
        projection: Option<ReaderProjection>,
        expand_blobs: bool,
    ) -> Result<Arc<CachedProjectionPlan>> {
        self.require_decode_budget()?;
        self.validate_admitted_projection(projection.as_ref())?;
        let (is_base, cached) = self.lookup_cached_plan(projection.as_ref());
        if let Some(plan) = cached {
            return Ok(plan);
        }
        let original = projection.unwrap_or_else(|| self.base_projection.clone());
        let mut expanded = original.clone();
        // Without the stored file schema the reader cannot tell which children a
        // packed column holds. Preparing such a projection reports that error.
        let output_schema = match &self.metadata_provider {
            FileMetadataProvider::Indexed(index) if !index.has_stored_schema && !expand_blobs => {
                None
            }
            _ => expanded.expand_packed_fields(
                self.schema(),
                self.metadata_provider.num_columns(),
                self.read_projection.field_column_shape(),
                expand_blobs,
            )?,
        };
        let (prepared, read_len) = self
            .read_projection
            .prepare(
                &self.metadata_provider,
                &expanded,
                &self.scheduler,
                &self.cache,
            )
            .await
            .map_err(|error| with_file_context(&self.path, error))?;
        let plan = self.build_plan(original, prepared, read_len, output_schema)?;
        self.store_cached_plan(is_base, plan.clone());
        Ok(plan)
    }

    fn resolve_plan_sync(
        &self,
        metadata: &Arc<CachedFileMetadata>,
        projection: Option<ReaderProjection>,
    ) -> Result<Arc<CachedProjectionPlan>> {
        self.require_decode_budget()?;
        self.validate_admitted_projection(projection.as_ref())?;
        let (is_base, cached) = self.lookup_cached_plan(projection.as_ref());
        if let Some(plan) = cached {
            return Ok(plan);
        }
        let original = projection.unwrap_or_else(|| self.base_projection.clone());
        let mut expanded = original.clone();
        let output_schema = expanded.expand_packed_fields(
            self.schema(),
            metadata.column_infos.len(),
            self.read_projection.field_column_shape(),
            true,
        )?;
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
        let requested_rows = params_to_requested_rows(&params, plan.read_len)?;
        let filter = if matches!(params, ReadBatchParams::Indices(_)) {
            FilterExpression::no_filter()
        } else {
            filter
        };
        self.consume_admitted_flat_read(&requested_rows, filter.is_noop(), StreamMode::Default)?;
        let tasks = if let Some(scheduler) = &plan.scheduler {
            scheduler
                .schedule_and_decode(
                    requested_rows,
                    filter,
                    batch_size,
                    self.options.batch_size_bytes,
                    self.scheduler.clone(),
                )
                .await
        } else {
            self.read_prepared_tasks(
                params,
                batch_size,
                plan.prepared.clone(),
                plan.read_len,
                filter,
            )
            .await
        }
        .map_err(|e| with_file_context(&self.path, e))?;
        Ok(error_context::map_tasks(tasks, plan, self.path.clone()))
    }

    async fn read_stream_for_projection(
        &self,
        params: ReadBatchParams,
        batch_size: u32,
        batch_readahead: u32,
        projection: Option<ReaderProjection>,
        filter: FilterExpression,
        mode: StreamMode,
    ) -> Result<Pin<Box<dyn RecordBatchStream>>> {
        if batch_size == 0 || batch_readahead == 0 {
            return Err(Error::invalid_input(format!(
                "batch_size ({batch_size}) and batch_readahead ({batch_readahead}) must both be positive"
            )));
        }
        let prefer_inline_decode = mode == StreamMode::PreferInline;
        let plan = self.resolve_plan(projection, true).await?;
        if self.admitted_flat_scope.is_some() && mode == StreamMode::ByteViews {
            return Err(Error::backpressure(
                "admitted flat index reader does not size byte-view conversion",
            ));
        }
        if plan.output_schema.is_none()
            && let Some(scheduler) = &plan.scheduler
        {
            let requested_rows = params_to_requested_rows(&params, plan.read_len)?;
            let effective_filter = if matches!(params, ReadBatchParams::Indices(_)) {
                FilterExpression::no_filter()
            } else {
                filter
            };
            self.consume_admitted_flat_read(&requested_rows, effective_filter.is_noop(), mode)?;
            let projected;
            let scheduler = if mode == StreamMode::ByteViews {
                projected = scheduler.with_byte_views();
                &projected
            } else {
                scheduler.as_ref()
            };
            // Exact single-page-per-column single-GET fast path: when every
            // projected column has exactly one page matching a contiguous row
            // range within max_iop_size and gap budget, fetch the whole span
            // in one range GET and serve detached buffers from memory.
            let io_for_decode: Arc<dyn EncodingsIo> = if single_get::single_get_range_enabled()
                && !self.scheduler.has_payload_read_budget()
                && effective_filter.is_noop()
                && let RequestedRows::Ranges(ref ranges) = requested_rows
                && ranges.len() == 1
                && let Some(single_get_index) = plan.single_get_index()
            {
                let max_span = single_get::max_span_bytes(
                    self.scheduler.supports_whole_page_reads(),
                    self.options.read_chunk_size,
                    self.scheduler.max_iop_size(),
                );
                if let Some(span) = single_get_index.plan_span(
                    ranges[0].clone(),
                    max_span,
                    single_get::SINGLE_GET_MAX_WASTE_BYTES,
                ) {
                    let fetched = self.scheduler.submit_request(vec![span.clone()], 0).await?;
                    let data = fetched.into_iter().next().ok_or_else(|| {
                        Error::internal("single-GET range read returned no bytes".to_string())
                    })?;
                    Arc::new(single_get::SliceEncodingsIo::new(
                        span.start,
                        data,
                        self.scheduler.scoped_io_stats(),
                    ))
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
            let path = self.path.clone();
            let batches = if scheduler.can_decode_direct(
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
                scheduler
                    .schedule_and_decode_direct(
                        requested_rows,
                        effective_filter,
                        batch_size,
                        self.options.batch_size_bytes,
                        io_for_decode,
                    )
                    .await
            } else {
                scheduler
                    .schedule_and_decode(
                        requested_rows,
                        effective_filter,
                        batch_size,
                        self.options.batch_size_bytes,
                        io_for_decode,
                    )
                    .await
                    .map(|tasks| {
                        tasks
                            .map(|task| task.task)
                            .buffered(batch_readahead as usize)
                            .boxed()
                    })
            }
            .map_err(|e| with_file_context(&path, e))?;
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                scheduler.arrow_schema().clone(),
                batches.map(move |batch| batch.map_err(|e| with_file_context(&path, e))),
            )));
        }
        if mode == StreamMode::ByteViews {
            // Files finalized without batches have no pages to build a scheduler from.
            if plan.output_schema.is_none()
                && plan.read_len == 0
                && self.num_rows() == 0
                && self.read_projection.structural_column_decoder().is_some()
            {
                params_to_requested_rows(&params, plan.read_len)?;
                return Ok(Box::pin(RecordBatchStreamAdapter::new(
                    byte_view_schema(&plan.arrow_schema),
                    futures::stream::empty(),
                )));
            }
            return Err(Error::not_supported(
                "Byte views require a structural projection without blob descriptor expansion",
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
        if self.admitted_flat_scope.is_some() {
            return Err(Error::backpressure(
                "admitted flat index reader cannot read global buffers",
            ));
        }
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
            self.v20_codec_pool_budget,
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
            self.v20_codec_pool_budget,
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
            self.v20_codec_pool_budget,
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
            unit_pages: self.unit_pages.clone(),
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

    /// Open one admitted flat training column from a current v2.2 data file.
    /// The caller supplies the field and physical column mapping from its
    /// snapshot. The returned reader exposes that column at projection index 0.
    #[doc(hidden)]
    pub async fn try_open_admitted_flat_column(
        scheduler: FileScheduler,
        schema: Arc<Schema>,
        column_index: u32,
    ) -> Result<Self> {
        if !scheduler.has_payload_read_budget()
            || !matches!(schema.fields.as_slice(), [field] if field.children.is_empty())
        {
            return Err(Error::invalid_input(
                "admitted scalar reader requires a flat field and a payload budget",
            ));
        }
        let scheduler = scheduler.with_metadata_read_size(FOOTER_LEN)?;
        let (tail, file_size) = Self::read_tail(&scheduler).await?;
        let footer = Self::decode_footer(&tail)?;
        if Self::current_file_version(&footer)? != ConcreteFileVersion::V2_2 {
            return Err(Error::not_supported(
                "admitted scalar training requires Lance v2.2 data files",
            ));
        }
        Self::validate_footer(&footer, file_size)?;
        let table_bytes = (u64::from(footer.num_columns) + u64::from(footer.num_global_buffers))
            .checked_mul(32)
            .and_then(|bytes| bytes.checked_add(8192))
            .ok_or_else(|| Error::backpressure("scalar file metadata table size overflow"))?;
        let table_owner = scheduler.reserve_payload_workspace(table_bytes)?;
        let (_, version, buffers) = Self::read_current_footer(&scheduler, &tail, file_size).await?;
        let cmo = scheduler
            .submit_single(
                footer.column_meta_offsets_start..footer.global_buff_offsets_start,
                0,
            )
            .await?;
        let columns = Self::decode_cmo_table(cmo, &footer)?;
        let &(start, size) = columns.get(column_index as usize).ok_or_else(|| {
            Error::corrupt_file(
                scheduler.reader().path().clone(),
                format!("scalar projection refers to missing physical column {column_index}"),
            )
        })?;
        let column = scheduler.submit_single(start..start + size, 0).await?;
        let metadata_owner = scheduler
            .reserve_payload_workspace(metadata_budget::index_column_workspace(&column)?)?;
        let column_metadata = pbfile::ColumnMetadata::decode(column)?;
        let num_rows = column_metadata.pages.iter().try_fold(0_u64, |rows, page| {
            rows.checked_add(page.length).ok_or_else(|| {
                Error::corrupt_file_named("scalar training column", "column length overflow")
            })
        })?;
        let metadata = versions::finish_metadata(
            version,
            RawFileMetadata {
                file_schema: schema.clone(),
                column_metadatas: vec![column_metadata],
                num_rows,
                file_buffers: buffers,
                num_data_bytes: footer.column_meta_start,
                num_column_metadata_bytes: size,
                num_global_buffer_bytes: 0,
                num_footer_bytes: FOOTER_LEN as u64,
                footer,
                file_size_bytes: file_size,
                retained_global_buffers: BTreeMap::new(),
            },
        )?;
        let path = scheduler.reader().path().clone();
        let io = LanceEncodingsIo::new(scheduler)
            .with_metadata_reservation(Some(Arc::new((table_owner, metadata_owner))));
        Self::try_open_with_file_metadata(
            Arc::new(io),
            path,
            Some(ReaderProjection {
                schema,
                column_indices: vec![0],
            }),
            Default::default(),
            Arc::new(metadata),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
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
        let context = file_context(&scheduler);
        let (metadata, metadata_reservation) =
            match Self::read_raw_metadata_for_dispatch(&scheduler)
                .await
                .map_err(context)?
            {
                RawFileMetadataOpen::Legacy {
                    major_version,
                    minor_version,
                } => {
                    return Ok(versions::OpenedFileReader::V1 {
                        major_version,
                        minor_version,
                    });
                }
                RawFileMetadataOpen::Current {
                    version,
                    metadata,
                    metadata_reservation,
                } => (
                    Arc::new(versions::finish_metadata(version, metadata).map_err(context)?),
                    metadata_reservation,
                ),
            };
        let path = scheduler.reader().path().clone();
        let io = Arc::new(
            LanceEncodingsIo::new(scheduler)
                .with_read_chunk_size(options.read_chunk_size)
                .with_metadata_reservation(metadata_reservation),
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
        let core = DecodeEngine::try_new(
            scheduler,
            path,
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
        if scheduler.has_payload_read_budget() {
            return Err(Error::invalid_input(
                "budgeted metadata must be opened through FileReader to retain its reservation",
            ));
        }
        let context = file_context(scheduler);
        match Self::read_raw_metadata_for_dispatch(scheduler)
            .await
            .map_err(context)?
        {
            RawFileMetadataOpen::Legacy {
                major_version,
                minor_version,
            } => Err(Error::version_conflict(
                "Attempt to use the Lance current-format reader to read v1 metadata".to_string(),
                major_version,
                minor_version,
            )),
            RawFileMetadataOpen::Current {
                version, metadata, ..
            } => versions::finish_metadata(version, metadata).map_err(context),
        }
    }

    pub async fn read_metadata_index(scheduler: &FileScheduler) -> Result<FileMetadataIndex> {
        let context = file_context(scheduler);
        let index = Self::read_raw_metadata_index(scheduler)
            .await
            .map_err(context)?;
        versions::finish_metadata_index(index).map_err(context)
    }

    pub async fn read_metadata_index_with_schema(
        scheduler: &FileScheduler,
        file_schema: Arc<Schema>,
        num_rows: u64,
    ) -> Result<FileMetadataIndex> {
        let context = file_context(scheduler);
        let index = Self::read_raw_metadata_index_with_schema(scheduler, file_schema, num_rows)
            .await
            .map_err(context)?;
        versions::finish_metadata_index(index).map_err(context)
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

    /// Read the selected columns. Both `batch_size` and `batch_readahead` must be positive.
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
            StreamMode::Default,
        ))
        .await
    }

    /// Read top-level Binary and LargeBinary as BinaryView, and Utf8 and
    /// LargeUtf8 as Utf8View. Nested fields retain their declared types.
    /// Use the stored types in the projection. The stream reports the view
    /// schema even when no rows match. Requires structural encoding (2.1+)
    /// without blob descriptor expansion. Each value must be shorter than
    /// `u32::MAX` bytes. Both `batch_size` and `batch_readahead` must be positive.
    /// Dictionary-encoded pages expand to values per page. The output does
    /// not promise direct reuse of dictionary buffers.
    ///
    /// ```
    /// # use lance_file::reader::{FileReader, FilterExpression};
    /// # use lance_io::ReadBatchParams;
    /// # async fn example(reader: &FileReader) -> lance_core::Result<()> {
    /// let stream = reader.read_stream_with_byte_views(
    ///     ReadBatchParams::RangeFull, 1024, 2, None, FilterExpression::no_filter(),
    /// ).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn read_stream_with_byte_views(
        &self,
        params: ReadBatchParams,
        batch_size: u32,
        batch_readahead: u32,
        projection: Option<ReaderProjection>,
        filter: FilterExpression,
    ) -> Result<Pin<Box<dyn RecordBatchStream>>> {
        Box::pin(self.core.read_stream_for_projection(
            params,
            batch_size,
            batch_readahead,
            projection,
            filter,
            StreamMode::ByteViews,
        ))
        .await
    }

    /// Prefer inline decode for a small structural read, even when it spans
    /// multiple output batches. The regular batch limits and decoder options
    /// still apply. Larger requests use the normal parallel decode path.
    /// Both `batch_size` and `batch_readahead` must be positive.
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
            StreamMode::PreferInline,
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
        let requested_rows = params_to_requested_rows(&params, plan.read_len)?;
        let filter_is_noop = matches!(params, ReadBatchParams::Indices(_)) || filter.is_noop();
        self.core.consume_admitted_flat_read(
            &requested_rows,
            filter_is_noop,
            StreamMode::Default,
        )?;
        let reader = if let Some(scheduler) = &plan.scheduler {
            scheduler.schedule_and_decode_blocking(
                requested_rows,
                filter,
                batch_size,
                self.core.scheduler.clone(),
            )
        } else {
            self.read_prepared_blocking(
                params,
                batch_size,
                plan.prepared.clone(),
                plan.read_len,
                filter,
            )
        }
        .map_err(|e| with_file_context(&self.core.path, e))?;
        Ok(error_context::map_blocking(
            reader,
            &plan,
            self.core.path.clone(),
        ))
    }

    /// Read the base projection. Both `batch_size` and `batch_readahead` must be positive.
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
            StreamMode::Default,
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
        let core = DecodeEngine::try_new(
            scheduler,
            path,
            base_projection,
            decoder_plugins,
            FileMetadataProvider::Indexed(metadata_index),
            read_projection,
            cache,
            options,
        )?;
        Ok(Self {
            core,
            unit_pages: None,
        })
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
        let core = DecodeEngine::try_new(
            scheduler,
            path,
            base_projection,
            decoder_plugins,
            FileMetadataProvider::Full(metadata),
            read_projection,
            cache,
            options,
        )?;
        Ok(Self {
            core,
            unit_pages: None,
        })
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
            if let Some(pages) = &self.unit_pages
                && let ReadBatchParams::Ranges(ranges) = &params
                && let [range] = ranges.as_ref()
                && !range.is_empty()
                && range.end <= plan.read_len
                && range.end - range.start < plan.read_len
                && let Some(io) =
                    pages.scheduler(&plan, range.end - range.start, &self.core.scheduler)
            {
                return self
                    .core
                    .with_scheduler(io)
                    .read_plan_tasks(&plan, params, batch_size, filter)
                    .await;
            }
            self.core
                .read_plan_tasks(&plan, params, batch_size, filter)
                .await
        })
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
mod error_context_tests;
#[cfg(test)]
mod metadata_tests;
#[cfg(test)]
mod projection_tests;
#[cfg(test)]
mod tests;
