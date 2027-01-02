// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Utilities for serializing and deserializing scalar indices in the lance format

use super::{IndexBinaryReader, IndexFile, IndexReader, IndexStore, IndexWriter};
use arrow_array::RecordBatch;
use arrow_schema::{DataType, Schema};
use bytes::Bytes;
use datafusion_execution::memory_pool::MemoryReservation;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryStreamExt};
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder, WeakLanceCache};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result, cache::LanceCache};
use lance_derive::async_trait;
use lance_encoding::decoder::{DecoderPlugins, FilterExpression, PageEncoding, PageInfo};
use lance_encoding::format::metadata::{
    CompressiveEncoding, RepDefLayer, compressive_encoding::Compression, full_zip_layout::Details,
    page_layout::Layout,
};
use lance_encoding::format::pb::{
    Flat, array_encoding::ArrayEncoding, buffer::BufferType, nullable::Nullability,
};
use lance_file::LanceEncodingsIo;
use lance_file::reader::{
    CachedFileMetadata, FOOTER_LEN, FileReader as CurrentFileReader, FileReaderOptions,
    ReadEstimate, ReaderProjection,
};
use lance_file::version::ConcreteFileVersion;
use lance_file::versions::v1::reader::FileReader as V1FileReader;
use lance_file::versions::{self, OpenedFileReader};
use lance_file::writer as current_writer;
use lance_io::scheduler::{FileScheduler, PayloadReadBudget, ScanScheduler, SchedulerConfig};
use lance_io::storage::Path;
use lance_io::stream::RecordBatchStream;
use lance_io::traits::Reader;
use lance_io::utils::CachedFileSize;
use lance_io::{ReadBatchParams, storage::Storage};
use lance_table::format::SelfDescribingFileReader;
use lance_table::format::list_index_files_with_sizes;
use std::any::Any;
use std::borrow::Cow;
use std::cmp::min;
use std::collections::HashMap;
use std::num::{NonZero, NonZeroU32};
use std::ops::Range;
use std::pin::Pin;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

mod page_expansion;
use page_expansion::{PageExpansion, workspace_overflow};

/// Cache key for the decoded metadata (footer, schema, column metadata) of an
/// index file.
///
/// Index files are immutable and live under a per-index-uuid directory, so the
/// full object path uniquely identifies the file contents and is safe to cache
/// by. Caching the metadata lets repeated opens of the same file (for example a
/// BTree page-cache miss, which re-opens the pages file) skip the tail read(s)
/// against object storage entirely.
#[derive(Debug)]
struct IndexFileMetadataKey<'a> {
    path: &'a Path,
}

impl CacheKey for IndexFileMetadataKey<'_> {
    type ValueType = CachedFileMetadata;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        self.path.as_ref().into()
    }

    fn type_name() -> &'static str {
        "IndexFileMetadata"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.lance-format.index-file-metadata-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_str(self.path.as_ref());
    }
}

/// Supplies optional dataset columns in physical document order when an FTS
/// partition is written. Only a dataset-bound destination has a provider.
///
/// ```
/// # use arrow_array::RecordBatch;
/// # use lance_core::Result;
/// # use lance_index::scalar::lance_format::FtsDocumentColumns;
/// # async fn enrich(columns: &dyn FtsDocumentColumns, docs: RecordBatch) -> Result<RecordBatch> {
/// let schema = columns.schema(&docs.schema());
/// columns.append(docs, schema).await
/// # }
/// ```
#[async_trait]
pub trait FtsDocumentColumns: std::fmt::Debug + Send + Sync {
    /// Append the stored fields and their field-ID mapping to the document schema.
    fn schema(&self, documents: &Schema) -> Arc<Schema>;
    /// Append the values belonging to each document, preserving row count and order.
    async fn append(&self, documents: RecordBatch, schema: Arc<Schema>) -> Result<RecordBatch>;
}

/// Shared map from relative index filename to exact `Some((size_bytes, file_metadata_size_bytes))`
/// recorded by writers, copies, and renames within one index directory, or `None` as a tombstone
/// invalidating any inherited manifest hint after an unverified overwrite, rename, or delete.
type WrittenMetadataSizes = Arc<Mutex<HashMap<String, Option<(u64, NonZero<u64>)>>>>;

/// Summary of physical file format version and encoding-independent output
/// upper bound observed when opening an index file through [`LanceIndexStore`].
#[derive(Debug, Clone)]
struct OpenedFileMetadataSummary {
    version: ConcreteFileVersion,
    /// Conservative upper bound on re-encoded output bytes derived from page
    /// metadata (`None` if any page uses unbounded compression such as Zstd/LZ4,
    /// variable-width dictionary, or variable-width RLE).
    rewrite_output_bound_bytes: Option<u64>,
    /// Weak handle to the opened file's decoded metadata so in-flight callers
    /// (such as strict covering-column remaps) can inspect per-page bounds
    /// without retaining metadata past the reader's lifetime.
    metadata: Weak<CachedFileMetadata>,
}

fn fixed_width_compression_bits(enc: Option<&CompressiveEncoding>) -> Option<u64> {
    match enc.and_then(|e| e.compression.as_ref())? {
        Compression::Flat(f) if f.bits_per_value > 0 => Some(f.bits_per_value),
        Compression::InlineBitpacking(bp) if bp.uncompressed_bits_per_value > 0 => {
            Some(bp.uncompressed_bits_per_value)
        }
        Compression::OutOfLineBitpacking(bp) if bp.uncompressed_bits_per_value > 0 => {
            Some(bp.uncompressed_bits_per_value)
        }
        Compression::ByteStreamSplit(bss) if bss.bits_per_value > 0 => Some(bss.bits_per_value),
        Compression::Rle(rle) => fixed_width_compression_bits(rle.values.as_deref()),
        Compression::General(general) => fixed_width_compression_bits(general.values.as_deref()),
        _ => None,
    }
}

fn unwrap_legacy_no_nulls_flat(
    encoding: &lance_encoding::format::pb::ArrayEncoding,
) -> Option<&Flat> {
    match encoding.array_encoding.as_ref()? {
        ArrayEncoding::Flat(flat) if flat.compression.is_none() => Some(flat),
        ArrayEncoding::Nullable(nullable) => match nullable.nullability.as_ref()? {
            Nullability::NoNulls(nn) => unwrap_legacy_no_nulls_flat(nn.values.as_deref()?),
            Nullability::SomeNulls(_) | Nullability::AllNulls(_) => None,
        },
        _ => None,
    }
}

fn legacy_array_encoding_uncompressed_bound(
    encoding: &lance_encoding::format::pb::ArrayEncoding,
    stored: u64,
    page_rows: u64,
) -> Option<u64> {
    match encoding.array_encoding.as_ref()? {
        ArrayEncoding::Flat(flat) if flat.compression.is_none() => Some(stored),
        ArrayEncoding::Binary(bin) => {
            let indices = bin.indices.as_deref()?;
            let bytes = bin.bytes.as_deref()?;
            if unwrap_legacy_no_nulls_flat(indices).is_some()
                && unwrap_legacy_no_nulls_flat(bytes).is_some()
            {
                return Some(stored);
            }
            let idx_bound = legacy_array_encoding_uncompressed_bound(indices, stored, page_rows)?;
            let bytes_bound = legacy_array_encoding_uncompressed_bound(bytes, stored, page_rows)?;
            Some(idx_bound.saturating_add(bytes_bound))
        }
        ArrayEncoding::List(list) => {
            legacy_array_encoding_uncompressed_bound(list.offsets.as_deref()?, stored, page_rows)
        }
        ArrayEncoding::FixedSizeList(fsl) => legacy_array_encoding_uncompressed_bound(
            fsl.items.as_deref()?,
            stored,
            page_rows.saturating_mul(u64::from(fsl.dimension.max(1))),
        ),
        ArrayEncoding::FixedSizeBinary(fsb) => {
            legacy_array_encoding_uncompressed_bound(fsb.bytes.as_deref()?, stored, page_rows)
        }
        ArrayEncoding::Bitpacked(bp) if bp.uncompressed_bits_per_value > 0 => {
            let width = bp.uncompressed_bits_per_value.div_ceil(8).max(1);
            Some(stored.max(page_rows.saturating_mul(width)))
        }
        ArrayEncoding::BitpackedForNonNeg(bp) if bp.uncompressed_bits_per_value > 0 => {
            let width = bp.uncompressed_bits_per_value.div_ceil(8).max(1);
            Some(stored.max(page_rows.saturating_mul(width)))
        }
        ArrayEncoding::Struct(_) => Some(stored),
        ArrayEncoding::Fsst(fsst) => {
            let inner = legacy_array_encoding_uncompressed_bound(
                fsst.binary.as_deref()?,
                stored,
                page_rows,
            )?;
            Some(inner.saturating_mul(8))
        }
        ArrayEncoding::Nullable(nullable) => match nullable.nullability.as_ref()? {
            Nullability::NoNulls(nn) => {
                legacy_array_encoding_uncompressed_bound(nn.values.as_deref()?, stored, page_rows)
            }
            Nullability::SomeNulls(sn) => {
                legacy_array_encoding_uncompressed_bound(sn.values.as_deref()?, stored, page_rows)
            }
            Nullability::AllNulls(_) => Some(0),
        },
        _ => None,
    }
}

fn legacy_plain_binary_buffers(
    encoding: &lance_encoding::format::pb::ArrayEncoding,
) -> Option<(u64, usize, usize, u64)> {
    let ArrayEncoding::Binary(bin) = encoding.array_encoding.as_ref()? else {
        return None;
    };
    let idx_flat = unwrap_legacy_no_nulls_flat(bin.indices.as_deref()?)?;
    let bytes_flat = unwrap_legacy_no_nulls_flat(bin.bytes.as_deref()?)?;
    if !matches!(idx_flat.bits_per_value, 32 | 64) || bytes_flat.bits_per_value != 8 {
        return None;
    }
    let idx_buf = idx_flat.buffer.as_ref()?;
    let bytes_buf = bytes_flat.buffer.as_ref()?;
    if idx_buf.buffer_type != BufferType::Page as i32
        || bytes_buf.buffer_type != BufferType::Page as i32
    {
        return None;
    }
    Some((
        idx_flat.bits_per_value,
        idx_buf.buffer_index as usize,
        bytes_buf.buffer_index as usize,
        bin.null_adjustment,
    ))
}

fn legacy_flat_binary_encoding(
    encoding: &lance_encoding::format::pb::ArrayEncoding,
) -> Option<(u64, usize, u64)> {
    match encoding.array_encoding.as_ref()? {
        ArrayEncoding::Binary(_) => {
            let (bits, idx_buf, _, null_adj) = legacy_plain_binary_buffers(encoding)?;
            Some((bits, idx_buf, null_adj))
        }
        ArrayEncoding::Nullable(nullable) => match nullable.nullability.as_ref()? {
            Nullability::NoNulls(nn) => legacy_flat_binary_encoding(nn.values.as_deref()?),
            Nullability::SomeNulls(sn) => legacy_flat_binary_encoding(sn.values.as_deref()?),
            Nullability::AllNulls(_) => None,
        },
        _ => None,
    }
}

fn legacy_no_nulls_binary_buffers(
    encoding: &lance_encoding::format::pb::ArrayEncoding,
) -> Option<(u64, usize, usize, u64)> {
    match encoding.array_encoding.as_ref()? {
        ArrayEncoding::Binary(_) => legacy_plain_binary_buffers(encoding),
        ArrayEncoding::Nullable(nullable) => match nullable.nullability.as_ref()? {
            Nullability::NoNulls(nn) => legacy_no_nulls_binary_buffers(nn.values.as_deref()?),
            Nullability::SomeNulls(_) | Nullability::AllNulls(_) => None,
        },
        _ => None,
    }
}

fn page_uncompressed_upper_bound(page: &PageInfo) -> Option<u64> {
    let stored: u64 = page
        .buffer_offsets_and_sizes
        .iter()
        .fold(0u64, |acc, &(_, sz)| acc.saturating_add(sz));
    match &page.encoding {
        PageEncoding::Legacy(enc) => {
            legacy_array_encoding_uncompressed_bound(enc, stored, page.num_rows)
        }
        PageEncoding::Structural(layout) => match layout.layout.as_ref()? {
            Layout::ConstantLayout(constant) => {
                let items = page
                    .num_rows
                    .max(constant.num_rep_values)
                    .max(constant.num_def_values);
                // Per `encode_constant_page`, out-of-line scalars (when
                // `inline_value` is `None`) sit in buffer 0 (`[value]` or
                // `[value, rep, def]`); all-null pages have 0 or 2 buffers.
                let scalar_len = match constant.inline_value.as_ref() {
                    Some(v) => v.len() as u64,
                    None => match page.buffer_offsets_and_sizes.len() {
                        0 | 2 => 0u64,
                        1 | 3 => page.buffer_offsets_and_sizes[0].1,
                        _ => return None,
                    },
                };
                let expanded = items
                    .saturating_mul(scalar_len)
                    .saturating_add(items.saturating_mul(16));
                Some(stored.max(expanded))
            }
            Layout::MiniBlockLayout(mb) => {
                let items = page.num_rows.max(mb.num_items);
                let overhead = items.saturating_mul(16);
                if let Some(dict) = mb.dictionary.as_ref() {
                    let bits = fixed_width_compression_bits(Some(dict))?;
                    let width = bits.div_ceil(8).max(1);
                    return Some(
                        stored
                            .max(items.saturating_mul(width))
                            .saturating_add(overhead),
                    );
                }
                if let Some(bits) = fixed_width_compression_bits(mb.value_compression.as_ref()) {
                    let width = bits.div_ceil(8).max(1);
                    return Some(
                        stored
                            .max(items.saturating_mul(width))
                            .saturating_add(overhead),
                    );
                }
                match mb
                    .value_compression
                    .as_ref()
                    .and_then(|e| e.compression.as_ref())
                {
                    None | Some(Compression::Variable(_)) => Some(stored.saturating_add(overhead)),
                    Some(Compression::Fsst(fsst)) => {
                        let inner_plain = matches!(
                            fsst.values.as_deref().and_then(|e| e.compression.as_ref()),
                            None | Some(Compression::Variable(_)) | Some(Compression::Flat(_))
                        );
                        inner_plain.then(|| stored.saturating_mul(8).saturating_add(overhead))
                    }
                    _ => None,
                }
            }
            Layout::FullZipLayout(fz) => {
                let items = page.num_rows.max(u64::from(fz.num_items));
                let overhead = items.saturating_mul(16);
                if let Some(Details::BitsPerValue(bits)) = fz.details.as_ref() {
                    let width = u64::from(*bits).div_ceil(8).max(1);
                    return Some(
                        stored
                            .max(items.saturating_mul(width))
                            .saturating_add(overhead),
                    );
                }
                if let Some(bits) = fixed_width_compression_bits(fz.value_compression.as_ref()) {
                    let width = bits.div_ceil(8).max(1);
                    return Some(
                        stored
                            .max(items.saturating_mul(width))
                            .saturating_add(overhead),
                    );
                }
                match fz
                    .value_compression
                    .as_ref()
                    .and_then(|e| e.compression.as_ref())
                {
                    None | Some(Compression::Variable(_)) => Some(stored.saturating_add(overhead)),
                    Some(Compression::Fsst(fsst)) => {
                        let inner_plain = matches!(
                            fsst.values.as_deref().and_then(|e| e.compression.as_ref()),
                            None | Some(Compression::Variable(_)) | Some(Compression::Flat(_))
                        );
                        inner_plain.then(|| stored.saturating_mul(8).saturating_add(overhead))
                    }
                    _ => None,
                }
            }
            Layout::BlobLayout(_) => None,
        },
        PageEncoding::Planar(_) => None,
    }
}

fn summarize_file_metadata(metadata: &Arc<CachedFileMetadata>) -> OpenedFileMetadataSummary {
    let mut extra_expansion = 0u64;
    let mut bounded = true;
    for col in &metadata.column_infos {
        for page in col.page_infos.iter() {
            let stored: u64 = page
                .buffer_offsets_and_sizes
                .iter()
                .fold(0u64, |acc, &(_, sz)| acc.saturating_add(sz));
            match page_uncompressed_upper_bound(page) {
                Some(upper) => {
                    extra_expansion = extra_expansion.saturating_add(upper.saturating_sub(stored));
                }
                None => {
                    bounded = false;
                    break;
                }
            }
        }
        if !bounded {
            break;
        }
    }
    OpenedFileMetadataSummary {
        version: metadata.version(),
        rewrite_output_bound_bytes: bounded
            .then(|| metadata.file_size().saturating_add(extra_expansion)),
        metadata: Arc::downgrade(metadata),
    }
}

/// An index store that serializes scalar indices using the lance format
///
/// Scalar indices are made up of named collections of record batches.  This
/// struct relies on there being a dedicated directory for the index and stores
/// each collection in a file in the lance format.
#[derive(Debug, Clone)]
pub struct LanceIndexStore {
    storage: Arc<Storage>,
    index_dir: Path,
    caller_metadata_cache: Arc<LanceCache>,
    scoped_metadata_cache: Arc<LanceCache>,
    scheduler: Arc<OnceLock<Arc<ScanScheduler>>>,
    /// Cached file sizes (filename -> size in bytes)
    /// When set, used to avoid HEAD calls when opening files
    // Partition priority views share this immutable map. Cloning all file names
    // for every partition would make request rebinding quadratic in partitions.
    file_sizes: Arc<HashMap<String, u64>>,
    /// Cached Lance file metadata tail size hints (filename -> bytes from schema/GBO[0] to EOF).
    file_metadata_sizes: Arc<HashMap<String, u64>>,
    /// Exact `(size_bytes, file_metadata_size_bytes)` recorded for files written, copied,
    /// or renamed through this store (shared across priority/buffer-size clones for the same dir).
    written_metadata_sizes: WrittenMetadataSizes,
    /// Observed Lance file format versions and encoding expansion bounds for
    /// files opened through this store (shared across priority/buffer-size clones
    /// for the same dir).
    opened_file_metadata: Arc<Mutex<HashMap<String, OpenedFileMetadataSummary>>>,
    format_version: ConcreteFileVersion,
    /// Base I/O priority for all requests this store submits to `scheduler`.
    io_priority: u64,
    /// Whether this store was scoped with an explicit [`IndexStore::with_io_buffer_size`]
    /// budget, in which case its readers must not be shared via the reader cache.
    has_custom_io_budget: bool,
    payload_read_budget: Option<Arc<dyn PayloadReadBudget>>,
    admitted_file_roster: Option<Arc<MemoryReservation>>,
    /// None preserves the normal file-writer default; Some caps its configured column cache.
    write_buffer_size: Option<u64>,
    /// Optional decoded batch target for local scratch readers.
    read_batch_size_bytes: Option<u64>,
    fts_document_columns: Option<Arc<dyn FtsDocumentColumns>>,
    /// Target per covering read, independent of the file writer's buffer.
    pub(crate) fts_document_batch_bytes: Option<u64>,
    /// Optional runtime upper bound (in bytes) on destination `ObjectWriter`
    /// multipart upload buffers enforced by `BoundedCloudUploadWriter` on
    /// non-local writes without lowering S3's 2.5 TiB growing-part upload limit.
    upload_memory_cap_bytes: Option<usize>,
}

pub(crate) fn index_payload_budget(store: &dyn IndexStore) -> Option<&dyn PayloadReadBudget> {
    store
        .as_any()
        .downcast_ref::<LanceIndexStore>()?
        .payload_read_budget
        .as_deref()
}

/// Verified physical storage target plus index directory for cross-open payload sharing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PhysicalStoreIdentity {
    pub(crate) store_id: lance_io::storage::PhysicalStoreId,
    pub(crate) index_dir: String,
}

pub(crate) fn physical_store_identity(store: &dyn IndexStore) -> Option<PhysicalStoreIdentity> {
    let lance_store = store.as_any().downcast_ref::<LanceIndexStore>()?;
    let store_id = lance_store.storage.physical_store_id()?;
    Some(PhysicalStoreIdentity {
        store_id,
        index_dir: lance_store.index_dir.to_string(),
    })
}

/// Lifetime-safe identity of an admitted index store's [`PayloadReadBudget`].
/// Keeping a `Weak` guard prevents allocator ABA reuse of the `ArcInner`
/// address without keeping the budget strongly alive.
#[derive(Clone)]
pub(crate) struct AdmittedBudgetIdentity {
    addr: usize,
    _guard: std::sync::Weak<dyn PayloadReadBudget>,
}

impl AdmittedBudgetIdentity {
    pub(crate) fn from_arc(budget: &Arc<dyn PayloadReadBudget>) -> Self {
        Self {
            addr: Arc::as_ptr(budget) as *const () as usize,
            _guard: Arc::downgrade(budget),
        }
    }

    pub(crate) fn from_store(store: &dyn IndexStore) -> Option<Self> {
        let budget = store
            .as_any()
            .downcast_ref::<LanceIndexStore>()?
            .payload_read_budget
            .as_ref()?;
        Some(Self {
            addr: Arc::as_ptr(budget) as *const () as usize,
            _guard: Arc::downgrade(budget),
        })
    }

    pub(crate) fn matches(&self, budget: &dyn PayloadReadBudget) -> bool {
        self._guard.strong_count() > 0
            && (budget as *const dyn PayloadReadBudget as *const () as usize) == self.addr
    }
}

pub(crate) fn admitted_index_path_len(store: &dyn IndexStore) -> usize {
    store
        .as_any()
        .downcast_ref::<LanceIndexStore>()
        .map_or(0, |store| store.index_dir.as_ref().len())
}

const LOCAL_WRITER_BUFFER_CAPACITY: usize = 256 * 1024;
/// Pinned Tokio `tokio::fs::File::DEFAULT_MAX_BUF_SIZE` (2 MiB) copied per
/// `poll_write` call when `BufWriter` bypasses its 256 KiB buffer on large writes.
const TOKIO_FS_FILE_MAX_BUF_SIZE: usize = 2 * 1024 * 1024;

fn local_writer_memory_bound_bytes(file_size: Option<u64>) -> u64 {
    let tokio_copy_buf = file_size
        .map(|sz| sz.min(TOKIO_FS_FILE_MAX_BUF_SIZE as u64))
        .unwrap_or(TOKIO_FS_FILE_MAX_BUF_SIZE as u64);
    (LOCAL_WRITER_BUFFER_CAPACITY as u64).saturating_add(tokio_copy_buf)
}

fn is_in_memory_storage(storage: &Storage) -> bool {
    matches!(storage.scheme(), "memory" | "shared-memory")
}

fn effective_object_writer_upload_parallelism() -> u64 {
    lance_io::object_writer::resolved_upload_parallelism() as u64
}

/// Returns `true` when `Storage::create` / `create_with_diagnostics`
/// selects `LocalWriter` (`LocalIo::Direct && has_direct_local_paths()`)
/// instead of `ObjectWriter`.
fn storage_uses_local_writer(dest: &Storage) -> bool {
    dest.has_direct_local_paths()
        && !dest.is_direct_io()
        && !dest.prefers_lite_scheduler()
        && dest.scheme() != "file-object-store"
}

/// Returns the observed Lance [`ConcreteFileVersion`] for an index file
/// previously opened through `store`, when `store` is a [`LanceIndexStore`].
pub(crate) fn opened_index_file_version(
    store: &dyn IndexStore,
    name: &str,
) -> Option<ConcreteFileVersion> {
    store
        .as_any()
        .downcast_ref::<LanceIndexStore>()?
        .opened_file_metadata
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(name)
        .map(|s| s.version)
}

/// Returns the observed page-metadata uncompressed upper bound (if bounded) for
/// an index file previously opened through `store`.
pub(crate) fn opened_index_file_uncompressed_bound_bytes(
    store: &dyn IndexStore,
    name: &str,
) -> Option<Option<u64>> {
    store
        .as_any()
        .downcast_ref::<LanceIndexStore>()?
        .opened_file_metadata
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(name)
        .map(|s| s.rewrite_output_bound_bytes)
}

/// Returns a weak handle to the decoded [`CachedFileMetadata`] for an index
/// file previously opened through `store`, when `store` is a [`LanceIndexStore`].
/// Callers performing same-store remaps can snapshot this before opening a
/// destination writer at the same path so source metadata remains available
/// while the source reader is still alive.
pub(crate) fn opened_index_file_metadata(
    store: &dyn IndexStore,
    name: &str,
) -> Option<Weak<CachedFileMetadata>> {
    store
        .as_any()
        .downcast_ref::<LanceIndexStore>()?
        .opened_file_metadata
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(name)
        .map(|s| s.metadata.clone())
}

/// Verify that reading `range` of variable-width covering `columns` from
/// `doc_path` in `src_store` will not exceed `max_bytes` of decoded payload
/// memory before calling `IndexReader::read_range`.
///
/// Fails closed with `Error::Backpressure` whenever the decoded size exceeds
/// `max_bytes` or cannot be bounded from page metadata / offsets.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn check_index_file_variable_read_budget(
    src_store: &dyn IndexStore,
    doc_path: &str,
    reader: &dyn IndexReader,
    columns: &[&str],
    range: Range<usize>,
    max_bytes: usize,
    needs_filter_copy: bool,
    cached_meta_override: Option<&Weak<CachedFileMetadata>>,
) -> Result<usize> {
    if columns.is_empty() || range.is_empty() {
        return Ok(0);
    }
    let effective_max = if needs_filter_copy {
        max_bytes / 2
    } else {
        max_bytes
    };
    let lance_store = src_store.as_any().downcast_ref::<LanceIndexStore>();
    let cached_meta = cached_meta_override.and_then(Weak::upgrade).or_else(|| {
        lance_store.and_then(|s| {
            s.opened_file_metadata
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(doc_path)
                .and_then(|summary| summary.metadata.upgrade())
        })
    });
    let mut raw_file_reader: Option<Arc<dyn Reader>> = None;
    let mut mini_block_io: Option<Arc<dyn lance_encoding::EncodingsIo>> = None;
    let mut total_bytes = 0usize;

    for &col_name in columns {
        // Fast path: V2.1+ Binary/LargeBinary single-row probe via IndexReader.
        if range.len() == 1
            && let Ok(Some(prepared)) = reader
                .try_prepare_binary_value(col_name, range.start as u64)
                .await
        {
            let row_bytes = usize::try_from(prepared.len())
                .unwrap_or(usize::MAX)
                .saturating_add(64);
            total_bytes = total_bytes.saturating_add(row_bytes);
            if total_bytes > effective_max {
                return Err(super::inverted::remap_budget::refusal(format!(
                    "FTS covering column {col_name:?} row {} requires {total_bytes} bytes \
                     (filter_copy={needs_filter_copy}), exceeding strict memory budget {max_bytes} bytes",
                    range.start
                )));
            }
            continue;
        }

        let (Some(store), Some(metadata)) = (lance_store, cached_meta.as_ref()) else {
            return Err(super::inverted::remap_budget::refusal(format!(
                "FTS covering column {col_name:?} decoded size unavailable under strict memory budget {max_bytes} bytes"
            )));
        };

        let metadata_free = lance_core::datatypes::Schema {
            fields: metadata.file_schema.fields.clone(),
            metadata: HashMap::new(),
        };
        let projection = versions::reader_projection_from_column_names(
            metadata.version(),
            &metadata_free,
            &[col_name],
        )?;
        let [col_idx] = projection.column_indices.as_slice() else {
            return Err(super::inverted::remap_budget::refusal(format!(
                "FTS covering column {col_name:?} physical projection unsupported under strict memory budget {max_bytes} bytes"
            )));
        };
        let col_info = metadata
            .column_infos
            .get(*col_idx as usize)
            .ok_or_else(|| {
                super::inverted::remap_budget::refusal(format!(
                    "FTS covering column {col_name:?} metadata missing under strict memory budget {max_bytes} bytes"
                ))
            })?;

        let mut page_first_row = 0usize;
        let mut col_bytes = 0usize;
        for page in col_info.page_infos.iter() {
            let page_rows = usize::try_from(page.num_rows).unwrap_or(usize::MAX);
            let page_end = page_first_row.saturating_add(page_rows);
            let overlap_start = range.start.max(page_first_row);
            let overlap_end = range.end.min(page_end);
            if overlap_start < overlap_end {
                let rel_start = overlap_start - page_first_row;
                let rel_end = overlap_end - page_first_row;
                let remaining = effective_max.saturating_sub(total_bytes.saturating_add(col_bytes));
                // Fast path 1 (0 I/O): bounded whole-page uncompressed size fits.
                if let Some(page_bound) = page_uncompressed_upper_bound(page)
                    && usize::try_from(page_bound).unwrap_or(usize::MAX) <= remaining
                {
                    col_bytes = col_bytes.saturating_add(page_bound as usize);
                } else if rel_end == rel_start + 1
                    && !matches!(page.encoding, PageEncoding::Legacy(_))
                {
                    // Fast path 2: V2.1/V2.2 MiniBlock variable-width (Utf8/LargeUtf8/Binary/LargeBinary).
                    let io = if let Some(io) = mini_block_io.as_ref() {
                        io.clone()
                    } else {
                        let path = store.index_file_path(doc_path)?;
                        let file_sched = store
                            .scheduler()
                            .open_file_with_priority(
                                &path,
                                store.io_priority,
                                &CachedFileSize::new(metadata.file_size()),
                            )
                            .await?;
                        let io: Arc<dyn lance_encoding::EncodingsIo> =
                            Arc::new(LanceEncodingsIo::new(file_sched));
                        mini_block_io = Some(io.clone());
                        io
                    };
                    let Some(prepared) =
                        lance_encoding::encodings::logical::primitive::MiniBlockScheduler::try_prepare_binary_value(
                            page,
                            rel_start as u64,
                            &io,
                        )
                        .await?
                    else {
                        return Err(super::inverted::remap_budget::refusal(format!(
                            "FTS covering column {col_name:?} row {overlap_start} size exceeds \
                             or cannot be bounded within strict memory budget {max_bytes} bytes"
                        )));
                    };
                    let row_bytes = usize::try_from(prepared.len())
                        .unwrap_or(usize::MAX)
                        .saturating_add(64);
                    col_bytes = col_bytes.saturating_add(row_bytes);
                } else if let PageEncoding::Legacy(enc) = &page.encoding
                    && let Some((bits_per_offset, idx_buf_idx, null_adjustment)) =
                        legacy_flat_binary_encoding(enc)
                {
                    // Fast path 3: V2.0 flat Binary/LargeBinary/Utf8/LargeUtf8
                    // exact range length from only 1-2 offsets (4-16 bytes).
                    let Some(&(buf_off, buf_len)) = page.buffer_offsets_and_sizes.get(idx_buf_idx)
                    else {
                        return Err(super::inverted::remap_budget::refusal(format!(
                            "FTS covering column {col_name:?} offset buffer missing under strict memory budget {max_bytes} bytes"
                        )));
                    };
                    let width = bits_per_offset / 8;
                    let required_buf = (rel_end as u64).saturating_mul(width);
                    if required_buf > buf_len {
                        return Err(Error::corrupt_file(
                            store.index_file_path(doc_path)?,
                            "V2.0 binary offsets buffer truncated",
                        ));
                    }
                    let file_reader = if let Some(r) = raw_file_reader.as_ref() {
                        r.clone()
                    } else {
                        let path = store.index_file_path(doc_path)?;
                        let r: Arc<dyn Reader> = store.storage.open(&path).await?.into();
                        raw_file_reader = Some(r.clone());
                        r
                    };
                    let normalize = |raw: u64| -> u64 {
                        if null_adjustment > 0 && raw >= null_adjustment {
                            raw - null_adjustment
                        } else {
                            raw
                        }
                    };
                    let read_offset = |bytes: &[u8]| -> Result<u64> {
                        if bits_per_offset == 32 {
                            let arr: [u8; 4] = bytes.try_into().map_err(|_| {
                                super::inverted::remap_budget::refusal(
                                    "truncated V2.0 binary 32-bit offset",
                                )
                            })?;
                            Ok(u32::from_le_bytes(arr) as u64)
                        } else {
                            let arr: [u8; 8] = bytes.try_into().map_err(|_| {
                                super::inverted::remap_budget::refusal(
                                    "truncated V2.0 binary 64-bit offset",
                                )
                            })?;
                            Ok(u64::from_le_bytes(arr))
                        }
                    };
                    let (start_off, end_off) = if rel_start == 0 {
                        let pos = buf_off
                            .checked_add(((rel_end - 1) as u64).saturating_mul(width))
                            .ok_or_else(|| {
                                super::inverted::remap_budget::refusal("offset range overflow")
                            })?;
                        let end_pos = pos.checked_add(width).ok_or_else(|| {
                            super::inverted::remap_budget::refusal("offset range overflow")
                        })?;
                        let end_bytes = file_reader.get_range_u64(pos..end_pos).await?;
                        (0u64, normalize(read_offset(&end_bytes)?))
                    } else if rel_end == rel_start + 1 {
                        let pos = buf_off
                            .checked_add(((rel_start - 1) as u64).saturating_mul(width))
                            .ok_or_else(|| {
                                super::inverted::remap_budget::refusal("offset range overflow")
                            })?;
                        let end_pos =
                            pos.checked_add(width.saturating_mul(2)).ok_or_else(|| {
                                super::inverted::remap_budget::refusal("offset range overflow")
                            })?;
                        let w = width as usize;
                        let pair = file_reader.get_range_u64(pos..end_pos).await?;
                        if pair.len() < 2 * w {
                            return Err(super::inverted::remap_budget::refusal(
                                "truncated V2.0 binary offset pair",
                            ));
                        }
                        (
                            normalize(read_offset(&pair[..w])?),
                            normalize(read_offset(&pair[w..2 * w])?),
                        )
                    } else {
                        let s_pos = buf_off
                            .checked_add(((rel_start - 1) as u64).saturating_mul(width))
                            .ok_or_else(|| {
                                super::inverted::remap_budget::refusal("offset range overflow")
                            })?;
                        let s_end = s_pos.checked_add(width).ok_or_else(|| {
                            super::inverted::remap_budget::refusal("offset range overflow")
                        })?;
                        let e_pos = buf_off
                            .checked_add(((rel_end - 1) as u64).saturating_mul(width))
                            .ok_or_else(|| {
                                super::inverted::remap_budget::refusal("offset range overflow")
                            })?;
                        let e_end = e_pos.checked_add(width).ok_or_else(|| {
                            super::inverted::remap_budget::refusal("offset range overflow")
                        })?;
                        let s_bytes = file_reader.get_range_u64(s_pos..s_end).await?;
                        let e_bytes = file_reader.get_range_u64(e_pos..e_end).await?;
                        (
                            normalize(read_offset(&s_bytes)?),
                            normalize(read_offset(&e_bytes)?),
                        )
                    };
                    let payload_bytes =
                        usize::try_from(end_off.saturating_sub(start_off)).unwrap_or(usize::MAX);
                    let offsets_bytes = (rel_end - rel_start)
                        .saturating_add(1)
                        .saturating_mul(width as usize);
                    col_bytes = col_bytes
                        .saturating_add(payload_bytes)
                        .saturating_add(offsets_bytes)
                        .saturating_add(64);
                } else {
                    return Err(super::inverted::remap_budget::refusal(format!(
                        "FTS covering column {col_name:?} rows {overlap_start}..{overlap_end} \
                         exceed or cannot be bounded within strict memory budget {max_bytes} bytes"
                    )));
                }
                if total_bytes.saturating_add(col_bytes) > effective_max {
                    return Err(super::inverted::remap_budget::refusal(format!(
                        "FTS covering column {col_name:?} rows {}..{} require {} bytes \
                         (filter_copy={needs_filter_copy}), exceeding strict memory budget {max_bytes} bytes",
                        range.start,
                        range.end,
                        total_bytes.saturating_add(col_bytes)
                    )));
                }
            }
            page_first_row = page_end;
            if page_first_row >= range.end {
                break;
            }
        }
        total_bytes = total_bytes.saturating_add(col_bytes);
    }
    Ok(if needs_filter_copy {
        total_bytes.saturating_mul(2)
    } else {
        total_bytes
    })
}

/// Returns `true` when rewriting `src_name` from `src_store` into `dest_store`
/// crosses Lance physical file format versions (for example `V2_2`
/// constant-encoded columns rewritten into `V2_0`), where compressed source
/// bytes no longer upper-bound the destination file size.
pub(crate) fn index_file_rewrite_may_expand_encoding(
    src_store: &dyn IndexStore,
    src_name: &str,
    src_reader: Option<&dyn IndexReader>,
    dest_store: &dyn IndexStore,
) -> bool {
    let Some(dest_version) = dest_store
        .as_any()
        .downcast_ref::<LanceIndexStore>()
        .map(|s| s.format_version)
    else {
        return false;
    };
    match opened_index_file_version(src_store, src_name) {
        Some(src_version) => src_version != dest_version,
        None => {
            // Custom wrapper stores cannot be downcast to `LanceIndexStore`.
            // On `CurrentIndexReader`, `guarantees_byte_splitting()` is `true`
            // for V2.0 (and V1) and `false` for V2.1+ readers without an
            // explicit `read_batch_size_bytes` cap, so `!guarantees_byte_splitting()`
            // targeting a V2.0 destination crosses physical format versions.
            dest_version == ConcreteFileVersion::V2_0
                && src_reader.is_some_and(|r| !r.guarantees_byte_splitting())
        }
    }
}

/// Conservative physical Lance V2 file framing overhead (file footer, schema &
/// column metadata, per-page / miniblock chunk metadata, and buffer alignment)
/// added to logical payload estimates so fixed-width files just below
/// `initial_upload_size()` cannot silently cross into multipart startup while
/// ordinary high-row-count fixed-width files are not inflated per row.
pub(crate) fn lance_file_framing_overhead_bytes(
    payload_bytes: u64,
    num_rows: u64,
    num_columns: usize,
) -> u64 {
    let cols = (num_columns as u64).max(1);
    let est_pages = payload_bytes.div_ceil(1 << 20).max(1);
    let est_chunks = num_rows.div_ceil(4_096);
    65_536u64
        .saturating_add(cols.saturating_mul(4_096))
        .saturating_add(est_pages.saturating_mul(cols).saturating_mul(4_096))
        .saturating_add(est_chunks.saturating_mul(cols).saturating_mul(32))
        .saturating_add(payload_bytes / 32)
}

/// Maximum single-object upload size supported by `ObjectWriter`'s native
/// growing-part schedule (2.5 TB).
pub(crate) const MAX_GROWING_MULTIPART_OBJECT_BYTES: u64 = 2_500_000_000_000;

const UPLOAD_CAP_EXCEEDED_PREFIX: &str = "index file upload memory cap exceeded: ";

/// Returns `true` when `err` is a runtime `Error::Backpressure` triggered by
/// `BoundedCloudUploadWriter` exceeding its configured upload memory ceiling.
pub(crate) fn is_upload_cap_backpressure(err: &Error) -> bool {
    matches!(
        err,
        Error::Backpressure { message, .. } if message.starts_with(UPLOAD_CAP_EXCEEDED_PREFIX)
    )
}

/// Returns the next higher `ObjectWriter` multipart upload memory ceiling
/// strictly above `current_cap` and at most `max_cap` for a growing-part cloud
/// store, or `None` when no higher tier fits within `max_cap`.
pub(crate) fn next_growing_cloud_upload_cap(
    dest_store: &dyn IndexStore,
    current_cap: usize,
    max_cap: usize,
) -> Option<usize> {
    if current_cap >= max_cap || !index_file_write_uses_growing_cloud_parts(dest_store) {
        return None;
    }
    let initial_part = (lance_io::object_writer::initial_upload_size() as u64).max(1);
    let initial_part_usize = usize::try_from(initial_part).unwrap_or(usize::MAX);
    if current_cap < initial_part_usize {
        return Some(initial_part_usize.min(max_cap));
    }
    let effective_slots = effective_object_writer_upload_parallelism().saturating_add(1);
    for parts in 1u64..=effective_slots {
        let probe = initial_part.saturating_mul(parts);
        let bound = index_file_write_upload_bound_bytes(dest_store, Some(probe));
        if bound > current_cap {
            return (bound <= max_cap).then_some(bound);
        }
    }
    let step = 5u64 * 1024 * 1024;
    let mut covered = 0u64;
    for tier in 0u64..=100 {
        let part_size = initial_part.max((tier + 1).saturating_mul(step));
        covered = covered.saturating_add(part_size.saturating_mul(100));
        let probe = covered
            .saturating_add(1)
            .min(MAX_GROWING_MULTIPART_OBJECT_BYTES);
        let bound = index_file_write_upload_bound_bytes(dest_store, Some(probe));
        if bound > current_cap {
            return (bound <= max_cap).then_some(bound);
        }
        if covered >= MAX_GROWING_MULTIPART_OBJECT_BYTES {
            break;
        }
    }
    None
}

/// Returns `true` when `dest_store` is a non-local [`LanceIndexStore`] whose
/// writers enforce a runtime upload-memory ceiling via
/// `BoundedCloudUploadWriter`.
pub(crate) fn index_store_enforces_runtime_upload_cap(dest_store: &dyn IndexStore) -> bool {
    dest_store
        .as_any()
        .downcast_ref::<LanceIndexStore>()
        .is_some_and(|s| !storage_uses_local_writer(s.storage.as_ref()))
}

/// Computes the runtime upload memory cap for an exclusive single-file write
/// under a strict byte budget:
/// - Fail-closed unknown bounds (`estimated_upload_bound == usize::MAX`) always
///   return `None`.
/// - Stores without runtime enforcement (`LocalWriter` or opaque custom
///   `IndexStore`s) require `available_upload_headroom >= estimated_upload_bound`.
/// - Non-local `LanceIndexStore`s with runtime `BoundedCloudUploadWriter`
///   enforcement allow an exclusive attempt whenever `available_upload_headroom > 0`,
///   capping upload buffers at `available_upload_headroom` so conservative
///   framing estimates do not falsely reject compressed outputs that fit within
///   the budget while preserving hard runtime enforcement.
pub(crate) fn exclusive_runtime_upload_cap(
    dest_store: &dyn IndexStore,
    estimated_upload_bound: usize,
    available_upload_headroom: usize,
) -> Option<usize> {
    if estimated_upload_bound == usize::MAX {
        return None;
    }
    if !index_store_enforces_runtime_upload_cap(dest_store) {
        return (available_upload_headroom >= estimated_upload_bound)
            .then_some(estimated_upload_bound);
    }
    let min_attempt_cap =
        estimated_upload_bound.min(lance_io::object_writer::initial_upload_size().max(1));
    if available_upload_headroom < min_attempt_cap {
        return None;
    }
    if index_file_write_uses_growing_cloud_parts(dest_store) {
        let max_cloud_cap = index_file_write_upload_bound_bytes(
            dest_store,
            Some(MAX_GROWING_MULTIPART_OBJECT_BYTES),
        )
        .max(estimated_upload_bound);
        Some(available_upload_headroom.min(max_cloud_cap))
    } else {
        Some(available_upload_headroom.min(estimated_upload_bound))
    }
}

/// Upload-memory reservation charged during exclusive admission planning when
/// checking whether a single-file write is irreducibly over budget.
pub(crate) fn exclusive_effective_upload_reservation(
    dest_store: &dyn IndexStore,
    estimated_upload_bound: usize,
    budget_bytes: usize,
    non_upload_bytes: usize,
) -> usize {
    let headroom = budget_bytes.saturating_sub(non_upload_bytes);
    match exclusive_runtime_upload_cap(dest_store, estimated_upload_bound, headroom) {
        Some(cap) => estimated_upload_bound.min(cap),
        None => estimated_upload_bound,
    }
}

/// Returns a cloned [`IndexStore`] whose non-local [`LanceIndexStore`] writers
/// enforce a runtime `ObjectWriter` upload memory ceiling of `cap_bytes` via
/// `BoundedCloudUploadWriter`, keeping native growing multipart part sizes
/// (up to 2.5 TB) and preserving `same_backend` without cloning [`Storage`].
pub(crate) fn index_store_with_upload_memory_cap(
    store: &dyn IndexStore,
    cap_bytes: usize,
) -> Arc<dyn IndexStore> {
    if let Some(lance_store) = store.as_any().downcast_ref::<LanceIndexStore>()
        && !storage_uses_local_writer(lance_store.storage.as_ref())
    {
        let merged = lance_store
            .upload_memory_cap_bytes
            .map_or(cap_bytes, |prev| prev.min(cap_bytes));
        return Arc::new(LanceIndexStore {
            upload_memory_cap_bytes: Some(merged),
            ..lance_store.clone()
        });
    }
    store.clone_arc()
}

/// Selects the destination store and upload memory bound for an unknown-size or
/// expanding index file rewrite:
/// - `LocalWriter`: returns `256 KiB + 2 MiB` (`local_writer_memory_bound_bytes(None)`).
/// - Positively identified cloud stores (`Storage::is_cloud()`): keeps native
///   multipart settings (no forced 50 GiB / 10,000-part constant-part limit on
///   growing-part stores), sizes the initial upload memory cap from
///   `min_known_bytes` plus bounded framing/re-encoding headroom when
///   `min_known_bytes > 0` on growing-part cloud stores (which can escalate via
///   `exclusive_runtime_upload_cap` / `next_growing_cloud_upload_cap`; constant-
///   part cloud stores like Cloudflare R2 and unknown-size probes with
///   `min_known_bytes == 0` preserve the conservative `100 * initial_upload_size()`
///   probe so constant-part stores never get trapped under an un-escalatable
///   sub-part cap), and wraps `dest_store` with `index_store_with_upload_memory_cap`
///   so `ObjectWriter` can never silently grow past its reserved upload budget
///   (returning `Error::Backpressure` before allocating a larger part buffer,
///   allowing callers to retry in exclusive mode or escalate via
///   `next_growing_cloud_upload_cap`).
/// - In-memory (`memory://`, `shared-memory://`) and opaque custom `IndexStore`
///   wrappers: fail closed (`usize::MAX`).
pub(crate) fn select_unknown_size_upload_store_and_bound(
    dest_store: &dyn IndexStore,
    min_known_bytes: u64,
) -> (Arc<dyn IndexStore>, usize) {
    let Some(lance_store) = dest_store.as_any().downcast_ref::<LanceIndexStore>() else {
        return (dest_store.clone_arc(), usize::MAX);
    };
    if storage_uses_local_writer(lance_store.storage.as_ref()) {
        return (
            dest_store.clone_arc(),
            usize::try_from(local_writer_memory_bound_bytes(None)).unwrap_or(usize::MAX),
        );
    }
    if !lance_store.storage.is_cloud() {
        return (dest_store.clone_arc(), usize::MAX);
    }
    let initial_part = (lance_io::object_writer::initial_upload_size() as u64).max(1);
    let probe_bytes =
        if min_known_bytes > 0 && index_file_write_uses_growing_cloud_parts(dest_store) {
            let headroom = (min_known_bytes / 4)
                .min(initial_part)
                .saturating_add(65_536);
            min_known_bytes.saturating_add(headroom)
        } else {
            initial_part.saturating_mul(100)
        };
    let bound = index_file_write_upload_bound_bytes(dest_store, Some(probe_bytes));
    let bounded = index_store_with_upload_memory_cap(dest_store, bound);
    (bounded, bound)
}

/// Selects the destination store and exact upload memory bound for rewriting
/// `src_name` from `src_store` into `dest_store`:
/// - When the output size is bounded (known `effective` bytes plus physical
///   Lance framing overhead): charges `index_file_write_upload_bound_bytes`
///   and wraps non-local `LanceIndexStore`s with `index_store_with_upload_memory_cap`
///   as a runtime guard against unexpected boundary crossings.
/// - When the output size is unbounded (`format_may_expand` or `None` page
///   metadata bound, such as V2.2 LZ4 `Variable` dictionaries): delegates to
///   `select_unknown_size_upload_store_and_bound` (growing parts + runtime cap
///   on cloud stores, `256 KiB + 2 MiB` on local, fail-closed `usize::MAX` on
///   in-memory/opaque stores).
pub(crate) fn select_rewrite_upload_store_and_bound(
    src_store: &dyn IndexStore,
    src_name: &str,
    src_reader: Option<&dyn IndexReader>,
    dest_store: &dyn IndexStore,
    known_file_bytes: Option<u64>,
    format_may_expand: bool,
) -> (Arc<dyn IndexStore>, usize) {
    let summary = src_store
        .as_any()
        .downcast_ref::<LanceIndexStore>()
        .and_then(|s| {
            s.opened_file_metadata
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(src_name)
                .cloned()
        });
    if format_may_expand
        || index_file_rewrite_may_expand_encoding(src_store, src_name, src_reader, dest_store)
    {
        let min_known = known_file_bytes.unwrap_or(0).max(
            summary
                .and_then(|s| s.rewrite_output_bound_bytes)
                .unwrap_or(0),
        );
        return select_unknown_size_upload_store_and_bound(dest_store, min_known);
    }
    if let Some(summary) = summary {
        return match summary.rewrite_output_bound_bytes {
            Some(meta_bound) => {
                let framed_meta = meta_bound.saturating_add(lance_file_framing_overhead_bytes(
                    meta_bound,
                    src_reader.map_or(0, |r| r.num_rows() as u64),
                    src_reader.map_or(4, |r| r.schema().fields.len()),
                ));
                let effective = if index_file_write_uses_growing_cloud_parts(dest_store)
                    && let Some(k) = known_file_bytes
                    && k > 0
                {
                    let expected = k
                        .saturating_add((k / 16).min(256 << 10))
                        .saturating_add(65_536);
                    expected.min(framed_meta).max(k)
                } else {
                    known_file_bytes
                        .map(|k| k.max(framed_meta))
                        .unwrap_or(framed_meta)
                };
                let bound = index_file_write_upload_bound_bytes(dest_store, Some(effective));
                (index_store_with_upload_memory_cap(dest_store, bound), bound)
            }
            None => select_unknown_size_upload_store_and_bound(
                dest_store,
                known_file_bytes.unwrap_or(0),
            ),
        };
    }
    let framed_known = known_file_bytes.map(|k| {
        k.saturating_add(lance_file_framing_overhead_bytes(
            k,
            src_reader.map_or(0, |r| r.num_rows() as u64),
            src_reader.map_or(4, |r| r.schema().fields.len()),
        ))
    });
    let bound = index_file_write_upload_bound_bytes(dest_store, framed_known);
    let store = if bound < usize::MAX {
        index_store_with_upload_memory_cap(dest_store, bound)
    } else {
        dest_store.clone_arc()
    };
    (store, bound)
}

/// Upper bound on destination upload buffer memory when rewriting `src_name`
/// from `src_store` into `dest_store`, accounting for both cross-version format
/// changes and same-version page expansion (e.g. V2.2 `ConstantLayout` pages
/// expanding across smaller destination writer caches, or LZ4/Zstd variable-width
/// dictionary pages whose exact re-encoded output size is not known up front).
#[cfg(test)]
pub(crate) fn index_file_rewrite_upload_bound_bytes(
    src_store: &dyn IndexStore,
    src_name: &str,
    src_reader: Option<&dyn IndexReader>,
    dest_store: &dyn IndexStore,
    known_file_bytes: Option<u64>,
    format_may_expand: bool,
) -> usize {
    if format_may_expand
        || index_file_rewrite_may_expand_encoding(src_store, src_name, src_reader, dest_store)
    {
        return index_file_write_unknown_size_upload_bound_bytes(dest_store);
    }
    if let Some(summary) = src_store
        .as_any()
        .downcast_ref::<LanceIndexStore>()
        .and_then(|s| {
            s.opened_file_metadata
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(src_name)
                .cloned()
        })
    {
        return match summary.rewrite_output_bound_bytes {
            Some(meta_bound) => {
                let effective = known_file_bytes
                    .map(|k| k.max(meta_bound))
                    .unwrap_or(meta_bound);
                index_file_write_upload_bound_bytes(dest_store, Some(effective))
            }
            None => index_file_write_unknown_size_upload_bound_bytes(dest_store),
        };
    }
    index_file_write_upload_bound_bytes(dest_store, known_file_bytes)
}

/// Returns `true` when writing an index file to `dest_store` uses
/// `LocalWriter` (`256 KiB` `BufWriter` + up to `2 MiB` Tokio `File` buffer)
/// rather than `ObjectWriter`.
pub(crate) fn index_file_write_uses_local_writer(dest_store: &dyn IndexStore) -> bool {
    dest_store
        .as_any()
        .downcast_ref::<LanceIndexStore>()
        .is_some_and(|s| storage_uses_local_writer(s.storage.as_ref()))
}

/// Returns `true` when writing an index file to `dest_store` uses a cloud
/// `ObjectWriter` with growing multipart upload parts (S3/GCS/Azure default).
pub(crate) fn index_file_write_uses_growing_cloud_parts(dest_store: &dyn IndexStore) -> bool {
    dest_store
        .as_any()
        .downcast_ref::<LanceIndexStore>()
        .is_some_and(|s| s.storage.is_cloud() && !s.storage.use_constant_size_upload_parts)
}

/// Returns `true` when `copy_index_file_to` from `src_store` to `dest_store`
/// executes `std::fs::copy` directly on local paths without user-space
/// streaming buffers.
pub(crate) fn index_file_copy_uses_native_local_copy(
    src_store: &dyn IndexStore,
    dest_store: &dyn IndexStore,
) -> bool {
    let (Some(src_lance), Some(dest_lance)) = (
        src_store.as_any().downcast_ref::<LanceIndexStore>(),
        dest_store.as_any().downcast_ref::<LanceIndexStore>(),
    ) else {
        return false;
    };
    let src = &src_lance.storage;
    let dest = &dest_lance.storage;
    src.has_direct_local_paths()
        && dest.has_direct_local_paths()
        && dest.native_initial_manifest_fsync() == Some(false)
}

/// Computes `(write_loop_peak, complete_peak)` for an `ObjectWriter` writing
/// `file_size` bytes to `dest` with `effective_parallelism` in-flight parts.
///
/// - When `single_write_chunk` is `Some(read_chunk)` and `file_size <= read_chunk`,
///   single-PUT `ObjectWriter` allocates `file_size` once; otherwise incremental
///   page writes may double the staging `Vec` up to `min(2 * file_size, initial_part)`.
/// - On in-memory stores (`memory://`, `shared-memory://`), `InMemoryUpload`
///   retains every submitted part's backing capacity (up to `file_size + part_size_upper`
///   when the final part buffer retains full `part_size` capacity or an empty
///   staging buffer remains allocated), then allocates a second contiguous
///   `file_size` buffer during `complete()` (`2 * file_size + part_size_upper`).
fn object_writer_upload_peaks(
    dest: Option<&Storage>,
    file_size: u64,
    single_write_chunk: Option<u64>,
    effective_parallelism: u64,
) -> (u64, u64) {
    if file_size == 0 {
        return (0, 0);
    }
    let initial_part = (lance_io::object_writer::initial_upload_size() as u64).max(1);
    if file_size < initial_part {
        let single_put = match single_write_chunk {
            Some(chunk) if file_size <= chunk => file_size,
            _ => file_size.saturating_mul(2).min(initial_part),
        };
        return (single_put, single_put);
    }
    let full_upload_bound = match dest {
        Some(obj) => obj.upload_memory_bound_bytes(file_size),
        None => lance_io::object_writer::upload_memory_bound_bytes(file_size, false),
    };
    let configured_slots = (lance_io::object_writer::max_upload_parallelism() as u64)
        .saturating_add(1)
        .max(1);
    let part_size_upper = full_upload_bound.div_ceil(configured_slots);
    let effective_slots = effective_parallelism.saturating_add(1).max(1);
    let effective_upload_bound = part_size_upper.saturating_mul(effective_slots);
    let max_buffers_needed = (file_size / initial_part).saturating_add(1);
    let standard_peak = max_buffers_needed
        .saturating_mul(part_size_upper)
        .min(effective_upload_bound);
    let is_in_memory = dest.is_some_and(is_in_memory_storage);
    if is_in_memory {
        let retained_parts_cap = file_size.saturating_add(part_size_upper);
        let write_loop_peak = standard_peak.max(retained_parts_cap);
        let complete_peak = retained_parts_cap.saturating_add(file_size);
        (write_loop_peak, complete_peak)
    } else {
        (standard_peak, standard_peak)
    }
}

/// Upper bound on destination writer / upload buffer memory held while writing
/// a single index file of approximately `output_size_bytes` to `dest_store`.
pub(crate) fn index_file_write_upload_bound_bytes(
    dest_store: &dyn IndexStore,
    output_size_bytes: Option<u64>,
) -> usize {
    let dest_obj = dest_store
        .as_any()
        .downcast_ref::<LanceIndexStore>()
        .map(|s| s.storage.as_ref());
    if dest_obj.is_some_and(storage_uses_local_writer) {
        return usize::try_from(local_writer_memory_bound_bytes(output_size_bytes))
            .unwrap_or(usize::MAX);
    }
    let Some(file_size) = output_size_bytes else {
        return usize::MAX;
    };
    let (write_peak, complete_peak) = object_writer_upload_peaks(
        dest_obj,
        file_size,
        None,
        effective_object_writer_upload_parallelism(),
    );
    usize::try_from(write_peak.max(complete_peak)).unwrap_or(usize::MAX)
}

/// Upper bound on destination writer / upload buffer memory when writing an
/// index file whose exact output byte size is unknown up front (for example,
/// `docs.lance` with variable-width covering columns, cross-version rewrites,
/// or LZ4/Zstd variable-width dictionary pages in V2.2 `invert.lance`).
///
/// - Local stores (`LocalWriter`) stay bounded to `256 KiB + 2 MiB`.
/// - Positively identified cloud stores (`Storage::is_cloud()`) with either
///   constant multipart part sizes (`use_constant_size_upload_parts == true`)
///   or an explicit runtime `upload_memory_cap_bytes` enforced by
///   `BoundedCloudUploadWriter` return their exact enforced ceiling.
/// - All other stores (unbounded growing-part cloud stores without a runtime
///   cap, in-memory `memory://` / `shared-memory://`, or opaque custom
///   `IndexStore` wrappers) fail closed (`usize::MAX`).
#[cfg(test)]
pub(crate) fn index_file_write_unknown_size_upload_bound_bytes(
    dest_store: &dyn IndexStore,
) -> usize {
    let Some(lance_store) = dest_store.as_any().downcast_ref::<LanceIndexStore>() else {
        return usize::MAX;
    };
    let dest_obj = lance_store.storage.as_ref();
    if storage_uses_local_writer(dest_obj) {
        return usize::try_from(local_writer_memory_bound_bytes(None)).unwrap_or(usize::MAX);
    }
    if !dest_obj.is_cloud() {
        return usize::MAX;
    }
    if dest_obj.use_constant_size_upload_parts {
        let initial_part = (lance_io::object_writer::initial_upload_size() as u64).max(1);
        let effective_slots = effective_object_writer_upload_parallelism()
            .saturating_add(1)
            .max(1);
        let const_bound =
            usize::try_from(initial_part.saturating_mul(effective_slots)).unwrap_or(usize::MAX);
        return lance_store
            .upload_memory_cap_bytes
            .map_or(const_bound, |cap| cap.min(const_bound));
    }
    lance_store.upload_memory_cap_bytes.unwrap_or(usize::MAX)
}

/// Upper bound on user-space memory held during a single `copy_index_file_to`
/// of `file_size_bytes` from `src_store` to `dest_store`.
///
/// Mirrors `Storage::copy_bulk`, `copy_via_stream_inner`, `create_with_diagnostics`,
/// `LocalWriter` (including Tokio's 2 MiB `fs::File` copy buffer),
/// `ObjectWriter::new` / `poll_write` (including constrained-cgroup upload
/// parallelism capping), and `InMemoryUpload`:
/// - Native local-to-local copies without `local_fsync` use `std::fs::copy`
///   with negligible user-space buffering (`0`).
/// - Same-client cloud copies with `LANCE_IO_SERVER_SIDE_COPY_ENABLED` enabled
///   and a file within the destination backend's copy limit use server-side
///   copy without streaming buffers (`0`).
/// - Durable local copies (`local_fsync = true`, `LocalIo::Direct`) stream into
///   `LocalWriter` (`256 KiB` `BufWriter` + `min(file_size, 2 MiB)` Tokio
///   `fs::File` copy buffer) instead of `ObjectWriter` multipart buffers.
/// - Remote / `ObjectWriter` copies hold up to two overlapped `max_iop_size`
///   read chunks (`min(file_size, 2 * read_chunk)`) plus `ObjectWriter` buffers
///   (and on `memory://` / `shared-memory://`, all retained multipart part
///   capacity plus the `complete()` assembly buffer `2 * file_size + part_size`).
/// - Unknown file sizes on streaming stores fail closed (`usize::MAX`).
pub(crate) fn index_file_copy_memory_bound_bytes(
    src_store: &dyn IndexStore,
    dest_store: &dyn IndexStore,
    file_size_bytes: Option<u64>,
) -> usize {
    index_file_copy_bound(
        src_store,
        dest_store,
        file_size_bytes,
        effective_object_writer_upload_parallelism(),
        None,
        false,
    )
}

pub(crate) fn admitted_index_file_copy_memory_bound_bytes(
    src_store: &dyn IndexStore,
    dest_store: &dyn IndexStore,
    file_size_bytes: Option<u64>,
) -> usize {
    index_file_copy_bound(
        src_store,
        dest_store,
        file_size_bytes,
        effective_object_writer_upload_parallelism(),
        None,
        true,
    )
}

#[cfg(test)]
pub(crate) fn index_file_copy_memory_bound_bytes_with_policy(
    src_store: &dyn IndexStore,
    dest_store: &dyn IndexStore,
    file_size_bytes: Option<u64>,
    effective_upload_parallelism: u64,
    server_side_copy_enabled: bool,
) -> usize {
    index_file_copy_bound(
        src_store,
        dest_store,
        file_size_bytes,
        effective_upload_parallelism,
        Some(server_side_copy_enabled),
        false,
    )
}

fn index_file_copy_bound(
    src_store: &dyn IndexStore,
    dest_store: &dyn IndexStore,
    file_size_bytes: Option<u64>,
    effective_upload_parallelism: u64,
    server_side_copy_enabled: Option<bool>,
    admitted: bool,
) -> usize {
    if index_file_copy_uses_native_local_copy(src_store, dest_store) {
        return 0;
    }
    let Some(file_size) = file_size_bytes else {
        return usize::MAX;
    };
    let src_obj = src_store
        .as_any()
        .downcast_ref::<LanceIndexStore>()
        .map(|s| s.storage.as_ref());
    let dest_obj = dest_store
        .as_any()
        .downcast_ref::<LanceIndexStore>()
        .map(|s| s.storage.as_ref());
    let (read_peak, write_chunk) = match src_obj {
        Some(source) => match source.bulk_copy_read_plan(
            dest_obj,
            file_size,
            server_side_copy_enabled,
            admitted,
        ) {
            Some(plan) => plan,
            None => return 0,
        },
        None => {
            let chunk = (*lance_io::storage::DEFAULT_MAX_IOP_SIZE).max(1);
            (file_size.min(chunk.saturating_mul(2)), Some(chunk))
        }
    };
    if dest_obj.is_some_and(storage_uses_local_writer) {
        return usize::try_from(
            read_peak.saturating_add(local_writer_memory_bound_bytes(Some(file_size))),
        )
        .unwrap_or(usize::MAX);
    }
    let (write_peak, complete_peak) = object_writer_upload_peaks(
        dest_obj,
        file_size,
        write_chunk,
        effective_upload_parallelism,
    );
    let total_peak = read_peak.saturating_add(write_peak).max(complete_peak);
    usize::try_from(total_peak).unwrap_or(usize::MAX)
}

type PrefetchPermitEntry = (lance_io::storage::BackendIdentity, Weak<Semaphore>);

pub(super) fn prefetch_permits_for(store: &Storage) -> Arc<Semaphore> {
    static REGISTRY: OnceLock<Mutex<HashMap<usize, Vec<PrefetchPermitEntry>>>> = OnceLock::new();
    let identity = store.backend_identity();
    let addr = identity.addr();
    let mut map = REGISTRY
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    if map.len() > 64 {
        map.retain(|_, entries| {
            entries.retain(|(os, sem)| os.is_alive() && sem.strong_count() > 0);
            !entries.is_empty()
        });
    }

    let entries = map.entry(addr).or_default();
    let mut found = None;
    entries.retain(|(weak_os, weak_sem)| {
        if !weak_os.is_alive() {
            return false;
        }
        let Some(live_sem) = weak_sem.upgrade() else {
            return false;
        };
        if weak_os.ptr_eq(&identity) {
            found = Some(live_sem);
        }
        true
    });

    if let Some(sem) = found {
        return sem;
    }

    let sem = Arc::new(Semaphore::new(1));
    entries.push((identity, Arc::downgrade(&sem)));
    sem
}

impl DeepSizeOf for LanceIndexStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // Exclude the shared, session-scoped `metadata_cache` (accounted once by
        // `Session::deep_size_of_children`): it is not this store's own footprint, and
        // sizing it here makes every opened index that holds a store report the whole
        // cache as its own bytes — inflating and N-times double-counting it.
        self.storage.deep_size_of_children(context)
            + self.index_dir.as_ref().deep_size_of_children(context)
    }
}

mod covering;
pub use covering::{BufferedIndexColumn, CoveringFile};

impl LanceIndexStore {
    /// Bind the dataset projection used when an inverted builder writes documents.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_index::scalar::lance_format::{FtsDocumentColumns, LanceIndexStore};
    /// # fn destination(store: LanceIndexStore, columns: Arc<dyn FtsDocumentColumns>) -> LanceIndexStore {
    /// store.with_fts_document_columns(columns)
    /// # }
    /// ```
    pub fn with_fts_document_columns(mut self, columns: Arc<dyn FtsDocumentColumns>) -> Self {
        self.fts_document_columns = Some(columns);
        self
    }

    pub(super) fn with_read_batch_size_bytes(mut self, bytes: u64) -> Self {
        self.read_batch_size_bytes = Some(bytes);
        self
    }

    pub(crate) fn fts_document_columns(&self) -> Option<(&dyn FtsDocumentColumns, Option<u64>)> {
        Some((
            self.fts_document_columns.as_deref()?,
            self.fts_document_batch_bytes,
        ))
    }

    /// Lifetime-safe storage binding identity for independently cached index payloads:
    /// matches `is_same_storage_binding` (`Arc::ptr_eq(&storage) && index_dir == index_dir`)
    /// while returning a `Weak<Storage>` guard that reserves the `ArcInner` address against
    /// allocator reuse (ABA) for as long as the cached value remains resident.
    pub(crate) fn cache_binding_identity(&self) -> (usize, std::sync::Weak<Storage>, String) {
        (
            Arc::as_ptr(&self.storage) as usize,
            Arc::downgrade(&self.storage),
            self.index_dir.to_string(),
        )
    }

    /// Create a new index store at the given directory
    pub fn new(storage: Arc<Storage>, index_dir: Path, metadata_cache: Arc<LanceCache>) -> Self {
        Self::with_format_version(
            storage,
            index_dir,
            metadata_cache,
            ConcreteFileVersion::V2_0,
        )
    }

    /// Derive the physical-store-scoped metadata cache unconditionally so
    /// capacity changes (e.g. `QuickCache::resize(0 -> N)`) never expose an
    /// unscoped namespace across distinct endpoints or unverified stores.
    fn scope_metadata_cache(storage: &Storage, caller: &Arc<LanceCache>) -> Arc<LanceCache> {
        match storage.physical_store_id() {
            Some(store_id) => Arc::new(caller.with_key_prefix(&format!("phys/{store_id}"))),
            None => Arc::new(LanceCache::no_cache()),
        }
    }

    #[cfg(test)]
    pub(crate) fn scoped_metadata_cache(&self) -> &LanceCache {
        self.scoped_metadata_cache.as_ref()
    }

    /// Create a new index store at the given directory with a specific format version
    pub fn with_format_version(
        storage: Arc<Storage>,
        index_dir: Path,
        metadata_cache: Arc<LanceCache>,
        format_version: ConcreteFileVersion,
    ) -> Self {
        let scoped_metadata_cache = Self::scope_metadata_cache(&storage, &metadata_cache);
        Self {
            storage,
            index_dir,
            caller_metadata_cache: metadata_cache,
            scoped_metadata_cache,
            scheduler: Arc::default(),
            file_sizes: Arc::default(),
            file_metadata_sizes: Arc::default(),
            written_metadata_sizes: Arc::default(),
            opened_file_metadata: Arc::default(),
            format_version,
            io_priority: 0,
            has_custom_io_budget: false,
            payload_read_budget: None,
            admitted_file_roster: None,
            write_buffer_size: None,
            read_batch_size_bytes: None,
            fts_document_columns: None,
            fts_document_batch_bytes: None,
            upload_memory_cap_bytes: None,
        }
    }

    fn scheduler(&self) -> &Arc<ScanScheduler> {
        // Cache hits can bind a store without opening a file. Start the
        // request's scheduler only when an operation actually needs it.
        self.scheduler.get_or_init(|| {
            ScanScheduler::new(
                self.storage.clone(),
                SchedulerConfig::max_bandwidth(&self.storage),
            )
        })
    }

    /// Return whether this store has the default request-free binding for
    /// `(storage, index_dir, metadata_cache, format_version)` so a warm cached
    /// index can be reused before constructing a new [`LanceIndexStore`].
    pub(crate) fn matches_warm_cache_binding(
        &self,
        storage: &Arc<Storage>,
        index_dir: &Path,
        metadata_cache: &LanceCache,
        format_version: ConcreteFileVersion,
    ) -> bool {
        self.payload_read_budget.is_none()
            && !self.has_custom_io_budget
            && self.io_priority == 0
            && self.admitted_file_roster.is_none()
            && self.upload_memory_cap_bytes.is_none()
            && Arc::ptr_eq(&self.storage, storage)
            && self.index_dir == *index_dir
            && self.format_version == format_version
            && self
                .caller_metadata_cache
                .matches_child_handle(metadata_cache, index_dir.as_ref())
    }

    /// Open another index directory on the same backend and read scheduler.
    /// Supply the new directory's metadata cache and set its file sizes with
    /// [`Self::with_file_sizes`].
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_core::cache::LanceCache;
    /// # use lance_index::scalar::lance_format::LanceIndexStore;
    /// # use lance_io::storage::Storage;
    /// # use lance_io::storage::Path;
    /// # async fn example() {
    /// let store = Arc::new(Storage::memory());
    /// let segment = LanceIndexStore::new(
    ///     store, Path::from("segment-1"), Arc::new(LanceCache::no_cache()),
    /// );
    /// let _other = segment.for_index_dir(
    ///     Path::from("segment-2"), Arc::new(LanceCache::no_cache()),
    /// );
    /// # }
    /// ```
    pub fn for_index_dir(&self, index_dir: Path, metadata_cache: Arc<LanceCache>) -> Self {
        let (caller_metadata_cache, scoped_metadata_cache) = if self.payload_read_budget.is_some() {
            (
                self.caller_metadata_cache.clone(),
                self.scoped_metadata_cache.clone(),
            )
        } else {
            let scoped = Self::scope_metadata_cache(&self.storage, &metadata_cache);
            (metadata_cache, scoped)
        };
        Self {
            index_dir,
            caller_metadata_cache,
            scoped_metadata_cache,
            file_sizes: Arc::default(),
            file_metadata_sizes: Arc::default(),
            admitted_file_roster: None,
            written_metadata_sizes: Arc::default(),
            opened_file_metadata: Arc::default(),
            ..self.clone()
        }
    }

    /// Set cached file sizes to avoid HEAD calls when opening files.
    ///
    /// The map should contain relative paths (e.g., "index.idx") as keys
    /// and file sizes in bytes as values.
    pub fn with_file_sizes(mut self, file_sizes: HashMap<String, u64>) -> Self {
        self.file_sizes = Arc::new(file_sizes);
        self
    }

    /// Set persisted Lance file metadata tail size hints (`filename -> metadata_size_bytes`)
    /// so cold opens can expand their initial tail read to fetch metadata in one request.
    pub fn with_file_metadata_sizes(mut self, file_metadata_sizes: HashMap<String, u64>) -> Self {
        self.file_metadata_sizes = Arc::new(file_metadata_sizes);
        self
    }

    /// Bind this index store's file reads to a caller-supplied [`ScanScheduler`]
    /// so index reads share the caller's request concurrency and read-ahead budgets.
    #[doc(hidden)]
    pub fn with_scheduler(mut self, scheduler: Arc<ScanScheduler>) -> Self {
        self.scheduler = Arc::new(OnceLock::from(scheduler));
        self.has_custom_io_budget = true;
        self
    }

    /// Bind the physical reads of a request-owned index store to a caller's
    /// payload budget. Metadata parsing and decoding require separate
    /// admission by the caller.
    #[doc(hidden)]
    pub fn with_payload_read_budget(mut self, budget: Arc<dyn PayloadReadBudget>) -> Self {
        let scheduler = self.scheduler();
        if scheduler.uses_lite_scheduler() {
            // Only the standard queue admits payload reads, so a store whose
            // backend prefers the lite queue reads budgeted payloads through
            // a standard one with the same read-ahead budget.
            self.scheduler = Arc::new(OnceLock::from(ScanScheduler::new(
                self.storage.clone(),
                SchedulerConfig {
                    use_lite_scheduler: Some(false),
                    ..SchedulerConfig::new(scheduler.io_buffer_size())
                },
            )));
        }
        self.payload_read_budget = Some(budget);
        let no_cache = Arc::new(LanceCache::no_cache());
        self.caller_metadata_cache = no_cache.clone();
        self.scoped_metadata_cache = no_cache;
        self
    }

    /// Retain the caller's reservation for this store's file-size maps.
    #[doc(hidden)]
    pub fn with_admitted_file_roster(mut self, memory: MemoryReservation) -> Self {
        self.admitted_file_roster = Some(Arc::new(memory));
        self
    }

    /// Convert scalar [`IndexFile`] entries to manifest [`lance_table::format::IndexFile`]
    /// entries, attaching exact `file_metadata_size_bytes` recorded by this store whenever
    /// both relative path and byte size match.
    pub fn enrich_table_index_files(
        &self,
        files: Vec<IndexFile>,
    ) -> Vec<lance_table::format::IndexFile> {
        let written = self
            .written_metadata_sizes
            .lock()
            .expect("written_metadata_sizes lock poisoned");
        files
            .into_iter()
            .map(|f| {
                let file_metadata_size_bytes = written
                    .get(&f.path)
                    .and_then(|entry| *entry)
                    .filter(|&(size_bytes, _)| size_bytes == f.size_bytes)
                    .map(|(_, meta_size)| meta_size);
                lance_table::format::IndexFile {
                    path: f.path,
                    size_bytes: f.size_bytes,
                    file_metadata_size_bytes,
                }
            })
            .collect()
    }

    /// Look up a validated `file_metadata_size_bytes` hint for `name` whose recorded file
    /// length matches `actual_size`. Tombstoned entries (`Some(None)`) block fallback to
    /// inherited manifest hints after an unverified overwrite, rename, or delete.
    fn lookup_verified_metadata_size(&self, name: &str, actual_size: u64) -> Option<NonZero<u64>> {
        let written_entry = {
            let written = self
                .written_metadata_sizes
                .lock()
                .expect("written_metadata_sizes lock poisoned");
            written.get(name).copied()
        };
        let candidate = match written_entry {
            Some(Some((recorded_size, meta_size))) => {
                (recorded_size == actual_size).then_some(meta_size)?
            }
            Some(None) => return None,
            None => {
                let recorded_size = self.file_sizes.get(name).copied()?;
                if recorded_size != actual_size {
                    return None;
                }
                self.file_metadata_sizes
                    .get(name)
                    .copied()
                    .and_then(NonZero::new)?
            }
        };
        (candidate.get() >= FOOTER_LEN as u64 && candidate.get() <= actual_size)
            .then_some(candidate)
    }

    /// Expand an open-time metadata read window when a valid persisted hint exceeds the
    /// scheduler's default read size and fits inside its byte budget. Never shrinks the
    /// default window so pre-descriptor global buffers stay retained in the initial GET.
    fn validated_metadata_read_size(
        &self,
        name: &str,
        file_size: u64,
        default_read_size: usize,
        io_buffer_size: u64,
    ) -> Option<usize> {
        let meta_size = {
            let written = self
                .written_metadata_sizes
                .lock()
                .expect("written_metadata_sizes lock poisoned");
            match written.get(name).copied() {
                Some(Some((recorded_size, meta_size))) => {
                    (recorded_size == file_size).then_some(meta_size.get())?
                }
                Some(None) => return None,
                None => self.file_metadata_sizes.get(name).copied()?,
            }
        };
        if meta_size < FOOTER_LEN as u64 || meta_size > file_size {
            return None;
        }
        if io_buffer_size > 0 && meta_size > io_buffer_size {
            return None;
        }
        let read_size = usize::try_from(meta_size).ok()?;
        (read_size > default_read_size).then_some(read_size)
    }

    /// The base I/O priority all this store's requests are submitted at.
    pub fn io_priority(&self) -> u64 {
        self.io_priority
    }

    /// Prepare a document file for projected point reads or a budgeted column fill.
    pub async fn open_covering_file(&self, name: &str, size: u64) -> Result<CoveringFile> {
        let path = self.index_file_path(name)?;
        let (file, metadata) = self.covering_file_metadata(name, &path, size).await?;
        Ok(CoveringFile {
            path,
            file,
            metadata,
            scheduler: self.scheduler().clone(),
        })
    }

    /// Reuse the scorer's decoded metadata for a memory-limited projection.
    /// A cache miss leaves materialization to the dataset reader. A cache hit
    /// needs only a size check before individual admitted ranges can be read.
    ///
    /// ```
    /// # use lance_index::scalar::lance_format::LanceIndexStore;
    /// # async fn example(store: &LanceIndexStore, size: u64) -> lance_core::Result<()> {
    /// if let Some(file) = store.open_covering_file_from_cache("part_0_docs.lance", size).await? {
    ///     let points = file.points();
    ///     let id = points.column_index("id")?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn open_covering_file_from_cache(
        &self,
        name: &str,
        size: u64,
    ) -> Result<Option<CoveringFile>> {
        let path = self.index_file_path(name)?;
        let Some(metadata) = self
            .scoped_metadata_cache
            .get_resident_with_key(&IndexFileMetadataKey { path: &path })
            .await
        else {
            return Ok(None);
        };
        let file = self
            .scheduler()
            .open_file_for_ranges(&path)
            .await?
            .with_priority(self.io_priority);
        let actual_size = file.reader().size_u64().await?;
        if size != 0 && actual_size != size {
            return Err(Error::invalid_input(format!(
                "object at '{path}' has {actual_size} bytes, checkpoint expects {size}"
            )));
        }
        if metadata.file_size() != actual_size {
            return Err(Error::corrupt_file(
                path,
                "index file length disagrees with cached metadata",
            ));
        }
        Ok(Some(CoveringFile {
            path,
            file,
            metadata,
            scheduler: self.scheduler().clone(),
        }))
    }

    async fn covering_file_metadata(
        &self,
        name: &str,
        path: &Path,
        size: u64,
    ) -> Result<(FileScheduler, Arc<CachedFileMetadata>)> {
        // The inventory is an admission hint. Validate it against storage before
        // deriving any byte ranges or allocations from it, including on cache hits
        // for the footer. Small-file GETs validate the length before reading the body.
        let reader = if size == 0 {
            self.storage.open(path).await?
        } else {
            self.storage.open_with_expected_size(path, size).await?
        };
        let actual_size = reader.size_u64().await?;
        let file = self
            .scheduler()
            .open_reader(reader.into())
            .with_priority(self.io_priority);
        let metadata_file = if let Some(read_size) = self.validated_metadata_read_size(
            name,
            actual_size,
            file.metadata_read_size(),
            file.io_buffer_size(),
        ) {
            file.with_metadata_read_size(read_size)?
        } else {
            file.clone()
        };
        let metadata = self
            .scoped_metadata_cache
            .get_or_insert_with_key(IndexFileMetadataKey { path }, || {
                CurrentFileReader::read_all_metadata(&metadata_file)
            })
            .await?;
        if metadata.file_size() != actual_size {
            return Err(Error::corrupt_file(
                path.clone(),
                "index file length disagrees with cached metadata",
            ));
        }
        Ok((file, metadata))
    }

    fn index_file_path(&self, name: &str) -> Result<Path> {
        let relative_path = Path::parse(name).map_err(|err| {
            Error::invalid_input(format!("invalid index file path {name:?}: {err}"))
        })?;
        if self.index_dir.is_root() {
            return Ok(relative_path);
        }
        if relative_path.is_root() {
            return Ok(self.index_dir.clone());
        }
        Path::parse(format!(
            "{}/{}",
            self.index_dir.as_ref(),
            relative_path.as_ref()
        ))
        .map_err(|err| Error::invalid_input(format!("invalid index file path {name:?}: {err}")))
    }
}

/// Wraps a non-local `lance_io::traits::Writer` (`ObjectWriter`) and enforces a
/// hard runtime ceiling on its worst-case multipart upload buffer footprint
/// before forwarding bytes, preserving native growing part sizes (up to 2.5 TB)
/// while guaranteeing `ObjectWriter` can never allocate past `cap_bytes`.
struct BoundedCloudUploadWriter {
    path: String,
    inner: Box<dyn lance_io::traits::Writer>,
    storage: Arc<Storage>,
    bytes_written: u64,
    cap_bytes: usize,
    effective_parallelism: u64,
    exceeded: Arc<Mutex<Option<String>>>,
}

impl BoundedCloudUploadWriter {
    fn exceeded_message(&self) -> Option<String> {
        self.exceeded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn record_exceeded(&self, msg: String) -> std::io::Error {
        let mut slot = self.exceeded.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(msg.clone());
        }
        std::io::Error::other(msg)
    }
}

impl tokio::io::AsyncWrite for BoundedCloudUploadWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        if let Some(msg) = self.exceeded_message() {
            return std::task::Poll::Ready(Err(std::io::Error::other(msg)));
        }
        let next_total = self.bytes_written.saturating_add(buf.len() as u64);
        let (write_peak, complete_peak) = object_writer_upload_peaks(
            Some(self.storage.as_ref()),
            next_total,
            None,
            self.effective_parallelism,
        );
        let next_peak = usize::try_from(write_peak.max(complete_peak)).unwrap_or(usize::MAX);
        if next_peak > self.cap_bytes {
            let msg = format!(
                "{UPLOAD_CAP_EXCEEDED_PREFIX}upload to {} requires {} upload buffer bytes at {} bytes written, \
                 exceeding strict upload memory cap {} bytes",
                self.path, next_peak, next_total, self.cap_bytes
            );
            return std::task::Poll::Ready(Err(self.record_exceeded(msg)));
        }
        match Pin::new(&mut self.inner).poll_write(cx, buf) {
            std::task::Poll::Ready(Ok(written)) => {
                self.bytes_written = self.bytes_written.saturating_add(written as u64);
                std::task::Poll::Ready(Ok(written))
            }
            other => other,
        }
    }

    fn poll_flush(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        if let Some(msg) = self.exceeded_message() {
            return std::task::Poll::Ready(Err(std::io::Error::other(msg)));
        }
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        if let Some(msg) = self.exceeded_message() {
            return std::task::Poll::Ready(Err(std::io::Error::other(msg)));
        }
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

#[async_trait]
impl lance_io::traits::Writer for BoundedCloudUploadWriter {
    async fn tell(&mut self) -> Result<usize> {
        self.inner.tell().await
    }

    async fn shutdown(&mut self) -> Result<lance_io::object_writer::WriteResult> {
        if let Some(msg) = self.exceeded_message() {
            return Err(Error::backpressure(msg));
        }
        self.inner.shutdown().await
    }

    fn needs_batch_flush(&self) -> bool {
        self.inner.needs_batch_flush()
    }
}

struct LanceIndexWriter {
    path: String,
    inner: current_writer::FileWriter,
    written_metadata_sizes: WrittenMetadataSizes,
    upload_cap_exceeded: Option<Arc<Mutex<Option<String>>>>,
    remap_budget_active: bool,
}

impl LanceIndexWriter {
    fn map_upload_cap_error(&self, err: Error) -> Error {
        if let Some(msg) = self
            .upload_cap_exceeded
            .as_ref()
            .and_then(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).clone())
        {
            if self.remap_budget_active {
                return super::inverted::remap_budget::upload_refusal(msg);
            }
            return Error::backpressure(msg);
        }
        err
    }
}

#[async_trait]
impl IndexWriter for LanceIndexWriter {
    async fn write_record_batch(&mut self, batch: RecordBatch) -> Result<u64> {
        let offset = self
            .inner
            .tell()
            .await
            .map_err(|err| self.map_upload_cap_error(err))?;
        self.inner
            .write_batch(&batch)
            .await
            .map_err(|err| self.map_upload_cap_error(err))?;
        Ok(offset)
    }

    async fn add_global_buffer(&mut self, data: Bytes) -> Result<u32> {
        self.inner
            .add_global_buffer(data)
            .await
            .map_err(|err| self.map_upload_cap_error(err))
    }

    async fn finish(&mut self) -> Result<IndexFile> {
        let result = self
            .inner
            .finish_with_metadata_size()
            .await
            .map_err(|err| self.map_upload_cap_error(err))?;
        let size_bytes = result.summary().size_bytes;
        self.written_metadata_sizes
            .lock()
            .expect("written_metadata_sizes lock poisoned")
            .insert(
                self.path.clone(),
                Some((size_bytes, result.metadata_size_bytes())),
            );
        Ok(IndexFile {
            path: self.path.clone(),
            size_bytes,
        })
    }

    async fn finish_with_metadata(
        &mut self,
        metadata: HashMap<String, String>,
    ) -> Result<IndexFile> {
        metadata.into_iter().for_each(|(k, v)| {
            self.inner.add_schema_metadata(k, v);
        });
        let result = self
            .inner
            .finish_with_metadata_size()
            .await
            .map_err(|err| self.map_upload_cap_error(err))?;
        let size_bytes = result.summary().size_bytes;
        self.written_metadata_sizes
            .lock()
            .expect("written_metadata_sizes lock poisoned")
            .insert(
                self.path.clone(),
                Some((size_bytes, result.metadata_size_bytes())),
            );
        Ok(IndexFile {
            path: self.path.clone(),
            size_bytes,
        })
    }
}

/// Newtype wrapper to allow implementing IndexReader for V1FileReader (a foreign type)
struct V1IndexReader(V1FileReader);

#[async_trait]
impl IndexReader for V1IndexReader {
    async fn read_record_batch(&self, offset: u64, _batch_size: u64) -> Result<RecordBatch> {
        self.0
            .read_batch(offset as i32, ReadBatchParams::RangeFull, self.0.schema())
            .await
    }

    async fn read_range(
        &self,
        range: std::ops::Range<usize>,
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        let projection = match projection {
            Some(projection) => self.0.schema().project(projection)?,
            None => self.0.schema().clone(),
        };
        self.0.read_range(range, &projection).await
    }

    /// V1 files are organised in row groups, so a "batch" is a row group and
    /// `batch_size` is ignored; the row groups are read in order, `batch_readahead`
    /// at a time.
    async fn read_record_batch_stream(
        self: Arc<Self>,
        _batch_size: u64,
        batch_readahead: u32,
    ) -> Result<Pin<Box<dyn lance_io::stream::RecordBatchStream>>> {
        let num_batches = self.0.num_batches() as i32;
        let schema: Arc<Schema> = Arc::new(self.0.schema().into());
        let stream = futures::stream::iter(0..num_batches)
            .map(move |n| {
                let reader = self.clone();
                async move {
                    reader
                        .0
                        .read_batch(n, ReadBatchParams::RangeFull, reader.0.schema())
                        .await
                }
            })
            .buffered(batch_readahead.max(1) as usize);
        Ok(Box::pin(lance_io::stream::RecordBatchStreamAdapter::new(
            schema, stream,
        )))
    }

    fn guarantees_byte_splitting(&self) -> bool {
        // A batch is exactly one row group, and the V1 format bounds the
        // offsets inside a row group, so a batch never merges rows into one
        // oversized offset array.
        true
    }

    async fn num_batches(&self, _batch_size: u64) -> u32 {
        self.0.num_batches() as u32
    }

    fn num_rows(&self) -> usize {
        self.0.len()
    }

    fn schema(&self) -> &lance_core::datatypes::Schema {
        V1FileReader::schema(&self.0)
    }
}

tokio::task_local! {
    /// Per-query I/O stats recorder scoped around scalar index loads and
    /// expression-driven searches (`eval_search`), so cold opens, speculative
    /// footer prefetches, and lazy unbound index-file reads attribute I/O to
    /// the executing query without storing per-query state on cached index
    /// stores or cached `IndexReader`s.
    static ACTIVE_INDEX_IO_STATS: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>;
}

pub(crate) fn active_index_io_stats()
-> Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>> {
    ACTIVE_INDEX_IO_STATS.try_with(Arc::clone).ok()
}

pub(crate) async fn scope_index_io_stats<F: std::future::Future>(
    io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    future: F,
) -> F::Output {
    match io_stats {
        Some(stats) => ACTIVE_INDEX_IO_STATS.scope(stats, future).await,
        None => future.await,
    }
}

/// Newtype wrapper to allow implementing IndexReader for CurrentFileReader (a foreign type),
/// carrying the precharged whole-file `SmallReader` buffer size when `file_size <= block_size`,
/// whether `self.0` already has an explicit per-query `IoStatsRecorder` bound, and the
/// effective I/O coalescing gap in bytes.
pub(crate) struct CurrentIndexReader(CurrentFileReader, usize, bool, u64);

impl CurrentIndexReader {
    fn from_reader_with_io_stats(
        reader: CurrentFileReader,
        storage: &Storage,
        has_explicit_io_stats: bool,
    ) -> Self {
        let block_size = storage.block_size() as u64;
        let file_size = reader.metadata().file_size();
        let small_reader_retained_bytes = if file_size <= block_size {
            usize::try_from(file_size).unwrap_or(usize::MAX)
        } else {
            0
        };
        Self(
            reader,
            small_reader_retained_bytes,
            has_explicit_io_stats,
            block_size,
        )
    }

    pub(crate) fn coalesce_gap(&self) -> u64 {
        self.3
    }

    pub(crate) fn with_coalesce_gap(&self, gap: u64) -> Self {
        Self(self.0.with_coalesce_gap(gap), self.1, self.2, gap)
    }

    fn reader_for_io(&self) -> Option<CurrentFileReader> {
        (!self.2)
            .then(active_index_io_stats)
            .flatten()
            .map(|stats| self.0.with_io_stats(stats))
    }
}

/// Keeps a speculative prefetch semaphore permit alive for the full lifetime of
/// any underlying `storage` I/O task spawned by the isolated prefetch
/// `ScanScheduler`, even if the caller drops the prefetch future early.
#[derive(Debug)]
struct PermitGuardedReader {
    inner: Arc<dyn Reader>,
    permit: Arc<OwnedSemaphorePermit>,
}

impl DeepSizeOf for PermitGuardedReader {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[allow(deprecated)]
impl Reader for PermitGuardedReader {
    fn path(&self) -> &Path {
        self.inner.path()
    }

    fn block_size(&self) -> usize {
        self.inner.block_size()
    }

    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
    }

    fn size(&self) -> BoxFuture<'_, lance_io::storage::Result<usize>> {
        self.inner.size()
    }

    fn size_u64(&self) -> BoxFuture<'_, lance_io::storage::Result<u64>> {
        self.inner.size_u64()
    }

    fn get_range(
        &self,
        range: Range<usize>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        let permit = Arc::clone(&self.permit);
        let fut = self.inner.get_range(range);
        async move {
            let _permit = permit;
            fut.await
        }
        .boxed()
    }

    fn get_range_with_stats(
        &self,
        range: Range<usize>,
        stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        let permit = Arc::clone(&self.permit);
        let fut = self.inner.get_range_with_stats(range, stats);
        async move {
            let _permit = permit;
            fut.await
        }
        .boxed()
    }

    fn get_range_u64(
        &self,
        range: Range<u64>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        let permit = Arc::clone(&self.permit);
        let fut = self.inner.get_range_u64(range);
        async move {
            let _permit = permit;
            fut.await
        }
        .boxed()
    }

    fn try_get_range_sync(&self, range: Range<u64>) -> Option<lance_io::storage::Result<Bytes>> {
        self.inner.try_get_range_sync(range)
    }

    fn get_range_after_sync_miss_u64(
        &self,
        range: Range<u64>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        let permit = Arc::clone(&self.permit);
        let fut = self.inner.get_range_after_sync_miss_u64(range);
        async move {
            let _permit = permit;
            fut.await
        }
        .boxed()
    }

    fn get_range_with_stats_after_sync_miss_u64(
        &self,
        range: Range<u64>,
        stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        let permit = Arc::clone(&self.permit);
        let fut = self
            .inner
            .get_range_with_stats_after_sync_miss_u64(range, stats);
        async move {
            let _permit = permit;
            fut.await
        }
        .boxed()
    }

    fn get_range_with_stats_u64(
        &self,
        range: Range<u64>,
        stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        let permit = Arc::clone(&self.permit);
        let fut = self.inner.get_range_with_stats_u64(range, stats);
        async move {
            let _permit = permit;
            fut.await
        }
        .boxed()
    }

    fn get_all(&self) -> BoxFuture<'_, lance_io::storage::Result<Bytes>> {
        self.inner.get_all()
    }
}

/// Keep the native reader available to scalar indices that need to inspect the
/// on-disk encoding before issuing a multi-row read.
#[derive(Clone)]
pub(crate) enum OpenedIndexFile {
    Current(Arc<CurrentIndexReader>),
    Other(Arc<dyn IndexReader>),
}

impl OpenedIndexFile {
    pub(crate) fn into_reader(self) -> Arc<dyn IndexReader> {
        match self {
            Self::Current(reader) => reader,
            Self::Other(reader) => reader,
        }
    }

    pub(crate) fn as_reader(&self) -> Arc<dyn IndexReader> {
        match self {
            Self::Current(reader) => Arc::clone(reader) as Arc<dyn IndexReader>,
            Self::Other(reader) => Arc::clone(reader),
        }
    }

    pub(crate) fn coalesce_gap(&self) -> u64 {
        match self {
            Self::Current(reader) => reader.coalesce_gap(),
            Self::Other(_) => 0,
        }
    }

    pub(crate) fn reader_with_coalesce_gap(&self, gap: u64) -> Option<Arc<dyn IndexReader>> {
        match self {
            Self::Current(reader) => Some(Arc::new(reader.with_coalesce_gap(gap))),
            Self::Other(_) => None,
        }
    }

    /// Estimate the encoded on-disk I/O bytes (`ReadEstimate.bytes`, strictly
    /// excluding decoded in-memory Arrow width) required to read `ranges` for
    /// `projection`. Returns `Ok(None)` when the underlying reader does not
    /// expose native Lance v2.x page metadata.
    pub(crate) async fn estimate_read_encoded_bytes(
        &self,
        ranges: &[std::ops::Range<usize>],
        projection: Option<&[&str]>,
    ) -> Result<Option<u64>> {
        match self {
            Self::Current(reader) => reader
                .estimate_read_encoded_bytes(ranges, projection)
                .await
                .map(Some),
            Self::Other(_) => Ok(None),
        }
    }

    /// Split a plain Binary column into windows of whole pages, each of which
    /// can be read within `limit` bytes of I/O and Arrow scratch. Pages that
    /// are not plain, or that exceed `limit` alone, are in no window.
    ///
    /// The bound holds for any `rows` distinct rows of a window, without
    /// assuming uniform row sizes. They are read in one stream, or by up to
    /// `point_reads` concurrent reads of one row each.
    pub(super) fn plain_binary_read_windows(
        &self,
        column: &str,
        rows: usize,
        point_reads: usize,
        limit: u64,
    ) -> Vec<BinaryReadWindow> {
        let bound = |pages: &PlainBinaryPages| {
            pages
                .read_bound(rows, point_reads)
                .filter(|bytes| *bytes <= limit)
        };
        let mut windows: Vec<(PlainBinaryPages, u64)> = Vec::new();
        let mut first_row = 0;
        for page in self.binary_pages(column).unwrap_or_default() {
            let page_rows = first_row..first_row + page.num_rows as usize;
            first_row = page_rows.end;
            let Some(page) = PlainBinaryPages::try_new(page, page_rows) else {
                continue;
            };
            let previous = windows
                .last_mut()
                .filter(|(pages, _)| pages.rows.end == page.rows.start);
            if let Some((pages, bytes)) = previous
                && let Some(joined_bytes) = bound(&pages.join(&page))
            {
                *pages = pages.join(&page);
                *bytes = joined_bytes;
            } else if let Some(bytes) = bound(&page) {
                windows.push((page, bytes));
            }
        }
        windows
            .into_iter()
            .map(|(pages, bytes)| BinaryReadWindow {
                rows: pages.rows,
                bytes,
            })
            .collect()
    }

    pub(super) fn file_size_bytes(&self) -> Option<u64> {
        match self {
            Self::Current(reader) => reader.file_size_bytes(),
            Self::Other(reader) => reader.file_size_bytes(),
        }
    }

    /// Returns `(index_pos, index_bytes, index_width, has_leading_zero, null_adjustment)`
    /// for reading per-row posting byte sizes without touching any bitmap payload bytes.
    /// Supports both V2.1/V2.2 `FullZipLayout` (Buffer 1 has `num_rows + 1` offsets)
    /// and V2.0 `Legacy` flat Binary (indices buffer has `num_rows` end offsets).
    pub(super) fn posting_offset_buffer(page: &PageInfo) -> Option<(u64, u64, u64, bool, u64)> {
        match &page.encoding {
            PageEncoding::Structural(layout) => {
                let Layout::FullZipLayout(layout) = layout.layout.as_ref()? else {
                    return None;
                };
                if u64::from(layout.num_items) != page.num_rows
                    || layout.num_visible_items != layout.num_items
                {
                    return None;
                }
                let [_, (index_pos, index_bytes)] = page.buffer_offsets_and_sizes.as_ref() else {
                    return None;
                };
                let entries = page.num_rows.checked_add(1)?;
                if *index_bytes % entries != 0 {
                    return None;
                }
                let index_width = *index_bytes / entries;
                if !matches!(index_width, 1 | 2 | 4 | 8) {
                    return None;
                }
                Some((*index_pos, *index_bytes, index_width, true, 0))
            }
            PageEncoding::Legacy(enc) => {
                let (bits_per_offset, idx_buf_idx, null_adjustment) =
                    legacy_flat_binary_encoding(enc)?;
                let &(index_pos, index_bytes) = page.buffer_offsets_and_sizes.get(idx_buf_idx)?;
                let index_width = bits_per_offset / 8;
                let expected_bytes = page.num_rows.checked_mul(index_width)?;
                if expected_bytes == 0 || index_bytes < expected_bytes {
                    return None;
                }
                Some((
                    index_pos,
                    expected_bytes,
                    index_width,
                    false,
                    null_adjustment,
                ))
            }
            PageEncoding::Planar(_) => None,
        }
    }

    /// Returns direct Buffer 0 payload coordinates for a plain, uncompressed
    /// binary posting page (either V2.0 legacy flat Binary or V2.1/V2.2 plain
    /// variable-width FullZip), allowing point reads to reuse cached Buffer 1
    /// offsets without a duplicate Buffer 1 GET.
    pub(super) fn direct_posting_buffer(page: &PageInfo) -> Option<DirectPostingBuffer> {
        match &page.encoding {
            PageEncoding::Structural(_) => {
                plain_full_zip_index_bytes(page)?;
                let &[(data_pos, data_bytes), _] = page.buffer_offsets_and_sizes.as_ref() else {
                    return None;
                };
                Some(DirectPostingBuffer::FullZipLenPrefixed32 {
                    data_pos,
                    data_bytes,
                })
            }
            PageEncoding::Legacy(enc) => {
                let (_, _, bytes_buf_idx, _) = legacy_no_nulls_binary_buffers(enc)?;
                let &(data_pos, data_bytes) = page.buffer_offsets_and_sizes.get(bytes_buf_idx)?;
                Some(DirectPostingBuffer::LegacyRaw {
                    data_pos,
                    data_bytes,
                })
            }
            PageEncoding::Planar(_) => None,
        }
    }

    pub(super) fn binary_pages(&self, column: &str) -> Option<&[PageInfo]> {
        let Self::Current(reader) = self else {
            return None;
        };
        if reader.0.schema().field(column)?.data_type() != DataType::Binary {
            return None;
        }
        let projection = reader.resolve_projection(Some(&[column])).ok()?;
        let [column_index] = projection.column_indices.as_slice() else {
            return None;
        };
        let column = reader
            .0
            .metadata()
            .column_infos
            .get(*column_index as usize)?;
        Some(&column.page_infos)
    }
}

/// Direct Buffer 0 payload coordinates for a plain, uncompressed binary
/// posting page whose per-row offsets are decoded from Buffer 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DirectPostingBuffer {
    /// V2.0 legacy flat Binary: slice `data_pos + start .. data_pos + end` is
    /// raw uncompressed bitmap bytes (no length prefix).
    LegacyRaw { data_pos: u64, data_bytes: u64 },
    /// V2.1/V2.2 plain variable-width FullZip (`BitsPerOffset(32)`, no rep/def
    /// bits, no inner compression): slice begins with a 4-byte LE `u32` length
    /// prefix followed by the raw bitmap bytes.
    FullZipLenPrefixed32 { data_pos: u64, data_bytes: u64 },
}

impl DirectPostingBuffer {
    pub(super) fn data_pos_and_bytes(self) -> (u64, u64) {
        match self {
            Self::LegacyRaw {
                data_pos,
                data_bytes,
            }
            | Self::FullZipLenPrefixed32 {
                data_pos,
                data_bytes,
            } => (data_pos, data_bytes),
        }
    }
}

/// Rows of a plain Binary column that can be read together, and a bound on the
/// memory for reading them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BinaryReadWindow {
    pub(super) rows: Range<usize>,
    pub(super) bytes: u64,
}

/// Consecutive plain Binary pages.
struct PlainBinaryPages {
    rows: Range<usize>,
    /// File span of all page buffers. It includes gaps, which a scheduler may
    /// read when coalescing buffers.
    span: Range<u64>,
    /// What a point read can load besides its own value: the page index, or
    /// the other values of a chunk.
    point_scratch: u64,
}

impl PlainBinaryPages {
    fn try_new(page: &PageInfo, rows: Range<usize>) -> Option<Self> {
        let point_scratch = if matches!(page.encoding, PageEncoding::Structural(_)) {
            plain_full_zip_index_bytes(page).or_else(|| plain_mini_block_bytes(page))?
        } else {
            plain_legacy_binary(page)?;
            0
        };
        let (start, end) = page.buffer_offsets_and_sizes.iter().try_fold(
            (u64::MAX, 0),
            |(start, end), &(position, size)| {
                Some((start.min(position), end.max(position.checked_add(size)?)))
            },
        )?;
        Some(Self {
            rows,
            span: start..end,
            point_scratch,
        })
    }

    fn join(&self, next: &Self) -> Self {
        Self {
            rows: self.rows.start..next.rows.end,
            span: self.span.start.min(next.span.start)..self.span.end.max(next.span.end),
            point_scratch: self.point_scratch.max(next.point_scratch),
        }
    }

    /// FullZip can schedule whole pages including their padding, and payloads
    /// for distinct rows are disjoint. Budget for their staging and copies,
    /// including repeated offset/index reads and Arrow scratch.
    fn read_bound(&self, rows: usize, point_reads: usize) -> Option<u64> {
        self.span
            .end
            .checked_sub(self.span.start)?
            .checked_add(self.point_scratch.checked_mul(point_reads as u64)?)?
            .checked_mul(3)?
            .checked_add((rows as u64).checked_mul(128)?)
    }
}

fn plain_legacy_binary(page: &PageInfo) -> Option<()> {
    let PageEncoding::Legacy(encoding) = &page.encoding else {
        return None;
    };
    let ArrayEncoding::Binary(binary) = encoding.array_encoding.as_ref()? else {
        return None;
    };
    let ArrayEncoding::Nullable(indices) = binary.indices.as_ref()?.array_encoding.as_ref()? else {
        return None;
    };
    let Nullability::NoNulls(indices) = indices.nullability.as_ref()? else {
        return None;
    };
    let ArrayEncoding::Flat(offsets) = indices.values.as_ref()?.array_encoding.as_ref()? else {
        return None;
    };
    let ArrayEncoding::Flat(data) = binary.bytes.as_ref()?.array_encoding.as_ref()? else {
        return None;
    };
    let plain_page_buffer = |flat: &Flat, bits| {
        flat.bits_per_value == bits
            && flat.compression.is_none()
            && flat.buffer.as_ref().is_some_and(|buffer| {
                buffer.buffer_type == BufferType::Page as i32
                    && (buffer.buffer_index as usize) < page.buffer_offsets_and_sizes.len()
            })
    };
    (plain_page_buffer(data, 8) && plain_page_buffer(offsets, 64)).then_some(())
}

/// Whether `encoding` stores variable-width values and their offsets as is.
fn is_plain_variable(encoding: Option<&CompressiveEncoding>) -> bool {
    let Some(Compression::Variable(values)) = encoding.and_then(|e| e.compression.as_ref()) else {
        return false;
    };
    let offsets = values.offsets.as_ref().and_then(|e| e.compression.as_ref());
    matches!(offsets, Some(Compression::Flat(flat)) if matches!(flat.bits_per_value, 32 | 64))
}

/// The size of all chunks of a plain mini-block page, the encoding of small
/// values. The page description has no chunk sizes, so this is also the only
/// bound on the size of one chunk.
fn plain_mini_block_bytes(page: &PageInfo) -> Option<u64> {
    let PageEncoding::Structural(layout) = &page.encoding else {
        return None;
    };
    let Layout::MiniBlockLayout(layout) = layout.layout.as_ref()? else {
        return None;
    };
    let [_, (_, chunk_bytes)] = page.buffer_offsets_and_sizes.as_ref() else {
        return None;
    };
    (is_plain_variable(layout.value_compression.as_ref())
        && layout.rep_compression.is_none()
        && layout.def_compression.is_none()
        && layout.dictionary.is_none()
        && layout.num_buffers == 1
        && layout.layers == [RepDefLayer::RepdefAllValidItem as i32]
        && layout.num_items == page.num_rows)
        .then_some(*chunk_bytes)
}

fn plain_full_zip_index_bytes(page: &PageInfo) -> Option<u64> {
    let PageEncoding::Structural(layout) = &page.encoding else {
        return None;
    };
    let Layout::FullZipLayout(layout) = layout.layout.as_ref()? else {
        return None;
    };
    let [_, (_, index_bytes)] = page.buffer_offsets_and_sizes.as_ref() else {
        return None;
    };
    let index_width = index_bytes.checked_div(page.num_rows.checked_add(1)?)?;
    (is_plain_variable(layout.value_compression.as_ref())
        && matches!(layout.details, Some(Details::BitsPerOffset(32)))
        && layout.bits_rep == 0
        && layout.bits_def == 0
        && layout.layers == [RepDefLayer::RepdefAllValidItem as i32]
        && u64::from(layout.num_items) == page.num_rows
        && layout.num_visible_items == layout.num_items
        && matches!(index_width, 1 | 2 | 4 | 8)
        && (page.num_rows + 1) * index_width == *index_bytes)
        .then_some(*index_bytes)
}

#[derive(Debug)]
struct LanceBinaryReader(lance_encoding::encodings::physical::binary::PreparedBinaryValue);

#[async_trait]
impl IndexBinaryReader for LanceBinaryReader {
    fn len(&self) -> u64 {
        self.0.len()
    }

    async fn read_slices(&self, slices: &[std::ops::Range<u64>]) -> Result<Vec<Bytes>> {
        self.0.read_slices(slices).await
    }
}

impl CurrentIndexReader {
    pub(super) async fn read_posting_stream(
        &self,
        range: Range<usize>,
        projection: &[&str],
    ) -> Result<Pin<Box<dyn lance_io::stream::RecordBatchStream>>> {
        let scoped = self.reader_for_io();
        let base_reader = scoped.as_ref().unwrap_or(&self.0);
        base_reader
            .read_stream_projected_with_inline_decode(
                ReadBatchParams::Range(range),
                1,
                1,
                self.resolve_projection(Some(projection))?,
                FilterExpression::no_filter(),
            )
            .await
    }

    /// Row range covered by batch `offset`, clamped to the end of the file.
    fn batch_range(&self, offset: u64, batch_size: u64) -> Range<usize> {
        // Match `num_batches` and `read_range_stream` for a zero batch size.
        let batch_size = batch_size.max(1);
        let num_rows = self.0.num_rows();
        let start = offset.saturating_mul(batch_size).min(num_rows);
        let end = start.saturating_add(batch_size).min(num_rows);
        start as usize..end as usize
    }

    fn resolve_projection(&self, columns: Option<&[&str]>) -> Result<ReaderProjection> {
        match columns {
            Some(columns) => {
                // Build a metadata-free Lance schema *before* invoking the projection
                // helper so neither `Schema::project` nor `projection_from_field_ids`
                // transiently deep-clones large file-level metadata (e.g. FM-Index hex
                // doc maps) or retains it in `FileReader`'s cached projection plans.
                // File-level metadata remains intact on `IndexReader::schema()` and
                // whole-schema (`None`) reads.
                let schema = self.0.schema();
                if schema.metadata.is_empty() {
                    versions::reader_projection_from_column_names(self.0.version(), schema, columns)
                } else {
                    let metadata_free = lance_core::datatypes::Schema {
                        fields: schema.fields.clone(),
                        metadata: HashMap::new(),
                    };
                    versions::reader_projection_from_column_names(
                        self.0.version(),
                        &metadata_free,
                        columns,
                    )
                }
            }
            None => Ok(versions::reader_projection_from_whole_schema(
                self.0.schema(),
                self.0.version(),
            )),
        }
    }

    async fn read_sorted_batches(
        &self,
        batch_numbers: &[u64],
        batch_size: u64,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        if batch_numbers.is_empty() {
            return Ok(Vec::new());
        }
        if let [batch_number] = batch_numbers {
            let range = self.batch_range(*batch_number, batch_size);
            return Ok(vec![self.read_range(range, columns).await?]);
        }

        let projection = self.resolve_projection(columns)?;
        let mut runs: Vec<Range<usize>> = Vec::with_capacity(batch_numbers.len());
        let mut page_rows = Vec::with_capacity(batch_numbers.len());
        for &batch_number in batch_numbers {
            let range = self.batch_range(batch_number, batch_size);
            page_rows.push(range.len());
            if let Some(last) = runs.last_mut()
                && last.end == range.start
            {
                last.end = range.end;
            } else {
                runs.push(range);
            }
        }
        let scoped = self.reader_for_io();
        let base_reader = scoped.as_ref().unwrap_or(&self.0);
        let admitted_reader = base_reader
            .admit_flat_index_ranges(&runs, &projection)
            .await?;
        let reader = admitted_reader.as_ref().unwrap_or(base_reader);
        let params = match runs.as_slice() {
            [run] => ReadBatchParams::Range(run.clone()),
            _ => ReadBatchParams::Ranges(
                runs.into_iter()
                    .map(|run| run.start as u64..run.end as u64)
                    .collect(),
            ),
        };

        // Small fixed-width requests (including ids-only reads) can decode in
        // one batch. Keep variable-width requests page-sized so the decoder's
        // byte limits apply without materializing all pages into one array.
        const MAX_COMBINED_BATCH_BYTES: usize = 8 * 1024 * 1024;
        let total_rows = page_rows.iter().sum::<usize>();
        let combined_bytes = projection
            .schema
            .fields
            .iter()
            .try_fold(0usize, |width, field| {
                field
                    .data_type()
                    .primitive_width()
                    .map(|bytes| width + bytes + 1)
            })
            .and_then(|width| width.checked_mul(total_rows));
        let rows_per_decode =
            if combined_bytes.is_some_and(|bytes| bytes <= MAX_COMBINED_BATCH_BYTES) {
                total_rows as u64
            } else {
                batch_size.max(1).min(total_rows as u64)
            };
        // Short cold reads can decode page-sized batches inline without a
        // separate task for each page or a larger variable-width allocation.
        let batches = reader
            .read_stream_projected_with_inline_decode(
                params,
                u32::try_from(rows_per_decode).unwrap_or(u32::MAX),
                batch_numbers.len().min(16) as u32,
                projection,
                FilterExpression::no_filter(),
            )
            .await?;
        collect_index_batches(reader, batches, page_rows).await
    }
}

/// Restore logical page boundaries across physical decode batches, including
/// when the decoder splits one requested page at its decoded byte limit.
async fn collect_index_batches(
    reader: &CurrentFileReader,
    mut batches: Pin<Box<dyn RecordBatchStream>>,
    page_rows: Vec<usize>,
) -> Result<Vec<RecordBatch>> {
    let schema = batches.schema();
    let mut decoded = RecordBatch::new_empty(schema.clone());
    let mut offset = 0;
    let mut pages = Vec::with_capacity(page_rows.len());
    for mut remaining in page_rows {
        let mut pieces = Vec::new();
        loop {
            if offset == decoded.num_rows() {
                decoded = batches.try_next().await?.ok_or_else(|| {
                    Error::internal(format!(
                        "index page read ended with {remaining} rows missing"
                    ))
                })?;
                offset = 0;
                if decoded.num_rows() == 0 {
                    continue;
                }
            }
            let take = remaining.min(decoded.num_rows() - offset);
            let piece = if take == decoded.num_rows() {
                decoded.clone()
            } else {
                reader.assemble_decode_batch(1, || Ok(decoded.slice(offset, take)))?
            };
            remaining -= take;
            offset += take;
            if remaining == 0 {
                if pieces.is_empty() {
                    pages.push(piece);
                } else {
                    pieces.push(piece);
                    pages.push(reader.assemble_decode_batch(pieces.len(), || {
                        Ok(arrow_select::concat::concat_batches(&schema, &pieces)?)
                    })?);
                }
                break;
            }
            pieces.push(piece);
        }
    }
    if offset != decoded.num_rows() || batches.try_next().await?.is_some() {
        return Err(Error::internal("index page read returned excess rows"));
    }
    Ok(pages)
}

impl CurrentIndexReader {
    async fn estimate_read_detail(
        &self,
        ranges: &[std::ops::Range<usize>],
        projection: Option<&[&str]>,
    ) -> Result<Option<ReadEstimate>> {
        let num_rows = self.0.num_rows();
        let mut clamped = Vec::with_capacity(ranges.len());
        for range in ranges {
            let start = (range.start as u64).min(num_rows);
            let end = (range.end as u64).min(num_rows);
            if start < end {
                clamped.push(start..end);
            }
        }
        if clamped.is_empty() {
            return Ok(None);
        }
        Ok(Some(
            self.0
                .estimate_read(&clamped, Some(self.resolve_projection(projection)?))
                .await?,
        ))
    }

    pub(crate) async fn estimate_read_encoded_bytes(
        &self,
        ranges: &[std::ops::Range<usize>],
        projection: Option<&[&str]>,
    ) -> Result<u64> {
        Ok(self
            .estimate_read_detail(ranges, projection)
            .await?
            .map_or(0, |estimate| estimate.bytes))
    }
}

#[async_trait]
impl IndexReader for CurrentIndexReader {
    fn with_io_stats(
        &self,
        stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> Option<Arc<dyn IndexReader>> {
        Some(Arc::new(Self(
            self.0.with_io_stats(stats),
            self.1,
            true,
            self.3,
        )))
    }

    fn metadata_cache(&self) -> Option<WeakLanceCache> {
        Some(self.0.metadata_cache())
    }

    fn with_decode_budget(&self, bytes: u64) -> Result<Option<Arc<dyn IndexReader>>> {
        Ok(self
            .0
            .with_decode_budget(bytes)?
            .map(|reader| Arc::new(Self(reader, self.1, self.2, self.3)) as Arc<dyn IndexReader>))
    }

    async fn try_prepare_binary_value(
        &self,
        column: &str,
        row: u64,
    ) -> Result<Option<Arc<dyn IndexBinaryReader>>> {
        let schema = self.0.schema();
        let field = schema.field(column).ok_or_else(|| {
            Error::invalid_input(format!("binary byte read column {column:?} is missing"))
        })?;
        if !matches!(field.data_type(), DataType::Binary | DataType::LargeBinary) {
            return Ok(None);
        }
        let projection = self.resolve_projection(Some(&[column]))?;
        let [column_index] = projection.column_indices.as_slice() else {
            return Ok(None);
        };
        let scoped = self.reader_for_io();
        let base_reader = scoped.as_ref().unwrap_or(&self.0);
        Ok(base_reader
            .try_prepare_binary_value(*column_index as usize, row)
            .await?
            .map(|value| Arc::new(LanceBinaryReader(value)) as Arc<dyn IndexBinaryReader>))
    }

    async fn read_record_batch(&self, offset: u64, batch_size: u64) -> Result<RecordBatch> {
        self.read_range(self.batch_range(offset, batch_size), None)
            .await
    }

    async fn read_record_batches(
        &self,
        batch_numbers: &[u64],
        batch_size: u64,
    ) -> Result<Vec<RecordBatch>> {
        self.read_record_batches_projected(batch_numbers, batch_size, None)
            .await
    }

    async fn read_record_batches_projected(
        &self,
        batch_numbers: &[u64],
        batch_size: u64,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        if batch_numbers.is_empty() {
            return Ok(Vec::new());
        }
        let is_sorted = batch_numbers.windows(2).all(|pair| pair[0] < pair[1]);
        // The scheduler needs disjoint ascending ranges. Out-of-bounds pages
        // form a suffix in that order and share a single empty source batch.
        let _sort_hold;
        let ordered = if is_sorted {
            Cow::Borrowed(batch_numbers)
        } else {
            let bytes = batch_numbers
                .len()
                .checked_mul(size_of::<u64>())
                .ok_or_else(workspace_overflow)?;
            _sort_hold = self.0.reserve_payload_workspace(bytes as u64)?;
            let mut ordered = batch_numbers.to_vec();
            ordered.sort_unstable();
            ordered.dedup();
            Cow::Owned(ordered)
        };
        let populated =
            ordered.partition_point(|&number| !self.batch_range(number, batch_size).is_empty());
        let unique = &ordered[..populated];
        let has_empty = populated != ordered.len();
        if is_sorted && !has_empty {
            return self
                .read_sorted_batches(unique, batch_size, projection)
                .await;
        }

        let projected = self.resolve_projection(projection)?;
        let expansion = PageExpansion::reserve(
            &self.0,
            Arc::new(projected.schema.as_ref().into()),
            batch_numbers.len(),
            unique.len(),
            has_empty,
        )?;
        let batches = self
            .read_sorted_batches(unique, batch_size, projection)
            .await?;
        expansion.expand(batch_numbers, unique, batches)
    }

    async fn read_global_buffer(&self, n: u32) -> Result<Bytes> {
        let scoped = self.reader_for_io();
        let base_reader = scoped.as_ref().unwrap_or(&self.0);
        CurrentFileReader::read_global_buffer(base_reader, n).await
    }

    async fn read_range(
        &self,
        range: Range<usize>,
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        let projection = self.resolve_projection(projection)?;
        if range.is_empty() {
            return Ok(RecordBatch::new_empty(Arc::new(
                projection.schema.as_ref().into(),
            )));
        }
        let rows = range.len();
        let batch_size = u32::try_from(rows).unwrap_or(u32::MAX);
        let scoped = self.reader_for_io();
        let base_reader = scoped.as_ref().unwrap_or(&self.0);
        let admitted_reader = base_reader
            .admit_flat_index_ranges(std::slice::from_ref(&range), &projection)
            .await?;
        let reader = admitted_reader.as_ref().unwrap_or(base_reader);
        let mut batches = reader
            .read_stream_projected(
                ReadBatchParams::Range(range),
                batch_size,
                1,
                projection,
                FilterExpression::no_filter(),
            )
            .await?;
        let first = batches.try_next().await?.ok_or_else(|| {
            Error::internal(format!(
                "index range read returned no rows, expected {rows}"
            ))
        })?;
        if first.num_rows() == rows {
            return Ok(first);
        }
        // The decoder can split the range at its decoded byte limit.
        let schema = first.schema();
        let mut pieces = vec![first];
        while let Some(batch) = batches.try_next().await? {
            pieces.push(batch);
        }
        reader.assemble_decode_batch(pieces.len(), || {
            let batch = arrow_select::concat::concat_batches(&schema, &pieces)?;
            if batch.num_rows() != rows {
                return Err(Error::internal(format!(
                    "index range read returned {} rows, expected {rows}",
                    batch.num_rows()
                )));
            }
            Ok(batch)
        })
    }

    async fn estimate_read(
        &self,
        ranges: &[std::ops::Range<usize>],
        projection: Option<&[&str]>,
    ) -> Result<u64> {
        Ok(self
            .estimate_read_detail(ranges, projection)
            .await?
            .map_or(0, |estimate| estimate.total_bytes()))
    }

    async fn read_ranges(
        &self,
        ranges: &[std::ops::Range<usize>],
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        let empty_batch = || {
            Ok(RecordBatch::new_empty(Arc::new(
                self.0.schema().as_ref().into(),
            )))
        };
        if ranges.is_empty() {
            return empty_batch();
        }
        let projection = self.resolve_projection(projection)?;
        let scoped = self.reader_for_io();
        let base_reader = scoped.as_ref().unwrap_or(&self.0);
        let admitted_reader = base_reader
            .admit_flat_index_ranges(ranges, &projection)
            .await?;
        let reader = admitted_reader.as_ref().unwrap_or(base_reader);
        // `DecodeBatchScheduler::schedule_ranges` requires sorted,
        // non-overlapping ranges; sort internally and permute the
        // result back to caller order so callers don't have to know.
        let mut order: Vec<usize> = (0..ranges.len()).collect();
        order.sort_by_key(|&i| ranges[i].start);
        let already_sorted = order.iter().enumerate().all(|(i, &j)| i == j);
        let sorted_ranges: Arc<[std::ops::Range<u64>]> = order
            .iter()
            .map(|&i| ranges[i].start as u64..ranges[i].end as u64)
            .collect();
        let total_rows: u64 = sorted_ranges.iter().map(|r| r.end - r.start).sum();
        let batches = reader
            .read_stream_projected(
                ReadBatchParams::Ranges(sorted_ranges),
                (total_rows as u32).max(1),
                16,
                projection,
                FilterExpression::no_filter(),
            )
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        let merged = match batches.len() {
            0 => return empty_batch(),
            1 => batches.into_iter().next().unwrap(),
            _ => {
                let schema = batches[0].schema();
                let batch = reader.assemble_decode_batch(batches.len(), || {
                    Ok(arrow_select::concat::concat_batches(&schema, &batches)?)
                })?;
                drop(batches);
                batch
            }
        };
        if already_sorted {
            return Ok(merged);
        }
        let sorted_sizes: Vec<u32> = order
            .iter()
            .map(|&i| (ranges[i].end - ranges[i].start) as u32)
            .collect();
        let mut sorted_offsets = Vec::with_capacity(sorted_sizes.len());
        let mut acc = 0u32;
        for &s in &sorted_sizes {
            sorted_offsets.push(acc);
            acc += s;
        }
        let mut sorted_pos = vec![0usize; ranges.len()];
        for (sp, &oi) in order.iter().enumerate() {
            sorted_pos[oi] = sp;
        }
        let mut take_indices = Vec::with_capacity(total_rows as usize);
        for &sp in &sorted_pos {
            for k in 0..sorted_sizes[sp] {
                take_indices.push(sorted_offsets[sp] + k);
            }
        }
        let take_arr = arrow_array::UInt32Array::from(take_indices);
        reader.assemble_decode_batch(1, || {
            Ok(arrow_select::take::take_record_batch(&merged, &take_arr)?)
        })
    }

    async fn read_range_stream(
        &self,
        range: std::ops::Range<usize>,
        projection: Option<&[&str]>,
        batch_size: u64,
        batch_readahead: u32,
    ) -> Result<Pin<Box<dyn lance_io::stream::RecordBatchStream>>> {
        if range.is_empty() {
            return Ok(Box::pin(lance_io::stream::RecordBatchStreamAdapter::new(
                Arc::new(self.0.schema().as_ref().into()),
                futures::stream::empty(),
            )));
        }
        let projection = self.resolve_projection(projection)?;
        // The v2 decoder emits exactly `batch_size` rows per batch for a range read
        // (only the final batch is shorter), so the stream is page-aligned with
        // `read_record_batch` when the range starts on a page boundary.
        let batch_size = u32::try_from(batch_size.max(1)).unwrap_or(u32::MAX);
        let scoped = self.reader_for_io();
        let base_reader = scoped.as_ref().unwrap_or(&self.0);
        base_reader
            .read_stream_projected(
                ReadBatchParams::Range(range),
                batch_size,
                batch_readahead.max(1),
                projection,
                FilterExpression::no_filter(),
            )
            .await
    }

    /// One sequential read of the whole file, chunked into `batch_size` rows so
    /// batch `n` of the stream equals `read_record_batch(n, batch_size)`.
    async fn read_record_batch_stream(
        self: Arc<Self>,
        batch_size: u64,
        batch_readahead: u32,
    ) -> Result<Pin<Box<dyn lance_io::stream::RecordBatchStream>>> {
        let num_rows = CurrentFileReader::num_rows(&self.0) as usize;
        self.read_range_stream(0..num_rows, None, batch_size, batch_readahead)
            .await
    }

    fn with_batch_size_bytes(&self, bytes: u64) -> Option<Arc<dyn IndexReader>> {
        Some(Arc::new(Self(
            self.0.with_batch_size_bytes(bytes),
            self.1,
            self.2,
            self.3,
        )))
    }

    fn guarantees_byte_splitting(&self) -> bool {
        // The V2.0 decoder splits a batch before its i32 offsets overflow
        // (#9225). The V2.1+ structural decoder drains by row count, unless it
        // has a byte limit: without one, a multi-row batch of huge rows can
        // overflow inside one batch.
        self.0.metadata().version() == ConcreteFileVersion::V2_0
            || self
                .0
                .batch_size_bytes()
                .is_some_and(|bytes| bytes <= i32::MAX as u64)
    }

    // V2 format has removed the row group concept,
    // so here we assume each batch is with 4096 rows.
    async fn num_batches(&self, batch_size: u64) -> u32 {
        // Match `read_range_stream`: a zero batch size selects one row per batch.
        CurrentFileReader::num_rows(&self.0).div_ceil(batch_size.max(1)) as u32
    }

    fn num_rows(&self) -> usize {
        CurrentFileReader::num_rows(&self.0) as usize
    }

    fn schema(&self) -> &lance_core::datatypes::Schema {
        CurrentFileReader::schema(&self.0)
    }

    fn file_size_bytes(&self) -> Option<u64> {
        // The manifest records each index file's size and passes it to the reader
        // at open, so it's already in metadata here (no extra I/O).
        Some(self.0.metadata().file_size())
    }

    fn retained_size_bytes(&self) -> Option<usize> {
        let metadata = self.0.metadata();
        let total_pages: usize = metadata
            .column_infos
            .iter()
            .map(|col| col.page_infos.len())
            .sum();
        // Precharge decoded file metadata plus the lazily built per-page
        // scheduler pool slots (`RwLock<Weak<_>>` + `u64` row ends) and
        // `SingleGetIndex` arrays (`page_starts`, `page_ends`, `page_buffers`).
        let per_page_overhead = std::mem::size_of::<std::sync::RwLock<std::sync::Weak<()>>>()
            + 4 * std::mem::size_of::<u64>();
        Some(
            std::mem::size_of_val(self)
                .saturating_add(metadata.deep_size_of())
                .saturating_add(total_pages.saturating_mul(per_page_overhead))
                .saturating_add(self.1),
        )
    }
}

enum IndexCopyAdmission {
    Unbounded,
    Admitted(Option<u64>),
}

pub(crate) async fn copy_index_file_for_remap(
    source: &dyn IndexStore,
    name: &str,
    destination: &dyn IndexStore,
    strict: bool,
    admitted_size: Option<u64>,
) -> Result<IndexFile> {
    if strict
        && let Some(source) = source.as_any().downcast_ref::<LanceIndexStore>()
        && destination.as_any().is::<LanceIndexStore>()
    {
        return source
            .copy_index_file_to_inner(
                name,
                name,
                destination,
                None,
                IndexCopyAdmission::Admitted(admitted_size),
            )
            .await;
    }
    source.copy_index_file_to(name, name, destination).await
}

impl LanceIndexStore {
    async fn copy_index_file_to_inner(
        &self,
        name: &str,
        new_name: &str,
        dest_store: &dyn IndexStore,
        observer: Option<&dyn lance_io::storage::CopyObserver>,
        admission: IndexCopyAdmission,
    ) -> Result<IndexFile> {
        let path = self.index_file_path(name)?;

        match dest_store.as_any().downcast_ref::<Self>() {
            Some(dest_store) => {
                let dest_path = dest_store.index_file_path(new_name)?;
                let result = match admission {
                    IndexCopyAdmission::Unbounded => {
                        self.storage
                            .copy_bulk_with_observer(
                                &path,
                                &dest_store.storage,
                                &dest_path,
                                observer,
                            )
                            .await?
                    }
                    IndexCopyAdmission::Admitted(size) => {
                        self.storage
                            .copy_admitted_index_file(&path, &dest_store.storage, &dest_path, size)
                            .await?
                    }
                };
                let actual_size = result.size as u64;
                let copied_hint = self.lookup_verified_metadata_size(name, actual_size);
                {
                    let mut dest_written = dest_store
                        .written_metadata_sizes
                        .lock()
                        .expect("written_metadata_sizes lock poisoned");
                    dest_written.insert(
                        new_name.to_string(),
                        copied_hint.map(|meta_size| (actual_size, meta_size)),
                    );
                }
                let copied_summary = self
                    .opened_file_metadata
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(name)
                    .cloned();
                {
                    let mut dest_meta = dest_store
                        .opened_file_metadata
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    match copied_summary {
                        Some(summary) => {
                            dest_meta.insert(new_name.to_string(), summary);
                        }
                        None => {
                            dest_meta.remove(new_name);
                        }
                    }
                }
                Ok(IndexFile {
                    path: new_name.to_string(),
                    size_bytes: actual_size,
                })
            }
            _ => {
                let reader = self.open_index_file(name).await?;
                let mut writer = dest_store
                    .new_index_file(new_name, Arc::new(reader.schema().into()))
                    .await?;

                for offset in (0..reader.num_rows()).step_by(4096) {
                    let next_offset = min(offset + 4096, reader.num_rows());
                    let batch = reader.read_range(offset..next_offset, None).await?;
                    writer.write_record_batch(batch).await?;
                }
                writer.finish().await
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn scheduler_stats(&self) -> lance_io::scheduler::ScanStats {
        self.scheduler().stats()
    }

    pub(super) async fn open_bitmap_postings(&self, name: &str) -> Result<OpenedIndexFile> {
        self.open_index_file_inner(name, None, false, None).await
    }

    pub(super) fn recorded_file_size(&self, name: &str) -> Option<u64> {
        self.file_sizes.get(name).copied()
    }

    pub(super) fn has_payload_read_budget(&self) -> bool {
        self.payload_read_budget.is_some()
    }

    pub(super) async fn read_file_range(
        &self,
        name: &str,
        range: Range<u64>,
        known_file_size: Option<u64>,
    ) -> Result<Bytes> {
        let path = self.index_file_path(name)?;
        let reader = if let Some(size) = known_file_size
            .or_else(|| self.file_sizes.get(name).copied())
            .filter(|&s| s > 0)
        {
            self.storage.open_with_size_u64(&path, size).await?
        } else {
            self.storage.open(&path).await?
        };
        let file = self
            .scheduler()
            .open_reader(reader.into())
            .with_priority(self.io_priority);
        let file = match active_index_io_stats() {
            Some(stats) => file.with_io_stats(stats),
            None => file,
        };
        file.submit_single(range, 0).await
    }

    pub(crate) fn might_have_file(&self, name: &str) -> bool {
        self.file_sizes.is_empty() || self.file_sizes.contains_key(name)
    }

    pub(crate) fn can_prefetch_index_file(&self, name: &str) -> bool {
        !self.storage.is_local()
            && !self.readers_may_pin_local_files()
            && !self.has_custom_io_budget
            && self.payload_read_budget.is_none()
            && self.io_priority == 0
            && self.io_parallelism() >= 2
            && self.might_have_file(name)
    }

    async fn open_current_with_metadata(
        &self,
        file_scheduler: FileScheduler,
        path: Path,
        metadata: Arc<CachedFileMetadata>,
        options: FileReaderOptions,
        has_explicit_io_stats: bool,
    ) -> Result<Arc<CurrentIndexReader>> {
        let io = Arc::new(
            LanceEncodingsIo::new(file_scheduler).with_read_chunk_size(options.read_chunk_size),
        );
        let reader = CurrentFileReader::try_open_with_file_metadata(
            io,
            path,
            None,
            Arc::<DecoderPlugins>::default(),
            metadata,
            &self.scoped_metadata_cache,
            options,
        )
        .await?;
        Ok(Arc::new(CurrentIndexReader::from_reader_with_io_stats(
            reader,
            &self.storage,
            has_explicit_io_stats,
        )))
    }

    fn record_opened_file_metadata(&self, name: &str, summary: OpenedFileMetadataSummary) {
        self.opened_file_metadata
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name.to_string(), summary);
    }

    /// Speculatively open a current-format index file's metadata on an isolated
    /// single-slot `ScanScheduler` bounded by `prefetch_permits_for(&self.storage)`,
    /// so speculative I/O consumes zero slots of `self.scheduler` and holds at most
    /// one in-flight physical request per backend. Legacy V1 files return `Ok(None)`
    /// immediately to preserve existing lazy opening.
    pub(crate) async fn prefetch_index_file(
        &self,
        name: &str,
    ) -> Result<Option<Arc<dyn IndexReader>>> {
        if self.payload_read_budget.is_some() {
            return Ok(None);
        }
        let path = self.index_file_path(name)?;
        let options = FileReaderOptions::default();
        let metadata_key = IndexFileMetadataKey { path: &path };

        // Fast path: metadata already cached -> zero I/O, no extra scheduler.
        if let Some(metadata) = self.scoped_metadata_cache.get_with_key(&metadata_key).await {
            self.record_opened_file_metadata(name, summarize_file_metadata(&metadata));
            let known_size = CachedFileSize::new(metadata.file_size());
            let base_file_scheduler = self
                .scheduler()
                .open_file_with_priority(&path, self.io_priority, &known_size)
                .await?;
            let reader = self
                .open_current_with_metadata(base_file_scheduler, path, metadata, options, false)
                .await?;
            return Ok(Some(reader));
        }

        // Non-blocking permit: resolve lazily only on cold metadata cache miss
        // so normal store construction avoids touching the global registry mutex.
        let Ok(permit) = prefetch_permits_for(&self.storage).try_acquire_owned() else {
            return Ok(None);
        };

        let file_size = if let Some(&size) = self.file_sizes.get(name) {
            size
        } else {
            self.storage.size(&path).await?
        };
        let inner: Arc<dyn Reader> = self
            .storage
            .open_with_size_u64(&path, file_size)
            .await?
            .into();
        let guarded: Arc<dyn Reader> = Arc::new(PermitGuardedReader {
            inner: inner.clone(),
            permit: Arc::new(permit),
        });
        let prefetch_scheduler = ScanScheduler::new_with_io_parallelism(
            self.storage.clone(),
            SchedulerConfig::max_bandwidth(&self.storage),
            NonZeroU32::new(1).expect("1 is non-zero"),
        );
        let prefetch_file_scheduler = prefetch_scheduler
            .open_reader(guarded)
            .with_priority(self.io_priority);
        let prefetch_file_scheduler = match active_index_io_stats() {
            Some(stats) => prefetch_file_scheduler.with_io_stats(stats),
            None => prefetch_file_scheduler,
        };
        let prefetch_file_scheduler = if let Some(&recorded_size) = self.file_sizes.get(name)
            && let Some(read_size) = self.validated_metadata_read_size(
                name,
                recorded_size,
                prefetch_file_scheduler.metadata_read_size(),
                prefetch_file_scheduler.io_buffer_size(),
            ) {
            prefetch_file_scheduler.with_metadata_read_size(read_size)?
        } else {
            prefetch_file_scheduler
        };

        match versions::open_self_described_reader(
            prefetch_file_scheduler,
            Arc::<DecoderPlugins>::default(),
            &self.scoped_metadata_cache,
            options.clone(),
        )
        .await?
        {
            OpenedFileReader::V1 { .. } => Ok(None),
            OpenedFileReader::Current(reader) => {
                let metadata = reader.metadata().clone();
                self.record_opened_file_metadata(name, summarize_file_metadata(&metadata));
                self.scoped_metadata_cache
                    .insert_with_key(&metadata_key, metadata.clone())
                    .await;
                // Drop `reader` / `prefetch_scheduler` before rebinding bare `inner`
                // onto `self.scheduler` so `SmallReader`'s already-downloaded bytes
                // are preserved without retaining `PermitGuardedReader`, any
                // per-query `IoStatsRecorder`, or the isolated scheduler.
                drop(reader);
                drop(prefetch_scheduler);
                let base_file_scheduler = self
                    .scheduler()
                    .open_reader(inner)
                    .with_priority(self.io_priority);
                let rebound = self
                    .open_current_with_metadata(base_file_scheduler, path, metadata, options, false)
                    .await?;
                Ok(Some(rebound))
            }
        }
    }

    async fn open_index_file_inner(
        &self,
        name: &str,
        open_io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
        bind_returned_reader: bool,
        cached_metadata_source: Option<&LanceCache>,
    ) -> Result<OpenedIndexFile> {
        let (open_io_stats, bind_returned_reader) = match open_io_stats {
            Some(stats) => (Some(stats), bind_returned_reader),
            None => (active_index_io_stats(), false),
        };
        let path = self.index_file_path(name)?;
        // Use cached file size if available, otherwise unknown (requires HEAD
        // call, which also enforces per-request credential checks on rebound
        // stores that share `scoped_metadata_cache` without `file_sizes`).
        let cached_size = self
            .file_sizes
            .get(name)
            .map(|&size| CachedFileSize::new(size))
            .unwrap_or_else(CachedFileSize::unknown);
        let base_file_scheduler = match &self.payload_read_budget {
            Some(budget) => self
                .scheduler()
                .open_file_with_payload_read_budget(
                    &path,
                    self.io_priority,
                    &cached_size,
                    budget.clone(),
                )
                .await?
                .with_metadata_read_size(FOOTER_LEN)?,
            None => {
                self.scheduler()
                    .open_file_with_priority(&path, self.io_priority, &cached_size)
                    .await?
            }
        };
        let open_file_scheduler = match &open_io_stats {
            Some(stats) => base_file_scheduler.with_io_stats(stats.clone()),
            None => base_file_scheduler.clone(),
        };
        let options = FileReaderOptions {
            batch_size_bytes: self.read_batch_size_bytes,
            ..Default::default()
        };

        // Acquire cached metadata only AFTER the scheduler open await has
        // completed so credential checks run when `file_sizes` is absent and,
        // under a `PayloadReadBudget`, the returned `Arc<CachedFileMetadata>`
        // flows directly into `try_open_with_file_metadata`'s synchronous
        // budget reservation without crossing any `.await` point uncharged.
        let metadata_key = IndexFileMetadataKey { path: &path };
        let cached_metadata = if self.payload_read_budget.is_none() {
            self.scoped_metadata_cache.get_with_key(&metadata_key).await
        } else if let Some(cache) = cached_metadata_source {
            cache.get_with_key(&metadata_key).await
        } else {
            None
        };

        // Fast path: the file's metadata was decoded by an earlier open of this
        // same (immutable) file. Build the reader from it directly so that no
        // footer/schema/column-metadata bytes are fetched again. Under a
        // `PayloadReadBudget`, `try_open_with_file_metadata` admits and retains
        // the full cached metadata backing + base-projection schema workspace
        // before allocation.
        if let Some(metadata) = cached_metadata {
            if self.payload_read_budget.is_some() {
                if metadata.version == ConcreteFileVersion::V1 {
                    return Err(Error::not_supported(
                        "legacy index files cannot use admitted payload reads",
                    ));
                }
                if metadata.version != ConcreteFileVersion::V2_2 {
                    return Err(Error::backpressure(
                        "admitted index metadata requires the Lance v2.2 layout",
                    ));
                }
            }
            let (reader_scheduler, has_explicit_io_stats) =
                if bind_returned_reader && open_io_stats.is_some() {
                    (open_file_scheduler, true)
                } else {
                    (base_file_scheduler, false)
                };
            let reader = self
                .open_current_with_metadata(
                    reader_scheduler,
                    path,
                    metadata,
                    options,
                    has_explicit_io_stats,
                )
                .await?;
            self.record_opened_file_metadata(name, summarize_file_metadata(reader.0.metadata()));
            return Ok(OpenedIndexFile::Current(reader));
        }

        let open_file_scheduler = if self.payload_read_budget.is_none()
            && let Some(&file_size) = self.file_sizes.get(name)
            && let Some(read_size) = self.validated_metadata_read_size(
                name,
                file_size,
                open_file_scheduler.metadata_read_size(),
                open_file_scheduler.io_buffer_size(),
            ) {
            open_file_scheduler.with_metadata_read_size(read_size)?
        } else {
            open_file_scheduler
        };

        match versions::open_self_described_reader(
            open_file_scheduler,
            Arc::<DecoderPlugins>::default(),
            &self.scoped_metadata_cache,
            options.clone(),
        )
        .await?
        {
            OpenedFileReader::V1 { .. } => {
                if self.payload_read_budget.is_some() {
                    return Err(Error::not_supported(
                        "legacy index files cannot use admitted payload reads",
                    ));
                }
                self.record_opened_file_metadata(
                    name,
                    OpenedFileMetadataSummary {
                        version: ConcreteFileVersion::V1,
                        rewrite_output_bound_bytes: None,
                        metadata: Weak::new(),
                    },
                );
                // Legacy files are not cached; they are opened through the v1
                // reader which has its own (manifest-based) metadata handling.
                let reader = V1FileReader::try_new_self_described(
                    &self.storage,
                    &path,
                    Some(&self.scoped_metadata_cache),
                )
                .await?;
                Ok(OpenedIndexFile::Other(Arc::new(V1IndexReader(reader))))
            }
            OpenedFileReader::Current(reader) => {
                self.record_opened_file_metadata(name, summarize_file_metadata(reader.metadata()));
                if self.payload_read_budget.is_some() {
                    return Ok(OpenedIndexFile::Current(Arc::new(
                        CurrentIndexReader::from_reader_with_io_stats(
                            reader,
                            &self.storage,
                            open_io_stats.is_some(),
                        ),
                    )));
                }
                let metadata = reader.metadata().clone();
                self.scoped_metadata_cache
                    .insert_with_key(&metadata_key, metadata.clone())
                    .await;
                if open_io_stats.is_some() && !bind_returned_reader {
                    // Opening I/O was attributed to `open_io_stats`, but the caller
                    // intends to cache this reader across unrelated future queries:
                    // rebuild a zero-I/O handle on the unbound base scheduler so no
                    // per-request recorder is retained.
                    let unbound = self
                        .open_current_with_metadata(
                            base_file_scheduler,
                            path,
                            metadata,
                            options,
                            false,
                        )
                        .await?;
                    return Ok(OpenedIndexFile::Current(unbound));
                }
                Ok(OpenedIndexFile::Current(Arc::new(
                    CurrentIndexReader::from_reader_with_io_stats(
                        reader,
                        &self.storage,
                        open_io_stats.is_some() && bind_returned_reader,
                    ),
                )))
            }
        }
    }

    pub(crate) async fn open_index_file_opened(
        &self,
        name: &str,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<OpenedIndexFile> {
        let bind_returned_reader = io_stats.is_some();
        self.open_index_file_inner(name, io_stats, bind_returned_reader, None)
            .await
    }
}

pub(crate) async fn open_index_file_with_io_stats_and_budget_opened(
    store: &dyn IndexStore,
    name: &str,
    io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    payload_read_budget: Option<Arc<dyn PayloadReadBudget>>,
) -> Result<OpenedIndexFile> {
    if let Some(lance_store) = store.as_any().downcast_ref::<LanceIndexStore>() {
        return match payload_read_budget {
            Some(budget) => {
                // Reuse already-resident immutable file metadata from an
                // ordinary cached `LanceIndexStore` while preserving strict
                // uncached opens for stores that are already budget-isolated.
                let cached_metadata_source = lance_store
                    .payload_read_budget
                    .is_none()
                    .then_some(lance_store.scoped_metadata_cache.as_ref());
                let bind_returned_reader = io_stats.is_some();
                lance_store
                    .clone()
                    .with_payload_read_budget(budget)
                    .open_index_file_inner(
                        name,
                        io_stats,
                        bind_returned_reader,
                        cached_metadata_source,
                    )
                    .await
            }
            None => lance_store.open_index_file_opened(name, io_stats).await,
        };
    }
    if payload_read_budget.is_some() {
        return Err(Error::backpressure(
            "admitted sparse index reads require LanceIndexStore",
        ));
    }
    let reader = match io_stats {
        Some(stats) => store.open_index_file_with_io_stats(name, stats).await?,
        None => store.open_index_file(name).await?,
    };
    Ok(OpenedIndexFile::Other(reader))
}

#[async_trait]
impl IndexStore for LanceIndexStore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(self.clone())
    }

    fn is_same_storage_binding(&self, other: &dyn IndexStore) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            let same_budget = match (&self.payload_read_budget, &other.payload_read_budget) {
                (None, None) => true,
                (Some(left), Some(right)) => Arc::ptr_eq(left, right),
                _ => false,
            };
            same_budget
                && Arc::ptr_eq(&self.storage, &other.storage)
                && self.index_dir == other.index_dir
        })
    }

    fn readers_may_pin_local_files(&self) -> bool {
        self.storage.has_direct_local_paths()
    }

    fn can_cache_readers_in(&self, cache: &lance_core::cache::WeakLanceCache) -> bool {
        !self.readers_may_pin_local_files()
            && !self.has_custom_io_budget
            && self.payload_read_budget.is_none()
            && self.io_priority == 0
            && !cache.shares_backend_with(&self.caller_metadata_cache)
    }

    fn io_parallelism(&self) -> usize {
        self.storage.io_parallelism()
    }

    async fn new_index_file(
        &self,
        name: &str,
        schema: Arc<Schema>,
    ) -> Result<Box<dyn IndexWriter>> {
        let path = self.index_file_path(name)?;
        let schema = schema.as_ref().try_into()?;
        let raw_writer = self.storage.create(&path).await?;
        let (writer, upload_cap_exceeded): (
            Box<dyn lance_io::traits::Writer>,
            Option<Arc<Mutex<Option<String>>>>,
        ) = if let Some(cap_bytes) = self.upload_memory_cap_bytes
            && !storage_uses_local_writer(self.storage.as_ref())
        {
            let exceeded = Arc::new(Mutex::new(None));
            (
                Box::new(BoundedCloudUploadWriter {
                    path: name.to_string(),
                    inner: raw_writer,
                    storage: self.storage.clone(),
                    bytes_written: 0,
                    cap_bytes,
                    effective_parallelism: effective_object_writer_upload_parallelism(),
                    exceeded: exceeded.clone(),
                }),
                Some(exceeded),
            )
        } else {
            (raw_writer, None)
        };
        let writer = versions::create_writer(
            self.format_version,
            writer,
            schema,
            current_writer::FileWriterOptions {
                data_cache_bytes: self.write_buffer_size,
                ..Default::default()
            },
        )?;
        self.opened_file_metadata
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(name);
        Ok(Box::new(LanceIndexWriter {
            path: name.to_string(),
            inner: writer,
            written_metadata_sizes: self.written_metadata_sizes.clone(),
            upload_cap_exceeded,
            remap_budget_active: super::inverted::remap_budget::active(),
        }))
    }

    fn with_write_buffer_size(&self, bytes: u64) -> Result<Arc<dyn IndexStore>> {
        if bytes == 0 {
            return Err(Error::invalid_input("writer buffer must be positive"));
        }
        Ok(Arc::new(Self {
            write_buffer_size: Some(bytes),
            ..self.clone()
        }))
    }

    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        // The `scheduler` is shared (`Arc`), so this clone is cheap and the new
        // priority only affects requests this clone submits.
        Arc::new(Self {
            io_priority,
            ..self.clone()
        })
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        // Unlike `with_io_priority`, this cannot share `scheduler`: the budget belongs to the
        // scheduler. The object store underneath is still shared.
        let mut config = SchedulerConfig::new(bytes);
        if let Some(scheduler) = self.scheduler.get() {
            // Preserve a budgeted store's standard queue without opening an unused scheduler.
            config.use_lite_scheduler = Some(scheduler.uses_lite_scheduler());
        }
        Arc::new(Self {
            scheduler: Arc::new(OnceLock::from(ScanScheduler::new(
                self.storage.clone(),
                config,
            ))),
            has_custom_io_budget: true,
            ..self.clone()
        })
    }

    async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
        self.open_index_file_inner(name, None, false, None)
            .await
            .map(OpenedIndexFile::into_reader)
    }

    async fn open_index_file_with_io_stats(
        &self,
        name: &str,
        stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> Result<Arc<dyn IndexReader>> {
        self.open_index_file_inner(name, Some(stats), true, None)
            .await
            .map(OpenedIndexFile::into_reader)
    }

    async fn open_index_file_recording_open(
        &self,
        name: &str,
        open_stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> Result<Arc<dyn IndexReader>> {
        self.open_index_file_inner(name, Some(open_stats), false, None)
            .await
            .map(OpenedIndexFile::into_reader)
    }

    async fn copy_index_file(&self, name: &str, dest_store: &dyn IndexStore) -> Result<IndexFile> {
        self.copy_index_file_to(name, name, dest_store).await
    }

    async fn copy_index_file_to(
        &self,
        name: &str,
        new_name: &str,
        dest_store: &dyn IndexStore,
    ) -> Result<IndexFile> {
        self.copy_index_file_to_with_observer(name, new_name, dest_store, None)
            .await
    }

    async fn copy_index_file_to_with_observer(
        &self,
        name: &str,
        new_name: &str,
        dest_store: &dyn IndexStore,
        observer: Option<&dyn lance_io::storage::CopyObserver>,
    ) -> Result<IndexFile> {
        self.copy_index_file_to_inner(
            name,
            new_name,
            dest_store,
            observer,
            IndexCopyAdmission::Unbounded,
        )
        .await
    }

    async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
        let path = self.index_file_path(name)?;
        let new_path = self.index_file_path(new_name)?;
        let result = self
            .storage
            .copy_bulk(&path, &self.storage, &new_path)
            .await?;
        self.storage.delete(&path).await?;
        let actual_size = result.size as u64;
        let renamed_hint = self.lookup_verified_metadata_size(name, actual_size);
        {
            let mut written = self
                .written_metadata_sizes
                .lock()
                .expect("written_metadata_sizes lock poisoned");
            if name != new_name {
                written.insert(name.to_string(), None);
            }
            written.insert(
                new_name.to_string(),
                renamed_hint.map(|meta_size| (actual_size, meta_size)),
            );
        }
        {
            let mut meta = self
                .opened_file_metadata
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(summary) = meta.remove(name) {
                meta.insert(new_name.to_string(), summary);
            } else if name != new_name {
                meta.remove(new_name);
            }
        }
        Ok(IndexFile {
            path: new_name.to_string(),
            size_bytes: actual_size,
        })
    }

    async fn delete_index_file(&self, name: &str) -> Result<()> {
        let path = self.index_file_path(name)?;
        self.storage.delete(&path).await?;
        self.written_metadata_sizes
            .lock()
            .expect("written_metadata_sizes lock poisoned")
            .insert(name.to_string(), None);
        self.opened_file_metadata
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(name);
        Ok(())
    }

    async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
        let files = list_index_files_with_sizes(&self.storage, &self.index_dir).await?;
        Ok(files
            .into_iter()
            .map(|f| IndexFile {
                path: f.path,
                size_bytes: f.size_bytes,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {

    use std::{collections::HashMap, ops::Bound};

    use crate::metrics::NoOpMetricsCollector;
    use crate::pbold;
    use crate::scalar::bitmap::BitmapIndexPlugin;
    use crate::scalar::btree::{BTreeIndexPlugin, BTreeParameters};
    use crate::scalar::inverted::FtsSearchMemory;
    use crate::scalar::label_list::LabelListIndexPlugin;
    use crate::scalar::registry::{BasicTrainer, ScalarIndexPlugin, VALUE_COLUMN_NAME};
    use crate::scalar::{
        LabelListQuery, SargableQuery, ScalarIndex, SearchOptions, SearchResult,
        bitmap::BitmapIndex,
        btree::{DEFAULT_BTREE_BATCH_SIZE, train_btree_index},
    };

    use super::*;
    use arrow::{buffer::ScalarBuffer, datatypes::UInt8Type};
    use arrow_array::{
        Int32Array, ListArray, RecordBatchIterator, RecordBatchReader, StringArray, UInt64Array,
        cast::AsArray,
        types::{Int32Type, UInt64Type},
    };
    use arrow_schema::Schema as ArrowSchema;
    use arrow_schema::{DataType, Field, TimeUnit};
    use arrow_select::take::TakeOptions;
    use datafusion_common::ScalarValue;
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use futures::FutureExt;
    use lance_core::ROW_ADDR;
    use lance_core::utils::row_addr_remap::RowAddrRemap;
    use lance_core::utils::tempfile::TempDir;
    use lance_datagen::{ArrayGeneratorExt, BatchCount, ByteCount, RowCount, array, gen_batch};
    use lance_select::{RowAddrTreeMap, RowSetOps};

    fn test_store(tempdir: &TempDir) -> Arc<dyn IndexStore> {
        let test_path = tempdir.obj_path();
        let (storage, test_path) = Storage::from_uri(test_path.as_ref())
            .now_or_never()
            .unwrap()
            .unwrap();
        let cache = Arc::new(lance_core::cache::LanceCache::with_capacity(
            128 * 1024 * 1024,
        ));
        Arc::new(LanceIndexStore::new(storage, test_path, cache))
    }

    #[tokio::test]
    async fn default_scheduler_is_shared_and_starts_on_first_read() -> Result<()> {
        let tempdir = TempDir::default();
        let (_, store) = concrete_test_store(&tempdir);
        let view =
            store.for_index_dir(store.index_dir.clone(), store.caller_metadata_cache.clone());
        let batch = arrow_array::record_batch!(("values", UInt64, [1, 2, 3]))?;
        let mut writer = store.new_index_file("values.lance", batch.schema()).await?;
        writer.write_record_batch(batch.clone()).await?;
        writer.finish().await?;
        assert!(store.scheduler.get().is_none());
        assert!(view.scheduler.get().is_none());

        let reader = view.open_index_file("values.lance").await?;
        assert_eq!(reader.read_range(0..batch.num_rows(), None).await?, batch);
        assert!(Arc::ptr_eq(
            store.scheduler.get().unwrap(),
            view.scheduler.get().unwrap(),
        ));
        Ok(())
    }

    #[tokio::test]
    async fn cold_index_open_admits_the_footer_even_when_an_ordinary_reader_is_cached() {
        let store = LanceIndexStore::new(
            Arc::new(Storage::memory()),
            Path::from("admitted-index"),
            Arc::new(LanceCache::with_capacity(1024 * 1024)),
        );
        let batch = arrow_array::record_batch!(("value", UInt32, [7, 8])).unwrap();
        let mut writer = store
            .new_index_file("docs.lance", batch.schema())
            .await
            .unwrap();
        writer.write_record_batch(batch).await.unwrap();
        writer.finish().await.unwrap();
        let reader = store.open_index_file("docs.lance").await.unwrap();
        assert_eq!(reader.num_rows(), 2);

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let admitted = store.clone().with_payload_read_budget(memory);
        assert!(!store.is_same_storage_binding(&admitted));
        let before = admitted.scheduler_stats();
        let Err(err) = admitted.open_index_file("docs.lance").await else {
            panic!("the footer read bypassed the request budget");
        };
        assert!(matches!(err, Error::External { .. }), "{err}");
        assert!(err.to_string().contains("FTS search"), "{err}");
        assert_eq!(admitted.scheduler_stats().iops, before.iops);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn admitted_sparse_open_reuses_cached_metadata_while_admitting_schema_and_payloads() {
        let tempdir = TempDir::default();
        let (storage, base_store) = concrete_test_store(&tempdir);
        let store = LanceIndexStore::with_format_version(
            storage.clone(),
            base_store.index_dir.clone(),
            Arc::new(LanceCache::with_capacity(1024 * 1024)),
            ConcreteFileVersion::V2_2,
        );
        let batch = arrow_array::record_batch!(("value", UInt64, [11, 22])).unwrap();
        let mut writer = store
            .new_index_file("docs.lance", batch.schema())
            .await
            .unwrap();
        writer.write_record_batch(batch.clone()).await.unwrap();
        let docs_file = writer.finish().await.unwrap();
        let store = store.with_file_sizes(HashMap::from([(
            docs_file.path.clone(),
            docs_file.size_bytes,
        )]));

        // Warm `store.scoped_metadata_cache` through an ordinary open and
        // establish a positive cold-read IOPS control on the tracked backend.
        let _ = storage.io_stats_incremental();
        let ordinary = store.open_index_file("docs.lance").await.unwrap();
        assert_eq!(ordinary.num_rows(), 2);
        assert!(
            storage.io_stats_incremental().read_iops > 0,
            "cold open must record positive read IOPS on tracked storage"
        );

        // 1. A zero-byte pool fails closed at open before cloning the cached
        //    schema projection, with zero storage IOPS and zero leaked bytes.
        let zero_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
        let zero_budget = FtsSearchMemory::for_pool(&zero_pool).unwrap();
        let Err(err) = open_index_file_with_io_stats_and_budget_opened(
            &store,
            "docs.lance",
            None,
            Some(zero_budget),
        )
        .await
        else {
            panic!("cached open bypassed the schema projection reservation");
        };
        assert!(matches!(err, Error::External { .. }), "{err}");
        assert!(err.to_string().contains("FTS search"), "{err}");
        assert_eq!(storage.io_stats_incremental().read_iops, 0);
        assert_eq!(zero_pool.reserved(), 0);

        // 2. Warm, wide-schema `docs.lance` (128 covering columns + 32 KiB
        //    schema metadata) refuses a cached open when remaining pool
        //    capacity cannot hold the cloned base-projection schema.
        let mut wide_fields = vec![Field::new("value", DataType::UInt64, false)];
        let mut wide_columns: Vec<arrow_array::ArrayRef> =
            vec![Arc::new(UInt64Array::from(vec![11, 22]))];
        for i in 0..128 {
            wide_fields.push(Field::new(format!("cover_{i:03}"), DataType::UInt64, false));
            wide_columns.push(Arc::new(UInt64Array::from(vec![i as u64, i as u64 + 1])));
        }
        let wide_schema = Arc::new(ArrowSchema::new_with_metadata(
            wide_fields,
            HashMap::from([("wide_meta".to_string(), "m".repeat(32 << 10))]),
        ));
        let wide_batch = RecordBatch::try_new(wide_schema.clone(), wide_columns).unwrap();
        let mut wide_writer = store
            .new_index_file("wide_docs.lance", wide_schema)
            .await
            .unwrap();
        wide_writer.write_record_batch(wide_batch).await.unwrap();
        let wide_file = wide_writer.finish().await.unwrap();
        let store = store.with_file_sizes(HashMap::from([
            (docs_file.path.clone(), docs_file.size_bytes),
            (wide_file.path.clone(), wide_file.size_bytes),
        ]));
        let _ = storage.io_stats_incremental();
        let wide_ordinary = store.open_index_file("wide_docs.lance").await.unwrap();
        let wide_schema_bytes = wide_ordinary.schema().deep_size_of();
        assert!(wide_schema_bytes >= 32 << 10);
        assert!(
            storage.io_stats_incremental().read_iops > 0,
            "cold wide open must record positive read IOPS on tracked storage"
        );

        let tight_wide_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(wide_schema_bytes));
        let tight_wide_budget = FtsSearchMemory::for_pool(&tight_wide_pool).unwrap();
        let Err(err) = open_index_file_with_io_stats_and_budget_opened(
            &store,
            "wide_docs.lance",
            None,
            Some(tight_wide_budget),
        )
        .await
        else {
            panic!("wide cached open bypassed base-projection budget");
        };
        assert!(matches!(err, Error::External { .. }), "{err}");
        assert!(err.to_string().contains("FTS search"), "{err}");
        assert_eq!(storage.io_stats_incremental().read_iops, 0);
        assert_eq!(tight_wide_pool.reserved(), 0);

        // 3. Under an ample pool, cached open performs zero metadata I/O,
        //    retains the base-projection reservation across reader lifetime,
        //    admits payload reads, and releases all reservations on drop.
        let ample_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 << 20));
        let ample_budget = FtsSearchMemory::for_pool(&ample_pool).unwrap();
        let ample_opened = open_index_file_with_io_stats_and_budget_opened(
            &store,
            "wide_docs.lance",
            None,
            Some(ample_budget),
        )
        .await
        .unwrap();
        assert_eq!(storage.io_stats_incremental().read_iops, 0);
        let open_reserved = ample_pool.reserved();
        assert!(open_reserved >= wide_schema_bytes);
        let read = ample_opened
            .as_reader()
            .read_range(0..2, Some(&["value"]))
            .await
            .unwrap();
        assert!(
            storage.io_stats_incremental().read_iops > 0,
            "successful payload read must record positive read IOPS and drain stats"
        );
        assert_eq!(read.num_columns(), 1);
        assert_eq!(
            read.column(0)
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[11, 22]
        );
        assert!(ample_pool.reserved() > open_reserved);
        drop(read);
        assert_eq!(ample_pool.reserved(), open_reserved);
        drop(ample_opened);
        assert_eq!(ample_pool.reserved(), 0);

        // 4. A pool sized only for the base-projection open admits the cached
        //    open with zero IOPS, refuses the subsequent payload read with
        //    zero payload IOPS, and releases cleanly on drop.
        let open_only_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(open_reserved));
        let open_only_budget = FtsSearchMemory::for_pool(&open_only_pool).unwrap();
        let open_only_reader = open_index_file_with_io_stats_and_budget_opened(
            &store,
            "wide_docs.lance",
            None,
            Some(open_only_budget),
        )
        .await
        .unwrap();
        assert_eq!(storage.io_stats_incremental().read_iops, 0);
        assert_eq!(open_only_pool.reserved(), open_reserved);
        let err = open_only_reader
            .as_reader()
            .read_range(0..2, Some(&["value"]))
            .await
            .unwrap_err();
        assert!(matches!(err, Error::External { .. }), "{err}");
        assert!(err.to_string().contains("FTS search"), "{err}");
        assert_eq!(storage.io_stats_incremental().read_iops, 0);
        drop(open_only_reader);
        assert_eq!(open_only_pool.reserved(), 0);
    }

    #[tokio::test]
    async fn admitted_sparse_open_pins_cached_metadata_across_eviction_and_detached_decode() {
        let tempdir = TempDir::default();
        let (storage, base_store) = concrete_test_store(&tempdir);
        let mut store = LanceIndexStore::with_format_version(
            storage.clone(),
            base_store.index_dir.clone(),
            Arc::new(LanceCache::with_capacity(4 << 20)),
            ConcreteFileVersion::V2_2,
        );
        store.write_buffer_size = Some(1024);

        // Build a narrow-schema V2.2 file with many pages so decoded column /
        // page metadata dominates the tiny 1-column schema.
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "value",
            DataType::UInt64,
            false,
        )]));
        let mut writer = store
            .new_index_file("many_pages.lance", schema.clone())
            .await
            .unwrap();
        for page_idx in 0..64u64 {
            let values: Vec<u64> = (0..256u64).map(|i| page_idx * 1000 + i).collect();
            let batch =
                RecordBatch::try_new(schema.clone(), vec![Arc::new(UInt64Array::from(values))])
                    .unwrap();
            writer.write_record_batch(batch).await.unwrap();
        }
        let many_pages_file = writer.finish().await.unwrap();
        let store = store.with_file_sizes(HashMap::from([(
            many_pages_file.path.clone(),
            many_pages_file.size_bytes,
        )]));

        let _ = storage.io_stats_incremental();
        let ordinary = store.open_index_file("many_pages.lance").await.unwrap();
        assert_eq!(ordinary.num_rows(), 64 * 256);
        assert!(
            storage.io_stats_incremental().read_iops > 0,
            "cold many-page open must record positive read IOPS on tracked storage"
        );
        let metadata_key = IndexFileMetadataKey {
            path: &store.index_file_path("many_pages.lance").unwrap(),
        };
        let cached_meta = store
            .scoped_metadata_cache
            .get_with_key(&metadata_key)
            .await
            .expect("ordinary open warms scoped_metadata_cache");
        assert!(
            cached_meta.column_infos[0].page_infos.len() >= 32,
            "expected many pages, got {}",
            cached_meta.column_infos[0].page_infos.len()
        );
        let schema_bytes = cached_meta.file_schema.deep_size_of();
        let metadata_bytes = cached_meta.deep_size_of();
        assert!(
            metadata_bytes > schema_bytes * 6,
            "expected many-page metadata ({metadata_bytes}) to dominate narrow schema ({schema_bytes})"
        );

        // A pool that fits the narrow schema copies (4x schema) but cannot pin
        // the many-page CachedFileMetadata backing must refuse at open with 0 IOPS.
        let schema_only_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(schema_bytes * 4));
        let schema_only_budget = FtsSearchMemory::for_pool(&schema_only_pool).unwrap();
        let Err(err) = open_index_file_with_io_stats_and_budget_opened(
            &store,
            "many_pages.lance",
            None,
            Some(schema_only_budget),
        )
        .await
        else {
            panic!("cached open did not reserve full CachedFileMetadata backing");
        };
        assert!(matches!(err, Error::External { .. }), "{err}");
        assert!(err.to_string().contains("FTS search"), "{err}");
        assert_eq!(storage.io_stats_incremental().read_iops, 0);
        assert_eq!(schema_only_pool.reserved(), 0);

        // Under an ample pool, cached open pins full metadata backing with zero
        // metadata I/O. Evicting the cache entry and dropping both the reader
        // and original batch still keeps the metadata reservation alive while
        // a detached decoded slice lives, then releases cleanly to 0 on drop.
        let ample_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 << 20));
        let ample_budget = FtsSearchMemory::for_pool(&ample_pool).unwrap();
        let opened = open_index_file_with_io_stats_and_budget_opened(
            &store,
            "many_pages.lance",
            None,
            Some(ample_budget),
        )
        .await
        .unwrap();
        assert_eq!(storage.io_stats_incremental().read_iops, 0);
        let open_reserved = ample_pool.reserved();
        assert!(
            open_reserved >= metadata_bytes,
            "expected open reservation ({open_reserved}) >= CachedFileMetadata size ({metadata_bytes})"
        );

        // Evict the metadata cache while the budgeted reader is active.
        drop(cached_meta);
        drop(ordinary);
        store.scoped_metadata_cache.clear().await;
        assert!(
            store
                .scoped_metadata_cache
                .get_with_key(&metadata_key)
                .await
                .is_none()
        );
        assert_eq!(ample_pool.reserved(), open_reserved);

        let batch = opened
            .as_reader()
            .read_range(10..14, Some(&["value"]))
            .await
            .unwrap();
        let detached = batch.column(0).slice(1, 2);
        assert_eq!(
            detached.as_primitive::<UInt64Type>().values().as_ref(),
            &[11, 12]
        );
        let with_decode = ample_pool.reserved();
        assert!(with_decode > open_reserved);

        // Drop the reader and source batch; the detached slice must keep both
        // the decode reservation and the pinned metadata reservation alive.
        drop(batch);
        drop(opened);
        assert!(
            ample_pool.reserved() >= open_reserved,
            "detached decode lease dropped metadata reservation after eviction: {} < {}",
            ample_pool.reserved(),
            open_reserved
        );

        drop(detached);
        assert_eq!(ample_pool.reserved(), 0);
    }

    #[tokio::test]
    async fn admitted_sparse_open_accounts_for_compact_all_null_page_vec_capacity() {
        let tempdir = TempDir::default();
        let (storage, base_store) = concrete_test_store(&tempdir);
        let mut store = LanceIndexStore::with_format_version(
            storage.clone(),
            base_store.index_dir.clone(),
            Arc::new(LanceCache::with_capacity(8 << 20)),
            ConcreteFileVersion::V2_2,
        );
        store.write_buffer_size = Some(1);

        // Write 513 pages of 64 rows each (immediately above the 512 Vec growth
        // boundary) across three covering columns:
        // - `cover_nulls`: compact all-null ConstantLayout pages with empty
        //   per-page `Arc<[(u64, u64)]>` slices and `cm.pages.capacity() >= 1024`.
        // - `cover_rle`: repetitive wide UInt64 runs that encode as V2.2 RLE
        //   MiniBlock pages (boxed `Rle` + two boxed child encodings).
        // - `cover_const`: constant inline UInt64 pages promoted via an
        //   ordinary read so `Bytes` allocates its 3-word `Shared` header.
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("cover_nulls", DataType::UInt64, true),
            Field::new("cover_rle", DataType::UInt64, false),
            Field::new("cover_const", DataType::UInt64, false),
        ]));
        let mut rle_values = Vec::with_capacity(64);
        rle_values.extend(std::iter::repeat_n(0x1111_2222_3333_4444_u64, 32));
        rle_values.extend(std::iter::repeat_n(0x5555_6666_7777_8888_u64, 32));
        let mixed_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::new_null(64)),
                Arc::new(UInt64Array::from(rle_values)),
                Arc::new(UInt64Array::from(vec![0xDEAD_BEEF_CAFE_BABE_u64; 64])),
            ],
        )
        .unwrap();
        let mut writer = store
            .new_index_file("compact_null_pages.lance", schema)
            .await
            .unwrap();
        for _ in 0..513 {
            writer
                .write_record_batch(mixed_batch.clone())
                .await
                .unwrap();
        }
        let compact_file = writer.finish().await.unwrap();
        let store = store.with_file_sizes(HashMap::from([(
            compact_file.path.clone(),
            compact_file.size_bytes,
        )]));

        let _ = storage.io_stats_incremental();
        let ordinary = store
            .open_index_file("compact_null_pages.lance")
            .await
            .unwrap();
        assert_eq!(ordinary.num_rows(), 513 * 64);
        assert!(
            storage.io_stats_incremental().read_iops > 0,
            "cold mixed open must record positive read IOPS on tracked storage"
        );
        // Perform an ordinary read across the inline constant pages so
        // `Bytes::clone` promotes their buffers to 3-word `Shared` headers.
        let const_warmup = ordinary
            .read_range(0..(513 * 64), Some(&["cover_const"]))
            .await
            .unwrap();
        assert_eq!(const_warmup.num_rows(), 513 * 64);
        drop(const_warmup);
        let _ = storage.io_stats_incremental();

        let metadata_key = IndexFileMetadataKey {
            path: &store.index_file_path("compact_null_pages.lance").unwrap(),
        };
        let cached_meta = store
            .scoped_metadata_cache
            .get_with_key(&metadata_key)
            .await
            .expect("ordinary open warms scoped_metadata_cache");

        // Verify the real V2.2 fixture produces compact all-null pages above
        // the 512 capacity growth boundary, RLE MiniBlock pages, and inline constants.
        let null_cm = &cached_meta.column_metadatas[0];
        assert_eq!(null_cm.pages.len(), 513);
        assert!(
            null_cm.pages.capacity() >= 1024,
            "expected prost repeated page decode capacity >= 1024, got {}",
            null_cm.pages.capacity()
        );
        assert!(
            null_cm
                .pages
                .iter()
                .all(|page| page.buffer_offsets.is_empty() && page.buffer_sizes.is_empty()),
            "expected compact constant all-null pages with zero payload buffers"
        );

        use lance_encoding::decoder::{ColumnInfo, PageEncoding, PageInfo};
        use lance_encoding::format::metadata as enc_meta;
        use lance_file::format::pbfile;
        use prost::Message;

        let mut saw_rle_page = false;
        let mut saw_inline_const_page = false;
        fn compressive_boxes_lower_bound(enc: &enc_meta::CompressiveEncoding) -> usize {
            use enc_meta::compressive_encoding::Compression;
            let opt_boxed = |child: &Option<Box<enc_meta::CompressiveEncoding>>| {
                child.as_deref().map_or(0, |inner| {
                    size_of::<enc_meta::CompressiveEncoding>()
                        + compressive_boxes_lower_bound(inner)
                })
            };
            match &enc.compression {
                Some(Compression::Rle(v)) => {
                    size_of::<enc_meta::Rle>() + opt_boxed(&v.values) + opt_boxed(&v.run_lengths)
                }
                Some(Compression::Dictionary(v)) => {
                    size_of::<enc_meta::Dictionary>() + opt_boxed(&v.indices) + opt_boxed(&v.items)
                }
                Some(Compression::Fsst(v)) => {
                    size_of::<enc_meta::Fsst>() + v.symbol_table.len() + opt_boxed(&v.values)
                }
                Some(Compression::Variable(v)) => {
                    size_of::<enc_meta::Variable>() + opt_boxed(&v.offsets)
                }
                Some(Compression::General(v)) => {
                    size_of::<enc_meta::General>() + opt_boxed(&v.values)
                }
                Some(Compression::FixedSizeList(v)) => {
                    size_of::<enc_meta::FixedSizeList>() + opt_boxed(&v.values)
                }
                Some(Compression::PackedStruct(v)) => {
                    size_of::<enc_meta::PackedStruct>()
                        + v.bits_per_value.capacity() * size_of::<u64>()
                        + opt_boxed(&v.values)
                }
                Some(Compression::MonotonicDelta(v)) => {
                    size_of::<enc_meta::MonotonicDelta>() + opt_boxed(&v.deltas)
                }
                Some(Compression::AxisDelta(v)) => {
                    size_of::<enc_meta::AxisDelta>() + opt_boxed(&v.values)
                }
                Some(Compression::Pcodec(v)) => {
                    size_of::<enc_meta::Pcodec>() + opt_boxed(&v.values)
                }
                _ => 0,
            }
        }

        // Compute an independent backing-size lower bound directly from live
        // Vec capacities, per-slice Arc headers, 3-word Bytes Shared headers,
        // and nested Box allocations (without `CachedFileMetadata::deep_size_of()`).
        let arc_hdr = 2 * size_of::<usize>();
        let bytes_shared_hdr = 3 * size_of::<usize>();
        let null_pb_backing: usize = null_cm.pages.capacity()
            * size_of::<pbfile::column_metadata::Page>()
            + null_cm
                .pages
                .iter()
                .map(
                    |page| match page.encoding.as_ref().and_then(|e| e.location.as_ref()) {
                        Some(pbfile::encoding::Location::Direct(direct)) => {
                            direct.encoding.capacity()
                        }
                        _ => 0,
                    },
                )
                .sum::<usize>();
        assert!(
            null_pb_backing > null_cm.encoded_len() * 4,
            "compact all-null page backing ({null_pb_backing}) must exceed 4x wire proxy ({})",
            null_cm.encoded_len() * 4
        );

        let total_pb_backing: usize = cached_meta.column_metadatas.capacity()
            * size_of::<pbfile::ColumnMetadata>()
            + cached_meta
                .column_metadatas
                .iter()
                .map(|cm| {
                    let col_enc = cm.encoding.as_ref().map_or(0, |e| match &e.location {
                        Some(pbfile::encoding::Location::Direct(d)) => d.encoding.capacity(),
                        _ => 0,
                    });
                    let pages_children: usize = cm
                        .pages
                        .iter()
                        .map(|page| {
                            let enc = page.encoding.as_ref().map_or(0, |e| match &e.location {
                                Some(pbfile::encoding::Location::Direct(d)) => {
                                    d.encoding.capacity()
                                }
                                _ => 0,
                            });
                            page.buffer_offsets.capacity() * size_of::<u64>()
                                + page.buffer_sizes.capacity() * size_of::<u64>()
                                + enc
                        })
                        .sum();
                    col_enc
                        + cm.buffer_offsets.capacity() * size_of::<u64>()
                        + cm.buffer_sizes.capacity() * size_of::<u64>()
                        + cm.pages.capacity() * size_of::<pbfile::column_metadata::Page>()
                        + pages_children
                })
                .sum::<usize>();

        let total_col_infos_backing: usize = cached_meta.column_infos.capacity()
            * size_of::<Arc<ColumnInfo>>()
            + cached_meta
                .column_infos
                .iter()
                .map(|col| {
                    let pages_bytes: usize = col
                        .page_infos
                        .iter()
                        .map(|page| {
                            let enc_bytes = match &page.encoding {
                                PageEncoding::Structural(layout) => {
                                    let nested = match &layout.layout {
                                        Some(enc_meta::page_layout::Layout::MiniBlockLayout(v)) => {
                                            if matches!(
                                                v.value_compression
                                                    .as_ref()
                                                    .and_then(|c| c.compression.as_ref()),
                                                Some(
                                                    enc_meta::compressive_encoding::Compression::Rle(_)
                                                )
                                            ) {
                                                saw_rle_page = true;
                                            }
                                            v.layers.capacity() * size_of::<i32>()
                                                + v.rep_compression
                                                    .as_ref()
                                                    .map_or(0, compressive_boxes_lower_bound)
                                                + v.def_compression
                                                    .as_ref()
                                                    .map_or(0, compressive_boxes_lower_bound)
                                                + v.value_compression
                                                    .as_ref()
                                                    .map_or(0, compressive_boxes_lower_bound)
                                                + v.dictionary
                                                    .as_ref()
                                                    .map_or(0, compressive_boxes_lower_bound)
                                        }
                                        Some(enc_meta::page_layout::Layout::FullZipLayout(v)) => {
                                            v.layers.capacity() * size_of::<i32>()
                                                + v.value_compression
                                                    .as_ref()
                                                    .map_or(0, compressive_boxes_lower_bound)
                                        }
                                        Some(enc_meta::page_layout::Layout::ConstantLayout(v)) => {
                                            let inline = v.inline_value.as_ref().map_or(0, |b| {
                                                if b.is_empty() {
                                                    0
                                                } else {
                                                    saw_inline_const_page = true;
                                                    bytes_shared_hdr + b.len()
                                                }
                                            });
                                            v.layers.capacity() * size_of::<i32>() + inline
                                        }
                                        _ => 0,
                                    };
                                    size_of::<enc_meta::PageLayout>() + nested
                                }
                                _ => 0,
                            };
                            arc_hdr
                                + page.buffer_offsets_and_sizes.len() * size_of::<(u64, u64)>()
                                + enc_bytes
                        })
                        .sum();
                    arc_hdr
                        + size_of::<ColumnInfo>()
                        + arc_hdr
                        + col.page_infos.len() * size_of::<PageInfo>()
                        + arc_hdr
                        + col.buffer_offsets_and_sizes.len() * size_of::<(u64, u64)>()
                        + pages_bytes
                })
                .sum::<usize>();
        assert!(
            saw_rle_page,
            "expected repetitive UInt64 fixture to emit V2.2 RLE pages"
        );
        assert!(
            saw_inline_const_page,
            "expected constant UInt64 fixture to emit inline ConstantLayout pages"
        );

        let independent_lower_bound = arc_hdr
            + size_of::<lance_file::reader::CachedFileMetadata>()
            + arc_hdr
            + size_of::<lance_core::datatypes::Schema>()
            + total_pb_backing
            + total_col_infos_backing;
        let _ = storage.io_stats_incremental();

        // A pool one byte shy of the independent backing lower bound must
        // refuse the cached open with zero storage IOPS and zero leaked bytes.
        let undersized_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(independent_lower_bound - 1));
        let undersized_budget = FtsSearchMemory::for_pool(&undersized_pool).unwrap();
        let Err(err) = open_index_file_with_io_stats_and_budget_opened(
            &store,
            "compact_null_pages.lance",
            None,
            Some(undersized_budget),
        )
        .await
        else {
            panic!("cached open undercounted compact/RLE/inline-const page backing");
        };
        assert!(matches!(err, Error::External { .. }), "{err}");
        assert!(err.to_string().contains("FTS search"), "{err}");
        assert_eq!(storage.io_stats_incremental().read_iops, 0);
        assert_eq!(undersized_pool.reserved(), 0);

        // Under an ample pool, cached open reserves at least the independent
        // lower bound with 0 IOPS and holds it across cache eviction until drop.
        let ample_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 << 20));
        let ample_budget = FtsSearchMemory::for_pool(&ample_pool).unwrap();
        let opened = open_index_file_with_io_stats_and_budget_opened(
            &store,
            "compact_null_pages.lance",
            None,
            Some(ample_budget),
        )
        .await
        .unwrap();
        assert_eq!(storage.io_stats_incremental().read_iops, 0);
        let open_reserved = ample_pool.reserved();
        assert!(
            open_reserved >= independent_lower_bound,
            "open reservation ({open_reserved}) fell below independent backing lower bound ({independent_lower_bound})"
        );

        drop(cached_meta);
        drop(ordinary);
        store.scoped_metadata_cache.clear().await;
        assert_eq!(ample_pool.reserved(), open_reserved);
        let read = opened
            .as_reader()
            .read_range(0..4, Some(&["cover_nulls", "cover_rle", "cover_const"]))
            .await
            .unwrap();
        assert_eq!(read.num_rows(), 4);
        assert_eq!(read.column(0).null_count(), 4);
        assert_eq!(
            read.column(1)
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[0x1111_2222_3333_4444_u64; 4]
        );
        assert_eq!(
            read.column(2)
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[0xDEAD_BEEF_CAFE_BABE_u64; 4]
        );
        drop(read);
        assert_eq!(ample_pool.reserved(), open_reserved);
        drop(opened);
        assert_eq!(ample_pool.reserved(), 0);
    }

    #[tokio::test]
    async fn admitted_sparse_open_validates_credentials_when_file_size_unknown() {
        use crate::scalar::budget_test_util::RequestWrapper;
        use std::sync::atomic::{AtomicBool, Ordering};

        let storage = Storage::memory();
        let metadata_cache = Arc::new(LanceCache::with_capacity(1024 * 1024));
        let writer_store = LanceIndexStore::with_format_version(
            Arc::new(storage.clone()),
            "index".into(),
            metadata_cache.clone(),
            ConcreteFileVersion::V2_2,
        );
        let batch = arrow_array::record_batch!(("value", UInt64, [11, 22])).unwrap();
        let mut writer = writer_store
            .new_index_file("docs.lance", batch.schema())
            .await
            .unwrap();
        writer.write_record_batch(batch).await.unwrap();
        writer.finish().await.unwrap();

        // Warm the shared metadata cache via an ordinary open.
        let ordinary = writer_store.open_index_file("docs.lance").await.unwrap();
        assert_eq!(ordinary.num_rows(), 2);

        // Rebind onto a wrapped store that shares `metadata_cache` without
        // pre-populated `file_sizes`, and revoke credentials before opening.
        let wrapper = RequestWrapper::default();
        let revoked = Arc::new(AtomicBool::new(true));
        let ops = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let policy_revoked = revoked.clone();
        let policy_ops = ops.clone();
        wrapper.policy.lock().unwrap().set_before_policy(
            "credentials",
            Arc::new(move |op, _| {
                policy_ops.lock().unwrap().push(op.to_string());
                if policy_revoked.load(Ordering::Relaxed) {
                    Err(Error::io("request credentials revoked"))
                } else {
                    Ok(())
                }
            }),
        );
        let mut wrapped = storage;
        wrapped.apply_wrapper(&wrapper);
        let wrapped_storage = Arc::new(wrapped);
        let rebound_store = LanceIndexStore::with_format_version(
            wrapped_storage.clone(),
            "index".into(),
            metadata_cache,
            ConcreteFileVersion::V2_2,
        );

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 << 20));
        let budget = FtsSearchMemory::for_pool(&pool).unwrap();
        let Err(err) = open_index_file_with_io_stats_and_budget_opened(
            &rebound_store,
            "docs.lance",
            None,
            Some(budget),
        )
        .await
        else {
            panic!("budgeted cached open must enforce credential check when file_sizes is absent");
        };
        assert!(matches!(err, Error::IO { .. }), "{err:?}");
        assert!(
            err.to_string().contains("request credentials revoked"),
            "{err}"
        );
        assert_eq!(ops.lock().unwrap().as_slice(), &["get_opts"]);
        assert_eq!(pool.reserved(), 0);

        // Control: a cold uncached open without `file_sizes` issues >= 2
        // `get_opts` calls (HEAD + footer/metadata GETs).
        revoked.store(false, Ordering::Relaxed);
        ops.lock().unwrap().clear();
        let cold_store = LanceIndexStore::with_format_version(
            wrapped_storage,
            "index".into(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        );
        let cold_budget = FtsSearchMemory::for_pool(&pool).unwrap();
        let cold_opened = open_index_file_with_io_stats_and_budget_opened(
            &cold_store,
            "docs.lance",
            None,
            Some(cold_budget),
        )
        .await
        .unwrap();
        let cold_open_ops = ops.lock().unwrap().len();
        assert!(
            cold_open_ops >= 2,
            "expected cold uncached open to issue HEAD + footer GETs, got {cold_open_ops}"
        );
        drop(cold_opened);
        assert_eq!(pool.reserved(), 0);

        // After restoring credentials, budgeted cached open runs exactly one
        // HEAD (`get_opts` with `head: true`), reuses warm cached metadata
        // without any footer/metadata GETs, serves budgeted payload reads
        // through the current store, and releases pool bytes on drop.
        ops.lock().unwrap().clear();
        let retry_budget = FtsSearchMemory::for_pool(&pool).unwrap();
        let opened = open_index_file_with_io_stats_and_budget_opened(
            &rebound_store,
            "docs.lance",
            None,
            Some(retry_budget),
        )
        .await
        .unwrap();
        assert_eq!(ops.lock().unwrap().as_slice(), &["get_opts"]);
        let open_reserved = pool.reserved();
        assert!(open_reserved > 0);

        ops.lock().unwrap().clear();
        let read = opened
            .as_reader()
            .read_range(0..2, Some(&["value"]))
            .await
            .unwrap();
        assert!(!ops.lock().unwrap().is_empty());
        assert_eq!(
            read.column(0)
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[11, 22]
        );
        assert!(pool.reserved() > open_reserved);
        drop(read);
        assert_eq!(pool.reserved(), open_reserved);
        drop(opened);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn cold_index_open_admits_schema_workspace_before_reading_column_metadata() {
        let store = LanceIndexStore::with_format_version(
            Arc::new(Storage::memory()),
            Path::from("reserved-schema"),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        );
        let schema = Arc::new(ArrowSchema::new_with_metadata(
            vec![Field::new("value", DataType::UInt64, false)],
            HashMap::from([("metadata".to_string(), "v".repeat(64 << 10))]),
        ));
        let mut writer = store
            .new_index_file("docs.lance", schema.clone())
            .await
            .unwrap();
        writer
            .write_record_batch(
                RecordBatch::try_new(schema, vec![Arc::new(UInt64Array::from(vec![7]))]).unwrap(),
            )
            .await
            .unwrap();
        writer.finish().await.unwrap();

        // This can hold the raw transfer of the schema, including reassembly
        // and the offset table. It cannot hold the decoded schema workspace.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(250 << 10));
        let budget = FtsSearchMemory::for_pool(&pool).unwrap();
        let store = store.with_payload_read_budget(budget);
        let before = store.scheduler_stats();
        let Err(error) = store.open_index_file("docs.lance").await else {
            panic!("the schema parser bypassed the request budget");
        };
        assert!(matches!(error, Error::External { .. }), "{error}");
        let after = store.scheduler_stats();
        assert_eq!(after.iops - before.iops, 3, "footer, GBO table, and schema");
        assert!(after.bytes_read - before.bytes_read >= 64 << 10);
        assert_eq!(pool.reserved(), 0);
    }

    #[rstest::rstest]
    #[case::budget(false, false)]
    #[case::budget_then_io_buffer_size(true, false)]
    #[case::whole_page_budget(false, true)]
    #[tokio::test]
    async fn admitted_index_reader_keeps_decode_reservation_with_the_result(
        #[case] resize_io_buffer: bool,
        #[case] whole_page_reads: bool,
    ) {
        let store = LanceIndexStore::with_format_version(
            Arc::new(Storage::memory().with_whole_page_reads_for_test(whole_page_reads)),
            Path::from("reserved-decode"),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        );
        let batch = arrow_array::record_batch!(("value", UInt64, [7, 8])).unwrap();
        let mut writer = store
            .new_index_file("docs.lance", batch.schema())
            .await
            .unwrap();
        writer.write_record_batch(batch.clone()).await.unwrap();
        writer.finish().await.unwrap();

        let decode_bytes = 1024 * 1024;
        let ordinary = store.open_index_file("docs.lance").await.unwrap();
        assert!(ordinary.with_decode_budget(decode_bytes).unwrap().is_none());

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * decode_bytes as usize));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let store: Arc<dyn IndexStore> = Arc::new(store.with_payload_read_budget(memory));
        let store = if resize_io_buffer {
            store.with_io_buffer_size(64 * 1024 * 1024)
        } else {
            store
        };
        let reader = store.open_index_file("docs.lance").await.unwrap();
        assert!(pool.reserved() > 0);
        assert!(matches!(
            reader.with_decode_budget(5 * decode_bytes),
            Err(Error::External { .. })
        ));
        let admitted = reader.with_decode_budget(decode_bytes).unwrap().unwrap();
        let result = admitted.read_range(0..2, None).await.unwrap();
        assert_eq!(result, batch);
        let column = result.column(0).slice(1, 1);
        let reordered_batch = admitted.read_ranges(&[1..2, 0..1], None).await.unwrap();
        let reordered = reordered_batch.column(0).slice(0, 2);
        drop((reader, admitted, result, reordered_batch));
        assert!(pool.reserved() >= decode_bytes as usize);
        assert_eq!(column.as_primitive::<UInt64Type>().value(0), 8);
        drop(column);
        assert!(pool.reserved() >= decode_bytes as usize);
        assert_eq!(
            reordered.as_primitive::<UInt64Type>().values().as_ref(),
            &[8, 7]
        );
        drop(reordered);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn admitted_index_reader_flat_lookup_projection_fallback_and_cancellation() {
        let store = LanceIndexStore::with_format_version(
            Arc::new(Storage::memory()),
            Path::from("flat-lookup-admitted"),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("row_id", DataType::UInt64, false),
            Field::new("tokens", DataType::UInt32, false),
        ]));
        let row_ids: Vec<u64> = (0..1024_u64).map(|i| 10_000 + i).collect();
        let tokens: Vec<u32> = (0..1024_u32).map(|i| i * 3 + 1).collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(row_ids)),
                Arc::new(arrow_array::UInt32Array::from(tokens.clone())),
            ],
        )
        .unwrap();
        let mut writer = store.new_index_file("docs.lance", schema).await.unwrap();
        writer.write_record_batch(batch).await.unwrap();
        writer.finish().await.unwrap();

        // 1. Ordinary unbudgeted store falls back through `admit_flat_index_ranges -> Ok(None)`.
        let ordinary = store.open_index_file("docs.lance").await.unwrap();
        let fallback = ordinary
            .read_range(10..15, Some(&["tokens"]))
            .await
            .unwrap();
        assert_eq!(fallback.num_columns(), 1);
        assert_eq!(
            fallback
                .column(0)
                .as_primitive::<arrow_array::types::UInt32Type>()
                .values(),
            &tokens[10..15]
        );

        // 2. Admitted `CurrentIndexReader` creates per-lookup flat-range reservations, enforces
        //    matching ranges & projection, retains leases on output slices, and releases on cancel.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 << 20));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let admitted_store = store.clone().with_payload_read_budget(memory);
        let reader = admitted_store.open_index_file("docs.lance").await.unwrap();
        let open_reserved = pool.reserved();
        assert!(open_reserved > 0);

        let range_batch = reader.read_range(10..20, Some(&["tokens"])).await.unwrap();
        assert_eq!(range_batch.num_columns(), 1);
        assert_eq!(
            range_batch
                .column(0)
                .as_primitive::<arrow_array::types::UInt32Type>()
                .values(),
            &tokens[10..20]
        );
        assert!(
            pool.reserved() > open_reserved,
            "projected lookup must retain its flat-range decode reservation"
        );
        let held_slice = range_batch.column(0).slice(2, 3);
        drop(range_batch);
        assert!(pool.reserved() > open_reserved);
        drop(held_slice);
        assert_eq!(pool.reserved(), open_reserved);

        let reordered = reader
            .read_ranges(&[30..33, 5..8], Some(&["tokens"]))
            .await
            .unwrap();
        let expected: Vec<u32> = tokens[30..33]
            .iter()
            .chain(&tokens[5..8])
            .copied()
            .collect();
        assert_eq!(
            reordered
                .column(0)
                .as_primitive::<arrow_array::types::UInt32Type>()
                .values(),
            expected.as_slice()
        );
        drop(reordered);
        assert_eq!(pool.reserved(), open_reserved);

        // Cancel a lookup future at its first poll and verify all temporary reservations release.
        {
            let mut fut = Box::pin(reader.read_ranges(&[100..200, 400..500], Some(&["tokens"])));
            let waker = futures::task::noop_waker();
            let mut cx = std::task::Context::from_waker(&waker);
            assert!(
                fut.as_mut().poll(&mut cx).is_pending(),
                "lookup future must still be pending when cancelled"
            );
        }
        drop((reader, admitted_store));
        for _ in 0..50 {
            if pool.reserved() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(pool.reserved(), 0);

        // 3. Metadata-only budget opens the file but refuses flat-range decode before reading pages.
        let tight_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(open_reserved + 8 * 1024));
        let tight_store =
            store.with_payload_read_budget(FtsSearchMemory::for_pool(&tight_pool).unwrap());
        let tight_reader = tight_store.open_index_file("docs.lance").await.unwrap();
        // Reserve all remaining free bytes so decode workspace admission fails cleanly.
        let drain =
            datafusion_execution::memory_pool::MemoryConsumer::new("drain").register(&tight_pool);
        drain
            .try_grow((open_reserved + 8 * 1024) - tight_pool.reserved() - 32)
            .unwrap();
        assert!(
            tight_reader
                .read_range(0..1024, Some(&["tokens"]))
                .await
                .is_err()
        );
        drop((drain, tight_reader, tight_store));
        assert_eq!(tight_pool.reserved(), 0);
    }

    async fn nullable_assembly_fixture() -> (LanceIndexStore, RecordBatch) {
        let store = LanceIndexStore::with_format_version(
            Arc::new(Storage::memory()),
            Path::from(""),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        );
        let batch = arrow_array::record_batch!(
            ("a", Int64, [None, Some(11)]),
            ("b", Int64, [Some(22), None]),
            ("c", Int64, [None, Some(33)]),
            ("d", Int64, [Some(44), None])
        )
        .unwrap();
        let mut writer = store
            .new_index_file("assembly.lance", batch.schema())
            .await
            .unwrap();
        writer.write_record_batch(batch.clone()).await.unwrap();
        writer.finish().await.unwrap();
        (store, batch)
    }

    #[tokio::test]
    async fn repeated_index_pages_reserve_result_expansion() {
        let (store, original) = nullable_assembly_fixture().await;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 << 20));
        let store = store.with_payload_read_budget(FtsSearchMemory::for_pool(&pool).unwrap());
        let reader = store.open_index_file("assembly.lance").await.unwrap();
        let open_reserved = pool.reserved();

        let oversized = [1, 0].repeat(16_384);
        let error = reader.read_record_batches(&oversized, 1).await.unwrap_err();
        assert!(FtsSearchMemory::is_budget_error(&error), "{error}");
        assert_eq!(pool.reserved(), open_reserved);

        let order = [1, u64::MAX, 0, 1];
        let first = reader.read_record_batches(&order, 1).await.unwrap();
        let first_reserved = pool.reserved() - open_reserved;
        drop(first);
        assert_eq!(pool.reserved(), open_reserved);

        let repeated = order.repeat(64);
        let pages = reader.read_record_batches(&repeated, 1).await.unwrap();
        let expected = [
            original.slice(1, 1),
            original.slice(0, 0),
            original.slice(0, 1),
            original.slice(1, 1),
        ];
        for (page, expected) in pages.iter().zip(expected.iter().cycle()) {
            assert_eq!(page, expected);
        }
        assert!(Arc::ptr_eq(pages[0].column(0), pages[3].column(0)));
        let extra_occurrences = repeated.len() - order.len();
        let occurrence_bytes =
            size_of::<RecordBatch>() + original.num_columns() * size_of::<arrow_array::ArrayRef>();
        assert!(
            pool.reserved() - open_reserved - first_reserved
                >= extra_occurrences * occurrence_bytes
        );
        drop((pages, reader, store));
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn sorted_index_pages_reserve_empty_batches() {
        let (store, original) = nullable_assembly_fixture().await;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 << 20));
        let store = store.with_payload_read_budget(FtsSearchMemory::for_pool(&pool).unwrap());
        let reader = store.open_index_file("assembly.lance").await.unwrap();
        let open_reserved = pool.reserved();

        let oversized: Vec<u64> = (0..32_768).collect();
        let error = reader.read_record_batches(&oversized, 1).await.unwrap_err();
        assert!(FtsSearchMemory::is_budget_error(&error), "{error}");
        assert_eq!(pool.reserved(), open_reserved);

        let requested: Vec<u64> = (0..256).collect();
        let pages = reader.read_record_batches(&requested, 1).await.unwrap();
        assert_eq!(pages.len(), requested.len());
        assert_eq!(pages[0], original.slice(0, 1));
        assert_eq!(pages[1], original.slice(1, 1));
        let empty = original.slice(0, 0);
        assert!(pages[2..].iter().all(|page| page == &empty));
        let occurrence_bytes =
            size_of::<RecordBatch>() + original.num_columns() * size_of::<arrow_array::ArrayRef>();
        assert!(pool.reserved() >= open_reserved + requested.len() * occurrence_bytes);
        drop(pages);
        assert_eq!(pool.reserved(), open_reserved);

        let pages = reader
            .read_record_batches(&requested[2..], 1)
            .await
            .unwrap();
        assert_eq!(pages.len(), requested.len() - 2);
        assert!(pages.iter().all(|page| page == &empty));
        drop((pages, reader, store));
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn index_page_slice_releases_result_metadata() {
        let (store, original) = nullable_assembly_fixture().await;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 << 20));
        let store = store.with_payload_read_budget(FtsSearchMemory::for_pool(&pool).unwrap());
        let reader = store.open_index_file("assembly.lance").await.unwrap();
        let open_reserved = pool.reserved();

        let control = reader.read_record_batches(&[0, 1], 1).await.unwrap();
        let control_slice = control[1].slice(0, 1);
        drop(control);
        let decoded_reserved = pool.reserved();
        assert!(decoded_reserved > open_reserved);
        drop(control_slice);
        assert_eq!(pool.reserved(), open_reserved);

        let order = [1, 0].repeat(8_192);
        let pages = reader.read_record_batches(&order, 1).await.unwrap();
        assert_eq!(pages.len(), order.len());
        let page = &pages[0];
        let value = page
            .column(0)
            .as_primitive::<arrow_array::types::Int64Type>();
        assert_eq!(value.value(0), 11);
        let slice = page.slice(0, 1);
        let empty_independent_slice = page.column(0).slice(0, 0);
        drop(pages);
        assert_eq!(slice, original.slice(1, 1));
        assert_eq!(pool.reserved(), decoded_reserved);

        let retry = reader.read_record_batches(&order, 1).await.unwrap();
        assert_eq!(retry.len(), order.len());
        drop((retry, slice, empty_independent_slice));
        assert_eq!(pool.reserved(), open_reserved);
        drop((reader, store));
        assert_eq!(pool.reserved(), 0);
    }

    #[rstest::rstest]
    #[case::normal(false)]
    #[case::byte_limited(true)]
    #[tokio::test]
    async fn admitted_index_assembly_keeps_fresh_batch_lease(#[case] is_byte_limited: bool) {
        let (store, original) = nullable_assembly_fixture().await;
        let store = if is_byte_limited {
            store.with_read_batch_size_bytes(1)
        } else {
            store
        };
        if is_byte_limited {
            let mut writer = store
                .new_index_file("assembly-pages.lance", original.schema())
                .await
                .unwrap();
            writer.write_record_batch(original.clone()).await.unwrap();
            writer.write_record_batch(original.clone()).await.unwrap();
            writer.finish().await.unwrap();
        }
        let ordinary = store.open_index_file("assembly.lance").await.unwrap();
        let decoded: Vec<_> = ordinary
            .read_range_stream(0..2, None, 2, 1)
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(decoded.len(), if is_byte_limited { 2 } else { 1 });

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 << 20));
        let store = store.with_payload_read_budget(FtsSearchMemory::for_pool(&pool).unwrap());
        let reader = store.open_index_file("assembly.lance").await.unwrap();
        let open_reserved = pool.reserved();
        let lease = lance_encoding::decoder::batch_decode_workspace(
            original
                .schema()
                .fields()
                .iter()
                .map(|field| field.data_type().clone()),
        )
        .unwrap()
        .retained as usize;
        let contiguous = reader.read_range(0..2, None).await.unwrap();
        assert_eq!(contiguous, original);
        assert!(pool.reserved() >= open_reserved + lease);
        drop(contiguous);
        if is_byte_limited {
            let page_reader = store.open_index_file("assembly-pages.lance").await.unwrap();
            let page_open_reserved = pool.reserved();
            let pages = page_reader.read_record_batches(&[0, 1], 2).await.unwrap();
            assert_eq!(pages, [original.clone(), original.clone()]);
            assert!(pool.reserved() >= page_open_reserved + 2 * lease);
            drop((pages, page_reader));
            assert_eq!(pool.reserved(), open_reserved);
        }
        let pages = reader.read_record_batches(&[1, 0], 1).await.unwrap();
        assert_eq!(pages, [original.slice(1, 1), original.slice(0, 1)]);
        assert!(pool.reserved() >= open_reserved + 2 * lease);
        drop(pages);
        assert_eq!(pool.reserved(), open_reserved);

        let sorted = reader.read_ranges(&[0..1, 1..2], None).await.unwrap();
        assert_eq!(sorted, original);
        let sorted_bytes = pool.reserved() - open_reserved;
        assert!(sorted_bytes >= lease);
        drop(sorted);
        assert_eq!(pool.reserved(), open_reserved);

        let expected = arrow_select::take::take_record_batch(
            &original,
            &arrow_array::UInt32Array::from(vec![1, 0]),
        )
        .unwrap();
        let mut outputs = Vec::new();
        loop {
            let before = pool.reserved();
            match reader.read_ranges(&[1..2, 0..1], None).await {
                Ok(batch) => {
                    assert_eq!(batch, expected);
                    assert_eq!(pool.reserved() - before, sorted_bytes);
                    outputs.push(batch);
                }
                Err(error) if FtsSearchMemory::is_budget_error(&error) => {
                    assert_eq!(pool.reserved(), before);
                    break;
                }
                Err(error) => panic!("{error}"),
            }
        }
        assert!(outputs.len() > 1);
        let slice = outputs.last().unwrap().column(0).slice(0, 1);
        assert_eq!(slice.as_ref(), expected.column(0).slice(0, 1).as_ref());
        drop((outputs, reader, store));
        assert_eq!(pool.reserved(), open_reserved + sorted_bytes);
        drop(slice);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn binary_slices_index_reader_preserves_named_column_and_fallback() -> Result<()> {
        let tempdir = TempDir::default();
        let (_, store) = concrete_test_store(&tempdir);
        let store = LanceIndexStore::with_format_version(
            store.storage.clone(),
            store.index_dir.clone(),
            store.caller_metadata_cache.clone(),
            ConcreteFileVersion::V2_3,
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::UInt32, false),
            Field::new("payload", DataType::LargeBinary, false).with_metadata(HashMap::from([(
                lance_encoding::constants::STRUCTURAL_ENCODING_META_KEY.to_owned(),
                lance_encoding::constants::STRUCTURAL_ENCODING_MINIBLOCK.to_owned(),
            )])),
        ]));
        let payloads = (0..4).map(|row| vec![b'a' + row; 8192]).collect::<Vec<_>>();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(arrow_array::UInt32Array::from(vec![0, 1, 2, 3])),
                Arc::new(arrow_array::LargeBinaryArray::from_iter_values(&payloads)),
            ],
        )?;
        let mut writer = store.new_index_file("bytes.lance", schema).await?;
        writer.write_record_batch(batch.clone()).await?;
        writer.finish().await?;
        let reader = store.open_index_file("bytes.lance").await?;
        let slices = [100..112, 0..0, 103..108];
        for row in [0, 2, 3] {
            let selected = reader
                .try_prepare_binary_value("payload", row)
                .await?
                .unwrap();
            assert_eq!(selected.len(), payloads[row as usize].len() as u64);
            assert!(!selected.is_empty());
            let tail = selected
                .read_slices(&[selected.len() - 1..selected.len()])
                .await?;
            assert_eq!(tail[0].as_ref(), &payloads[row as usize][8191..]);
            let selected = selected.read_slices(&slices).await?;
            for (actual, slice) in selected.iter().zip(&slices) {
                assert_eq!(
                    actual.as_ref(),
                    &payloads[row as usize][slice.start as usize..slice.end as usize]
                );
            }
        }
        assert!(reader.try_prepare_binary_value("id", 0).await?.is_none());
        let error = reader
            .try_prepare_binary_value("missing", 0)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("missing"));
        assert_eq!(reader.read_range(0..4, None).await?, batch);
        Ok(())
    }

    #[tokio::test]
    async fn bounded_writer_scope_preserves_store_and_read_format() -> Result<()> {
        let tempdir = TempDir::default();
        let (_, store) = concrete_test_store(&tempdir);
        let error = store.with_write_buffer_size(0).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("positive"));
        let bounded = store.with_write_buffer_size(4096)?;
        assert_eq!(store.write_buffer_size, None);
        assert_eq!(
            bounded
                .as_any()
                .downcast_ref::<LanceIndexStore>()
                .unwrap()
                .write_buffer_size,
            Some(4096)
        );
        let batch = arrow_array::record_batch!(("value", Int32, [1, 2, 3]))?;
        let mut writer = bounded
            .new_index_file("bounded.lance", batch.schema())
            .await?;
        writer.write_record_batch(batch.clone()).await?;
        writer.finish().await?;
        let reader = store.open_index_file("bounded.lance").await?;
        assert_eq!(reader.read_range(0..3, None).await?, batch);
        Ok(())
    }

    #[tokio::test]
    async fn test_read_windows_do_not_span_a_page_that_is_not_plain() -> Result<()> {
        use lance_encoding::constants::{
            COMPRESSION_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
        };

        let tempdir = TempDir::default();
        let store = LanceIndexStore::with_format_version(
            Arc::new(Storage::local()),
            tempdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        );
        let encoding = HashMap::from([
            (
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_FULLZIP.to_string(),
            ),
            (COMPRESSION_META_KEY.to_string(), "none".to_string()),
        ]);
        let field = Field::new("value", DataType::Binary, true).with_metadata(encoding);
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        // Every batch is flushed to a page of its own. The third one has
        // definition levels.
        let mut writer = store
            .with_write_buffer_size(1)?
            .new_index_file("pages.lance", schema.clone())
            .await?;
        for page in [0..4u8, 4..6, 6..8, 8..11] {
            let values = page.map(|row| (row != 7).then(|| vec![row; 300 + row as usize]));
            let values = arrow_array::BinaryArray::from_iter(values);
            writer
                .write_record_batch(RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(values)],
                )?)
                .await?;
        }
        writer.finish().await?;
        let file = store.open_bitmap_postings("pages.lance").await?;
        let rows = file
            .plain_binary_read_windows("value", 4, 0, u64::MAX)
            .into_iter()
            .map(|window| window.rows)
            .collect::<Vec<_>>();
        assert_eq!(rows, [0..6, 8..11]);
        Ok(())
    }

    #[tokio::test]
    async fn test_store_deep_size_excludes_metadata_cache() {
        // The metadata cache is session-scoped and shared; a store must not count
        // it as its own footprint, so growing the cache must not change store size.
        struct BlobKey;
        impl lance_core::cache::CacheKey for BlobKey {
            type ValueType = Vec<u8>;
            fn key(&self) -> std::borrow::Cow<'_, str> {
                std::borrow::Cow::Borrowed("blob")
            }
            fn type_name() -> &'static str {
                "Vec<u8>"
            }
            fn stable_type_id() -> &'static str {
                "lance.scalar.lance-format.Blob"
            }
            fn schema() -> lance_core::cache::CacheKeySchema {
                lance_core::cache::CacheKeySchema::new("lance.scalar.lance-format.blob-key", 1)
            }
            fn write_key(&self, builder: &mut lance_core::cache::KeyBuilder) {
                builder.write_variant(0);
            }
        }

        let index_dir = TempDir::default();
        let test_path = index_dir.obj_path();
        let (storage, test_path) = Storage::from_uri(test_path.as_ref())
            .now_or_never()
            .unwrap()
            .unwrap();
        let cache = Arc::new(lance_core::cache::LanceCache::with_capacity(
            128 * 1024 * 1024,
        ));
        let store = LanceIndexStore::new(storage, test_path, cache.clone());

        let before = store.deep_size_of();
        cache
            .insert_with_key(&BlobKey, Arc::new(vec![0u8; 4 * 1024 * 1024]))
            .await;
        // Force moka to commit the write so a cache-inclusive size would grow.
        let _ = cache.size_bytes().await;
        let after = store.deep_size_of();

        assert_eq!(
            before, after,
            "store deep size must exclude the shared metadata cache"
        );
    }

    /// Build a concrete store over `tempdir` so tests can reach the object store's
    /// IO counters and the store's scheduler.
    fn concrete_test_store(tempdir: &TempDir) -> (Arc<Storage>, LanceIndexStore) {
        let (storage, test_path) = Storage::from_uri(&tempdir.path_str())
            .now_or_never()
            .unwrap()
            .unwrap();
        let cache = Arc::new(lance_core::cache::LanceCache::with_capacity(
            128 * 1024 * 1024,
        ));
        let store = LanceIndexStore::new(storage.clone(), test_path, cache);
        (storage, store)
    }

    async fn write_int_index_file(store: &dyn IndexStore, name: &str) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "values",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..1000))],
        )
        .unwrap();
        let mut writer = store.new_index_file(name, schema).await.unwrap();
        writer.write_record_batch(batch.clone()).await.unwrap();
        writer.finish().await.unwrap();
        batch
    }

    #[tokio::test]
    async fn covering_points_admit_checked_physical_values() -> Result<()> {
        use arrow_array::{Array, ArrayRef, BinaryArray, Int64Array};
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};

        let tempdir = TempDir::default();
        let (_, mut store) = concrete_test_store(&tempdir);
        store.format_version = ConcreteFileVersion::V2_1;
        let big = "x".repeat(65536);
        let strings = StringArray::from(vec![Some(""), None, Some(big.as_str()), Some("short")]);
        let same = StringArray::from(vec![Some(big.as_str()); 4]);
        let binary = BinaryArray::from(vec![
            Some(&b"aa"[..]),
            Some(&b"x"[..]),
            None,
            Some(&b"qz"[..]),
        ]);
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(strings),
            Arc::new(same),
            Arc::new(binary),
            Arc::new(Int64Array::from(vec![Some(12), None, Some(-29), Some(888)])),
        ];
        let fields = arrays
            .iter()
            .enumerate()
            .map(|(i, a)| CoveringFile::stored_field(format!("field_{i}"), a.data_type().clone()))
            .collect::<Vec<_>>();
        let schema = Arc::new(ArrowSchema::new(fields));
        let batch = RecordBatch::try_new(schema.clone(), arrays)?;
        let name = "points.lance";
        let mut writer = store.new_index_file(name, schema).await?;
        writer.write_record_batch(batch.clone()).await?;
        let written = writer.finish().await?;
        let docs = store.open_covering_file(name, written.size_bytes).await?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        for (i, expected) in batch.columns().iter().enumerate() {
            let name = format!("field_{i}");
            let mut readers = vec![docs.points()];
            if let Some(buffers) = docs.column_buffers(&name)? {
                readers.push(docs.buffer_column(buffers).await?.points());
            }
            for reader in readers {
                let col = reader.column_index(&name)?.unwrap();
                for row in [2, 0, 1, 3] {
                    let reservation = MemoryConsumer::new("point test").register(&pool);
                    let read = reader
                        .read(col, row, expected.data_type(), |n| {
                            reservation.try_grow(n)?;
                            Ok(())
                        })
                        .await;
                    if i == 1 || (i == 0 && row == 2) {
                        let error = read.unwrap_err();
                        assert!(
                            error.to_string().contains("Resources exhausted")
                                || error.to_string().contains("memory"),
                            "{error}"
                        );
                    } else {
                        assert_eq!(
                            read?.expect("supported scalar layout").to_data(),
                            expected.slice(row as usize, 1).to_data(),
                            "field {i}, row {row}"
                        );
                    }
                }
            }
        }
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn all_miniblock_covering_buffers_cannot_serve_points() -> Result<()> {
        use lance_encoding::constants::{
            STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_MINIBLOCK,
        };
        for version in [ConcreteFileVersion::V2_1, ConcreteFileVersion::V2_3] {
            let dir = TempDir::default();
            let (_, mut store) = concrete_test_store(&dir);
            store.format_version = version;
            let historical = Field::new("legacy", DataType::Utf8, true).with_metadata(
                [(
                    STRUCTURAL_ENCODING_META_KEY.into(),
                    STRUCTURAL_ENCODING_MINIBLOCK.into(),
                )]
                .into(),
            );
            let current = CoveringFile::stored_field("current".into(), DataType::Utf8);
            let schema = Arc::new(ArrowSchema::new(vec![historical, current]));
            let ids = Arc::new(StringArray::from_iter_values(
                (0..4096).map(|i| format!("id-{}", i % 32)),
            ));
            let batch = RecordBatch::try_new(schema.clone(), vec![ids.clone(), ids])?;
            let name = "stored.lance";
            let mut writer = store.new_index_file(name, schema).await?;
            writer.write_record_batch(batch).await?;
            let written = writer.finish().await?;
            let file = store.open_covering_file(name, written.size_bytes).await?;
            assert!(file.column_buffers("legacy")?.unwrap().miniblock_only());
            assert!(!file.column_buffers("current")?.unwrap().miniblock_only());
            let reader = file.points();
            let legacy = reader.column_index("legacy")?.unwrap();
            assert!(
                reader
                    .read(legacy, 10, &DataType::Utf8, |_| panic!(
                        "MiniBlock body read"
                    ))
                    .await?
                    .is_none()
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn cached_covering_metadata_reads_only_the_winners_ranges_in_a_small_object() -> Result<()>
    {
        use arrow_array::Array;

        let dir = TempDir::default();
        let (storage, base) = concrete_test_store(&dir);
        let storage = Arc::new(storage.with_block_size(1 << 20));
        let store = LanceIndexStore::with_format_version(
            storage.clone(),
            base.index_dir,
            base.caller_metadata_cache,
            ConcreteFileVersion::V2_1,
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            CoveringFile::stored_field("id".into(), DataType::Utf8),
            CoveringFile::stored_field("tag".into(), DataType::Int32),
        ]));
        let large = "z".repeat(128 * 1024);
        let ids = Arc::new(StringArray::from(vec!["abc", large.as_str()]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![ids.clone(), Arc::new(Int32Array::from(vec![7, 8]))],
        )?;
        let name = "docs.lance";
        let mut writer = store.new_index_file(name, schema).await?;
        writer.write_record_batch(batch).await?;
        let size = writer.finish().await?.size_bytes;
        assert!(size > large.len() as u64 && size < storage.block_size() as u64);

        storage.io_stats_incremental();
        assert!(
            store
                .open_covering_file_from_cache(name, size)
                .await?
                .is_none()
        );
        assert_eq!(storage.io_stats_incremental().read_bytes, 0);

        // The scorer normally loads this metadata. A later bounded projection
        // must validate the object without fetching a whole block or a footer.
        drop(store.open_index_file(name).await?);
        storage.io_stats_incremental();
        let file = store
            .open_covering_file_from_cache(name, size)
            .await?
            .unwrap();
        assert_eq!(storage.io_stats_incremental().read_bytes, 0);
        let buffered = file
            .buffer_column(file.column_buffers("tag")?.unwrap())
            .await?;
        storage.io_stats_incremental();
        for points in [file.points(), buffered.points()] {
            let col = points.column_index("id")?.unwrap();
            let winner = points
                .read(col, 0, &DataType::Utf8, |_| Ok(()))
                .await?
                .unwrap();
            assert_eq!(winner.to_data(), ids.slice(0, 1).to_data());
            let bytes = storage.io_stats_incremental().read_bytes;
            assert!(
                (1..=32).contains(&bytes),
                "read {bytes} bytes for a 3-byte winner"
            );
        }
        assert!(
            store
                .open_covering_file_from_cache(name, size - 1)
                .await
                .is_err()
        );
        assert_eq!(storage.io_stats_incremental().read_bytes, 0);

        // The shared reader can serve tag locally. Only the reader whose id
        // projection falls back to storage should receive I/O statistics.
        let shared = buffered.reader();
        let cached_stats = lance_io::scheduler::IoStats::new();
        let fallback_stats = lance_io::scheduler::IoStats::new();
        let cached_reader = shared.with_io_stats(cached_stats.recorder()).unwrap();
        let fallback_reader = shared.with_io_stats(fallback_stats.recorder()).unwrap();
        let before = store.scheduler_stats();
        let (tag, id) = tokio::try_join!(
            cached_reader.read_range(0..1, Some(&["tag"])),
            fallback_reader.read_range(0..1, Some(&["id"])),
        )?;
        assert_eq!(tag.column(0).to_data(), Int32Array::from(vec![7]).to_data());
        assert_eq!(id.column(0).to_data(), ids.slice(0, 1).to_data());
        let delta = store.scheduler_stats().bytes_read - before.bytes_read;
        assert!(delta > 0);
        assert_eq!(cached_stats.snapshot().bytes_read, 0);
        assert_eq!(fallback_stats.snapshot().bytes_read, delta);
        shared.read_range(1..2, Some(&["id"])).await?;
        assert_eq!(fallback_stats.snapshot().bytes_read, delta);
        Ok(())
    }

    #[tokio::test]
    async fn covering_index_file_validates_inventory_before_scheduling_ranges() -> Result<()> {
        let tempdir = TempDir::default();
        let (_, store) = concrete_test_store(&tempdir);
        let name = "covering.lance";
        let batch = write_int_index_file(&store, name).await;
        let size = std::fs::metadata(tempdir.std_path().join(name))?.len() as usize;

        for warm_metadata in [false, true] {
            if warm_metadata {
                let file = store.open_covering_file(name, size as u64).await?;
                let buffers = file.column_buffers("values")?.unwrap();
                let buffered = file.buffer_column(buffers).await?;
                assert_eq!(
                    buffered
                        .reader()
                        .read_range(5..8, Some(&["values"]))
                        .await?,
                    batch.slice(5, 3)
                );
            }
            let before = store.scheduler_stats();
            for wrong_size in [1, size - 1, size + 1, usize::MAX] {
                let error = store
                    .open_covering_file(name, wrong_size as u64)
                    .await
                    .err()
                    .unwrap();
                assert!(
                    matches!(error.find_root(), Error::InvalidInput { .. }),
                    "{error}"
                );
            }
            assert_eq!(store.scheduler_stats().requests, before.requests);
        }

        // A missing size can still serve winners from the actual file on demand.
        let reader = store
            .open_covering_file(name, 0)
            .await?
            .point_reader()
            .await?;
        assert_eq!(
            reader.read_range(5..8, Some(&["values"])).await?,
            batch.slice(5, 3)
        );

        std::fs::remove_file(tempdir.std_path().join(name))?;
        for hint in [0, size as u64, u64::MAX] {
            let error = store.open_covering_file(name, hint).await.err().unwrap();
            assert!(error.is_not_found(), "{error}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_open_index_file_reuses_cached_metadata() {
        const FILE_NAME: &str = "pages.lance";
        let tempdir = TempDir::default();
        let (storage, store) = concrete_test_store(&tempdir);
        let expected = write_int_index_file(&store, FILE_NAME).await;

        // Provide the file size (as the manifest does in production) so that no
        // HEAD request is needed and the only I/O left is the metadata read.
        let file_sizes = store
            .list_files_with_sizes()
            .await
            .unwrap()
            .into_iter()
            .map(|f| (f.path, f.size_bytes))
            .collect::<HashMap<_, _>>();
        let store = store.with_file_sizes(file_sizes);

        // Cold open: the footer/schema/column metadata must be read from storage.
        let _ = storage.io_stats_incremental();
        let sched_before = store.scheduler_stats();
        let first = store.open_index_file(FILE_NAME).await.unwrap();
        let cold_stats = storage.io_stats_incremental();
        let sched_after = store.scheduler_stats();
        assert!(
            cold_stats.read_iops > 0,
            "cold open should read the file tail, got {:?}",
            cold_stats
        );
        assert!(sched_after.iops > sched_before.iops);
        assert_eq!(first.num_rows(), 1000);

        // Warm open through the same store: the cached metadata must be reused
        // and no bytes fetched at all.
        let sched_before = store.scheduler_stats();
        let second = store.open_index_file(FILE_NAME).await.unwrap();
        let warm_stats = storage.io_stats_incremental();
        let sched_after = store.scheduler_stats();
        assert_eq!(
            warm_stats.read_iops, 0,
            "warm open must not issue reads, got {:?}",
            warm_stats
        );
        assert_eq!(warm_stats.read_bytes, 0);
        assert_eq!(sched_after.iops, sched_before.iops);
        assert_eq!(sched_after.bytes_read, sched_before.bytes_read);

        // The reader built from cached metadata still describes and reads the
        // file correctly.
        assert_eq!(second.num_rows(), 1000);
        assert_eq!(
            &ArrowSchema::from(second.schema()),
            expected.schema().as_ref()
        );
        let batch = second.read_range(0..1000, None).await.unwrap();
        assert_eq!(batch, expected);
        let batch = second.read_range(10..20, Some(&["values"])).await.unwrap();
        assert_eq!(batch, expected.slice(10, 10));
        let batch = second.read_record_batch(0, 1000).await.unwrap();
        assert_eq!(batch, expected);

        // Priority views are cheap clones sharing the same cache, so they must
        // also open without I/O.
        let prioritized = store.with_io_priority(7);
        let _ = storage.io_stats_incremental();
        let third = prioritized.open_index_file(FILE_NAME).await.unwrap();
        let prio_stats = storage.io_stats_incremental();
        assert_eq!(
            prio_stats.read_iops, 0,
            "priority clone must share the metadata cache, got {:?}",
            prio_stats
        );
        assert_eq!(third.num_rows(), 1000);

        // A store with a fresh cache over the same directory has to read the
        // metadata again, proving the savings come from the cache.
        let (storage2, store2) = concrete_test_store(&tempdir);
        let _ = storage2.io_stats_incremental();
        let fresh = store2.open_index_file(FILE_NAME).await.unwrap();
        let fresh_stats = storage2.io_stats_incremental();
        assert!(fresh_stats.read_iops > 0, "got {:?}", fresh_stats);
        assert_eq!(fresh.num_rows(), 1000);
    }

    #[tokio::test]
    async fn test_num_batches_clamps_zero_batch_size() {
        const FILE_NAME: &str = "pages.lance";
        let tempdir = TempDir::default();
        let (_, store) = concrete_test_store(&tempdir);
        let expected = write_int_index_file(&store, FILE_NAME).await;
        let reader = store.open_index_file(FILE_NAME).await.unwrap();

        // A zero batch size would divide by zero; it is treated as one row per
        // batch, matching `read_range_stream`.
        assert_eq!(reader.num_batches(0).await, 1000);
        assert_eq!(reader.num_batches(1).await, 1000);
        assert_eq!(reader.num_batches(1000).await, 1);

        // Every advertised batch reads back the row the stream returns for the
        // same batch number, so iterating the batches loses no rows.
        let streamed = reader
            .clone()
            .read_record_batch_stream(0, 1)
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(streamed.len(), 1000);
        let streamed_rows =
            arrow_select::concat::concat_batches(&Arc::new(reader.schema().into()), &streamed)
                .unwrap();
        assert_eq!(streamed_rows, expected);

        for (batch_number, streamed_batch) in streamed.iter().enumerate() {
            let batch = reader
                .read_record_batch(batch_number as u64, 0)
                .await
                .unwrap();
            assert_eq!(&batch, streamed_batch);
        }
    }

    #[tokio::test]
    async fn test_index_file_metadata_cache_is_keyed_by_full_path() {
        // Two different files in the same store must not share cached metadata.
        let tempdir = TempDir::default();
        let (storage, store) = concrete_test_store(&tempdir);
        let _small = write_int_index_file(&store, "a.lance").await;

        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "other",
            DataType::Utf8,
            false,
        )]));
        let big = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(StringArray::from_iter_values(
                (0..5).map(|i| format!("row-{i}")),
            ))],
        )
        .unwrap();
        let mut writer = store.new_index_file("b.lance", schema).await.unwrap();
        writer.write_record_batch(big.clone()).await.unwrap();
        writer.finish().await.unwrap();
        let file_sizes = store
            .list_files_with_sizes()
            .await
            .unwrap()
            .into_iter()
            .map(|f| (f.path, f.size_bytes))
            .collect::<HashMap<_, _>>();
        let store = store.with_file_sizes(file_sizes);

        // Warm the cache with a.lance, then open b.lance: it must be read from
        // storage and describe b's schema, not a's.
        store.open_index_file("a.lance").await.unwrap();
        let _ = storage.io_stats_incremental();
        let b = store.open_index_file("b.lance").await.unwrap();
        let stats = storage.io_stats_incremental();
        assert!(stats.read_iops > 0, "got {:?}", stats);
        assert_eq!(b.num_rows(), 5);
        assert_eq!(&ArrowSchema::from(b.schema()), big.schema().as_ref());
        assert_eq!(b.read_range(0..5, None).await.unwrap(), big);

        // And now b is cached too.
        let _ = storage.io_stats_incremental();
        let b2 = store.open_index_file("b.lance").await.unwrap();
        let stats = storage.io_stats_incremental();
        assert_eq!(stats.read_iops, 0, "got {:?}", stats);
        assert_eq!(b2.read_range(0..5, None).await.unwrap(), big);
    }

    async fn train_index(
        index_store: &Arc<dyn IndexStore>,
        data: impl RecordBatchReader + Send + Sync + 'static,
        custom_batch_size: Option<u64>,
    ) {
        let batch_size = custom_batch_size.unwrap_or(DEFAULT_BTREE_BATCH_SIZE);
        let params = BTreeParameters {
            zone_size: Some(batch_size),
            ..Default::default()
        };
        let params = serde_json::to_string(&params).unwrap();
        let btree_plugin = BTreeIndexPlugin;
        let data = lance_datafusion_exec::utils::reader_to_stream(Box::new(data));
        let request = btree_plugin
            .new_training_request(
                &params,
                &Field::new(VALUE_COLUMN_NAME, DataType::Int32, false),
            )
            .unwrap();
        btree_plugin
            .train_index(
                data,
                index_store.as_ref(),
                request,
                None,
                crate::progress::noop_progress(),
            )
            .await
            .unwrap();
    }

    fn default_details<T: prost::Message + prost::Name + std::default::Default>() -> prost_types::Any
    {
        prost_types::Any::from_msg(&T::default()).unwrap()
    }

    #[tokio::test]
    async fn test_global_buffer_round_trip() {
        let tempdir = TempDir::default();
        let index_store = test_store(&tempdir);

        let mut writer = index_store
            .new_index_file("global-buffer.lance", Arc::new(Schema::empty()))
            .await
            .unwrap();
        let expected = bytes::Bytes::from_static(b"scalar-global-buffer");
        let buffer_idx = writer.add_global_buffer(expected.clone()).await.unwrap();
        let write_summary = writer.finish().await.unwrap();
        let files = index_store.list_files_with_sizes().await.unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path, "global-buffer.lance");
        assert_eq!(write_summary.size_bytes, files[0].size_bytes);

        let reader = index_store
            .open_index_file("global-buffer.lance")
            .await
            .unwrap();
        let actual = reader.read_global_buffer(buffer_idx).await.unwrap();

        assert_eq!(actual, expected);
    }

    #[tokio::test]
    async fn test_basic_btree() {
        let tempdir = TempDir::default();
        let index_store = test_store(&tempdir);
        let data = gen_batch()
            .col(VALUE_COLUMN_NAME, array::step::<Int32Type>())
            .col(ROW_ADDR, array::step::<UInt64Type>())
            .into_reader_rows(RowCount::from(4096), BatchCount::from(100));
        train_index(&index_store, data, None).await;
        let index = BTreeIndexPlugin
            .load_index(
                index_store,
                &default_details::<pbold::BTreeIndexDetails>(),
                crate::scalar::btree::BTREE_INDEX_VERSION,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();

        let result = index
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(10000))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        assert!(result.is_exact());
        let row_ids = result.row_addrs().true_rows();
        assert_eq!(Some(1), row_ids.len());
        assert!(row_ids.contains(10000));

        let result = index
            .search(
                &SargableQuery::Range(
                    Bound::Unbounded,
                    Bound::Excluded(ScalarValue::Int32(Some(-100))),
                ),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        assert!(result.is_exact());
        let row_addrs = result.row_addrs().true_rows();

        assert_eq!(Some(0), row_addrs.len());

        let result = index
            .search(
                &SargableQuery::Range(
                    Bound::Unbounded,
                    Bound::Excluded(ScalarValue::Int32(Some(100))),
                ),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        assert!(result.is_exact());
        let row_addrs = result.row_addrs().true_rows();

        assert_eq!(Some(100), row_addrs.len());
    }

    #[tokio::test]
    async fn test_btree_update() {
        let index_dir = TempDir::default();
        let index_store = test_store(&index_dir);
        let data = gen_batch()
            .col(VALUE_COLUMN_NAME, array::step::<Int32Type>())
            .col(ROW_ADDR, array::step::<UInt64Type>())
            .into_reader_rows(RowCount::from(4096), BatchCount::from(100));
        train_index(&index_store, data, None).await;
        let index = BTreeIndexPlugin
            .load_index(
                index_store,
                &default_details::<pbold::BTreeIndexDetails>(),
                crate::scalar::btree::BTREE_INDEX_VERSION,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();

        let data = gen_batch()
            .col(
                VALUE_COLUMN_NAME,
                array::step_custom::<Int32Type>(4096 * 100, 1),
            )
            .col(ROW_ADDR, array::step_custom::<UInt64Type>(4096 * 100, 1))
            .into_reader_rows(RowCount::from(4096), BatchCount::from(100));

        let updated_index_dir = TempDir::default();
        let updated_index_store = test_store(&updated_index_dir);
        index
            .update(
                lance_datafusion_exec::utils::reader_to_stream(Box::new(data)),
                updated_index_store.as_ref(),
                None,
            )
            .await
            .unwrap();
        let updated_index = BTreeIndexPlugin
            .load_index(
                updated_index_store,
                &default_details::<pbold::BTreeIndexDetails>(),
                crate::scalar::btree::BTREE_INDEX_VERSION,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();

        let result = updated_index
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(10000))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        assert!(result.is_exact());
        let row_addrs = result.row_addrs().true_rows();

        assert_eq!(Some(1), row_addrs.len());
        assert!(row_addrs.contains(10000));

        let result = updated_index
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(500_000))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        assert!(result.is_exact());
        let row_addrs = result.row_addrs().true_rows();

        assert_eq!(Some(1), row_addrs.len());
        assert!(row_addrs.contains(500_000));
    }

    async fn check(index: &Arc<dyn ScalarIndex>, query: SargableQuery, expected: &[u64]) {
        let results = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        assert!(results.is_exact());
        let expected_arr = RowAddrTreeMap::from_iter(expected);
        assert_eq!(&results.row_addrs().true_rows(), &expected_arr);
    }

    #[tokio::test]
    async fn test_btree_with_gaps() {
        let tempdir = TempDir::default();
        let index_store = test_store(&tempdir);
        let batch_one = gen_batch()
            .col(
                VALUE_COLUMN_NAME,
                array::cycle::<Int32Type>(vec![0, 1, 4, 5]),
            )
            .col(ROW_ADDR, array::cycle::<UInt64Type>(vec![0, 1, 2, 3]))
            .into_batch_rows(RowCount::from(4));
        let batch_two = gen_batch()
            .col(
                VALUE_COLUMN_NAME,
                array::cycle::<Int32Type>(vec![10, 11, 11, 15]),
            )
            .col(ROW_ADDR, array::cycle::<UInt64Type>(vec![40, 50, 60, 70]))
            .into_batch_rows(RowCount::from(4));
        let batch_three = gen_batch()
            .col(
                VALUE_COLUMN_NAME,
                array::cycle::<Int32Type>(vec![15, 15, 15, 15]),
            )
            .col(
                ROW_ADDR,
                array::cycle::<UInt64Type>(vec![400, 500, 600, 700]),
            )
            .into_batch_rows(RowCount::from(4));
        let batch_four = gen_batch()
            .col(
                VALUE_COLUMN_NAME,
                array::cycle::<Int32Type>(vec![15, 16, 20, 20]),
            )
            .col(
                ROW_ADDR,
                array::cycle::<UInt64Type>(vec![4000, 5000, 6000, 7000]),
            )
            .into_batch_rows(RowCount::from(4));
        let batches = vec![batch_one, batch_two, batch_three, batch_four];
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Int32, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let data = RecordBatchIterator::new(batches, schema);
        train_index(&index_store, data, Some(4)).await;
        let index = BTreeIndexPlugin
            .load_index(
                index_store,
                &default_details::<pbold::BTreeIndexDetails>(),
                crate::scalar::btree::BTREE_INDEX_VERSION,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();

        // The above should create four pages
        //
        // 0 - 5
        // 10 - 15
        // 15 - 15
        // 15 - 20
        //
        // This will help us test various indexing corner cases

        // No results (off the left side)
        check(
            &index,
            SargableQuery::Equals(ScalarValue::Int32(Some(-3))),
            &[],
        )
        .await;

        check(
            &index,
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Included(ScalarValue::Int32(Some(-3))),
            ),
            &[],
        )
        .await;

        check(
            &index,
            SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(-10))),
                Bound::Included(ScalarValue::Int32(Some(-3))),
            ),
            &[],
        )
        .await;

        // Hitting the middle of a bucket
        check(
            &index,
            SargableQuery::Equals(ScalarValue::Int32(Some(4))),
            &[2],
        )
        .await;

        // Hitting a gap between two buckets
        check(
            &index,
            SargableQuery::Equals(ScalarValue::Int32(Some(7))),
            &[],
        )
        .await;

        // Hitting the lowest of the overlapping buckets
        check(
            &index,
            SargableQuery::Equals(ScalarValue::Int32(Some(11))),
            &[50, 60],
        )
        .await;

        // Hitting the 15 shared on all three buckets
        check(
            &index,
            SargableQuery::Equals(ScalarValue::Int32(Some(15))),
            &[70, 400, 500, 600, 700, 4000],
        )
        .await;

        // Hitting the upper part of the three overlapping buckets
        check(
            &index,
            SargableQuery::Equals(ScalarValue::Int32(Some(20))),
            &[6000, 7000],
        )
        .await;

        // Ranges that capture multiple buckets
        check(
            &index,
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Included(ScalarValue::Int32(Some(11))),
            ),
            &[0, 1, 2, 3, 40, 50, 60],
        )
        .await;

        check(
            &index,
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::Int32(Some(11))),
            ),
            &[0, 1, 2, 3, 40],
        )
        .await;

        check(
            &index,
            SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(4))),
                Bound::Unbounded,
            ),
            &[
                2, 3, 40, 50, 60, 70, 400, 500, 600, 700, 4000, 5000, 6000, 7000,
            ],
        )
        .await;

        check(
            &index,
            SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(4))),
                Bound::Included(ScalarValue::Int32(Some(11))),
            ),
            &[2, 3, 40, 50, 60],
        )
        .await;

        check(
            &index,
            SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(4))),
                Bound::Excluded(ScalarValue::Int32(Some(11))),
            ),
            &[2, 3, 40],
        )
        .await;

        check(
            &index,
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Int32(Some(4))),
                Bound::Unbounded,
            ),
            &[
                3, 40, 50, 60, 70, 400, 500, 600, 700, 4000, 5000, 6000, 7000,
            ],
        )
        .await;

        check(
            &index,
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Int32(Some(4))),
                Bound::Included(ScalarValue::Int32(Some(11))),
            ),
            &[3, 40, 50, 60],
        )
        .await;

        check(
            &index,
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Int32(Some(4))),
                Bound::Excluded(ScalarValue::Int32(Some(11))),
            ),
            &[3, 40],
        )
        .await;

        check(
            &index,
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Int32(Some(-50))),
                Bound::Excluded(ScalarValue::Int32(Some(1000))),
            ),
            &[
                0, 1, 2, 3, 40, 50, 60, 70, 400, 500, 600, 700, 4000, 5000, 6000, 7000,
            ],
        )
        .await;
    }

    #[rstest::rstest]
    #[case::boolean(DataType::Boolean)]
    #[case::int32(DataType::Int32)]
    #[case::utf8(DataType::Utf8)]
    #[case::float32(DataType::Float32)]
    #[case::date32(DataType::Date32)]
    #[case::timestamp(DataType::Timestamp(TimeUnit::Nanosecond, None))]
    #[case::date64(DataType::Date64)]
    #[case::time64(DataType::Time64(TimeUnit::Nanosecond))]
    #[case::time32(DataType::Time32(TimeUnit::Second))]
    #[case::fixed_size_binary(DataType::FixedSizeBinary(16))]
    #[case::duration_second(DataType::Duration(TimeUnit::Second))]
    #[case::duration_millisecond(DataType::Duration(TimeUnit::Millisecond))]
    #[case::duration_microsecond(DataType::Duration(TimeUnit::Microsecond))]
    #[case::duration_nanosecond(DataType::Duration(TimeUnit::Nanosecond))]
    #[tokio::test]
    async fn test_btree_types(#[case] data_type: DataType) {
        let tempdir = TempDir::default();
        let index_store = test_store(&tempdir);
        let data: RecordBatch = gen_batch()
            .col(VALUE_COLUMN_NAME, array::rand_type(&data_type))
            .col(ROW_ADDR, array::step::<UInt64Type>())
            .into_batch_rows(RowCount::from(4096 * 3))
            .unwrap();

        let sample_value = ScalarValue::try_from_array(data.column(0), 0).unwrap();
        let sample_row_id = data.column(1).as_primitive::<UInt64Type>().value(0);

        let sort_indices = arrow::compute::sort_to_indices(data.column(0), None, None).unwrap();
        let sorted_values = arrow_select::take::take(
            data.column(0),
            &sort_indices,
            Some(TakeOptions {
                check_bounds: false,
            }),
        )
        .unwrap();
        let sorted_row_ids = arrow_select::take::take(
            data.column(1),
            &sort_indices,
            Some(TakeOptions {
                check_bounds: false,
            }),
        )
        .unwrap();
        let sorted_batch =
            RecordBatch::try_new(data.schema(), vec![sorted_values, sorted_row_ids]).unwrap();

        let batch_one = sorted_batch.slice(0, 4096);
        let batch_two = sorted_batch.slice(4096, 4096);
        let batch_three = sorted_batch.slice(8192, 4096);
        let training_data = RecordBatchIterator::new(
            vec![batch_one, batch_two, batch_three].into_iter().map(Ok),
            data.schema(),
        );

        train_index(&index_store, training_data, None).await;
        let index = BTreeIndexPlugin
            .load_index(
                index_store,
                &default_details::<pbold::BTreeIndexDetails>(),
                crate::scalar::btree::BTREE_INDEX_VERSION,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();

        let result = index
            .search(&SargableQuery::Equals(sample_value), &NoOpMetricsCollector)
            .await
            .unwrap();

        assert!(result.is_exact());
        let row_addrs = result.row_addrs().true_rows();

        // The random data may have had duplicates so there might be more than 1 result
        // but even for boolean we shouldn't match the entire thing
        assert!(!row_addrs.is_empty());
        assert!(row_addrs.len().unwrap() < data.num_rows() as u64);
        assert!(row_addrs.contains(sample_row_id));
    }

    #[tokio::test]
    async fn btree_entire_null_page() {
        let tempdir = TempDir::default();
        let index_store = test_store(&tempdir);
        let batch = gen_batch()
            .col(
                VALUE_COLUMN_NAME,
                array::rand_utf8(ByteCount::from(0), false).with_nulls(&[true]),
            )
            .col(ROW_ADDR, array::step::<UInt64Type>())
            .into_batch_rows(RowCount::from(4096));
        assert_eq!(
            batch.as_ref().unwrap()[VALUE_COLUMN_NAME].null_count(),
            4096
        );
        let batches = vec![batch];
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let data = RecordBatchIterator::new(batches, schema);
        let data = lance_datafusion_exec::utils::reader_to_stream(Box::new(data));

        train_btree_index(
            data,
            index_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            None,
            None,
        )
        .await
        .unwrap();

        let index = BTreeIndexPlugin
            .load_index(
                index_store,
                &default_details::<pbold::BTreeIndexDetails>(),
                crate::scalar::btree::BTREE_INDEX_VERSION,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();

        let result = index
            .search(
                &SargableQuery::Equals(ScalarValue::Utf8(Some("foo".to_string()))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        assert!(result.is_exact());
        let row_addrs = result.row_addrs().true_rows();

        assert!(row_addrs.is_empty());

        let result = index
            .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(result.is_exact());
        let row_addrs = result.row_addrs().true_rows();
        assert_eq!(row_addrs.len(), Some(4096));
    }

    async fn train_bitmap(
        index_store: &Arc<dyn IndexStore>,
        data: impl RecordBatchReader + Send + Sync + 'static,
    ) {
        // Sort the data by value column (nulls first) to match the production
        // scanner behavior (TrainingOrdering::Values).
        let schema = data.schema();
        let batches: Vec<_> = data
            .into_iter()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        let combined = arrow::compute::concat_batches(&schema, &batches).unwrap();
        let options = arrow::compute::SortOptions {
            descending: false,
            nulls_first: true,
        };
        let indices =
            arrow::compute::sort_to_indices(combined.column(0), Some(options), None).unwrap();
        let sorted_columns: Vec<_> = combined
            .columns()
            .iter()
            .map(|col| arrow::compute::take(col.as_ref(), &indices, None).unwrap())
            .collect();
        let sorted_batch = RecordBatch::try_new(schema.clone(), sorted_columns).unwrap();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::once(async move { Ok(sorted_batch) }),
        ));

        let request = BitmapIndexPlugin
            .new_training_request("{}", &Field::new(VALUE_COLUMN_NAME, DataType::Int32, false))
            .unwrap();
        BitmapIndexPlugin
            .train_index(
                stream,
                index_store.as_ref(),
                request,
                None,
                crate::progress::noop_progress(),
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_bitmap_working() {
        let tempdir = TempDir::default();
        let index_store = test_store(&tempdir);

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));

        let batch1 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![Some("abcd"), None, Some("abcd")])),
                Arc::new(UInt64Array::from(vec![1, 2, 3])),
            ],
        )
        .unwrap();

        let batch2 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![
                    Some("apple"),
                    Some("hello"),
                    Some("abcd"),
                ])),
                Arc::new(UInt64Array::from(vec![4, 5, 6])),
            ],
        )
        .unwrap();

        let batches = vec![batch1, batch2];
        let data = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
        train_bitmap(&index_store, data).await;

        let index = BitmapIndex::load(index_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let result = index
            .search(
                &SargableQuery::Equals(ScalarValue::Utf8(None)),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        assert!(result.is_exact());
        let rows = result.row_addrs();
        assert!(rows.true_rows().is_empty());
        assert_eq!(rows.null_rows().len(), Some(6));
        for row_addr in 1..=6 {
            assert!(rows.null_rows().contains(row_addr));
        }

        let result = index
            .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
            .await
            .unwrap();

        assert!(result.is_exact());
        assert!(result.row_addrs().null_rows().is_empty());
        let row_addrs = result.row_addrs().true_rows();
        assert_eq!(Some(1), row_addrs.len());
        assert!(row_addrs.contains(2));

        let result = index
            .search(
                &SargableQuery::Equals(ScalarValue::Utf8(Some("abcd".to_string()))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        assert!(result.is_exact());
        let row_addrs = result.row_addrs().true_rows();
        assert_eq!(Some(3), row_addrs.len());
        assert!(row_addrs.contains(1));
        assert!(row_addrs.contains(3));
        assert!(row_addrs.contains(6));
    }

    #[tokio::test]
    async fn test_basic_bitmap() {
        let tempdir = TempDir::default();
        let index_store = test_store(&tempdir);
        let data = gen_batch()
            .col(VALUE_COLUMN_NAME, array::step::<Int32Type>())
            .col(ROW_ADDR, array::step::<UInt64Type>())
            .into_reader_rows(RowCount::from(4096), BatchCount::from(100));
        train_bitmap(&index_store, data).await;
        let index = BitmapIndex::load(index_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let result = index
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(10000))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        assert!(result.is_exact());
        let row_addrs = result.row_addrs().true_rows();
        assert_eq!(Some(1), row_addrs.len());
        assert!(row_addrs.contains(10000));

        let result = index
            .search(
                &SargableQuery::Range(
                    Bound::Unbounded,
                    Bound::Excluded(ScalarValue::Int32(Some(-100))),
                ),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        assert!(result.is_exact());
        let row_addrs = result.row_addrs().true_rows();
        assert!(row_addrs.is_empty());

        let result = index
            .search(
                &SargableQuery::Range(
                    Bound::Unbounded,
                    Bound::Excluded(ScalarValue::Int32(Some(100))),
                ),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        assert!(result.is_exact());
        let row_addrs = result.row_addrs().true_rows();
        assert_eq!(Some(100), row_addrs.len());
    }

    async fn check_bitmap(index: &BitmapIndex, query: SargableQuery, expected: &[u64]) {
        let results = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        assert!(results.is_exact());
        let expected_arr = RowAddrTreeMap::from_iter(expected);
        assert_eq!(&results.row_addrs().true_rows(), &expected_arr);
    }

    #[tokio::test]
    async fn test_bitmap_with_gaps() {
        let tempdir = TempDir::default();
        let index_store = test_store(&tempdir);
        let batch_one = gen_batch()
            .col(
                VALUE_COLUMN_NAME,
                array::cycle::<Int32Type>(vec![0, 1, 4, 5]),
            )
            .col(ROW_ADDR, array::cycle::<UInt64Type>(vec![0, 1, 2, 3]))
            .into_batch_rows(RowCount::from(4));
        let batch_two = gen_batch()
            .col(
                VALUE_COLUMN_NAME,
                array::cycle::<Int32Type>(vec![10, 11, 11, 15]),
            )
            .col(ROW_ADDR, array::cycle::<UInt64Type>(vec![40, 50, 60, 70]))
            .into_batch_rows(RowCount::from(4));
        let batch_three = gen_batch()
            .col(
                VALUE_COLUMN_NAME,
                array::cycle::<Int32Type>(vec![15, 15, 15, 15]),
            )
            .col(
                ROW_ADDR,
                array::cycle::<UInt64Type>(vec![400, 500, 600, 700]),
            )
            .into_batch_rows(RowCount::from(4));
        let batch_four = gen_batch()
            .col(
                VALUE_COLUMN_NAME,
                array::cycle::<Int32Type>(vec![15, 16, 20, 20]),
            )
            .col(
                ROW_ADDR,
                array::cycle::<UInt64Type>(vec![4000, 5000, 6000, 7000]),
            )
            .into_batch_rows(RowCount::from(4));
        let batches = vec![batch_one, batch_two, batch_three, batch_four];
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Int32, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let data = RecordBatchIterator::new(batches, schema);
        train_bitmap(&index_store, data).await;
        let index = BitmapIndex::load(index_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // The above should create four pages
        //
        // 0 - 5
        // 10 - 15
        // 15 - 15
        // 15 - 20
        //
        // This will help us test various indexing corner cases

        // No results (off the left side)
        check_bitmap(
            &index,
            SargableQuery::Equals(ScalarValue::Int32(Some(-3))),
            &[],
        )
        .await;

        check_bitmap(
            &index,
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Included(ScalarValue::Int32(Some(-3))),
            ),
            &[],
        )
        .await;

        check_bitmap(
            &index,
            SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(-10))),
                Bound::Included(ScalarValue::Int32(Some(-3))),
            ),
            &[],
        )
        .await;

        // Hitting the middle of a bucket
        check_bitmap(
            &index,
            SargableQuery::Equals(ScalarValue::Int32(Some(4))),
            &[2],
        )
        .await;

        // Hitting a gap between two buckets
        check_bitmap(
            &index,
            SargableQuery::Equals(ScalarValue::Int32(Some(7))),
            &[],
        )
        .await;

        // Hitting the lowest of the overlapping buckets
        check_bitmap(
            &index,
            SargableQuery::Equals(ScalarValue::Int32(Some(11))),
            &[50, 60],
        )
        .await;

        // Hitting the 15 shared on all three buckets
        check_bitmap(
            &index,
            SargableQuery::Equals(ScalarValue::Int32(Some(15))),
            &[70, 400, 500, 600, 700, 4000],
        )
        .await;

        // Hitting the upper part of the three overlapping buckets
        check_bitmap(
            &index,
            SargableQuery::Equals(ScalarValue::Int32(Some(20))),
            &[6000, 7000],
        )
        .await;

        // Ranges that capture multiple buckets
        check_bitmap(
            &index,
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Included(ScalarValue::Int32(Some(11))),
            ),
            &[0, 1, 2, 3, 40, 50, 60],
        )
        .await;

        check_bitmap(
            &index,
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::Int32(Some(11))),
            ),
            &[0, 1, 2, 3, 40],
        )
        .await;

        check_bitmap(
            &index,
            SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(4))),
                Bound::Unbounded,
            ),
            &[
                2, 3, 40, 50, 60, 70, 400, 500, 600, 700, 4000, 5000, 6000, 7000,
            ],
        )
        .await;

        check_bitmap(
            &index,
            SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(4))),
                Bound::Included(ScalarValue::Int32(Some(11))),
            ),
            &[2, 3, 40, 50, 60],
        )
        .await;

        check_bitmap(
            &index,
            SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(4))),
                Bound::Excluded(ScalarValue::Int32(Some(11))),
            ),
            &[2, 3, 40],
        )
        .await;

        check_bitmap(
            &index,
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Int32(Some(4))),
                Bound::Unbounded,
            ),
            &[
                3, 40, 50, 60, 70, 400, 500, 600, 700, 4000, 5000, 6000, 7000,
            ],
        )
        .await;

        check_bitmap(
            &index,
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Int32(Some(4))),
                Bound::Included(ScalarValue::Int32(Some(11))),
            ),
            &[3, 40, 50, 60],
        )
        .await;

        check_bitmap(
            &index,
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Int32(Some(4))),
                Bound::Excluded(ScalarValue::Int32(Some(11))),
            ),
            &[3, 40],
        )
        .await;

        check_bitmap(
            &index,
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Int32(Some(-50))),
                Bound::Excluded(ScalarValue::Int32(Some(1000))),
            ),
            &[
                0, 1, 2, 3, 40, 50, 60, 70, 400, 500, 600, 700, 4000, 5000, 6000, 7000,
            ],
        )
        .await;
    }

    #[tokio::test]
    async fn test_bitmap_update() {
        let index_dir = TempDir::default();
        let index_store = test_store(&index_dir);
        let data = gen_batch()
            .col(VALUE_COLUMN_NAME, array::step::<Int32Type>())
            .col(ROW_ADDR, array::step::<UInt64Type>())
            .into_reader_rows(RowCount::from(4096), BatchCount::from(1));
        train_bitmap(&index_store, data).await;
        let index = BitmapIndex::load(index_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let data = gen_batch()
            .col(VALUE_COLUMN_NAME, array::step_custom::<Int32Type>(4096, 1))
            .col(ROW_ADDR, array::step_custom::<UInt64Type>(4096, 1))
            .into_reader_rows(RowCount::from(4096), BatchCount::from(1));

        let updated_index_dir = TempDir::default();
        let updated_index_store = test_store(&updated_index_dir);
        index
            .update(
                lance_datafusion_exec::utils::reader_to_stream(Box::new(data)),
                updated_index_store.as_ref(),
                None,
            )
            .await
            .unwrap();
        let updated_index =
            BitmapIndex::load(updated_index_store, None, &LanceCache::no_cache(), true)
                .await
                .unwrap();

        let result = updated_index
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(5000))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        assert!(result.is_exact());
        let row_addrs = result.row_addrs().true_rows();
        assert_eq!(Some(1), row_addrs.len());
        assert!(row_addrs.contains(5000));
    }

    #[tokio::test]
    async fn test_bitmap_remap() {
        let index_dir = TempDir::default();
        let index_store = test_store(&index_dir);
        let data = gen_batch()
            .col(VALUE_COLUMN_NAME, array::step::<Int32Type>())
            .col(ROW_ADDR, array::step::<UInt64Type>())
            .into_reader_rows(RowCount::from(50), BatchCount::from(1));
        train_bitmap(&index_store, data).await;
        let index = BitmapIndex::load(index_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let mapping = (0..50)
            .map(|i| {
                let map_result = if i == 5 {
                    Some(65)
                } else if i == 7 {
                    None
                } else {
                    Some(i)
                };
                (i, map_result)
            })
            .collect::<HashMap<_, _>>();

        let remapped_dir = TempDir::default();
        let remapped_store = test_store(&remapped_dir);
        index
            .remap(&RowAddrRemap::direct(mapping), remapped_store.as_ref())
            .await
            .unwrap();
        let remapped_index = BitmapIndex::load(remapped_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // Remapped to new value
        assert!(
            remapped_index
                .search(
                    &SargableQuery::Equals(ScalarValue::Int32(Some(5))),
                    &NoOpMetricsCollector
                )
                .await
                .unwrap()
                .row_addrs()
                .selected(65)
        );
        // Deleted
        assert!(
            remapped_index
                .search(
                    &SargableQuery::Equals(ScalarValue::Int32(Some(7))),
                    &NoOpMetricsCollector
                )
                .await
                .unwrap()
                .row_addrs()
                .is_empty()
        );
        // Not remapped
        assert!(
            remapped_index
                .search(
                    &SargableQuery::Equals(ScalarValue::Int32(Some(3))),
                    &NoOpMetricsCollector
                )
                .await
                .unwrap()
                .row_addrs()
                .selected(3)
        );
    }

    async fn train_tag(
        index_store: &Arc<dyn IndexStore>,
        data: impl RecordBatchReader + Send + Sync + 'static,
    ) -> u32 {
        let data = lance_datafusion_exec::utils::reader_to_stream(Box::new(data));
        let request = LabelListIndexPlugin
            .new_training_request(
                "{}",
                &Field::new(
                    VALUE_COLUMN_NAME,
                    DataType::List(Arc::new(Field::new("item", DataType::UInt8, false))),
                    false,
                ),
            )
            .unwrap();
        LabelListIndexPlugin
            .train_index(
                data,
                index_store.as_ref(),
                request,
                None,
                crate::progress::noop_progress(),
            )
            .await
            .unwrap()
            .index_version
    }

    #[tokio::test]
    async fn test_label_list_index() {
        let tempdir = TempDir::default();
        let index_store = test_store(&tempdir);
        let data = gen_batch()
            .col(
                VALUE_COLUMN_NAME,
                array::rand_type(&DataType::List(Arc::new(Field::new(
                    "item",
                    DataType::UInt8,
                    false,
                )))),
            )
            .col(ROW_ADDR, array::step::<UInt64Type>())
            .into_batch_rows(RowCount::from(40960))
            .unwrap();

        let batch_reader = RecordBatchIterator::new(vec![Ok(data.clone())], data.schema());

        // This is probably enough data that we can be assured each tag is used at least once
        let index_version = train_tag(&index_store, batch_reader).await;

        // We scan through each list, if it was a match we run match_fn to check
        // if the match was correct if it was not a match we run no_match_fn to check
        // if the no-match was correct
        type MatchFn = Box<dyn Fn(&ScalarBuffer<u8>) -> bool>;
        let check = |query: LabelListQuery, match_fn: MatchFn, no_match_fn: MatchFn| {
            let index_store = index_store.clone();
            let data = data.clone();
            async move {
                let index = LabelListIndexPlugin
                    .load_index(
                        index_store,
                        &default_details::<pbold::LabelListIndexDetails>(),
                        index_version,
                        None,
                        &LanceCache::no_cache(),
                    )
                    .await
                    .unwrap();
                let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
                assert!(result.is_exact());
                let row_addrs = result.row_addrs().true_rows();

                let row_addrs_set = row_addrs
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect::<std::collections::HashSet<_>>();

                for (list, row_id) in data
                    .column(0)
                    .as_list::<i32>()
                    .iter()
                    .zip(data.column(1).as_primitive::<UInt64Type>())
                {
                    let list = list.unwrap();
                    let row_id = row_id.unwrap();
                    let vals = list.as_primitive::<UInt8Type>().values();
                    if row_addrs_set.contains(&row_id) {
                        assert!(match_fn(vals));
                    } else {
                        assert!(no_match_fn(vals));
                    }
                }
            }
        };

        // Simple check for 1 value (doesn't matter intersection vs union)
        check(
            LabelListQuery::HasAnyLabel(vec![ScalarValue::UInt8(Some(1))]),
            Box::new(|vals| vals.contains(&1)),
            Box::new(|vals| !vals.contains(&1)),
        )
        .await;
        check(
            LabelListQuery::HasAllLabels(vec![ScalarValue::UInt8(Some(1))]),
            Box::new(|vals| vals.contains(&1)),
            Box::new(|vals| !vals.contains(&1)),
        )
        .await;
        // Set intersection
        check(
            LabelListQuery::HasAllLabels(vec![
                ScalarValue::UInt8(Some(1)),
                ScalarValue::UInt8(Some(2)),
            ]),
            // Match must have 1 and 2
            Box::new(|vals| vals.contains(&1) && vals.contains(&2)),
            // No-match must either not have 1 or not have 2
            Box::new(|vals| !vals.contains(&1) || !vals.contains(&2)),
        )
        .await;
        // Set union
        check(
            LabelListQuery::HasAnyLabel(vec![
                ScalarValue::UInt8(Some(1)),
                ScalarValue::UInt8(Some(2)),
            ]),
            // Match either have 1 or have 2
            Box::new(|vals| vals.contains(&1) || vals.contains(&2)),
            // No-match must not have 1 and not have 2
            Box::new(|vals| !vals.contains(&1) && !vals.contains(&2)),
        )
        .await;
    }

    #[tokio::test]
    async fn test_label_list_null_handling() {
        let tempdir = TempDir::default();
        let index_store = test_store(&tempdir);

        // Create test data with null items within lists:
        // Row 0: [1, 2] - no nulls
        // Row 1: [3, null] - has a null item
        // Row 2: [4] - no nulls
        let list_array = ListArray::from_iter_primitive::<UInt8Type, _, _>(vec![
            Some(vec![Some(1), Some(2)]),
            Some(vec![Some(3), None]),
            Some(vec![Some(4)]),
        ]);
        let row_ids = UInt64Array::from_iter_values(0..3);
        // Create schema with nullable list items to match the ListArray
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                VALUE_COLUMN_NAME,
                DataType::List(Arc::new(Field::new("item", DataType::UInt8, true))),
                true,
            ),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(list_array), Arc::new(row_ids)],
        )
        .unwrap();

        let batch_reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let index_version = train_tag(&index_store, batch_reader).await;

        let index = LabelListIndexPlugin
            .load_index(
                index_store,
                &default_details::<pbold::LabelListIndexDetails>(),
                index_version,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();

        // Test: Search for lists containing value 1
        // Row 0: [1, 2] - contains 1 → TRUE
        // Row 1: [3, null] - null elements are ignored → FALSE
        // Row 2: [4] - doesn't contain 1 → FALSE
        let query = LabelListQuery::HasAnyLabel(vec![ScalarValue::UInt8(Some(1))]);
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match result {
            SearchResult::Exact(row_ids) => {
                let actual_rows: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert_eq!(
                    actual_rows,
                    vec![0],
                    "Should find row 0 where list contains 1"
                );

                assert!(
                    row_ids.null_rows().is_empty(),
                    "null_row_ids should be empty when null elements are ignored"
                );
            }
            _ => panic!("Expected Exact search result"),
        }
    }

    #[tokio::test]
    async fn test_label_list_bitmap_only_layout_is_compatible() {
        let tempdir = TempDir::default();
        let index_store = test_store(&tempdir);

        // Simulate an older released layout that only had the bitmap lookup file.
        let values = arrow_array::UInt8Array::from(vec![1, 2]);
        let row_ids = UInt64Array::from(vec![0, 2]);
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::UInt8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(values), Arc::new(row_ids)])
            .unwrap();

        BitmapIndexPlugin::train_bitmap_index(
            lance_datafusion_exec::utils::reader_to_stream(Box::new(RecordBatchIterator::new(
                vec![Ok(batch)],
                schema,
            ))),
            index_store.as_ref(),
        )
        .await
        .unwrap();

        let index = LabelListIndexPlugin
            .load_index(
                index_store,
                &default_details::<pbold::LabelListIndexDetails>(),
                0,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();

        let query = LabelListQuery::HasAnyLabel(vec![ScalarValue::UInt8(Some(1))]);
        // Legacy v0 bitmap-only layout lacks list-null metadata, so default search
        // (track_nulls = true) returns conservative AtLeast bounds while positive
        // membership search with track_nulls = false stays Exact.
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        match result {
            SearchResult::AtLeast(row_ids) => {
                assert!(row_ids.null_rows().is_empty());
                let actual_rows: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert_eq!(actual_rows, vec![0]);
            }
            _ => {
                panic!("Expected AtLeast search result for legacy v0 layout with track_nulls=true")
            }
        }

        let exact_result = index
            .search_with_options(
                &query,
                SearchOptions::default().with_track_nulls(false),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        match exact_result {
            SearchResult::Exact(row_ids) => {
                assert!(row_ids.null_rows().is_empty());
                let actual_rows: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert_eq!(actual_rows, vec![0]);
            }
            _ => panic!("Expected Exact search result when track_nulls=false"),
        }
    }

    #[rstest::rstest]
    #[case::v2_0(ConcreteFileVersion::V2_0, None)]
    #[case::stable(ConcreteFileVersion::V2_2, None)]
    #[case::stable_byte_budget(ConcreteFileVersion::V2_2, Some(16))]
    #[tokio::test]
    async fn test_read_record_batches_projected_duplicate_and_out_of_order(
        #[case] version: ConcreteFileVersion,
        #[case] byte_budget: Option<u64>,
    ) -> Result<()> {
        let tempdir = TempDir::default();
        let (storage, store) = concrete_test_store(&tempdir);
        let store = LanceIndexStore::with_format_version(
            storage,
            store.index_dir,
            store.caller_metadata_cache,
            version,
        );
        let batch = arrow_array::record_batch!(
            (
                "values",
                Utf8,
                [
                    "a", "bb", "ccc", "dddd", "eeee", "f", "gg", "h", "iii", "jj", "k"
                ]
            ),
            (
                "ids",
                UInt64,
                [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
            )
        )?;
        let mut writer = store.new_index_file("pages.lance", batch.schema()).await?;
        writer.write_record_batch(batch.clone()).await?;
        let file = writer.finish().await?;
        let reader: Arc<dyn IndexReader> = if let Some(bytes) = byte_budget {
            let scheduler = store
                .scheduler()
                .open_file_with_priority(
                    &store.index_file_path(&file.path)?,
                    store.io_priority,
                    &CachedFileSize::new(file.size_bytes),
                )
                .await?;
            let reader = CurrentFileReader::try_open(
                scheduler,
                None,
                Arc::default(),
                &store.scoped_metadata_cache,
                FileReaderOptions {
                    batch_size_bytes: Some(bytes),
                    ..Default::default()
                },
            )
            .await?;
            let reader = CurrentIndexReader(reader, 0, false, 0);
            let split = reader.read_range_stream(0..4, None, 4, 1).await?;
            assert!(split.try_collect::<Vec<_>>().await?.len() > 1);
            Arc::new(reader)
        } else {
            store.open_index_file(&file.path).await?
        };

        for (columns, expected) in [
            (None, batch.clone()),
            (Some(&["ids"][..]), batch.project(&[1])?),
        ] {
            let reordered = reader
                .read_record_batches_projected(&[2, 0, 2, u64::MAX, 1], 4, columns)
                .await?;
            assert_eq!(
                reordered,
                [
                    expected.slice(8, 3),
                    expected.slice(0, 4),
                    expected.slice(8, 3),
                    expected.slice(11, 0),
                    expected.slice(4, 4),
                ]
            );
            let disjoint = reader
                .read_record_batches_projected(&[0, 2], 4, columns)
                .await?;
            assert_eq!(disjoint, [expected.slice(0, 4), expected.slice(8, 3)]);
            let repeated = reader
                .read_record_batches_projected(&[2, 2], 0, columns)
                .await?;
            assert_eq!(repeated, [expected.slice(2, 1), expected.slice(2, 1)]);
        }
        Ok(())
    }

    /// Streams of posting lists rely on this limit to keep the i32 offsets of
    /// a batch from overflowing.
    #[rstest::rstest]
    #[case::mini_block(8)]
    #[case::full_zip(4096)]
    #[tokio::test]
    async fn test_with_batch_size_bytes_limits_batches(#[case] value_bytes: usize) -> Result<()> {
        const LIMIT: usize = 64 * 1024;
        const ROWS: usize = 2000;
        let tempdir = TempDir::default();
        let (storage, store) = concrete_test_store(&tempdir);
        let store = LanceIndexStore::with_format_version(
            storage,
            store.index_dir,
            store.caller_metadata_cache,
            ConcreteFileVersion::V2_2,
        );
        // One value in the middle is larger than the limit on its own.
        let values = arrow_array::BinaryArray::from_iter_values((0..ROWS).map(|row| {
            let len = if row == ROWS / 2 {
                3 * LIMIT
            } else {
                value_bytes + row % 7
            };
            vec![row as u8; len]
        }));
        let batch = RecordBatch::try_from_iter([("values", Arc::new(values) as _)])?;
        let mut writer = store.new_index_file("values.lance", batch.schema()).await?;
        writer.write_record_batch(batch.clone()).await?;
        writer.finish().await?;

        let reader = store.open_index_file("values.lance").await?;
        assert!(!reader.guarantees_byte_splitting());
        let reader = reader.with_batch_size_bytes(LIMIT as u64).unwrap();
        assert!(reader.guarantees_byte_splitting());
        let batches = reader
            .read_range_stream(0..ROWS, None, ROWS as u64, 2)
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        for batch in &batches {
            let bytes = batch["values"].as_binary::<i32>().values().len();
            assert!(
                bytes <= LIMIT || batch.num_rows() == 1,
                "{} rows with {bytes} bytes in one batch",
                batch.num_rows()
            );
        }
        let total = ROWS * (value_bytes + 3);
        assert!(
            batches.len() <= 4 * total.div_ceil(LIMIT) + 4,
            "{} batches for {total} bytes",
            batches.len()
        );
        assert_eq!(
            arrow::compute::concat_batches(&batch.schema(), &batches)?,
            batch
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_current_index_reader_with_io_stats_isolates_concurrent_reads() -> Result<()> {
        use lance_io::scheduler::IoStats;

        let tempdir = TempDir::default();
        let (storage, store) = concrete_test_store(&tempdir);
        let store = LanceIndexStore::with_format_version(
            storage,
            store.index_dir,
            store.caller_metadata_cache,
            ConcreteFileVersion::V2_2,
        );
        let batch = arrow_array::record_batch!(
            ("values", Utf8, ["alpha", "beta", "gamma", "delta"]),
            ("ids", UInt64, [10, 20, 30, 40])
        )?;
        let mut writer = store.new_index_file("shared.lance", batch.schema()).await?;
        writer.write_record_batch(batch).await?;
        let file = writer.finish().await?;

        let shared = store.open_index_file(&file.path).await?;
        let stats_a = IoStats::new();
        let stats_b = IoStats::new();
        let reader_a = shared.with_io_stats(stats_a.recorder()).unwrap();
        let reader_b = shared.with_io_stats(stats_b.recorder()).unwrap();

        let (batch_a, batch_b, batch_unbound) = tokio::join!(
            reader_a.read_range(0..2, Some(&["ids"])),
            reader_b.read_range(0..4, Some(&["values", "ids"])),
            shared.read_range(2..4, Some(&["values"])),
        );
        assert_eq!(batch_a?.num_rows(), 2);
        assert_eq!(batch_b?.num_rows(), 4);
        assert_eq!(batch_unbound?.num_rows(), 2);

        let snap_a = stats_a.snapshot();
        let snap_b = stats_b.snapshot();
        assert!(snap_a.bytes_read > 0 && snap_a.iops > 0);
        assert!(snap_b.bytes_read > 0 && snap_b.iops > 0);
        // Reading both columns (`values` + `ids`) must exceed reading only `ids`,
        // and subsequent reads on the unbound shared reader must not leak into either sink.
        assert!(snap_b.bytes_read > snap_a.bytes_read);

        let extra = shared.read_range(0..4, None).await?;
        assert_eq!(extra.num_rows(), 4);
        assert_eq!(stats_a.snapshot().bytes_read, snap_a.bytes_read);
        assert_eq!(stats_a.snapshot().iops, snap_a.iops);
        assert_eq!(stats_b.snapshot().bytes_read, snap_b.bytes_read);
        assert_eq!(stats_b.snapshot().iops, snap_b.iops);
        Ok(())
    }

    #[tokio::test]
    async fn test_file_metadata_size_hint_single_get_fallback_copy_rename_and_dir_switch()
    -> Result<()> {
        let tempdir = TempDir::default();
        let (storage, base_store) = concrete_test_store(&tempdir);
        let dir = base_store.index_dir.clone();
        let writer_store = LanceIndexStore::with_format_version(
            storage.clone(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        );

        // Build a file whose metadata tail exceeds the local 4 KiB default block size
        // (> 64 KiB, < 2 MiB chunked-read threshold) so unhinted opens need >= 2 GETs.
        let batch = arrow_array::record_batch!(
            ("values", Utf8, ["alpha", "beta", "gamma", "delta"]),
            ("ids", UInt64, [1, 2, 3, 4])
        )?;
        let mut writer = writer_store
            .new_index_file("large_meta.lance", batch.schema())
            .await?;
        writer.write_record_batch(batch).await?;
        let mut large_schema_meta = HashMap::new();
        large_schema_meta.insert("big_pad".to_string(), "x".repeat(96 * 1024));
        let index_file = writer.finish_with_metadata(large_schema_meta).await?;

        let enriched = writer_store.enrich_table_index_files(vec![index_file.clone()]);
        assert_eq!(enriched.len(), 1);
        let meta_size = enriched[0]
            .file_metadata_size_bytes
            .expect("written file must carry exact file_metadata_size_bytes")
            .get();
        assert!(meta_size > 96 * 1024);
        assert!(meta_size <= index_file.size_bytes);

        let file_sizes = HashMap::from([(index_file.path.clone(), index_file.size_bytes)]);
        let meta_sizes = HashMap::from([(index_file.path.clone(), meta_size)]);

        // 1. Unhinted open requires >= 2 read IOPs (footer probe + metadata fetch).
        let unhinted_store = LanceIndexStore::with_format_version(
            storage.clone(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        )
        .with_file_sizes(file_sizes.clone());
        let _ = storage.io_stats_incremental();
        let _ = unhinted_store.open_index_file(&index_file.path).await?;
        let unhinted_iops = storage.io_stats_incremental().read_iops;
        assert!(
            unhinted_iops >= 2,
            "expected >= 2 GETs without metadata hint, got {unhinted_iops}"
        );

        // 2. Hinted open fetches full metadata in exactly 1 GET (0 HEADs).
        let hinted_store = LanceIndexStore::with_format_version(
            storage.clone(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        )
        .with_file_sizes(file_sizes.clone())
        .with_file_metadata_sizes(meta_sizes.clone());
        let _ = storage.io_stats_incremental();
        let reader = hinted_store.open_index_file(&index_file.path).await?;
        let hinted_iops = storage.io_stats_incremental().read_iops;
        assert_eq!(
            hinted_iops, 1,
            "expected exactly 1 GET with valid file_metadata_size_bytes hint, got {hinted_iops}"
        );
        assert_eq!(reader.num_rows(), 4);

        // 3. Invalid, undersized, oversized, or over-budget hints fall back cleanly without error.
        for bad_hint in [0u64, 12, index_file.size_bytes + 4096] {
            let bad_store = LanceIndexStore::with_format_version(
                storage.clone(),
                dir.clone(),
                Arc::new(LanceCache::no_cache()),
                ConcreteFileVersion::V2_2,
            )
            .with_file_sizes(file_sizes.clone())
            .with_file_metadata_sizes(HashMap::from([(index_file.path.clone(), bad_hint)]));
            let r = bad_store.open_index_file(&index_file.path).await?;
            assert_eq!(r.num_rows(), 4);
        }
        let tight_budget_store = hinted_store.with_io_buffer_size(32 * 1024);
        let r = tight_budget_store.open_index_file(&index_file.path).await?;
        assert_eq!(r.num_rows(), 4);

        // 4. copy_index_file_to & rename_index_file preserve verified hints and clear on mismatch.
        let dest_dir = dir.clone().join("copied");
        let dest_store = LanceIndexStore::with_format_version(
            storage.clone(),
            dest_dir.clone(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        );
        let copied = hinted_store
            .copy_index_file_to(&index_file.path, "copied.lance", &dest_store)
            .await?;
        let copied_enriched = dest_store.enrich_table_index_files(vec![copied.clone()]);
        assert_eq!(
            copied_enriched[0]
                .file_metadata_size_bytes
                .map(NonZero::get),
            Some(meta_size)
        );
        let renamed = dest_store
            .rename_index_file("copied.lance", "renamed.lance")
            .await?;
        let renamed_enriched = dest_store.enrich_table_index_files(vec![renamed.clone()]);
        assert_eq!(
            renamed_enriched[0]
                .file_metadata_size_bytes
                .map(NonZero::get),
            Some(meta_size)
        );
        // Old name cleared after rename.
        let stale_old = dest_store.enrich_table_index_files(vec![copied]);
        assert_eq!(stale_old[0].file_metadata_size_bytes, None);

        // Copy from a store with mismatched recorded size must NOT carry a stale hint.
        let mismatched_store = LanceIndexStore::with_format_version(
            storage.clone(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        )
        .with_file_sizes(HashMap::from([(
            index_file.path.clone(),
            index_file.size_bytes + 1,
        )]))
        .with_file_metadata_sizes(meta_sizes);
        let mismatch_copied = mismatched_store
            .copy_index_file_to(&index_file.path, "renamed.lance", &dest_store)
            .await?;
        let mismatch_enriched = dest_store.enrich_table_index_files(vec![mismatch_copied]);
        assert_eq!(mismatch_enriched[0].file_metadata_size_bytes, None);

        // Equal-length overwrite of a file with an inherited persisted manifest hint MUST
        // tombstone that hint so a subsequent copy to another name does NOT resurrect it.
        let persisted_dest = LanceIndexStore::with_format_version(
            storage.clone(),
            dest_dir.clone(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        )
        .with_file_sizes(HashMap::from([(
            "a.lance".to_string(),
            index_file.size_bytes,
        )]))
        .with_file_metadata_sizes(HashMap::from([("a.lance".to_string(), meta_size)]));
        // Seed `a.lance` on disk, then overwrite with an equal-length file from an unhinted store.
        let _ = hinted_store
            .copy_index_file_to(&index_file.path, "a.lance", &dest_store)
            .await?;
        let unhinted_src = LanceIndexStore::with_format_version(
            storage.clone(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        );
        let overwritten = unhinted_src
            .copy_index_file_to(&index_file.path, "a.lance", &persisted_dest)
            .await?;
        assert_eq!(overwritten.size_bytes, index_file.size_bytes);
        let copied_after_overwrite = persisted_dest
            .copy_index_file_to("a.lance", "b.lance", &persisted_dest)
            .await?;
        let after_overwrite_enriched =
            persisted_dest.enrich_table_index_files(vec![copied_after_overwrite]);
        assert_eq!(
            after_overwrite_enriched[0].file_metadata_size_bytes, None,
            "equal-length unhinted overwrite must tombstone inherited manifest hint on later copy"
        );

        // 5. for_index_dir clears file_sizes, file_metadata_sizes, AND written_metadata_sizes.
        let switched = writer_store.for_index_dir(dest_dir, Arc::new(LanceCache::no_cache()));
        assert!(switched.file_sizes.is_empty());
        assert!(switched.file_metadata_sizes.is_empty());
        assert!(
            switched
                .enrich_table_index_files(vec![index_file])
                .into_iter()
                .all(|f| f.file_metadata_size_bytes.is_none())
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_short_metadata_hint_never_shrinks_default_window_for_pre_descriptor_global_buffer()
    -> Result<()> {
        let tempdir = TempDir::default();
        let (storage, base_store) = concrete_test_store(&tempdir);
        let dir = base_store.index_dir.clone();
        let writer_store = LanceIndexStore::with_format_version(
            storage.clone(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        );

        // Write enough column data (flushed eagerly via small write buffer) so file_size > 4 KiB
        // block_size, then append a small pre-descriptor global buffer right before FileDescriptor
        // (mirroring BloomFilter's null_bitmap). That places the global buffer inside the default
        // 4 KiB tail window while `file_metadata_size_bytes` stays smaller than 4 KiB.
        let writer_store = writer_store.with_write_buffer_size(1)?;
        let values: Vec<u64> = (0..2048u64)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .collect();
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "v",
            DataType::UInt64,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(arrow_array::UInt64Array::from(values))],
        )?;
        let mut writer = writer_store.new_index_file("gbo.lance", schema).await?;
        writer.write_record_batch(batch).await?;
        let gbo_payload = Bytes::from(vec![0xABu8; 512]);
        let gbo_idx = writer.add_global_buffer(gbo_payload.clone()).await?;
        let file = writer.finish().await?;

        let enriched = writer_store
            .as_any()
            .downcast_ref::<LanceIndexStore>()
            .unwrap()
            .enrich_table_index_files(vec![file.clone()]);
        let meta_size = enriched[0].file_metadata_size_bytes.unwrap().get();
        let default_read_size = storage.block_size() as u64;
        assert!(
            file.size_bytes > default_read_size,
            "file ({}) should exceed block_size ({default_read_size})",
            file.size_bytes
        );
        assert!(
            meta_size < default_read_size,
            "metadata tail ({meta_size}) should be smaller than block_size ({default_read_size})"
        );

        let file_sizes = HashMap::from([(file.path.clone(), file.size_bytes)]);

        // Unhinted baseline: open + read_global_buffer.
        let unhinted_store = LanceIndexStore::with_format_version(
            storage.clone(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        )
        .with_file_sizes(file_sizes.clone());
        let _ = storage.io_stats_incremental();
        let reader_unhinted = unhinted_store.open_index_file(&file.path).await?;
        let got_unhinted = reader_unhinted.read_global_buffer(gbo_idx).await?;
        let unhinted_iops = storage.io_stats_incremental().read_iops;
        assert_eq!(got_unhinted, gbo_payload);
        assert_eq!(
            unhinted_iops, 1,
            "default window should retain pre-descriptor global buffer in 1 GET"
        );

        // Hinted open with short meta_size < block_size must NOT shrink the window or add GETs.
        let hinted_store = LanceIndexStore::with_format_version(
            storage.clone(),
            dir,
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        )
        .with_file_sizes(file_sizes)
        .with_file_metadata_sizes(HashMap::from([(file.path.clone(), meta_size)]));
        let _ = storage.io_stats_incremental();
        let reader_hinted = hinted_store.open_index_file(&file.path).await?;
        let got_hinted = reader_hinted.read_global_buffer(gbo_idx).await?;
        let hinted_iops = storage.io_stats_incremental().read_iops;
        assert_eq!(got_hinted, gbo_payload);
        assert_eq!(
            hinted_iops, unhinted_iops,
            "short file_metadata_size_bytes hint must not regress open+read_global_buffer IOPs"
        );
        Ok(())
    }

    #[test]
    fn test_legacy_binary_nullable_no_nulls_flat_bound_and_probe() {
        use lance_encoding::format::pb;

        let idx_flat = pb::ArrayEncoding {
            array_encoding: Some(pb::array_encoding::ArrayEncoding::Flat(pb::Flat {
                bits_per_value: 64,
                buffer: Some(pb::Buffer {
                    buffer_index: 0,
                    buffer_type: pb::buffer::BufferType::Page as i32,
                }),
                compression: None,
            })),
        };
        let wrapped_indices = pb::ArrayEncoding {
            array_encoding: Some(pb::array_encoding::ArrayEncoding::Nullable(Box::new(
                pb::Nullable {
                    nullability: Some(pb::nullable::Nullability::NoNulls(Box::new(
                        pb::nullable::NoNull {
                            values: Some(Box::new(idx_flat)),
                        },
                    ))),
                },
            ))),
        };
        let bytes_flat = pb::ArrayEncoding {
            array_encoding: Some(pb::array_encoding::ArrayEncoding::Flat(pb::Flat {
                bits_per_value: 8,
                buffer: Some(pb::Buffer {
                    buffer_index: 1,
                    buffer_type: pb::buffer::BufferType::Page as i32,
                }),
                compression: None,
            })),
        };
        let binary = pb::ArrayEncoding {
            array_encoding: Some(pb::array_encoding::ArrayEncoding::Binary(Box::new(
                pb::Binary {
                    indices: Some(Box::new(wrapped_indices)),
                    bytes: Some(Box::new(bytes_flat)),
                    null_adjustment: 1024,
                },
            ))),
        };

        assert_eq!(
            legacy_array_encoding_uncompressed_bound(&binary, 4096, 16),
            Some(4096)
        );
        assert_eq!(legacy_flat_binary_encoding(&binary), Some((64, 0, 1024)));
    }
}
