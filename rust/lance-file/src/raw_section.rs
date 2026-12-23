// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lightweight, zero-copy raw global-buffer section reader and integrity helpers
//! for binary payloads stored inside standard `lance-file` v2.1–v2.3 containers.
//!
//! Layout supported (100% wire-compatible with stock `lance-file` v2.1–v2.3):
//! `[Columnar Pages / Streamed 64B-aligned Slab GBOs][GBO[0] FileDescriptor][Tail GBOs][ColumnMetadata][CMO][GBO Table][40B Footer]`

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "crc"))))]
use std::sync::LazyLock;

use bytes::{Bytes, BytesMut};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_derive::async_trait;
use lance_io::object_store::ObjectStore;
use lance_io::storage::Path;

use crate::reader::{
    BufferDescriptor, CachedFileMetadata, FOOTER_LEN, FileMetadataIndex, FileReader, Footer,
    RawFileMetadata, with_file_context,
};
use crate::version::ConcreteFileVersion;
use crate::versions;

/// Default tail probe size when no valid advisory `file_metadata_size_bytes` hint is supplied.
pub(crate) const DEFAULT_RAW_TAIL_PROBE_BYTES: u64 = 64 * 1024;
/// Default chunk size for parallel multi-MiB tail or whole-buffer reads (`512 KiB`).
pub(crate) const DEFAULT_RAW_CHUNK_BYTES: usize = 512 * 1024;
/// Default maximum concurrent chunk GETs per tail/buffer fetch.
pub(crate) const DEFAULT_RAW_MAX_CONCURRENCY: usize = 32;
/// Safety cap on an advisory hint or unbudgeted metadata read when no explicit [`RawIoBudget`] is provided (`64 MiB`).
pub(crate) const DEFAULT_MAX_UNBUDGETED_TAIL_BYTES: u64 = 64 * 1024 * 1024;

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "crc"))))]
static CRC32C_TABLE: LazyLock<[u32; 256]> = LazyLock::new(|| {
    const POLY: u32 = 0x82F6_3B78;
    let mut table = [0u32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut crc = i as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ POLY;
            } else {
                crc >>= 1;
            }
        }
        *slot = crc;
    }
    table
});

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "crc"))))]
#[inline]
fn crc32c_sw(data: &[u8]) -> u32 {
    let table = &*CRC32C_TABLE;
    let mut crc = !0u32;
    for &b in data {
        crc = (crc >> 8) ^ table[((crc as u8) ^ b) as usize];
    }
    !crc
}

/// CRC32C (Castagnoli) checksum, using hardware instructions on `aarch64` builds
/// compiled with `+crc` and a table-driven software implementation elsewhere.
#[inline]
pub fn crc32c_bytes(data: &[u8]) -> u32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    {
        // SAFETY: `target_feature = "crc"` guarantees ARMv8 CRC32C instructions are available.
        // Pointer advances are strictly bounded by `data.len()` and use unaligned reads.
        unsafe {
            use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32cw};
            let mut crc = !0u32;
            let mut ptr = data.as_ptr();
            let mut rem = data.len();
            while rem >= 8 {
                let v = std::ptr::read_unaligned(ptr as *const u64);
                crc = __crc32cd(crc, v);
                ptr = ptr.add(8);
                rem -= 8;
            }
            if rem >= 4 {
                let v = std::ptr::read_unaligned(ptr as *const u32);
                crc = __crc32cw(crc, v);
                ptr = ptr.add(4);
                rem -= 4;
            }
            while rem > 0 {
                crc = __crc32cb(crc, *ptr);
                ptr = ptr.add(1);
                rem -= 1;
            }
            !crc
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "crc")))]
    {
        crc32c_sw(data)
    }
}

/// Optional **in-flight I/O transfer byte** budget enforced during [`RawSectionReader::open`]
/// and subsequent reads.
///
/// # Accounting Contract
/// - Leases account for **in-flight wire I/O transfer bytes**, not total resident heap.
/// - Every read validates `bytes <= max_single_io()` **before** calling [`Self::acquire_io`].
/// - Multi-chunk parallel reads temporarily allocate an additional assembly buffer while
///   concatenating chunks; [`RawSectionReader::open`] releases its I/O lease before returning,
///   while retained post-descriptor tail global buffers remain resident for the reader's lifetime.
/// - Implementations that enforce single-lease zero-hold-and-wait discipline rely on
///   [`RawSectionReader::open`] dropping prior buffers and leases before acquiring any fallback
///   lease.
#[async_trait]
pub trait RawIoBudget: Send + Sync {
    async fn acquire_io(&self, bytes: usize) -> Result<Box<dyn Send + Sync>>;
    fn max_single_io(&self) -> usize;
}

/// Options controlling [`RawSectionReader::open`].
#[derive(Debug, Clone, Copy)]
pub struct RawSectionOpenOptions {
    pub known_file_size: Option<u64>,
    pub metadata_size_hint: Option<u64>,
    pub chunk_bytes: usize,
    pub max_concurrency: usize,
    pub max_unbudgeted_tail_bytes: u64,
    /// When `true`, copy any column-metadata and CMO bytes already covered by the initial tail
    /// probe so co-located Arrow columns (for example, `FULLZIP` covering fields) can be opened
    /// via [`RawSectionReader::read_file_metadata`] or [`RawSectionReader::read_metadata_index`]
    /// with zero duplicate metadata GETs.
    ///
    /// Defaults to `false` so pure raw-GBO readers pay zero extra memory or copy overhead.
    pub retain_column_metadata: bool,
}

impl Default for RawSectionOpenOptions {
    fn default() -> Self {
        Self {
            known_file_size: None,
            metadata_size_hint: None,
            chunk_bytes: DEFAULT_RAW_CHUNK_BYTES,
            max_concurrency: DEFAULT_RAW_MAX_CONCURRENCY,
            max_unbudgeted_tail_bytes: DEFAULT_MAX_UNBUDGETED_TAIL_BYTES,
            retain_column_metadata: false,
        }
    }
}

/// Adaptive 1-RTT parallel range reader verifying exact chunk byte counts.
///
/// Splits ranges larger than `chunk_bytes` into at most `max_concurrency.clamp(1, 32)`
/// concurrent `store.read_range` calls by scaling chunk size up to 64 KiB multiples when
/// `total > chunk_bytes * max_concurrency` (preventing multi-RTT spill on e.g. 19 MiB tails).
pub(crate) async fn read_range_parallel(
    store: &ObjectStore,
    path: &Path,
    range: Range<u64>,
    chunk_bytes: usize,
    max_concurrency: usize,
) -> Result<Bytes> {
    if range.start > range.end {
        return Err(Error::invalid_input(format!(
            "Invalid byte range {range:?}: start is after end"
        )));
    }
    let total_u64 = range.end - range.start;
    let total = usize::try_from(total_u64)
        .map_err(|_| Error::invalid_input(format!("Byte range {range:?} exceeds usize::MAX")))?;
    if total == 0 {
        return Ok(Bytes::new());
    }
    let c = max_concurrency.clamp(1, 32);
    let base_chunk = chunk_bytes.max(64 * 1024);
    if total <= base_chunk || c == 1 {
        let bytes = store.read_range(path, range.clone()).await?;
        verify_exact_len(&range, &bytes)?;
        return Ok(bytes);
    }

    let eff_chunk = base_chunk
        .max(total.div_ceil(c))
        .next_multiple_of(64 * 1024);
    let num_chunks = total.div_ceil(eff_chunk);
    let ranges: Vec<(usize, Range<u64>)> = (0..num_chunks)
        .map(|i| {
            let start = range.start + (i * eff_chunk) as u64;
            let end = range.start + ((i + 1) * eff_chunk).min(total) as u64;
            (i, start..end)
        })
        .collect();

    let mut chunks: Vec<(usize, Bytes)> = stream::iter(ranges)
        .map(|(idx, chunk)| async move {
            let b = store.read_range(path, chunk.clone()).await?;
            verify_exact_len(&chunk, &b)?;
            Ok::<_, Error>((idx, b))
        })
        .buffer_unordered(num_chunks.min(c))
        .try_collect()
        .await?;

    chunks.sort_unstable_by_key(|(idx, _)| *idx);
    let mut combined = BytesMut::with_capacity(total);
    for (_, b) in chunks {
        combined.extend_from_slice(&b);
    }
    Ok(combined.freeze())
}

#[inline]
fn verify_exact_len(range: &Range<u64>, bytes: &Bytes) -> Result<()> {
    let expected = (range.end - range.start) as usize;
    if bytes.len() != expected {
        return Err(Error::io(format!(
            "Short or mismatched read for range {}..{}: expected {} bytes, got {}",
            range.start,
            range.end,
            expected,
            bytes.len()
        )));
    }
    Ok(())
}

/// Lightweight raw global-buffer reader for standard `lance-file` v2.1–v2.3 files.
///
/// Opens in 0 HEADs + 1 parallel RTT when `known_file_size` and `metadata_size_hint` are
/// supplied, skips CMO & `ColumnMetadata` decoding during `open`, retains post-descriptor tail
/// global buffers, optionally copies covered column-metadata/CMO bytes for zero-duplicate-GET
/// co-located Arrow column opens ([`Self::read_file_metadata`] / [`Self::read_metadata_index`]),
/// and supports direct bounds-checked zero-copy sub-range reads gated by the retained optional
/// [`RawIoBudget`].
#[derive(Clone)]
pub struct RawSectionReader {
    store: Arc<ObjectStore>,
    path: Path,
    file_size: u64,
    version: ConcreteFileVersion,
    footer: Footer,
    num_rows: u64,
    schema: Arc<Schema>,
    gbo_table: Arc<Vec<BufferDescriptor>>,
    retained_tail_buffers: BTreeMap<u32, Bytes>,
    retained_cmo_table: Option<Bytes>,
    retained_column_metadata: Option<(u64, Bytes)>,
    chunk_bytes: usize,
    max_concurrency: usize,
    max_unbudgeted_tail_bytes: u64,
    budget: Option<Arc<dyn RawIoBudget>>,
}

impl std::fmt::Debug for RawSectionReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawSectionReader")
            .field("path", &self.path)
            .field("file_size", &self.file_size)
            .field("version", &self.version)
            .field("num_rows", &self.num_rows)
            .field("num_columns", &self.footer.num_columns)
            .field("gbo_count", &self.gbo_table.len())
            .field("retained_tail_count", &self.retained_tail_buffers.len())
            .field("has_retained_cmo", &self.retained_cmo_table.is_some())
            .field(
                "retained_column_metadata_bytes",
                &self
                    .retained_column_metadata
                    .as_ref()
                    .map(|(_, b)| b.len())
                    .unwrap_or(0),
            )
            .field("has_budget", &self.budget.is_some())
            .finish()
    }
}

impl RawSectionReader {
    /// Open a Lance v2.1–v2.3 file for lightweight global-buffer / raw-section access.
    ///
    /// When `budget` is provided, it is retained on the reader and enforced on both `open`
    /// and every subsequent non-retained read (`read_global_buffer`, `read_global_buffer_range`,
    /// and `read_global_buffer_ranges`).
    pub async fn open(
        store: Arc<ObjectStore>,
        path: Path,
        opts: RawSectionOpenOptions,
        budget: Option<Arc<dyn RawIoBudget>>,
    ) -> Result<Self> {
        let named = |e| with_file_context(&path, e);
        let budget_ref = budget.as_deref();
        let file_size = match opts.known_file_size {
            Some(sz) => sz,
            None => store.size(&path).await?,
        };
        if file_size < FOOTER_LEN as u64 {
            return Err(Error::corrupt_file(
                path,
                format!(
                    "File size {} is smaller than {}-byte Lance footer",
                    file_size, FOOTER_LEN
                ),
            ));
        }

        let (max_allowed_tail, unbudgeted_cap): (u64, Option<u64>) = match budget_ref {
            Some(b) => (b.max_single_io() as u64, None),
            None => (
                opts.max_unbudgeted_tail_bytes,
                Some(opts.max_unbudgeted_tail_bytes),
            ),
        };
        if max_allowed_tail < FOOTER_LEN as u64 {
            return Err(Error::invalid_input(format!(
                "Maximum single tail read size ({max_allowed_tail}) is smaller than {FOOTER_LEN}-byte Lance footer"
            )));
        }

        // Advisory hint guard: ignore invalid or oversized hints rather than clamping to
        // `file_size`, avoiding OOM or false InvalidInput on multi-GiB single-file containers.
        let initial_tail_len = match opts.metadata_size_hint {
            Some(hint)
                if hint >= FOOTER_LEN as u64 && hint <= file_size && hint <= max_allowed_tail =>
            {
                hint
            }
            _ => DEFAULT_RAW_TAIL_PROBE_BYTES
                .min(file_size)
                .min(max_allowed_tail),
        };

        let tail_offset = file_size - initial_tail_len;
        let mut lease =
            check_and_acquire_budget(budget_ref, initial_tail_len, unbudgeted_cap).await?;
        let mut tail_bytes = Some(
            read_range_parallel(
                &store,
                &path,
                tail_offset..file_size,
                opts.chunk_bytes,
                opts.max_concurrency,
            )
            .await?,
        );

        let footer = FileReader::decode_footer(tail_bytes.as_ref().expect("probe tail present"))
            .map_err(|e| Error::corrupt_file(path.clone(), e.to_string()))?;
        let version =
            ConcreteFileVersion::from_footer_numbers(footer.major_version, footer.minor_version)?;
        if matches!(version, ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0) {
            return Err(Error::not_supported_source(
                format!("RawSectionReader requires Lance file format v2.1+, got {version:?}")
                    .into(),
            ));
        }
        FileReader::validate_footer(&footer, file_size).map_err(named)?;

        // Validate that the GBO table lies completely before the 40-byte footer before
        // slicing or issuing any fallback read (validate_footer only checks <= file_size).
        let gbo_table_end = file_size - FOOTER_LEN as u64;
        let expected_gbo_bytes = u64::from(footer.num_global_buffers)
            .checked_mul(16)
            .ok_or_else(|| {
                Error::corrupt_file(
                    path.clone(),
                    "Global buffer table byte length overflows u64",
                )
            })?;
        let expected_gbo_end = footer
            .global_buff_offsets_start
            .checked_add(expected_gbo_bytes)
            .ok_or_else(|| {
                Error::corrupt_file(path.clone(), "Global buffer table end offset overflows u64")
            })?;
        if footer.global_buff_offsets_start > gbo_table_end || expected_gbo_end > gbo_table_end {
            return Err(Error::corrupt_file(
                path,
                format!(
                    "Global buffer table {}..{} extends into or past the {}-byte footer (footer_start={})",
                    footer.global_buff_offsets_start, expected_gbo_end, FOOTER_LEN, gbo_table_end
                ),
            ));
        }

        // Decode the GBO table. On a short probe, drop the initial buffer and release its lease
        // BEFORE acquiring a new lease, and fetch ONLY `[global_buff_offsets_start..expected_gbo_end)`
        // (never reading column metadata).
        let gbo_table = if footer.global_buff_offsets_start >= tail_offset {
            let gbo_rel = (footer.global_buff_offsets_start - tail_offset) as usize;
            let gbo_rel_end = (expected_gbo_end - tail_offset) as usize;
            let gbo_bytes = tail_bytes
                .as_ref()
                .expect("probe tail present")
                .slice(gbo_rel..gbo_rel_end);
            let decoded = FileReader::do_decode_gbo_table(&gbo_bytes, &footer).map_err(named)?;
            drop(gbo_bytes);
            decoded
        } else {
            let gbo_range = footer.global_buff_offsets_start..expected_gbo_end;
            let gbo_len = gbo_range.end - gbo_range.start;
            tail_bytes = None;
            lease = None;
            let gbo_lease = check_and_acquire_budget(budget_ref, gbo_len, unbudgeted_cap).await?;
            let gbo_bytes = read_range_parallel(
                &store,
                &path,
                gbo_range,
                opts.chunk_bytes,
                opts.max_concurrency,
            )
            .await?;
            let decoded = FileReader::do_decode_gbo_table(&gbo_bytes, &footer).map_err(named)?;
            drop(gbo_bytes);
            drop(gbo_lease);
            decoded
        };
        FileReader::validate_gbo_table(&gbo_table, file_size, version)?;
        if gbo_table.is_empty() {
            return Err(Error::corrupt_file(
                path,
                "File did not contain global buffer 0 (FileDescriptor)",
            ));
        }

        let schema_range = gbo_table[0].checked_range(0, file_size)?;
        if schema_range.end > footer.column_meta_start {
            return Err(Error::corrupt_file(
                path,
                format!(
                    "FileDescriptor GBO[0] range {:?} extends past column_meta_start ({})",
                    schema_range, footer.column_meta_start
                ),
            ));
        }

        // When opted in and the initial tail probe is still live, copy any covered CMO and
        // column-metadata suffix BEFORE dropping `tail_bytes` and `lease` (including on a short
        // probe that still needs a `GBO[0]` fallback). Copying out of `tb` guarantees returned
        // `CachedFileMetadata` / `FileMetadataIndex` values never pin the initial tail allocation
        // via column-metadata references, while preserving single-lease drop-before-acquire.
        let (retained_cmo_table, retained_column_metadata) =
            if opts.retain_column_metadata && footer.num_columns > 0 {
                if let Some(tb) = tail_bytes.as_ref() {
                    let retained_cmo = match checked_cmo_range(&footer, &path) {
                        Ok(cmo_range)
                            if cmo_range.start >= tail_offset && cmo_range.end <= file_size =>
                        {
                            let rel_start = (cmo_range.start - tail_offset) as usize;
                            let rel_end = (cmo_range.end - tail_offset) as usize;
                            Some(Bytes::copy_from_slice(&tb[rel_start..rel_end]))
                        }
                        _ => None,
                    };
                    let col_start = footer.column_meta_start.max(tail_offset);
                    let col_end = footer.column_meta_offsets_start;
                    let retained_col = if col_start < col_end && col_end <= file_size {
                        let rel_start = (col_start - tail_offset) as usize;
                        let rel_end = (col_end - tail_offset) as usize;
                        Some((col_start, Bytes::copy_from_slice(&tb[rel_start..rel_end])))
                    } else {
                        None
                    };
                    (retained_cmo, retained_col)
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

        // Fast path: initial probe covered both the GBO table and `GBO[0]` (FileDescriptor).
        // Retain post-descriptor tail GBOs that lie completely within `[tail_offset..file_size)`
        // and before `footer.column_meta_start`.
        // Fallback path: drop the initial probe and lease BEFORE acquiring a new lease and fetch
        // ONLY `GBO[0]` (`schema_range`) — never reading column metadata or unprobed GBOs.
        let mut retained_tail_buffers = BTreeMap::new();
        let (num_rows, schema) = if let Some(tb) = tail_bytes.take()
            && schema_range.start >= tail_offset
            && schema_range.end <= file_size
        {
            let schema_rel_start = (schema_range.start - tail_offset) as usize;
            let schema_rel_end = (schema_range.end - tail_offset) as usize;
            let schema_bytes = tb.slice(schema_rel_start..schema_rel_end);
            let decoded = FileReader::decode_schema(schema_bytes, version).map_err(named)?;

            let mut eligible: Vec<(u32, usize, usize)> = Vec::new();
            let mut total_retained_bytes: usize = 0;
            for (idx, desc) in gbo_table.iter().enumerate().skip(1) {
                let range = desc.checked_range(idx, file_size)?;
                if range.start >= schema_range.end
                    && range.end <= footer.column_meta_start
                    && range.start >= tail_offset
                    && range.end <= file_size
                {
                    let rel_start = (range.start - tail_offset) as usize;
                    let rel_end = (range.end - tail_offset) as usize;
                    total_retained_bytes = total_retained_bytes.saturating_add(rel_end - rel_start);
                    eligible.push((idx as u32, rel_start, rel_end));
                }
            }
            let zero_copy_slice = total_retained_bytes.saturating_mul(2) >= tb.len();
            for (idx, rel_start, rel_end) in eligible {
                let buf = if zero_copy_slice {
                    tb.slice(rel_start..rel_end)
                } else {
                    Bytes::copy_from_slice(&tb[rel_start..rel_end])
                };
                retained_tail_buffers.insert(idx, buf);
            }
            drop(tb);
            drop(lease);
            decoded
        } else {
            drop(tail_bytes);
            drop(lease);
            let schema_len = schema_range.end - schema_range.start;
            let schema_lease =
                check_and_acquire_budget(budget_ref, schema_len, unbudgeted_cap).await?;
            let schema_bytes = read_range_parallel(
                &store,
                &path,
                schema_range,
                opts.chunk_bytes,
                opts.max_concurrency,
            )
            .await?;
            let decoded = FileReader::decode_schema(schema_bytes, version).map_err(named)?;
            drop(schema_lease);
            decoded
        };

        Ok(Self {
            store,
            path,
            file_size,
            version,
            footer,
            num_rows,
            schema: Arc::new(schema),
            gbo_table: Arc::new(gbo_table),
            retained_tail_buffers,
            retained_cmo_table,
            retained_column_metadata,
            chunk_bytes: opts.chunk_bytes,
            max_concurrency: opts.max_concurrency,
            max_unbudgeted_tail_bytes: opts.max_unbudgeted_tail_bytes,
            budget,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    pub fn version(&self) -> ConcreteFileVersion {
        self.version
    }

    pub fn num_rows(&self) -> u64 {
        self.num_rows
    }

    /// Returns the number of physical columns recorded in the file footer.
    pub fn num_columns(&self) -> u32 {
        self.footer.num_columns
    }

    /// Returns `true` when this reader already retains the complete column-metadata and CMO
    /// regions needed to satisfy [`Self::read_file_metadata`] with zero additional metadata GETs
    /// (or when the file has zero physical columns).
    ///
    /// On a short probe with `retain_column_metadata: true`, this returns `false` even if a
    /// trailing suffix of column metadata was retained and can still satisfy individual projected
    /// columns via [`Self::read_metadata_index`] without extra metadata I/O.
    pub fn has_full_column_metadata(&self) -> bool {
        if self.footer.num_columns == 0 {
            return true;
        }
        if self.retained_cmo_table.is_none() {
            return false;
        }
        let expected_col_bytes = self
            .footer
            .column_meta_offsets_start
            .saturating_sub(self.footer.column_meta_start);
        if expected_col_bytes == 0 {
            return true;
        }
        matches!(
            &self.retained_column_metadata,
            Some((start, bytes))
                if *start == self.footer.column_meta_start
                    && bytes.len() as u64 == expected_col_bytes
        )
    }

    /// Release any column-metadata and CMO bytes retained on this reader instance.
    ///
    /// Subsequent calls to [`Self::read_file_metadata`] or [`Self::read_metadata_index`] will
    /// fetch the required column-metadata or CMO ranges from the object store on demand. This
    /// releases only this reader's retained column-metadata references and leaves
    /// `retained_tail_buffers` unchanged.
    pub fn clear_retained_column_metadata(&mut self) {
        self.retained_cmo_table = None;
        self.retained_column_metadata = None;
    }

    /// Build a full [`CachedFileMetadata`] suitable for [`FileReader::try_open_with_file_metadata`]
    /// or [`crate::reader::ProjectedFileReader::try_open_with_file_metadata`].
    ///
    /// Issues **zero** additional metadata GETs when the file has zero physical columns or when
    /// `retain_column_metadata` captured the complete column-metadata and CMO regions during
    /// [`Self::open`]. Otherwise fetches only the valid `[column_meta_start..cmo_end)` range
    /// gated by the reader's [`RawIoBudget`] (or `max_unbudgeted_tail_bytes` when unbudgeted).
    ///
    /// `retained_global_buffers` is intentionally left empty on the returned metadata so caching
    /// or holding it never pins or double-counts large raw tail global buffers; access tail global
    /// buffers through [`Self::retained_global_buffer`] or [`Self::read_global_buffer`].
    pub async fn read_file_metadata(&self) -> Result<CachedFileMetadata> {
        let named = |e| with_file_context(&self.path, e);
        let column_metadatas = if self.footer.num_columns == 0 {
            Vec::new()
        } else {
            let cmo_range = checked_cmo_range(&self.footer, &self.path)?;
            if self.has_full_column_metadata() {
                let cmo_bytes = self
                    .retained_cmo_table
                    .as_ref()
                    .expect("has_full_column_metadata checked retained_cmo_table")
                    .clone();
                let col_slice: &[u8] = self
                    .retained_column_metadata
                    .as_ref()
                    .map(|(_, b)| b.as_ref())
                    .unwrap_or(&[]);
                FileReader::decode_column_metadata_from_parts(col_slice, cmo_bytes, &self.footer)
                    .map_err(named)?
            } else {
                let fetch_range = self.footer.column_meta_start..cmo_range.end;
                let fetch_len = fetch_range.end - fetch_range.start;
                let unbudgeted_cap = self
                    .budget
                    .is_none()
                    .then_some(self.max_unbudgeted_tail_bytes);
                let _lease =
                    check_and_acquire_budget(self.budget.as_deref(), fetch_len, unbudgeted_cap)
                        .await?;
                let fetched = read_range_parallel(
                    &self.store,
                    &self.path,
                    fetch_range,
                    self.chunk_bytes,
                    self.max_concurrency,
                )
                .await?;
                let col_len = usize::try_from(
                    self.footer.column_meta_offsets_start - self.footer.column_meta_start,
                )
                .map_err(|_| {
                    Error::corrupt_file(
                        self.path.clone(),
                        "Column metadata byte length exceeds usize::MAX",
                    )
                })?;
                let cmo_bytes = fetched.slice(col_len..);
                FileReader::decode_column_metadata_from_parts(
                    &fetched[..col_len],
                    cmo_bytes,
                    &self.footer,
                )
                .map_err(named)?
            }
        };

        let schema_start = self.gbo_table[0].position;
        let num_footer_bytes = self.file_size.saturating_sub(schema_start);
        let num_global_buffer_bytes = self
            .gbo_table
            .iter()
            .fold(0u64, |total, buf| total.saturating_add(buf.size));
        let num_data_bytes = self
            .footer
            .column_meta_start
            .saturating_sub(num_global_buffer_bytes);
        let num_column_metadata_bytes = self
            .footer
            .global_buff_offsets_start
            .saturating_sub(self.footer.column_meta_start);

        let raw = RawFileMetadata {
            file_schema: self.schema.clone(),
            column_metadatas,
            num_rows: self.num_rows,
            file_buffers: self.gbo_table.as_ref().clone(),
            num_data_bytes,
            num_column_metadata_bytes,
            num_global_buffer_bytes,
            num_footer_bytes,
            footer: self.footer,
            file_size_bytes: self.file_size,
            retained_global_buffers: BTreeMap::new(),
        };
        versions::finish_metadata(self.version, raw).map_err(named)
    }

    /// Build a lightweight [`FileMetadataIndex`] suitable for lazy per-column decoding via
    /// [`crate::reader::ProjectedFileReader::try_open_with_metadata_index`].
    ///
    /// Issues **zero** additional metadata GETs when the file has zero physical columns or when
    /// `retain_column_metadata` captured the CMO table during [`Self::open`]; any retained column
    /// metadata (full or partial suffix) is forwarded so projected columns covered by the initial
    /// tail probe decode lazily with zero extra metadata I/O. If the CMO table was not retained,
    /// fetches only `[column_meta_offsets_start..cmo_end)` gated by the reader's [`RawIoBudget`]
    /// (or `max_unbudgeted_tail_bytes` when unbudgeted).
    ///
    /// Any subsequent lazy column-metadata reads for columns outside the retained window are
    /// scheduled through the caller's `EncodingsIo`, not this reader's [`RawIoBudget`].
    /// `retained_global_buffers` is intentionally left empty so caching the returned index never
    /// pins large raw tail global buffers.
    pub async fn read_metadata_index(&self) -> Result<FileMetadataIndex> {
        let named = |e| with_file_context(&self.path, e);
        let (column_metadata_offsets, retained_column_metadata) = if self.footer.num_columns == 0 {
            (Arc::from(Vec::new()), None)
        } else {
            let cmo_range = checked_cmo_range(&self.footer, &self.path)?;
            let cmo_bytes = if let Some(cmo) = self.retained_cmo_table.as_ref() {
                cmo.clone()
            } else {
                let cmo_len = cmo_range.end - cmo_range.start;
                let unbudgeted_cap = self
                    .budget
                    .is_none()
                    .then_some(self.max_unbudgeted_tail_bytes);
                let _lease =
                    check_and_acquire_budget(self.budget.as_deref(), cmo_len, unbudgeted_cap)
                        .await?;
                read_range_parallel(
                    &self.store,
                    &self.path,
                    cmo_range,
                    self.chunk_bytes,
                    self.max_concurrency,
                )
                .await?
            };
            let offsets = FileReader::decode_cmo_table(cmo_bytes, &self.footer).map_err(named)?;
            (offsets, self.retained_column_metadata.clone())
        };

        let index = FileMetadataIndex {
            file_schema: self.schema.clone(),
            has_stored_schema: true,
            num_rows: self.num_rows,
            file_buffers: self.gbo_table.as_ref().clone(),
            column_metadata_offsets,
            num_columns: self.footer.num_columns,
            version: self.version,
            file_size_bytes: self.file_size,
            retained_global_buffers: BTreeMap::new(),
            retained_column_metadata,
        };
        versions::finish_metadata_index(index).map_err(named)
    }

    pub fn schema(&self) -> &Arc<Schema> {
        &self.schema
    }

    pub fn gbo_table(&self) -> &[BufferDescriptor] {
        &self.gbo_table
    }

    pub fn buffer_descriptor(&self, index: u32) -> Result<BufferDescriptor> {
        self.gbo_table.get(index as usize).copied().ok_or_else(|| {
            Error::invalid_input(format!(
                "Global buffer index {} out of bounds (file has {} global buffers)",
                index,
                self.gbo_table.len()
            ))
        })
    }

    /// Return a retained post-descriptor tail global buffer without I/O, if present.
    pub fn retained_global_buffer(&self, index: u32) -> Option<Bytes> {
        self.retained_tail_buffers.get(&index).cloned()
    }

    /// Read a complete global buffer (zero-copy clone if retained in tail; adaptive parallel read
    /// gated by the reader's [`RawIoBudget`] otherwise).
    pub async fn read_global_buffer(&self, index: u32) -> Result<Bytes> {
        let desc = self.buffer_descriptor(index)?;
        if let Some(bytes) = self.retained_tail_buffers.get(&index) {
            return Ok(bytes.clone());
        }
        let range = desc.checked_range(index as usize, self.file_size)?;
        let len = range.end.saturating_sub(range.start);
        if len == 0 {
            return Ok(Bytes::new());
        }
        let _lease = check_and_acquire_budget(self.budget.as_deref(), len, None).await?;
        read_range_parallel(
            &self.store,
            &self.path,
            range,
            self.chunk_bytes,
            self.max_concurrency,
        )
        .await
    }

    /// Validate a sub-range relative to global buffer `index` and resolve its absolute file range.
    pub fn resolve_sub_range(&self, index: u32, sub_range: Range<u64>) -> Result<Range<u64>> {
        let desc = self.buffer_descriptor(index)?;
        if sub_range.start > sub_range.end {
            return Err(Error::invalid_input(format!(
                "Invalid global buffer {} sub-range {:?}: start is after end",
                index, sub_range
            )));
        }
        if sub_range.end > desc.size {
            return Err(Error::invalid_input(format!(
                "Global buffer {} sub-range {:?} exceeds buffer size {}",
                index, sub_range, desc.size
            )));
        }
        let abs_start = desc.position.checked_add(sub_range.start).ok_or_else(|| {
            Error::invalid_input(format!(
                "Global buffer {} sub-range start overflows u64",
                index
            ))
        })?;
        let abs_end = desc.position.checked_add(sub_range.end).ok_or_else(|| {
            Error::invalid_input(format!(
                "Global buffer {} sub-range end overflows u64",
                index
            ))
        })?;
        if abs_end > self.file_size {
            return Err(Error::invalid_input(format!(
                "Global buffer {} resolved range {}..{} exceeds file size {}",
                index, abs_start, abs_end, self.file_size
            )));
        }
        Ok(abs_start..abs_end)
    }

    /// Read a bounds-checked zero-copy sub-range of global buffer `index`, acquiring a lease
    /// from the reader's [`RawIoBudget`] (if configured) before issuing I/O.
    pub async fn read_global_buffer_range(
        &self,
        index: u32,
        sub_range: Range<u64>,
    ) -> Result<Bytes> {
        let abs_range = self.resolve_sub_range(index, sub_range.clone())?;
        if let Some(bytes) = self.retained_tail_buffers.get(&index) {
            return Ok(bytes.slice(sub_range.start as usize..sub_range.end as usize));
        }
        let len = abs_range.end.saturating_sub(abs_range.start);
        if len == 0 {
            return Ok(Bytes::new());
        }
        let _lease = check_and_acquire_budget(self.budget.as_deref(), len, None).await?;
        let got = self.store.read_range(&self.path, abs_range.clone()).await?;
        verify_exact_len(&abs_range, &got)?;
        Ok(got)
    }

    /// Read multiple bounds-checked zero-copy sub-ranges of global buffer `index` in parallel,
    /// preserving input order. All ranges are validated (and checked against `RawIoBudget::max_single_io`)
    /// BEFORE any I/O is scheduled; each non-retained range acquires a budget lease before reading.
    pub async fn read_global_buffer_ranges(
        &self,
        index: u32,
        ranges: &[Range<u64>],
        max_concurrency: usize,
    ) -> Result<Vec<Bytes>> {
        let mut resolved = Vec::with_capacity(ranges.len());
        let max_single_io = self.budget.as_deref().map(|b| b.max_single_io() as u64);
        for r in ranges {
            let abs = self.resolve_sub_range(index, r.clone())?;
            if let Some(limit) = max_single_io {
                let len = abs.end.saturating_sub(abs.start);
                if len > limit {
                    return Err(Error::invalid_input(format!(
                        "Global buffer {} sub-range {:?} ({} bytes) exceeds RawIoBudget max_single_io ({})",
                        index, r, len, limit
                    )));
                }
            }
            resolved.push((r.clone(), abs));
        }
        if let Some(bytes) = self.retained_tail_buffers.get(&index) {
            return Ok(resolved
                .into_iter()
                .map(|(sub, _)| bytes.slice(sub.start as usize..sub.end as usize))
                .collect());
        }
        let c = max_concurrency.max(1);
        let store = self.store.clone();
        let path = self.path.clone();
        let budget = self.budget.clone();
        let mut indexed: Vec<(usize, Bytes)> = stream::iter(resolved.into_iter().enumerate())
            .map(|(idx, (_, abs))| {
                let store = store.clone();
                let path = path.clone();
                let budget = budget.clone();
                async move {
                    let len = abs.end.saturating_sub(abs.start);
                    if len == 0 {
                        return Ok::<_, Error>((idx, Bytes::new()));
                    }
                    let _lease = check_and_acquire_budget(budget.as_deref(), len, None).await?;
                    let got = store.read_range(&path, abs.clone()).await?;
                    verify_exact_len(&abs, &got)?;
                    Ok((idx, got))
                }
            })
            .buffer_unordered(c)
            .try_collect()
            .await?;
        indexed.sort_unstable_by_key(|(idx, _)| *idx);
        Ok(indexed.into_iter().map(|(_, b)| b).collect())
    }
}

fn checked_cmo_range(footer: &Footer, path: &Path) -> Result<Range<u64>> {
    let expected_cmo_bytes = u64::from(footer.num_columns)
        .checked_mul(16)
        .ok_or_else(|| {
            Error::corrupt_file(
                path.clone(),
                "Column metadata offset table byte length overflows u64",
            )
        })?;
    let cmo_end = footer
        .column_meta_offsets_start
        .checked_add(expected_cmo_bytes)
        .ok_or_else(|| {
            Error::corrupt_file(
                path.clone(),
                "Column metadata offset table end offset overflows u64",
            )
        })?;
    if cmo_end > footer.global_buff_offsets_start {
        return Err(Error::corrupt_file(
            path.clone(),
            format!(
                "Column metadata offset table {}..{} extends past global_buff_offsets_start ({})",
                footer.column_meta_offsets_start, cmo_end, footer.global_buff_offsets_start
            ),
        ));
    }
    Ok(footer.column_meta_offsets_start..cmo_end)
}

async fn check_and_acquire_budget(
    budget: Option<&dyn RawIoBudget>,
    bytes: u64,
    unbudgeted_cap: Option<u64>,
) -> Result<Option<Box<dyn Send + Sync>>> {
    let n = usize::try_from(bytes).map_err(|_| {
        Error::invalid_input(format!("Requested I/O size {bytes} exceeds usize::MAX"))
    })?;
    match budget {
        Some(budget) => {
            let max_single = budget.max_single_io();
            if n > max_single {
                return Err(Error::invalid_input(format!(
                    "Requested I/O size {n} exceeds RawIoBudget max_single_io ({max_single})"
                )));
            }
            Ok(Some(budget.acquire_io(n).await?))
        }
        None => {
            if let Some(cap) = unbudgeted_cap
                && bytes > cap
            {
                return Err(Error::invalid_input(format!(
                    "Requested unbudgeted metadata read size {bytes} exceeds cap ({cap})"
                )));
            }
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::{
        ArrayRef, Int64Array, LargeBinaryArray, RecordBatch, StringArray, UInt64Array,
    };
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use lance_core::cache::LanceCache;
    use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
    use lance_io::ReadBatchParams;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::traits::Writer;
    use lance_io::utils::CachedFileSize;

    use crate::reader::{FileReader, FileReaderOptions};
    use crate::versions::{self, v2_2, v2_3};
    use crate::writer::FileWriterOptions;

    pub(super) struct StrictSingleLeaseBudget {
        pub(super) max_bytes: usize,
        pub(super) active_leases: Arc<AtomicUsize>,
        pub(super) max_concurrent_leases: Arc<AtomicUsize>,
    }

    struct LeaseGuard {
        active_leases: Arc<AtomicUsize>,
    }

    impl Drop for LeaseGuard {
        fn drop(&mut self) {
            self.active_leases.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl RawIoBudget for StrictSingleLeaseBudget {
        async fn acquire_io(&self, bytes: usize) -> Result<Box<dyn Send + Sync>> {
            if bytes > self.max_bytes {
                return Err(Error::invalid_input(format!(
                    "Requested I/O {bytes} exceeds budget {}",
                    self.max_bytes
                )));
            }
            let cur = self.active_leases.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_concurrent_leases.fetch_max(cur, Ordering::SeqCst);
            Ok(Box::new(LeaseGuard {
                active_leases: self.active_leases.clone(),
            }))
        }

        fn max_single_io(&self) -> usize {
            self.max_bytes
        }
    }

    use lance_io::object_store::{ObjectStoreParams, ObjectStoreRegistry};
    use lance_io::storage::{
        BackendWrapper, CopyOptions, GetOptions, GetResult, GetResultPayload, ListResult,
        MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
        Result as StorageResult, StorageBackend,
    };

    #[derive(Debug)]
    struct CountingStore {
        inner: Arc<dyn StorageBackend>,
        get_ranges: Arc<AtomicUsize>,
        heads: Arc<AtomicUsize>,
        truncate_next_range: Arc<AtomicUsize>,
        recorded_ranges: Arc<Mutex<Vec<Range<u64>>>>,
    }

    impl std::fmt::Display for CountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "CountingStore({})", self.inner)
        }
    }

    #[async_trait]
    impl StorageBackend for CountingStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> StorageResult<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
            if options.head {
                self.heads.fetch_add(1, Ordering::SeqCst);
            } else {
                self.get_ranges.fetch_add(1, Ordering::SeqCst);
                if let Some(r) = &options.range {
                    self.recorded_ranges.lock().unwrap().push(r.clone());
                }
            }
            let mut res = self.inner.get_opts(location, options).await?;
            if self
                .truncate_next_range
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                    if v > 0 { Some(v - 1) } else { None }
                })
                .is_ok()
            {
                let orig_meta = res.meta.clone();
                let orig_attrs = res.attributes.clone();
                let b = res.bytes().await?;
                let short = b.slice(0..b.len().saturating_sub(1));
                let short_len = short.len() as u64;
                let meta = ObjectMeta {
                    size: short_len,
                    ..orig_meta
                };
                res = GetResult {
                    payload: GetResultPayload::Stream(Box::pin(futures::stream::once(
                        async move { Ok(short) },
                    ))),
                    meta,
                    range: 0..short_len,
                    attributes: orig_attrs,
                    extensions: Default::default(),
                };
            }
            Ok(res)
        }
        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[Range<u64>],
        ) -> StorageResult<Vec<Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }
        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, StorageResult<Path>>,
        ) -> futures::stream::BoxStream<'static, StorageResult<Path>> {
            self.inner.delete_stream(locations)
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list(prefix)
        }
        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }
        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> StorageResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, options).await
        }
        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> StorageResult<()> {
            self.inner.copy_opts(from, to, options).await
        }
        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            options: RenameOptions,
        ) -> StorageResult<()> {
            self.inner.rename_opts(from, to, options).await
        }
    }

    #[derive(Debug)]
    struct CountingWrapper {
        get_ranges: Arc<AtomicUsize>,
        heads: Arc<AtomicUsize>,
        truncate_next_range: Arc<AtomicUsize>,
        recorded_ranges: Arc<Mutex<Vec<Range<u64>>>>,
    }

    impl BackendWrapper for CountingWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            Arc::new(CountingStore {
                inner: original,
                get_ranges: self.get_ranges.clone(),
                heads: self.heads.clone(),
                truncate_next_range: self.truncate_next_range.clone(),
                recorded_ranges: self.recorded_ranges.clone(),
            })
        }
    }

    pub(super) struct CountingStoreHandles {
        pub(super) store: Arc<ObjectStore>,
        pub(super) get_ranges: Arc<AtomicUsize>,
        pub(super) heads: Arc<AtomicUsize>,
        #[allow(dead_code)]
        pub(super) truncate_next_range: Arc<AtomicUsize>,
        pub(super) recorded_ranges: Arc<Mutex<Vec<Range<u64>>>>,
    }

    pub(super) async fn counting_memory_store() -> CountingStoreHandles {
        let get_ranges = Arc::new(AtomicUsize::new(0));
        let heads = Arc::new(AtomicUsize::new(0));
        let truncate_next_range = Arc::new(AtomicUsize::new(0));
        let recorded_ranges = Arc::new(Mutex::new(Vec::new()));
        let params = ObjectStoreParams {
            backend_wrappers: vec![Arc::new(CountingWrapper {
                get_ranges: get_ranges.clone(),
                heads: heads.clone(),
                truncate_next_range: truncate_next_range.clone(),
                recorded_ranges: recorded_ranges.clone(),
            })],
            ..Default::default()
        };
        let registry = Arc::new(ObjectStoreRegistry::default());
        let (store, _) =
            ObjectStore::from_uri_and_params(registry, "memory://raw_section_test", &params)
                .await
                .unwrap();
        CountingStoreHandles {
            store,
            get_ranges,
            heads,
            truncate_next_range,
            recorded_ranges,
        }
    }

    #[tokio::test]
    async fn test_zero_column_streamed_slab_and_tail_root_v2_2_compat() {
        let handles = counting_memory_store().await;
        let (store, get_ranges, heads, truncate) = (
            handles.store,
            handles.get_ranges,
            handles.heads,
            handles.truncate_next_range,
        );
        let path = Path::from("idx_zero_col.lance");
        let obj_writer = store.create(&path).await.unwrap();

        let mut writer =
            v2_2::Writer::try_new(obj_writer, Schema::default(), FileWriterOptions::default())
                .unwrap();
        writer.add_schema_metadata("lance:section_kind", "test_raw_section");

        // Stream a 256 KiB slab in non-64B-aligned chunks.
        let slab_start = writer.begin_global_buffer_stream().await.unwrap();
        assert_eq!(slab_start % 64, 0);
        let mut expected_slab = Vec::new();
        for chunk_id in 0u32..37 {
            let chunk: Vec<u8> = (0..(7001 + (chunk_id as usize % 13)))
                .map(|i| ((i as u32).wrapping_mul(31).wrapping_add(chunk_id) & 0xff) as u8)
                .collect();
            writer.write_global_buffer_chunk(&chunk).await.unwrap();
            expected_slab.extend_from_slice(&chunk);
        }
        // Mutating calls while stream is open MUST fail.
        assert!(
            writer
                .add_tail_global_buffer(Bytes::from_static(b"bad"))
                .is_err()
        );
        let slab_gbo = writer.finish_global_buffer_stream().await.unwrap();
        assert_eq!(slab_gbo, 1);

        // Queue tail root GBO (64B-aligned between GBO[0] and column_meta_start).
        let root_payload = Bytes::from(vec![0xA5u8; 4096 + 17]);
        let root_crc = crc32c_bytes(&root_payload);
        writer.add_schema_metadata("lance:root_crc32c", root_crc.to_string());
        let root_gbo = writer.add_tail_global_buffer(root_payload.clone()).unwrap();
        assert_eq!(root_gbo, 2);

        let write_res = writer.finish_with_metadata_size().await.unwrap();
        let file_size = write_res.summary().size_bytes;
        let meta_hint = write_res.metadata_size_bytes().get();

        // 1. Open with RawSectionReader (0 HEAD, 1 RTT, zero-copy tail retention).
        get_ranges.store(0, Ordering::SeqCst);
        heads.store(0, Ordering::SeqCst);
        let raw = RawSectionReader::open(
            store.clone(),
            path.clone(),
            RawSectionOpenOptions {
                known_file_size: Some(file_size),
                metadata_size_hint: Some(meta_hint),
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            heads.load(Ordering::SeqCst),
            0,
            "expected 0 HEADs with known_file_size"
        );
        assert_eq!(
            get_ranges.load(Ordering::SeqCst),
            1,
            "expected 1-GET open with exact hint"
        );
        assert_eq!(
            raw.schema()
                .metadata
                .get("lance:section_kind")
                .map(String::as_str),
            Some("test_raw_section")
        );
        // Tail root GBO[2] must be auto-retained; pre-descriptor slab GBO[1] must NOT be retained.
        assert!(raw.retained_global_buffer(slab_gbo).is_none());
        let got_root = raw.retained_global_buffer(root_gbo).unwrap();
        assert_eq!(got_root, root_payload);
        assert_eq!(crc32c_bytes(&got_root), root_crc);

        // Sub-range reads on streamed slab GBO[1].
        let ranges = vec![
            0..128,
            4096..8192,
            (expected_slab.len() as u64 - 99)..(expected_slab.len() as u64),
        ];
        let slices = raw
            .read_global_buffer_ranges(slab_gbo, &ranges, 4)
            .await
            .unwrap();
        for (r, s) in ranges.iter().zip(slices.iter()) {
            assert_eq!(s.as_ref(), &expected_slab[r.start as usize..r.end as usize]);
        }

        // Short-read injection MUST fail closed!
        truncate.store(1, Ordering::SeqCst);
        assert!(
            raw.read_global_buffer_range(slab_gbo, 0..128)
                .await
                .is_err()
        );

        // Out-of-bounds and reversed sub-ranges fail before any I/O.
        get_ranges.store(0, Ordering::SeqCst);
        #[allow(clippy::reversed_empty_ranges)]
        let reversed_range = 100..50;
        assert!(
            raw.read_global_buffer_range(slab_gbo, reversed_range)
                .await
                .is_err()
        );
        assert!(
            raw.read_global_buffer_range(slab_gbo, 0..(expected_slab.len() as u64 + 1))
                .await
                .is_err()
        );
        assert_eq!(get_ranges.load(Ordering::SeqCst), 0);

        // 2. Verify 100% compatibility with stock FileReader::try_open & FileReader::read_all_metadata!
        let sched = ScanScheduler::new(store.clone(), SchedulerConfig::default_for_testing());
        let file_sched = sched
            .open_file(&path, &CachedFileSize::new(file_size))
            .await
            .unwrap();
        let meta = FileReader::read_all_metadata(&file_sched).await.unwrap();
        assert_eq!(meta.file_buffers.len(), 3);
        for desc in &meta.file_buffers {
            assert_eq!(desc.position % 64, 0, "all GBOs must be 64B-aligned");
        }
        let stock_reader = FileReader::try_open(
            file_sched,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(
            stock_reader.read_global_buffer(root_gbo).await.unwrap(),
            root_payload
        );
    }

    /// Track 3 Proof: ONE single valid `lance-file` v2.2 AND v2.3 file holding BOTH raw index slabs
    /// (streamed GBO[1] + tail root GBO[2]) AND standard Arrow columnar covering columns, verified
    /// across every single cell of both columns.
    #[tokio::test]
    async fn test_mixed_raw_gbo_and_arrow_covering_columns_single_file() {
        let store = Arc::new(ObjectStore::memory());
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::UInt64, false),
            ArrowField::new("title", DataType::Utf8, false),
        ]));
        let expected_ids = vec![10u64, 20, 30, 40];
        let expected_titles = vec!["alpha", "beta", "gamma", "delta"];
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(UInt64Array::from(expected_ids.clone())),
                Arc::new(StringArray::from(expected_titles.clone())),
            ],
        )
        .unwrap();
        let posting_slab = vec![0x5Au8; 16_384];
        let fst_root = Bytes::from_static(b"FST_ROOT_DIRECTORY_V1");

        for use_v2_3 in [false, true] {
            let path = Path::from(if use_v2_3 {
                "mixed_fts_covering_v2_3.lance"
            } else {
                "mixed_fts_covering_v2_2.lance"
            });
            let obj_writer = store.create(&path).await.unwrap();
            let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

            let (slab_gbo, root_gbo, file_size, meta_hint) = if use_v2_3 {
                let mut writer =
                    v2_3::Writer::try_new(obj_writer, lance_schema, FileWriterOptions::default())
                        .unwrap();
                writer.begin_global_buffer_stream().await.unwrap();
                writer
                    .write_global_buffer_chunk(&posting_slab)
                    .await
                    .unwrap();
                let slab_gbo = writer.finish_global_buffer_stream().await.unwrap();
                writer.write_batch(&batch).await.unwrap();
                let root_gbo = writer.add_tail_global_buffer(fst_root.clone()).unwrap();
                let write_res = writer.finish_with_metadata_size().await.unwrap();
                (
                    slab_gbo,
                    root_gbo,
                    write_res.summary().size_bytes,
                    write_res.metadata_size_bytes().get(),
                )
            } else {
                let mut writer =
                    v2_2::Writer::try_new(obj_writer, lance_schema, FileWriterOptions::default())
                        .unwrap();
                writer.begin_global_buffer_stream().await.unwrap();
                writer
                    .write_global_buffer_chunk(&posting_slab)
                    .await
                    .unwrap();
                let slab_gbo = writer.finish_global_buffer_stream().await.unwrap();
                writer.write_batch(&batch).await.unwrap();
                let root_gbo = writer.add_tail_global_buffer(fst_root.clone()).unwrap();
                let write_res = writer.finish_with_metadata_size().await.unwrap();
                (
                    slab_gbo,
                    root_gbo,
                    write_res.summary().size_bytes,
                    write_res.metadata_size_bytes().get(),
                )
            };
            assert_eq!(slab_gbo, 1);
            assert_eq!(root_gbo, 2);

            // A. RawSectionReader opens in 1 GET (skipping CMO/ColumnMetadata) and reads raw GBOs zero-copy.
            let raw = RawSectionReader::open(
                store.clone(),
                path.clone(),
                RawSectionOpenOptions {
                    known_file_size: Some(file_size),
                    metadata_size_hint: Some(meta_hint),
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_eq!(raw.num_rows(), 4);
            assert_eq!(raw.retained_global_buffer(root_gbo).unwrap(), fst_root);
            assert_eq!(
                raw.read_global_buffer_range(slab_gbo, 1024..2048)
                    .await
                    .unwrap()
                    .as_ref(),
                &posting_slab[1024..2048]
            );

            // B. Stock FileReader opens the EXACT SAME file and reads EVERY Arrow covering cell!
            let sched = ScanScheduler::new(store.clone(), SchedulerConfig::default_for_testing());
            let file_sched = sched
                .open_file(&path, &CachedFileSize::new(file_size))
                .await
                .unwrap();
            let stock = FileReader::try_open(
                file_sched,
                None,
                Arc::<DecoderPlugins>::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            let batches: Vec<RecordBatch> = stock
                .read_stream(
                    ReadBatchParams::RangeFull,
                    16,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            assert_eq!(batches.len(), 1);
            assert_eq!(batches[0].num_rows(), expected_ids.len());
            let ids = batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            let titles = batches[0]
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..expected_ids.len() {
                assert_eq!(ids.value(i), expected_ids[i]);
                assert_eq!(titles.value(i), expected_titles[i]);
            }
        }
    }

    #[tokio::test]
    async fn test_active_gbo_stream_rejects_writes_without_mutating_state() {
        let store = Arc::new(ObjectStore::memory());
        let path = Path::from("active_stream_guard.lance");
        let obj_writer = store.create(&path).await.unwrap();

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::UInt64, false),
            ArrowField::new("title", DataType::Utf8, false),
        ]));
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(UInt64Array::from(vec![100, 200, 300])),
                Arc::new(StringArray::from(vec!["one", "two", "three"])),
            ],
        )
        .unwrap();

        let mut writer =
            v2_2::Writer::try_new(obj_writer, lance_schema, FileWriterOptions::default()).unwrap();
        writer.begin_global_buffer_stream().await.unwrap();
        let slab = vec![0xABu8; 4096];
        writer.write_global_buffer_chunk(&slab).await.unwrap();

        // While GBO stream is active, write_batch, write_batch_deferred, write_column, and finish
        // MUST fail immediately WITHOUT mutating encoders or rows_written!
        assert!(writer.write_batch(&batch).await.is_err());
        assert!(writer.write_batch_deferred(&batch, 1).await.is_err());
        assert!(
            writer
                .write_column(0, Arc::new(UInt64Array::from(vec![999u64])))
                .await
                .is_err()
        );
        assert!(writer.finish_with_metadata_size().await.is_err());

        // Now close the stream and retry the previously rejected batch cleanly.
        let slab_gbo = writer.finish_global_buffer_stream().await.unwrap();
        assert_eq!(slab_gbo, 1);
        writer.write_batch(&batch).await.unwrap();
        let write_res = writer.finish_with_metadata_size().await.unwrap();
        let file_size = write_res.summary().size_bytes;

        // Verify exact row count (NO duplicate rows!) and exact slab + Arrow column contents.
        let raw = RawSectionReader::open(
            store.clone(),
            path.clone(),
            RawSectionOpenOptions {
                known_file_size: Some(file_size),
                metadata_size_hint: Some(write_res.metadata_size_bytes().get()),
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(raw.num_rows(), 3);
        assert_eq!(
            raw.read_global_buffer(slab_gbo).await.unwrap().as_ref(),
            &slab
        );

        let sched = ScanScheduler::new(store.clone(), SchedulerConfig::default_for_testing());
        let file_sched = sched
            .open_file(&path, &CachedFileSize::new(file_size))
            .await
            .unwrap();
        let stock = FileReader::try_open(
            file_sched,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let batches: Vec<RecordBatch> = stock
            .read_stream(
                ReadBatchParams::RangeFull,
                16,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 3);
        let ids = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let titles = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(ids.values(), &[100u64, 200, 300]);
        assert_eq!(
            (0..3).map(|i| titles.value(i)).collect::<Vec<_>>(),
            vec!["one", "two", "three"]
        );
    }

    #[tokio::test]
    async fn test_advisory_hint_guards_and_single_lease_fallback() {
        let handles = counting_memory_store().await;
        let (store, get_ranges) = (handles.store, handles.get_ranges);
        let path = Path::from("hint_faults.lance");
        let obj_writer = store.create(&path).await.unwrap();

        let mut writer =
            v2_2::Writer::try_new(obj_writer, Schema::default(), FileWriterOptions::default())
                .unwrap();
        writer.begin_global_buffer_stream().await.unwrap();
        let slab_bytes = vec![7u8; 256 * 1024];
        writer.write_global_buffer_chunk(&slab_bytes).await.unwrap();
        let slab_gbo = writer.finish_global_buffer_stream().await.unwrap();
        // Tail root > 64 KiB (128 KiB) so 64 KiB probe forces selective fallback.
        let root_payload = Bytes::from(vec![0x3Cu8; 128 * 1024]);
        let root_gbo = writer.add_tail_global_buffer(root_payload.clone()).unwrap();
        let write_res = writer.finish_with_metadata_size().await.unwrap();
        let file_size = write_res.summary().size_bytes;

        // Budget allows up to 200 KiB (< file_size ~384 KiB and < 256 KiB slab!), verifying
        // oversized hints don't clamp to file_size AND subsequent reads cannot bypass the budget!
        let budget = Arc::new(StrictSingleLeaseBudget {
            max_bytes: 200 * 1024,
            active_leases: Arc::new(AtomicUsize::new(0)),
            max_concurrent_leases: Arc::new(AtomicUsize::new(0)),
        });
        let budget_dyn: Arc<dyn RawIoBudget> = budget.clone();

        for bad_hint in [
            Some(0),
            Some(12),
            Some(40), // Covers footer ONLY, misses GBO table -> selective GBO table + GBO[0] fallback!
            Some(80), // Covers footer + GBO table, misses GBO[0] -> selective GBO[0] fallback!
            Some(file_size + 9999),
            Some(10 * 1024 * 1024 * 1024),
            None,
        ] {
            let raw = RawSectionReader::open(
                store.clone(),
                path.clone(),
                RawSectionOpenOptions {
                    known_file_size: Some(file_size),
                    metadata_size_hint: bad_hint,
                    ..Default::default()
                },
                Some(budget_dyn.clone()),
            )
            .await
            .unwrap();
            // Short hints did not cover GBO[0], so the 128 KiB tail GBO is NOT pre-retained,
            // yet MUST read back cleanly on demand under the single-lease budget.
            assert!(raw.retained_global_buffer(root_gbo).is_none());
            assert!(raw.retained_global_buffer(slab_gbo).is_none());
            assert_eq!(
                raw.read_global_buffer(root_gbo).await.unwrap(),
                root_payload
            );
            assert_eq!(budget.active_leases.load(Ordering::SeqCst), 0);
            assert_eq!(
                budget.max_concurrent_leases.load(Ordering::SeqCst),
                1,
                "Single-Lease invariant violated for hint {bad_hint:?}"
            );
        }

        // Verify RawIoBudget is enforced on subsequent read_global_buffer / read_global_buffer_range(s).
        let raw = RawSectionReader::open(
            store.clone(),
            path.clone(),
            RawSectionOpenOptions {
                known_file_size: Some(file_size),
                metadata_size_hint: Some(write_res.metadata_size_bytes().get()),
                ..Default::default()
            },
            Some(budget_dyn),
        )
        .await
        .unwrap();
        assert_eq!(raw.retained_global_buffer(root_gbo).unwrap(), root_payload);
        get_ranges.store(0, Ordering::SeqCst);
        // Whole 256 KiB slab exceeds 200 KiB budget -> MUST reject with 0 I/O!
        assert!(raw.read_global_buffer(slab_gbo).await.is_err());
        assert!(
            raw.read_global_buffer_range(slab_gbo, 0..(210 * 1024))
                .await
                .is_err()
        );
        assert!(
            raw.read_global_buffer_ranges(slab_gbo, &[0..1024, 0..(210 * 1024)], 4)
                .await
                .is_err()
        );
        assert_eq!(
            get_ranges.load(Ordering::SeqCst),
            0,
            "oversized budget reads must fail before any I/O"
        );
        // Valid sub-ranges within budget succeed and release all leases cleanly.
        let slices = raw
            .read_global_buffer_ranges(slab_gbo, &[0..4096, 4096..8192], 2)
            .await
            .unwrap();
        assert_eq!(slices[0].as_ref(), &slab_bytes[0..4096]);
        assert_eq!(slices[1].as_ref(), &slab_bytes[4096..8192]);
        assert_eq!(budget.active_leases.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_crc32c_standard_vector_and_lengths() {
        // RFC 3720 / Castagnoli standard check value for ASCII "123456789".
        assert_eq!(crc32c_sw(b"123456789"), 0xe306_9283);
        assert_eq!(crc32c_bytes(b"123456789"), 0xe306_9283);
        assert_eq!(crc32c_sw(b""), 0x0000_0000);
        assert_eq!(crc32c_bytes(b""), 0x0000_0000);
        let data: Vec<u8> = (0u8..=129)
            .map(|i| i.wrapping_mul(37).wrapping_add(11))
            .collect();
        for len in 1..=data.len() {
            assert_eq!(
                crc32c_bytes(&data[..len]),
                crc32c_sw(&data[..len]),
                "CRC32C mismatch at length {len}"
            );
        }
    }

    #[tokio::test]
    async fn test_public_file_writer_versions_and_stream_transitions() {
        let store = Arc::new(ObjectStore::memory());

        // v2.0 must return NotSupported for all four new APIs.
        let v2_0_path = Path::from("public_v2_0_unsupported.lance");
        let mut v2_0_writer = versions::create_writer(
            ConcreteFileVersion::V2_0,
            store.create(&v2_0_path).await.unwrap(),
            Schema::default(),
            FileWriterOptions::default(),
        )
        .unwrap();
        assert!(
            v2_0_writer
                .add_tail_global_buffer(Bytes::from_static(b"x"))
                .is_err()
        );
        assert!(v2_0_writer.begin_global_buffer_stream().await.is_err());
        assert!(v2_0_writer.write_global_buffer_chunk(b"x").await.is_err());
        assert!(v2_0_writer.finish_global_buffer_stream().await.is_err());
        v2_0_writer.abort().await;

        // Public FileWriter round-trip + stream state transitions on v2.1, v2.2, v2.3.
        for version in [
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3,
        ] {
            let path = Path::from(format!("public_stream_{version:?}.lance"));
            let mut writer = versions::create_writer(
                version,
                store.create(&path).await.unwrap(),
                Schema::default(),
                FileWriterOptions::default(),
            )
            .unwrap();

            let offset = writer.begin_global_buffer_stream().await.unwrap();
            assert_eq!(offset % 64, 0);
            // File finish() MUST fail while a stream is open, leaving stream usable.
            assert!(writer.finish().await.is_err());
            assert!(
                writer
                    .add_tail_global_buffer(Bytes::from_static(b"nope"))
                    .is_err()
            );

            let chunk1 = vec![0x11u8; 3000];
            let chunk2 = vec![0x22u8; 1100];
            writer.write_global_buffer_chunk(&chunk1).await.unwrap();
            writer.write_global_buffer_chunk(&chunk2).await.unwrap();
            let slab_id = writer.finish_global_buffer_stream().await.unwrap();
            assert_eq!(slab_id, 1);

            let dir_payload = Bytes::from_static(b"tail_dir_v2x");
            let dir_id = writer.add_tail_global_buffer(dir_payload.clone()).unwrap();
            assert_eq!(dir_id, 2);

            let res = writer.finish_with_metadata_size().await.unwrap();
            let raw = RawSectionReader::open(
                store.clone(),
                path,
                RawSectionOpenOptions {
                    known_file_size: Some(res.summary().size_bytes),
                    metadata_size_hint: Some(res.metadata_size_bytes().get()),
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_eq!(raw.version(), version);
            assert_eq!(raw.retained_global_buffer(dir_id).unwrap(), dir_payload);
            let mut expected = chunk1;
            expected.extend_from_slice(&chunk2);
            assert_eq!(
                raw.read_global_buffer(slab_id).await.unwrap().as_ref(),
                &expected
            );
        }
    }

    #[tokio::test]
    async fn test_public_file_writer_unusable_rejects_tail_and_stream() {
        let store = Arc::new(ObjectStore::memory());
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("blob", DataType::LargeBinary, true).with_metadata(HashMap::from([(
                lance_arrow::BLOB_META_KEY.to_string(),
                "true".to_string(),
            )])),
        ]));
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(LargeBinaryArray::from_iter_values([
                    b"abc".as_slice(),
                    b"defg".as_slice(),
                ])) as ArrayRef,
            ],
        )
        .unwrap();

        // 1. Out-of-line deferred batch failure sets `encoding.is_unusable()` while sink is
        // unpoisoned (v2.1 and v2.2 support Blob v1).
        for version in [ConcreteFileVersion::V2_1, ConcreteFileVersion::V2_2] {
            let path = Path::from(format!("unusable_{version:?}.lance"));
            let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();
            let mut writer = versions::create_writer(
                version,
                store.create(&path).await.unwrap(),
                lance_schema,
                FileWriterOptions::default(),
            )
            .unwrap();
            writer.write_batch_deferred(&batch, 4).await.unwrap();
            let err = writer.write_batch_deferred(&batch, 4).await.unwrap_err();
            assert!(
                err.to_string().contains("out-of-line buffers"),
                "unexpected error for {version:?}: {err}"
            );
            assert!(
                writer
                    .add_tail_global_buffer(Bytes::from_static(b"tail"))
                    .is_err()
            );
            assert!(writer.begin_global_buffer_stream().await.is_err());
            assert!(writer.finish().await.is_err());
            writer.abort().await;
        }

        // 2. Across all three versions (v2.1, v2.2, v2.3), a failed pending write sets
        // `writer.failed = true` and must reject all four new global-buffer methods.
        let simple_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int64,
            false,
        )]));
        let simple_batch = RecordBatch::try_new(
            simple_schema.clone(),
            vec![Arc::new(Int64Array::from((0..4096i64).collect::<Vec<_>>())) as ArrayRef],
        )
        .unwrap();
        for version in [
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3,
        ] {
            let lance_schema = Schema::try_from(simple_schema.as_ref()).unwrap();
            let failing = Box::new(FailingWriter {
                fail_after_writes: 0,
                writes: 0,
                pos: 0,
            });
            let mut writer = versions::create_writer(
                version,
                failing,
                lance_schema,
                FileWriterOptions {
                    data_cache_bytes: Some(1),
                    ..Default::default()
                },
            )
            .unwrap();
            writer.write_batch_deferred(&simple_batch, 4).await.unwrap();
            assert!(writer.write_pending().await.is_err());
            assert!(
                writer
                    .add_tail_global_buffer(Bytes::from_static(b"tail"))
                    .is_err()
            );
            assert!(writer.begin_global_buffer_stream().await.is_err());
            assert!(writer.write_global_buffer_chunk(b"x").await.is_err());
            assert!(writer.finish_global_buffer_stream().await.is_err());
            assert!(writer.finish().await.is_err());
            writer.abort().await;
        }
    }

    struct FailingWriter {
        fail_after_writes: usize,
        writes: usize,
        pos: usize,
    }

    impl tokio::io::AsyncWrite for FailingWriter {
        fn poll_write(
            mut self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            buf: &[u8],
        ) -> std::task::Poll<std::io::Result<usize>> {
            self.writes += 1;
            if self.writes > self.fail_after_writes {
                return std::task::Poll::Ready(Err(std::io::Error::other(
                    "injected stream write failure",
                )));
            }
            self.pos += buf.len();
            std::task::Poll::Ready(Ok(buf.len()))
        }

        fn poll_flush(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }

        fn poll_shutdown(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }
    }

    #[async_trait]
    impl Writer for FailingWriter {
        async fn tell(&mut self) -> Result<usize> {
            Ok(self.pos)
        }

        async fn shutdown(&mut self) -> Result<lance_io::object_writer::WriteResult> {
            Ok(lance_io::object_writer::WriteResult {
                size: self.pos,
                e_tag: None,
            })
        }
    }

    #[tokio::test]
    async fn test_stream_write_failure_and_abandoned_stream_reject_finish() {
        // 1. Stream chunk write failure poisons the writer so subsequent operations and finish fail.
        let failing_writer = Box::new(FailingWriter {
            fail_after_writes: 0,
            writes: 0,
            pos: 0,
        });
        let mut writer = versions::create_writer(
            ConcreteFileVersion::V2_2,
            failing_writer,
            Schema::default(),
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.begin_global_buffer_stream().await.unwrap();
        assert!(writer.write_global_buffer_chunk(b"boom").await.is_err());
        assert!(writer.finish_global_buffer_stream().await.is_err());
        assert!(
            writer
                .add_tail_global_buffer(Bytes::from_static(b"x"))
                .is_err()
        );
        assert!(writer.finish().await.is_err());

        // 2. Leaving a stream open (abandoned) rejects finish().
        let store = Arc::new(ObjectStore::memory());
        let path = Path::from("abandoned_stream.lance");
        let mut writer = versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&path).await.unwrap(),
            Schema::default(),
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.begin_global_buffer_stream().await.unwrap();
        writer.write_global_buffer_chunk(b"partial").await.unwrap();
        assert!(writer.finish().await.is_err());
        writer.abort().await;
    }

    #[tokio::test]
    async fn test_unknown_size_and_empty_or_truncated_files() {
        let handles = counting_memory_store().await;
        let (store, heads) = (handles.store, handles.heads);

        // Valid v2.2 file opened with known_file_size: None uses exactly 1 HEAD.
        let path = Path::from("unknown_size_v2_2.lance");
        let mut writer = versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&path).await.unwrap(),
            Schema::default(),
            FileWriterOptions::default(),
        )
        .unwrap();
        let payload = Bytes::from_static(b"hello_unknown_size");
        let gbo = writer.add_tail_global_buffer(payload.clone()).unwrap();
        writer.finish().await.unwrap();

        heads.store(0, Ordering::SeqCst);
        let raw =
            RawSectionReader::open(store.clone(), path, RawSectionOpenOptions::default(), None)
                .await
                .unwrap();
        assert_eq!(heads.load(Ordering::SeqCst), 1);
        assert_eq!(raw.retained_global_buffer(gbo).unwrap(), payload);

        // Empty (0 B) and truncated (20 B) files must fail cleanly.
        for (name, bytes) in [
            ("empty.lance", Bytes::new()),
            ("truncated.lance", Bytes::from(vec![0u8; 20])),
        ] {
            let p = Path::from(name);
            store.put(&p, &bytes).await.unwrap();
            assert!(
                RawSectionReader::open(
                    store.clone(),
                    p.clone(),
                    RawSectionOpenOptions::default(),
                    None
                )
                .await
                .is_err()
            );
            assert!(
                RawSectionReader::open(
                    store.clone(),
                    p,
                    RawSectionOpenOptions {
                        known_file_size: Some(bytes.len() as u64),
                        ..Default::default()
                    },
                    None,
                )
                .await
                .is_err()
            );
        }
    }

    #[tokio::test]
    async fn test_short_hint_fallback_never_reads_column_metadata() {
        let handles = counting_memory_store().await;
        let (store, recorded_ranges) = (handles.store, handles.recorded_ranges);
        let path = Path::from("large_col_meta_fallback.lance");

        // Build a file with many columns so `[column_meta_start..column_meta_offsets_start)` is large.
        let num_cols = 256;
        let fields: Vec<ArrowField> = (0..num_cols)
            .map(|i| ArrowField::new(format!("c_{i}"), DataType::UInt64, false))
            .collect();
        let arrow_schema = Arc::new(ArrowSchema::new(fields));
        let cols: Vec<ArrayRef> = (0..num_cols)
            .map(|i| Arc::new(UInt64Array::from(vec![i as u64, (i + 1) as u64])) as ArrayRef)
            .collect();
        let batch = RecordBatch::try_new(arrow_schema.clone(), cols).unwrap();
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        let mut writer = versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&path).await.unwrap(),
            lance_schema,
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.begin_global_buffer_stream().await.unwrap();
        let slab = vec![0x77u8; 4096];
        writer.write_global_buffer_chunk(&slab).await.unwrap();
        let slab_gbo = writer.finish_global_buffer_stream().await.unwrap();
        writer.write_batch(&batch).await.unwrap();
        let tail_payload = Bytes::from_static(b"small_tail_gbo");
        let tail_gbo = writer.add_tail_global_buffer(tail_payload.clone()).unwrap();
        let res = writer.finish_with_metadata_size().await.unwrap();
        let file_size = res.summary().size_bytes;

        // Decode footer directly to get exact `[column_meta_start..column_meta_offsets_start)`.
        let footer_bytes = store
            .read_range(&path, (file_size - FOOTER_LEN as u64)..file_size)
            .await
            .unwrap();
        let footer = FileReader::decode_footer(&footer_bytes).unwrap();
        assert!(
            footer.column_meta_offsets_start > footer.column_meta_start,
            "test fixture must have non-empty column metadata"
        );

        // Open with a footer-only (40 B) hint so even the initial probe never overlaps column metadata.
        recorded_ranges.lock().unwrap().clear();
        let raw = RawSectionReader::open(
            store.clone(),
            path,
            RawSectionOpenOptions {
                known_file_size: Some(file_size),
                metadata_size_hint: Some(FOOTER_LEN as u64),
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let ranges = recorded_ranges.lock().unwrap().clone();
        assert!(
            !ranges.is_empty(),
            "expected footer/gbo/schema range requests during open"
        );
        for r in &ranges {
            let overlaps_col_meta =
                r.start < footer.column_meta_offsets_start && r.end > footer.column_meta_start;
            assert!(
                !overlaps_col_meta,
                "fallback open range {:?} overlapped column metadata {:?}..{:?}",
                r, footer.column_meta_start, footer.column_meta_offsets_start
            );
        }
        assert_eq!(raw.num_rows(), 2);
        assert!(raw.retained_global_buffer(tail_gbo).is_none());
        assert_eq!(
            raw.read_global_buffer(tail_gbo).await.unwrap(),
            tail_payload
        );
        assert_eq!(
            raw.read_global_buffer(slab_gbo).await.unwrap().as_ref(),
            &slab
        );
    }

    #[tokio::test]
    async fn test_corrupt_footer_gbo_descriptor_and_unbudgeted_cap_boundaries() {
        let handles = counting_memory_store().await;
        let (store, get_ranges, recorded_ranges) =
            (handles.store, handles.get_ranges, handles.recorded_ranges);

        // 1. Unbudgeted cap boundary: 39 fails with 0 range GETs; 40 succeeds end-to-end on a
        // minimal 0-column v2.2 file where both GBO table (16 B) and FileDescriptor (<= 40 B) fit.
        let tiny_path = Path::from("tiny_cap_boundary.lance");
        let mut tiny_writer = versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&tiny_path).await.unwrap(),
            Schema::default(),
            FileWriterOptions::default(),
        )
        .unwrap();
        let tiny_res = tiny_writer.finish_with_metadata_size().await.unwrap();
        let tiny_size = tiny_res.summary().size_bytes;

        get_ranges.store(0, Ordering::SeqCst);
        let err_39 = RawSectionReader::open(
            store.clone(),
            tiny_path.clone(),
            RawSectionOpenOptions {
                known_file_size: Some(tiny_size),
                max_unbudgeted_tail_bytes: (FOOTER_LEN - 1) as u64,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap_err();
        assert!(
            err_39.to_string().contains("smaller than"),
            "unexpected error for cap=39: {err_39}"
        );
        assert_eq!(
            get_ranges.load(Ordering::SeqCst),
            0,
            "cap=39 must reject before issuing any range GET"
        );

        let ok_40 = RawSectionReader::open(
            store.clone(),
            tiny_path,
            RawSectionOpenOptions {
                known_file_size: Some(tiny_size),
                max_unbudgeted_tail_bytes: FOOTER_LEN as u64,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(ok_40.num_rows(), 0);

        // Build a valid 1-column v2.2 file so `column_meta_start > 0` for corruption tests.
        let base_path = Path::from("valid_base_for_corruption.lance");
        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::UInt64,
            false,
        )]));
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![Arc::new(UInt64Array::from(vec![1u64, 2, 3, 4])) as ArrayRef],
        )
        .unwrap();
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();
        let mut writer = versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&base_path).await.unwrap(),
            lance_schema,
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        let res = writer.finish_with_metadata_size().await.unwrap();
        let valid_bytes = store
            .read_range(&base_path, 0..res.summary().size_bytes)
            .await
            .unwrap();
        let file_size = valid_bytes.len() as u64;

        // 2. Corrupt footer where `global_buff_offsets_start` lands inside the 40-byte footer
        // (passes validate_footer because <= file_size, but must return CorruptFile, NEVER panic).
        let mut corrupt_footer_bytes = valid_bytes.to_vec();
        let footer_start = corrupt_footer_bytes.len() - FOOTER_LEN;
        let bad_gbo_start = file_size - 8;
        corrupt_footer_bytes[footer_start + 16..footer_start + 24]
            .copy_from_slice(&bad_gbo_start.to_le_bytes());
        let corrupt_footer_path = Path::from("corrupt_footer_gbo_in_footer.lance");
        store
            .put(&corrupt_footer_path, &corrupt_footer_bytes)
            .await
            .unwrap();
        let err = RawSectionReader::open(
            store.clone(),
            corrupt_footer_path,
            RawSectionOpenOptions {
                known_file_size: Some(file_size),
                metadata_size_hint: Some(res.metadata_size_bytes().get()),
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("footer"),
            "expected corrupt footer error, got: {err}"
        );

        // 3. Corrupt GBO[0] extending past `column_meta_start`: must fail with CorruptFile
        // BEFORE issuing any descriptor GET on fallback!
        let footer = FileReader::decode_footer(&valid_bytes.slice(footer_start..)).unwrap();
        let mut corrupt_desc_bytes = valid_bytes.to_vec();
        let gbo0_offset = footer.global_buff_offsets_start as usize;
        let gbo0_pos = u64::from_le_bytes(
            corrupt_desc_bytes[gbo0_offset..gbo0_offset + 8]
                .try_into()
                .unwrap(),
        );
        let overlapping_size = (footer.column_meta_start - gbo0_pos) + 1;
        assert!(gbo0_pos + overlapping_size <= file_size);
        corrupt_desc_bytes[gbo0_offset + 8..gbo0_offset + 16]
            .copy_from_slice(&overlapping_size.to_le_bytes());
        let corrupt_desc_path = Path::from("corrupt_gbo0_overlaps_col_meta.lance");
        store
            .put(&corrupt_desc_path, &corrupt_desc_bytes)
            .await
            .unwrap();

        recorded_ranges.lock().unwrap().clear();
        let err = RawSectionReader::open(
            store.clone(),
            corrupt_desc_path,
            RawSectionOpenOptions {
                known_file_size: Some(file_size),
                metadata_size_hint: Some(FOOTER_LEN as u64),
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("column_meta_start"),
            "expected column_meta_start error, got: {err}"
        );
        let ranges = recorded_ranges.lock().unwrap().clone();
        assert_eq!(
            ranges.len(),
            2,
            "expected exactly 2 GETs (footer + GBO table, 0 descriptor GET), got {ranges:?}"
        );
        for r in &ranges {
            assert!(
                r.start >= footer.global_buff_offsets_start,
                "unexpected pre-GBO-table GET {r:?}"
            );
        }
    }
}

#[cfg(test)]
mod covering_metadata_tests;
