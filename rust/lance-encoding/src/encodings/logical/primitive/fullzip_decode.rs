// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod plain;
pub use plain::{PlainFullZipFrame, PlainFullZipPage};

use std::any::Any;
use std::collections::VecDeque;
use std::fmt::Debug;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::vec;

use arrow_buffer::ScalarBuffer;
use bytes::Bytes;
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_core::Result;
use lance_core::cache::{Context, DeepSizeOf, LanceCache, WeakLanceCache};
use lance_core::error::Error;
use lance_core::utils::allocation_extent::{MAX_READ_PADDING, extent_containing};
use lance_core::utils::io_stats::IoStatsRecorder;

use crate::EncodingsIo;
use crate::buffer::LanceBuffer;
use crate::compression::{
    DecompressionStrategy, FixedPerValueDecompressor, VariablePerValueDecompressor,
    VariableWidthOffsets,
};
use crate::data::{BlockInfo, DataBlockBuilder, FixedWidthDataBlock, VariableWidthBlock};
use crate::decoder::{
    DecodePageTask, DecodedPage, ListReadMode, RepeatedSizeEstimate, StructuralPageDecoder,
    VariablePageDecodePlan,
};
use crate::encodings::logical::primitive::fullzip::PerValueDataBlock;
use crate::format::{EncodingUtils, metadata};
use crate::repdef::{
    ControlWordParser, DefinitionInterpretation, RepDefUnraveler, max_visible_level,
};
use crate::utils::bytepack::ByteUnpacker;

use super::structure::{StructuralMetadataIo, StructuralProjection};
use super::{
    CachedPageData, LARGE_PAGE_LOAD_BYTES, NoCachedPageData, PageInitialization,
    PageInitializationBuffers, PageLoadTask, StructuralPageScheduler, simple_page_load_policy,
};

mod structure;
mod value_tiles;

pub(super) use value_tiles::MAX_TILE_FILL_BYTES_PER_READ;
use value_tiles::{InFlightValueTiles, ValueTileSchedule, schedule_cached_value_ranges};

/// Caching policy for [`FullZipScheduler`] pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum ZippedCachePolicy {
    /// Do not cache page buffers.
    #[default]
    None,
    /// Cache only the repetition index (Buffer 1) for variable-width or repeated pages.
    RepIndexOnly,
    /// Cache both the repetition index (Buffer 1, if present) and aligned slices
    /// (tiles) of Buffer 0. Intended for lightweight descriptor/pointer columns
    /// (e.g. blob descriptors) whose Buffer 0 acts as an indirection table rather
    /// than heavy payload bytes.
    IndexAndValueTiles,
}

impl ZippedCachePolicy {
    pub(super) fn caches_rep_index(self) -> bool {
        matches!(self, Self::RepIndexOnly | Self::IndexAndValueTiles)
    }

    pub(super) fn caches_value_tiles(self) -> bool {
        matches!(self, Self::IndexAndValueTiles)
    }
}

#[derive(Debug, Clone, Copy)]
struct FullZipRepIndexDetails {
    buf_position: u64,
    bytes_per_value: u64, // Will be 1, 2, 4, or 8
}

#[derive(Debug, Clone)]
enum PerValueDecompressor {
    Fixed(Arc<dyn FixedPerValueDecompressor>),
    Variable(Arc<dyn VariablePerValueDecompressor>),
}

#[derive(Debug, Clone)]
struct FullZipDecodeDetails {
    value_decompressor: PerValueDecompressor,
    def_meaning: Arc<[DefinitionInterpretation]>,
    ctrl_word_parser: ControlWordParser,
    /// Whether each value is preceded by one zero byte that the layout does not record.
    ///
    /// Writers before #9018 wrote such a byte on pages whose rep/def buffers were present
    /// but all zero, while the layout recorded no rep or def bits, so `ctrl_word_parser`
    /// is NIL.
    is_padded: bool,
    max_rep: u16,
    max_visible_def: u16,
}

impl FullZipDecodeDetails {
    /// Bytes taken by each item's control word, including the padding byte when `is_padded`.
    fn bytes_per_word(&self) -> usize {
        self.ctrl_word_parser.bytes_per_word() + usize::from(self.is_padded)
    }
}

/// Describes where FullZip byte ranges should be read from.
///
/// FullZip decoding always needs a list of byte ranges, but those bytes can come
/// from two different places:
/// - Remote I/O (normal path): ranges are fetched from the underlying `EncodingsIo`.
/// - A prefetched full page (full scan fast path): the entire page has already been
///   loaded once and ranges should be sliced from memory.
///
/// This abstraction keeps scheduling code focused on "which ranges are needed"
/// instead of "how bytes are fetched", and it lets full-page scans avoid the
/// two-stage rep-index -> data I/O pipeline.
#[derive(Debug, Clone)]
enum FullZipReadSource {
    /// Fetch ranges from the storage backend through the encoding I/O interface.
    Remote(Arc<dyn EncodingsIo>),
    /// Slice ranges from an already-loaded FullZip page buffer.
    PrefetchedPage { base_offset: u64, data: LanceBuffer },
}

impl FullZipReadSource {
    /// Materialize the requested ranges as decode-ready `LanceBuffer`s.
    ///
    /// The returned buffers preserve the input range order.
    fn fetch(
        &self,
        ranges: &[Range<u64>],
        priority: u64,
    ) -> BoxFuture<'static, Result<VecDeque<LanceBuffer>>> {
        match self {
            Self::Remote(io) => {
                let io = io.clone();
                let ranges = ranges.to_vec();
                async move {
                    let data = io.submit_request(ranges, priority).await?;
                    Ok(data
                        .into_iter()
                        .map(|bytes| LanceBuffer::from_bytes(bytes, 1))
                        .collect::<VecDeque<_>>())
                }
                .boxed()
            }
            Self::PrefetchedPage { base_offset, data } => {
                let base_offset = *base_offset;
                let data = data.clone();
                let page_end = base_offset + data.len() as u64;
                std::future::ready(
                    ranges
                        .iter()
                        .map(|range| {
                            if range.start > range.end
                                || range.start < base_offset
                                || range.end > page_end
                            {
                                return Err(Error::internal(format!(
                                    "Requested range {:?} is outside page range {}..{}",
                                    range, base_offset, page_end
                                )));
                            }
                            let start = (range.start - base_offset) as usize;
                            let len = (range.end - range.start) as usize;
                            Ok(data.slice_with_length(start, len))
                        })
                        .collect::<Result<VecDeque<_>>>(),
                )
                .boxed()
            }
        }
    }
}

/// Aborts a spawned page load when the decoder future that awaits it is
/// dropped, so a cancelled read stops its I/O and releases its I/O handle.
struct AbortOnDrop(tokio::task::AbortHandle);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// A scheduler for full-zip encoded data
///
/// When the data type has a fixed-width then we simply need to map from
/// row ranges to byte ranges using the fixed-width of the data type.
///
/// When the data type is variable-width or has any repetition then a
/// repetition index is required.
#[derive(Debug)]
pub struct FullZipScheduler {
    data_buf_position: u64,
    pub(super) data_buf_size: u64,
    rep_index: Option<FullZipRepIndexDetails>,
    priority: u64,
    rows_in_page: u64,
    bits_per_offset: u8,
    details: Arc<FullZipDecodeDetails>,
    /// Cached state containing the decoded repetition index
    cached_state: Option<Arc<FullZipCacheableState>>,
    /// Caching policy for repetition index and Buffer 0 value tiles.
    pub(super) cache_policy: ZippedCachePolicy,
    /// Whether simple fixed-width full-zip pages may split large scans into
    /// lazy follow-up shards. Enabled only for direct non-blob primitive pages.
    pub(super) allow_simple_sharding: bool,
    pub(super) structural_projection: Option<StructuralProjection>,
    structural_cache: Option<WeakLanceCache>,
    value_tile_cache: Option<WeakLanceCache>,
    in_flight_tiles: Arc<InFlightValueTiles>,
}

impl FullZipScheduler {
    pub(super) fn try_new(
        buffer_offsets_and_sizes: &[(u64, u64)],
        priority: u64,
        rows_in_page: u64,
        layout: &metadata::FullZipLayout,
        decompressors: &dyn DecompressionStrategy,
    ) -> Result<Self> {
        let (data_buf_position, data_buf_size) =
            *buffer_offsets_and_sizes.first().ok_or_else(|| {
                Error::corrupt_file_named("full_zip_layout", "Full-zip page has no data buffer")
            })?;
        let rep_index = buffer_offsets_and_sizes
            .get(1)
            .map(|(pos, len)| {
                let num_reps = rows_in_page.checked_add(1).ok_or_else(|| {
                    Error::corrupt_file_named(
                        "full_zip_layout",
                        format!(
                            "Full-zip page row count {rows_in_page} overflows the repetition index"
                        ),
                    )
                })?;
                if len % num_reps != 0 {
                    return Err(Error::corrupt_file_named(
                        "full_zip_layout",
                        format!(
                            "Full-zip repetition index has {len} bytes, which is not a whole number of {num_reps} rows"
                        ),
                    ));
                }
                let bytes_per_rep = len / num_reps;
                if !matches!(bytes_per_rep, 1 | 2 | 4 | 8) {
                    return Err(Error::corrupt_file_named(
                        "full_zip_layout",
                        format!(
                            "Full-zip repetition index has an unsupported width of {bytes_per_rep} bytes per row"
                        ),
                    ));
                }
                Ok(FullZipRepIndexDetails {
                    buf_position: *pos,
                    bytes_per_value: bytes_per_rep,
                })
            })
            .transpose()?;

        let bits_rep = u8::try_from(layout.bits_rep).map_err(|_| {
            Error::corrupt_file_named(
                "full_zip_layout",
                format!("Full-zip bits_rep {} does not fit in a u8", layout.bits_rep),
            )
        })?;
        let bits_def = u8::try_from(layout.bits_def).map_err(|_| {
            Error::corrupt_file_named(
                "full_zip_layout",
                format!("Full-zip bits_def {} does not fit in a u8", layout.bits_def),
            )
        })?;
        // Levels are u16 values, and the parser supports at most a 32-bit word.
        if bits_rep > 16 || bits_def > 16 {
            return Err(Error::corrupt_file_named(
                "full_zip_layout",
                format!(
                    "Full-zip control word uses {bits_rep} repetition and {bits_def} definition bits, but each side supports at most 16 bits (32 bits total)"
                ),
            ));
        }
        let ctrl_word_parser = ControlWordParser::new(bits_rep, bits_def);
        let def_meaning = layout
            .layers
            .iter()
            .map(|l| EncodingUtils::try_repdef_layer_to_def_interp(*l))
            .collect::<Result<Vec<_>>>()?;

        let max_rep = def_meaning.iter().filter(|d| d.is_list()).count() as u16;
        let max_visible_def = max_visible_level(&def_meaning);

        let value_compression = layout.value_compression.as_ref().ok_or_else(|| {
            Error::corrupt_file_named(
                "full_zip_layout",
                "Full-zip layout is missing its value compression",
            )
        })?;
        let value_decompressor = match layout.details {
            Some(metadata::full_zip_layout::Details::BitsPerValue(_)) => {
                let decompressor =
                    decompressors.create_fixed_per_value_decompressor(value_compression)?;
                PerValueDecompressor::Fixed(decompressor.into())
            }
            Some(metadata::full_zip_layout::Details::BitsPerOffset(_)) => {
                let decompressor =
                    decompressors.create_variable_per_value_decompressor(value_compression)?;
                PerValueDecompressor::Variable(decompressor.into())
            }
            None => {
                return Err(Error::corrupt_file_named(
                    "full_zip_layout",
                    "Full-zip layout must have a `details` field",
                ));
            }
        };

        let is_padded = matches!(
            &value_decompressor,
            PerValueDecompressor::Fixed(decompressor)
                if rep_index.is_none()
                    && has_padded_fixed_control_words(
                        ctrl_word_parser,
                        decompressor.bits_per_value(),
                        rows_in_page,
                        data_buf_size,
                    )
        );

        let bits_per_offset = match layout.details {
            Some(metadata::full_zip_layout::Details::BitsPerValue(_)) => 32,
            Some(metadata::full_zip_layout::Details::BitsPerOffset(bits_per_offset)) => {
                bits_per_offset as u8
            }
            None => {
                return Err(Error::corrupt_file_named(
                    "full_zip_layout",
                    "Full-zip layout must have a `details` field",
                ));
            }
        };

        let details = Arc::new(FullZipDecodeDetails {
            value_decompressor,
            def_meaning: def_meaning.into(),
            ctrl_word_parser,
            is_padded,
            max_rep,
            max_visible_def,
        });
        Ok(Self {
            data_buf_position,
            data_buf_size,
            rep_index,
            details,
            priority,
            rows_in_page,
            bits_per_offset,
            cached_state: None,
            cache_policy: ZippedCachePolicy::None,
            allow_simple_sharding: false,
            structural_projection: None,
            structural_cache: None,
            value_tile_cache: None,
            in_flight_tiles: Arc::new(InFlightValueTiles::default()),
        })
    }

    fn covers_entire_page(ranges: &[Range<u64>], rows_in_page: u64) -> bool {
        if ranges.is_empty() {
            return false;
        }
        let mut expected_start = 0;
        for range in ranges {
            if range.start != expected_start || range.end > rows_in_page || range.end < range.start
            {
                return false;
            }
            expected_start = range.end;
        }
        expected_start == rows_in_page
    }

    fn create_page_load_task(
        io_future: BoxFuture<'static, Result<Vec<Bytes>>>,
        num_rows: u64,
        details: Arc<FullZipDecodeDetails>,
        bits_per_offset: u8,
        stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> PageLoadTask {
        let load_task = async move {
            let buffers = io_future.await?;
            let data = buffers
                .into_iter()
                .map(|bytes| LanceBuffer::from_bytes(bytes, 1))
                .collect::<VecDeque<_>>();
            Self::create_decoder(details, data, num_rows, bits_per_offset, stats.as_deref())
        }
        .boxed();
        PageLoadTask {
            decoder_fut: load_task,
            num_rows,
        }
    }

    /// Creates a decoder from the loaded data
    fn create_decoder(
        details: Arc<FullZipDecodeDetails>,
        data: VecDeque<LanceBuffer>,
        num_rows: u64,
        bits_per_offset: u8,
        stats: Option<&dyn IoStatsRecorder>,
    ) -> Result<Box<dyn StructuralPageDecoder>> {
        match &details.value_decompressor {
            PerValueDecompressor::Fixed(decompressor) => {
                let bits_per_value = decompressor.bits_per_value();
                if bits_per_value % 8 != 0 {
                    return Err(lance_core::Error::not_supported_source("Bit-packed full-zip encoding (non-byte-aligned values) is not yet implemented".into()));
                }
                let bytes_per_value = bits_per_value / 8;
                let total_bytes_per_value = bytes_per_value as usize + details.bytes_per_word();
                // total_bytes_per_value == 0 is valid for constant-null FSL pages written by
                // earlier encoders that produced bits_per_value=0 with no ctrl-word bytes.
                // FixedFullZipDecoder::drain handles this case by producing AllNull output
                // without touching the (empty) data buffer.
                Ok(Box::new(FixedFullZipDecoder {
                    rows_drained: 0,
                    details,
                    data,
                    num_rows,
                    offset_in_current: 0,
                    bytes_per_value: bytes_per_value as usize,
                    total_bytes_per_value,
                }) as Box<dyn StructuralPageDecoder>)
            }
            PerValueDecompressor::Variable(_decompressor) => {
                Ok(Box::new(VariableFullZipDecoder::new(
                    details,
                    data,
                    num_rows,
                    bits_per_offset,
                    bits_per_offset,
                    stats,
                )?))
            }
        }
    }

    /// Validates that a repetition index endpoint pair is monotonic and within the page data buffer.
    fn checked_rep_byte_range(
        start_val: u64,
        end_val: u64,
        data_buf_position: u64,
        data_buf_size: u64,
    ) -> Result<Range<u64>> {
        if start_val > end_val || end_val > data_buf_size {
            return Err(Error::corrupt_file_named(
                "full_zip_layout",
                format!(
                    "Full-zip repetition index range {start_val}..{end_val} is out of bounds for {data_buf_size}-byte data buffer"
                ),
            ));
        }
        let start = data_buf_position.checked_add(start_val).ok_or_else(|| {
            Error::corrupt_file_named(
                "full_zip_layout",
                "Full-zip repetition index start offset overflows u64",
            )
        })?;
        let end = data_buf_position.checked_add(end_val).ok_or_else(|| {
            Error::corrupt_file_named(
                "full_zip_layout",
                "Full-zip repetition index end offset overflows u64",
            )
        })?;
        Ok(start..end)
    }

    fn unpack_rep_offset(slice: &[u8], bytes_per_value: u64, label: &str) -> Result<u64> {
        if slice.len() as u64 != bytes_per_value {
            return Err(Error::corrupt_file_named(
                "full_zip_layout",
                format!("Full-zip repetition index pair missing {label} offset"),
            ));
        }
        ByteUnpacker::new(slice.iter().copied(), bytes_per_value as usize)
            .next()
            .ok_or_else(|| {
                Error::corrupt_file_named(
                    "full_zip_layout",
                    format!("Full-zip repetition index pair missing {label} offset"),
                )
            })
    }

    fn extract_byte_ranges_from_rep_slices(
        rep_slices: &[Bytes],
        bytes_per_value: u64,
        data_buf_position: u64,
        data_buf_size: u64,
    ) -> Result<Vec<Range<u64>>> {
        let (pairs, remainder) = rep_slices.as_chunks::<2>();
        if !remainder.is_empty() {
            return Err(Error::corrupt_file_named(
                "full_zip_layout",
                "Full-zip repetition index pair missing end offset",
            ));
        }
        let mut out = Vec::with_capacity(pairs.len());
        for [start_slice, end_slice] in pairs {
            let start_val = Self::unpack_rep_offset(start_slice, bytes_per_value, "start")?;
            let end_val = Self::unpack_rep_offset(end_slice, bytes_per_value, "end")?;
            out.push(Self::checked_rep_byte_range(
                start_val,
                end_val,
                data_buf_position,
                data_buf_size,
            )?);
        }
        Ok(out)
    }

    /// Extracts byte ranges from a cached repetition index buffer
    /// The buffer contains all values and we need to extract specific ranges
    fn extract_byte_ranges_from_cached(
        buffer: &LanceBuffer,
        ranges: &[Range<u64>],
        bytes_per_value: u64,
        data_buf_position: u64,
        data_buf_size: u64,
    ) -> Result<Vec<Range<u64>>> {
        let width = usize::try_from(bytes_per_value).map_err(|_| {
            Error::corrupt_file_named(
                "full_zip_layout",
                format!("repetition index entry width {bytes_per_value} does not fit in memory"),
            )
        })?;
        if width == 0 {
            return Err(Error::corrupt_file_named(
                "full_zip_layout",
                "repetition index entry width is zero",
            ));
        }
        // The index buffer is file content: offsets are bounds-checked before slicing so
        // a truncated index is reported as a corrupt file instead of panicking.
        let entry = |value: u64, label: &str| -> Result<u64> {
            let start = value
                .checked_mul(bytes_per_value)
                .and_then(|offset| usize::try_from(offset).ok())
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "full_zip_layout",
                        format!("repetition index {label} offset {value} overflows"),
                    )
                })?;
            let end = start
                .checked_add(width)
                .filter(|end| *end <= buffer.len())
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "full_zip_layout",
                        format!(
                            "repetition index {label} offset {value} with a {width}-byte entry \
                             exceeds the {}-byte index",
                            buffer.len()
                        ),
                    )
                })?;
            ByteUnpacker::new(buffer[start..end].iter().copied(), width)
                .next()
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "full_zip_layout",
                        format!("repetition index {label} entry {value} is empty"),
                    )
                })
        };

        let mut out = Vec::with_capacity(ranges.len());
        for r in ranges {
            let start_val = entry(r.start, "start")?;
            let end_val = entry(r.end, "end")?;
            out.push(Self::checked_rep_byte_range(
                start_val,
                end_val,
                data_buf_position,
                data_buf_size,
            )?);
        }
        Ok(out)
    }

    /// Computes the ranges in the repetition index that need to be loaded
    fn compute_rep_index_ranges(
        ranges: &[Range<u64>],
        rep_index: &FullZipRepIndexDetails,
    ) -> Vec<Range<u64>> {
        ranges
            .iter()
            .flat_map(|r| {
                let first_val_start =
                    rep_index.buf_position + (r.start * rep_index.bytes_per_value);
                let first_val_end = first_val_start + rep_index.bytes_per_value;
                let last_val_start = rep_index.buf_position + (r.end * rep_index.bytes_per_value);
                let last_val_end = last_val_start + rep_index.bytes_per_value;
                [first_val_start..first_val_end, last_val_start..last_val_end]
            })
            .collect()
    }

    /// Return coalesced repetition-index file byte ranges needed to bound `ranges`
    /// without reading the entire page, or `None` when the whole data buffer is read.
    #[doc(hidden)]
    pub fn rep_index_prefetch_ranges(
        buffers: &[(u64, u64)],
        page_rows: u64,
        ranges: &[Range<u64>],
    ) -> Result<Option<Vec<Range<u64>>>> {
        let invalid_page =
            || Error::corrupt_file_named("variable_full_zip", "invalid flat page framing");
        let _ = buffers.first().ok_or_else(invalid_page)?;
        if ranges == [0..page_rows] {
            return Ok(None);
        }
        let Some(&(index_start, index_size)) = buffers.get(1) else {
            return Ok(None);
        };
        let entries = page_rows.checked_add(1).ok_or_else(invalid_page)?;
        let width = index_size / entries;
        if !matches!(width, 1 | 2 | 4 | 8) || index_size % entries != 0 {
            return Err(invalid_page());
        }
        let mut out: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
        for r in ranges {
            if r.start >= r.end {
                continue;
            }
            if r.end > page_rows {
                return Err(invalid_page());
            }
            let start = index_start
                .checked_add(r.start.checked_mul(width).ok_or_else(invalid_page)?)
                .ok_or_else(invalid_page)?;
            let end = index_start
                .checked_add(
                    r.end
                        .checked_add(1)
                        .and_then(|e| e.checked_mul(width))
                        .ok_or_else(invalid_page)?,
                )
                .ok_or_else(invalid_page)?;
            if let Some(prev) = out.last_mut()
                && prev.end >= start
            {
                prev.end = prev.end.max(end);
            } else {
                out.push(start..end);
            }
        }
        Ok(Some(out))
    }

    /// Return coalesced data-buffer file byte ranges for `ranges` using already-read
    /// repetition-index slices, or the whole data buffer when `ranges` covers the page.
    #[doc(hidden)]
    pub fn value_prefetch_ranges(
        buffers: &[(u64, u64)],
        page_rows: u64,
        ranges: &[Range<u64>],
        read: impl Fn(Range<u64>) -> Result<Bytes>,
    ) -> Result<Vec<Range<u64>>> {
        let invalid_page =
            || Error::corrupt_file_named("variable_full_zip", "invalid flat page framing");
        let &(start, size) = buffers.first().ok_or_else(invalid_page)?;
        let full_end = start.checked_add(size).ok_or_else(invalid_page)?;
        if ranges == [0..page_rows] {
            return Ok(vec![start..full_end]);
        }
        let Some(&(index_start, index_size)) = buffers.get(1) else {
            return Ok(vec![start..full_end]);
        };
        let entries = page_rows.checked_add(1).ok_or_else(invalid_page)?;
        let width = index_size / entries;
        if !matches!(width, 1 | 2 | 4 | 8) || index_size % entries != 0 {
            return Err(invalid_page());
        }
        let mut coalesced: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
        for r in ranges {
            if r.start >= r.end {
                continue;
            }
            if r.end > page_rows {
                return Err(invalid_page());
            }
            let first_val_start = index_start
                .checked_add(r.start.checked_mul(width).ok_or_else(invalid_page)?)
                .ok_or_else(invalid_page)?;
            let first_val_end = first_val_start
                .checked_add(width)
                .ok_or_else(invalid_page)?;
            let last_val_start = index_start
                .checked_add(r.end.checked_mul(width).ok_or_else(invalid_page)?)
                .ok_or_else(invalid_page)?;
            let last_val_end = last_val_start.checked_add(width).ok_or_else(invalid_page)?;
            let start_val =
                Self::unpack_rep_offset(&read(first_val_start..first_val_end)?, width, "start")?;
            let end_val =
                Self::unpack_rep_offset(&read(last_val_start..last_val_end)?, width, "end")?;
            let next = Self::checked_rep_byte_range(start_val, end_val, start, size)?;
            if next.is_empty() {
                continue;
            }
            if let Some(prev) = coalesced.last_mut()
                && prev.end >= next.start
            {
                prev.end = prev.end.max(next.end);
            } else {
                coalesced.push(next);
            }
        }
        Ok(coalesced)
    }

    /// Returns the required row-group alignment for sharding this page, or
    /// `None` if an enclosing non-list ancestor is unaccounted for or the
    /// enclosing fixed-size-list dimension product overflowed.
    fn shard_row_alignment(&self, context: super::PageSchedulingContext<'_>) -> Option<u64> {
        let non_list_ancestors = self
            .details
            .def_meaning
            .iter()
            .skip(1)
            .filter(|layer| !layer.is_list())
            .count();
        if non_list_ancestors != context.struct_depth.saturating_add(context.fsl_depth) {
            return None;
        }
        context.row_group_size.filter(|&size| size > 0)
    }

    /// Splits `ranges` into the rows each task loads.
    ///
    /// A page larger than `split_threshold_bytes` is loaded about `load_bytes`
    /// per task, so a scan holds the rows being decoded rather than the whole
    /// page. Tasks are sized by the page's mean row size: row counts are fixed
    /// before any repetition index is read. When `row_alignment` is greater
    /// than 1, each shard size is rounded down to a multiple of `row_alignment`
    /// when a full parent fits. Larger parents span multiple loads so their
    /// dimensions cannot inflate the read target.
    fn load_groups_with_policy(
        &self,
        ranges: &[Range<u64>],
        load_bytes: u64,
        split_threshold_bytes: u64,
        row_alignment: Option<u64>,
    ) -> Vec<Vec<Range<u64>>> {
        let Some(row_alignment) = row_alignment.filter(|&a| a > 0) else {
            return vec![ranges.to_vec()];
        };
        let num_rows = ranges.iter().map(|r| r.end - r.start).sum::<u64>();
        let raw_rows_per_load = u64::try_from(
            u128::from(self.rows_in_page).saturating_mul(u128::from(load_bytes))
                / u128::from(self.data_buf_size.max(1)),
        )
        .unwrap_or(u64::MAX)
        .max(1);
        let rows_per_load = if raw_rows_per_load < row_alignment {
            raw_rows_per_load
        } else {
            raw_rows_per_load - raw_rows_per_load % row_alignment
        };
        if self.data_buf_size <= split_threshold_bytes || num_rows <= rows_per_load {
            return vec![ranges.to_vec()];
        }
        let mut groups = Vec::new();
        let mut group = Vec::new();
        let mut group_rows = 0;
        for range in ranges {
            let mut start = range.start;
            while start < range.end {
                let end = range
                    .end
                    .min(start.saturating_add(rows_per_load - group_rows));
                group.push(start..end);
                group_rows += end - start;
                start = end;
                if group_rows == rows_per_load {
                    groups.push(std::mem::take(&mut group));
                    group_rows = 0;
                }
            }
        }
        if !group.is_empty() {
            groups.push(group);
        }
        groups
    }

    /// Schedules ranges in the presence of a repetition index
    #[allow(clippy::too_many_arguments)]
    fn schedule_ranges_rep(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        rep_index: FullZipRepIndexDetails,
        tile_fill_budget: Option<&Arc<AtomicU64>>,
        allow_full_buffer: bool,
        allow_lazy_sharding: bool,
        row_alignment: Option<u64>,
    ) -> Result<Vec<PageLoadTask>> {
        let memory_limit = allow_lazy_sharding
            .then(lance_core::memory::cached_cgroup_memory_limit_bytes)
            .flatten();
        self.schedule_ranges_rep_with_memory_limit(
            ranges,
            io,
            rep_index,
            tile_fill_budget,
            allow_full_buffer,
            allow_lazy_sharding,
            memory_limit,
            row_alignment,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_ranges_rep_with_memory_limit(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        rep_index: FullZipRepIndexDetails,
        tile_fill_budget: Option<&Arc<AtomicU64>>,
        allow_full_buffer: bool,
        allow_lazy_sharding: bool,
        memory_limit: Option<u64>,
        row_alignment: Option<u64>,
    ) -> Result<Vec<PageLoadTask>> {
        let lazy_eligible = allow_lazy_sharding
            && self.value_tile_cache.is_none()
            && lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some();
        let (load_bytes, split_threshold_bytes) = if lazy_eligible {
            simple_page_load_policy(memory_limit)
        } else {
            (LARGE_PAGE_LOAD_BYTES, 2 * LARGE_PAGE_LOAD_BYTES)
        };
        let groups =
            self.load_groups_with_policy(ranges, load_bytes, split_threshold_bytes, row_alignment);
        if !lazy_eligible || groups.len() <= 1 {
            return groups
                .iter()
                .map(|group| {
                    self.schedule_load_rep(
                        group,
                        io,
                        rep_index,
                        tile_fill_budget,
                        allow_full_buffer,
                        lazy_eligible,
                    )
                })
                .collect();
        }
        groups
            .into_iter()
            .enumerate()
            .map(|(idx, group)| {
                if idx == 0 {
                    self.schedule_load_rep(
                        &group,
                        io,
                        rep_index,
                        tile_fill_budget,
                        allow_full_buffer,
                        true,
                    )
                } else {
                    self.schedule_lazy_load_rep(&group, io, rep_index)
                }
            })
            .collect()
    }

    /// Schedules one task that loads `ranges`
    fn schedule_load_rep(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        rep_index: FullZipRepIndexDetails,
        tile_fill_budget: Option<&Arc<AtomicU64>>,
        allow_full_buffer: bool,
        bypass_dependent_value_backpressure: bool,
    ) -> Result<PageLoadTask> {
        let num_rows = ranges.iter().map(|r| r.end - r.start).sum();
        let data_buf_position = self.data_buf_position;
        let data_buf_size = self.data_buf_size;
        let priority = self.priority;
        let details = self.details.clone();
        let bits_per_offset = self.bits_per_offset;
        let stats = io.scoped_io_stats();

        if !allow_full_buffer && Self::covers_entire_page(ranges, self.rows_in_page) {
            let full_range = self.data_buf_position..(self.data_buf_position + self.data_buf_size);
            let page_data = io.submit_single(full_range.clone(), priority);
            let load_task = async move {
                let page_data = page_data.await?;
                let source = FullZipReadSource::PrefetchedPage {
                    base_offset: full_range.start,
                    data: LanceBuffer::from_bytes(page_data, 1),
                };
                let read_ranges = vec![full_range];
                let data = source.fetch(&read_ranges, priority).await?;
                Self::create_decoder(details, data, num_rows, bits_per_offset, stats.as_deref())
            }
            .boxed();
            return Ok(PageLoadTask {
                decoder_fut: load_task,
                num_rows,
            });
        }

        if let Some(cached_state) = &self.cached_state {
            let byte_ranges = Self::extract_byte_ranges_from_cached(
                &cached_state.rep_index_buffer,
                ranges,
                rep_index.bytes_per_value,
                data_buf_position,
                data_buf_size,
            )?;
            if let Some(task) = self.try_schedule_cached_value_ranges(
                &byte_ranges,
                io,
                num_rows,
                tile_fill_budget,
                allow_full_buffer,
            )? {
                return Ok(task);
            }
            let io_future = io.submit_request(byte_ranges, priority);
            return Ok(Self::create_page_load_task(
                io_future,
                num_rows,
                details,
                bits_per_offset,
                stats,
            ));
        }

        let rep_ranges = Self::compute_rep_index_ranges(ranges, &rep_index);
        let rep_data = io.submit_request(rep_ranges, priority);
        // On constrained reads, the dependent value fetch runs only once the decoder
        // is actively polling this shard; bypassing byte backpressure prevents a
        // sibling column holding the I/O budget from deadlocking shard 0.
        let value_io = if bypass_dependent_value_backpressure {
            io.with_bypass_backpressure().unwrap_or_else(|| io.clone())
        } else {
            io.clone()
        };
        let load_task = async move {
            let rep_data = rep_data.await?;
            let byte_ranges = Self::extract_byte_ranges_from_rep_slices(
                &rep_data,
                rep_index.bytes_per_value,
                data_buf_position,
                data_buf_size,
            )?;
            drop(rep_data);
            let source = FullZipReadSource::Remote(value_io);
            let data = source.fetch(&byte_ranges, priority).await?;
            Self::create_decoder(details, data, num_rows, bits_per_offset, stats.as_deref())
        }
        .boxed();
        // A page whose index load was deferred for a sparse request (see
        // `can_defer_initialization`) starts its value read as soon as the index
        // entries arrive. The decoder awaits pages in order, so waiting for it to
        // reach each page would read a sparse take's values one page at a time.
        // Under a memory limit the value read still waits for the decoder.
        let decoder_fut = if self.can_defer_initialization()
            && !bypass_dependent_value_backpressure
            && tokio::runtime::Handle::try_current().is_ok()
        {
            let load = lance_core::utils::tokio::spawn(load_task);
            let abort_on_drop = AbortOnDrop(load.abort_handle());
            async move {
                let _abort_on_drop = abort_on_drop;
                load.await.map_err(|err| Error::wrapped(err.into()))?
            }
            .boxed()
        } else {
            load_task
        };
        Ok(PageLoadTask {
            decoder_fut,
            num_rows,
        })
    }

    /// Schedules a lazy follow-up shard (`idx > 0`) for constrained variable-width
    /// full-zip reads. I/O is deferred until the decoder actively polls this shard,
    /// using `with_bypass_backpressure` so a sibling column cannot deadlock progress.
    fn schedule_lazy_load_rep(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        rep_index: FullZipRepIndexDetails,
    ) -> Result<PageLoadTask> {
        let num_rows = ranges.iter().map(|r| r.end - r.start).sum();
        let data_buf_position = self.data_buf_position;
        let data_buf_size = self.data_buf_size;
        let priority = self.priority;
        let details = self.details.clone();
        let bits_per_offset = self.bits_per_offset;
        let stats = io.scoped_io_stats();
        let shard_io = io.with_bypass_backpressure().unwrap_or_else(|| io.clone());

        if let Some(cached_state) = &self.cached_state {
            let byte_ranges = Self::extract_byte_ranges_from_cached(
                &cached_state.rep_index_buffer,
                ranges,
                rep_index.bytes_per_value,
                data_buf_position,
                data_buf_size,
            )?;
            let load_task = async move {
                let buffers = shard_io.submit_request(byte_ranges, priority).await?;
                let data = buffers
                    .into_iter()
                    .map(|bytes| LanceBuffer::from_bytes(bytes, 1))
                    .collect::<VecDeque<_>>();
                Self::create_decoder(details, data, num_rows, bits_per_offset, stats.as_deref())
            }
            .boxed();
            return Ok(PageLoadTask {
                decoder_fut: load_task,
                num_rows,
            });
        }

        let rep_ranges = Self::compute_rep_index_ranges(ranges, &rep_index);
        let load_task = async move {
            let rep_data = shard_io.submit_request(rep_ranges, priority).await?;
            let byte_ranges = Self::extract_byte_ranges_from_rep_slices(
                &rep_data,
                rep_index.bytes_per_value,
                data_buf_position,
                data_buf_size,
            )?;
            drop(rep_data);
            let source = FullZipReadSource::Remote(shard_io);
            let data = source.fetch(&byte_ranges, priority).await?;
            Self::create_decoder(details, data, num_rows, bits_per_offset, stats.as_deref())
        }
        .boxed();
        Ok(PageLoadTask {
            decoder_fut: load_task,
            num_rows,
        })
    }

    fn try_schedule_cached_value_ranges(
        &self,
        byte_ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        num_rows: u64,
        tile_fill_budget: Option<&Arc<AtomicU64>>,
        allow_full_buffer: bool,
    ) -> Result<Option<PageLoadTask>> {
        let Some(cache) = &self.value_tile_cache else {
            return Ok(None);
        };
        let Some(schedule) = schedule_cached_value_ranges(
            byte_ranges,
            self.data_buf_position,
            self.data_buf_size,
            cache,
            &self.in_flight_tiles,
            io,
            self.priority,
            tile_fill_budget,
            allow_full_buffer,
        )?
        else {
            return Ok(None);
        };
        let details = self.details.clone();
        let bits_per_offset = self.bits_per_offset;
        let stats = io.scoped_io_stats();
        let decoder_fut = match schedule {
            ValueTileSchedule::Ready(data) => std::future::ready(Self::create_decoder(
                details,
                data,
                num_rows,
                bits_per_offset,
                stats.as_deref(),
            ))
            .boxed(),
            ValueTileSchedule::Pending(load_fut) => async move {
                let data = load_fut.await?;
                Self::create_decoder(details, data, num_rows, bits_per_offset, stats.as_deref())
            }
            .boxed(),
        };
        Ok(Some(PageLoadTask {
            decoder_fut,
            num_rows,
        }))
    }

    /// Schedule ranges on behalf of a sparse outer page, allowing tile caching
    /// even when the materialized ordinal selection spans all non-null slots
    /// (for example a single non-null row in a sparse page) so long as the
    /// outer page itself is not undergoing a full-page scan.
    pub(super) fn schedule_ranges_sparse(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        tile_fill_budget: Option<&Arc<AtomicU64>>,
        allow_full_buffer: bool,
    ) -> Result<Vec<PageLoadTask>> {
        if let Some(projection) = &self.structural_projection {
            return self.schedule_list_structure(ranges, io, projection.clone());
        }
        let row_alignment = self.shard_row_alignment(Default::default());
        if let Some(rep_index) = self.rep_index {
            self.schedule_ranges_rep(
                ranges,
                io,
                rep_index,
                tile_fill_budget,
                allow_full_buffer,
                /*allow_lazy_sharding=*/ false,
                row_alignment,
            )
        } else {
            self.schedule_ranges_simple(
                ranges,
                io,
                tile_fill_budget,
                allow_full_buffer,
                row_alignment,
            )
        }
    }

    // If the I/O layer would already read a single span, gather small fixed-width
    // records directly from it. Otherwise it splits the span into one buffer per
    // range and the decoder has to unzip and decompress each buffer separately.
    fn read_fixed_ranges(
        &self,
        io: &Arc<dyn EncodingsIo>,
        ranges: Vec<Range<u64>>,
        rows: u64,
        stride: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        let gap = io.coalesce_gap();
        if let [first, .., last] = ranges.as_slice()
            && let Some(limit) = io.max_single_prefetch_size()
            && let Some(span_len) = last.end.checked_sub(first.start)
            && span_len <= limit
            && let Some(selected) = rows
                .checked_mul(stride)
                .and_then(|n| usize::try_from(n).ok())
            // Bound the extra copy by the space already used by range metadata.
            && selected <= std::mem::size_of_val(ranges.as_slice())
            && ranges.windows(2).all(|pair| {
                pair[1]
                    .start
                    .checked_sub(pair[0].end)
                    .is_some_and(|distance| distance <= gap)
            })
        {
            let start = first.start;
            let span = start..last.end;
            let read = io.submit_request(vec![span], self.priority);
            return async move {
                let buffers = read.await?;
                let [data] = buffers.as_slice() else {
                    return Err(Error::internal(format!(
                        "Expected one full-zip buffer, received {}",
                        buffers.len()
                    )));
                };
                if data.len() as u64 != span_len {
                    return Err(Error::corrupt_file_named(
                        "full_zip_layout",
                        format!(
                            "Expected {span_len} bytes for full-zip selection, received {}",
                            data.len()
                        ),
                    ));
                }
                let mut packed = Vec::with_capacity(selected);
                for range in ranges {
                    packed.extend_from_slice(
                        &data[(range.start - start) as usize..(range.end - start) as usize],
                    );
                }
                Ok(vec![Bytes::from(packed)])
            }
            .boxed();
        }
        io.submit_request(ranges, self.priority)
    }

    // In the simple case there is no repetition and we just have large fixed-width
    // rows of data.  We can just map row ranges to byte ranges directly using the
    // fixed-width of the data type.
    fn schedule_ranges_simple(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        tile_fill_budget: Option<&Arc<AtomicU64>>,
        allow_full_buffer: bool,
        row_alignment: Option<u64>,
    ) -> Result<Vec<PageLoadTask>> {
        let (load_bytes, split_threshold_bytes) =
            simple_page_load_policy(lance_core::memory::cached_cgroup_memory_limit_bytes());
        self.schedule_ranges_simple_with_policy(
            ranges,
            io,
            load_bytes,
            split_threshold_bytes,
            tile_fill_budget,
            allow_full_buffer,
            row_alignment,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_ranges_simple_with_policy(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        load_bytes: u64,
        split_threshold_bytes: u64,
        tile_fill_budget: Option<&Arc<AtomicU64>>,
        allow_full_buffer: bool,
        row_alignment: Option<u64>,
    ) -> Result<Vec<PageLoadTask>> {
        let PerValueDecompressor::Fixed(decompressor) = &self.details.value_decompressor else {
            unreachable!()
        };

        // Convert item ranges to byte ranges (i.e. multiply by bytes per item)
        let bits_per_value = decompressor.bits_per_value();
        if !bits_per_value.is_multiple_of(8) {
            return Err(Error::invalid_input_source(
                format!(
                    "Full-zip fixed-width values must be byte aligned, got {} bits per value",
                    bits_per_value
                )
                .into(),
            ));
        }
        let bytes_per_value = bits_per_value / 8;
        let bytes_per_cw = self.details.bytes_per_word();
        let total_bytes_per_value = bytes_per_value + bytes_per_cw as u64;
        if total_bytes_per_value == 0 {
            let num_rows = ranges.iter().map(|r| r.end - r.start).sum();
            let details = self.details.clone();
            let bits_per_offset = self.bits_per_offset;
            let decoder_fut = async move {
                Self::create_decoder(details, VecDeque::new(), num_rows, bits_per_offset, None)
            }
            .boxed();
            return Ok(vec![PageLoadTask {
                decoder_fut,
                num_rows,
            }]);
        }

        let groups = if self.allow_simple_sharding {
            self.load_groups_with_policy(ranges, load_bytes, split_threshold_bytes, row_alignment)
        } else {
            vec![ranges.to_vec()]
        };

        if groups.len() == 1
            && (allow_full_buffer || !Self::covers_entire_page(ranges, self.rows_in_page))
        {
            let group = &groups[0];
            let group_rows = group.iter().map(|r| r.end - r.start).sum();
            let byte_ranges = group
                .iter()
                .map(|r| {
                    debug_assert!(r.end <= self.rows_in_page);
                    let rel_start =
                        r.start.checked_mul(total_bytes_per_value).ok_or_else(|| {
                            Error::corrupt_file_named(
                                "full_zip_layout",
                                "Full-zip fixed-width start offset overflows u64",
                            )
                        })?;
                    let rel_end = r.end.checked_mul(total_bytes_per_value).ok_or_else(|| {
                        Error::corrupt_file_named(
                            "full_zip_layout",
                            "Full-zip fixed-width end offset overflows u64",
                        )
                    })?;
                    let start = self
                        .data_buf_position
                        .checked_add(rel_start)
                        .ok_or_else(|| {
                            Error::corrupt_file_named(
                                "full_zip_layout",
                                "Full-zip fixed-width file start offset overflows u64",
                            )
                        })?;
                    let end = self.data_buf_position.checked_add(rel_end).ok_or_else(|| {
                        Error::corrupt_file_named(
                            "full_zip_layout",
                            "Full-zip fixed-width file end offset overflows u64",
                        )
                    })?;
                    Ok(start..end)
                })
                .collect::<Result<Vec<_>>>()?;
            if let Some(task) = self.try_schedule_cached_value_ranges(
                &byte_ranges,
                io,
                group_rows,
                tile_fill_budget,
                allow_full_buffer,
            )? {
                return Ok(vec![task]);
            }
            let io_future =
                self.read_fixed_ranges(io, byte_ranges, group_rows, total_bytes_per_value);
            return Ok(vec![Self::create_page_load_task(
                io_future,
                group_rows,
                self.details.clone(),
                self.bits_per_offset,
                None,
            )]);
        }

        let mut tasks = Vec::with_capacity(groups.len());
        for (idx, group) in groups.into_iter().enumerate() {
            let group_rows = group.iter().map(|r| r.end - r.start).sum();
            let byte_ranges = group
                .iter()
                .map(|r| {
                    debug_assert!(r.end <= self.rows_in_page);
                    let start = self.data_buf_position + r.start * total_bytes_per_value;
                    let end = self.data_buf_position + r.end * total_bytes_per_value;
                    start..end
                })
                .collect::<Vec<_>>();
            let task = if idx == 0 {
                let io_future = io.submit_request(byte_ranges, self.priority);
                Self::create_page_load_task(
                    io_future,
                    group_rows,
                    self.details.clone(),
                    self.bits_per_offset,
                    None,
                )
            } else {
                // Lazy follow-up shards are only polled once the decoder is
                // actively awaiting their batch. Bypassing byte backpressure
                // here guarantees forward progress even if an earlier-priority
                // sibling column or multi-file reader holds buffered responses,
                // while keeping memory bounded by the consumer's batch pull window.
                let shard_io = io.with_bypass_backpressure().unwrap_or_else(|| io.clone());
                let priority = self.priority;
                let details = self.details.clone();
                let bits_per_offset = self.bits_per_offset;
                let load_task = async move {
                    let buffers = shard_io.submit_request(byte_ranges, priority).await?;
                    let data = buffers
                        .into_iter()
                        .map(|bytes| LanceBuffer::from_bytes(bytes, 1))
                        .collect::<VecDeque<_>>();
                    Self::create_decoder(details, data, group_rows, bits_per_offset, None)
                }
                .boxed();
                PageLoadTask {
                    decoder_fut: load_task,
                    num_rows: group_rows,
                }
            };
            tasks.push(task);
        }
        Ok(tasks)
    }
}

/// Whether a fixed-width page with a NIL layout holds one zero byte before each value.
///
/// Writers before #9018 wrote such a byte for pages whose rep/def buffers were present but
/// all zero (see [`FullZipDecodeDetails::is_padded`]). A NIL page holds exactly
/// `rows_in_page * bytes_per_value` bytes, so a page one byte per value larger can only be
/// one of those. Pages without value bytes are read as all null without looking at the
/// buffer, so they are left alone.
pub(super) fn has_padded_fixed_control_words(
    ctrl_word_parser: ControlWordParser,
    bits_per_value: u64,
    rows_in_page: u64,
    data_buf_size: u64,
) -> bool {
    matches!(ctrl_word_parser, ControlWordParser::NIL)
        && rows_in_page > 0
        && bits_per_value > 0
        && bits_per_value.is_multiple_of(8)
        && (bits_per_value / 8)
            .checked_add(1)
            .and_then(|stride| stride.checked_mul(rows_in_page))
            == Some(data_buf_size)
}

/// Largest repetition index eligible for the v2.3 writer's clustered tail.
pub(super) const MAX_CLUSTERED_REP_INDEX_BYTES: u64 = 16 * 1024;

/// Cacheable state for FullZip encoding, storing the repetition index.
#[derive(Debug)]
pub(super) struct FullZipCacheableState {
    rep_index_buffer: LanceBuffer,
    // Prefetched bytes are verified only if the page is requested. Concurrent
    // readers can safely verify the same immutable bytes.
    validated: AtomicBool,
}

impl FullZipCacheableState {
    pub(super) fn unvalidated(bytes: Bytes) -> Self {
        // A cached repetition index owns its bytes independently of coalesced
        // I/O. Reuse a dedicated read buffer when possible. Even a unique
        // slice can keep the excess capacity of the read.
        let bytes = match bytes.try_into_mut() {
            Ok(bytes) => {
                let bytes = Vec::from(bytes);
                bytes.into_boxed_slice().into_vec()
            }
            Err(bytes) => bytes.to_vec(),
        };
        Self {
            rep_index_buffer: LanceBuffer::from(bytes),
            validated: AtomicBool::new(false),
        }
    }

    fn validate(&self, scheduler: &FullZipScheduler) -> Result<()> {
        let Some(rep_index) = scheduler.rep_index else {
            return Err(Error::invalid_input(
                "Full-zip page has no repetition index",
            ));
        };
        let expected = (scheduler.rows_in_page + 1) * rep_index.bytes_per_value;
        if self.rep_index_buffer.len() as u64 != expected {
            return Err(Error::corrupt_file_named(
                "full_zip_layout",
                format!(
                    "Full-zip repetition index has {} bytes, expected {expected}",
                    self.rep_index_buffer.len()
                ),
            ));
        }
        let mut prev = 0;
        for offset in ByteUnpacker::new(
            self.rep_index_buffer.clone(),
            rep_index.bytes_per_value as usize,
        ) {
            if offset < prev || offset > scheduler.data_buf_size {
                return Err(Error::corrupt_file_named(
                    "full_zip_layout",
                    format!(
                        "Full-zip repetition index offset {offset} is out of order (prev={prev}) or exceeds {}-byte data buffer",
                        scheduler.data_buf_size
                    ),
                ));
            }
            prev = offset;
        }
        self.validated.store(true, Ordering::Relaxed);
        Ok(())
    }
}

impl DeepSizeOf for FullZipCacheableState {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        self.rep_index_buffer.len()
    }
}

impl CachedPageData for FullZipCacheableState {
    fn as_arc_any(self: Arc<Self>) -> Arc<dyn Any + Send + Sync + 'static> {
        self
    }
}

impl StructuralPageScheduler for FullZipScheduler {
    fn set_cache(&mut self, cache: &Arc<LanceCache>) {
        let cache_enabled = cache.capacity_bytes() != Some(0);
        self.structural_cache = (self.structural_projection.is_some() && cache_enabled)
            .then(|| WeakLanceCache::from(cache.as_ref()));
        self.value_tile_cache = (self.cache_policy.caches_value_tiles() && cache_enabled)
            .then(|| WeakLanceCache::from(cache.as_ref()));
    }

    fn estimated_size_bytes(&self) -> usize {
        let decompressor_bytes = match &self.details.value_decompressor {
            PerValueDecompressor::Fixed(d) => d.estimated_size_bytes(),
            PerValueDecompressor::Variable(d) => d.estimated_size_bytes(),
        };
        std::mem::size_of::<Self>()
            + std::mem::size_of::<FullZipDecodeDetails>()
            + self.details.def_meaning.len() * std::mem::size_of::<DefinitionInterpretation>()
            + decompressor_bytes
    }
    fn needs_initialization(&self) -> bool {
        self.cache_policy.caches_rep_index() && self.rep_index.is_some()
    }

    fn can_defer_initialization(&self) -> bool {
        // Without a cached repetition index, `schedule_load_rep` reads only the
        // two index entries that bound each requested range. Value tiles and
        // list structure projections keep their own cached state, so they are
        // left out.
        self.cache_policy == ZippedCachePolicy::RepIndexOnly
            && self.rep_index.is_some()
            && self.structural_projection.is_none()
    }

    fn init_layout(&self) -> Result<PageInitialization> {
        let repetition_index_range = if self.cache_policy.caches_rep_index()
            && let Some(rep_index) = self.rep_index
        {
            let total_size = (self.rows_in_page + 1) * rep_index.bytes_per_value;
            Some(rep_index.buf_position..(rep_index.buf_position + total_size))
        } else {
            None
        };
        Ok(PageInitialization::new([repetition_index_range]))
    }

    fn init_from_buffers<'a>(
        &'a mut self,
        buffers: PageInitializationBuffers,
        _io: &Arc<dyn EncodingsIo>,
    ) -> BoxFuture<'a, Result<Arc<dyn CachedPageData>>> {
        let [rep_index_buffer] = match buffers.try_into_array("full-zip") {
            Ok(buffers) => buffers,
            Err(error) => return std::future::ready(Err(error)).boxed(),
        };
        let result = if let Some(rep_index_buffer) = rep_index_buffer {
            let state = FullZipCacheableState::unvalidated(rep_index_buffer);
            state
                .validate(self)
                .map(|()| Arc::new(state) as Arc<dyn CachedPageData>)
        } else {
            Ok(Arc::new(NoCachedPageData) as Arc<dyn CachedPageData>)
        };
        std::future::ready(result).boxed()
    }

    /// Loads previously cached repetition index data from the cache system.
    /// This method is called when a scheduler instance needs to use cached data
    /// that was initialized by another instance or in a previous operation.
    fn try_load(&mut self, cache: &Arc<dyn CachedPageData>) -> Result<()> {
        let state = cache
            .clone()
            .as_arc_any()
            .downcast::<FullZipCacheableState>()
            .map_err(|_| {
                Error::invalid_input_source(
                    "Cached full-zip page data has an unexpected type".into(),
                )
            })?;
        if !state.validated.load(Ordering::Relaxed) {
            state.validate(self)?;
        }
        self.cached_state = Some(state);
        Ok(())
    }

    fn schedule_ranges(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
    ) -> Result<Vec<PageLoadTask>> {
        self.schedule_ranges_with_context(ranges, io, Default::default())
    }

    fn schedule_ranges_with_context(
        &self,
        ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        context: super::PageSchedulingContext<'_>,
    ) -> Result<Vec<PageLoadTask>> {
        let tile_fill_budget = context.tile_fill_budget;
        if let Some(projection) = &self.structural_projection {
            return self.schedule_list_structure(ranges, io, projection.clone());
        }
        let row_alignment = self.shard_row_alignment(context);
        if let Some(rep_index) = self.rep_index {
            self.schedule_ranges_rep(
                ranges,
                io,
                rep_index,
                tile_fill_budget,
                false,
                /*allow_lazy_sharding=*/ true,
                row_alignment,
            )
        } else {
            self.schedule_ranges_simple(ranges, io, tile_fill_budget, false, row_alignment)
        }
    }
}

/// A decoder for full-zip encoded data when the data has a fixed-width
///
/// Here we need to unzip the control words from the values themselves and
/// then decompress the requested values.
///
/// We use a PerValueDecompressor because we will only be decompressing the
/// requested data.  This decoder / scheduler does not do any read amplification.
#[derive(Debug, Clone)]
struct FixedFullZipDecoder {
    rows_drained: u64,
    details: Arc<FullZipDecodeDetails>,
    data: VecDeque<LanceBuffer>,
    offset_in_current: usize,
    bytes_per_value: usize,
    total_bytes_per_value: usize,
    num_rows: u64,
}

impl FixedFullZipDecoder {
    fn slice_next_task(&mut self, num_rows: u64) -> Result<FullZipDecodeTaskItem> {
        debug_assert!(num_rows > 0);
        let cur_buf = self.data.front_mut().ok_or_else(|| {
            Error::corrupt_file_named(
                "fixed_full_zip",
                format!("page data ran out with {num_rows} row(s) left to decode"),
            )
        })?;
        let start = self.offset_in_current;
        if self.details.ctrl_word_parser.has_rep() {
            // This is a slightly slower path.  In order to figure out where to split we need to
            // examine the rep index so we can convert num_lists to num_rows
            let mut rows_started = 0;
            // We always need at least one value.  Now loop through until we have passed num_rows
            // values
            let mut num_items = 0;
            let bytes_per_word = self.details.bytes_per_word();
            while self.offset_in_current < cur_buf.len() {
                // The item walk is driven by the control words themselves, so a page that
                // disagrees with its own layout can step past the end of the buffer.  Check
                // before every read and every advance so that a malformed page is reported
                // instead of panicking in `slice_with_length`.
                let bytes_avail = cur_buf.len() - self.offset_in_current;
                if bytes_avail < bytes_per_word {
                    return Err(Error::corrupt_file_named(
                        "fixed_full_zip",
                        format!(
                            "truncated control word: {bytes_avail} byte(s) remain in the page \
                             buffer but a control word requires {bytes_per_word}"
                        ),
                    ));
                }
                let control = self.details.ctrl_word_parser.parse_desc(
                    &cur_buf[self.offset_in_current..],
                    self.details.max_rep,
                    self.details.max_visible_def,
                );
                if control.is_new_row {
                    if rows_started == num_rows {
                        break;
                    }
                    rows_started += 1;
                }
                num_items += 1;
                let bytes_in_item = if control.is_visible {
                    self.total_bytes_per_value
                } else {
                    bytes_per_word
                };
                if bytes_in_item > bytes_avail {
                    return Err(Error::corrupt_file_named(
                        "fixed_full_zip",
                        format!(
                            "truncated item: {bytes_avail} byte(s) remain in the page buffer at \
                             offset {} but the item requires {bytes_in_item}",
                            self.offset_in_current
                        ),
                    ));
                }
                self.offset_in_current += bytes_in_item;
            }

            let task_slice = cur_buf.slice_with_length(start, self.offset_in_current - start);
            if self.offset_in_current == cur_buf.len() {
                self.data.pop_front();
                self.offset_in_current = 0;
            }

            Ok(FullZipDecodeTaskItem {
                data: PerValueDataBlock::Fixed(FixedWidthDataBlock {
                    data: task_slice,
                    bits_per_value: self.bytes_per_value as u64 * 8,
                    num_values: num_items,
                    block_info: BlockInfo::new(),
                }),
                rows_in_buf: rows_started,
            })
        } else {
            // If there's no repetition we can calculate the slicing point by just multiplying
            // the number of rows by the total bytes per value
            let cur_buf = self.data.front_mut().unwrap();
            let bytes_avail = cur_buf.len() - self.offset_in_current;
            let offset_in_cur = self.offset_in_current;

            let bytes_needed = usize::try_from(num_rows)
                .ok()
                .and_then(|rows| rows.checked_mul(self.total_bytes_per_value))
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "Zipped byte range overflows for {num_rows} rows of {} bytes",
                        self.total_bytes_per_value
                    ))
                })?;
            let mut rows_taken = num_rows;
            let task_slice = if bytes_needed >= bytes_avail {
                self.offset_in_current = 0;
                rows_taken = bytes_avail as u64 / self.total_bytes_per_value as u64;
                self.data
                    .pop_front()
                    .unwrap()
                    .slice_with_length(offset_in_cur, bytes_avail)
            } else {
                self.offset_in_current += bytes_needed;
                cur_buf.slice_with_length(offset_in_cur, bytes_needed)
            };
            Ok(FullZipDecodeTaskItem {
                data: PerValueDataBlock::Fixed(FixedWidthDataBlock {
                    data: task_slice,
                    bits_per_value: self.bytes_per_value as u64 * 8,
                    num_values: rows_taken,
                    block_info: BlockInfo::new(),
                }),
                rows_in_buf: rows_taken,
            })
        }
    }

    /// Walks control words across the next `num_rows` logical rows without mutating
    /// cursor state, returning `(total_levels, visible_items)`.
    fn scan_repeated_counts(&self, num_rows: u64) -> Result<(u64, u64)> {
        let overflow = || Error::not_supported("Repeated zipped item count overflowed u64");
        let bytes_per_word = self.details.bytes_per_word();
        let mut rows_started = 0_u64;
        let mut total_levels = 0_u64;
        let mut visible_items = 0_u64;
        let mut offset = self.offset_in_current;
        for buf in &self.data {
            while offset < buf.len() {
                let bytes_avail = buf.len() - offset;
                if bytes_per_word > bytes_avail {
                    return Err(Error::corrupt_file_named(
                        "fixed_full_zip",
                        "truncated control word in decoded_bytes",
                    ));
                }
                let control = self.details.ctrl_word_parser.parse_desc(
                    &buf[offset..],
                    self.details.max_rep,
                    self.details.max_visible_def,
                );
                if control.is_new_row {
                    if rows_started == num_rows {
                        break;
                    }
                    rows_started += 1;
                }
                total_levels = total_levels.checked_add(1).ok_or_else(overflow)?;
                let bytes_in_item = if control.is_visible {
                    visible_items = visible_items.checked_add(1).ok_or_else(overflow)?;
                    self.total_bytes_per_value
                } else {
                    bytes_per_word
                };
                if bytes_in_item > bytes_avail {
                    return Err(Error::corrupt_file_named(
                        "fixed_full_zip",
                        "truncated item in decoded_bytes",
                    ));
                }
                offset += bytes_in_item;
            }
            if rows_started == num_rows {
                break;
            }
            offset = 0;
        }
        if rows_started < num_rows {
            return Err(Error::invalid_input(format!(
                "decoded_bytes requested {num_rows} rows, only {rows_started} available"
            )));
        }
        Ok((total_levels, visible_items))
    }
}

impl StructuralPageDecoder for FixedFullZipDecoder {
    fn decoded_bytes(&self, num_rows: u64) -> Result<u64> {
        if num_rows == 0 {
            return Ok(0);
        }
        if self.total_bytes_per_value == 0 {
            let PerValueDecompressor::Fixed(decompressor) = &self.details.value_decompressor else {
                return Err(Error::internal(
                    "FixedFullZipDecoder requires a fixed-width decompressor",
                ));
            };
            // Zero stored bytes per row can still materialize values (e.g. a
            // ConstantDecompressor or packed struct of constant children).
            return decompressor
                .decoded_size_bytes(num_rows)
                .or_else(|| {
                    let bits = decompressor.bits_per_value();
                    (bits > 0)
                        .then(|| {
                            num_rows
                                .checked_mul(bits)
                                .map(|total_bits| total_bits.div_ceil(8))
                        })
                        .flatten()
                })
                .ok_or_else(|| {
                    Error::not_supported(
                        "decoded_bytes: zero-width fixed full-zip decompressor does not report a reliable size"
                            .to_string(),
                    )
                });
        }
        let num_items = if self.details.ctrl_word_parser.has_rep() {
            self.scan_repeated_counts(num_rows)?.1
        } else {
            num_rows
        };
        let PerValueDecompressor::Fixed(decompressor) = &self.details.value_decompressor else {
            return Err(Error::internal(
                "FixedFullZipDecoder requires a fixed-width decompressor",
            ));
        };
        decompressor
            .decoded_size_bytes(num_items)
            .or_else(|| {
                let bits = decompressor.bits_per_value();
                (bits > 0)
                    .then(|| {
                        num_items
                            .checked_mul(bits)
                            .map(|total_bits| total_bits.div_ceil(8))
                    })
                    .flatten()
            })
            .ok_or_else(|| {
                Error::not_supported(
                    "decoded_bytes: fixed full-zip decompressor does not report a reliable size"
                        .to_string(),
                )
            })
    }

    fn all_null_size(&self, num_rows: u64) -> Result<Option<RepeatedSizeEstimate>> {
        if matches!(&self.details.value_decompressor, PerValueDecompressor::Fixed(codec) if codec.is_all_null())
        {
            self.decoded_repeated_bytes(num_rows, Some(0)).map(Some)
        } else {
            Ok(None)
        }
    }

    fn decoded_repeated_bytes(
        &self,
        num_rows: u64,
        bits_per_value: Option<u64>,
    ) -> Result<RepeatedSizeEstimate> {
        if num_rows == 0 {
            return Ok(RepeatedSizeEstimate::default());
        }
        if num_rows > self.num_rows.saturating_sub(self.rows_drained) {
            return Err(Error::invalid_input(format!(
                "Zipped planning requested {num_rows} rows with {} remaining",
                self.num_rows.saturating_sub(self.rows_drained)
            )));
        }
        let overflow = || Error::not_supported("Repeated zipped byte count overflowed u64");
        let mut max_items = 0_u64;
        let mut stored_bytes = 0_u64;
        if self.total_bytes_per_value == 0 {
            max_items = num_rows;
        } else {
            // Share the drain's checked control-word walk, but retain its cursor.
            let mut cursor = self.clone();
            let mut remaining = num_rows;
            while remaining != 0 {
                let task = cursor.slice_next_task(remaining)?;
                if task.rows_in_buf == 0 || task.rows_in_buf > remaining {
                    return Err(Error::corrupt_file_named(
                        "fixed_full_zip",
                        format!(
                            "planned buffer contains {} row starts for {remaining} remaining rows",
                            task.rows_in_buf
                        ),
                    ));
                }
                let PerValueDataBlock::Fixed(values) = &task.data else {
                    return Err(Error::internal(
                        "Fixed zipped planning received variable values",
                    ));
                };
                max_items = max_items
                    .checked_add(values.num_values)
                    .ok_or_else(overflow)?;
                stored_bytes = stored_bytes
                    .checked_add(task.data.data_size())
                    .ok_or_else(overflow)?;
                remaining -= task.rows_in_buf;
            }
        }
        let PerValueDecompressor::Fixed(decompressor) = &self.details.value_decompressor else {
            return Err(Error::internal(
                "Fixed zipped planning requires a fixed-width decompressor",
            ));
        };
        let decoded_bytes = decompressor
            .decoded_size_bound(max_items)
            .or_else(|| {
                bits_per_value
                    .and_then(|bits| max_items.checked_mul(bits).map(|bits| bits.div_ceil(8)))
            })
            .ok_or_else(|| {
                Error::not_supported("Fixed zipped decompressor has no decoded-size bound")
            })?;
        // Match the reservation selected by FixedFullZipDecodeTask. Control
        // words can suppress values, so its reservation count can be smaller
        // than max_items, which also includes empty/null markers.
        let reservation_items = if self.details.bytes_per_word() == 0 {
            num_rows
        } else {
            stored_bytes / self.total_bytes_per_value as u64
        };
        let reservation_bytes = decompressor
            .decoded_size_bytes(reservation_items)
            .or_else(|| stored_bytes.checked_mul(2))
            .ok_or_else(overflow)?;
        // Per-buffer growth can retain up to twice the decoded values in
        // addition to unused reservations. Zero-width requests account for
        // materialized values in the enclosing field, leaving one growth
        // allowance here. Other requests account for both allowances here.
        let growth_factor = if bits_per_value == Some(0) { 1 } else { 2 };
        let bytes = decoded_bytes
            .checked_mul(growth_factor)
            .and_then(|bytes| bytes.checked_add(reservation_bytes))
            .and_then(|bytes| {
                (self.details.def_meaning.len() as u64)
                    .checked_add(1)?
                    .checked_mul(64)?
                    .checked_add(bytes)
            })
            .ok_or_else(overflow)?;
        Ok(RepeatedSizeEstimate { bytes, max_items })
    }

    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn DecodePageTask>> {
        let rows_drained = self
            .rows_drained
            .checked_add(num_rows)
            .filter(|rows| *rows <= self.num_rows)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "Zipped drain of {num_rows} rows exceeds {} remaining rows",
                    self.num_rows.saturating_sub(self.rows_drained)
                ))
            })?;
        if self.total_bytes_per_value == 0 {
            self.rows_drained = rows_drained;
            // No bytes per row: constant-null page with no ctrl-word bytes.
            // The decompressor (ConstantDecompressor) ignores its input and returns AllNull.
            return Ok(Box::new(FixedFullZipDecodeTask {
                details: self.details.clone(),
                data: vec![FullZipDecodeTaskItem {
                    data: PerValueDataBlock::Fixed(FixedWidthDataBlock {
                        data: LanceBuffer::empty(),
                        bits_per_value: 0,
                        num_values: num_rows,
                        block_info: BlockInfo::new(),
                    }),
                    rows_in_buf: num_rows,
                }],
                bytes_per_value: 0,
                num_rows: num_rows as usize,
            }));
        }
        let mut task_data = Vec::with_capacity(self.data.len());
        let mut remaining = num_rows;
        while remaining > 0 {
            let task_item = self.slice_next_task(remaining)?;
            remaining -= task_item.rows_in_buf;
            task_data.push(task_item);
        }
        self.rows_drained = rows_drained;
        Ok(Box::new(FixedFullZipDecodeTask {
            details: self.details.clone(),
            data: task_data,
            bytes_per_value: self.bytes_per_value,
            num_rows: num_rows as usize,
        }))
    }

    fn num_rows(&self) -> u64 {
        self.num_rows
    }
}

#[derive(Debug)]
enum VariableFullZipRowIndex {
    /// No control words and no padding (`ControlWordParser::NIL`): every row is a single
    /// valid, visible item, so row `i` maps directly to offset `i` and byte offset `offsets[i]`.
    Flat,
    /// General case with repetition and/or definition control words, and NIL pages padded
    /// with a zero byte per value (see `FullZipDecodeDetails::is_padded`).
    Indexed {
        repdef_starts: Vec<usize>,
        data_starts: Vec<usize>,
        offset_starts: Vec<usize>,
        visible_item_counts: Vec<u64>,
        // The lookup tables never move into Arrow output.
        _reservation: Option<Box<dyn Debug + Send + Sync>>,
    },
}

impl VariableFullZipRowIndex {
    fn indexed(rows: u64, stats: Option<&dyn IoStatsRecorder>) -> Result<Self> {
        let overflow = || {
            Error::corrupt_file_named(
                "variable_full_zip",
                format!("row index size overflows for {rows} rows"),
            )
        };
        let entries = usize::try_from(rows)
            .ok()
            .and_then(|rows| rows.checked_add(1))
            .ok_or_else(overflow)?;
        let entry_bytes = 3 * size_of::<usize>() + size_of::<u64>();
        let bytes = entries.checked_mul(entry_bytes).ok_or_else(overflow)?;
        let reservation = stats.and_then(|stats| stats.reserve_intermediate(bytes as u64));
        Ok(Self::Indexed {
            repdef_starts: Vec::with_capacity(entries),
            data_starts: Vec::with_capacity(entries),
            offset_starts: Vec::with_capacity(entries),
            visible_item_counts: Vec::with_capacity(entries),
            _reservation: reservation,
        })
    }
}

/// A decoder for full-zip encoded data when the data has a variable-width
///
/// Here we need to unzip the control words AND lengths from the values and
/// then decompress the requested values.
#[derive(Debug)]
struct VariableFullZipDecoder {
    details: Arc<FullZipDecodeDetails>,
    decompressor: Arc<dyn VariablePerValueDecompressor>,
    data: LanceBuffer,
    offsets: LanceBuffer,
    rep: ScalarBuffer<u16>,
    def: ScalarBuffer<u16>,
    row_index: VariableFullZipRowIndex,
    /// True when `unzip` validated that `offsets` starts at `0`, is monotonically
    /// non-decreasing, and ends at `data.len()`, allowing a full-page `drain` to
    /// move `data` and `offsets` without rebasing or copying.
    full_page_zero_copy_valid: bool,
    bits_per_offset: u8,
    current_idx: usize,
    num_rows: u64,
}

/// Walk complete variable-width values using the decoder's control and length
/// parser. Try the legacy padded NIL layout only when its ordinary walk fails.
pub(super) fn inspect_fullzip_frames(
    layout: &metadata::FullZipLayout,
    buffers: &[(u64, u64)],
    page_rows: u64,
    ranges: &[Range<u64>],
    read: &impl Fn(Range<u64>) -> Result<Bytes>,
    mut visit: impl FnMut(&[u8]) -> Result<(u64, u64)>,
    check_caller: &impl Fn() -> Result<()>,
) -> Result<(u64, u64)> {
    use metadata::full_zip_layout::Details;
    let Some(Details::BitsPerOffset(bits @ (32 | 64))) = layout.details else {
        return Err(Error::corrupt_file_named(
            "full_zip_layout",
            "invalid variable length width",
        ));
    };
    if layout.bits_rep != 0 || layout.bits_def > 16 {
        return Err(Error::backpressure("cannot bound nested full-zip values"));
    }
    let parser = ControlWordParser::new(0, layout.bits_def as u8);
    let meanings = layout
        .layers
        .iter()
        .map(|layer| EncodingUtils::try_repdef_layer_to_def_interp(*layer))
        .collect::<Result<Vec<_>>>()?;
    let max_visible = max_visible_level(&meanings);
    let invalid_page =
        || Error::corrupt_file_named("variable_full_zip", "invalid flat page framing");
    let &(start, size) = buffers.first().ok_or_else(invalid_page)?;
    let mut total_decoded = 0u64;
    let mut max_workspace = 0u64;
    let mut inspect_one =
        |data: Bytes, expected_rows: u64, filter_ranges: Option<&[Range<u64>]>| -> Result<()> {
            let mut walk = |padded, measure| {
                let mut data = data.as_ref();
                let mut row = 0;
                let mut decoded = 0u64;
                let mut workspace = 0u64;
                let mut rep = Vec::new();
                let mut def = Vec::new();
                while !data.is_empty() {
                    check_caller()?;
                    if row >= expected_rows || (padded && data[0] != 0) {
                        return Err(invalid_page());
                    }
                    let (control_bytes, flags) = VariableFullZipDecoder::parse_control_word(
                        &parser,
                        data,
                        0,
                        max_visible,
                        &mut rep,
                        &mut def,
                    )?;
                    rep.clear();
                    def.clear();
                    data = &data[control_bytes + usize::from(padded)..];
                    if flags.is_visible && flags.is_valid_item {
                        let length = VariableFullZipDecoder::parse_length(data, bits as u8)?;
                        data = &data[bits as usize / 8..];
                        let length = usize::try_from(length).map_err(|_| invalid_page())?;
                        let value = data.get(..length).ok_or_else(invalid_page)?;
                        data = &data[length..];
                        let selected = match filter_ranges {
                            Some(filter) => filter.iter().any(|r| r.contains(&row)),
                            None => true,
                        };
                        if measure && selected {
                            let (bytes, scratch) = visit(value)?;
                            decoded = decoded.checked_add(bytes).ok_or_else(invalid_page)?;
                            workspace = workspace.max(scratch);
                        }
                    }
                    row += 1;
                }
                if row != expected_rows {
                    return Err(invalid_page());
                }
                Ok((decoded, workspace))
            };
            let (decoded, workspace) = if matches!(parser, ControlWordParser::NIL) {
                // A failed framing probe must not retry a budget or cancellation
                // error raised by inspecting an actual value.
                match walk(false, false) {
                    Ok(_) => walk(false, true),
                    Err(Error::CorruptFile { .. }) => walk(true, true),
                    Err(error) => Err(error),
                }?
            } else {
                walk(false, true)?
            };
            total_decoded = total_decoded
                .checked_add(decoded)
                .ok_or_else(invalid_page)?;
            max_workspace = max_workspace.max(workspace);
            Ok(())
        };

    if ranges == [0..page_rows] || buffers.get(1).is_none() {
        inspect_one(read(start..start + size)?, page_rows, Some(ranges))?;
    } else if let Some(&(index_start, index_size)) = buffers.get(1) {
        let entries = page_rows.checked_add(1).ok_or_else(invalid_page)?;
        let width = index_size / entries;
        if !matches!(width, 1 | 2 | 4 | 8) || index_size % entries != 0 {
            return Err(invalid_page());
        }
        for rows in ranges {
            if rows.start >= rows.end {
                continue;
            }
            if rows.end > page_rows {
                return Err(invalid_page());
            }
            let first_val_start = index_start
                .checked_add(rows.start.checked_mul(width).ok_or_else(invalid_page)?)
                .ok_or_else(invalid_page)?;
            let first_val_end = first_val_start
                .checked_add(width)
                .ok_or_else(invalid_page)?;
            let last_val_start = index_start
                .checked_add(rows.end.checked_mul(width).ok_or_else(invalid_page)?)
                .ok_or_else(invalid_page)?;
            let last_val_end = last_val_start.checked_add(width).ok_or_else(invalid_page)?;
            let start_val = FullZipScheduler::unpack_rep_offset(
                &read(first_val_start..first_val_end)?,
                width,
                "start",
            )?;
            let end_val = FullZipScheduler::unpack_rep_offset(
                &read(last_val_start..last_val_end)?,
                width,
                "end",
            )?;
            let byte_range =
                FullZipScheduler::checked_rep_byte_range(start_val, end_val, start, size)?;
            inspect_one(read(byte_range)?, rows.end - rows.start, None)?;
        }
    }
    Ok((total_decoded, max_workspace))
}

impl VariableFullZipDecoder {
    fn new(
        details: Arc<FullZipDecodeDetails>,
        data: VecDeque<LanceBuffer>,
        num_rows: u64,
        in_bits_per_length: u8,
        out_bits_per_offset: u8,
        stats: Option<&dyn IoStatsRecorder>,
    ) -> Result<Self> {
        let decompressor = match details.value_decompressor {
            PerValueDecompressor::Variable(ref d) => d.clone(),
            _ => unreachable!(),
        };

        assert_eq!(in_bits_per_length % 8, 0);
        assert!(out_bits_per_offset == 32 || out_bits_per_offset == 64);

        if !matches!(details.ctrl_word_parser, ControlWordParser::NIL) {
            return Self::try_new(
                details,
                decompressor,
                data,
                num_rows,
                in_bits_per_length,
                out_bits_per_offset,
                stats,
            );
        }
        // Writers before #9018 could put one zero byte before each value of a NIL page
        // (see `FullZipDecodeDetails::is_padded`). When the NIL walk fails, retry it with
        // that padding and use the result only if every value then lines up. A padded page
        // whose NIL walk happens to succeed is still read as NIL.
        Self::try_new(
            details.clone(),
            decompressor.clone(),
            data.clone(),
            num_rows,
            in_bits_per_length,
            out_bits_per_offset,
            stats,
        )
        .or_else(|error| {
            let padded = FullZipDecodeDetails {
                is_padded: true,
                ..details.as_ref().clone()
            };
            Self::try_new(
                Arc::new(padded),
                decompressor,
                data,
                num_rows,
                in_bits_per_length,
                out_bits_per_offset,
                stats,
            )
            .map_err(|_| error)
        })
    }

    fn try_new(
        details: Arc<FullZipDecodeDetails>,
        decompressor: Arc<dyn VariablePerValueDecompressor>,
        data: VecDeque<LanceBuffer>,
        num_rows: u64,
        in_bits_per_length: u8,
        out_bits_per_offset: u8,
        stats: Option<&dyn IoStatsRecorder>,
    ) -> Result<Self> {
        debug_assert!(
            !details.is_padded || matches!(details.ctrl_word_parser, ControlWordParser::NIL),
            "only NIL control-word pages can be padded"
        );
        // A padded NIL page takes the indexed walk, which skips the padding byte with
        // each control word.
        let is_flat =
            matches!(details.ctrl_word_parser, ControlWordParser::NIL) && !details.is_padded;
        let row_index = if is_flat {
            VariableFullZipRowIndex::Flat
        } else {
            VariableFullZipRowIndex::indexed(num_rows, stats)?
        };

        let mut decoder = Self {
            details,
            decompressor,
            data: LanceBuffer::empty(),
            offsets: LanceBuffer::empty(),
            rep: LanceBuffer::empty().borrow_to_typed_slice(),
            def: LanceBuffer::empty().borrow_to_typed_slice(),
            row_index,
            full_page_zero_copy_valid: false,
            bits_per_offset: out_bits_per_offset,
            current_idx: 0,
            num_rows,
        };

        // There's no great time to do this and this is the least worst time.  If we don't unzip then
        // we can't slice the data during the decode phase.  This is because we need the offsets to be
        // unpacked to know where the values start and end.
        //
        // We don't want to unzip on the decode thread because that is a single-threaded path
        // We don't want to unzip on the scheduling thread because that is a single-threaded path
        //
        // Fortunately, we know variable length data will always be read indirectly and so we can do it
        // here, which should be on the indirect thread.  The primary disadvantage to doing it here is that
        // we load all the data into memory and then throw it away only to load it all into memory again during
        // the decode.
        //
        // There are some alternatives to investigate:
        //   - Instead of just reading the beginning and end of the rep index we could read the entire
        //     range in between.  This will give us the break points that we need for slicing and won't increase
        //     the number of IOPs but it will mean we are doing more total I/O and we need to load the rep index
        //     even when doing a full scan.
        //   - We could force each decode task to do a full unzip of all the data.  Each decode task now
        //     has to do more work but the work is all fused.
        //   - We could just try doing this work on the decode thread and see if it is a problem.
        decoder.unzip(data, in_bits_per_length, out_bits_per_offset, num_rows)?;

        Ok(decoder)
    }

    fn slice_batch_data_and_rebase_offsets_typed<T>(
        data: &LanceBuffer,
        offsets: &LanceBuffer,
    ) -> Result<(LanceBuffer, LanceBuffer)>
    where
        T: arrow_buffer::ArrowNativeType
            + Copy
            + PartialOrd
            + std::ops::Sub<Output = T>
            + std::fmt::Display
            + TryInto<usize>,
    {
        let offsets_slice = offsets.borrow_to_typed_slice::<T>();
        let offsets_slice = offsets_slice.as_ref();
        if offsets_slice.is_empty() {
            return Err(Error::internal(
                "Variable offsets cannot be empty".to_string(),
            ));
        }

        let base = offsets_slice[0];
        let end = *offsets_slice.last().unwrap();
        if end < base {
            return Err(Error::internal(format!(
                "Invalid variable offsets: end ({end}) is less than base ({base})"
            )));
        }

        let data_start = base.try_into().map_err(|_| {
            Error::internal(format!("Variable offset ({base}) does not fit into usize"))
        })?;
        let data_end = end.try_into().map_err(|_| {
            Error::internal(format!("Variable offset ({end}) does not fit into usize"))
        })?;
        if data_end > data.len() {
            return Err(Error::internal(format!(
                "Invalid variable offsets: end ({data_end}) exceeds data len ({})",
                data.len()
            )));
        }

        let mut rebased_offsets = Vec::with_capacity(offsets_slice.len());
        for &offset in offsets_slice {
            if offset < base {
                return Err(Error::internal(format!(
                    "Invalid variable offsets: offset ({offset}) is less than base ({base})"
                )));
            }
            rebased_offsets.push(offset - base);
        }

        let sliced_data = data.slice_with_length(data_start, data_end - data_start);
        let rebased_offsets = LanceBuffer::reinterpret_vec(rebased_offsets);
        Ok((sliced_data, rebased_offsets))
    }

    fn slice_batch_data_and_rebase_offsets(
        data: &LanceBuffer,
        offsets: &LanceBuffer,
        bits_per_offset: u8,
    ) -> Result<(LanceBuffer, LanceBuffer)> {
        match bits_per_offset {
            32 => Self::slice_batch_data_and_rebase_offsets_typed::<u32>(data, offsets),
            64 => Self::slice_batch_data_and_rebase_offsets_typed::<u64>(data, offsets),
            _ => Err(Error::internal(format!(
                "Unsupported bits_per_offset={bits_per_offset}"
            ))),
        }
    }

    /// Reads a single length prefix from the front of `data`.
    ///
    /// The bytes come from the file. A page whose item walk ends with a partial
    /// trailing item leaves fewer than `bits_per_offset / 8` bytes here, so this
    /// is bounds checked and reports a corrupt file rather than reading past the
    /// end of the buffer.
    fn parse_length(data: &[u8], bits_per_offset: u8) -> Result<u64> {
        let width = bits_per_offset as usize / 8;
        if data.len() < width {
            return Err(Error::corrupt_file_named(
                "variable_full_zip",
                format!(
                    "truncated length prefix: {} byte(s) remain in the page buffer but a \
                     {}-bit length prefix requires {}",
                    data.len(),
                    bits_per_offset,
                    width
                ),
            ));
        }
        Ok(match bits_per_offset {
            8 => data[0] as u64,
            16 => u16::from_le_bytes(data[..2].try_into().unwrap()) as u64,
            32 => u32::from_le_bytes(data[..4].try_into().unwrap()) as u64,
            64 => u64::from_le_bytes(data[..8].try_into().unwrap()),
            _ => unreachable!(),
        })
    }

    fn parse_control_word(
        parser: &ControlWordParser,
        src: &[u8],
        max_rep: u16,
        max_visible_def: u16,
        dst_rep: &mut Vec<u16>,
        dst_def: &mut Vec<u16>,
    ) -> Result<(usize, crate::repdef::ControlWordDesc)> {
        let bytes_per_word = parser.bytes_per_word();
        if src.len() < bytes_per_word {
            return Err(Error::corrupt_file_named(
                "variable_full_zip",
                format!(
                    "truncated control word: {} byte(s) remain in the page buffer \
                     but a control word requires {bytes_per_word}",
                    src.len()
                ),
            ));
        }
        let desc = match *parser {
            ControlWordParser::BOTH8(shift, mask) => {
                let word = src[0];
                let rep = (word >> shift) as u16;
                let def = (word & mask as u8) as u16;
                dst_rep.push(rep);
                dst_def.push(def);
                crate::repdef::ControlWordDesc {
                    is_visible: def <= max_visible_def,
                    is_new_row: rep == max_rep,
                    is_valid_item: def == 0,
                }
            }
            ControlWordParser::BOTH16(shift, mask) => {
                let word = u16::from_le_bytes([src[0], src[1]]);
                let rep = word >> shift;
                let def = word & mask as u16;
                dst_rep.push(rep);
                dst_def.push(def);
                crate::repdef::ControlWordDesc {
                    is_visible: def <= max_visible_def,
                    is_new_row: rep == max_rep,
                    is_valid_item: def == 0,
                }
            }
            ControlWordParser::BOTH32(shift, mask) => {
                let word = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                let rep = (word >> shift) as u16;
                let def = (word & mask) as u16;
                dst_rep.push(rep);
                dst_def.push(def);
                crate::repdef::ControlWordDesc {
                    is_visible: def <= max_visible_def,
                    is_new_row: rep == max_rep,
                    is_valid_item: def == 0,
                }
            }
            ControlWordParser::REP8 => {
                let rep = src[0] as u16;
                dst_rep.push(rep);
                crate::repdef::ControlWordDesc {
                    is_new_row: rep == max_rep,
                    is_visible: true,
                    is_valid_item: true,
                }
            }
            ControlWordParser::REP16 => {
                let rep = u16::from_le_bytes([src[0], src[1]]);
                dst_rep.push(rep);
                crate::repdef::ControlWordDesc {
                    is_new_row: rep == max_rep,
                    is_visible: true,
                    is_valid_item: true,
                }
            }
            ControlWordParser::REP32 => {
                let rep = u32::from_le_bytes([src[0], src[1], src[2], src[3]]) as u16;
                dst_rep.push(rep);
                crate::repdef::ControlWordDesc {
                    is_new_row: rep == max_rep,
                    is_visible: true,
                    is_valid_item: true,
                }
            }
            ControlWordParser::DEF8 => {
                let def = src[0] as u16;
                dst_def.push(def);
                crate::repdef::ControlWordDesc {
                    is_new_row: true,
                    is_visible: def <= max_visible_def,
                    is_valid_item: def == 0,
                }
            }
            ControlWordParser::DEF16 => {
                let def = u16::from_le_bytes([src[0], src[1]]);
                dst_def.push(def);
                crate::repdef::ControlWordDesc {
                    is_new_row: true,
                    is_visible: def <= max_visible_def,
                    is_valid_item: def == 0,
                }
            }
            ControlWordParser::DEF32 => {
                let def = u32::from_le_bytes([src[0], src[1], src[2], src[3]]) as u16;
                dst_def.push(def);
                crate::repdef::ControlWordDesc {
                    is_new_row: true,
                    is_visible: def <= max_visible_def,
                    is_valid_item: def == 0,
                }
            }
            ControlWordParser::NIL => crate::repdef::ControlWordDesc {
                is_new_row: true,
                is_visible: true,
                is_valid_item: true,
            },
        };
        Ok((bytes_per_word, desc))
    }

    fn unzip(
        &mut self,
        data: VecDeque<LanceBuffer>,
        in_bits_per_length: u8,
        out_bits_per_offset: u8,
        num_rows: u64,
    ) -> Result<()> {
        let expected_rows = usize::try_from(num_rows).map_err(|_| {
            Error::corrupt_file_named(
                "variable_full_zip",
                format!("page row count {num_rows} overflows the row index"),
            )
        })?;
        let expected_starts = expected_rows.checked_add(1).ok_or_else(|| {
            Error::corrupt_file_named(
                "variable_full_zip",
                format!("page row count {num_rows} overflows the row index"),
            )
        })?;

        let bytes_per_offset = out_bits_per_offset as usize / 8;
        let bytes_per_length = in_bits_per_length as usize / 8;
        let bytes_lengths = bytes_per_length.saturating_mul(expected_rows);
        let bytes_cw = self.details.bytes_per_word().saturating_mul(expected_rows);
        let bytes_data = data
            .iter()
            .fold(0usize, |total, buffer| total.saturating_add(buffer.len()));
        // This overcounts since bytes_lengths and bytes_cw are undercounts
        // It can also undercount if there are invisible items (hence the saturating_sub).
        // A malformed page can make the control-word size exceed the payload, so both
        // subtractions saturate instead of underflowing into a huge allocation.
        let mut unzipped_data = Vec::with_capacity(
            bytes_data
                .saturating_sub(bytes_cw)
                .saturating_sub(bytes_lengths),
        );

        let mut current_offset = 0_u64;

        if matches!(self.row_index, VariableFullZipRowIndex::Flat) {
            let mut rows_seen = 0usize;
            match out_bits_per_offset {
                32 => {
                    let mut offsets = Vec::with_capacity(expected_starts);
                    for databuf in data {
                        let mut databuf = databuf.as_ref();
                        while !databuf.is_empty() {
                            let length = Self::parse_length(databuf, in_bits_per_length)?;
                            offsets.push(current_offset as u32);
                            databuf = &databuf[bytes_per_length..];
                            if length as usize > databuf.len() {
                                return Err(Error::corrupt_file_named(
                                    "variable_full_zip",
                                    format!(
                                        "item length {} exceeds the {} byte(s) remaining in the \
                                         page buffer",
                                        length,
                                        databuf.len()
                                    ),
                                ));
                            }
                            unzipped_data.extend_from_slice(&databuf[..length as usize]);
                            databuf = &databuf[length as usize..];
                            current_offset += length;
                            rows_seen += 1;
                        }
                    }
                    if rows_seen != expected_rows {
                        return Err(Error::corrupt_file_named(
                            "variable_full_zip",
                            format!(
                                "page declares {num_rows} rows but the zipped data contains {rows_seen} row starts"
                            ),
                        ));
                    }
                    offsets.push(current_offset as u32);
                    self.offsets = LanceBuffer::reinterpret_vec(offsets);
                    self.full_page_zero_copy_valid = current_offset <= u32::MAX as u64;
                }
                64 => {
                    let mut offsets = Vec::with_capacity(expected_starts);
                    for databuf in data {
                        let mut databuf = databuf.as_ref();
                        while !databuf.is_empty() {
                            let length = Self::parse_length(databuf, in_bits_per_length)?;
                            offsets.push(current_offset);
                            databuf = &databuf[bytes_per_length..];
                            if length as usize > databuf.len() {
                                return Err(Error::corrupt_file_named(
                                    "variable_full_zip",
                                    format!(
                                        "item length {} exceeds the {} byte(s) remaining in the \
                                         page buffer",
                                        length,
                                        databuf.len()
                                    ),
                                ));
                            }
                            unzipped_data.extend_from_slice(&databuf[..length as usize]);
                            databuf = &databuf[length as usize..];
                            current_offset += length;
                            rows_seen += 1;
                        }
                    }
                    if rows_seen != expected_rows {
                        return Err(Error::corrupt_file_named(
                            "variable_full_zip",
                            format!(
                                "page declares {num_rows} rows but the zipped data contains {rows_seen} row starts"
                            ),
                        ));
                    }
                    offsets.push(current_offset);
                    self.offsets = LanceBuffer::reinterpret_vec(offsets);
                    self.full_page_zero_copy_valid = true;
                }
                _ => unreachable!(),
            }
            self.data = LanceBuffer::from(unzipped_data);
            return Ok(());
        }

        let VariableFullZipRowIndex::Indexed {
            repdef_starts,
            data_starts,
            offset_starts,
            visible_item_counts,
            ..
        } = &mut self.row_index
        else {
            unreachable!()
        };

        let parser = self.details.ctrl_word_parser;
        let max_rep = self.details.max_rep;
        let max_visible_def = self.details.max_visible_def;
        let is_padded = self.details.is_padded;
        let has_def = !matches!(
            parser,
            ControlWordParser::REP8
                | ControlWordParser::REP16
                | ControlWordParser::REP32
                | ControlWordParser::NIL
        );
        // This undercounts if there are lists, and skips allocation entirely when unused.
        let mut rep = if parser.has_rep() {
            Vec::with_capacity(expected_rows)
        } else {
            Vec::new()
        };
        let mut def = if has_def {
            Vec::with_capacity(expected_rows)
        } else {
            Vec::new()
        };

        let mut offsets_u32 = if out_bits_per_offset == 32 {
            Vec::with_capacity(expected_starts)
        } else {
            Vec::new()
        };
        let mut offsets_u64 = if out_bits_per_offset == 64 {
            Vec::with_capacity(expected_starts)
        } else {
            Vec::new()
        };

        let mut visible_item_count = 0_u64;
        for databuf in data {
            let mut databuf = databuf.as_ref();
            while !databuf.is_empty() {
                let data_start = unzipped_data.len();
                let offset_start = if out_bits_per_offset == 32 {
                    offsets_u32.len() * 4
                } else {
                    offsets_u64.len() * 8
                };
                let repdef_start = rep.len().max(def.len());
                if is_padded && databuf[0] != 0 {
                    return Err(Error::corrupt_file_named(
                        "variable_full_zip",
                        format!(
                            "padding byte {:#04x} before an item of a NIL control-word page is not zero",
                            databuf[0]
                        ),
                    ));
                }
                let (cw_bytes, ctrl_desc) = Self::parse_control_word(
                    &parser,
                    databuf,
                    max_rep,
                    max_visible_def,
                    &mut rep,
                    &mut def,
                )?;
                databuf = &databuf[cw_bytes + usize::from(is_padded)..];

                if ctrl_desc.is_new_row {
                    repdef_starts.push(repdef_start);
                    data_starts.push(data_start);
                    offset_starts.push(offset_start);
                    visible_item_counts.push(visible_item_count);
                }
                if ctrl_desc.is_visible {
                    visible_item_count += 1;
                    if out_bits_per_offset == 32 {
                        offsets_u32.push(current_offset as u32);
                    } else {
                        offsets_u64.push(current_offset);
                    }
                    if ctrl_desc.is_valid_item {
                        let length = Self::parse_length(databuf, in_bits_per_length)?;
                        databuf = &databuf[bytes_per_length..];
                        if length as usize > databuf.len() {
                            return Err(Error::corrupt_file_named(
                                "variable_full_zip",
                                format!(
                                    "item length {} exceeds the {} byte(s) remaining in the \
                                     page buffer",
                                    length,
                                    databuf.len()
                                ),
                            ));
                        }
                        unzipped_data.extend_from_slice(&databuf[..length as usize]);
                        databuf = &databuf[length as usize..];
                        current_offset += length;
                    }
                }
            }
        }
        repdef_starts.push(rep.len().max(def.len()));
        data_starts.push(unzipped_data.len());
        offset_starts.push(if out_bits_per_offset == 32 {
            offsets_u32.len() * bytes_per_offset
        } else {
            offsets_u64.len() * bytes_per_offset
        });
        visible_item_counts.push(visible_item_count);
        if offset_starts.len() != expected_starts
            || repdef_starts.len() != expected_starts
            || data_starts.len() != expected_starts
            || visible_item_counts.len() != expected_starts
        {
            return Err(Error::corrupt_file_named(
                "variable_full_zip",
                format!(
                    "page declares {num_rows} rows but the zipped data contains {} row starts",
                    offset_starts.len().saturating_sub(1)
                ),
            ));
        }
        if out_bits_per_offset == 32 {
            offsets_u32.push(current_offset as u32);
            self.offsets = LanceBuffer::reinterpret_vec(offsets_u32);
            self.full_page_zero_copy_valid = current_offset <= u32::MAX as u64;
        } else {
            offsets_u64.push(current_offset);
            self.offsets = LanceBuffer::reinterpret_vec(offsets_u64);
            self.full_page_zero_copy_valid = true;
        }
        self.rep = ScalarBuffer::from(rep);
        self.def = ScalarBuffer::from(def);
        self.data = LanceBuffer::from(unzipped_data);
        Ok(())
    }
}

impl StructuralPageDecoder for VariableFullZipDecoder {
    fn decoded_repeated_bytes(
        &self,
        num_rows: u64,
        _bits_per_value: Option<u64>,
    ) -> Result<RepeatedSizeEstimate> {
        if num_rows == 0 {
            return Ok(RepeatedSizeEstimate::default());
        }
        // Validate the requested selection before indexing its loaded structure.
        let decoded_bytes = self.decoded_bytes(num_rows)?;
        let end = self
            .current_idx
            .checked_add(usize::try_from(num_rows).map_err(|_| {
                Error::not_supported("Repeated zipped row count does not fit usize")
            })?)
            .ok_or_else(|| Error::not_supported("Repeated zipped row range overflowed usize"))?;
        let max_items = match &self.row_index {
            VariableFullZipRowIndex::Flat => num_rows,
            VariableFullZipRowIndex::Indexed { repdef_starts, .. } => {
                let start = *repdef_starts.get(self.current_idx).ok_or_else(|| {
                    Error::corrupt_file_named(
                        "variable_full_zip",
                        "missing repeated start position",
                    )
                })?;
                let end = *repdef_starts.get(end).ok_or_else(|| {
                    Error::corrupt_file_named("variable_full_zip", "missing repeated end position")
                })?;
                end.checked_sub(start).ok_or_else(|| {
                    Error::corrupt_file_named("variable_full_zip", "reversed repeated positions")
                })? as u64
            }
        };
        // Restoring null slots may allocate offsets absent from the value plane.
        // Include builder growth and per-layer bitmap rounding as well.
        let overflow = || Error::not_supported("Repeated variable zipped bytes overflowed u64");
        let offsets = max_items
            .checked_add(1)
            .and_then(|items| items.checked_mul(u64::from(self.bits_per_offset / 8)))
            .ok_or_else(overflow)?;
        let bytes = decoded_bytes
            .checked_add(offsets)
            .and_then(|bytes| bytes.checked_mul(2))
            .and_then(|bytes| {
                (self.details.def_meaning.len() as u64)
                    .checked_add(2)?
                    .checked_mul(64)?
                    .checked_add(bytes)
            })
            .ok_or_else(overflow)?;
        Ok(RepeatedSizeEstimate { bytes, max_items })
    }

    fn decoded_bytes(&self, num_rows: u64) -> Result<u64> {
        if num_rows == 0 {
            return Ok(0);
        }

        let start = self.current_idx;
        let end = usize::try_from(
            u64::try_from(start)
                .map_err(|_| {
                    Error::corrupt_file_named(
                        "variable_full_zip",
                        "decoder row index does not fit u64",
                    )
                })?
                .checked_add(num_rows)
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        "variable_full_zip",
                        "decoded byte planning row range overflowed u64",
                    )
                })?,
        )
        .map_err(|_| {
            Error::corrupt_file_named(
                "variable_full_zip",
                "decoded byte planning row range does not fit usize",
            )
        })?;

        let bytes_per_offset = usize::from(self.bits_per_offset / 8);
        let (data_start, data_end, offset_start, offset_end) = match &self.row_index {
            VariableFullZipRowIndex::Flat => {
                let total_starts = (self.num_rows as usize).saturating_add(1);
                if end >= total_starts || start >= total_starts {
                    return Err(Error::corrupt_file_named(
                        "variable_full_zip",
                        format!(
                            "decoded byte planning requested rows {start}..{end}, but the page has {total_starts} data starts and {total_starts} offset starts"
                        ),
                    ));
                }
                let offset_start = start.checked_mul(bytes_per_offset).ok_or_else(|| {
                    Error::corrupt_file_named(
                        "variable_full_zip",
                        "decoded byte planning offset range overflowed usize",
                    )
                })?;
                let offset_end = end
                    .checked_add(1)
                    .and_then(|e| e.checked_mul(bytes_per_offset))
                    .ok_or_else(|| {
                        Error::corrupt_file_named(
                            "variable_full_zip",
                            "decoded byte planning offset range overflowed usize",
                        )
                    })?;
                let (data_start, data_end) = match self.bits_per_offset {
                    32 => {
                        let offs = self.offsets.borrow_to_typed_view::<u32>();
                        (offs[start] as usize, offs[end] as usize)
                    }
                    64 => {
                        let offs = self.offsets.borrow_to_typed_view::<u64>();
                        (
                            usize::try_from(offs[start]).map_err(|_| {
                                Error::corrupt_file_named(
                                    "variable_full_zip",
                                    "decoded byte planning data offset does not fit usize",
                                )
                            })?,
                            usize::try_from(offs[end]).map_err(|_| {
                                Error::corrupt_file_named(
                                    "variable_full_zip",
                                    "decoded byte planning data offset does not fit usize",
                                )
                            })?,
                        )
                    }
                    _ => unreachable!(),
                };
                (data_start, data_end, offset_start, offset_end)
            }
            VariableFullZipRowIndex::Indexed {
                data_starts,
                offset_starts,
                ..
            } => {
                if end >= data_starts.len()
                    || end >= offset_starts.len()
                    || start >= data_starts.len()
                    || start >= offset_starts.len()
                {
                    return Err(Error::corrupt_file_named(
                        "variable_full_zip",
                        format!(
                            "decoded byte planning requested rows {start}..{end}, but the page has {} data starts and {} offset starts",
                            data_starts.len(),
                            offset_starts.len()
                        ),
                    ));
                }
                let offset_start = offset_starts[start];
                let offset_end = offset_starts[end]
                    .checked_add(bytes_per_offset)
                    .ok_or_else(|| {
                        Error::corrupt_file_named(
                            "variable_full_zip",
                            "decoded byte planning offset range overflowed usize",
                        )
                    })?;
                (
                    data_starts[start],
                    data_starts[end],
                    offset_start,
                    offset_end,
                )
            }
        };

        let data_slice = self.data.as_ref().get(data_start..data_end).ok_or_else(|| {
            Error::corrupt_file_named(
                "variable_full_zip",
                format!(
                    "decoded byte planning data range {data_start}..{data_end} exceeds {} bytes",
                    self.data.len()
                ),
            )
        })?;

        let offsets_slice = self
            .offsets
            .as_ref()
            .get(offset_start..offset_end)
            .ok_or_else(|| {
                Error::corrupt_file_named(
                    "variable_full_zip",
                    format!(
                        "decoded byte planning offset range {offset_start}..{offset_end} exceeds {} bytes",
                        self.offsets.len()
                    ),
                )
            })?;
        let offset_bytes =
            u64::try_from(offset_end.checked_sub(offset_start).ok_or_else(|| {
                Error::corrupt_file_named(
                    "variable_full_zip",
                    "decoded byte planning selected reversed offset starts",
                )
            })?)
            .map_err(|_| {
                Error::corrupt_file_named(
                    "variable_full_zip",
                    "decoded offset byte count does not fit u64",
                )
            })?;

        let value_bytes = self
            .decompressor
            .decompressed_size(data_slice, offsets_slice, self.bits_per_offset)
            .ok_or_else(|| {
                Error::not_supported(
                    "decoded_bytes: value decompressor does not report a reliable size".to_string(),
                )
            })?;
        value_bytes.checked_add(offset_bytes).ok_or_else(|| {
            Error::not_supported(
                "decoded_bytes: variable full-zip byte count overflowed u64".to_string(),
            )
        })
    }

    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn DecodePageTask>> {
        let start = self.current_idx;
        let end = start + num_rows as usize;
        let bytes_per_offset = self.bits_per_offset as usize / 8;

        // Full-page drain fast path: `unzip` already built compact `data` starting at 0
        // and monotonic `offsets` starting at 0 and ending at `data.len()`, so transferring
        // ownership directly avoids both offset rebasing and copying the entire page payload.
        if start == 0 && end == self.num_rows as usize && self.full_page_zero_copy_valid {
            let data = std::mem::replace(&mut self.data, LanceBuffer::empty());
            let offsets = std::mem::replace(&mut self.offsets, LanceBuffer::empty());
            let empty_levels: ScalarBuffer<u16> = LanceBuffer::empty().borrow_to_typed_slice();
            let rep = std::mem::replace(&mut self.rep, empty_levels.clone());
            let def = std::mem::replace(&mut self.def, empty_levels);
            let num_visible_items = match &self.row_index {
                VariableFullZipRowIndex::Flat => self.num_rows,
                VariableFullZipRowIndex::Indexed {
                    visible_item_counts,
                    ..
                } => visible_item_counts[end] - visible_item_counts[0],
            };
            self.current_idx = end;
            return Ok(Box::new(VariableFullZipDecodeTask {
                details: self.details.clone(),
                decompressor: self.decompressor.clone(),
                data,
                offsets,
                bits_per_offset: self.bits_per_offset,
                num_visible_items,
                rep,
                def,
            }));
        }

        let (offset_start, offset_end, rep, def, num_visible_items) = match &self.row_index {
            VariableFullZipRowIndex::Flat => (
                start * bytes_per_offset,
                (end + 1) * bytes_per_offset,
                self.rep.clone(),
                self.def.clone(),
                num_rows,
            ),
            VariableFullZipRowIndex::Indexed {
                repdef_starts,
                offset_starts,
                visible_item_counts,
                ..
            } => {
                let offset_start = offset_starts[start];
                let offset_end = offset_starts[end] + bytes_per_offset;
                let repdef_start = repdef_starts[start];
                let repdef_end = repdef_starts[end];
                let rep = if self.rep.is_empty() {
                    self.rep.clone()
                } else {
                    self.rep.slice(repdef_start, repdef_end - repdef_start)
                };
                let def = if self.def.is_empty() {
                    self.def.clone()
                } else {
                    self.def.slice(repdef_start, repdef_end - repdef_start)
                };
                let num_visible_items = visible_item_counts[end] - visible_item_counts[start];
                (offset_start, offset_end, rep, def, num_visible_items)
            }
        };

        let offsets = self
            .offsets
            .slice_with_length(offset_start, offset_end - offset_start);
        // Keep each partial batch's variable data buffer bounded to the selected rows.
        let (data, offsets) =
            Self::slice_batch_data_and_rebase_offsets(&self.data, &offsets, self.bits_per_offset)?;
        // Copy into a compact buffer so each partial output batch owns only what it references,
        // unless the decompressor writes its output to new buffers anyway.
        let data = if self.decompressor.allocates_output() {
            data
        } else {
            LanceBuffer::copy_slice(&data)
        };

        self.current_idx = end;

        Ok(Box::new(VariableFullZipDecodeTask {
            details: self.details.clone(),
            decompressor: self.decompressor.clone(),
            data,
            offsets,
            bits_per_offset: self.bits_per_offset,
            num_visible_items,
            rep,
            def,
        }))
    }

    fn num_rows(&self) -> u64 {
        self.num_rows
    }
}

#[derive(Debug)]
struct VariableFullZipDecodeTask {
    details: Arc<FullZipDecodeDetails>,
    decompressor: Arc<dyn VariablePerValueDecompressor>,
    data: LanceBuffer,
    offsets: LanceBuffer,
    bits_per_offset: u8,
    num_visible_items: u64,
    rep: ScalarBuffer<u16>,
    def: ScalarBuffer<u16>,
}

impl VariableFullZipDecodeTask {
    fn into_parts(
        self,
    ) -> (
        Arc<dyn VariablePerValueDecompressor>,
        VariableWidthBlock,
        RepDefUnraveler,
    ) {
        let block = VariableWidthBlock {
            data: self.data,
            offsets: self.offsets,
            bits_per_offset: self.bits_per_offset,
            num_values: self.num_visible_items,
            block_info: BlockInfo::new(),
        };
        let rep = if self.rep.is_empty() {
            None
        } else {
            Some(self.rep.to_vec())
        };
        let def = if self.def.is_empty() {
            None
        } else {
            Some(self.def.to_vec())
        };
        let unraveler = RepDefUnraveler::new(
            rep,
            def,
            self.details.def_meaning.clone(),
            self.num_visible_items,
        );
        (self.decompressor, block, unraveler)
    }
}

impl DecodePageTask for VariableFullZipDecodeTask {
    fn decode(self: Box<Self>) -> Result<DecodedPage> {
        let (decompressor, block, repdef) = self.into_parts();
        Ok(DecodedPage {
            data: decompressor.decompress(block)?,
            repdef,
        })
    }

    fn variable_decode_plan(&self) -> Option<VariablePageDecodePlan> {
        let bytes_per_offset = match self.bits_per_offset {
            32 => 4_u64,
            64 => 8_u64,
            _ => return None,
        };
        let expected_offsets_bytes = self
            .num_visible_items
            .checked_add(1)?
            .checked_mul(bytes_per_offset)?;
        if self.offsets.len() as u64 != expected_offsets_bytes {
            return None;
        }
        Some(VariablePageDecodePlan {
            num_values: self.num_visible_items,
            decompressed_bytes: self.decompressor.appended_size(
                &self.data,
                &self.offsets,
                self.bits_per_offset,
            )?,
            bits_per_offset: self.bits_per_offset,
        })
    }

    fn decode_variable_into(
        self: Box<Self>,
        out_data: &mut Vec<u8>,
        out_offsets: &mut VariableWidthOffsets,
    ) -> Result<RepDefUnraveler> {
        let (decompressor, block, repdef) = self.into_parts();
        decompressor.decompress_into(block, out_data, out_offsets)?;
        Ok(repdef)
    }
}

#[derive(Debug)]
struct FullZipDecodeTaskItem {
    data: PerValueDataBlock,
    rows_in_buf: u64,
}

/// A task to unzip and decompress full-zip encoded data when that data
/// has a fixed-width.
#[derive(Debug)]
struct FixedFullZipDecodeTask {
    details: Arc<FullZipDecodeDetails>,
    data: Vec<FullZipDecodeTaskItem>,
    num_rows: usize,
    bytes_per_value: usize,
}

/// Alignment a custom-owned buffer needs to be reused as a decoded page without a copy.
/// Matches the alignment Lance gives the buffers it allocates itself.
const PAGE_ALIGNMENT: usize = 64;

/// Whether `buffer` can become a decoded page as it is, without retaining more than the
/// padding of an aligned read ([`MAX_READ_PADDING`]) beyond the page.
///
/// A custom owner can hide an allocation much larger than the bytes it shows, so a small
/// result could pin a large read. That cannot be read from the buffer: its capacity,
/// offset and reference count describe the view, not the allocation behind it. The reader
/// has to have registered that allocation (see [`lance_core::utils::allocation_extent`]).
/// A buffer in an unregistered custom allocation is never reused. This relaxes the exact
/// compactness of the standard-allocation path by the padding an aligned read cannot avoid.
fn is_compact_registered_buffer(buffer: &arrow_buffer::Buffer) -> bool {
    let start = buffer.as_ptr();
    if !(start as usize).is_multiple_of(PAGE_ALIGNMENT) {
        return false;
    }
    let Some(extent) = extent_containing(start) else {
        return false;
    };
    // The view must lie inside the allocation it was found in.
    let Some(view_end) = (start as usize).checked_add(buffer.len()) else {
        return false;
    };
    view_end <= extent.end() && extent.len - buffer.len() <= MAX_READ_PADDING
}

impl DecodePageTask for FixedFullZipDecodeTask {
    fn decode(self: Box<Self>) -> Result<DecodedPage> {
        let estimated_size_bytes = if self.details.bytes_per_word() == 0 {
            let PerValueDecompressor::Fixed(decompressor) = &self.details.value_decompressor else {
                return Err(Error::internal(
                    "FixedFullZipDecodeTask requires a fixed-width decompressor",
                ));
            };
            decompressor
                .decoded_size_bytes(self.num_rows as u64)
                .unwrap_or_else(|| {
                    self.data
                        .iter()
                        .map(|task_item| task_item.data.data_size())
                        .sum::<u64>()
                        * 2
                })
        } else {
            // Rep/def levels can only suppress values, so decoding every zipped
            // item bounds the output.
            let zipped_bytes = self
                .data
                .iter()
                .map(|task_item| task_item.data.data_size())
                .sum::<u64>();
            let num_items =
                zipped_bytes / (self.details.bytes_per_word() + self.bytes_per_value) as u64;
            match &self.details.value_decompressor {
                PerValueDecompressor::Fixed(decompressor) => {
                    decompressor.decoded_size_bytes(num_items)
                }
                _ => None,
            }
            .unwrap_or(zipped_bytes * 2)
        };
        let mut data_builder = DataBlockBuilder::with_capacity_estimate(estimated_size_bytes);

        if self.details.bytes_per_word() == 0 {
            let repdef = RepDefUnraveler::new(
                None,
                None,
                self.details.def_meaning.clone(),
                self.num_rows as u64,
            );
            let single = self.data.len() == 1;
            for task_item in self.data {
                let PerValueDataBlock::Fixed(mut fixed_data) = task_item.data else {
                    unreachable!()
                };
                let PerValueDecompressor::Fixed(decompressor) = &self.details.value_decompressor
                else {
                    unreachable!()
                };
                debug_assert_eq!(fixed_data.num_values, task_item.rows_in_buf);
                let mut reuse = false;
                if single && fixed_data.data.len() as u64 == estimated_size_bytes {
                    // Keep slices intact for the codec. Only probe ownership of
                    // a complete allocation, since custom owners can hide capacity.
                    let input = fixed_data.data.into_buffer();
                    fixed_data.data = if input.ptr_offset() == 0 && input.len() == input.capacity()
                    {
                        match input.into_mutable() {
                            Ok(buffer) => {
                                reuse = true;
                                arrow_buffer::Buffer::from(buffer).into()
                            }
                            Err(input) => {
                                // Arrow only converts standard allocations, so a custom
                                // allocation is copied into a fresh one by default. That
                                // costs page faults and a full pass over the data for an
                                // aligned direct-I/O read buffer. If the reader registered
                                // the allocation and it holds almost nothing but this page,
                                // the buffer can be the page as it is.
                                reuse = is_compact_registered_buffer(&input);
                                input.into()
                            }
                        }
                    } else {
                        input.into()
                    };
                }
                let data = decompressor.decompress(fixed_data, task_item.rows_in_buf)?;
                if reuse && data.num_values() == self.num_rows as u64 {
                    return Ok(DecodedPage { data, repdef });
                }
                data_builder.append(&data, 0..task_item.rows_in_buf)?;
            }

            Ok(DecodedPage {
                data: data_builder.finish(),
                repdef,
            })
        } else {
            // Slow path, unzipping needed
            let mut rep = Vec::with_capacity(self.num_rows);
            let mut def = Vec::with_capacity(self.num_rows);
            let mut num_visible_items: u64 = 0;

            for task_item in self.data.into_iter() {
                let PerValueDataBlock::Fixed(fixed_data) = task_item.data else {
                    unreachable!()
                };
                let mut buf_slice = fixed_data.data.as_ref();
                let num_values = fixed_data.num_values as usize;
                // We will be unzipping repdef in to `rep` and `def` and the
                // values into `values` (which contains the compressed values)
                let mut values = Vec::with_capacity(
                    fixed_data.data.len() - (self.details.bytes_per_word() * num_values),
                );
                let mut visible_items = 0;
                for _ in 0..num_values {
                    if self.details.is_padded && buf_slice[0] != 0 {
                        return Err(Error::corrupt_file_named(
                            "fixed_full_zip",
                            format!(
                                "padding byte {:#04x} before a value of a NIL control-word page is not zero",
                                buf_slice[0]
                            ),
                        ));
                    }
                    // Extract rep/def
                    self.details
                        .ctrl_word_parser
                        .parse(buf_slice, &mut rep, &mut def);
                    buf_slice = &buf_slice[self.details.bytes_per_word()..];

                    let is_visible = def
                        .last()
                        .map(|d| *d <= self.details.max_visible_def)
                        .unwrap_or(true);
                    if is_visible {
                        // Extract value
                        values.extend_from_slice(buf_slice[..self.bytes_per_value].as_ref());
                        buf_slice = &buf_slice[self.bytes_per_value..];
                        visible_items += 1;
                    }
                }

                // Finally, we decompress the values and add them to our output buffer
                let values_buf = LanceBuffer::from(values);
                let fixed_data = FixedWidthDataBlock {
                    bits_per_value: self.bytes_per_value as u64 * 8,
                    // The private task item has fresh, unused stats. Move them into the codec input.
                    block_info: fixed_data.block_info,
                    data: values_buf,
                    num_values: visible_items,
                };
                let PerValueDecompressor::Fixed(decompressor) = &self.details.value_decompressor
                else {
                    unreachable!()
                };
                let decompressed = decompressor.decompress(fixed_data, visible_items)?;
                data_builder.append(&decompressed, 0..visible_items)?;
                num_visible_items += visible_items;
            }

            let repetition = if rep.is_empty() { None } else { Some(rep) };
            let definition = if def.is_empty() { None } else { Some(def) };

            // Items, not rows: a list row spans any number of items and a null or
            // empty list spans none.
            let unraveler = RepDefUnraveler::new(
                repetition,
                definition,
                self.details.def_meaning.clone(),
                num_visible_items,
            );
            let data = data_builder.finish();

            Ok(DecodedPage {
                data,
                repdef: unraveler,
            })
        }
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
pub(super) mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_array::{
        Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, StringArray, UInt8Array,
        make_array,
    };
    use arrow_schema::{DataType, Field as ArrowField};
    use lance_core::utils::allocation_extent::{
        ExtentRegistration, MAX_READ_PADDING, register_extent,
    };

    use crate::buffer::LanceBuffer;
    use crate::compression::{
        DecompressionStrategy, FixedPerValueDecompressor, VariablePerValueDecompressor,
    };
    use crate::constants::{STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_MINIBLOCK};
    use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock};
    use crate::decoder::{
        DecodePageTask, LoadedPageShard, StructuralFieldDecoder, StructuralPageDecoder,
    };
    use crate::encodings::logical::primitive::fullzip::{PerValueCompressor, PerValueDataBlock};
    use crate::encodings::logical::primitive::{
        StructuralPageScheduler, StructuralPrimitiveFieldDecoder,
    };
    use crate::encodings::physical::binary::{VariableDecoder, VariableEncoder};
    use crate::encodings::physical::block::{
        CompressedBufferEncoder, CompressionConfig, CompressionScheme,
    };
    use crate::encodings::physical::constant::ConstantDecompressor;
    use crate::encodings::physical::fsst::FsstPerValueEncoder;
    #[cfg(feature = "zstd")]
    use crate::encodings::physical::general::FixedWidthGeneralPerValueCompressor;
    use crate::encodings::physical::value::{ValueDecompressor, ValueEncoder};
    use crate::format::metadata::compressive_encoding::Compression;
    use crate::repdef::{ControlWordParser, DefinitionInterpretation};
    use crate::testing::{TestCases, check_round_trip_encoding_of_data};
    use lance_core::Error;
    use lance_core::cache::LanceCache;
    use rstest::rstest;

    use super::{
        FixedFullZipDecodeTask, FixedFullZipDecoder, FullZipCacheableState, FullZipDecodeDetails,
        FullZipDecodeTaskItem, FullZipReadSource, FullZipRepIndexDetails, FullZipScheduler,
        PerValueDecompressor, VariableFullZipDecodeTask, VariableFullZipDecoder, ZippedCachePolicy,
        has_padded_fixed_control_words,
    };

    pub fn variable_bridge_raw_task(
        decompressor: Arc<dyn VariablePerValueDecompressor>,
        data: Vec<u8>,
        offsets: LanceBuffer,
        bits_per_offset: u8,
        num_visible_items: u64,
        def: Vec<u16>,
    ) -> Box<dyn DecodePageTask> {
        Box::new(VariableFullZipDecodeTask {
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Variable(decompressor.clone()),
                def_meaning: vec![DefinitionInterpretation::NullableItem].into(),
                ctrl_word_parser: ControlWordParser::new(0, 1),
                is_padded: false,
                max_rep: 0,
                max_visible_def: 1,
            }),
            decompressor,
            data: LanceBuffer::from(data),
            offsets,
            bits_per_offset,
            num_visible_items,
            rep: LanceBuffer::empty().borrow_to_typed_slice(),
            def: def.into(),
        })
    }

    pub fn variable_bridge_test_page(
        value: &str,
        bits_per_offset: u8,
        compression: Option<CompressionScheme>,
    ) -> Box<dyn DecodePageTask> {
        let mut data = Vec::new();
        let decompressor: Arc<dyn VariablePerValueDecompressor> = match compression {
            Some(scheme) => {
                let level = (scheme == CompressionScheme::Zstd).then_some(0);
                let compressor =
                    CompressedBufferEncoder::try_new(CompressionConfig::new(scheme, level))
                        .unwrap();
                compressor
                    .per_value_compress(value.as_bytes(), &[0, value.len() as u64], &mut data)
                    .unwrap();
                Arc::new(compressor)
            }
            None => {
                data.extend_from_slice(value.as_bytes());
                Arc::new(VariableDecoder::default())
            }
        };
        let end = data.len();
        let offsets = if bits_per_offset == 32 {
            LanceBuffer::reinterpret_vec(vec![0_u32, end as u32, end as u32, end as u32])
        } else {
            LanceBuffer::reinterpret_vec(vec![0_u64, end as u64, end as u64, end as u64])
        };
        variable_bridge_raw_task(
            decompressor,
            data,
            offsets,
            bits_per_offset,
            3,
            vec![0_u16, 1, 0],
        )
    }

    fn decode_fixed_fullzip_no_levels(
        decompressor: Arc<dyn FixedPerValueDecompressor>,
        data: Vec<FullZipDecodeTaskItem>,
        num_rows: usize,
        bytes_per_value: usize,
    ) -> DataBlock {
        Box::new(FixedFullZipDecodeTask {
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Fixed(decompressor),
                def_meaning: Arc::from([]),
                ctrl_word_parser: crate::repdef::ControlWordParser::new(0, 0),
                is_padded: false,
                max_rep: 0,
                max_visible_def: u16::MAX,
            }),
            data,
            num_rows,
            bytes_per_value,
        })
        .decode()
        .unwrap()
        .data
    }

    #[test]
    fn test_fsl_value_plane_stored_allocations() {
        #[derive(Debug)]
        struct MetadataOnly;
        impl FixedPerValueDecompressor for MetadataOnly {
            fn bits_per_value(&self) -> u64 {
                32
            }

            fn decompress(&self, _: FixedWidthDataBlock, _: u64) -> crate::Result<DataBlock> {
                panic!("allocation planning must not decompress values");
            }
        }
        let mut decoder = FixedFullZipDecoder {
            rows_drained: 0,
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Fixed(Arc::new(MetadataOnly)),
                def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
                ctrl_word_parser: ControlWordParser::new(0, 0),
                is_padded: false,
                max_rep: 0,
                max_visible_def: 0,
            }),
            data: [
                LanceBuffer::from(vec![0; 16]),
                LanceBuffer::from(vec![0; 12]),
            ]
            .into(),
            offset_in_current: 4,
            bytes_per_value: 4,
            total_bytes_per_value: 4,
            num_rows: 6,
        };
        assert_eq!(
            decoder.decoded_repeated_bytes(0, Some(0)).unwrap(),
            Default::default()
        );
        let error = decoder.decoded_repeated_bytes(1, None).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("decoded-size bound"));
        assert!(decoder.decoded_repeated_bytes(1, Some(32)).unwrap().bytes >= 4);
        for rows in [1, 3, 6, 1] {
            let estimate = decoder.decoded_repeated_bytes(rows, Some(0)).unwrap();
            assert!(estimate.bytes >= rows * 4);
            assert_eq!(estimate.max_items, rows);
        }
        assert_eq!(decoder.offset_in_current, 4);
        assert_eq!(decoder.data.len(), 2);
        let error = decoder
            .decoded_repeated_bytes(u64::MAX, Some(0))
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("6 remaining"));
        let error = decoder.decoded_repeated_bytes(7, Some(0)).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("6 remaining"));
        drop(decoder.drain(2).unwrap());
        assert!(decoder.decoded_repeated_bytes(4, Some(0)).unwrap().bytes >= 16);
        drop(decoder.drain(4).unwrap());
        assert_eq!(
            decoder.decoded_repeated_bytes(0, Some(0)).unwrap(),
            Default::default()
        );
        let error = decoder.decoded_repeated_bytes(1, Some(0)).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("0 remaining"));
    }

    #[test]
    fn zero_width_planning_respects_remaining_rows() {
        let mut decoder = FixedFullZipDecoder {
            rows_drained: 0,
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Fixed(Arc::new(
                    ConstantDecompressor::new(None),
                )),
                def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
                ctrl_word_parser: ControlWordParser::new(0, 0),
                is_padded: false,
                max_rep: 0,
                max_visible_def: 0,
            }),
            data: Default::default(),
            offset_in_current: 0,
            bytes_per_value: 0,
            total_bytes_per_value: 0,
            num_rows: 3,
        };
        assert_eq!(decoder.all_null_size(3).unwrap().unwrap().max_items, 3);
        assert!(matches!(
            decoder.decoded_repeated_bytes(4, None),
            Err(Error::InvalidInput { .. })
        ));
        decoder.drain(2).unwrap().decode().unwrap();
        assert_eq!(decoder.all_null_size(1).unwrap().unwrap().max_items, 1);
        assert!(matches!(
            decoder.decoded_repeated_bytes(2, None),
            Err(Error::InvalidInput { .. })
        ));
        decoder.drain(1).unwrap().decode().unwrap();
        assert_eq!(
            decoder.decoded_repeated_bytes(0, None).unwrap(),
            Default::default()
        );
        assert!(matches!(
            decoder.decoded_repeated_bytes(1, None),
            Err(Error::InvalidInput { .. })
        ));
    }

    #[test]
    fn test_fixed_fullzip_decoded_bytes_accounts_for_zero_width_constant_expansion() {
        use crate::encodings::physical::constant::TypedConstantPerValueDecompressor;

        let bound_const = TypedConstantPerValueDecompressor::try_new(
            Some(&DataType::FixedSizeBinary(257)),
            LanceBuffer::from(vec![0xAB; 257]),
        )
        .unwrap();
        let make_decoder = |decompressor: Arc<dyn FixedPerValueDecompressor>| FixedFullZipDecoder {
            rows_drained: 0,
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Fixed(decompressor),
                ctrl_word_parser: ControlWordParser::NIL,
                def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
                max_rep: 0,
                max_visible_def: 0,
                is_padded: false,
            }),
            data: std::collections::VecDeque::new(),
            offset_in_current: 0,
            bytes_per_value: 0,
            total_bytes_per_value: 0,
            num_rows: 100,
        };

        let bound_decoder = make_decoder(Arc::new(bound_const));
        assert_eq!(bound_decoder.decoded_bytes(0).unwrap(), 0);
        assert_eq!(bound_decoder.decoded_bytes(100).unwrap(), 100 * 257);

        let unbound_const =
            TypedConstantPerValueDecompressor::try_new(None, LanceBuffer::from(vec![0xAB; 257]))
                .unwrap();
        let unbound_decoder = make_decoder(Arc::new(unbound_const));
        assert!(matches!(
            unbound_decoder.decoded_bytes(100),
            Err(Error::NotSupported { .. })
        ));
    }

    #[rstest]
    #[case::multiple(None)]
    #[case::prefix(Some(0))]
    #[case::suffix(Some(4096))]
    fn test_fixed_fullzip_decode_preallocates_exact_output_size(#[case] start: Option<usize>) {
        #[derive(Debug)]
        struct IdentityFixedDecompressor;

        impl FixedPerValueDecompressor for IdentityFixedDecompressor {
            fn decompress(
                &self,
                data: FixedWidthDataBlock,
                num_rows: u64,
            ) -> crate::Result<DataBlock> {
                assert_eq!(data.num_values, num_rows);
                assert_eq!(data.data.len(), num_rows as usize * 4);
                assert!(data.data.iter().all(|&byte| byte == 7));
                Ok(DataBlock::FixedWidth(data))
            }

            fn bits_per_value(&self) -> u64 {
                32
            }

            fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
                num_values.checked_mul(4)
            }
        }

        let make_item = |num_rows: u64, data: LanceBuffer| FullZipDecodeTaskItem {
            data: PerValueDataBlock::Fixed(FixedWidthDataBlock {
                data,
                bits_per_value: 32,
                num_values: num_rows,
                block_info: BlockInfo::new(),
            }),
            rows_in_buf: num_rows,
        };

        let num_rows = 512;
        let expected_size = num_rows * 4;
        let items = if let Some(start) = start {
            let mut bytes = vec![0xff; expected_size + 4096];
            bytes[start..start + expected_size].fill(7);
            let slice = LanceBuffer::from(bytes).slice_with_length(start, expected_size);
            vec![make_item(num_rows as u64, slice)]
        } else {
            vec![
                make_item(128, LanceBuffer::from(vec![7; 128 * 4])),
                make_item(384, LanceBuffer::from(vec![7; 384 * 4])),
            ]
        };
        let decoded =
            decode_fixed_fullzip_no_levels(Arc::new(IdentityFixedDecompressor), items, num_rows, 4);
        let values = decoded.as_fixed_width_ref().unwrap();
        assert_eq!(values.data.len(), expected_size);
        assert_eq!(values.data.clone().into_buffer().capacity(), expected_size);
    }

    #[test]
    fn test_fixed_fullzip_decode_falls_back_when_output_size_is_not_exact() {
        #[derive(Debug)]
        struct FallbackFixedDecompressor;

        impl FixedPerValueDecompressor for FallbackFixedDecompressor {
            fn decompress(
                &self,
                data: FixedWidthDataBlock,
                num_rows: u64,
            ) -> crate::Result<DataBlock> {
                assert_eq!(data.num_values, num_rows);
                Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: LanceBuffer::from(vec![7_u8; num_rows as usize * 4]),
                    bits_per_value: 32,
                    num_values: num_rows,
                    block_info: BlockInfo::new(),
                }))
            }

            fn bits_per_value(&self) -> u64 {
                // This deliberately cannot be multiplied by num_rows. If FullZip treats
                // bits_per_value as an exact decoded-size estimate, decoding will fail.
                u64::MAX - 7
            }
        }

        let num_rows = 2;
        let decoded = decode_fixed_fullzip_no_levels(
            Arc::new(FallbackFixedDecompressor),
            vec![FullZipDecodeTaskItem {
                data: PerValueDataBlock::Fixed(FixedWidthDataBlock {
                    data: LanceBuffer::from(vec![0_u8; num_rows * 4]),
                    bits_per_value: 32,
                    num_values: num_rows as u64,
                    block_info: BlockInfo::new(),
                }),
                rows_in_buf: num_rows as u64,
            }],
            num_rows,
            4,
        );
        let values = decoded.as_fixed_width_ref().unwrap();
        assert_eq!(values.num_values, num_rows as u64);
        assert_eq!(values.data.len(), num_rows * 4);
    }

    /// Bytes at a chosen alignment, followed by `extra` bytes of hidden capacity.
    struct OffsetBacking {
        bytes: Vec<u8>,
        start: usize,
        len: usize,
    }

    impl OffsetBacking {
        fn new(data: &[u8], extra: usize, misalignment: usize) -> Self {
            let bytes = vec![0_u8; data.len() + extra + 128];
            let base = bytes.as_ptr() as usize;
            let start = (misalignment + 64 - base % 64) % 64;
            let mut backing = Self {
                bytes,
                start,
                len: data.len() + extra,
            };
            backing.bytes[start..start + data.len()].copy_from_slice(data);
            backing
        }

        fn region(&self) -> &[u8] {
            &self.bytes[self.start..self.start + self.len]
        }
    }

    struct SharedBacking {
        // Fields drop in declaration order. Unregister before the allocator can reuse the address.
        _registration: Option<ExtentRegistration>,
        backing: Arc<OffsetBacking>,
    }

    impl SharedBacking {
        fn new(backing: Arc<OffsetBacking>, registered: bool) -> Self {
            let region = backing.region();
            Self {
                _registration: registered.then(|| register_extent(region.as_ptr(), region.len())),
                backing,
            }
        }
    }

    impl AsRef<[u8]> for SharedBacking {
        fn as_ref(&self) -> &[u8] {
            self.backing.region()
        }
    }

    #[rstest]
    fn test_fixed_fullzip_real_fsl_reuses_only_compact_input(
        #[values(
            "owned",
            "shared",
            "custom",
            "registered",
            "registered_at_limit",
            "registered_over_limit",
            "registered_unaligned",
            "prefix",
            "suffix"
        )]
        ownership: &str,
        #[values(false, true)] packed: bool,
    ) {
        let num_rows = 64;
        let dimension = 32;
        let indices = 0..num_rows * dimension;
        let items: ArrayRef = if packed {
            Arc::new(BooleanArray::from_iter(indices.map(|i| Some(i % 3 == 0))))
        } else {
            Arc::new(Float32Array::from_iter_values(indices.map(|i| i as f32)))
        };
        let item_field = Arc::new(ArrowField::new("item", items.data_type().clone(), false));
        let sample = FixedSizeListArray::new(item_field, dimension as i32, items, None);

        let (data, compression) = PerValueCompressor::compress(
            &ValueEncoder::default(),
            DataBlock::from_array(sample.clone()),
        )
        .unwrap();
        let Compression::FixedSizeList(fsl) = compression.compression.unwrap() else {
            panic!("expected fixed-size-list compression");
        };
        let decompressor = ValueDecompressor::from_fsl(fsl.as_ref()).unwrap();
        let row_bytes = if packed {
            dimension / 8
        } else {
            dimension * size_of::<f32>()
        };
        let expected_size = num_rows * row_bytes;
        let PerValueDataBlock::Fixed(mut plane) = data else {
            panic!("expected fixed-width value plane");
        };
        let mut owner_alive: Option<Box<dyn Fn() -> bool>> = None;
        plane.data = match ownership {
            "owned" => plane.data.deep_copy(),
            "shared" => plane.data,
            "custom" => {
                let mut bytes = plane.data.to_vec();
                bytes.resize(expected_size + 4096, 0);
                let backing: Arc<[u8]> = bytes.into();
                let weak = Arc::downgrade(&backing);
                owner_alive = Some(Box::new(move || weak.upgrade().is_some()));
                // Slice before wrapping so Arrow cannot see the owner's extra capacity.
                let visible = bytes::Bytes::from_owner(backing).slice(..expected_size);
                let input = LanceBuffer::from_bytes(visible, 1);
                assert_eq!(input.clone().into_buffer().capacity(), expected_size);
                input
            }
            // Custom owners whose allocation the reader registered. Only a compact,
            // aligned one is reused.
            "registered"
            | "registered_at_limit"
            | "registered_over_limit"
            | "registered_unaligned" => {
                let misalignment = if ownership == "registered_unaligned" {
                    8
                } else {
                    0
                };
                let hidden = match ownership {
                    "registered_at_limit" => MAX_READ_PADDING,
                    "registered_over_limit" => MAX_READ_PADDING + 1,
                    _ => 4096,
                };
                let backing = Arc::new(OffsetBacking::new(&plane.data, hidden, misalignment));
                let weak = Arc::downgrade(&backing);
                owner_alive = Some(Box::new(move || weak.upgrade().is_some()));
                let visible = bytes::Bytes::from_owner(SharedBacking::new(backing, true))
                    .slice(..expected_size);
                let input = LanceBuffer::from_bytes(visible, 1);
                assert_eq!(input.clone().into_buffer().capacity(), expected_size);
                input
            }
            "prefix" | "suffix" => {
                let start = if ownership == "prefix" { 0 } else { 4096 };
                let mut bytes = vec![0; expected_size + 4096];
                bytes[start..start + expected_size].copy_from_slice(&plane.data);
                LanceBuffer::from(bytes).slice_with_length(start, expected_size)
            }
            _ => unreachable!(),
        };
        let alias = (ownership == "shared").then(|| plane.data.clone());
        let input = plane.data.as_ptr();
        let data = PerValueDataBlock::Fixed(plane);
        assert_eq!(
            FixedPerValueDecompressor::decoded_size_bytes(&decompressor, num_rows as u64),
            Some(expected_size as u64)
        );

        let decoded = decode_fixed_fullzip_no_levels(
            Arc::new(decompressor),
            vec![FullZipDecodeTaskItem {
                data,
                rows_in_buf: num_rows as u64,
            }],
            num_rows,
            row_bytes,
        );
        let fsl = decoded.as_fixed_size_list_ref().unwrap();
        let values = fsl.child.as_fixed_width_ref().unwrap();
        let reused = matches!(ownership, "owned" | "registered" | "registered_at_limit");
        assert_eq!(values.data.as_ptr() == input, reused);
        // A custom owner stays alive exactly when its allocation became the decoded page.
        assert!(owner_alive.is_none_or(|alive| alive() == reused));
        drop(alias);
        assert_eq!(values.data.len(), expected_size);
        assert_eq!(values.data.clone().into_buffer().capacity(), expected_size);

        let decoded_array = make_array(
            decoded
                .into_arrow(sample.data_type().clone(), true)
                .unwrap(),
        );
        assert_eq!(decoded_array.as_ref(), &sample);
    }

    // A slice of a much larger read must not keep that read alive, whether or not the
    // reader registered the allocation: the registered extent shows the waste.
    #[rstest]
    fn test_fullzip_custom_slice_releases_hidden_capacity(
        #[values(false, true)] registered: bool,
        #[values(false, true)] shared_bytes: bool,
    ) {
        let backing = Arc::new(OffsetBacking::new(&[7_u8; 8192], 64 * 1024 * 1024, 0));
        let owner = Arc::downgrade(&backing);
        let bytes = bytes::Bytes::from_owner(SharedBacking::new(backing, registered));
        let alias = shared_bytes.then(|| bytes.clone());
        // The I/O layer slices Bytes before LanceBuffer wraps it in Arrow.
        let input = LanceBuffer::from_bytes(bytes.slice(4096..8192), 1).into_buffer();
        drop(bytes);
        assert_eq!(input.capacity(), 4096);
        assert_eq!(input.as_ptr() as usize % 64, 0);
        let decoded = decode_fixed_fullzip_no_levels(
            Arc::new(ValueDecompressor::from_flat(
                &crate::format::metadata::Flat { bits_per_value: 8 },
            )),
            vec![FullZipDecodeTaskItem {
                data: PerValueDataBlock::Fixed(FixedWidthDataBlock {
                    data: input.into(),
                    bits_per_value: 8,
                    num_values: 4096,
                    block_info: BlockInfo::new(),
                }),
                rows_in_buf: 4096,
            }],
            4096,
            1,
        );
        drop(alias);
        assert_eq!(
            decoded.as_fixed_width_ref().unwrap().data.as_ref(),
            &[7_u8; 4096]
        );
        let retains_hidden_capacity = owner.upgrade().is_some();
        drop(decoded);
        assert!(owner.upgrade().is_none());
        assert!(
            !retains_hidden_capacity,
            "4 KiB decoded result retained a 64 MiB owner"
        );
    }

    #[test]
    fn test_fixed_fullzip_nullable_fsl_uses_fallback_end_to_end() {
        #[derive(Debug)]
        struct NullableFslDecompressor {
            inner: ValueDecompressor,
        }

        impl FixedPerValueDecompressor for NullableFslDecompressor {
            fn decompress(
                &self,
                data: FixedWidthDataBlock,
                num_rows: u64,
            ) -> crate::Result<DataBlock> {
                FixedPerValueDecompressor::decompress(&self.inner, data, num_rows)
            }

            fn bits_per_value(&self) -> u64 {
                // FullZip must not use this physical row width as an exact decoded-size
                // estimate for the nullable, multi-buffer Arrow output.
                u64::MAX - 7
            }

            fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
                FixedPerValueDecompressor::decoded_size_bytes(&self.inner, num_values)
            }
        }

        let num_rows = 64;
        let items = Arc::new(UInt8Array::from_iter(
            (0..num_rows).map(|value| (value % 3 != 0).then_some(value as u8)),
        ));
        let item_field = Arc::new(ArrowField::new("item", DataType::UInt8, true));
        let sample = FixedSizeListArray::new(item_field, 1, items, None);

        let (data, compression) = PerValueCompressor::compress(
            &ValueEncoder::default(),
            DataBlock::from_array(sample.clone()),
        )
        .unwrap();
        let Compression::FixedSizeList(fsl) = compression.compression.unwrap() else {
            panic!("expected fixed-size-list compression");
        };
        let decompressor = NullableFslDecompressor {
            inner: ValueDecompressor::from_fsl(fsl.as_ref()).unwrap(),
        };
        assert_eq!(
            FixedPerValueDecompressor::decoded_size_bytes(&decompressor, num_rows as u64),
            None
        );

        let decoded = decode_fixed_fullzip_no_levels(
            Arc::new(decompressor),
            vec![FullZipDecodeTaskItem {
                data,
                rows_in_buf: num_rows as u64,
            }],
            num_rows,
            2,
        );
        let decoded_array = make_array(
            decoded
                .into_arrow(sample.data_type().clone(), true)
                .unwrap(),
        );
        assert_eq!(decoded_array.as_ref(), &sample);
    }

    #[test]
    fn test_slice_batch_data_and_rebase_offsets_u32() {
        let data = LanceBuffer::copy_slice(b"0123456789abcdefghij");
        let offsets = LanceBuffer::reinterpret_vec(vec![6_u32, 8_u32, 8_u32, 12_u32]);

        let (sliced_data, normalized_offsets) =
            VariableFullZipDecoder::slice_batch_data_and_rebase_offsets(&data, &offsets, 32)
                .unwrap();

        assert_eq!(sliced_data.as_ref(), b"6789ab");
        let normalized = normalized_offsets.borrow_to_typed_slice::<u32>();
        assert_eq!(normalized.as_ref(), &[0, 2, 2, 6]);
    }

    #[test]
    fn test_slice_batch_data_and_rebase_offsets_u64() {
        let data = LanceBuffer::copy_slice(b"abcdefghijklmnopqrstuvwxyz");
        let offsets = LanceBuffer::reinterpret_vec(vec![10_u64, 12_u64, 16_u64, 20_u64]);

        let (sliced_data, normalized_offsets) =
            VariableFullZipDecoder::slice_batch_data_and_rebase_offsets(&data, &offsets, 64)
                .unwrap();

        assert_eq!(sliced_data.as_ref(), b"klmnopqrst");
        let normalized = normalized_offsets.borrow_to_typed_slice::<u64>();
        assert_eq!(normalized.as_ref(), &[0, 2, 6, 10]);
    }

    #[test]
    fn test_slice_batch_data_and_rebase_offsets_rejects_invalid_offsets() {
        let data = LanceBuffer::copy_slice(b"abcd");
        let offsets = LanceBuffer::reinterpret_vec(vec![3_u32, 2_u32]);

        let err = VariableFullZipDecoder::slice_batch_data_and_rebase_offsets(&data, &offsets, 32)
            .expect_err("offset end before start should error");
        assert!(err.to_string().contains("less than base"));
    }

    #[tokio::test]
    async fn test_fullzip_initialize_is_lazy() {
        use futures::{FutureExt, future::BoxFuture};
        use std::ops::Range;
        use std::sync::Mutex;

        #[derive(Debug, Clone)]
        struct RecordingScheduler {
            data: bytes::Bytes,
            requests: Arc<Mutex<Vec<Vec<Range<u64>>>>>,
        }

        impl RecordingScheduler {
            fn new(data: bytes::Bytes) -> Self {
                Self {
                    data,
                    requests: Arc::new(Mutex::new(Vec::new())),
                }
            }

            fn requests(&self) -> Vec<Vec<Range<u64>>> {
                self.requests.lock().unwrap().clone()
            }
        }

        impl crate::EncodingsIo for RecordingScheduler {
            fn submit_request(
                &self,
                ranges: Vec<Range<u64>>,
                _priority: u64,
            ) -> BoxFuture<'static, crate::Result<Vec<bytes::Bytes>>> {
                self.requests.lock().unwrap().push(ranges.clone());
                let data = ranges
                    .into_iter()
                    .map(|range| self.data.slice(range.start as usize..range.end as usize))
                    .collect::<Vec<_>>();
                std::future::ready(Ok(data)).boxed()
            }
        }

        #[derive(Debug)]
        struct TestFixedDecompressor;

        impl FixedPerValueDecompressor for TestFixedDecompressor {
            fn decompress(
                &self,
                _data: FixedWidthDataBlock,
                _num_rows: u64,
            ) -> crate::Result<DataBlock> {
                unimplemented!("Test decompressor")
            }

            fn bits_per_value(&self) -> u64 {
                32
            }
        }

        let io = Arc::new(RecordingScheduler::new(bytes::Bytes::from(vec![
            0;
            16 * 1024
        ])));
        let mut scheduler = FullZipScheduler {
            data_buf_position: 0,
            data_buf_size: 4096,
            rep_index: Some(FullZipRepIndexDetails {
                buf_position: 1000,
                bytes_per_value: 4,
            }),
            priority: 0,
            rows_in_page: 100,
            bits_per_offset: 32,
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Fixed(Arc::new(TestFixedDecompressor)),
                def_meaning: Arc::new([crate::repdef::DefinitionInterpretation::NullableItem]),
                ctrl_word_parser: crate::repdef::ControlWordParser::new(0, 1),
                is_padded: false,
                max_rep: 0,
                max_visible_def: 0,
            }),
            cached_state: None,
            cache_policy: super::ZippedCachePolicy::None,
            allow_simple_sharding: false,
            structural_projection: None,
            structural_cache: None,
            value_tile_cache: None,
            in_flight_tiles: Default::default(),
        };

        let io_dyn: Arc<dyn crate::EncodingsIo> = io.clone();
        let initialization = scheduler.init_layout().unwrap();
        assert!(
            initialization.required_ranges().next().is_none(),
            "FullZip should not request any ranges when caching is disabled"
        );
        let buffers = initialization.with_buffers(vec![]).unwrap();
        let cached_data = scheduler.init_from_buffers(buffers, &io_dyn).await.unwrap();

        assert!(
            cached_data
                .as_arc_any()
                .downcast_ref::<super::NoCachedPageData>()
                .is_some(),
            "FullZip initialize should not eagerly load repetition index data"
        );
        assert!(scheduler.cached_state.is_none());
        assert!(
            io.requests().is_empty(),
            "FullZip initialize should not issue any I/O"
        );
    }

    #[tokio::test]
    async fn test_fullzip_read_source_slices_prefetched_page() {
        let page_start = 200_u64;
        let page_data = LanceBuffer::copy_slice(&[0, 1, 2, 3, 4, 5, 6, 7]);
        let source = FullZipReadSource::PrefetchedPage {
            base_offset: page_start,
            data: page_data,
        };
        let ranges = vec![
            page_start..(page_start + 3),
            (page_start + 4)..(page_start + 8),
        ];
        let mut data = source.fetch(&ranges, 0).await.unwrap();
        assert_eq!(data.pop_front().unwrap().as_ref(), &[0, 1, 2]);
        assert_eq!(data.pop_front().unwrap().as_ref(), &[4, 5, 6, 7]);
    }

    #[rstest]
    #[case::whole_read(1)]
    #[case::slice_of_unique_read(4)]
    fn fullzip_cached_index_owns_only_its_bytes(#[case] allocation_factor: usize) {
        let len = 2 * super::MAX_CLUSTERED_REP_INDEX_BYTES as usize;
        let bytes = bytes::Bytes::from(vec![7u8; allocation_factor * len]).slice(..len);
        let allocation_ptr = bytes.as_ptr();
        let state = FullZipCacheableState::unvalidated(bytes);
        let buffer = state.rep_index_buffer.into_buffer();
        assert_eq!(buffer.capacity(), len);
        if allocation_factor == 1 {
            assert_eq!(buffer.as_ptr(), allocation_ptr);
        }
    }

    #[rstest]
    #[case::small_index(100)]
    #[case::large_index(8_192)]
    #[tokio::test]
    async fn test_fullzip_initialize_caches_rep_index_when_enabled(#[case] rows_in_page: u64) {
        use futures::{FutureExt, future::BoxFuture};
        use std::ops::Range;
        use std::sync::Mutex;

        #[derive(Debug, Clone)]
        struct RecordingScheduler {
            data: bytes::Bytes,
            requests: Arc<Mutex<Vec<Vec<Range<u64>>>>>,
        }

        impl RecordingScheduler {
            fn new(data: bytes::Bytes) -> Self {
                Self {
                    data,
                    requests: Arc::new(Mutex::new(Vec::new())),
                }
            }

            fn requests(&self) -> Vec<Vec<Range<u64>>> {
                self.requests.lock().unwrap().clone()
            }
        }

        impl crate::EncodingsIo for RecordingScheduler {
            fn submit_request(
                &self,
                ranges: Vec<Range<u64>>,
                _priority: u64,
            ) -> BoxFuture<'static, crate::Result<Vec<bytes::Bytes>>> {
                self.requests.lock().unwrap().push(ranges.clone());
                let data = ranges
                    .into_iter()
                    .map(|range| self.data.slice(range.start as usize..range.end as usize))
                    .collect::<Vec<_>>();
                std::future::ready(Ok(data)).boxed()
            }
        }

        #[derive(Debug)]
        struct TestFixedDecompressor;

        impl FixedPerValueDecompressor for TestFixedDecompressor {
            fn decompress(
                &self,
                _data: FixedWidthDataBlock,
                _num_rows: u64,
            ) -> crate::Result<DataBlock> {
                unimplemented!("Test decompressor")
            }

            fn bits_per_value(&self) -> u64 {
                32
            }
        }

        let bytes_per_value = 4_u64;
        let data_buf_size = rows_in_page * bytes_per_value;
        let rep_start = data_buf_size + 1024;
        let rep_size = (rows_in_page + 1) * bytes_per_value;
        let mut data = vec![0_u8; (rep_start + 4 * rep_size) as usize];
        for i in 0..=rows_in_page {
            let off = rep_start as usize + (i * bytes_per_value) as usize;
            data[off..off + 4].copy_from_slice(&((i as u32) * 4).to_le_bytes());
        }
        let read: Arc<[u8]> = data.into();
        let backing = Arc::downgrade(&read);
        let io = Arc::new(RecordingScheduler::new(bytes::Bytes::from_owner(read)));

        let mut scheduler = FullZipScheduler {
            data_buf_position: 0,
            data_buf_size,
            rep_index: Some(FullZipRepIndexDetails {
                buf_position: rep_start,
                bytes_per_value,
            }),
            priority: 0,
            rows_in_page,
            bits_per_offset: 32,
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Fixed(Arc::new(TestFixedDecompressor)),
                def_meaning: Arc::new([crate::repdef::DefinitionInterpretation::NullableItem]),
                ctrl_word_parser: crate::repdef::ControlWordParser::new(0, 1),
                is_padded: false,
                max_rep: 0,
                max_visible_def: 0,
            }),
            cached_state: None,
            cache_policy: super::ZippedCachePolicy::RepIndexOnly,
            allow_simple_sharding: false,
            structural_projection: None,
            structural_cache: None,
            value_tile_cache: None,
            in_flight_tiles: Default::default(),
        };

        let io_dyn: Arc<dyn crate::EncodingsIo> = io.clone();
        let initialization = scheduler.init_layout().unwrap();
        let ranges = initialization
            .required_ranges()
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(
            ranges,
            vec![rep_start..(rep_start + (rows_in_page + 1) * bytes_per_value)]
        );
        // The field scheduler fetches the declared ranges (coalesced across all
        // pages) and hands the bytes back to the page to finish initialization.
        let buffers = io_dyn.submit_request(ranges, 0).await.unwrap();
        let buffers = initialization.with_buffers(buffers).unwrap();
        let cached_data = scheduler.init_from_buffers(buffers, &io_dyn).await.unwrap();
        assert!(
            cached_data
                .clone()
                .as_arc_any()
                .downcast_ref::<FullZipCacheableState>()
                .is_some()
        );
        assert!(scheduler.cached_state.is_none());
        scheduler.try_load(&cached_data).unwrap();
        assert!(scheduler.cached_state.is_some());
        assert_eq!(io.requests(), vec![vec![rep_start..rep_start + rep_size]]);
        drop(io_dyn);
        drop(io);
        drop(cached_data);
        assert!(
            backing.upgrade().is_none(),
            "the reader still has a usable index but must release the coalesced allocation"
        );
        let cached = scheduler.cached_state.as_ref().unwrap();
        let terminal_offset = &cached.rep_index_buffer[rep_size as usize - 4..];
        assert_eq!(terminal_offset, (data_buf_size as u32).to_le_bytes());
    }

    #[derive(Debug, Clone)]
    struct RecordingScheduler {
        data: bytes::Bytes,
        requests: Arc<std::sync::Mutex<Vec<Vec<std::ops::Range<u64>>>>>,
    }

    impl RecordingScheduler {
        fn requests(&self) -> Vec<Vec<std::ops::Range<u64>>> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl crate::EncodingsIo for RecordingScheduler {
        fn coalesce_gap(&self) -> u64 {
            40
        }

        fn max_single_prefetch_size(&self) -> Option<u64> {
            Some(512)
        }

        fn submit_request(
            &self,
            ranges: Vec<std::ops::Range<u64>>,
            _priority: u64,
        ) -> futures::future::BoxFuture<'static, crate::Result<Vec<bytes::Bytes>>> {
            use futures::FutureExt;
            self.requests.lock().unwrap().push(ranges.clone());
            let data = ranges
                .into_iter()
                .map(|range| self.data.slice(range.start as usize..range.end as usize))
                .collect::<Vec<_>>();
            std::future::ready(Ok(data)).boxed()
        }
    }

    #[derive(Debug)]
    struct UnusedFixedDecompressor;

    impl FixedPerValueDecompressor for UnusedFixedDecompressor {
        fn decompress(
            &self,
            _data: FixedWidthDataBlock,
            _num_rows: u64,
        ) -> crate::Result<DataBlock> {
            unimplemented!("Test decompressor")
        }

        fn bits_per_value(&self) -> u64 {
            32
        }
    }

    const REP_PAGE_ROWS: u64 = 100;
    const REP_PAGE_DATA_START: u64 = 256;

    /// A 100-row page of `data_size` bytes whose repetition index gives every
    /// row the same size, with the I/O it reads through.
    fn rep_indexed_page(
        data_size: u64,
    ) -> (
        Arc<RecordingScheduler>,
        FullZipScheduler,
        FullZipRepIndexDetails,
    ) {
        let rep_index = FullZipRepIndexDetails {
            buf_position: 4096,
            bytes_per_value: 4,
        };
        let mut bytes = vec![0_u8; 16 * 1024];
        for row in 0..=REP_PAGE_ROWS {
            let offset = (row * (data_size / REP_PAGE_ROWS)) as u32;
            let pos = (rep_index.buf_position + row * rep_index.bytes_per_value) as usize;
            bytes[pos..pos + 4].copy_from_slice(&offset.to_le_bytes());
        }
        let io = Arc::new(RecordingScheduler {
            data: bytes::Bytes::from(bytes),
            requests: Default::default(),
        });
        let scheduler = FullZipScheduler {
            data_buf_position: REP_PAGE_DATA_START,
            data_buf_size: data_size,
            rep_index: Some(rep_index),
            priority: 0,
            rows_in_page: REP_PAGE_ROWS,
            bits_per_offset: 32,
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Fixed(Arc::new(UnusedFixedDecompressor)),
                def_meaning: Arc::new([crate::repdef::DefinitionInterpretation::NullableItem]),
                ctrl_word_parser: crate::repdef::ControlWordParser::new(0, 1),
                is_padded: false,
                max_rep: 0,
                max_visible_def: 0,
            }),
            cached_state: None,
            cache_policy: super::ZippedCachePolicy::None,
            allow_simple_sharding: false,
            structural_projection: None,
            structural_cache: None,
            value_tile_cache: None,
            in_flight_tiles: Default::default(),
        };
        (io, scheduler, rep_index)
    }

    #[tokio::test]
    async fn test_fullzip_full_page_bypasses_rep_index_io() {
        let data_size = 500;
        let (io, scheduler, rep_index) = rep_indexed_page(data_size);
        let io_dyn: Arc<dyn crate::EncodingsIo> = io.clone();
        let tasks = scheduler
            .schedule_ranges_rep(
                &[0..REP_PAGE_ROWS],
                &io_dyn,
                rep_index,
                None,
                false,
                false,
                Some(1),
            )
            .unwrap();

        let requests = io.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(
            requests[0],
            vec![REP_PAGE_DATA_START..(REP_PAGE_DATA_START + data_size)]
        );

        let _ = tasks.into_iter().next().unwrap().decoder_fut.await.unwrap();
        let requests_after_await = io.requests();
        assert_eq!(
            requests_after_await.len(),
            1,
            "full page path should not issue rep-index I/O"
        );
    }

    /// A page far larger than a load is read a few rows per task, never whole.
    #[test]
    fn test_fullzip_large_page_loads_a_few_rows_per_task() {
        // 2 MiB a row, so 16 rows fill one load.
        let data_size = 200 * 1024 * 1024;
        let (io, scheduler, rep_index) = rep_indexed_page(data_size);
        let io_dyn: Arc<dyn crate::EncodingsIo> = io.clone();
        let tasks = scheduler
            .schedule_ranges_rep(
                &[0..REP_PAGE_ROWS],
                &io_dyn,
                rep_index,
                None,
                false,
                false,
                Some(1),
            )
            .unwrap();

        assert_eq!(
            tasks.iter().map(|task| task.num_rows).collect::<Vec<_>>(),
            vec![16, 16, 16, 16, 16, 16, 4]
        );
        // Each task has read only its rows' repetition index entries so far.
        for request in io.requests() {
            for range in request {
                assert!(range.start >= rep_index.buf_position, "{range:?}");
                assert!(range.end - range.start <= 17 * rep_index.bytes_per_value);
            }
        }
    }

    /// Scattered rows of a large page share tasks rather than taking one each.
    #[test]
    fn test_fullzip_large_page_groups_scattered_rows() {
        let (io, scheduler, rep_index) = rep_indexed_page(200 * 1024 * 1024);
        let io_dyn: Arc<dyn crate::EncodingsIo> = io.clone();
        // 40 single rows, then a run that crosses a task boundary.
        let mut ranges = (0..40).map(|row| row * 2..row * 2 + 1).collect::<Vec<_>>();
        ranges.push(80..90);
        let tasks = scheduler
            .schedule_ranges_rep(&ranges, &io_dyn, rep_index, None, false, false, Some(1))
            .unwrap();

        assert_eq!(
            tasks.iter().map(|task| task.num_rows).collect::<Vec<_>>(),
            vec![16, 16, 16, 2]
        );
        assert_eq!(io.requests().len(), 4);
        // The third task ends 8 rows into the run and the fourth takes the rest.
        let entry = |row: u64| {
            let start = rep_index.buf_position + row * rep_index.bytes_per_value;
            start..start + rep_index.bytes_per_value
        };
        assert_eq!(io.requests()[3], vec![entry(88), entry(90)]);
    }

    #[test]
    fn test_simple_page_load_policy() {
        use super::super::MIN_SIMPLE_PAGE_LOAD_BYTES;
        use super::{LARGE_PAGE_LOAD_BYTES, simple_page_load_policy};

        assert_eq!(
            simple_page_load_policy(Some(256 * 1024 * 1024)),
            (4 * 1024 * 1024, 4 * 1024 * 1024)
        );
        assert_eq!(
            simple_page_load_policy(Some(32 * 1024 * 1024)),
            (MIN_SIMPLE_PAGE_LOAD_BYTES, MIN_SIMPLE_PAGE_LOAD_BYTES)
        );
        assert_eq!(
            simple_page_load_policy(Some(2 * 1024 * 1024 * 1024)),
            (LARGE_PAGE_LOAD_BYTES, 2 * LARGE_PAGE_LOAD_BYTES)
        );
        assert_eq!(
            simple_page_load_policy(None),
            (LARGE_PAGE_LOAD_BYTES, 2 * LARGE_PAGE_LOAD_BYTES)
        );
    }

    #[tokio::test]
    async fn test_fullzip_simple_lazy_shards_and_bypass_backpressure() {
        type RecordedIoEvent = (Vec<std::ops::Range<u64>>, u64, bool);

        #[derive(Debug, Clone)]
        struct BypassRecordingScheduler {
            data: bytes::Bytes,
            bypass: bool,
            events: Arc<std::sync::Mutex<Vec<RecordedIoEvent>>>,
        }

        impl crate::EncodingsIo for BypassRecordingScheduler {
            fn submit_request(
                &self,
                ranges: Vec<std::ops::Range<u64>>,
                priority: u64,
            ) -> futures::future::BoxFuture<'static, crate::Result<Vec<bytes::Bytes>>> {
                use futures::FutureExt;
                self.events
                    .lock()
                    .unwrap()
                    .push((ranges.clone(), priority, self.bypass));
                let data = ranges
                    .into_iter()
                    .map(|range| self.data.slice(range.start as usize..range.end as usize))
                    .collect::<Vec<_>>();
                std::future::ready(Ok(data)).boxed()
            }

            fn with_bypass_backpressure(&self) -> Option<Arc<dyn crate::EncodingsIo>> {
                Some(Arc::new(Self {
                    data: self.data.clone(),
                    bypass: true,
                    events: self.events.clone(),
                }))
            }
        }

        let rows_in_page = 10_u64;
        let data_start = 16_u64;
        let row_bytes = 4_u64;
        let data_size = rows_in_page * row_bytes;
        let mut raw = vec![0_u8; (data_start + data_size) as usize];
        for i in 0..rows_in_page {
            let pos = (data_start + i * row_bytes) as usize;
            raw[pos..pos + 4].copy_from_slice(&(i as u32).to_le_bytes());
        }

        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let io = Arc::new(BypassRecordingScheduler {
            data: bytes::Bytes::from(raw),
            bypass: false,
            events: events.clone(),
        });
        let io_dyn: Arc<dyn crate::EncodingsIo> = io.clone();

        let make_scheduler = |allow_simple_sharding: bool| FullZipScheduler {
            data_buf_position: data_start,
            data_buf_size: data_size,
            rep_index: None,
            priority: 42,
            rows_in_page,
            bits_per_offset: 32,
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Fixed(Arc::new(UnusedFixedDecompressor)),
                def_meaning: Arc::new([crate::repdef::DefinitionInterpretation::AllValidItem]),
                ctrl_word_parser: crate::repdef::ControlWordParser::new(0, 0),
                is_padded: false,
                max_rep: 0,
                max_visible_def: 0,
            }),
            cached_state: None,
            cache_policy: super::ZippedCachePolicy::None,
            allow_simple_sharding,
            structural_projection: None,
            structural_cache: None,
            value_tile_cache: None,
            in_flight_tiles: Default::default(),
        };

        // Disabled sharding (sparse/dictionary/blob) keeps one eager non-bypass request.
        let non_sharded = make_scheduler(false);
        let tasks = non_sharded
            .schedule_ranges_simple_with_policy(
                &[0..rows_in_page],
                &io_dyn,
                16,
                16,
                None,
                false,
                Some(1),
            )
            .unwrap();
        assert_eq!(tasks.len(), 1);
        assert_eq!(events.lock().unwrap().len(), 1);
        assert_eq!(events.lock().unwrap()[0].1, 42);
        assert!(!events.lock().unwrap()[0].2);
        events.lock().unwrap().clear();

        // Enabled sharding with 16-byte shards (4 rows per shard): 4 + 4 + 2 rows.
        // Only shard 0 submits eagerly; shards 1 and 2 submit lazily with bypass
        // and unchanged page priority when polled.
        let sharded = make_scheduler(true);
        let mut tasks = sharded
            .schedule_ranges_simple_with_policy(
                &[0..rows_in_page],
                &io_dyn,
                16,
                16,
                None,
                false,
                Some(1),
            )
            .unwrap();
        assert_eq!(
            tasks.iter().map(|t| t.num_rows).collect::<Vec<_>>(),
            vec![4, 4, 2]
        );
        {
            let recorded = events.lock().unwrap();
            assert_eq!(recorded.len(), 1, "only shard 0 should submit eagerly");
            assert_eq!(recorded[0], (vec![16..32], 42, false));
        }

        let _ = tasks.remove(0).decoder_fut.await.unwrap();
        assert_eq!(events.lock().unwrap().len(), 1);

        let _ = tasks.remove(0).decoder_fut.await.unwrap();
        {
            let recorded = events.lock().unwrap();
            assert_eq!(recorded.len(), 2);
            assert_eq!(recorded[1], (vec![32..48], 42, true));
        }

        let _ = tasks.remove(0).decoder_fut.await.unwrap();
        {
            let recorded = events.lock().unwrap();
            assert_eq!(recorded.len(), 3);
            assert_eq!(recorded[2], (vec![48..56], 42, true));
        }
    }

    /// This test is used to reproduce fuzz test https://github.com/lancedb/lance/issues/4492
    #[tokio::test]
    async fn test_fuzz_issue_4492_empty_rep_values() {
        use lance_datagen::{RowCount, Seed, array, gen_batch};

        let seed = 1823859942947654717u64;
        let num_rows = 2741usize;

        // Generate the exact same data that caused the failure
        let batch_gen = gen_batch().with_seed(Seed::from(seed));
        let base_generator = array::rand_type(&DataType::FixedSizeBinary(32));
        let list_generator = array::rand_list_any(base_generator, false);

        let batch = batch_gen
            .anon_col(list_generator)
            .into_batch_rows(RowCount::from(num_rows as u64))
            .unwrap();

        let list_array = batch.column(0).clone();

        // Force miniblock encoding
        let mut metadata = HashMap::new();
        metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
        );

        let test_cases = TestCases::default()
            .with_structural_encodings()
            .with_batch_size(100)
            .with_range(0..num_rows.min(500) as u64)
            .with_indices(vec![0, num_rows as u64 / 2, (num_rows - 1) as u64]);

        check_round_trip_encoding_of_data(vec![list_array], &test_cases, metadata).await
    }

    /// One list of vectors per entry: `None` is a null list and `Some(items)` holds one
    /// vector per item, where `None` is a null vector.  The vectors are wide enough that
    /// the leaf is full-zip encoded.
    fn list_of_vectors(lists: &[Option<Vec<Option<f32>>>]) -> arrow_array::ArrayRef {
        use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};

        const DIMENSION: i32 = 128;
        let mut values = Vec::new();
        let mut vector_validity = Vec::new();
        let mut offsets = vec![0_i32];
        let mut list_validity = Vec::new();
        for list in lists {
            if let Some(items) = list {
                for item in items {
                    values.extend(std::iter::repeat_n(item.unwrap_or(0.0), DIMENSION as usize));
                    vector_validity.push(item.is_some());
                }
            }
            list_validity.push(list.is_some());
            offsets.push(vector_validity.len() as i32);
        }
        let vectors = FixedSizeListArray::new(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            DIMENSION,
            Arc::new(Float32Array::from(values)),
            vector_validity
                .contains(&false)
                .then(|| NullBuffer::from(vector_validity)),
        );
        Arc::new(arrow_array::ListArray::new(
            Arc::new(ArrowField::new("item", vectors.data_type().clone(), true)),
            OffsetBuffer::new(ScalarBuffer::from(offsets)),
            Arc::new(vectors),
            Some(NullBuffer::from(list_validity)),
        ))
    }

    /// A read that spans a page whose vectors are all valid and a page holding a null
    /// vector must restore one validity bit per vector, not one per list.
    #[tokio::test]
    async fn test_fullzip_list_read_across_pages_with_mixed_item_validity() {
        let all_valid_page = list_of_vectors(&[
            Some(vec![Some(1.0), Some(2.0), Some(3.0)]),
            None,
            Some(vec![Some(4.0), Some(5.0)]),
        ]);
        let null_vector_page = list_of_vectors(&[
            Some(vec![Some(6.0), None, Some(7.0)]),
            Some(vec![Some(8.0)]),
        ]);
        check_round_trip_encoding_of_data(
            vec![all_valid_page, null_vector_page],
            &TestCases::default()
                .with_structural_encodings()
                // One page per input array
                .with_page_sizes(vec![1])
                .with_indices(vec![2, 3, 4]),
            HashMap::new(),
        )
        .await;
    }

    fn truncated_tail_details() -> std::sync::Arc<super::FullZipDecodeDetails> {
        use crate::compression::VariablePerValueDecompressor;
        use crate::encodings::physical::binary::VariableDecoder;
        use crate::repdef::{ControlWordParser, DefinitionInterpretation};
        use std::sync::Arc;
        Arc::new(super::FullZipDecodeDetails {
            value_decompressor: super::PerValueDecompressor::Variable(Arc::new(
                VariableDecoder::default(),
            )
                as Arc<dyn VariablePerValueDecompressor>),
            def_meaning: vec![DefinitionInterpretation::NullableItem].into(),
            ctrl_word_parser: ControlWordParser::new(0, 0),
            is_padded: false,
            max_rep: 0,
            max_visible_def: 0,
        })
    }

    fn compressed_variable_full_zip(
        compressor: &dyn PerValueCompressor,
        values: &[&str],
    ) -> VariableFullZipDecoder {
        let array = StringArray::from_iter_values(values.iter().copied());
        compressed_full_zip_page(compressor, DataBlock::from_array(array))
    }

    fn compressed_full_zip_page(
        compressor: &dyn PerValueCompressor,
        values: DataBlock,
    ) -> VariableFullZipDecoder {
        let (encoded, encoding) = compressor.compress(values).unwrap();
        let PerValueDataBlock::Variable(encoded) = encoded else {
            panic!("variable-width compressor returned a fixed-width block");
        };

        let (compressed_data, compressed_offsets) = match encoded.bits_per_offset {
            32 => (
                encoded.data,
                encoded
                    .offsets
                    .borrow_to_typed_slice::<u32>()
                    .as_ref()
                    .to_vec(),
            ),
            64 => {
                let offsets = encoded
                    .offsets
                    .borrow_to_typed_slice::<u64>()
                    .as_ref()
                    .to_vec();
                assert!(
                    offsets.iter().all(|offset| u32::try_from(*offset).is_ok()),
                    "full-zip test page requires 32-bit lengths"
                );
                let offsets = offsets.into_iter().map(|offset| offset as u32).collect();
                (encoded.data, offsets)
            }
            bits => panic!("unsupported offset width {bits}"),
        };

        let mut zipped = Vec::new();
        for offsets in compressed_offsets.windows(2) {
            let start = offsets[0] as usize;
            let end = offsets[1] as usize;
            let value = &compressed_data[start..end];
            zipped.extend_from_slice(
                &(u32::try_from(value.len()).expect("test value fits u32")).to_le_bytes(),
            );
            zipped.extend_from_slice(value);
        }

        let decompressor = crate::compression::DefaultDecompressionStrategy::default()
            .create_variable_per_value_decompressor(&encoding)
            .unwrap();
        let details = Arc::new(FullZipDecodeDetails {
            value_decompressor: PerValueDecompressor::Variable(Arc::from(decompressor)),
            def_meaning: vec![DefinitionInterpretation::NullableItem].into(),
            ctrl_word_parser: ControlWordParser::new(0, 0),
            is_padded: false,
            max_rep: 0,
            max_visible_def: 0,
        });
        VariableFullZipDecoder::new(
            details,
            std::collections::VecDeque::from([LanceBuffer::from(zipped)]),
            encoded.num_values,
            32,
            32,
            None,
        )
        .unwrap()
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn test_fullzip_general_rows_share_page_only_until_decode() {
        let rows = FixedSizeListArray::new(
            Arc::new(ArrowField::new("item", DataType::UInt8, false)),
            4,
            Arc::new(UInt8Array::from_iter_values(0..12)),
            None,
        );
        let compressor = FixedWidthGeneralPerValueCompressor::new(CompressionConfig::new(
            CompressionScheme::Zstd,
            Some(0),
        ));
        let mut decoder =
            compressed_full_zip_page(&compressor, DataBlock::from_array(rows.clone()));
        let page = decoder.data.clone().into_buffer();
        let task = decoder.drain(2).unwrap();
        drop(decoder);
        assert!(page.strong_count() > 1, "partial drain copied the frames");

        let decoded = task.decode().unwrap();
        assert_eq!(
            page.strong_count(),
            1,
            "output retained the compressed page"
        );
        let actual = make_array(
            decoded
                .data
                .into_arrow(rows.data_type().clone(), true)
                .unwrap(),
        );
        assert_eq!(actual.as_ref(), &rows.slice(0, 2));
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn test_planned_compressed_fullzip_matches_partial_drain() {
        let compressor = CompressedBufferEncoder::try_new(CompressionConfig::new(
            CompressionScheme::Zstd,
            Some(0),
        ))
        .unwrap();
        let page = compressed_variable_full_zip(
            &compressor,
            &[
                "alpha-alpha",
                "beta-beta",
                "gamma-gamma",
                "delta-delta",
                "epsilon",
            ],
        );
        let field = Arc::new(ArrowField::new("value", DataType::Utf8, false));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, false);
        decoder
            .accept_page(LoadedPageShard {
                decoder: Box::new(page),
                path: std::collections::VecDeque::new(),
            })
            .unwrap();

        decoder.drain(2).unwrap().decode().unwrap();
        let planned = decoder.plan_decoded_bytes(3).unwrap()[1];
        let actual = decoder.drain(3).unwrap().decode().unwrap();
        assert_eq!(planned, actual.data_size);
    }

    #[test]
    fn test_planned_fsst_fullzip_bounds_partial_drain() {
        let compressor = FsstPerValueEncoder::new(Box::new(VariableEncoder::default()));
        let page = compressed_variable_full_zip(
            &compressor,
            &[
                "alpha-alpha-alpha",
                "beta-beta-beta",
                "gamma-gamma-gamma",
                "delta-delta-delta",
                "epsilon-epsilon",
            ],
        );
        let field = Arc::new(ArrowField::new("value", DataType::Utf8, false));
        let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, false);
        decoder
            .accept_page(LoadedPageShard {
                decoder: Box::new(page),
                path: std::collections::VecDeque::new(),
            })
            .unwrap();

        decoder.drain(2).unwrap().decode().unwrap();
        let planned = decoder.plan_decoded_bytes(3).unwrap()[1];
        let actual = decoder.drain(3).unwrap().decode().unwrap();
        assert!(
            planned >= actual.data_size,
            "planned {planned} bytes must cover actual {} bytes",
            actual.data_size
        );
    }

    /// A partial output batch must own its value buffer instead of aliasing the
    /// full-zip page, for both pass-through and allocating decompressors.
    #[test]
    fn test_full_zip_batch_data_does_not_alias_page_buffer() {
        use crate::decoder::StructuralPageDecoder;

        let values = ["alpha-alpha", "beta-beta", "gamma-gamma"];
        let num_rows = 2;
        let expected: Vec<u8> = values[..num_rows]
            .iter()
            .flat_map(|value| value.as_bytes().iter().copied())
            .collect();
        let compressors: [(&str, Box<dyn PerValueCompressor>); 2] = [
            ("pass-through", Box::new(VariableEncoder::default())),
            (
                "fsst",
                Box::new(FsstPerValueEncoder::new(Box::new(
                    VariableEncoder::default(),
                ))),
            ),
        ];

        for (name, compressor) in compressors {
            let mut decoder = compressed_variable_full_zip(compressor.as_ref(), &values);
            let page_data = decoder.data.clone();
            let page_start = page_data.as_ptr() as usize;
            let page_end = page_start + page_data.len();

            let decoded = decoder.drain(num_rows as u64).unwrap().decode().unwrap();
            let DataBlock::VariableWidth(block) = decoded.data else {
                panic!("{name} full-zip decode did not produce variable-width data");
            };
            let out_start = block.data.as_ptr() as usize;
            let out_end = out_start + block.data.len();
            assert!(
                out_end <= page_start || out_start >= page_end,
                "{name} full-zip batch data aliases the page buffer"
            );
            assert_eq!(block.data.as_ref(), expected.as_slice());
        }
    }

    fn decode_variable_full_zip(
        buf: Vec<u8>,
        bits_per_offset: u8,
    ) -> lance_core::Result<super::VariableFullZipDecoder> {
        use std::collections::VecDeque;
        let mut data = VecDeque::new();
        data.push_back(crate::buffer::LanceBuffer::from(buf));
        super::VariableFullZipDecoder::new(
            truncated_tail_details(),
            data,
            1,
            bits_per_offset,
            bits_per_offset,
            None,
        )
    }

    /// A well-formed length prefix decodes without incident, for both widths.
    #[test]
    fn variable_full_zip_wellformed_length_prefix() {
        assert!(decode_variable_full_zip(0u32.to_le_bytes().to_vec(), 32).is_ok());
        assert!(decode_variable_full_zip(0u64.to_le_bytes().to_vec(), 64).is_ok());
    }

    /// A page whose item walk ends with a partial length prefix must surface a
    /// corrupt-file error rather than read past the end of the buffer.
    ///
    /// This asserts the error variant and message rather than merely expecting a
    /// panic: before the length prefix was bounds checked, the read was
    /// `get_unchecked` behind a `debug_assert!`, so a debug build panicked here
    /// (which a `#[should_panic]` test would have accepted as a pass) while a
    /// release build read up to 8 bytes out of a 4 byte allocation.
    #[test]
    fn variable_full_zip_truncated_length_prefix_is_corrupt_file() {
        use lance_core::Error;

        for (bits, buf_len) in [(32u8, 3usize), (64u8, 4usize)] {
            let err = decode_variable_full_zip(vec![0xAA; buf_len], bits)
                .expect_err("a truncated length prefix must not decode");
            assert!(
                matches!(err, Error::CorruptFile { .. }),
                "expected CorruptFile for a {}-bit prefix with {} byte(s), got: {:?}",
                bits,
                buf_len,
                err
            );
            let msg = err.to_string();
            assert!(
                msg.contains("truncated length prefix"),
                "error should say what is wrong, got: {msg}"
            );
        }
    }

    const NIL_PAGE_VALUES: [&[u8]; 3] = [b"abc", b"x", b"hello"];

    /// Three values of different lengths in a NIL page, each preceded by `padding` if given.
    fn nil_variable_page(padding: Option<u8>) -> Vec<u8> {
        NIL_PAGE_VALUES
            .into_iter()
            .flat_map(|value| {
                padding
                    .into_iter()
                    .chain((value.len() as u32).to_le_bytes())
                    .chain(value.iter().copied())
            })
            .collect()
    }

    /// Writers before #9018 could put a zero byte before each value of a NIL page. A padded
    /// page reads like the unpadded one, whole or a few rows at a time.
    #[rstest]
    fn variable_full_zip_reads_nil_page(
        #[values(None, Some(0))] padding: Option<u8>,
        #[values(1, 2, 3)] rows_per_drain: u64,
    ) {
        let num_rows = NIL_PAGE_VALUES.len() as u64;
        let new_decoder = |padding| {
            VariableFullZipDecoder::new(
                truncated_tail_details(),
                std::collections::VecDeque::from([LanceBuffer::from(nil_variable_page(padding))]),
                num_rows,
                32,
                32,
                None,
            )
            .unwrap()
        };
        let mut decoder = new_decoder(padding);
        let mut unpadded = new_decoder(None);
        let mut values = Vec::new();
        let mut remaining = num_rows;
        while remaining > 0 {
            let rows = rows_per_drain.min(remaining);
            remaining -= rows;
            assert_eq!(
                decoder.decoded_bytes(rows).unwrap(),
                unpadded.decoded_bytes(rows).unwrap()
            );
            unpadded.drain(rows).unwrap();
            let DataBlock::VariableWidth(block) =
                decoder.drain(rows).unwrap().decode().unwrap().data
            else {
                panic!("expected a variable-width block");
            };
            assert_eq!(block.num_values, rows);
            let offsets = block.offsets.borrow_to_typed_slice::<u32>();
            values.extend(
                offsets
                    .as_ref()
                    .windows(2)
                    .map(|w| block.data.as_ref()[w[0] as usize..w[1] as usize].to_vec()),
            );
        }
        assert_eq!(values, NIL_PAGE_VALUES.map(<[u8]>::to_vec));
    }

    /// Only zero padding is accepted; otherwise the error from the NIL walk is reported.
    #[test]
    fn variable_full_zip_rejects_nonzero_padding() {
        let err = VariableFullZipDecoder::new(
            truncated_tail_details(),
            std::collections::VecDeque::from([LanceBuffer::from(nil_variable_page(Some(1)))]),
            2,
            32,
            32,
            None,
        )
        .expect_err("non-zero padding must not decode");
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains("exceeds"), "{err}");
    }

    /// A fixed-width page read with `is_padded` set skips the zero byte before
    /// each value and rejects any other byte there.
    #[rstest]
    #[case::zero_padding(0, Some(&[1_u8, 2, 3, 4, 5, 6, 7, 8][..]))]
    #[case::nonzero_padding(1, None)]
    fn fixed_full_zip_reads_padded_nil_page(#[case] padding: u8, #[case] expected: Option<&[u8]>) {
        #[derive(Debug)]
        struct IdentityFixedDecompressor {
            input_info: BlockInfo,
        }

        impl FixedPerValueDecompressor for IdentityFixedDecompressor {
            fn decompress(&self, data: FixedWidthDataBlock, _: u64) -> crate::Result<DataBlock> {
                assert!(Arc::ptr_eq(&data.block_info.0, &self.input_info.0));
                Ok(DataBlock::FixedWidth(data))
            }

            fn bits_per_value(&self) -> u64 {
                32
            }
        }

        let block_info = BlockInfo::new();
        let page = [[1_u8, 2, 3, 4], [5, 6, 7, 8]]
            .iter()
            .flat_map(|value| std::iter::once(padding).chain(value.iter().copied()))
            .collect::<Vec<_>>();
        let task = Box::new(FixedFullZipDecodeTask {
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Fixed(Arc::new(
                    IdentityFixedDecompressor {
                        input_info: block_info.clone(),
                    },
                )),
                def_meaning: Arc::from([]),
                ctrl_word_parser: ControlWordParser::NIL,
                is_padded: true,
                max_rep: 0,
                max_visible_def: u16::MAX,
            }),
            data: vec![FullZipDecodeTaskItem {
                data: PerValueDataBlock::Fixed(FixedWidthDataBlock {
                    data: LanceBuffer::from(page),
                    bits_per_value: 32,
                    num_values: 2,
                    block_info,
                }),
                rows_in_buf: 2,
            }],
            num_rows: 2,
            bytes_per_value: 4,
        });
        match (task.decode(), expected) {
            (Ok(page), Some(expected)) => {
                assert_eq!(
                    page.data.as_fixed_width_ref().unwrap().data.as_ref(),
                    expected
                );
            }
            (Err(err), None) => {
                assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
                assert!(err.to_string().contains("padding byte 0x01"), "{err}");
            }
            (Ok(_), None) => panic!("non-zero padding must not decode"),
            (Err(err), Some(_)) => panic!("zero padding must decode: {err}"),
        }
    }

    #[rstest]
    #[case::unpadded(ControlWordParser::NIL, 32, 4, 16, false)]
    #[case::padded(ControlWordParser::NIL, 32, 4, 20, true)]
    #[case::control_words_recorded(ControlWordParser::DEF8, 32, 4, 20, false)]
    #[case::no_value_bytes(ControlWordParser::NIL, 0, 4, 4, false)]
    #[case::no_rows(ControlWordParser::NIL, 32, 0, 0, false)]
    #[case::sub_byte_values(ControlWordParser::NIL, 4, 8, 8, false)]
    #[case::overflow(ControlWordParser::NIL, 8, 1_u64 << 63, 0, false)]
    fn test_has_padded_fixed_control_words(
        #[case] ctrl_word_parser: ControlWordParser,
        #[case] bits_per_value: u64,
        #[case] rows_in_page: u64,
        #[case] data_buf_size: u64,
        #[case] expected: bool,
    ) {
        assert_eq!(
            has_padded_fixed_control_words(
                ctrl_word_parser,
                bits_per_value,
                rows_in_page,
                data_buf_size
            ),
            expected
        );
    }

    /// Drains `num_rows` from a single-buffer fixed full-zip page built from `buf`.
    ///
    /// `bits_rep` picks the control word width (1 -> one byte, 9 -> two bytes) and each
    /// visible item is a one-word control plus a 4 byte value.
    fn drain_fixed_full_zip(buf: Vec<u8>, bits_rep: u8, num_rows: u64) -> lance_core::Result<()> {
        use crate::compression::FixedPerValueDecompressor;
        use crate::decoder::StructuralPageDecoder;
        use crate::repdef::{ControlWordParser, DefinitionInterpretation};
        use std::collections::VecDeque;
        use std::sync::Arc;

        #[derive(Debug)]
        struct UnusedFixedDecompressor;

        impl FixedPerValueDecompressor for UnusedFixedDecompressor {
            fn decompress(&self, _: FixedWidthDataBlock, _: u64) -> crate::Result<DataBlock> {
                unreachable!("these cases fail while slicing, before any value is decoded")
            }

            fn bits_per_value(&self) -> u64 {
                32
            }
        }

        let details = Arc::new(super::FullZipDecodeDetails {
            value_decompressor: super::PerValueDecompressor::Fixed(Arc::new(
                UnusedFixedDecompressor,
            )),
            def_meaning: vec![DefinitionInterpretation::AllValidList].into(),
            ctrl_word_parser: ControlWordParser::new(bits_rep, 0),
            is_padded: false,
            max_rep: 1,
            max_visible_def: 0,
        });
        let bytes_per_word = bits_rep.div_ceil(8) as usize;

        let mut data = VecDeque::new();
        data.push_back(crate::buffer::LanceBuffer::from(buf));
        let mut decoder = super::FixedFullZipDecoder {
            rows_drained: 0,
            details,
            data,
            offset_in_current: 0,
            bytes_per_value: 4,
            total_bytes_per_value: 4 + bytes_per_word,
            num_rows,
        };
        decoder.drain(num_rows).map(|_| ())
    }

    /// Two one-item rows, each a control word plus a 4 byte value, slice cleanly.
    #[test]
    fn fixed_full_zip_wellformed_page_slices() {
        assert!(drain_fixed_full_zip(vec![1, 0, 0, 0, 0, 1, 0, 0, 0, 0], 1, 2).is_ok());
    }

    /// The item walk is driven by the page's own control words, so a page that disagrees
    /// with its layout can run off the end of the buffer.  Each way of doing so must
    /// surface a corrupt-file error.
    ///
    /// These assert the error variant and message rather than merely expecting a panic:
    /// before the walk was bounds checked these aborted the process inside
    /// `LanceBuffer::slice_with_length`, which a `#[should_panic]` test would have
    /// accepted as a pass.
    #[rstest::rstest]
    // Second value is one byte short of a full 4 byte value
    #[case::truncated_item(vec![1, 0, 0, 0, 0, 1, 0, 0, 0], 1, 2, "truncated item")]
    // Two byte control words, with a lone trailing byte after the first item
    #[case::truncated_control_word(
        vec![1, 0, 0, 0, 0, 0, 1],
        9,
        2,
        "truncated control word"
    )]
    // A well-formed two row page cannot satisfy a request for three rows
    #[case::page_exhausted(vec![1, 0, 0, 0, 0, 1, 0, 0, 0, 0], 1, 3, "page data ran out")]
    fn fixed_full_zip_malformed_page_is_corrupt_file(
        #[case] buf: Vec<u8>,
        #[case] bits_rep: u8,
        #[case] num_rows: u64,
        #[case] expected_msg: &str,
    ) {
        use lance_core::Error;

        let err = drain_fixed_full_zip(buf, bits_rep, num_rows)
            .expect_err("a malformed page must not slice");
        assert!(
            matches!(err, Error::CorruptFile { .. }),
            "expected CorruptFile, got: {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains(expected_msg),
            "error should say what is wrong, got: {msg}"
        );
    }

    /// A page whose item length prefix decodes to more bytes than remain in the
    /// buffer must surface a corrupt-file error rather than panic slicing the
    /// payload. Such a length means the item walk is reading bytes that are not
    /// a well-formed full-zip stream (a corrupt read or a misaligned walk), and
    /// the panic aborts the process when it crosses an FFI boundary.
    #[test]
    fn variable_full_zip_oversized_item_length_is_corrupt_file() {
        use lance_core::Error;

        for bits in [32u8, 64u8] {
            let prefix_width = bits as usize / 8;
            // Length prefix decodes to u32/u64::MAX with a single payload byte behind it.
            let mut buf = vec![0xFF; prefix_width];
            buf.push(0xAA);
            let err = decode_variable_full_zip(buf, bits)
                .expect_err("an oversized item length must not decode");
            assert!(
                matches!(err, Error::CorruptFile { .. }),
                "expected CorruptFile for an oversized {}-bit length, got: {:?}",
                bits,
                err
            );
            let msg = err.to_string();
            assert!(
                msg.contains("exceeds") && msg.contains("remaining"),
                "error should say what is wrong, got: {msg}"
            );
        }
    }

    #[test]
    fn test_full_zip_scheduler_rejects_bad_rep_index() {
        use crate::compression::DefaultDecompressionStrategy;
        use crate::format::{EncodingUtils, metadata};

        let layout = metadata::FullZipLayout::default();
        // Two buffers: data + repetition index.  With 3 rows the index must be a
        // multiple of 4 entries, so 7 bytes is not a whole number of rows.
        let error = FullZipScheduler::try_new(
            &[(0, 100), (0, 7)],
            0,
            3,
            &layout,
            &DefaultDecompressionStrategy::default(),
        )
        .expect_err("a partial repetition-index width must fail");
        assert!(
            error.to_string().contains("not a whole number"),
            "unexpected error: {error}"
        );

        // 3 bytes per row is not a supported width (only 1, 2, 4 or 8).
        let error = FullZipScheduler::try_new(
            &[(0, 100), (0, 9)],
            0,
            2,
            &layout,
            &DefaultDecompressionStrategy::default(),
        )
        .expect_err("an unsupported repetition-index width must fail");
        assert!(
            error.to_string().contains("unsupported width"),
            "unexpected error: {error}"
        );

        // A page without a data buffer must fail rather than panic on `[0]`.
        let error =
            FullZipScheduler::try_new(&[], 0, 2, &layout, &DefaultDecompressionStrategy::default())
                .expect_err("a page without a data buffer must fail");
        assert!(
            error.to_string().contains("no data buffer"),
            "unexpected error: {error}"
        );

        let layout = metadata::FullZipLayout {
            bits_rep: 200,
            bits_def: 100,
            details: Some(metadata::full_zip_layout::Details::BitsPerValue(32)),
            value_compression: Some(EncodingUtils::flat(32)),
            ..Default::default()
        };
        let error = FullZipScheduler::try_new(
            &[(0, 100)],
            0,
            2,
            &layout,
            &DefaultDecompressionStrategy::default(),
        )
        .expect_err("a control word wider than 32 bits must fail");
        assert!(
            error.to_string().contains("at most 16 bits"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn variable_full_zip_row_count_mismatch_is_corrupt_file() {
        use lance_core::Error;

        let error = decode_variable_full_zip(Vec::new(), 32)
            .expect_err("a page with no row starts must not decode");
        assert!(
            matches!(error, Error::CorruptFile { .. }),
            "expected CorruptFile, got: {error:?}"
        );
        assert!(
            error.to_string().contains("row starts"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_variable_full_zip_full_page_zero_copy_matches_partial_drains() {
        use crate::decoder::StructuralPageDecoder;

        let values = [
            "alpha-alpha",
            "beta-beta",
            "",
            "delta-delta-delta",
            "epsilon",
        ];
        let compressor = VariableEncoder::default();

        let mut full_decoder = compressed_variable_full_zip(&compressor, &values);
        let unzipped_ptr = full_decoder.data.as_ptr() as usize;
        let full_decoded = full_decoder
            .drain(values.len() as u64)
            .unwrap()
            .decode()
            .unwrap();
        let DataBlock::VariableWidth(full_block) = full_decoded.data else {
            panic!("expected VariableWidth block");
        };
        assert_eq!(
            full_block.data.as_ptr() as usize,
            unzipped_ptr,
            "full-page pass-through drain should move the unzipped buffer without copying"
        );

        let mut split_decoder = compressed_variable_full_zip(&compressor, &values);
        let part1 = split_decoder.drain(2).unwrap().decode().unwrap();
        let part2 = split_decoder.drain(3).unwrap().decode().unwrap();
        let DataBlock::VariableWidth(b1) = part1.data else {
            panic!("expected VariableWidth block");
        };
        let DataBlock::VariableWidth(b2) = part2.data else {
            panic!("expected VariableWidth block");
        };
        let mut combined = b1.data.as_ref().to_vec();
        combined.extend_from_slice(b2.data.as_ref());
        assert_eq!(full_block.data.as_ref(), combined.as_slice());
    }

    #[rstest]
    #[case::index_and_value_tiles(ZippedCachePolicy::IndexAndValueTiles, 1)]
    #[case::rep_index_only(ZippedCachePolicy::RepIndexOnly, 4)]
    #[case::none(ZippedCachePolicy::None, 4)]
    #[tokio::test]
    async fn test_fullzip_fixed_value_tile_policy_and_full_scan_bypass(
        #[case] policy: ZippedCachePolicy,
        #[case] expected_point_reads: usize,
    ) {
        let rows_in_page = 64_u64;
        let data_start = 128_u64;
        let row_bytes = 4_u64;
        let data_size = rows_in_page * row_bytes;
        let mut raw = vec![0_u8; (data_start + data_size) as usize];
        for i in 0..rows_in_page {
            let pos = (data_start + i * row_bytes) as usize;
            raw[pos..pos + 4].copy_from_slice(&(i as u32).to_le_bytes());
        }
        let io = Arc::new(RecordingScheduler {
            data: bytes::Bytes::from(raw),
            requests: Default::default(),
        });
        let io_dyn: Arc<dyn crate::EncodingsIo> = io.clone();
        let cache = Arc::new(LanceCache::with_capacity(4 * 1024 * 1024));

        let mut scheduler = FullZipScheduler {
            data_buf_position: data_start,
            data_buf_size: data_size,
            rep_index: None,
            priority: 0,
            rows_in_page,
            bits_per_offset: 32,
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Fixed(Arc::new(
                    ValueDecompressor::from_flat(&crate::format::metadata::Flat {
                        bits_per_value: 32,
                    }),
                )),
                def_meaning: Arc::new([crate::repdef::DefinitionInterpretation::AllValidItem]),
                ctrl_word_parser: crate::repdef::ControlWordParser::new(0, 0),
                is_padded: false,
                max_rep: 0,
                max_visible_def: 0,
            }),
            cached_state: None,
            cache_policy: policy,
            allow_simple_sharding: true,
            structural_projection: None,
            structural_cache: None,
            value_tile_cache: None,
            in_flight_tiles: Default::default(),
        };
        scheduler.set_cache(&cache);

        // Full-page scan always bypasses the tile cache and does not populate it.
        let full_tasks = scheduler
            .schedule_ranges(&[0..rows_in_page], &io_dyn)
            .unwrap();
        assert_eq!(full_tasks.len(), 1);
        let _ = full_tasks
            .into_iter()
            .next()
            .unwrap()
            .decoder_fut
            .await
            .unwrap();
        assert_eq!(io.requests().len(), 1);
        assert_eq!(cache.size().await, 0);
        io.requests.lock().unwrap().clear();

        // Four scattered single-row point reads: IndexAndValueTiles fetches the
        // small page once and serves the remaining 3 hits from RAM with 0 I/O.
        for row in [2_u64, 15, 37, 61] {
            let tasks = scheduler.schedule_ranges(&[row..row + 1], &io_dyn).unwrap();
            assert_eq!(tasks.len(), 1);
            let _ = tasks.into_iter().next().unwrap().decoder_fut.await.unwrap();
        }
        assert_eq!(io.requests().len(), expected_point_reads);

        // A take with small gaps fits one physical read. Tile hits should
        // continue to serve these same rows without another read.
        io.requests.lock().unwrap().clear();
        let rows = [2_u64, 12, 22, 32, 42, 52, 62];
        let ranges = rows.map(|row| row..row + 1);
        let task = scheduler
            .schedule_ranges(&ranges, &io_dyn)
            .unwrap()
            .pop()
            .unwrap();
        let mut decoder = task.decoder_fut.await.unwrap();
        let mut actual = Vec::new();
        for count in [4, 3] {
            let page = decoder.drain(count).unwrap().decode().unwrap();
            let values = page.data.as_fixed_width_ref().unwrap();
            actual.extend_from_slice(values.data.borrow_to_typed_view::<u32>().as_ref());
        }
        assert_eq!(actual, rows.map(|row| row as u32));
        if policy.caches_value_tiles() {
            assert!(io.requests().is_empty());
        } else {
            assert_eq!(
                io.requests(),
                vec![vec![data_start + 8..data_start + 63 * row_bytes]]
            );
            // Keep separate ranges for a wide gap or a copy larger than
            // the range descriptors, even when the span fits in one read.
            for ranges in [&[2..3, 62..63], &[2..7, 9..14]] {
                io.requests.lock().unwrap().clear();
                scheduler.schedule_ranges(ranges, &io_dyn).unwrap();
                assert_eq!(io.requests()[0].len(), ranges.len());
            }
        }
    }

    #[tokio::test]
    async fn test_fullzip_rep_indexed_value_tile_cache_reuses_buffer_zero() {
        let data_size = 500_u64;
        let (io, mut scheduler, rep_index) = rep_indexed_page(data_size);
        let io_dyn: Arc<dyn crate::EncodingsIo> = io.clone();
        let cache = Arc::new(LanceCache::with_capacity(4 * 1024 * 1024));

        scheduler.cache_policy = ZippedCachePolicy::IndexAndValueTiles;
        scheduler.set_cache(&cache);
        assert!(scheduler.needs_initialization());
        let init = scheduler.init_layout().unwrap();
        let ranges = init.required_ranges().cloned().collect::<Vec<_>>();
        let bufs = io_dyn.submit_request(ranges, 0).await.unwrap();
        let cached = scheduler
            .init_from_buffers(init.with_buffers(bufs).unwrap(), &io_dyn)
            .await
            .unwrap();
        scheduler.try_load(&cached).unwrap();
        io.requests.lock().unwrap().clear();

        // First point read loads Buffer 0 small page once; next 3 reads hit RAM.
        for row in [0_u64, 17, 50, 99] {
            let tasks = scheduler
                .schedule_ranges_rep(
                    &[row..row + 1],
                    &io_dyn,
                    rep_index,
                    None,
                    false,
                    false,
                    Some(1),
                )
                .unwrap();
            assert_eq!(tasks.len(), 1);
            let _ = tasks.into_iter().next().unwrap().decoder_fut.await.unwrap();
        }
        assert_eq!(
            io.requests(),
            vec![vec![REP_PAGE_DATA_START..(REP_PAGE_DATA_START + data_size)]]
        );
    }

    #[tokio::test]
    async fn test_fullzip_rep_constrained_lazy_sharding_cached_and_cancellation() {
        type RecordedIoEvent = (Vec<std::ops::Range<u64>>, u64, bool);

        #[derive(Debug, Clone)]
        struct BypassRecordingRepIo {
            rep_start: u64,
            rep_bytes: bytes::Bytes,
            bypass: bool,
            events: Arc<std::sync::Mutex<Vec<RecordedIoEvent>>>,
        }

        impl crate::EncodingsIo for BypassRecordingRepIo {
            fn submit_request(
                &self,
                ranges: Vec<std::ops::Range<u64>>,
                priority: u64,
            ) -> futures::future::BoxFuture<'static, crate::Result<Vec<bytes::Bytes>>> {
                use futures::FutureExt;
                self.events
                    .lock()
                    .unwrap()
                    .push((ranges.clone(), priority, self.bypass));
                let rep_start = self.rep_start;
                let rep_bytes = self.rep_bytes.clone();
                let bufs = ranges
                    .into_iter()
                    .map(|range| {
                        if range.start >= rep_start {
                            let s = (range.start - rep_start) as usize;
                            let e = (range.end - rep_start) as usize;
                            rep_bytes.slice(s..e)
                        } else {
                            bytes::Bytes::from(vec![0u8; (range.end - range.start) as usize])
                        }
                    })
                    .collect();
                std::future::ready(Ok(bufs)).boxed()
            }

            fn with_bypass_backpressure(&self) -> Option<Arc<dyn crate::EncodingsIo>> {
                Some(Arc::new(Self {
                    rep_start: self.rep_start,
                    rep_bytes: self.rep_bytes.clone(),
                    bypass: true,
                    events: self.events.clone(),
                }))
            }
        }

        // 16 MiB variable-width page across 16 rows (1 MiB/row): under 256 MiB cgroup
        // `load_bytes = 4 MiB`, so it splits into 4 shards of 4 rows each.
        let rows = 16_u64;
        let row_bytes = 1024 * 1024_u64;
        let data_size = rows * row_bytes;
        let rep_start = REP_PAGE_DATA_START + data_size;
        let mut rep_raw = Vec::with_capacity(81 * 8);
        for row in 0..=80_u64 {
            rep_raw.extend_from_slice(&(row * row_bytes).to_le_bytes());
        }
        let rep_bytes = bytes::Bytes::from(rep_raw);
        let rep_index = FullZipRepIndexDetails {
            buf_position: rep_start,
            bytes_per_value: 8,
        };
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let io = Arc::new(BypassRecordingRepIo {
            rep_start,
            rep_bytes: rep_bytes.clone(),
            bypass: false,
            events: events.clone(),
        });
        let io_dyn: Arc<dyn crate::EncodingsIo> = io.clone();

        let make_scheduler = |cached: bool| {
            let mut s = FullZipScheduler {
                data_buf_position: REP_PAGE_DATA_START,
                data_buf_size: data_size,
                rep_index: Some(rep_index),
                priority: 7,
                rows_in_page: rows,
                bits_per_offset: 32,
                details: Arc::new(FullZipDecodeDetails {
                    value_decompressor: PerValueDecompressor::Fixed(Arc::new(
                        UnusedFixedDecompressor,
                    )),
                    def_meaning: Arc::new([crate::repdef::DefinitionInterpretation::NullableItem]),
                    ctrl_word_parser: crate::repdef::ControlWordParser::new(0, 1),
                    is_padded: false,
                    max_rep: 0,
                    max_visible_def: 0,
                }),
                cached_state: None,
                cache_policy: super::ZippedCachePolicy::None,
                allow_simple_sharding: false,
                structural_projection: None,
                structural_cache: None,
                value_tile_cache: None,
                in_flight_tiles: Default::default(),
            };
            if cached {
                s.cached_state = Some(Arc::new(FullZipCacheableState::unvalidated(
                    rep_bytes.clone(),
                )));
            }
            s
        };

        // 1) Constrained (256 MiB) + cached rep-index: only shard 0 is eager (non-bypass);
        // shards 1..3 are lazy (bypass) and cancelling after shard 1 never submits shards 2..3.
        let sched = make_scheduler(true);
        let tasks = sched
            .schedule_ranges_rep_with_memory_limit(
                &[0..rows],
                &io_dyn,
                rep_index,
                None,
                false,
                true,
                Some(256 * 1024 * 1024),
                Some(1),
            )
            .unwrap();
        assert_eq!(tasks.len(), 4);
        assert_eq!(events.lock().unwrap().len(), 1);
        assert!(!events.lock().unwrap()[0].2, "shard 0 uses regular I/O");

        let mut iter = tasks.into_iter();
        let _ = iter.next().unwrap().decoder_fut.await.unwrap();
        assert_eq!(events.lock().unwrap().len(), 1);
        let _ = iter.next().unwrap().decoder_fut.await.unwrap();
        assert_eq!(events.lock().unwrap().len(), 2);
        assert!(events.lock().unwrap()[1].2, "lazy shard 1 uses bypass I/O");
        // Cancel remaining shards without polling: no extra I/O submitted.
        drop(iter);
        assert_eq!(events.lock().unwrap().len(), 2);

        // 2) Unconstrained (None / 4 GiB) on > 64 MiB page stays 100% eager (no bypass).
        events.lock().unwrap().clear();
        let mut huge = make_scheduler(false);
        huge.data_buf_size = 80 * 1024 * 1024;
        huge.rows_in_page = 80;
        let eager_tasks = huge
            .schedule_ranges_rep_with_memory_limit(
                &[0..80],
                &io_dyn,
                rep_index,
                None,
                false,
                true,
                Some(4 * 1024 * 1024 * 1024),
                Some(1),
            )
            .unwrap();
        assert!(eager_tasks.len() > 1);
        assert_eq!(
            events.lock().unwrap().len(),
            eager_tasks.len(),
            "ample-memory >64 MiB page must remain eager"
        );
        assert!(events.lock().unwrap().iter().all(|e| !e.2));

        // 3) Single oversized row (> load_bytes) schedules as 1 task cleanly.
        events.lock().unwrap().clear();
        let mut single = make_scheduler(true);
        single.rows_in_page = 1;
        single.data_buf_size = 12 * 1024 * 1024;
        let single_rep = bytes::Bytes::from(
            [0_u64.to_le_bytes(), (12 * 1024 * 1024_u64).to_le_bytes()].concat(),
        );
        single.cached_state = Some(Arc::new(FullZipCacheableState::unvalidated(single_rep)));
        let tasks = single
            .schedule_ranges_rep_with_memory_limit(
                &[0..1],
                &io_dyn,
                rep_index,
                None,
                false,
                true,
                Some(256 * 1024 * 1024),
                Some(1),
            )
            .unwrap();
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].num_rows, 1);

        // 4) Corrupt rep-index offsets error cleanly on both cached and uncached paths.
        let mut corrupt_cached = make_scheduler(true);
        let mut bad_raw = Vec::with_capacity(((rows + 1) * 8) as usize);
        bad_raw.extend_from_slice(&0_u64.to_le_bytes());
        for _ in 1..=rows {
            bad_raw.extend_from_slice(&(data_size + 100).to_le_bytes());
        }
        let bad_rep = bytes::Bytes::from(bad_raw);
        corrupt_cached.cached_state = Some(Arc::new(FullZipCacheableState::unvalidated(
            bad_rep.clone(),
        )));
        assert!(
            corrupt_cached
                .schedule_ranges_rep_with_memory_limit(
                    &[0..1],
                    &io_dyn,
                    rep_index,
                    None,
                    false,
                    true,
                    Some(256 * 1024 * 1024),
                    Some(1),
                )
                .is_err()
        );
        let corrupt_io: Arc<dyn crate::EncodingsIo> = Arc::new(BypassRecordingRepIo {
            rep_start,
            rep_bytes: bad_rep,
            bypass: false,
            events: Arc::new(std::sync::Mutex::new(Vec::new())),
        });
        let corrupt_uncached = make_scheduler(false);
        let tasks = corrupt_uncached
            .schedule_ranges_rep_with_memory_limit(
                &[0..rows],
                &corrupt_io,
                rep_index,
                None,
                false,
                true,
                Some(256 * 1024 * 1024),
                Some(1),
            )
            .unwrap();
        assert!(tasks.into_iter().next().unwrap().decoder_fut.await.is_err());

        // 5) value_tile_cache = Some disables lazy sharding and preserves tile-cache routing.
        let cache = Arc::new(LanceCache::with_capacity(4 * 1024 * 1024));
        let mut tiled = make_scheduler(true);
        tiled.cache_policy = ZippedCachePolicy::IndexAndValueTiles;
        tiled.set_cache(&cache);
        events.lock().unwrap().clear();
        let tiled_tasks = tiled
            .schedule_ranges_rep_with_memory_limit(
                &[0..rows],
                &io_dyn,
                rep_index,
                None,
                false,
                true,
                Some(256 * 1024 * 1024),
                Some(1),
            )
            .unwrap();
        assert_eq!(tiled_tasks.len(), 1, "tile-cached page must not lazy-shard");
    }

    #[tokio::test]
    async fn test_fullzip_rep_shard0_uncached_progress_under_saturated_backpressure() {
        // Non-bypass IO allows only the initial eager rep-index read; any subsequent
        // non-bypass read would hang forever (simulating a sibling column holding the
        // entire io_buffer_size budget). Shard 0's dependent value read and shards 1..N
        // MUST use `with_bypass_backpressure()` to make forward progress.
        #[derive(Debug)]
        struct SaturatedBackpressureIo {
            rep_start: u64,
            rep_bytes: bytes::Bytes,
            bypass: bool,
            non_bypass_calls: Arc<std::sync::atomic::AtomicUsize>,
            bypass_calls: Arc<std::sync::atomic::AtomicUsize>,
        }

        impl crate::EncodingsIo for SaturatedBackpressureIo {
            fn submit_request(
                &self,
                ranges: Vec<std::ops::Range<u64>>,
                _priority: u64,
            ) -> futures::future::BoxFuture<'static, crate::Result<Vec<bytes::Bytes>>> {
                use futures::FutureExt;
                if self.bypass {
                    self.bypass_calls
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                } else {
                    let prev = self
                        .non_bypass_calls
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if prev >= 1 {
                        // Simulate deadlocked backpressure semaphore.
                        return futures::future::pending().boxed();
                    }
                }
                let rep_start = self.rep_start;
                let rep_bytes = self.rep_bytes.clone();
                let bufs = ranges
                    .into_iter()
                    .map(|range| {
                        if range.start >= rep_start {
                            let s = (range.start - rep_start) as usize;
                            let e = (range.end - rep_start) as usize;
                            rep_bytes.slice(s..e)
                        } else {
                            bytes::Bytes::from(vec![0u8; (range.end - range.start) as usize])
                        }
                    })
                    .collect();
                std::future::ready(Ok(bufs)).boxed()
            }

            fn with_bypass_backpressure(&self) -> Option<Arc<dyn crate::EncodingsIo>> {
                Some(Arc::new(Self {
                    rep_start: self.rep_start,
                    rep_bytes: self.rep_bytes.clone(),
                    bypass: true,
                    non_bypass_calls: self.non_bypass_calls.clone(),
                    bypass_calls: self.bypass_calls.clone(),
                }))
            }
        }

        let rows = 12_u64;
        let row_bytes = 1024 * 1024_u64;
        let data_size = rows * row_bytes;
        let rep_start = REP_PAGE_DATA_START + data_size;
        let mut rep_raw = Vec::new();
        for row in 0..=rows {
            rep_raw.extend_from_slice(&(row * row_bytes).to_le_bytes());
        }
        let rep_index = FullZipRepIndexDetails {
            buf_position: rep_start,
            bytes_per_value: 8,
        };
        let non_bypass_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let bypass_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let io: Arc<dyn crate::EncodingsIo> = Arc::new(SaturatedBackpressureIo {
            rep_start,
            rep_bytes: bytes::Bytes::from(rep_raw),
            bypass: false,
            non_bypass_calls: non_bypass_calls.clone(),
            bypass_calls: bypass_calls.clone(),
        });

        let scheduler = FullZipScheduler {
            data_buf_position: REP_PAGE_DATA_START,
            data_buf_size: data_size,
            rep_index: Some(rep_index),
            priority: 0,
            rows_in_page: rows,
            bits_per_offset: 32,
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Fixed(Arc::new(UnusedFixedDecompressor)),
                def_meaning: Arc::new([crate::repdef::DefinitionInterpretation::NullableItem]),
                ctrl_word_parser: crate::repdef::ControlWordParser::new(0, 1),
                is_padded: false,
                max_rep: 0,
                max_visible_def: 0,
            }),
            cached_state: None,
            cache_policy: super::ZippedCachePolicy::None,
            allow_simple_sharding: false,
            structural_projection: None,
            structural_cache: None,
            value_tile_cache: None,
            in_flight_tiles: Default::default(),
        };

        let tasks = scheduler
            .schedule_ranges_rep_with_memory_limit(
                &[0..rows],
                &io,
                rep_index,
                None,
                false,
                true,
                Some(256 * 1024 * 1024),
                Some(1),
            )
            .unwrap();
        assert_eq!(tasks.len(), 3);
        assert_eq!(
            non_bypass_calls.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        for task in tasks {
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), task.decoder_fut)
                .await
                .expect("shard must not deadlock under saturated backpressure")
                .unwrap();
        }
        assert_eq!(
            non_bypass_calls.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        // Shard 0 dependent value read (1) + Shard 1 rep+val (2) + Shard 2 rep+val (2) = 5 bypass calls.
        assert_eq!(bypass_calls.load(std::sync::atomic::Ordering::SeqCst), 5);
    }

    #[tokio::test]
    async fn test_fullzip_rep_clustered_wide_rows_records_actual_requested_bytes() {
        // Skewed page: 100 rows total (~10 MiB total, mean 100 KiB/row). Rows 0..10 are
        // 800 KiB each (8 MiB cluster), rows 10..100 are ~22 KiB each (~2 MiB). Under
        // 256 MiB (`load_bytes = 4 MiB`), mean-based grouping puts 40 rows in shard 0,
        // so shard 0 requests the full ~8.6 MiB cluster while shards 1..2 request ~0.7 MiB each.
        // Record actual requested value bytes and verify progress & total coverage.
        let rows = 100_u64;
        let mut offsets = Vec::with_capacity((rows + 1) as usize);
        let mut cur = 0_u64;
        offsets.push(cur);
        for r in 0..rows {
            cur += if r < 10 { 800 * 1024 } else { 22 * 1024 };
            offsets.push(cur);
        }
        let data_size = cur;
        let rep_start = REP_PAGE_DATA_START + data_size;
        let mut rep_raw = Vec::with_capacity(offsets.len() * 8);
        for off in &offsets {
            rep_raw.extend_from_slice(&off.to_le_bytes());
        }
        let rep_bytes = bytes::Bytes::from(rep_raw);
        let rep_index = FullZipRepIndexDetails {
            buf_position: rep_start,
            bytes_per_value: 8,
        };

        #[derive(Debug)]
        struct SkewRecordingIo {
            value_bytes_per_request: Arc<std::sync::Mutex<Vec<u64>>>,
        }
        impl crate::EncodingsIo for SkewRecordingIo {
            fn submit_request(
                &self,
                ranges: Vec<std::ops::Range<u64>>,
                _priority: u64,
            ) -> futures::future::BoxFuture<'static, crate::Result<Vec<bytes::Bytes>>> {
                use futures::FutureExt;
                let total: u64 = ranges.iter().map(|r| r.end - r.start).sum();
                self.value_bytes_per_request.lock().unwrap().push(total);
                let bufs = ranges
                    .into_iter()
                    .map(|r| bytes::Bytes::from(vec![0u8; (r.end - r.start) as usize]))
                    .collect();
                std::future::ready(Ok(bufs)).boxed()
            }
            fn with_bypass_backpressure(&self) -> Option<Arc<dyn crate::EncodingsIo>> {
                Some(Arc::new(Self {
                    value_bytes_per_request: self.value_bytes_per_request.clone(),
                }))
            }
        }

        let recorded = Arc::new(std::sync::Mutex::new(Vec::new()));
        let io: Arc<dyn crate::EncodingsIo> = Arc::new(SkewRecordingIo {
            value_bytes_per_request: recorded.clone(),
        });
        let scheduler = FullZipScheduler {
            data_buf_position: REP_PAGE_DATA_START,
            data_buf_size: data_size,
            rep_index: Some(rep_index),
            priority: 0,
            rows_in_page: rows,
            bits_per_offset: 32,
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Fixed(Arc::new(UnusedFixedDecompressor)),
                def_meaning: Arc::new([crate::repdef::DefinitionInterpretation::NullableItem]),
                ctrl_word_parser: crate::repdef::ControlWordParser::new(0, 1),
                is_padded: false,
                max_rep: 0,
                max_visible_def: 0,
            }),
            cached_state: Some(Arc::new(FullZipCacheableState::unvalidated(rep_bytes))),
            cache_policy: super::ZippedCachePolicy::None,
            allow_simple_sharding: false,
            structural_projection: None,
            structural_cache: None,
            value_tile_cache: None,
            in_flight_tiles: Default::default(),
        };

        let tasks = scheduler
            .schedule_ranges_rep_with_memory_limit(
                &[0..rows],
                &io,
                rep_index,
                None,
                false,
                true,
                Some(256 * 1024 * 1024),
                Some(1),
            )
            .unwrap();
        assert!(tasks.len() > 1);
        let mut total_rows = 0;
        for task in tasks {
            total_rows += task.num_rows;
            let _ = task.decoder_fut.await.unwrap();
        }
        assert_eq!(total_rows, rows);
        let reqs = recorded.lock().unwrap().clone();
        assert_eq!(reqs.iter().sum::<u64>(), data_size);
        // Cluster in shard 0 exceeds mean target (4 MiB) while staying strictly below whole page.
        assert!(reqs[0] > 4 * 1024 * 1024 && reqs[0] < data_size);
    }

    #[test]
    fn test_fullzip_fsl_shard_alignment_through_scheduler_tree() {
        use crate::decoder::{FilterExpression, SchedulerContext, StructuralFieldScheduler};
        use crate::encodings::logical::fixed_size_list::StructuralFixedSizeListScheduler;
        use crate::encodings::logical::list::StructuralListScheduler;
        use crate::encodings::logical::r#struct::StructuralStructScheduler;
        use crate::repdef::DefinitionInterpretation::{
            AllValidItem, NullableAndEmptyableList, NullableItem,
        };
        use arrow_schema::{DataType, Field as ArrowField, Fields};

        #[derive(Debug)]
        struct WideFixedDecompressor(u64);

        impl FixedPerValueDecompressor for WideFixedDecompressor {
            fn decompress(
                &self,
                _data: FixedWidthDataBlock,
                _num_rows: u64,
            ) -> crate::Result<DataBlock> {
                unimplemented!("Scheduling-only test decompressor")
            }

            fn bits_per_value(&self) -> u64 {
                self.0 * 8
            }
        }

        #[derive(Debug, Default)]
        struct RecordingRangesIo {
            requests: std::sync::Mutex<Vec<Vec<std::ops::Range<u64>>>>,
        }

        impl crate::EncodingsIo for RecordingRangesIo {
            fn submit_request(
                &self,
                ranges: Vec<std::ops::Range<u64>>,
                _priority: u64,
            ) -> futures::future::BoxFuture<'static, crate::Result<Vec<bytes::Bytes>>> {
                use futures::FutureExt;
                self.requests.lock().unwrap().push(ranges);
                std::future::ready(Ok(Vec::new())).boxed()
            }
        }

        let make_fixed_page = |rows_in_page: u64,
                               bytes_per_value: u64,
                               def_meaning: Arc<[crate::repdef::DefinitionInterpretation]>,
                               bits_def: u8| {
            let cw_bytes = u64::from(bits_def > 0);
            FullZipScheduler {
                data_buf_position: 0,
                data_buf_size: rows_in_page * (bytes_per_value + cw_bytes),
                rep_index: None,
                priority: 0,
                rows_in_page,
                bits_per_offset: 32,
                details: Arc::new(FullZipDecodeDetails {
                    value_decompressor: PerValueDecompressor::Fixed(Arc::new(
                        WideFixedDecompressor(bytes_per_value),
                    )),
                    max_rep: 0,
                    max_visible_def: crate::repdef::max_visible_level(&def_meaning),
                    def_meaning,
                    ctrl_word_parser: crate::repdef::ControlWordParser::new(0, bits_def),
                    is_padded: false,
                }),
                cached_state: None,
                cache_policy: super::ZippedCachePolicy::None,
                allow_simple_sharding: true,
                structural_projection: None,
                structural_cache: None,
                value_tile_cache: None,
                in_flight_tiles: Default::default(),
            }
        };

        let make_struct = |child: Box<dyn StructuralFieldScheduler>, name: &str| {
            let fields = Fields::from(vec![ArrowField::new(name, DataType::Binary, false)]);
            StructuralStructScheduler::new(vec![child], fields)
        };
        let drain_root = |root: &StructuralStructScheduler,
                          ranges: &[std::ops::Range<u64>]|
         -> (Vec<u64>, Vec<Vec<std::ops::Range<u64>>>) {
            let io = Arc::new(RecordingRangesIo::default());
            let mut ctx = SchedulerContext::new(io.clone(), Arc::new(LanceCache::no_cache()));
            let mut job = root
                .schedule_ranges(ranges, &FilterExpression::no_filter())
                .unwrap();
            let mut lines = Vec::new();
            loop {
                let next = job.schedule_next(&mut ctx).unwrap();
                if next.is_empty() {
                    break;
                }
                lines.extend(next);
            }
            ctx.flush_io();
            let rows = lines.iter().map(|l| l.rows_scheduled).collect();
            let reqs = io.requests.lock().unwrap().clone();
            (rows, reqs)
        };

        let memory_limit = lance_core::memory::cached_cgroup_memory_limit_bytes();
        let (load_bytes, _) = super::simple_page_load_policy(memory_limit);
        // Check the first request even when the worker cannot fit a whole parent.
        let first_children = |width: u64, dimension: u64| (load_bytes / width).clamp(1, dimension);
        // 1) Single nullable FSL(D=3).
        let def_single: Arc<[_]> = Arc::from([AllValidItem, AllValidItem, NullableItem]);
        let leaf = super::super::StructuralPrimitiveFieldScheduler::from_test_pages([(
            0..12,
            make_fixed_page(12, 6_000_000, def_single.clone(), 1),
        )]);
        let inner = Box::new(make_struct(Box::new(leaf), "payload"));
        let fsl = Box::new(StructuralFixedSizeListScheduler::new(inner, 3));
        let root = make_struct(fsl, "fsl");
        let (rows, reqs) = drain_root(&root, &[0..4]);
        assert_eq!(rows, vec![1, 1, 1, 1]);
        assert_eq!(reqs.len(), 1, "only shard 0 should submit eagerly");
        let shard0_bytes: u64 = reqs[0].iter().map(|r| r.end - r.start).sum();
        assert_eq!(shard0_bytes, first_children(6_000_001, 3) * 6_000_001);

        // 2) A parent wider than the read target must span multiple shards.
        let page = make_fixed_page(6, 16_000_000, def_single.clone(), 1);
        let (target, threshold) = super::simple_page_load_policy(Some(256 * 1024 * 1024));
        let groups = page.load_groups_with_policy(&[0..6], target, threshold, Some(3));
        assert_eq!(groups.len(), 6);
        assert_eq!(groups[0], vec![0..1]);
        let leaf = super::super::StructuralPrimitiveFieldScheduler::from_test_pages([(0..6, page)]);
        let root = make_struct(
            Box::new(StructuralFixedSizeListScheduler::new(
                Box::new(make_struct(Box::new(leaf), "payload")),
                3,
            )),
            "fsl",
        );
        let (rows, reqs) = drain_root(&root, &[0..2]);
        assert_eq!(rows, vec![1, 1]);
        let shard0_bytes: u64 = reqs[0].iter().map(|r| r.end - r.start).sum();
        assert_eq!(shard0_bytes, first_children(16_000_001, 3) * 16_000_001);

        // 3) Disjoint take ranges [0..2, 3..6] fit one or two parents per shard.
        let leaf = super::super::StructuralPrimitiveFieldScheduler::from_test_pages([(
            0..18,
            make_fixed_page(18, 4_000_000, def_single, 1),
        )]);
        let root = make_struct(
            Box::new(StructuralFixedSizeListScheduler::new(
                Box::new(make_struct(Box::new(leaf), "payload")),
                3,
            )),
            "fsl",
        );
        let (rows, reqs) = drain_root(&root, &[0..2, 3..6]);
        if load_bytes >= 6 * 4_000_001 {
            assert_eq!(rows, vec![2, 2, 1]);
            assert_eq!(reqs[0], vec![0..6 * 4_000_001]);
        } else {
            assert_eq!(rows, vec![1, 1, 1, 1, 1]);
            assert_eq!(reqs[0], vec![0..first_children(4_000_001, 3) * 4_000_001]);
        }

        // 4) Nested FSL<Struct<FSL<Struct, 2>>, 3>: raw = 11 aligns down to M = 6 (1 outer row/shard).
        let def_nested: Arc<[_]> = Arc::from([
            AllValidItem,
            AllValidItem,
            NullableItem,
            AllValidItem,
            NullableItem,
        ]);
        let leaf = super::super::StructuralPrimitiveFieldScheduler::from_test_pages([(
            0..24,
            make_fixed_page(24, 3_000_000, def_nested, 2),
        )]);
        let inner_fsl = StructuralFixedSizeListScheduler::new(
            Box::new(make_struct(Box::new(leaf), "payload")),
            2,
        );
        let outer_fsl = StructuralFixedSizeListScheduler::new(
            Box::new(make_struct(Box::new(inner_fsl), "inner")),
            3,
        );
        let root = make_struct(Box::new(outer_fsl), "outer");
        let (rows, reqs) = drain_root(&root, &[0..4]);
        assert_eq!(rows, vec![1, 1, 1, 1]);
        assert_eq!(reqs[0], vec![0..first_children(3_000_001, 6) * 3_000_001]);

        // 5) List<FSL<Struct, 3>> with rep_index: raw = 5 aligns down to 3 child rows per request.
        let def_list_fsl: Arc<[_]> = Arc::from([
            AllValidItem,
            AllValidItem,
            NullableItem,
            NullableAndEmptyableList,
        ]);
        let rep_index = FullZipRepIndexDetails {
            buf_position: 1024,
            bytes_per_value: 4,
        };
        let rep_page = FullZipScheduler {
            data_buf_position: 0,
            data_buf_size: 72_000_000,
            rep_index: Some(rep_index),
            priority: 0,
            rows_in_page: 12,
            bits_per_offset: 32,
            details: Arc::new(FullZipDecodeDetails {
                value_decompressor: PerValueDecompressor::Fixed(Arc::new(UnusedFixedDecompressor)),
                max_rep: 1,
                max_visible_def: crate::repdef::max_visible_level(&def_list_fsl),
                def_meaning: def_list_fsl,
                ctrl_word_parser: crate::repdef::ControlWordParser::new(1, 2),
                is_padded: false,
            }),
            cached_state: None,
            cache_policy: super::ZippedCachePolicy::None,
            allow_simple_sharding: true,
            structural_projection: None,
            structural_cache: None,
            value_tile_cache: None,
            in_flight_tiles: Default::default(),
        };
        let leaf =
            super::super::StructuralPrimitiveFieldScheduler::from_test_pages([(0..12, rep_page)]);
        let list_fsl =
            StructuralListScheduler::new(Box::new(StructuralFixedSizeListScheduler::new(
                Box::new(make_struct(Box::new(leaf), "payload")),
                3,
            )));
        let root = make_struct(Box::new(list_fsl), "items");
        let (rows, reqs) = drain_root(&root, &[0..4]);
        assert_eq!(rows, vec![1, 1, 1, 1]);
        assert_eq!(reqs.len(), 1);
        // Constrained workers submit only the first shard eagerly. Each
        // submitted shard reads the two endpoint entries of its rep index.
        let endpoints = [
            1024..1028,
            1036..1040,
            1036..1040,
            1048..1052,
            1048..1052,
            1060..1064,
            1060..1064,
            1072..1076,
        ];
        if lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some() {
            let end = 1024 + 4 * first_children(6_000_000, 3);
            assert_eq!(reqs[0], vec![1024..1028, end..end + 4]);
        } else {
            assert_eq!(reqs[0], endpoints);
        }

        // 6) Direct schedule_ranges with an unaccounted non-list ancestor falls back to 1 group.
        let unaligned_page =
            make_fixed_page(12, 6_000_000, Arc::from([AllValidItem, NullableItem]), 1);
        let io_dyn: Arc<dyn crate::EncodingsIo> = Arc::new(RecordingRangesIo::default());
        let tasks = unaligned_page.schedule_ranges(&[0..12], &io_dyn).unwrap();
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].num_rows, 12);
    }

    #[rstest]
    #[case::past_buffer(3, 4)]
    #[case::overflow(u64::MAX, 8)]
    fn cached_rep_index_offsets_are_bounds_checked(
        #[case] offset: u64,
        #[case] bytes_per_value: u64,
    ) {
        let buffer = LanceBuffer::from(vec![0u8; 8]);
        let error = FullZipScheduler::extract_byte_ranges_from_cached(
            &buffer,
            &[offset..offset],
            bytes_per_value,
            0,
            64,
        )
        .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
    }
}
