// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;

use arrow_schema::DataType;
use lance_core::{Error, Result};
use lance_encoding::{
    decoder::{PageEncoding, PageInfo, bounded_page_decode_bytes},
    format::metadata::{
        CompressiveEncoding, RepDefLayer, compressive_encoding::Compression,
        full_zip_layout::Details, page_layout::Layout,
    },
};

use super::{FileReader, ReaderProjection};

impl FileReader {
    /// Admit supported scalar, binary, or one-level list index pages before decoding.
    #[doc(hidden)]
    pub fn admit_flat_index_ranges(
        &self,
        ranges: &[Range<usize>],
        projection: &ReaderProjection,
    ) -> Result<Option<Self>> {
        if !self.core.scheduler.has_payload_read_budget()
            || self.core.scheduler.decode_reservation().is_some()
        {
            return Ok(None);
        }
        let fields = &projection.schema.fields;
        if fields.len() != projection.column_indices.len() {
            return Err(unsupported_layout());
        }
        let total_rows = ranges
            .iter()
            .try_fold(0u32, |total, range| {
                let len = range.end.checked_sub(range.start)?;
                total.checked_add(u32::try_from(len).ok()?)
            })
            .ok_or_else(unsupported_layout)?;
        // Scattered reads may hold both sorted-range representations,
        // permutation arrays and the final Arrow take indices at once.
        let per_range = (3 * std::mem::size_of::<usize>()
            + 2 * std::mem::size_of::<u32>()
            + 2 * std::mem::size_of::<Range<u64>>()) as u64;
        let mut workspace = (ranges.len() as u64)
            .checked_mul(per_range)
            .and_then(|bytes| {
                bytes.checked_add(u64::from(total_rows) * std::mem::size_of::<u32>() as u64)
            })
            .ok_or_else(unsupported_layout)?;
        let last_row = ranges
            .iter()
            .map(|range| range.end as u64)
            .max()
            .unwrap_or(0);
        for (field, &physical) in fields.iter().zip(&projection.column_indices) {
            let (leaf, list) = match (field.logical_type.as_str(), field.children.as_slice()) {
                ("list" | "large_list", [leaf]) if leaf.children.is_empty() => (leaf, true),
                (_, []) => (field, false),
                _ => return Err(unsupported_layout()),
            };
            let data_type = match leaf.logical_type.as_str() {
                "uint32" => DataType::UInt32,
                "uint64" => DataType::UInt64,
                "float" => DataType::Float32,
                "binary" => DataType::Binary,
                "large_binary" => DataType::LargeBinary,
                _ => return Err(unsupported_layout()),
            };
            let column = self
                .metadata
                .column_infos
                .get(physical as usize)
                .ok_or_else(|| Error::invalid_input("flat index projection does not exist"))?;
            let mut start = 0u64;
            for page in column.page_infos.iter() {
                let end = start
                    .checked_add(page.num_rows)
                    .ok_or_else(unsupported_layout)?;
                if ranges.iter().any(|range| {
                    !range.is_empty() && (range.start as u64) < end && start < range.end as u64
                }) {
                    let bytes = if list {
                        list_page_workspace(page, &data_type)?
                    } else {
                        page_workspace(page, &data_type)?
                    };
                    workspace = workspace
                        .checked_add(bytes)
                        .ok_or_else(unsupported_layout)?;
                }
                start = end;
                if start >= last_row {
                    break;
                }
            }
            if start < last_row {
                return Err(Error::invalid_input("flat index read exceeds the column"));
            }
        }
        let reader = self
            .with_decode_budget(workspace)?
            .ok_or_else(unsupported_layout)?;
        Ok(Some(reader))
    }
}

fn page_workspace(page: &PageInfo, data_type: &DataType) -> Result<u64> {
    let PageEncoding::Structural(layout) = &page.encoding else {
        return Err(unsupported_layout());
    };
    let width = data_type.primitive_width();
    let bits = width.map(|width| width as u64 * 8);
    let all_valid = |layers: &[i32]| layers == [RepDefLayer::RepdefAllValidItem as i32];
    let codec_workspace = match &layout.layout {
        Some(Layout::MiniBlockLayout(layout))
            if layout.num_items == page.num_rows
                && layout.rep_compression.is_none()
                && layout.def_compression.is_none()
                && layout.dictionary.is_none()
                && layout.repetition_index_depth == 0
                && all_valid(&layout.layers)
                && layout
                    .value_compression
                    .as_ref()
                    .is_some_and(|codec| miniblock_values(codec, bits, layout.num_buffers)) =>
        {
            let buffers = lance_encoding::encodings::logical::primitive::MiniBlockBuffers::try_new(
                &page.buffer_offsets_and_sizes,
                layout,
            )?;
            if buffers.num_chunks() > page.num_rows {
                return Err(unsupported_layout());
            }
            // Plain RLE expands into one fixed-width value per advertised
            // item. Its run values and u8 lengths are views of the input.
            let inflated = if layout.num_buffers == 2 {
                page.num_rows.checked_mul(width.unwrap_or_default() as u64)
            } else {
                Some(0)
            };
            chunk_workspace(buffers.num_chunks())
                .and_then(|bytes| bytes.checked_add(inflated?))
                .ok_or_else(unsupported_layout)?
        }
        Some(Layout::FullZipLayout(layout))
            if layout.bits_rep == 0
                && layout.bits_def == 0
                && match (&layout.details, bits) {
                    (Some(Details::BitsPerValue(actual)), Some(bits)) => u64::from(*actual) == bits,
                    (Some(Details::BitsPerOffset(32 | 64)), None) => true,
                    _ => false,
                }
                && u64::from(layout.num_items) == page.num_rows
                && all_valid(&layout.layers)
                && layout
                    .value_compression
                    .as_ref()
                    .is_some_and(|codec| plain_codec(codec, bits)) =>
        {
            0
        }
        Some(Layout::ConstantLayout(layout))
            if layout.num_rep_values == 0
                && layout.num_def_values == 0
                && all_valid(&layout.layers)
                && match width {
                    Some(width) => layout
                        .inline_value
                        .as_ref()
                        .is_some_and(|value| value.len() == width),
                    None => {
                        layout.inline_value.is_none() && page.buffer_offsets_and_sizes.len() == 1
                    }
                } =>
        {
            0
        }
        _ => return Err(unsupported_layout()),
    };

    let encoded = page
        .buffer_offsets_and_sizes
        .iter()
        .try_fold(0u64, |total, &(_, size)| {
            total.checked_add(size).ok_or_else(unsupported_layout)
        })?;
    // The existing page bound can size these codecs without fetching
    // payload. Size the entire page because codec
    // initialization is not proportional to the selected row count.
    let (scratch, output) = bounded_page_decode_bytes(
        data_type,
        page,
        0..page.num_rows,
        encoded,
        u64::MAX,
        |_| Err(unsupported_layout()),
        || Ok(()),
    )?;
    scratch
        .checked_add(output)
        .and_then(|bytes| bytes.checked_add(codec_workspace))
        .ok_or_else(unsupported_layout)
}

fn list_page_workspace(page: &PageInfo, data_type: &DataType) -> Result<u64> {
    let PageEncoding::Structural(layout) = &page.encoding else {
        return Err(unsupported_layout());
    };
    let width = data_type.primitive_width().map(|bytes| bytes as u64);
    let encoded = page
        .buffer_offsets_and_sizes
        .iter()
        .try_fold(0u64, |total, &(_, size)| {
            total.checked_add(size).ok_or_else(unsupported_layout)
        })?;
    let (events, chunks, values_bytes) = match layout.layout.as_ref() {
        Some(Layout::MiniBlockLayout(layout))
            if layout.dictionary.is_none()
                && layout.repetition_index_depth <= 1
                && layout.num_buffers <= 2
                && layout.rep_compression.as_ref().is_none_or(plain_levels)
                && layout.def_compression.as_ref().is_none_or(plain_levels)
                && layout.value_compression.as_ref().is_some_and(|codec| {
                    miniblock_values(codec, width.map(|width| width * 8), layout.num_buffers)
                }) =>
        {
            let buffers = lance_encoding::encodings::logical::primitive::MiniBlockBuffers::try_new(
                &page.buffer_offsets_and_sizes,
                layout,
            )?;
            if buffers.num_chunks() > layout.num_items {
                return Err(unsupported_layout());
            }
            (layout.num_items, buffers.num_chunks(), encoded)
        }
        Some(Layout::FullZipLayout(layout))
            if layout.bits_rep <= 16
                && layout.bits_def <= 16
                && layout.num_visible_items <= layout.num_items
                && layout
                    .value_compression
                    .as_ref()
                    .is_some_and(|codec| plain_codec(codec, width.map(|width| width * 8))) =>
        {
            (u64::from(layout.num_items), 1, encoded)
        }
        Some(Layout::ConstantLayout(layout))
            if layout.rep_compression.as_ref().is_none_or(plain_levels)
                && layout.def_compression.as_ref().is_none_or(plain_levels) =>
        {
            let events = page
                .num_rows
                .max(layout.num_rep_values)
                .max(layout.num_def_values);
            // The decoder can repeat an out-of-line variable-width scalar for
            // every visible leaf. Charging the whole page for each value
            // also covers the encoded scalar buffers and their offsets.
            let values = width
                .map_or_else(
                    || encoded.checked_mul(events),
                    |width| width.checked_mul(events),
                )
                .ok_or_else(unsupported_layout)?;
            (events, 1, values)
        }
        _ => return Err(unsupported_layout()),
    };
    // The list decoder keeps repetition/definition arrays, child offsets,
    // validity and decoded values while materializing Arrow output. Count
    // the entire physical page, including overlapping decode, split, and
    // assembled buffers. Binary child values use 64-bit offsets.
    let leaf_width = width.unwrap_or(8);
    let value_buffers = events
        .checked_mul(leaf_width + 1)
        .and_then(|bytes| bytes.checked_add(values_bytes))
        .and_then(|bytes| bytes.checked_mul(6));
    let levels = events.checked_mul(6 * (2 * std::mem::size_of::<u16>() as u64 + 8));
    let list_offsets = page
        .num_rows
        .checked_add(1)
        .and_then(|len| len.checked_mul(6 * 9));
    let chunk_index = chunk_workspace(chunks);
    [
        value_buffers,
        levels,
        list_offsets,
        chunk_index,
        encoded.checked_mul(2),
    ]
    .into_iter()
    .try_fold(0u64, |total, bytes| total.checked_add(bytes?))
    .ok_or_else(unsupported_layout)
}

fn plain_levels(codec: &CompressiveEncoding) -> bool {
    plain_codec(codec, Some(16)) || plain_rle(codec, 16)
}

fn miniblock_values(codec: &CompressiveEncoding, bits: Option<u64>, buffers: u64) -> bool {
    (buffers == 1 && plain_codec(codec, bits))
        || (buffers == 2 && bits.is_some_and(|bits| plain_rle(codec, bits)))
}

fn plain_rle(codec: &CompressiveEncoding, bits: u64) -> bool {
    let Some(Compression::Rle(rle)) = &codec.compression else {
        return false;
    };
    let flat = |codec: Option<&CompressiveEncoding>, bits| {
        matches!(codec.and_then(|codec| codec.compression.as_ref()),
            Some(Compression::Flat(flat)) if flat.bits_per_value == bits)
    };
    flat(rle.values.as_deref(), bits) && flat(rle.run_lengths.as_deref(), 8)
}

fn chunk_workspace(chunks: u64) -> Option<u64> {
    // Range and item descriptors, chunk instructions and per-buffer views can
    // coexist while a mini-block is scheduled and decoded.
    chunks.checked_mul(12 * std::mem::size_of::<u64>() as u64)
}

fn plain_codec(codec: &CompressiveEncoding, bits: Option<u64>) -> bool {
    match (&codec.compression, bits) {
        (Some(Compression::Flat(flat)), Some(bits)) => flat.bits_per_value == bits,
        (Some(Compression::InlineBitpacking(packed)), Some(bits)) => {
            packed.uncompressed_bits_per_value == bits
        }
        (Some(Compression::OutOfLineBitpacking(packed)), Some(bits)) => {
            packed.uncompressed_bits_per_value == bits
                && packed
                    .compressed_bits_per_value
                    .is_some_and(|width| width <= bits)
        }
        (Some(Compression::Constant(value)), Some(bits)) => value
            .value
            .as_ref()
            .is_some_and(|value| value.len() as u64 == bits / 8),
        (Some(Compression::Variable(variable)), None) => matches!(
            variable.offsets.as_deref().and_then(|codec| codec.compression.as_ref()),
            Some(Compression::Flat(flat)) if matches!(flat.bits_per_value, 32 | 64)
        ),
        _ => false,
    }
}

fn unsupported_layout() -> Error {
    Error::backpressure("cannot size the flat index page before decoding")
}
