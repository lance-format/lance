// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{borrow::Cow, ops::Range};

use arrow_schema::DataType;
use bytes::Bytes;
use lance_core::{Error, Result};

use crate::buffer::LanceBuffer;
use crate::compression::{
    DecompressionStrategy, DefaultDecompressionStrategy, PlanarDecompressionStrategy,
};
use crate::data::DataBlock;
use crate::decoder::{PageEncoding, PageInfo};
use crate::encodings::physical::block::{
    CompressionConfig, CompressionScheme, GeneralBufferCompressor,
};
use crate::format::metadata::page_layout::Layout;
use crate::format::metadata::{CompressiveEncoding, compressive_encoding::Compression};

use super::fullzip_decode::inspect_fullzip_frames;
use super::miniblock_decode::{MiniBlockBuffers, inspect_miniblock_frames};

/// Bound temporary decode memory and the final Arrow output for a flat page
/// range. The caller already owns the encoded buffers and reserves
/// `inspection_budget` for this synchronous inspection. The read callback
/// supplies slices of those buffers without I/O or copying.
#[doc(hidden)]
pub fn bounded_page_decode_bytes(
    data_type: &DataType,
    page: &PageInfo,
    rows: Range<u64>,
    encoded: u64,
    inspection_budget: u64,
    read: impl Fn(Range<u64>) -> Result<Bytes>,
    check_caller: impl Fn() -> Result<()>,
) -> Result<(u64, u64)> {
    bounded_page_ranges_decode_bytes(
        data_type,
        page,
        std::slice::from_ref(&rows),
        encoded,
        inspection_budget,
        read,
        check_caller,
    )
}

/// Bound temporary decode memory and the final Arrow output for one or more
/// disjoint flat row ranges within a single physical page.
#[doc(hidden)]
pub fn bounded_page_ranges_decode_bytes(
    data_type: &DataType,
    page: &PageInfo,
    ranges: &[Range<u64>],
    encoded: u64,
    inspection_budget: u64,
    read: impl Fn(Range<u64>) -> Result<Bytes>,
    check_caller: impl Fn() -> Result<()>,
) -> Result<(u64, u64)> {
    check_caller()?;
    if ranges.is_empty()
        || ranges
            .iter()
            .any(|rows| rows.start >= rows.end || rows.end > page.num_rows)
    {
        return Err(Error::invalid_input("count range is outside the data page"));
    }
    if page
        .buffer_offsets_and_sizes
        .iter()
        .any(|(start, size)| start.checked_add(*size).is_none())
    {
        return Err(Error::corrupt_file_named(
            "count data page",
            "count page byte range overflows",
        ));
    }
    let selected = ranges
        .iter()
        .try_fold(0u64, |sum, rows| sum.checked_add(rows.end - rows.start))
        .ok_or_else(|| Error::invalid_input("count range length overflows"))?;
    let width = data_type.primitive_width().or_else(|| match data_type {
        DataType::Boolean => Some(1),
        DataType::FixedSizeBinary(width) => usize::try_from(*width).ok(),
        _ => None,
    });
    // Variable Arrow arrays can use either offsets or inline view descriptors.
    let row_bytes = width.map_or(24, |width| width as u64 + 1);
    let levels = page.num_rows.saturating_mul(8);
    // Staging, scheduling and level buffers can exist concurrently with the
    // result. Repetition is rejected here so leaf counts cannot outgrow rows.
    let base_workspace = page
        .num_rows
        .saturating_mul(row_bytes)
        .saturating_mul(3)
        .saturating_add(levels.saturating_mul(3))
        .saturating_add(encoded.saturating_mul(2));
    admit(base_workspace, inspection_budget, "page decode workspace")?;
    let inspect = inspection_budget - base_workspace;

    let encoding = match &page.encoding {
        PageEncoding::Planar(layout) if layout.sparse().is_none() => {
            Cow::Owned(PageEncoding::from(layout.dense_execution_layout()?))
        }
        encoding => Cow::Borrowed(encoding),
    };
    let (values, extra) = match encoding.as_ref() {
        PageEncoding::Legacy(_) if width.is_some() => (0, 0),
        PageEncoding::Legacy(encoding) => (legacy_variable_bytes(encoding, encoded)?, 0),
        PageEncoding::Structural(layout) => match &layout.layout {
            Some(Layout::MiniBlockLayout(layout))
                if layout.rep_compression.is_none()
                    && layout.repetition_index_depth == 0
                    && layout.num_items == page.num_rows =>
            {
                let buffers = MiniBlockBuffers::try_new(&page.buffer_offsets_and_sizes, layout)?;
                let value_compression = layout
                    .value_compression
                    .as_ref()
                    .and_then(|codec| codec.compression.as_ref());
                let mut codec_workspace = 0;
                let mut decoded_values = 0u64;
                let mut unpacked_inner = 0u64;
                if let Some(Compression::General(general)) = value_compression {
                    let compression = general.compression.as_ref().ok_or_else(|| {
                        Error::corrupt_file_named("count data page", "missing mini-block codec")
                    })?;
                    let inner = general.values.as_deref().ok_or_else(|| {
                        Error::corrupt_file_named(
                            "count data page",
                            "missing inner mini-block codec",
                        )
                    })?;
                    let inner_fixed_bytes = fixed_miniblock_bytes(inner, layout.num_buffers)
                        .filter(|_| {
                            !matches!(inner.compression, Some(Compression::IntegerBitpacking(_)))
                        });
                    if layout.dictionary.is_some() {
                        let Some(index_bytes) = inner_fixed_bytes.filter(|&bytes| bytes <= 8)
                        else {
                            return Err(Error::backpressure(
                                "cannot bound the inner mini-block codec",
                            ));
                        };
                        if !matches!(inner.compression, Some(Compression::Flat(_))) {
                            unpacked_inner = page.num_rows.saturating_mul(index_bytes);
                        }
                    } else if simple_variable(inner) {
                        unpacked_inner = 0;
                    } else if let Some(inner_bytes) =
                        inner_fixed_bytes.filter(|&bytes| width.map(|w| w as u64) == Some(bytes))
                    {
                        if !matches!(inner.compression, Some(Compression::Flat(_))) {
                            unpacked_inner = page.num_rows.saturating_mul(inner_bytes);
                        }
                    } else {
                        return Err(Error::backpressure(
                            "cannot bound the inner mini-block codec",
                        ));
                    }
                    let index_workspace = buffers
                        .num_chunks()
                        .saturating_mul(64)
                        .saturating_add(layout.num_buffers.saturating_mul(128))
                        .saturating_add(4096);
                    admit(
                        index_workspace.saturating_add(unpacked_inner),
                        inspect,
                        "mini-block inspection",
                    )?;
                    let config =
                        CompressionConfig::new(compression.scheme().try_into()?, compression.level);
                    inspect_miniblock_frames(layout, buffers, ranges, &read, |frame| {
                        check_caller()?;
                        let (bytes, workspace) = compressed_frame_bound(
                            config,
                            frame,
                            inspect - index_workspace,
                            &check_caller,
                        )?;
                        decoded_values = decoded_values.saturating_add(bytes);
                        codec_workspace = codec_workspace.max(workspace);
                        admit(
                            decoded_values
                                .saturating_add(unpacked_inner)
                                .saturating_add(codec_workspace),
                            inspect,
                            "mini-block decode",
                        )
                    })?;
                }
                if let Some(dictionary) = layout.dictionary.as_ref() {
                    if !matches!(value_compression, Some(Compression::General(_)))
                        && layout
                            .value_compression
                            .as_ref()
                            .and_then(|codec| fixed_miniblock_bytes(codec, layout.num_buffers))
                            .filter(|&bytes| bytes <= 8)
                            .is_none()
                    {
                        return Err(Error::backpressure(
                            "cannot bound the dictionary index codec",
                        ));
                    }
                    let (start, size) = buffers.dictionary.ok_or_else(|| {
                        Error::corrupt_file_named("count data page", "missing dictionary")
                    })?;
                    let base = DefaultDecompressionStrategy::default();
                    let planar = PlanarDecompressionStrategy::new(&base);
                    let strategy: &dyn DecompressionStrategy =
                        if matches!(page.encoding, PageEncoding::Planar(_)) {
                            &planar
                        } else {
                            &base
                        };
                    let (workspace, largest) = count_dictionary(
                        strategy,
                        dictionary,
                        read(start..start + size)?,
                        layout.num_dictionary_items,
                        width,
                        inspect,
                        &check_caller,
                    )?;
                    (
                        largest.saturating_mul(selected),
                        workspace
                            .saturating_add(codec_workspace)
                            .saturating_add(decoded_values)
                            .saturating_add(unpacked_inner),
                    )
                } else if matches!(value_compression, Some(Compression::General(_))) {
                    // Fixed-width inner codecs (such as byte-stream split,
                    // inline bitpacking, or RLE) can hold both the inflated
                    // General frame and an unpacked chunk buffer concurrently.
                    (
                        decoded_values.max(unpacked_inner),
                        decoded_values
                            .saturating_add(unpacked_inner)
                            .saturating_add(codec_workspace),
                    )
                } else if width.is_some() {
                    (0, 0)
                } else {
                    (
                        variable_bytes(layout.value_compression.as_ref(), encoded)?,
                        0,
                    )
                }
            }
            Some(Layout::FullZipLayout(layout))
                if layout.bits_rep == 0 && u64::from(layout.num_items) == page.num_rows =>
            {
                let compression = layout.value_compression.as_ref();
                if let Some(Compression::General(general)) =
                    compression.and_then(|codec| codec.compression.as_ref())
                {
                    let settings = general.compression.as_ref().ok_or_else(|| {
                        Error::corrupt_file_named("count data page", "missing full-zip codec")
                    })?;
                    if general
                        .values
                        .as_deref()
                        .is_some_and(|inner| !simple_variable(inner))
                    {
                        return Err(Error::backpressure("cannot bound the inner full-zip codec"));
                    }
                    let config =
                        CompressionConfig::new(settings.scheme().try_into()?, settings.level);
                    let mut sum = 0u64;
                    inspect_fullzip_frames(
                        layout,
                        &page.buffer_offsets_and_sizes,
                        page.num_rows,
                        ranges,
                        &read,
                        |frame| {
                            let (bytes, workspace) =
                                compressed_frame_bound(config, frame, inspect, &check_caller)?;
                            sum = sum.saturating_add(bytes);
                            admit(sum.saturating_add(workspace), inspect, "full-zip decode")?;
                            Ok((bytes, workspace))
                        },
                        &check_caller,
                    )?
                } else if width.is_some() {
                    (0, 0)
                } else {
                    (variable_bytes(compression, encoded)?, 0)
                }
            }
            Some(Layout::ConstantLayout(layout))
                if layout.num_rep_values == 0 && layout.num_def_values <= page.num_rows =>
            {
                // A buffered scalar contains the Arrow value buffers of
                // one row. Variable-width decoding can copy its value into
                // every selected row, including when the file stores it once.
                let scalar_bytes = match (
                    width,
                    &layout.inline_value,
                    page.buffer_offsets_and_sizes.as_ref(),
                ) {
                    (None, None, [(_, bytes)] | [(_, bytes), _, _]) => *bytes,
                    (None, Some(inline), _) => inline.len() as u64,
                    _ => 0,
                };
                (scalar_bytes.saturating_mul(selected), 0)
            }
            _ => {
                return Err(Error::backpressure(
                    "cannot bound the selected count page layout",
                ));
            }
        },
        PageEncoding::Planar(_) => {
            return Err(Error::backpressure(
                "cannot bound a sparse planar count page",
            ));
        }
    };
    let output = selected
        .saturating_add(1)
        .saturating_mul(row_bytes)
        .saturating_add(values);
    let temporary = base_workspace
        .saturating_add(extra)
        .saturating_add(output.saturating_mul(2));
    admit(
        temporary.saturating_add(output),
        inspection_budget,
        "page and output",
    )?;
    Ok((temporary, output))
}

fn admit(bytes: u64, budget: u64, work: &str) -> Result<()> {
    if bytes > budget {
        return Err(Error::backpressure(format!(
            "count {work} requires {bytes} bytes with {budget} bytes available"
        )));
    }
    Ok(())
}

fn simple_variable(encoding: &CompressiveEncoding) -> bool {
    matches!(&encoding.compression, Some(Compression::Variable(_)))
}

fn fixed_miniblock_bytes(encoding: &CompressiveEncoding, num_buffers: u64) -> Option<u64> {
    match (&encoding.compression, num_buffers) {
        (Some(Compression::Flat(flat)), 1)
            if matches!(flat.bits_per_value, 8 | 16 | 32 | 64 | 128) =>
        {
            Some(flat.bits_per_value / 8)
        }
        (Some(Compression::InlineBitpacking(packed)), 1)
            if matches!(packed.uncompressed_bits_per_value, 8 | 16 | 32 | 64) =>
        {
            Some(packed.uncompressed_bits_per_value / 8)
        }
        (Some(Compression::IntegerBitpacking(packed)), 1)
            if matches!(packed.bits_per_value, 8 | 16 | 32 | 64) =>
        {
            Some(u64::from(packed.bits_per_value / 8))
        }
        (Some(Compression::ByteStreamSplit(split)), 1)
            if matches!(split.bits_per_value, 16 | 32 | 64) =>
        {
            Some(split.bits_per_value / 8)
        }
        (Some(Compression::Rle(rle)), 2) => {
            let flat_bits = |codec: Option<&CompressiveEncoding>| match codec
                .and_then(|c| c.compression.as_ref())
            {
                Some(Compression::Flat(flat)) => Some(flat.bits_per_value),
                _ => None,
            };
            match (
                flat_bits(rle.values.as_deref()),
                flat_bits(rle.run_lengths.as_deref()),
            ) {
                (Some(bits @ (8 | 16 | 32 | 64)), Some(8)) => Some(bits / 8),
                _ => None,
            }
        }
        _ => None,
    }
}

fn variable_bytes(encoding: Option<&CompressiveEncoding>, encoded: u64) -> Result<u64> {
    match encoding.and_then(|value| value.compression.as_ref()) {
        Some(Compression::Variable(_)) => Ok(encoded),
        Some(Compression::Fsst(_)) => Ok(encoded.saturating_mul(8)),
        _ => Err(Error::backpressure(
            "cannot bound this variable-width page codec",
        )),
    }
}

fn compressed_frame_bound(
    config: CompressionConfig,
    bytes: &[u8],
    budget: u64,
    check_caller: &impl Fn() -> Result<()>,
) -> Result<(u64, u64)> {
    if bytes.is_empty() {
        return Ok((0, 0));
    }
    let compressor = GeneralBufferCompressor::get_compressor(config)?;
    match config.scheme {
        CompressionScheme::None => Ok((bytes.len() as u64, 0)),
        CompressionScheme::Lz4 | CompressionScheme::Zstd => {
            match compressor.exact_decompressed_size_of_value(bytes) {
                Some(decoded) => {
                    // Prefixed Zstd decodes directly into the admitted output,
                    // with a reusable bulk context and no streaming window.
                    let workspace = if config.scheme == CompressionScheme::Zstd {
                        1 << 20
                    } else {
                        0
                    };
                    admit(
                        decoded.saturating_add(workspace),
                        budget,
                        "compressed frame",
                    )?;
                    Ok((decoded, workspace))
                }
                None if config.scheme == CompressionScheme::Zstd => {
                    raw_zstd_bound(bytes, budget, check_caller)
                }
                None => Err(Error::corrupt_file_named(
                    "count data page",
                    "invalid LZ4 length prefix",
                )),
            }
        }
        _ => Err(Error::backpressure(
            "cannot bound this compressed count frame",
        )),
    }
}

#[cfg(feature = "zstd")]
fn raw_zstd_bound(
    bytes: &[u8],
    budget: u64,
    check_caller: &impl Fn() -> Result<()>,
) -> Result<(u64, u64)> {
    use std::io::Read;

    // Cover the decoder context, input and output blocks, and the accepted
    // window. Keep the window proportional to the inspection budget.
    const CONTEXT_AND_BLOCKS: u64 = 1 << 20;
    let max_window = (budget.saturating_sub(CONTEXT_AND_BLOCKS) / 16).min(1 << 23);
    let log = max_window
        .checked_ilog2()
        .filter(|log| *log >= 10)
        .ok_or_else(|| Error::backpressure("count cannot admit a Zstd window"))?;
    let workspace = CONTEXT_AND_BLOCKS + (4 << log);
    admit(workspace, budget, "Zstd inspection")?;
    let mut decoder = zstd::stream::read::Decoder::new(bytes)?;
    decoder.window_log_max(log)?;
    let mut output = [0u8; 32 * 1024];
    let mut decoded = 0u64;
    loop {
        check_caller()?;
        let bytes_read = decoder.read(&mut output).map_err(|_| {
            Error::backpressure("count cannot decode the raw Zstd stream within its window")
        })?;
        if bytes_read == 0 {
            return Ok((decoded, workspace));
        }
        // The stream walks every frame. A content size in the first header
        // says nothing about trailing frames.
        decoded = decoded.saturating_add(bytes_read as u64);
        admit(decoded.saturating_add(workspace), budget, "raw Zstd stream")?;
    }
}

#[cfg(not(feature = "zstd"))]
fn raw_zstd_bound(_: &[u8], _: u64, _: &impl Fn() -> Result<()>) -> Result<(u64, u64)> {
    Err(Error::not_supported("Zstd support is disabled"))
}
fn legacy_variable_bytes(encoding: &crate::format::pb::ArrayEncoding, encoded: u64) -> Result<u64> {
    use crate::format::pb::{array_encoding::ArrayEncoding, nullable::Nullability};
    let missing = || Error::backpressure("count legacy page has no value encoding");
    match encoding.array_encoding.as_ref() {
        Some(ArrayEncoding::Binary(layout))
            if matches!(
                layout.bytes.as_deref().and_then(|bytes| bytes.array_encoding.as_ref()),
                Some(ArrayEncoding::Flat(bytes)) if bytes.compression.is_none()
            ) =>
        {
            Ok(encoded)
        }
        Some(ArrayEncoding::Fsst(layout)) => {
            legacy_variable_bytes(layout.binary.as_deref().ok_or_else(missing)?, encoded)
                .map(|raw| raw.saturating_mul(8))
        }
        Some(ArrayEncoding::Nullable(layout)) => match layout.nullability.as_ref() {
            Some(Nullability::NoNulls(values)) => {
                legacy_variable_bytes(values.values.as_deref().ok_or_else(missing)?, encoded)
            }
            Some(Nullability::SomeNulls(values)) => {
                legacy_variable_bytes(values.values.as_deref().ok_or_else(missing)?, encoded)
            }
            Some(Nullability::AllNulls(_)) => Ok(0),
            None => Err(missing()),
        },
        _ => Err(Error::backpressure(
            "count cannot bound this legacy variable-width page codec",
        )),
    }
}

fn count_dictionary(
    strategy: &dyn DecompressionStrategy,
    encoding: &CompressiveEncoding,
    bytes: Bytes,
    entries: u64,
    fixed_width: Option<usize>,
    budget: u64,
    check_caller: &impl Fn() -> Result<()>,
) -> Result<(u64, u64)> {
    let (decoded, codec_memory) = match encoding.compression.as_ref() {
        Some(Compression::Fsst(_)) => {
            if fixed_width.is_some() {
                return Err(Error::corrupt_file_named(
                    "count dictionary",
                    "FSST requires variable-width dictionary items",
                ));
            }
            (
                variable_bytes(Some(encoding), bytes.len() as u64)?,
                std::mem::size_of::<fsst::fsst::FsstDecompressor>() as u64,
            )
        }
        Some(Compression::General(general)) => {
            let compression = general.compression.ok_or_else(|| {
                Error::corrupt_file_named("count dictionary", "missing block compressor")
            })?;
            compressed_frame_bound(
                CompressionConfig::new(compression.scheme().try_into()?, compression.level),
                &bytes,
                budget,
                check_caller,
            )?
        }
        _ => match fixed_width {
            Some(width) => (entries.saturating_mul(width as u64), 0),
            None => (variable_bytes(Some(encoding), bytes.len() as u64)?, 0),
        },
    };
    let dictionary_workspace = decoded
        .saturating_mul(4)
        .saturating_add(entries.saturating_add(1).saturating_mul(32))
        .saturating_add(codec_memory);
    if fixed_width.is_some() {
        return Ok((dictionary_workspace, 0));
    }
    admit(dictionary_workspace, budget, "dictionary inspection")?;
    if let Some(Compression::General(general)) = encoding.compression.as_ref()
        && let Some(inner) = general.values.as_ref()
        && !simple_variable(inner)
    {
        return Err(Error::backpressure(
            "cannot bound the inner dictionary codec",
        ));
    }
    let decoder = strategy.create_block_decompressor(encoding)?;
    let dictionary = decoder.decompress(Some(LanceBuffer::from_bytes(bytes, 1)), entries)?;
    check_caller()?;
    let DataBlock::VariableWidth(dictionary) = dictionary else {
        return Err(Error::backpressure(
            "count cannot bound the decoded dictionary layout",
        ));
    };
    let offset_width = match dictionary.bits_per_offset {
        32 => 4,
        64 => 8,
        _ => return Err(Error::backpressure("count cannot bound dictionary offsets")),
    };
    let expected = entries
        .saturating_add(1)
        .saturating_mul(offset_width as u64);
    if dictionary.offsets.len() as u64 != expected {
        return Err(Error::corrupt_file_named(
            "count dictionary",
            "invalid offset buffer",
        ));
    }
    let mut offsets = dictionary
        .offsets
        .as_ref()
        .chunks_exact(offset_width)
        .map(|offset| {
            if offset_width == 4 {
                u64::from(u32::from_le_bytes(offset.try_into().unwrap()))
            } else {
                u64::from_le_bytes(offset.try_into().unwrap())
            }
        });
    let mut last = offsets.next().unwrap_or(0);
    if last != 0 {
        return Err(Error::corrupt_file_named(
            "count dictionary",
            "nonzero first offset",
        ));
    }
    let mut largest = 0;
    for offset in offsets {
        if offset < last || offset > dictionary.data.len() as u64 {
            return Err(Error::corrupt_file_named(
                "count dictionary",
                "invalid value offset",
            ));
        }
        largest = largest.max(offset - last);
        last = offset;
    }
    Ok((dictionary_workspace, largest))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsst_dictionary_count_bounds_expansion_before_inspection() {
        use crate::compression::BlockCompressor;
        use crate::encodings::physical::fsst::FsstBlockEncoder;
        use crate::format::{EncodingUtils, planar::from_dense_execution};
        use crate::repdef::DefinitionInterpretation;
        use arrow_array::StringArray;
        use std::sync::Arc;

        let item = "dictionary".repeat(4096);
        let values = StringArray::from(vec!["", item.as_str()]);
        let (payload, encoding) = FsstBlockEncoder
            .compress(DataBlock::from_array(values))
            .unwrap();
        let payload = Bytes::copy_from_slice(&payload.unwrap());
        let size = payload.len() as u64;
        let layout = EncodingUtils::miniblock_layout(
            None,
            None,
            EncodingUtils::flat(32),
            0,
            1,
            Some((encoding, 2)),
            &[DefinitionInterpretation::AllValidItem],
            16,
            true,
        );
        let page = PageInfo {
            num_rows: 16,
            priority: 0,
            encoding: from_dense_execution(layout).unwrap().into(),
            buffer_offsets_and_sizes: Arc::from([(0, 0), (0, 0), (0, size)]),
        };
        let measure = |budget| {
            bounded_page_decode_bytes(
                &DataType::Utf8,
                &page,
                3..11,
                size,
                budget,
                |range| Ok(payload.slice(range.start as usize..range.end as usize)),
                || Ok(()),
            )
        };
        let (temporary, output) = measure(u64::MAX).unwrap();
        assert!(output >= 8 * item.len() as u64);
        assert!(temporary >= 2 * output + 8 * size);
        // Enough for the page and its encoded bytes, too little to expand the dictionary.
        let error = measure(16 * size).unwrap_err();
        assert!(error.is_backpressure());
        assert!(
            error.to_string().contains("dictionary inspection"),
            "{error}"
        );
    }

    #[test]
    fn constant_string_count_charges_the_repeated_value() {
        use crate::format::EncodingUtils;
        use crate::repdef::DefinitionInterpretation;
        use arrow_array::{ArrayRef, StringArray};
        use std::sync::Arc;

        let value = "region-west".repeat(64);
        let scalar: ArrayRef = Arc::new(StringArray::from_iter_values([value.as_str()]));
        let encoded =
            Bytes::from(lance_arrow::scalar::encode_scalar_value_buffer(&scalar).unwrap());
        let size = encoded.len() as u64;
        let page = PageInfo {
            num_rows: 256,
            priority: 0,
            encoding: EncodingUtils::constant_layout(
                &[DefinitionInterpretation::AllValidItem],
                None,
            )
            .into(),
            buffer_offsets_and_sizes: Arc::from([(0, size)]),
        };
        let rows = 64..192;
        let expected_values = (rows.end - rows.start) * value.len() as u64;
        let measure = |budget| {
            bounded_page_decode_bytes(
                &DataType::Utf8,
                &page,
                rows.clone(),
                size,
                budget,
                |range| Ok(encoded.slice(range.start as usize..range.end as usize)),
                || Ok(()),
            )
        };
        assert!(measure(64 << 10).unwrap_err().is_backpressure());
        let (_, output) = measure(512 << 10).unwrap();
        assert!(output >= expected_values);
    }

    #[cfg(feature = "zstd")]
    fn raw_frame(size: usize, include_size: bool) -> Vec<u8> {
        use std::io::Write;
        let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 0).unwrap();
        encoder.include_contentsize(include_size).unwrap();
        encoder.set_pledged_src_size(Some(size as u64)).unwrap();
        encoder.write_all(&vec![b'a'; size]).unwrap();
        encoder.finish().unwrap()
    }

    #[test]
    #[cfg(feature = "zstd")]
    fn counts_every_raw_zstd_frame_even_with_a_declared_first_size() {
        let mut encoded = raw_frame(2048, true);
        assert_eq!(
            zstd::zstd_safe::get_frame_content_size(&encoded).unwrap(),
            Some(2048)
        );
        let tail = raw_frame(4096, false);
        assert_eq!(
            zstd::zstd_safe::get_frame_content_size(&tail).unwrap(),
            None
        );
        encoded.extend(tail);
        assert_eq!(
            raw_zstd_bound(&encoded, 4 << 20, &|| Ok(())).unwrap().0,
            6144
        );
        assert!(
            raw_zstd_bound(&encoded, 64 << 10, &|| Ok(()))
                .unwrap_err()
                .is_backpressure()
        );
    }

    #[test]
    #[cfg(feature = "zstd")]
    fn refuses_a_large_declared_zstd_output_before_decode() {
        let encoded = (128u64 << 20).to_le_bytes();
        let config = CompressionConfig::new(CompressionScheme::Zstd, None);
        assert!(
            compressed_frame_bound(config, &encoded, 8 << 20, &|| Ok(()))
                .unwrap_err()
                .is_backpressure()
        );
    }
}
