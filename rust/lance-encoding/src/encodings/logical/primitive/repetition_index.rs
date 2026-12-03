// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The repetition index buffer of a dense mini-block page.

use std::ops::Range;

use bytes::Bytes;
use lance_core::{Error, Result};
use prost::encoding::{encoded_len_varint, message};

use super::chunk_index::{PrefixSums, build_checked_nested_rep, parse_nested_rep};
use crate::buffer::LanceBuffer;
use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock};
use crate::encoder::DEFAULT_PAGE_BUFFER_ALIGNMENT;
use crate::encodings::physical::sequence::{
    BlockCost, SequenceDecoder, SequenceMetadata, select_block_codec,
};
use crate::encodings::physical::{checked_fixed_values, try_vec_with_capacity};
use crate::format::metadata::CompressiveEncoding;

#[derive(Debug)]
pub(super) struct RepetitionIndex {
    range: Range<u64>,
    stride: usize,
    /// Top-level row count of the 2.3 dense Planar page this index belongs to.
    ///
    /// Stable 2.1/2.2 pages have no such declaration and keep the historical row
    /// mapping, so this is `None` for them.
    planar_page_rows: Option<u64>,
    packed: Option<PackedIndex>,
}

#[derive(Debug)]
struct PackedIndex {
    decoder: SequenceDecoder,
    num_chunks: usize,
    page_rows: u64,
}

fn corrupt(details: impl Into<String>) -> Error {
    Error::corrupt_file_named("miniblock repetition index", details)
}

impl RepetitionIndex {
    pub(super) fn flat(
        (offset, size): (u64, u64),
        depth: u16,
        planar_page_rows: Option<u64>,
    ) -> Result<Self> {
        if depth == 0 {
            return Err(corrupt("index buffer requires positive depth"));
        }
        let end = offset.checked_add(size).ok_or_else(|| {
            corrupt(format!(
                "index range overflows: offset={offset}, size={size}"
            ))
        })?;
        Ok(Self {
            range: offset..end,
            stride: usize::from(depth) + 1,
            planar_page_rows,
            packed: None,
        })
    }

    pub(super) fn with_encoding(
        mut self,
        encoding: &CompressiveEncoding,
        metadata_size: u64,
    ) -> Result<Self> {
        // Only a 2.3 dense Planar page declares the rows a packed index must cover.
        let page_rows = self
            .planar_page_rows
            .ok_or_else(|| corrupt("packed repetition index requires a dense Planar page"))?;
        // The dense 2.3 metadata buffer has one u32 word for each chunk.
        if metadata_size == 0 || !metadata_size.is_multiple_of(4) {
            return Err(corrupt(format!(
                "{metadata_size} bytes cannot contain dense chunk metadata words"
            )));
        }
        let num_chunks = metadata_size / 4;
        if page_rows == 0 || page_rows.div_ceil(u64::from(u16::MAX)) > num_chunks {
            return Err(corrupt(format!(
                "{page_rows} rows do not fit the level counts of {num_chunks} chunks"
            )));
        }
        let num_values = num_chunks
            .checked_mul(self.stride.div_ceil(2) as u64)
            .ok_or_else(|| corrupt("packed value count overflows"))?;
        let num_chunks =
            usize::try_from(num_chunks).map_err(|_| corrupt("chunk count does not fit usize"))?;
        if num_values > (isize::MAX as u64) / 4 {
            return Err(corrupt("packed value byte length exceeds isize::MAX"));
        }
        let decoder = SequenceDecoder::try_new(encoding, 32, num_values)?;
        if decoder.requires_payload() == self.range.is_empty() {
            return Err(corrupt(format!(
                "{}-byte index buffer disagrees with the descriptor's payload requirement",
                self.range.end - self.range.start
            )));
        }
        self.packed = Some(PackedIndex {
            decoder,
            num_chunks,
            page_rows,
        });
        Ok(self)
    }

    pub(super) fn payload_range(&self) -> Option<Range<u64>> {
        // A metadata-only codec keeps the logical buffer ordinal but needs no I/O.
        (self.packed.is_none() || !self.range.is_empty()).then(|| self.range.clone())
    }

    pub(super) fn decode(
        &self,
        bytes: Option<Bytes>,
        num_chunks: usize,
    ) -> Result<(PrefixSums, Box<[u8]>)> {
        let Some(packed) = &self.packed else {
            let bytes = bytes.as_deref().unwrap_or_default();
            let (row_starts, has_trailer) = match self.planar_page_rows {
                Some(page_rows) => self.decode_planar_flat(bytes, page_rows)?,
                None => self.decode_stable_flat(bytes)?,
            };
            if row_starts.num_chunks() != num_chunks {
                return Err(corrupt(format!(
                    "repetition index covers {} chunks but the page has {num_chunks} chunks",
                    row_starts.num_chunks(),
                )));
            }
            return Ok((row_starts, has_trailer));
        };
        let expected = self.range.end - self.range.start;
        let actual = bytes.as_ref().map_or(0, |b| b.len() as u64);
        if actual != expected || bytes.is_some() != (expected > 0) {
            return Err(corrupt(format!(
                "index buffer returned {actual} bytes, expected {expected}"
            )));
        }
        if num_chunks != packed.num_chunks {
            return Err(corrupt(format!(
                "index covers {} chunks but metadata contains {num_chunks}",
                packed.num_chunks
            )));
        }
        let words_per_chunk = self.stride.div_ceil(2);
        match packed.decoder.metadata() {
            Some(SequenceMetadata::Constant(value)) => self.decode_words(packed, |_| value as u32),
            Some(SequenceMetadata::Range { start, step }) => {
                // The typed decoder has already checked the last value against u32::MAX.
                self.decode_words(packed, |i| (start + step * i as u64) as u32)
            }
            _ => {
                let decoded = packed
                    .decoder
                    .decode(bytes.map(|bytes| LanceBuffer::from_bytes(bytes, 1)))?;
                let DataBlock::FixedWidth(decoded) = decoded else {
                    return Err(corrupt("expected a fixed-width u32 block"));
                };
                if decoded.bits_per_value != 32
                    || decoded.num_values != (num_chunks * words_per_chunk) as u64
                {
                    return Err(corrupt(format!(
                        "decoded {} {}-bit values for {num_chunks} chunks of {words_per_chunk} words",
                        decoded.num_values, decoded.bits_per_value
                    )));
                }
                let values = checked_fixed_values::<u32>(&decoded, "Mini-block repetition index")?;
                self.decode_words(packed, |i| values[i])
            }
        }
    }

    fn decode_words(
        &self,
        packed: &PackedIndex,
        word_at: impl Fn(usize) -> u32,
    ) -> Result<(PrefixSums, Box<[u8]>)> {
        let words_per_chunk = self.stride.div_ceil(2);
        let has_unused_half = !self.stride.is_multiple_of(2);
        build_checked_nested_rep(
            (0..packed.num_chunks).map(|chunk| {
                let base = chunk * words_per_chunk;
                if has_unused_half && word_at(base + words_per_chunk - 1) >> 16 != 0 {
                    return Err(corrupt(format!(
                        "nonzero unused high half of packed chunk {chunk}"
                    )));
                }
                let first = word_at(base);
                let ends = u32::from(first as u16);
                let partial = first >> 16;
                if ends + partial > u32::from(u16::MAX) {
                    return Err(corrupt(format!(
                        "chunk {chunk} has {ends} row ends and {partial} partial events, exceeding u16 levels"
                    )));
                }
                Ok((u64::from(ends), partial != 0))
            }),
            packed.page_rows,
        )
    }

    /// Decodes the flat u64 index of a stable 2.1/2.2 page.
    ///
    /// These pages declare no row count, so the historical mapping is kept as is.
    fn decode_stable_flat(&self, bytes: &[u8]) -> Result<(PrefixSums, Box<[u8]>)> {
        if !bytes.len().is_multiple_of(8) {
            return Err(corrupt(format!(
                "repetition index has {} bytes, which is not a whole number of u64 words",
                bytes.len(),
            )));
        }
        Ok(parse_nested_rep(bytes, self.stride))
    }

    /// Decodes the flat u64 index of a 2.3 dense Planar page.
    ///
    /// The page declares its top-level row count, so a truncated or inconsistent
    /// index is rejected instead of read as a wrong row mapping.
    fn decode_planar_flat(&self, bytes: &[u8], page_rows: u64) -> Result<(PrefixSums, Box<[u8]>)> {
        const WORD: usize = std::mem::size_of::<u64>();
        if !bytes.len().is_multiple_of(WORD) {
            return Err(corrupt(format!(
                "{} bytes are not a whole number of {WORD}-byte words",
                bytes.len()
            )));
        }
        let (words, _) = bytes.as_chunks::<WORD>();
        if !words.len().is_multiple_of(self.stride) {
            return Err(corrupt(format!(
                "{} words are not a whole number of {}-word chunk entries",
                words.len(),
                self.stride
            )));
        }
        // Read the two counts straight from the little-endian words; the remaining
        // entries of a deep index are not needed for the row mapping.
        build_checked_nested_rep(
            words.chunks_exact(self.stride).map(|chunk| {
                Ok((
                    u64::from_le_bytes(chunk[0]),
                    u64::from_le_bytes(chunk[1]) != 0,
                ))
            }),
            page_rows,
        )
    }
}

/// Selects one block for the packed pairs. The flat index remains when the
/// counts do not fit or the descriptor and aligned payload cost at least as much.
pub(super) fn compress_repetition_index(
    flat: &LanceBuffer,
    depth: u32,
) -> Result<Option<(LanceBuffer, CompressiveEncoding)>> {
    let stride = usize::from(u16::try_from(depth).map_err(|_| {
        Error::internal(format!(
            "Mini-block repetition index depth {depth} exceeds u16"
        ))
    })?) + 1;
    let (words, remainder) = flat.as_ref().as_chunks::<8>();
    if depth == 0
        || words.is_empty()
        || !remainder.is_empty()
        || !words.len().is_multiple_of(stride)
    {
        return Err(Error::internal(format!(
            "Invalid flat mini-block repetition index: depth={depth}, bytes={}",
            flat.len()
        )));
    }
    let num_chunks = words.len() / stride;
    let packed_count = num_chunks * stride.div_ceil(2);
    let mut packed = try_vec_with_capacity(packed_count as u64, "Packed mini-block index")?;
    for chunk in words.chunks_exact(stride) {
        // Row ends consume events up to the final row end. The partial count
        // comes from the remaining events. Both counts together fit in the
        // chunk's u16 level count, including events without leaf values.
        if u64::from_le_bytes(chunk[0])
            .checked_add(u64::from_le_bytes(chunk[1]))
            .is_none_or(|total| total > u64::from(u16::MAX))
        {
            return Ok(None);
        }
        for pair in chunk.chunks(2) {
            let low = u64::from_le_bytes(pair[0]);
            let high = pair.get(1).copied().map_or(0, u64::from_le_bytes);
            let (Ok(low), Ok(high)) = (u16::try_from(low), u16::try_from(high)) else {
                return Ok(None);
            };
            packed.push(u32::from(low) | (u32::from(high) << 16));
        }
    }
    let data = FixedWidthDataBlock {
        data: LanceBuffer::reinterpret_vec(packed),
        bits_per_value: 32,
        num_values: packed_count as u64,
        block_info: BlockInfo::new(),
    };
    // The file sink uses this same alignment for the existing index buffer.
    // Choose the generic codec before comparing the descriptor and payload sizes.
    let codec = select_block_codec(
        &data,
        &[0..packed_count],
        &Default::default(),
        BlockCost::new(0, DEFAULT_PAGE_BUFFER_ALIGNMENT),
        false,
    )?;
    let (payload, encoding) = codec.compress(data)?;
    let buffer = payload.unwrap_or_else(LanceBuffer::empty);
    let buffer_cost = |len: usize| {
        len.next_multiple_of(DEFAULT_PAGE_BUFFER_ALIGNMENT as usize)
            + encoded_len_varint(len as u64)
    };
    // Include the DenseChunkLevels field tag and length prefix as well as the descriptor.
    let compressed_cost = buffer_cost(buffer.len()) + message::encoded_len(4, &encoding);
    Ok((compressed_cost < buffer_cost(flat.len())).then_some((buffer, encoding)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::EncodingUtils;
    use rstest::rstest;

    fn flat_words(words: &[u64]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    fn packed_repetition_index_golden_depth_two() {
        // Three entries per chunk. The second entry controls the row trailer
        // even when the third is nonzero. Chunk 1 contains only a continuation.
        let golden = Bytes::from_static(&[
            3, 0, 7, 0, 99, 0, 0, 0, 0, 0, 255, 255, 4, 0, 0, 0, 1, 0, 0, 0, 9, 0, 0, 0, 255, 255,
            0, 0, 1, 0, 0, 0,
        ]);
        let flat = Bytes::from(flat_words(&[3, 7, 99, 0, 65535, 4, 1, 0, 9, 65535, 0, 1]));
        let (packed, packed_flags) =
            RepetitionIndex::flat((0, golden.len() as u64), 2, Some(65539))
                .unwrap()
                .with_encoding(&EncodingUtils::flat(32, None), 16)
                .unwrap()
                .decode(Some(golden), 4)
                .unwrap();
        let (flat, flat_flags) = RepetitionIndex::flat((0, flat.len() as u64), 2, Some(65539))
            .unwrap()
            .decode(Some(flat), 4)
            .unwrap();
        let expected_starts = [0, 4, 4, 4, 65539];
        for (chunk, expected) in expected_starts.into_iter().enumerate() {
            assert_eq!(packed.get(chunk), expected);
            assert_eq!(flat.get(chunk), expected);
        }
        assert_eq!(*packed_flags, [0b0000_0011]);
        assert_eq!(flat_flags, packed_flags);
        assert_eq!(packed.find(4), 1);
    }

    #[test]
    fn packed_repetition_index_preserves_all_counts() {
        const RECORD: [u64; 3] = [2, 65_533, 42];
        let words: Vec<_> = RECORD.repeat(128);
        let data = LanceBuffer::from(flat_words(&words));
        let (payload, encoding) = compress_repetition_index(&data, 2).unwrap().unwrap();
        let decoder = SequenceDecoder::try_new(&encoding, 32, 256).unwrap();
        let payload = decoder.requires_payload().then_some(payload);
        let DataBlock::FixedWidth(decoded) = decoder.decode(payload).unwrap() else {
            panic!("expected a u32 block");
        };
        let values = checked_fixed_values::<u32>(&decoded, "Packed repetition index").unwrap();
        // The partial count is not a flag in the payload, and the third count
        // starts a new word in every chunk.
        assert_eq!(values.as_ref(), [0xFFFD_0002, 42].repeat(128));

        let unrepresentable = LanceBuffer::from(flat_words(&[2, 0, 65536]));
        assert!(
            compress_repetition_index(&unrepresentable, 2)
                .unwrap()
                .is_none()
        );
        let equal_alignment = LanceBuffer::from(flat_words(&[7, 1, 0, 17, 3, 0]));
        assert!(
            compress_repetition_index(&equal_alignment, 1)
                .unwrap()
                .is_none()
        );
    }

    #[rstest]
    #[case::unused_half(&[3, 0, 0, 0, 1, 0, 1, 0], 2, 3, "unused high half")]
    #[case::initial_chunk_without_rows(&[0, 0, 0, 0], 1, 1, "invalid row mapping")]
    #[case::too_many_events(&[255, 255, 1, 0], 1, 65535, "exceeding u16 levels")]
    #[case::final_trailer(&[2, 0, 1, 0], 1, 3, "final trailer=true")]
    #[case::wrong_row_total(&[2, 0, 0, 0], 1, 3, "expected 3 rows")]
    #[case::truncated_block(&[2, 0, 0], 1, 2, "has 3 bytes, expected 4")]
    fn packed_repetition_index_rejects_invalid_payload(
        #[case] bytes: &'static [u8],
        #[case] depth: u16,
        #[case] rows: u64,
        #[case] message: &str,
    ) {
        let index = RepetitionIndex::flat((0, bytes.len() as u64), depth, Some(rows))
            .unwrap()
            .with_encoding(&EncodingUtils::flat(32, None), 4)
            .unwrap();
        let error = index
            .decode(Some(Bytes::from_static(bytes)), 1)
            .unwrap_err();
        assert!(matches!(
            error,
            Error::CorruptFile { .. } | Error::InvalidInput { .. }
        ));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn packed_repetition_index_checks_range_and_cardinality_before_reading() {
        let error = RepetitionIndex::flat((u64::MAX, 1), 1, Some(1)).unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(error.to_string().contains("index range overflows"));

        let error = RepetitionIndex::flat((0, 1), u16::MAX, Some(1))
            .unwrap()
            .with_encoding(&EncodingUtils::flat(32, None), u64::MAX - 3)
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(error.to_string().contains("packed value count overflows"));

        let error = RepetitionIndex::flat((0, 0), 1, Some(1))
            .unwrap()
            .with_encoding(&EncodingUtils::flat(32, None), 4)
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(error.to_string().contains("payload requirement"));

        let error = RepetitionIndex::flat((0, 8), 1, Some(1))
            .unwrap()
            .with_encoding(&EncodingUtils::flat(64, None), 4)
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("expected 32"));

        // A packed descriptor needs the 2.3 dense Planar page that declares its rows.
        let error = RepetitionIndex::flat((0, 4), 1, None)
            .unwrap()
            .with_encoding(&EncodingUtils::flat(32, None), 4)
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(
            error.to_string().contains("requires a dense Planar page"),
            "{error}"
        );
    }

    /// Bytes of a flat index whose two chunks end two rows.
    fn two_row_flat_index() -> Bytes {
        Bytes::from(flat_words(&[1, 0, 1, 0]))
    }

    #[test]
    fn planar_flat_index_rejects_a_wrong_row_total() {
        // The index maps two rows, so a three-row page cannot use it.
        let index = RepetitionIndex::flat((0, 16), 1, Some(3)).unwrap();
        let error = index.decode(Some(two_row_flat_index()), 2).unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(
            error
                .to_string()
                .contains("expected 3 rows with no final trailer, got 2 rows"),
            "{error}"
        );
    }

    #[test]
    fn stable_flat_index_keeps_its_row_mapping() {
        // Stable 2.1/2.2 pages declare no row count, so the historical mapping is
        // unchanged: the same bytes map exactly as the stable parser maps them.
        let bytes = two_row_flat_index();
        let (expected, expected_flags) = parse_nested_rep(&bytes, 2);
        let index = RepetitionIndex::flat((0, bytes.len() as u64), 1, None).unwrap();
        let (actual, actual_flags) = index.decode(Some(bytes), 2).unwrap();
        assert_eq!(actual.num_chunks(), expected.num_chunks());
        for chunk in 0..=expected.num_chunks() {
            assert_eq!(actual.get(chunk), expected.get(chunk));
        }
        assert_eq!(*actual_flags, *expected_flags);

        let error = RepetitionIndex::flat((0, 4), 1, None)
            .unwrap()
            .decode(Some(Bytes::from_static(&[1, 2, 3])), 1)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("not a whole number of u64 words")
        );
    }

    #[test]
    fn planar_flat_index_rejects_malformed_bytes() {
        // Each chunk is two u64 words: row ends and leftover events.
        let cases: Vec<(Vec<u8>, u64, &str)> = vec![
            (vec![1, 2, 3], 1, "not a whole number of 8-byte words"),
            (
                flat_words(&[1, 0, 0, 0, 1, 0, 0]),
                2,
                "not a whole number of 2-word chunk entries",
            ),
            (
                flat_words(&[1, 0]),
                2,
                "expected 2 rows with no final trailer, got 1 rows",
            ),
            (
                flat_words(&[1, 0, 0, 0, 0, 0]),
                2,
                "invalid row mapping for chunk 1",
            ),
            (
                flat_words(&[u64::MAX, 1]),
                2,
                "invalid row mapping for chunk 0",
            ),
            (
                flat_words(&[0, 1, 0, 0]),
                2,
                "invalid row mapping for chunk 1",
            ),
            (flat_words(&[1, 0, 1, 1]), 3, "final trailer=true"),
        ];
        for (bytes, rows, message) in cases {
            let index = RepetitionIndex::flat((0, bytes.len() as u64), 1, Some(rows)).unwrap();
            let error = index.decode(Some(Bytes::from(bytes)), 2).unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
            assert!(error.to_string().contains(message), "{error}");
        }
    }
}
