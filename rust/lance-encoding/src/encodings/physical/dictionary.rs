// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Dictionary encoding for bounded unsigned block sequences.

use std::{collections::HashMap, sync::Arc};

use crate::{
    buffer::LanceBuffer,
    compression::{BlockCompressor, BlockDecompressor},
    data::{BlockInfo, DataBlock, FixedWidthDataBlock},
    encodings::physical::{checked_fixed_values, try_vec_with_capacity},
    format::{EncodingUtils, metadata::CompressiveEncoding},
};
use lance_core::{Error, Result};

pub(crate) const MAX_BLOCK_DICTIONARY_ITEMS: usize = 4096;
const BLOCK_FRAME_BYTES: usize = 16;

/// Encodes unsigned values through concrete index and dictionary-item codecs.
#[derive(Debug)]
pub struct BlockDictionaryEncoder {
    bits_per_value: u64,
    dictionary_items: Arc<[u64]>,
    indices: Box<dyn BlockCompressor>,
    items: Box<dyn BlockCompressor>,
}

impl BlockDictionaryEncoder {
    /// Creates a bounded dictionary codec for `u32` or `u64` values.
    pub fn try_new(
        bits_per_value: u64,
        dictionary_items: Arc<[u64]>,
        indices: Box<dyn BlockCompressor>,
        items: Box<dyn BlockCompressor>,
    ) -> Result<Self> {
        validate_dictionary_header(bits_per_value, dictionary_items.len())?;
        if bits_per_value == 32
            && dictionary_items
                .iter()
                .any(|value| *value > u32::MAX as u64)
        {
            return Err(Error::invalid_input(
                "Dictionary contains an item that exceeds u32::MAX",
            ));
        }
        Ok(Self {
            bits_per_value,
            dictionary_items,
            indices,
            items,
        })
    }
}

impl BlockCompressor for BlockDictionaryEncoder {
    fn compress(&self, data: DataBlock) -> Result<(Option<LanceBuffer>, CompressiveEncoding)> {
        let DataBlock::FixedWidth(data) = data else {
            return Err(Error::invalid_input(
                "Dictionary block compression requires fixed-width data",
            ));
        };
        if data.bits_per_value != self.bits_per_value {
            return Err(Error::invalid_input(format!(
                "Dictionary codec expects {}-bit values, got {}",
                self.bits_per_value, data.bits_per_value
            )));
        }

        let mut dictionary_index = HashMap::with_capacity(self.dictionary_items.len());
        for (index, &value) in self.dictionary_items.iter().enumerate() {
            dictionary_index.insert(value, index as u32);
        }
        let encoded_indices = match self.bits_per_value {
            32 => {
                let values = checked_fixed_values::<u32>(&data, "Dictionary input")?;
                let mut encoded_indices =
                    try_vec_with_capacity::<u32>(data.num_values, "Dictionary indices")?;
                encode_indices(
                    &mut encoded_indices,
                    values.iter().copied().map(u64::from),
                    &dictionary_index,
                )?;
                encoded_indices
            }
            64 => {
                let values = checked_fixed_values::<u64>(&data, "Dictionary input")?;
                let mut encoded_indices =
                    try_vec_with_capacity::<u32>(data.num_values, "Dictionary indices")?;
                encode_indices(
                    &mut encoded_indices,
                    values.iter().copied(),
                    &dictionary_index,
                )?;
                encoded_indices
            }
            _ => unreachable!("dictionary width was validated at construction"),
        };

        let indices_block = FixedWidthDataBlock {
            bits_per_value: 32,
            data: LanceBuffer::reinterpret_vec(encoded_indices),
            num_values: data.num_values,
            block_info: BlockInfo::default(),
        };
        let items_block = fixed_from_u64_values(
            &self.dictionary_items,
            self.bits_per_value,
            "Dictionary items",
        )?;
        let (indices_payload, indices_encoding) = self
            .indices
            .compress(DataBlock::FixedWidth(indices_block))?;
        let (items_payload, items_encoding) =
            self.items.compress(DataBlock::FixedWidth(items_block))?;
        let encoding = EncodingUtils::dictionary(
            indices_encoding,
            items_encoding,
            self.dictionary_items.len() as u32,
        );
        if indices_payload.is_none() && items_payload.is_none() {
            return Ok((None, encoding));
        }

        let indices_payload = indices_payload.unwrap_or_else(LanceBuffer::empty);
        let items_payload = items_payload.unwrap_or_else(LanceBuffer::empty);
        let mut output = try_frame(indices_payload.len(), items_payload.len())?;
        output.extend_from_slice(&(indices_payload.len() as u64).to_le_bytes());
        output.extend_from_slice(&(items_payload.len() as u64).to_le_bytes());
        output.extend_from_slice(&indices_payload);
        output.extend_from_slice(&items_payload);
        Ok((Some(LanceBuffer::from(output)), encoding))
    }
}

/// Decodes a framed block dictionary through concrete child codecs.
#[derive(Debug)]
pub struct BlockDictionaryDecompressor {
    bits_per_value: u64,
    num_dictionary_items: u32,
    indices: Box<dyn BlockDecompressor>,
    items: Box<dyn BlockDecompressor>,
}

impl BlockDictionaryDecompressor {
    /// Creates a bounded dictionary decoder for `u32` or `u64` values.
    pub fn try_new(
        bits_per_value: u64,
        num_dictionary_items: u32,
        indices: Box<dyn BlockDecompressor>,
        items: Box<dyn BlockDecompressor>,
    ) -> Result<Self> {
        validate_dictionary_header(bits_per_value, num_dictionary_items as usize)?;
        Ok(Self {
            bits_per_value,
            num_dictionary_items,
            indices,
            items,
        })
    }
}

impl BlockDecompressor for BlockDictionaryDecompressor {
    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let indices_have_payload = self.indices.requires_payload();
        let items_have_payload = self.items.requires_payload();
        let has_payload = indices_have_payload || items_have_payload;
        let (indices_payload, items_payload) =
            split_payload(data, indices_have_payload, items_have_payload, has_payload)?;

        let indices = self.indices.decompress(indices_payload, num_values)?;
        let items = self
            .items
            .decompress(items_payload, u64::from(self.num_dictionary_items))?;
        let DataBlock::FixedWidth(indices) = indices else {
            return Err(Error::invalid_input(
                "Dictionary indices decoded to a non fixed-width block",
            ));
        };
        let DataBlock::FixedWidth(items) = items else {
            return Err(Error::invalid_input(
                "Dictionary items decoded to a non fixed-width block",
            ));
        };
        if indices.bits_per_value != 32 {
            return Err(Error::invalid_input(format!(
                "Dictionary indices decoded as {}-bit values, expected 32",
                indices.bits_per_value
            )));
        }
        if items.bits_per_value != self.bits_per_value {
            return Err(Error::invalid_input(format!(
                "Dictionary items decoded as {}-bit values, expected {}",
                items.bits_per_value, self.bits_per_value
            )));
        }

        let indices = checked_fixed_values::<u32>(&indices, "Dictionary indices")?;
        let output = match self.bits_per_value {
            32 => {
                let items = checked_fixed_values::<u32>(&items, "Dictionary items")?;
                let mut output = try_vec_with_capacity::<u32>(num_values, "Dictionary output")?;
                append_items(&mut output, &indices, &items, self.num_dictionary_items)?;
                LanceBuffer::reinterpret_vec(output)
            }
            64 => {
                let items = checked_fixed_values::<u64>(&items, "Dictionary items")?;
                let mut output = try_vec_with_capacity::<u64>(num_values, "Dictionary output")?;
                append_items(&mut output, &indices, &items, self.num_dictionary_items)?;
                LanceBuffer::reinterpret_vec(output)
            }
            _ => unreachable!("dictionary width was validated at construction"),
        };
        Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            bits_per_value: self.bits_per_value,
            data: output,
            num_values,
            block_info: BlockInfo::default(),
        }))
    }

    fn requires_payload(&self) -> bool {
        self.indices.requires_payload() || self.items.requires_payload()
    }
}

fn validate_dictionary_header(bits_per_value: u64, num_dictionary_items: usize) -> Result<()> {
    if !matches!(bits_per_value, 32 | 64) {
        return Err(Error::invalid_input(format!(
            "Dictionary only supports 32 or 64-bit values, got {bits_per_value}"
        )));
    }
    if !(1..=MAX_BLOCK_DICTIONARY_ITEMS).contains(&num_dictionary_items) {
        return Err(Error::invalid_input(format!(
            "Dictionary item count {num_dictionary_items} is outside 1..={MAX_BLOCK_DICTIONARY_ITEMS}"
        )));
    }
    Ok(())
}

fn split_payload(
    data: Option<LanceBuffer>,
    indices_have_payload: bool,
    items_have_payload: bool,
    has_payload: bool,
) -> Result<(Option<LanceBuffer>, Option<LanceBuffer>)> {
    let Some(data) = data else {
        if has_payload {
            return Err(Error::invalid_input("Dictionary requires one payload"));
        }
        return Ok((None, None));
    };
    if !has_payload {
        return Err(Error::invalid_input(
            "Metadata-only Dictionary expects no payload",
        ));
    }
    if data.len() < BLOCK_FRAME_BYTES {
        return Err(Error::invalid_input(format!(
            "Dictionary payload has {} bytes, shorter than its {BLOCK_FRAME_BYTES}-byte header",
            data.len()
        )));
    }

    let indices_size = u64::from_le_bytes(data[..8].try_into().unwrap());
    let items_size = u64::from_le_bytes(data[8..16].try_into().unwrap());
    let indices_size = usize::try_from(indices_size).map_err(|_| {
        Error::invalid_input("Dictionary indices payload length does not fit usize")
    })?;
    let items_size = usize::try_from(items_size)
        .map_err(|_| Error::invalid_input("Dictionary items payload length does not fit usize"))?;
    let items_start = BLOCK_FRAME_BYTES
        .checked_add(indices_size)
        .ok_or_else(|| Error::invalid_input("Dictionary indices payload end overflows"))?;
    let end = items_start
        .checked_add(items_size)
        .ok_or_else(|| Error::invalid_input("Dictionary items payload end overflows"))?;
    if end != data.len() {
        return Err(Error::invalid_input(format!(
            "Dictionary framing describes {end} bytes, payload has {}",
            data.len()
        )));
    }
    if !indices_have_payload && indices_size != 0 {
        return Err(Error::invalid_input(format!(
            "Metadata-only Dictionary indices child has {indices_size} framed payload bytes"
        )));
    }
    if !items_have_payload && items_size != 0 {
        return Err(Error::invalid_input(format!(
            "Metadata-only Dictionary items child has {items_size} framed payload bytes"
        )));
    }
    Ok((
        indices_have_payload.then(|| data.slice_with_length(BLOCK_FRAME_BYTES, indices_size)),
        items_have_payload.then(|| data.slice_with_length(items_start, items_size)),
    ))
}

fn encode_indices(
    encoded_indices: &mut Vec<u32>,
    values: impl Iterator<Item = u64>,
    dictionary_index: &HashMap<u64, u32>,
) -> Result<()> {
    for (position, value) in values.enumerate() {
        encoded_indices.push(*dictionary_index.get(&value).ok_or_else(|| {
            Error::invalid_input(format!(
                "Dictionary does not contain input value {value} at position {position}"
            ))
        })?);
    }
    Ok(())
}

fn append_items<T: Copy>(
    output: &mut Vec<T>,
    indices: &[u32],
    items: &[T],
    num_dictionary_items: u32,
) -> Result<()> {
    for (position, index) in indices.iter().enumerate() {
        let value = *items.get(*index as usize).ok_or_else(|| {
            Error::invalid_input(format!(
                "Dictionary index {index} at position {position} is out of bounds for {num_dictionary_items} items"
            ))
        })?;
        output.push(value);
    }
    Ok(())
}

fn fixed_from_u64_values(
    values: &[u64],
    bits_per_value: u64,
    label: &str,
) -> Result<FixedWidthDataBlock> {
    let data = match bits_per_value {
        32 => LanceBuffer::reinterpret_vec(
            values
                .iter()
                .map(|value| {
                    u32::try_from(*value).map_err(|_| {
                        Error::invalid_input(format!("{label} value {value} exceeds u32::MAX"))
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        ),
        64 => LanceBuffer::reinterpret_vec(values.to_vec()),
        _ => unreachable!("dictionary width was validated at construction"),
    };
    Ok(FixedWidthDataBlock {
        bits_per_value,
        data,
        num_values: values.len() as u64,
        block_info: BlockInfo::default(),
    })
}

fn try_frame(indices_payload_bytes: usize, items_payload_bytes: usize) -> Result<Vec<u8>> {
    let capacity = BLOCK_FRAME_BYTES
        .checked_add(indices_payload_bytes)
        .and_then(|capacity| capacity.checked_add(items_payload_bytes))
        .ok_or_else(|| Error::invalid_input("Dictionary frame length overflows usize"))?;
    let mut output = Vec::new();
    output.try_reserve_exact(capacity).map_err(|error| {
        Error::invalid_input(format!(
            "Dictionary could not reserve {capacity} frame bytes: {error}"
        ))
    })?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use crate::encodings::physical::{
        range::{RangeDecompressor, RangeEncoder},
        value::{ValueDecompressor, ValueEncoder},
    };
    use crate::format::metadata::Flat;

    use super::*;

    fn input_u64(values: Vec<u64>) -> DataBlock {
        DataBlock::FixedWidth(FixedWidthDataBlock {
            num_values: values.len() as u64,
            bits_per_value: 64,
            data: LanceBuffer::reinterpret_vec(values),
            block_info: BlockInfo::default(),
        })
    }

    fn flat_decoder(bits_per_value: u64) -> Box<dyn BlockDecompressor> {
        Box::new(ValueDecompressor::from_flat(&Flat { bits_per_value }))
    }

    fn decoded_u64(block: DataBlock) -> Vec<u64> {
        block
            .as_fixed_width()
            .unwrap()
            .data
            .borrow_to_typed_slice::<u64>()
            .to_vec()
    }

    #[test]
    fn dictionary_round_trip_with_payload_children() {
        let items: Arc<[u64]> = Arc::from([10, 20]);
        let encoder = BlockDictionaryEncoder::try_new(
            64,
            items,
            Box::new(ValueEncoder::default()),
            Box::new(ValueEncoder::default()),
        )
        .unwrap();
        let (payload, encoding) = encoder
            .compress(input_u64(vec![10, 20, 10, 20, 20]))
            .unwrap();
        let payload = payload.unwrap();
        assert_eq!(u64::from_le_bytes(payload[..8].try_into().unwrap()), 20);
        assert_eq!(u64::from_le_bytes(payload[8..16].try_into().unwrap()), 16);
        assert!(matches!(
            encoding.compression,
            Some(crate::format::metadata::compressive_encoding::Compression::Dictionary(_))
        ));

        let decoder =
            BlockDictionaryDecompressor::try_new(64, 2, flat_decoder(32), flat_decoder(64))
                .unwrap();
        assert_eq!(
            decoded_u64(decoder.decompress(Some(payload), 5).unwrap()),
            vec![10, 20, 10, 20, 20]
        );
    }

    #[test]
    fn dictionary_round_trip_without_payload() {
        let encoder = BlockDictionaryEncoder::try_new(
            64,
            Arc::from([10, 20, 30]),
            Box::new(RangeEncoder::new(32, 0, 1)),
            Box::new(RangeEncoder::new(64, 10, 10)),
        )
        .unwrap();
        let (payload, _) = encoder.compress(input_u64(vec![10, 20, 30])).unwrap();
        assert!(payload.is_none());

        let decoder = BlockDictionaryDecompressor::try_new(
            64,
            3,
            Box::new(RangeDecompressor::new(32, 0, 1)),
            Box::new(RangeDecompressor::new(64, 10, 10)),
        )
        .unwrap();
        assert!(!decoder.requires_payload());
        assert_eq!(
            decoded_u64(decoder.decompress(None, 3).unwrap()),
            vec![10, 20, 30]
        );
    }

    #[test]
    fn dictionary_frames_a_mixed_payload() {
        let encoder = BlockDictionaryEncoder::try_new(
            64,
            Arc::from([10, 20]),
            Box::new(ValueEncoder::default()),
            Box::new(RangeEncoder::new(64, 10, 10)),
        )
        .unwrap();
        let (payload, _) = encoder.compress(input_u64(vec![10, 20, 10])).unwrap();
        let payload = payload.unwrap();
        assert_eq!(u64::from_le_bytes(payload[..8].try_into().unwrap()), 12);
        assert_eq!(u64::from_le_bytes(payload[8..16].try_into().unwrap()), 0);

        let decoder = BlockDictionaryDecompressor::try_new(
            64,
            2,
            flat_decoder(32),
            Box::new(RangeDecompressor::new(64, 10, 10)),
        )
        .unwrap();
        assert_eq!(
            decoded_u64(decoder.decompress(Some(payload), 3).unwrap()),
            vec![10, 20, 10]
        );
    }

    #[test]
    fn dictionary_rejects_out_of_bounds_index() {
        let indices = LanceBuffer::reinterpret_vec(vec![0_u32, 2]);
        let items = LanceBuffer::reinterpret_vec(vec![9_u64]);
        let mut frame = try_frame(indices.len(), items.len()).unwrap();
        frame.extend_from_slice(&(indices.len() as u64).to_le_bytes());
        frame.extend_from_slice(&(items.len() as u64).to_le_bytes());
        frame.extend_from_slice(&indices);
        frame.extend_from_slice(&items);

        let decoder =
            BlockDictionaryDecompressor::try_new(64, 1, flat_decoder(32), flat_decoder(64))
                .unwrap();
        let error = decoder
            .decompress(Some(LanceBuffer::from(frame)), 2)
            .unwrap_err();
        assert!(error.to_string().contains("out of bounds"));
    }

    #[test]
    fn dictionary_rejects_invalid_frame_lengths() {
        let mut frame = Vec::from(16_u64.to_le_bytes());
        frame.extend_from_slice(&0_u64.to_le_bytes());

        let decoder =
            BlockDictionaryDecompressor::try_new(64, 1, flat_decoder(32), flat_decoder(64))
                .unwrap();
        let error = decoder
            .decompress(Some(LanceBuffer::from(frame)), 1)
            .unwrap_err();
        assert!(error.to_string().contains("framing describes"));
    }

    fn input_u32(values: Vec<u32>) -> DataBlock {
        DataBlock::FixedWidth(FixedWidthDataBlock {
            num_values: values.len() as u64,
            bits_per_value: 32,
            data: LanceBuffer::reinterpret_vec(values),
            block_info: BlockInfo::default(),
        })
    }

    fn decoded_u32(block: DataBlock) -> Vec<u32> {
        block
            .as_fixed_width()
            .unwrap()
            .data
            .borrow_to_typed_slice::<u32>()
            .to_vec()
    }

    fn reference_encode_payload(
        bits_per_value: u64,
        dictionary_items: &[u64],
        indices: &[u32],
    ) -> Vec<u8> {
        let indices_bytes: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();
        let items_bytes: Vec<u8> = match bits_per_value {
            32 => dictionary_items
                .iter()
                .flat_map(|v| (*v as u32).to_le_bytes())
                .collect(),
            64 => dictionary_items
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            _ => unreachable!(),
        };
        let mut out =
            Vec::with_capacity(BLOCK_FRAME_BYTES + indices_bytes.len() + items_bytes.len());
        out.extend_from_slice(&(indices_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&(items_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&indices_bytes);
        out.extend_from_slice(&items_bytes);
        out
    }

    #[test]
    fn dictionary_u32_and_u64_match_reference_wire_format() {
        // Unsorted dictionary items with duplicates: last index must win just like BTreeMap::collect.
        let items_u32: Arc<[u64]> = Arc::from([300, 100, 200, 100, u32::MAX as u64]);
        let vals_u32 = vec![100_u32, 300, u32::MAX, 200, 100, 300];
        let expected_u32 = reference_encode_payload(32, &items_u32, &[3, 0, 4, 2, 3, 0]);
        let encoder_u32 = BlockDictionaryEncoder::try_new(
            32,
            items_u32,
            Box::new(ValueEncoder::default()),
            Box::new(ValueEncoder::default()),
        )
        .unwrap();
        let (payload_u32, _) = encoder_u32.compress(input_u32(vals_u32.clone())).unwrap();
        let payload_u32 = payload_u32.unwrap();
        assert_eq!(payload_u32.as_ref(), expected_u32.as_slice());

        let decoder_u32 =
            BlockDictionaryDecompressor::try_new(32, 5, flat_decoder(32), flat_decoder(32))
                .unwrap();
        assert_eq!(
            decoded_u32(
                decoder_u32
                    .decompress(Some(payload_u32), vals_u32.len() as u64)
                    .unwrap()
            ),
            vals_u32
        );

        let items_u64: Arc<[u64]> = Arc::from([u64::MAX, 42, 0, 42, 9_000_000_000]);
        let vals_u64 = vec![42_u64, 0, u64::MAX, 9_000_000_000, 42];
        let expected_u64 = reference_encode_payload(64, &items_u64, &[3, 2, 0, 4, 3]);
        let encoder_u64 = BlockDictionaryEncoder::try_new(
            64,
            items_u64,
            Box::new(ValueEncoder::default()),
            Box::new(ValueEncoder::default()),
        )
        .unwrap();
        let (payload_u64, _) = encoder_u64.compress(input_u64(vals_u64.clone())).unwrap();
        let payload_u64 = payload_u64.unwrap();
        assert_eq!(payload_u64.as_ref(), expected_u64.as_slice());

        let decoder_u64 =
            BlockDictionaryDecompressor::try_new(64, 5, flat_decoder(32), flat_decoder(64))
                .unwrap();
        assert_eq!(
            decoded_u64(
                decoder_u64
                    .decompress(Some(payload_u64), vals_u64.len() as u64)
                    .unwrap()
            ),
            vals_u64
        );
    }

    #[test]
    fn dictionary_max_items_and_edge_blocks() {
        let items: Vec<u64> = (0..MAX_BLOCK_DICTIONARY_ITEMS as u64)
            .rev()
            .map(|v| v.wrapping_mul(17).wrapping_add(3))
            .collect();
        let items_arc: Arc<[u64]> = Arc::from(items.clone());
        let encoder = BlockDictionaryEncoder::try_new(
            64,
            items_arc,
            Box::new(ValueEncoder::default()),
            Box::new(ValueEncoder::default()),
        )
        .unwrap();
        let decoder = BlockDictionaryDecompressor::try_new(
            64,
            MAX_BLOCK_DICTIONARY_ITEMS as u32,
            flat_decoder(32),
            flat_decoder(64),
        )
        .unwrap();

        // Empty block.
        let (empty_payload, _) = encoder.compress(input_u64(vec![])).unwrap();
        assert_eq!(
            decoded_u64(decoder.decompress(empty_payload, 0).unwrap()),
            Vec::<u64>::new()
        );

        // Single-element block.
        let single = vec![items[MAX_BLOCK_DICTIONARY_ITEMS - 1]];
        let (single_payload, _) = encoder.compress(input_u64(single.clone())).unwrap();
        assert_eq!(
            decoded_u64(decoder.decompress(single_payload, 1).unwrap()),
            single
        );

        // Full dictionary coverage.
        let (full_payload, _) = encoder.compress(input_u64(items.clone())).unwrap();
        assert_eq!(
            decoded_u64(
                decoder
                    .decompress(full_payload, items.len() as u64)
                    .unwrap()
            ),
            items
        );
    }

    #[test]
    fn dictionary_handles_unaligned_slices_and_missing_key() {
        let items: Arc<[u64]> = Arc::from([10, 20, 30]);
        let encoder = BlockDictionaryEncoder::try_new(
            32,
            items,
            Box::new(ValueEncoder::default()),
            Box::new(ValueEncoder::default()),
        )
        .unwrap();

        // Create a 1-byte shifted (unaligned) u32 byte slice.
        let mut raw = vec![0xff_u8];
        for v in [30_u32, 10, 20] {
            raw.extend_from_slice(&v.to_ne_bytes());
        }
        let unaligned = LanceBuffer::from(raw).slice_with_length(1, 12);
        let (payload, _) = encoder
            .compress(DataBlock::FixedWidth(FixedWidthDataBlock {
                num_values: 3,
                bits_per_value: 32,
                data: unaligned,
                block_info: BlockInfo::default(),
            }))
            .unwrap();
        let decoder =
            BlockDictionaryDecompressor::try_new(32, 3, flat_decoder(32), flat_decoder(32))
                .unwrap();
        assert_eq!(
            decoded_u32(decoder.decompress(payload, 3).unwrap()),
            vec![30, 10, 20]
        );

        // Missing value reports position and value.
        let error = encoder.compress(input_u32(vec![10, 99, 20])).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Dictionary does not contain input value 99 at position 1")
        );

        // Malformed declared cardinality fails length validation before reserving indices.
        let error = encoder
            .compress(DataBlock::FixedWidth(FixedWidthDataBlock {
                num_values: 1 << 30,
                bits_per_value: 32,
                data: LanceBuffer::empty(),
                block_info: BlockInfo::default(),
            }))
            .unwrap_err();
        assert!(error.to_string().contains("Dictionary input has 0 bytes"));
    }
}
