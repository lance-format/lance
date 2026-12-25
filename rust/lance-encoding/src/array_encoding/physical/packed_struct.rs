// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_schema::{DataType, Fields};
use bytes::Bytes;
use bytes::BytesMut;
use futures::{FutureExt, future::BoxFuture};
use lance_arrow::DataTypeExt;
use lance_core::{Error, Result};

use crate::data::BlockInfo;
use crate::data::FixedSizeListBlock;
use crate::format::ProtobufUtils;
use crate::{
    EncodingsIo,
    buffer::LanceBuffer,
    data::{AllNullDataBlock, DataBlock, FixedWidthDataBlock, StructDataBlock},
    decoder::{PageScheduler, PrimitivePageDecoder},
    encoder::{ArrayEncoder, EncodedArray},
};

#[derive(Debug)]
pub struct PackedStructPageScheduler {
    // We don't actually need these schedulers right now since we decode all the field bytes directly
    // But they can be useful if we actually need to use the decoders for the inner fields later
    // e.g. once bitpacking is added
    _inner_schedulers: Vec<Box<dyn PageScheduler>>,
    fields: Fields,
    buffer_offset: u64,
}

impl PackedStructPageScheduler {
    pub fn new(
        _inner_schedulers: Vec<Box<dyn PageScheduler>>,
        struct_datatype: DataType,
        buffer_offset: u64,
    ) -> Self {
        let DataType::Struct(fields) = struct_datatype else {
            panic!("Struct datatype expected");
        };
        Self {
            _inner_schedulers,
            fields,
            buffer_offset,
        }
    }
}

impl PageScheduler for PackedStructPageScheduler {
    fn schedule_ranges(
        &self,
        ranges: &[std::ops::Range<u64>],
        scheduler: &Arc<dyn EncodingsIo>,
        top_level_row: u64,
    ) -> BoxFuture<'static, Result<Box<dyn PrimitivePageDecoder>>> {
        let mut total_bytes_per_row: u64 = 0;

        for field in &self.fields {
            let bytes_per_field = field.data_type().byte_width() as u64;
            total_bytes_per_row += bytes_per_field;
        }

        // Parts of the arrays in a page may be encoded in different encoding tasks
        // In that case decoding two different sets of rows can result in the same ranges parameter being passed in
        // e.g. we may get ranges[0..2] and ranges[0..2] to decode 4 rows through 2 tasks
        // So to get the correct byte ranges we need to know the position of the buffer in the page (i.e. the buffer offset)
        // This is computed directly from the buffer stored in the protobuf
        let byte_ranges = ranges
            .iter()
            .map(|range| {
                let start = self.buffer_offset + (range.start * total_bytes_per_row);
                let end = self.buffer_offset + (range.end * total_bytes_per_row);
                start..end
            })
            .collect::<Vec<_>>();

        // Directly creates a future to decode the bytes
        let bytes = scheduler.submit_request(byte_ranges, top_level_row);

        let copy_struct_fields = self.fields.clone();

        lance_core::utils::tokio::spawn(async move {
            let bytes = bytes.await?;

            let data = if bytes.len() == 1 {
                bytes.into_iter().next().unwrap()
            } else {
                let total_len = bytes
                    .iter()
                    .try_fold(0usize, |acc, slice| acc.checked_add(slice.len()))
                    .ok_or_else(|| {
                        Error::invalid_input("Packed struct combined buffer size overflow")
                    })?;
                let mut combined_bytes = BytesMut::with_capacity(total_len);
                for byte_slice in bytes {
                    combined_bytes.extend_from_slice(&byte_slice);
                }
                combined_bytes.freeze()
            };

            Ok(Box::new(PackedStructPageDecoder {
                data,
                fields: copy_struct_fields,
                total_bytes_per_row: total_bytes_per_row as usize,
            }) as Box<dyn PrimitivePageDecoder>)
        })
        .map(|join_handle| join_handle.unwrap())
        .boxed()
    }
}

/// Number of rows processed per tile when transposing multi-field packed structs.
/// Intended to improve cache locality when transposing wide multi-field structs.
const DECODE_TILE_ROWS: usize = 1024;

#[inline]
fn copy_fixed_width<const W: usize>(
    src: &[u8],
    dst: &mut [u8],
    row_size: usize,
    field_offset: usize,
) {
    let (chunks, _) = dst.as_chunks_mut::<W>();
    for (d, row) in chunks.iter_mut().zip(src.chunks_exact(row_size)) {
        d.copy_from_slice(&row[field_offset..field_offset + W]);
    }
}

#[inline]
fn copy_packed_field(
    src: &[u8],
    dst: &mut [u8],
    row_size: usize,
    field_offset: usize,
    width: usize,
) {
    match width {
        1 => {
            for (d, row) in dst.iter_mut().zip(src.chunks_exact(row_size)) {
                *d = row[field_offset];
            }
        }
        2 => copy_fixed_width::<2>(src, dst, row_size, field_offset),
        3 => copy_fixed_width::<3>(src, dst, row_size, field_offset),
        4 => copy_fixed_width::<4>(src, dst, row_size, field_offset),
        8 => copy_fixed_width::<8>(src, dst, row_size, field_offset),
        12 => copy_fixed_width::<12>(src, dst, row_size, field_offset),
        16 => copy_fixed_width::<16>(src, dst, row_size, field_offset),
        _ => {
            for (d, row) in dst.chunks_exact_mut(width).zip(src.chunks_exact(row_size)) {
                d.copy_from_slice(&row[field_offset..field_offset + width]);
            }
        }
    }
}

struct PackedStructPageDecoder {
    data: Bytes,
    fields: Fields,
    total_bytes_per_row: usize,
}

impl PrimitivePageDecoder for PackedStructPageDecoder {
    fn decode(&self, rows_to_skip: u64, num_rows: u64) -> Result<DataBlock> {
        // Decoding workflow:
        // rows 0-2: {x: [1, 2, 3], y: [4, 5, 6], z: [7, 8, 9]}
        // rows 3-5: {x: [10, 11, 12], y: [13, 14, 15], z: [16, 17, 18]}
        // packed encoding: [
        // [1, 4, 7, 2, 5, 8, 3, 6, 9],
        // [10, 13, 16, 11, 14, 17, 12, 15, 18]
        // ]
        // suppose bytes_per_field=1, 4, 8 for fields x, y, and z, respectively.
        // Then total_bytes_per_row = 13
        // Suppose rows_to_skip=1 and num_rows=2. Then we will slice bytes 13 to 39.
        // Now we have [2, 5, 8, 3, 6, 9]
        // We rearrange this to get [[2, 3], [5, 6], [8, 9]] as per-field buffers.
        // This is used to reconstruct the struct array later.

        if self.fields.is_empty() {
            return Ok(DataBlock::Struct(StructDataBlock {
                children: Vec::new(),
                block_info: BlockInfo::default(),
                validity: None,
            }));
        }

        if num_rows == 0 {
            let children = self
                .fields
                .iter()
                .map(|field| {
                    let bytes_per_field = field.data_type().byte_width();
                    let child_block = FixedWidthDataBlock {
                        data: LanceBuffer::empty(),
                        bits_per_value: bytes_per_field as u64 * 8,
                        num_values: 0,
                        block_info: BlockInfo::new(),
                    };
                    FixedSizeListBlock::from_flat(child_block, field.data_type())
                })
                .collect();
            return Ok(DataBlock::Struct(StructDataBlock {
                children,
                block_info: BlockInfo::default(),
                validity: None,
            }));
        }

        let row_size = self.total_bytes_per_row;
        let skip_rows = usize::try_from(rows_to_skip)
            .map_err(|_| Error::invalid_input("Packed struct rows_to_skip overflows usize"))?;
        let num_rows_usize = usize::try_from(num_rows)
            .map_err(|_| Error::invalid_input("Packed struct num_rows overflows usize"))?;
        let bytes_to_skip = skip_rows.checked_mul(row_size).ok_or_else(|| {
            Error::invalid_input("Packed struct rows_to_skip byte offset overflow")
        })?;
        let total_bytes = num_rows_usize
            .checked_mul(row_size)
            .ok_or_else(|| Error::invalid_input("Packed struct decode byte length overflow"))?;
        let end = bytes_to_skip
            .checked_add(total_bytes)
            .ok_or_else(|| Error::invalid_input("Packed struct decode byte range overflow"))?;
        if end > self.data.len() {
            return Err(Error::invalid_input(format!(
                "Packed struct buffer too small: need {} bytes ({} skipped + {} decoded), have {} bytes",
                end,
                bytes_to_skip,
                total_bytes,
                self.data.len()
            )));
        }

        // Fast path: single-field packed struct needs no transpose, just one contiguous copy
        // so partial decodes never retain the full page buffer.
        if self.fields.len() == 1 {
            let field = &self.fields[0];
            let bytes_per_field = field.data_type().byte_width();
            if bytes_per_field == row_size {
                let data = if bytes_per_field == 0 {
                    LanceBuffer::empty()
                } else {
                    LanceBuffer::from(self.data[bytes_to_skip..end].to_vec())
                };
                let child_block = FixedWidthDataBlock {
                    data,
                    bits_per_value: bytes_per_field as u64 * 8,
                    num_values: num_rows,
                    block_info: BlockInfo::new(),
                };
                return Ok(DataBlock::Struct(StructDataBlock {
                    children: vec![FixedSizeListBlock::from_flat(
                        child_block,
                        field.data_type(),
                    )],
                    block_info: BlockInfo::default(),
                    validity: None,
                }));
            }
        }

        let mut field_widths = Vec::with_capacity(self.fields.len());
        let mut widths_sum = 0usize;
        for field in &self.fields {
            let bytes_per_field = field.data_type().byte_width();
            widths_sum = widths_sum.checked_add(bytes_per_field).ok_or_else(|| {
                Error::invalid_input("Packed struct total field byte width overflow")
            })?;
            field_widths.push(bytes_per_field);
        }
        if widths_sum != row_size {
            return Err(Error::invalid_input(format!(
                "Packed struct field width sum ({}) does not match row size ({})",
                widths_sum, row_size
            )));
        }

        // Each `num_rows_usize * bytes_per_field <= total_bytes`, which was already checked above.
        let mut field_buffers = field_widths
            .iter()
            .map(|&bytes_per_field| vec![0u8; num_rows_usize * bytes_per_field])
            .collect::<Vec<_>>();

        if row_size > 0 {
            let src = &self.data[bytes_to_skip..end];
            let mut row_start = 0;
            while row_start < num_rows_usize {
                let row_end = (row_start + DECODE_TILE_ROWS).min(num_rows_usize);
                let tile_src = &src[row_start * row_size..row_end * row_size];
                let mut field_offset = 0;
                for (&bytes_per_field, field_bytes) in
                    field_widths.iter().zip(field_buffers.iter_mut())
                {
                    if bytes_per_field > 0 {
                        copy_packed_field(
                            tile_src,
                            &mut field_bytes
                                [row_start * bytes_per_field..row_end * bytes_per_field],
                            row_size,
                            field_offset,
                            bytes_per_field,
                        );
                    }
                    field_offset += bytes_per_field;
                }
                row_start = row_end;
            }
        }

        let children = self
            .fields
            .iter()
            .zip(field_widths)
            .zip(field_buffers)
            .map(|((field, bytes_per_field), field_bytes)| {
                let data = if bytes_per_field == 0 {
                    LanceBuffer::empty()
                } else {
                    LanceBuffer::from(field_bytes)
                };
                let child_block = FixedWidthDataBlock {
                    data,
                    bits_per_value: bytes_per_field as u64 * 8,
                    num_values: num_rows,
                    block_info: BlockInfo::new(),
                };
                FixedSizeListBlock::from_flat(child_block, field.data_type())
            })
            .collect();
        Ok(DataBlock::Struct(StructDataBlock {
            children,
            block_info: BlockInfo::default(),
            validity: None,
        }))
    }
}

/// Bits one value takes in a packed row, or `None` if a child is not fixed-width.
fn packed_bits_per_value(data_type: &DataType) -> Option<u64> {
    match data_type {
        DataType::Struct(fields) => fields
            .iter()
            .map(|field| packed_bits_per_value(field.data_type()))
            .sum(),
        _ => Some(data_type.byte_width_opt()? as u64 * 8),
    }
}

#[derive(Debug)]
pub struct PackedStructEncoder {
    inner_encoders: Vec<Box<dyn ArrayEncoder>>,
}

impl PackedStructEncoder {
    pub fn new(inner_encoders: Vec<Box<dyn ArrayEncoder>>) -> Self {
        Self { inner_encoders }
    }
}

impl ArrayEncoder for PackedStructEncoder {
    fn encode(
        &self,
        data: DataBlock,
        data_type: &DataType,
        buffer_index: &mut u32,
    ) -> Result<EncodedArray> {
        let DataType::Struct(child_types) = data_type else {
            panic!("Struct datatype expected");
        };

        // A page of a list of packed structs holds no structs when every list in it
        // is empty or null. Write an empty packed page, so that the column still
        // reads back as a packed struct.
        if let DataBlock::AllNull(AllNullDataBlock { num_values: 0 }) = data {
            let bits_per_value = packed_bits_per_value(data_type).ok_or_else(|| {
                Error::invalid_input(
                    "Packed struct encoder currently only implemented for fixed-width data blocks",
                )
            })?;
            let index = *buffer_index;
            *buffer_index += 1;
            let child_encodings = child_types
                .iter()
                .map(|_| ProtobufUtils::basic_all_null_encoding())
                .collect();
            return Ok(EncodedArray {
                data: DataBlock::FixedWidth(FixedWidthDataBlock {
                    data: LanceBuffer::empty(),
                    bits_per_value,
                    num_values: 0,
                    block_info: BlockInfo::new(),
                }),
                encoding: ProtobufUtils::packed_struct(child_encodings, index),
            });
        }

        let struct_data = data.as_struct().unwrap();

        // Encode individual fields
        let mut encoded_fields = Vec::with_capacity(struct_data.children.len());
        for ((child, encoder), child_type) in struct_data
            .children
            .into_iter()
            .zip(&self.inner_encoders)
            .zip(child_types)
        {
            encoded_fields.push(encoder.encode(child, child_type.data_type(), &mut 0)?);
        }

        let (encoded_data_vec, child_encodings): (Vec<_>, Vec<_>) = encoded_fields
            .into_iter()
            .map(|field| (field.data, field.encoding))
            .unzip();

        // Zip together encoded data
        //
        // We can currently encode both FixedWidth and FixedSizeList.  In order
        // to encode the latter we "flatten" it converting a FixedSizeList into
        // a FixedWidth with very wide items.
        let fixed_fields = encoded_data_vec
            .into_iter()
            .map(|child| match child {
                DataBlock::FixedWidth(fixed) => Ok(fixed),
                DataBlock::FixedSizeList(fixed_size_list) => {
                    let flattened = fixed_size_list.try_into_flat().ok_or_else(|| {
                        Error::invalid_input(
                            "Packed struct encoder cannot pack nullable fixed-width data blocks",
                        )
                    })?;
                    Ok(flattened)
                }
                _ => Err(Error::invalid_input(
                    "Packed struct encoder currently only implemented for fixed-width data blocks",
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        let total_bits_per_value = fixed_fields.iter().map(|f| f.bits_per_value).sum::<u64>();

        let num_values = fixed_fields[0].num_values;
        debug_assert!(
            fixed_fields
                .iter()
                .all(|field| field.num_values == num_values)
        );

        let zipped_input = fixed_fields
            .into_iter()
            .map(|field| (field.data, field.bits_per_value))
            .collect::<Vec<_>>();
        let zipped = LanceBuffer::zip_into_one(zipped_input, num_values)?;

        // Create encoding protobuf
        let index = *buffer_index;
        *buffer_index += 1;

        let packed_data = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: zipped,
            bits_per_value: total_bits_per_value,
            num_values,
            block_info: BlockInfo::new(),
        });

        let encoding = ProtobufUtils::packed_struct(child_encodings, index);

        Ok(EncodedArray {
            data: packed_data,
            encoding,
        })
    }
}

#[cfg(test)]
mod tests {

    use arrow_array::{ArrayRef, Int32Array, StructArray, UInt8Array, UInt64Array};
    use arrow_schema::{DataType, Field, Fields};
    use std::{collections::HashMap, sync::Arc, vec};

    use crate::testing::{
        TestCases, TestEncoding, check_basic_random_case, check_round_trip_encoding_of_data,
    };

    #[rstest::rstest]
    #[test_log::test(tokio::test)]
    async fn test_random_packed_struct(
        #[values(
            TestEncoding::Array,
            TestEncoding::StructuralU16,
            TestEncoding::StructuralU32,
            TestEncoding::StructuralSparse
        )]
        encoding: TestEncoding,
        #[values(4096, 1024 * 1024)] page_size: u64,
        #[values(false, true)] use_slicing: bool,
    ) {
        let data_type = DataType::Struct(Fields::from(vec![
            Field::new("a", DataType::UInt64, false),
            Field::new("b", DataType::UInt32, false),
        ]));
        let mut metadata = HashMap::new();
        metadata.insert("packed".to_string(), "true".to_string());

        let field = Field::new("", data_type, false).with_metadata(metadata);

        check_basic_random_case(field, encoding, page_size, use_slicing).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_specific_packed_struct() {
        let array1 = Arc::new(UInt64Array::from(vec![1, 2, 3, 4]));
        let array2 = Arc::new(Int32Array::from(vec![5, 6, 7, 8]));
        let array3 = Arc::new(UInt8Array::from(vec![9, 10, 11, 12]));

        let struct_array1 = Arc::new(StructArray::from(vec![
            (
                Arc::new(Field::new("x", DataType::UInt64, false)),
                array1.clone() as ArrayRef,
            ),
            (
                Arc::new(Field::new("y", DataType::Int32, false)),
                array2.clone() as ArrayRef,
            ),
            (
                Arc::new(Field::new("z", DataType::UInt8, false)),
                array3.clone() as ArrayRef,
            ),
        ]));

        let array4 = Arc::new(UInt64Array::from(vec![13, 14, 15, 16]));
        let array5 = Arc::new(Int32Array::from(vec![17, 18, 19, 20]));
        let array6 = Arc::new(UInt8Array::from(vec![21, 22, 23, 24]));

        let struct_array2 = Arc::new(StructArray::from(vec![
            (
                Arc::new(Field::new("x", DataType::UInt64, false)),
                array4.clone() as ArrayRef,
            ),
            (
                Arc::new(Field::new("y", DataType::Int32, false)),
                array5.clone() as ArrayRef,
            ),
            (
                Arc::new(Field::new("z", DataType::UInt8, false)),
                array6.clone() as ArrayRef,
            ),
        ]));

        let test_cases = TestCases::default()
            .with_range(0..2)
            .with_range(0..6)
            .with_range(1..4)
            .with_indices(vec![1, 3, 7]);

        let mut metadata = HashMap::new();
        metadata.insert("packed".to_string(), "true".to_string());

        check_round_trip_encoding_of_data(
            vec![struct_array1, struct_array2],
            &test_cases,
            metadata,
        )
        .await;
    }

    fn reference_packed_decode(
        data: &[u8],
        fields: &Fields,
        row_size: usize,
        rows_to_skip: usize,
        num_rows: usize,
    ) -> Vec<Vec<u8>> {
        use lance_arrow::DataTypeExt;

        let bytes_to_skip = rows_to_skip * row_size;
        let mut out = Vec::with_capacity(fields.len());
        let mut start_index = 0;
        for field in fields {
            let w = field.data_type().byte_width();
            let mut buf = Vec::with_capacity(w * num_rows);
            let mut byte_index = start_index;
            for _ in 0..num_rows {
                let start = bytes_to_skip + byte_index;
                buf.extend_from_slice(&data[start..start + w]);
                byte_index += row_size;
            }
            start_index += w;
            out.push(buf);
        }
        out
    }

    #[test]
    fn test_packed_struct_decoder_differential() {
        use super::{DECODE_TILE_ROWS, PackedStructPageDecoder};
        use crate::data::DataBlock;
        use crate::decoder::PrimitivePageDecoder;
        use bytes::Bytes;
        use lance_arrow::DataTypeExt;

        let schemas = vec![
            // Empty struct
            Fields::empty(),
            // Single field (single-field contiguous copy)
            Fields::from(vec![Field::new("only", DataType::UInt64, false)]),
            // Single 1-byte field
            Fields::from(vec![Field::new("only_u8", DataType::UInt8, false)]),
            // Power-of-two mixed widths
            Fields::from(vec![
                Field::new("f1", DataType::UInt8, false),
                Field::new("f2", DataType::UInt16, false),
                Field::new("f4", DataType::UInt32, false),
                Field::new("f8", DataType::UInt64, false),
                Field::new("f16", DataType::FixedSizeBinary(16), false),
            ]),
            // Non-power-of-two widths including 3, 5, 12
            Fields::from(vec![
                Field::new("b3", DataType::FixedSizeBinary(3), false),
                Field::new("b5", DataType::FixedSizeBinary(5), false),
                Field::new("b12", DataType::FixedSizeBinary(12), false),
            ]),
            // 16+ fields covering all specialized and fallback widths
            Fields::from(
                (0..18)
                    .map(|i| {
                        let dt = match i % 7 {
                            0 => DataType::UInt8,
                            1 => DataType::UInt16,
                            2 => DataType::FixedSizeBinary(3),
                            3 => DataType::UInt32,
                            4 => DataType::UInt64,
                            5 => DataType::FixedSizeBinary(12),
                            _ => DataType::FixedSizeBinary(16),
                        };
                        Field::new(format!("c{i}"), dt, false)
                    })
                    .collect::<Vec<_>>(),
            ),
        ];

        for fields in schemas {
            let row_size: usize = fields.iter().map(|f| f.data_type().byte_width()).sum();
            let total_rows = DECODE_TILE_ROWS * 2 + 13;
            let raw: Vec<u8> = (0..(total_rows * row_size))
                .map(|i| (i % 251) as u8)
                .collect();
            let decoder = PackedStructPageDecoder {
                data: Bytes::from(raw.clone()),
                fields: fields.clone(),
                total_bytes_per_row: row_size,
            };

            let cases = [
                (0usize, 0usize),
                (5, 0),
                (0, 1),
                (7, 17),
                (3, DECODE_TILE_ROWS),
                (11, DECODE_TILE_ROWS + 1),
                (0, total_rows),
                (12, total_rows - 12),
            ];
            for (skip, count) in cases {
                let expected = reference_packed_decode(&raw, &fields, row_size, skip, count);
                let block = decoder.decode(skip as u64, count as u64).unwrap();
                let DataBlock::Struct(struct_block) = block else {
                    panic!("expected StructDataBlock");
                };
                assert_eq!(struct_block.children.len(), fields.len());
                for (child, exp) in struct_block.children.iter().zip(expected.iter()) {
                    let DataBlock::FixedWidth(fixed) = child else {
                        panic!("expected FixedWidthDataBlock");
                    };
                    assert_eq!(fixed.num_values, count as u64);
                    assert_eq!(fixed.data.as_ref(), exp.as_slice());
                }
            }
        }
    }

    #[test]
    fn test_packed_struct_decoder_edge_cases_and_errors() {
        use super::PackedStructPageDecoder;
        use crate::decoder::PrimitivePageDecoder;
        use bytes::Bytes;

        let fields = Fields::from(vec![
            Field::new("a", DataType::UInt32, false),
            Field::new("b", DataType::UInt64, false),
        ]);
        let row_size = 12;

        // Truncated buffer returns error instead of panicking
        let short_decoder = PackedStructPageDecoder {
            data: Bytes::from(vec![0u8; row_size * 2 - 1]),
            fields: fields.clone(),
            total_bytes_per_row: row_size,
        };
        assert!(short_decoder.decode(0, 2).is_err());
        assert!(short_decoder.decode(1, 1).is_err());

        // Zero rows succeeds even on empty buffer
        let empty_decoder = PackedStructPageDecoder {
            data: Bytes::new(),
            fields: fields.clone(),
            total_bytes_per_row: row_size,
        };
        assert!(empty_decoder.decode(0, 0).is_ok());

        // Integer overflow in rows_to_skip / num_rows returns error
        assert!(empty_decoder.decode(u64::MAX, 1).is_err());
        assert!(empty_decoder.decode(0, u64::MAX).is_err());

        // Mismatched row_size metadata returns error before allocating field buffers
        let bad_meta = PackedStructPageDecoder {
            data: Bytes::from(vec![0u8; 64]),
            fields,
            total_bytes_per_row: row_size + 1,
        };
        assert!(bad_meta.decode(0, 1).is_err());

        // Synthetic row_size=0 with non-zero field width fails cleanly even for huge num_rows
        let zero_row_size = PackedStructPageDecoder {
            data: Bytes::new(),
            fields: Fields::from(vec![Field::new("x", DataType::UInt8, false)]),
            total_bytes_per_row: 0,
        };
        assert!(zero_row_size.decode(0, isize::MAX as u64 + 1).is_err());

        // Unaligned single-field partial slice copies exact bytes into a fresh buffer
        let single_fields = Fields::from(vec![Field::new("x", DataType::UInt64, false)]);
        let raw: Vec<u8> = (0..32u8).collect();
        let bytes = Bytes::from(raw.clone()).slice(1..25); // 24 bytes, unaligned for u64
        let single_decoder = PackedStructPageDecoder {
            data: bytes,
            fields: single_fields,
            total_bytes_per_row: 8,
        };
        let block = single_decoder.decode(1, 2).unwrap();
        let crate::data::DataBlock::Struct(s) = block else {
            panic!("expected StructDataBlock");
        };
        let crate::data::DataBlock::FixedWidth(fixed) = &s.children[0] else {
            panic!("expected FixedWidthDataBlock");
        };
        assert_eq!(fixed.data.as_ref(), &raw[9..25]);
    }
}
