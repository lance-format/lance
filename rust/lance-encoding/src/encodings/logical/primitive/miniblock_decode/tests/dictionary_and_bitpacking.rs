// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

fn dictionary_test_page(
    dictionary: DataBlock,
    indices: &[u32],
    is_nullable: bool,
) -> MiniBlockDecoder {
    let loaded_chunks: VecDeque<_> = indices
        .chunks(4)
        .enumerate()
        .map(|(chunk_idx, indices)| {
            let mut chunk = Vec::new();
            chunk.extend_from_slice(&(indices.len() as u16).to_le_bytes());
            if is_nullable {
                chunk.extend_from_slice(&(indices.len() as u16 * 2).to_le_bytes());
            }
            chunk.extend_from_slice(&(indices.len() as u16 * 4).to_le_bytes());
            chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
            if is_nullable {
                for i in 0..indices.len() {
                    let level = u16::from((chunk_idx * 4 + i).is_multiple_of(3));
                    chunk.extend_from_slice(&level.to_le_bytes());
                }
                chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
            }
            for index in indices {
                chunk.extend_from_slice(&index.to_le_bytes());
            }
            chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
            LoadedChunk {
                data: LanceBuffer::from(chunk),
                items_in_chunk: indices.len() as u64,
                chunk_idx,
            }
        })
        .collect();
    MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: is_nullable.then(|| {
            Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 16,
            })) as Arc<dyn BlockDecompressor>
        }),
        value_decompressor: Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
            bits_per_value: 32,
        })),
        def_meaning: Arc::from([if is_nullable {
            DefinitionInterpretation::NullableItem
        } else {
            DefinitionInterpretation::AllValidItem
        }]),
        instructions: loaded_chunks
            .iter()
            .map(|chunk| ChunkInstructions {
                chunk_idx: chunk.chunk_idx,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: chunk.items_in_chunk,
                take_trailer: false,
            })
            .collect(),
        loaded_chunks,
        offset_in_current_chunk: 0,
        num_rows: indices.len() as u64,
        num_buffers: 1,
        dictionary: Some(Arc::new(dictionary)),
        dictionary_max_value_size: Default::default(),
        has_large_chunk: false,
    }
}

#[rstest]
#[case::utf8(DataType::Utf8)]
#[case::large_utf8(DataType::LargeUtf8)]
#[case::binary(DataType::Binary)]
#[case::large_binary(DataType::LargeBinary)]
fn test_miniblock_planned_dictionary_field_bytes(
    #[case] data_type: DataType,
    #[values(false, true)] is_nullable: bool,
    #[values(&[16][..], &[1, 10, 5][..])] batch_sizes: &[u64],
) {
    let to_array = |values: Vec<Option<&str>>| -> ArrayRef {
        match data_type {
            DataType::Utf8 => Arc::new(StringArray::from(values)),
            DataType::LargeUtf8 => Arc::new(LargeStringArray::from(values)),
            DataType::Binary => Arc::new(BinaryArray::from(
                values
                    .iter()
                    .map(|v| v.map(str::as_bytes))
                    .collect::<Vec<_>>(),
            )),
            DataType::LargeBinary => Arc::new(LargeBinaryArray::from(
                values
                    .iter()
                    .map(|v| v.map(str::as_bytes))
                    .collect::<Vec<_>>(),
            )),
            _ => unreachable!(),
        }
    };
    let offset_width = if matches!(data_type, DataType::Utf8 | DataType::Binary) {
        4
    } else {
        8
    };
    let mut field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("value", data_type.clone(), is_nullable)),
        true,
    );
    let mut expected_values = Vec::new();
    for max_length in [128, 257] {
        let longest = "x".repeat(max_length);
        let values = ["", "abc", longest.as_str()];
        let indices = [2, 0, 1, 2, 2, 2, 0, 2];
        let dictionary =
            DataBlock::from_decoded_array(to_array(values.iter().copied().map(Some).collect()));
        let page = dictionary_test_page(dictionary, &indices, is_nullable);
        field
            .accept_page(LoadedPageShard {
                decoder: Box::new(page),
                path: VecDeque::new(),
            })
            .unwrap();
        expected_values.extend(indices.iter().enumerate().map(|(i, &index)| {
            (!is_nullable || !i.is_multiple_of(3)).then(|| values[index as usize].to_string())
        }));
    }

    let mut start = 0;
    for &num_rows in batch_sizes {
        assert_eq!(field.plan_decoded_bytes(0).unwrap(), [0; 8]);
        let planned = field.plan_decoded_bytes(16 - start).unwrap();
        assert_eq!(field.plan_decoded_bytes(16 - start).unwrap(), planned);
        let expected = CANDIDATE_BATCH_SIZES.map(|candidate| {
            let rows = u64::from(candidate).min(16 - start);
            let first_rows = rows.min(8_u64.saturating_sub(start));
            let second_rows = rows - first_rows;
            let mut bytes = first_rows * 128 + second_rows * 257;
            for page_rows in [first_rows, second_rows] {
                if page_rows > 0 {
                    bytes += (page_rows + 1) * offset_width;
                }
            }
            bytes + u64::from(is_nullable) * rows.div_ceil(8)
        });
        assert_eq!(planned, expected);
        let decoded = field.drain(num_rows).unwrap().decode().unwrap();
        let end = start + num_rows;
        let expected_array = to_array(
            expected_values[start as usize..end as usize]
                .iter()
                .map(Option::as_deref)
                .collect(),
        );
        assert_eq!(decoded.array.as_ref(), expected_array.as_ref());
        let payload_bytes = decoded
            .array
            .to_data()
            .buffers()
            .iter()
            .map(|buffer| buffer.len() as u64)
            .sum::<u64>();
        let bound = planned[CANDIDATE_BATCH_SIZES
            .iter()
            .position(|&candidate| u64::from(candidate) >= num_rows)
            .unwrap()];
        assert!(bound >= payload_bytes);
        start = end;
    }
    assert_eq!(start, 16);
    assert_eq!(field.plan_decoded_bytes(0).unwrap(), [0; 8]);
}

#[test]
fn test_miniblock_planned_dictionary_bytes_include_shared_values() {
    let dictionary = Arc::new(DataBlock::FixedWidth(FixedWidthDataBlock {
        data: LanceBuffer::from(vec![0_u8; 64]),
        bits_per_value: 64,
        num_values: 8,
        block_info: BlockInfo::new(),
    }));
    let decoder = MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(32).unwrap()),
        def_meaning: Arc::from([]),
        loaded_chunks: VecDeque::new(),
        instructions: VecDeque::new(),
        offset_in_current_chunk: 0,
        num_rows: 3,
        num_buffers: 1,
        dictionary: Some(dictionary),
        dictionary_max_value_size: Default::default(),
        has_large_chunk: false,
    };

    assert_eq!(decoder.dictionary_len(), Some(8));
    assert_eq!(decoder.decoded_bytes(3).unwrap(), 64 + 3 * 8);
    assert_eq!(decoder.decoded_expanded_bytes(3).unwrap(), 3 * 8);
}

#[rstest]
#[case::zero(64, 0, Some(0))]
#[case::bitmap(1, 9, Some(2))]
#[case::wide_value(256, 3, Some(96))]
#[case::large_bitmap(1, u64::MAX, Some(u64::MAX / 8 + 1))]
#[case::large_byte_count(8, u64::MAX, Some(u64::MAX))]
#[case::large_value_width(u64::MAX, 8, Some(u64::MAX))]
#[case::overflow(64, u64::MAX, None)]
fn test_miniblock_planned_dictionary_fixed_width_limits(
    #[case] bits_per_value: u64,
    #[case] num_rows: u64,
    #[case] expected: Option<u64>,
) {
    // Metadata-only cases exercise large counts without large allocations.
    let dictionary = DataBlock::FixedWidth(FixedWidthDataBlock {
        data: LanceBuffer::empty(),
        bits_per_value,
        num_values: 1,
        block_info: BlockInfo::new(),
    });
    let page = dictionary_test_page(dictionary, &[], false);
    let result = page.decoded_expanded_bytes(num_rows);
    if let Some(expected) = expected {
        assert_eq!(result.unwrap(), expected);
    } else {
        let error = result.unwrap_err();
        assert!(matches!(error, lance_core::Error::NotSupported { .. }));
        assert!(error.to_string().contains("overflowed u64"), "{error}");
    }
}

#[rstest]
#[case::empty_value(&[0, 0], 1, Some(0))]
#[case::unequal_values(&[0, 3, 15, 16], 3, Some(12))]
#[case::trailing_offsets(&[0, 3, 15], 1, Some(3))]
#[case::nonzero_start(&[1, 3], 1, None)]
#[case::descending(&[0, 8, 3], 2, None)]
#[case::outside_values(&[0, 17], 1, None)]
#[case::truncated(&[0, 3], 2, None)]
#[case::missing_offsets(&[], 1, None)]
#[case::count_overflow(&[0], u64::MAX, None)]
fn test_miniblock_planned_dictionary_offsets(
    #[case] offsets: &[u64],
    #[case] num_values: u64,
    #[case] max_value_size: Option<u64>,
    #[values(32, 64)] bits_per_offset: u8,
    #[values(false, true)] unaligned: bool,
    #[values(false, true)] repeated: bool,
) {
    let offsets = if bits_per_offset == 32 {
        LanceBuffer::reinterpret_vec(offsets.iter().map(|&v| v as u32).collect::<Vec<_>>())
    } else {
        LanceBuffer::reinterpret_vec(offsets.to_vec())
    };
    let offsets = if unaligned {
        let mut bytes = vec![0];
        bytes.extend_from_slice(&offsets);
        LanceBuffer::from(bytes).slice_with_length(1, offsets.len())
    } else {
        offsets
    };
    let dictionary = DataBlock::VariableWidth(VariableWidthBlock {
        data: LanceBuffer::from(vec![0_u8; 16]),
        offsets,
        bits_per_offset,
        num_values,
        block_info: BlockInfo::new(),
    });
    let mut page = dictionary_test_page(dictionary, &[0, 0, 0], false);
    let overhead = page.dictionary.as_ref().unwrap().data_size()
        + 2 * (3 * 8 + page.loaded_chunks[0].data.len() as u64);
    let result = if repeated {
        page.def_meaning = Arc::from([
            DefinitionInterpretation::AllValidItem,
            DefinitionInterpretation::AllValidList,
        ]);
        assert_eq!(
            page.decoded_repeated_bytes(0, None).unwrap(),
            Default::default()
        );
        page.decoded_repeated_bytes(3, None)
            .map(|estimate| estimate.bytes - overhead)
    } else {
        assert_eq!(page.decoded_expanded_bytes(0).unwrap(), 0);
        page.decoded_expanded_bytes(3)
    };
    if let Some(max_value_size) = max_value_size {
        assert_eq!(
            result.unwrap(),
            (3 * max_value_size + 4 * u64::from(bits_per_offset / 8))
                * if repeated { 2 } else { 1 }
        );
    } else {
        let error = result.unwrap_err();
        assert!(matches!(error, lance_core::Error::NotSupported { .. }));
        assert!(error.to_string().contains("from its offsets"), "{error}");
    }
}

#[rstest]
#[case::invalid_offset_width(16, vec![0; 4])]
#[case::truncated_scalar(32, vec![0; 7])]
fn test_miniblock_planned_dictionary_invalid_offset_layout(
    #[case] bits_per_offset: u8,
    #[case] offsets: Vec<u8>,
) {
    let dictionary = DataBlock::VariableWidth(VariableWidthBlock {
        data: LanceBuffer::empty(),
        offsets: LanceBuffer::from(offsets),
        bits_per_offset,
        num_values: 1,
        block_info: BlockInfo::new(),
    });
    let page = dictionary_test_page(dictionary, &[], false);
    let error = page.decoded_expanded_bytes(1).unwrap_err();
    assert!(matches!(error, lance_core::Error::NotSupported { .. }));
    assert!(error.to_string().contains("from its offsets"), "{error}");
}

#[rstest]
fn test_miniblock_planned_dictionary_variable_width_limits(#[values(32, 64)] bits: u8) {
    let values: ArrayRef = if bits == 32 {
        Arc::new(StringArray::from(vec![""]))
    } else {
        Arc::new(LargeStringArray::from(vec![""]))
    };
    let page = dictionary_test_page(DataBlock::from_decoded_array(values), &[], false);
    let width = u64::from(bits / 8);
    let rows = u64::MAX / width - 1;
    assert_eq!(
        page.decoded_expanded_bytes(rows).unwrap(),
        (rows + 1) * width
    );
    for rows in [rows + 1, u64::MAX] {
        let error = page.decoded_expanded_bytes(rows).unwrap_err();
        assert!(matches!(error, lance_core::Error::NotSupported { .. }));
        assert!(error.to_string().contains("overflowed u64"), "{error}");
    }
    let values: ArrayRef = if bits == 32 {
        Arc::new(StringArray::from(vec!["abcdefghijklmnop"]))
    } else {
        Arc::new(LargeStringArray::from(vec!["abcdefghijklmnop"]))
    };
    let page = dictionary_test_page(DataBlock::from_decoded_array(values), &[], false);
    for rows in [u64::MAX / 16, u64::MAX / 16 + 1] {
        let error = page.decoded_expanded_bytes(rows).unwrap_err();
        assert!(matches!(error, lance_core::Error::NotSupported { .. }));
        assert!(error.to_string().contains("overflowed u64"), "{error}");
    }
}

#[rstest]
#[case::indices(8, u64::MAX)]
#[case::expanded_and_indices(u64::MAX, 1)]
#[case::page_total(u64::MAX / 2, 1)]
fn test_miniblock_planned_list_dictionary_overflow(
    #[case] bits_per_value: u64,
    #[case] items_in_chunk: u64,
) {
    let dictionary = DataBlock::FixedWidth(FixedWidthDataBlock {
        data: LanceBuffer::empty(),
        bits_per_value,
        num_values: 1,
        block_info: BlockInfo::new(),
    });
    let mut page = dictionary_test_page(dictionary, &[0; 8], false);
    page.def_meaning = Arc::from([
        DefinitionInterpretation::AllValidItem,
        DefinitionInterpretation::AllValidList,
    ]);
    // Metadata-only counts cover overflow without allocating the payload.
    for chunk in &mut page.loaded_chunks {
        let mut data = chunk.data.to_vec();
        data[..2].copy_from_slice(&8_u16.to_le_bytes());
        chunk.data = LanceBuffer::from(data);
        chunk.items_in_chunk = items_in_chunk;
    }
    let error = page
        .decoded_repeated_bytes(8, Some(bits_per_value))
        .unwrap_err();
    assert!(matches!(error, lance_core::Error::NotSupported { .. }));
    assert!(error.to_string().contains("overflowed u64"), "{error}");
}

#[test]
fn test_miniblock_planned_dictionary_retained_output() {
    let dictionary = DataBlock::from_decoded_array(Arc::new(StringArray::from(vec![
        "",
        "abc",
        "longest value",
    ])));
    let dictionary_bytes = dictionary.data_size();
    let page = dictionary_test_page(dictionary, &[2, 1, 0, 2], false);
    let data_type = DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8));
    let mut field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("value", data_type.clone(), false)),
        true,
    );
    field
        .accept_page(LoadedPageShard {
            decoder: Box::new(page),
            path: VecDeque::new(),
        })
        .unwrap();
    assert_eq!(
        field.plan_decoded_bytes(4).unwrap(),
        CANDIDATE_BATCH_SIZES.map(|n| dictionary_bytes + u64::from(n).min(4) * 8)
    );
    let decoded = field.drain(4).unwrap().decode().unwrap();
    assert_eq!(decoded.array.data_type(), &data_type);
    assert_eq!(decoded.array.len(), 4);
    assert_eq!(decoded.array.to_data().child_data()[0].len(), 3);
}

#[rstest]
#[tokio::test]
async fn test_miniblock_planned_dictionary_mixed_pages(
    #[values(false, true)] is_nullable: bool,
    #[values(false, true)] has_null_page: bool,
    #[values(false, true)] drain_together: bool,
) {
    let data_type = DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8));
    let mut field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new(
            "value",
            data_type.clone(),
            is_nullable || has_null_page,
        )),
        true,
    );
    let mut expected_values = Vec::new();
    for (page_num, values) in [
        ["", "abc", "longest value"],
        ["", "def", "another longest value"],
    ]
    .into_iter()
    .enumerate()
    {
        let indices = [2, 1, 0, 2];
        let dictionary =
            DataBlock::from_decoded_array(Arc::new(StringArray::from(values.to_vec())));
        let page = dictionary_test_page(dictionary, &indices, is_nullable);
        field
            .accept_page(LoadedPageShard {
                decoder: Box::new(page),
                path: VecDeque::new(),
            })
            .unwrap();
        expected_values.extend(indices.iter().enumerate().map(|(i, &index)| {
            (!is_nullable || !i.is_multiple_of(3)).then_some(values[index as usize])
        }));
        if page_num == 0 && has_null_page {
            let io: Arc<dyn crate::EncodingsIo> = Arc::new(SimulatedScheduler::new(Bytes::new()));
            let page = SimpleAllNullScheduler::default()
                .schedule_ranges(&[0..2], &io)
                .unwrap()
                .pop()
                .unwrap()
                .decoder_fut
                .await
                .unwrap();
            field
                .accept_page(LoadedPageShard {
                    decoder: page,
                    path: VecDeque::new(),
                })
                .unwrap();
            expected_values.extend([None, None]);
        }
    }

    let prefix = field.decoded_bytes(4).unwrap();
    if has_null_page {
        let mixed = field.decoded_bytes(5).unwrap();
        assert_eq!(field.decoded_bytes(5).unwrap(), mixed);
        assert_eq!(field.decoded_bytes(4).unwrap(), prefix);
    }
    let batches: &[u64] = if drain_together {
        if has_null_page { &[10] } else { &[8] }
    } else if has_null_page {
        &[1, 3, 2, 1, 3]
    } else {
        &[1, 4, 3]
    };
    let mut start = 0;
    for &num_rows in batches {
        assert_eq!(field.plan_decoded_bytes(0).unwrap(), [0; 8]);
        let planned = field.decoded_bytes(num_rows).unwrap();
        assert_eq!(field.decoded_bytes(num_rows).unwrap(), planned);
        let decoded = field.drain(num_rows).unwrap().decode().unwrap();
        assert_eq!(decoded.array.data_type(), &data_type);
        let actual = decoded.array.to_data().get_slice_memory_size().unwrap() as u64;
        assert!(planned >= actual, "planned {planned}, actual {actual}");
        let end = start + num_rows as usize;
        let expected = StringArray::from(expected_values[start..end].to_vec());
        let values = arrow_cast::cast(decoded.array.as_ref(), &DataType::Utf8).unwrap();
        assert_eq!(values.as_ref(), &expected as &dyn Array);
        start = end;
    }
    assert_eq!(start, expected_values.len());
    assert_eq!(field.plan_decoded_bytes(0).unwrap(), [0; 8]);
}

#[rstest]
#[case::int32(false, false)]
#[case::boolean(true, false)]
#[case::nested_int32(false, true)]
#[case::nested_boolean(true, true)]
fn test_miniblock_planned_dictionary_cross_page_validity(
    #[case] is_boolean: bool,
    #[case] is_nested: bool,
) {
    let mut expected_values = Vec::new();
    for is_nullable in [false, true] {
        let values: ArrayRef = if is_boolean {
            Arc::new(BooleanArray::from_iter(
                (0..128).map(|i| (!is_nullable || i % 2 != 0).then_some(i % 3 == 0)),
            ))
        } else {
            Arc::new(Int32Array::from_iter(
                (0..128).map(|i| (!is_nullable || i % 2 != 0).then_some(i)),
            ))
        };
        let mut values: ArrayRef = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", values.data_type().clone(), true)),
            128,
            values,
            None,
        ));
        if is_nested {
            values = Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new("item", values.data_type().clone(), true)),
                1,
                values,
                None,
            ));
        }
        expected_values.push(values);
    }
    let value_type = expected_values[0].data_type().clone();
    let data_type = DataType::Dictionary(Box::new(DataType::UInt32), Box::new(value_type));
    let mut field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("value", data_type.clone(), false)),
        true,
    );
    for values in &expected_values {
        let dictionary = DataBlock::from_decoded_array(values.clone());
        let page = dictionary_test_page(dictionary, &[0], false);
        field
            .accept_page(LoadedPageShard {
                decoder: Box::new(page),
                path: VecDeque::new(),
            })
            .unwrap();
    }
    let planned = field.decoded_bytes(2).unwrap();
    let decoded = field.drain(2).unwrap().decode().unwrap();
    assert_eq!(decoded.array.data_type(), &data_type);
    let actual = decoded.array.to_data().get_slice_memory_size().unwrap() as u64;
    let expected = arrow_select::concat::concat(
        &expected_values
            .iter()
            .map(|array| array.as_ref())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    assert_eq!(decoded.array.to_data().child_data()[0], expected.to_data());
    assert!(planned >= actual, "planned {planned}, actual {actual}");
}

enum DictionaryValueValidity {
    AllValid,
    Nullable,
    AllNull,
}

#[rstest]
#[case::all_valid(DictionaryValueValidity::AllValid)]
#[case::nullable(DictionaryValueValidity::Nullable)]
#[case::all_null(DictionaryValueValidity::AllNull)]
fn test_miniblock_planned_expanded_fsl_dictionary_allocations(
    #[case] validity: DictionaryValueValidity,
    #[values(DataType::Int8, DataType::Int32, DataType::Boolean)] leaf_type: DataType,
    #[values(1, 2, 128, 1024)] dimension: i32,
    #[values(false, true)] is_nested: bool,
    #[values(1, 2)] num_pages: u64,
    #[values(1, 17)] rows_per_page: u64,
    #[values(false, true)] is_value_plane: bool,
) {
    let is_child_nullable = !matches!(validity, DictionaryValueValidity::AllValid);
    let has_all_null_values = matches!(validity, DictionaryValueValidity::AllNull);
    let mut expected = Vec::new();
    for page_index in 0..num_pages {
        let values = Int32Array::from_iter((0..dimension).map(|i| {
            (!has_all_null_values && (!is_child_nullable || i % 2 == 0))
                .then_some((i + page_index as i32) % 128)
        }));
        let values = arrow_cast::cast(&values, &leaf_type).unwrap();
        let mut values: ArrayRef = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", leaf_type.clone(), is_child_nullable)),
            dimension,
            values,
            None,
        ));
        if is_nested {
            values = Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new(
                    "item",
                    values.data_type().clone(),
                    is_child_nullable,
                )),
                1,
                values,
                None,
            ));
        }
        expected.push(values);
    }
    let field = Arc::new(Field::new("items", expected[0].data_type().clone(), false));
    let mut decoder = StructuralPrimitiveFieldDecoder::new(&field, true);
    for values in &expected {
        let mut page = dictionary_test_page(
            DataBlock::from_decoded_array(values.clone()),
            &vec![0; rows_per_page as usize],
            false,
        );
        page.def_meaning = if is_value_plane {
            Arc::from([DefinitionInterpretation::AllValidItem])
        } else {
            Arc::from([
                DefinitionInterpretation::AllValidItem,
                DefinitionInterpretation::AllValidList,
            ])
        };
        decoder
            .accept_page(LoadedPageShard {
                decoder: Box::new(page),
                path: VecDeque::new(),
            })
            .unwrap();
    }
    assert_eq!(
        decoder.decoded_repeated_bytes(0).unwrap(),
        Default::default()
    );
    let num_rows = num_pages * rows_per_page;
    let planned = decoder.decoded_repeated_bytes(num_rows);
    if let Ok(planned) = planned {
        assert_eq!(decoder.decoded_repeated_bytes(num_rows).unwrap(), planned);
        assert_eq!(planned.max_items, num_rows);
    }
    let decoded = decoder.drain(num_rows).unwrap().decode().unwrap();
    let expected = arrow_select::concat::concat(
        &expected
            .iter()
            .flat_map(|array| std::iter::repeat_n(array.as_ref(), rows_per_page as usize))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    assert_eq!(decoded.array.as_ref(), expected.as_ref());
    if leaf_type == DataType::Boolean && !has_all_null_values {
        // The current writer excludes packed-bit FSL dictionary values.
        // Their fallback decoder can retain oversized bitmap reservations.
        let error = planned.unwrap_err();
        assert!(matches!(error, lance_core::Error::NotSupported { .. }));
        assert!(
            error
                .to_string()
                .contains("byte-aligned or all-null scalar values")
        );
        return;
    }
    let planned = planned.unwrap();
    let retained = decoded.array.get_buffer_memory_size() as u64;
    assert!(
        planned.bytes >= retained,
        "planned {}, retained {retained}",
        planned.bytes
    );
}

#[rstest]
fn test_miniblock_planned_dictionary_materialized_values(
    #[values(false, true)] is_fsl: bool,
    #[values(false, true)] has_all_null_values: bool,
    #[values(false, true)] repeated: bool,
    #[values(DataType::Boolean, DataType::Int32)] value_type: DataType,
    #[values(2, 128)] value_count: i32,
) {
    let mut values: ArrayRef = Arc::new(Int32Array::from_iter(
        (0..value_count).map(|i| (!has_all_null_values && i % 2 != 0).then_some(i)),
    ));
    values = arrow_cast::cast(values.as_ref(), &value_type).unwrap();
    if is_fsl {
        values = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", value_type, true)),
            value_count,
            values,
            None,
        ));
    }
    let data_type = DataType::Dictionary(
        Box::new(DataType::UInt32),
        Box::new(values.data_type().clone()),
    );
    let mut field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("value", data_type.clone(), false)),
        true,
    );
    let dictionary = DataBlock::from_decoded_array(values.clone());
    let mut page = dictionary_test_page(dictionary, &[if is_fsl { 0 } else { 1 }], false);
    if repeated {
        page.def_meaning = Arc::from([
            DefinitionInterpretation::AllValidItem,
            DefinitionInterpretation::AllValidList,
        ]);
    }
    field
        .accept_page(LoadedPageShard {
            decoder: Box::new(page),
            path: VecDeque::new(),
        })
        .unwrap();
    assert_eq!(field.decoded_bytes(0).unwrap(), 0);
    let planned = if repeated {
        assert_eq!(field.decoded_repeated_bytes(0).unwrap(), Default::default());
        field
            .decoded_repeated_bytes(1)
            .map(|estimate| estimate.bytes)
    } else {
        field.decoded_bytes(1)
    };
    let decoded = field.drain(1).unwrap().decode().unwrap();
    assert_eq!(decoded.array.data_type(), &data_type);
    assert_eq!(decoded.array.to_data().child_data()[0], values.to_data());
    let actual = decoded.array.to_data().get_slice_memory_size().unwrap() as u64;
    if has_all_null_values || (repeated && is_fsl) {
        assert!(
            matches!(&planned, Err(lance_core::Error::NotSupported { .. })),
            "planned {planned:?}, materialized {actual} bytes"
        );
        let error = planned.unwrap_err();
        let expected = if repeated && is_fsl {
            "Repeated byte planning is unavailable"
        } else {
            "materialized"
        };
        assert!(error.to_string().contains(expected), "{error}");
    } else {
        let planned = planned.unwrap();
        assert!(planned >= actual, "planned {planned}, actual {actual}");
        if repeated {
            let retained = decoded.array.get_buffer_memory_size() as u64;
            assert!(
                retained <= 2 * planned + 64,
                "retained {retained}, planned {planned}"
            );
        }
    }
}

#[test]
fn test_miniblock_planned_dictionary_unsupported_layouts() {
    let mut page = dictionary_test_page(DataBlock::Empty(), &[0], false);
    let error = page.decoded_expanded_bytes(1).unwrap_err();
    assert!(matches!(error, lance_core::Error::NotSupported { .. }));
    assert!(
        error
            .to_string()
            .contains("requires fixed-width or variable-width")
    );

    page.def_meaning = Arc::from([
        DefinitionInterpretation::AllValidItem,
        DefinitionInterpretation::AllValidList,
    ]);
    let error = page.decoded_repeated_bytes(1, None).unwrap_err();
    assert!(matches!(error, lance_core::Error::NotSupported { .. }));
    assert!(
        error
            .to_string()
            .contains("requires fixed-width or variable-width")
    );

    let dictionary = DataBlock::from_decoded_array(Arc::new(StringArray::from(vec!["abc"])));
    let mut page = dictionary_test_page(dictionary, &[0], false);
    page.def_meaning = Arc::from([
        DefinitionInterpretation::AllValidItem,
        DefinitionInterpretation::AllValidList,
    ]);
    let error = page.decoded_expanded_bytes(1).unwrap_err();
    assert!(matches!(error, lance_core::Error::NotSupported { .. }));
    assert!(error.to_string().contains("list reads"));
}

#[cfg(feature = "bitpacking")]
#[rstest::rstest]
#[case::small_header(false)]
#[case::large_header(true)]
fn direct_bitpacking_matches_generic_across_chunks(#[case] has_large_chunk: bool) {
    #[derive(Debug)]
    struct GenericBitpacking(InlineBitpacking);
    impl MiniBlockDecompressor for GenericBitpacking {
        fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> crate::Result<DataBlock> {
            MiniBlockDecompressor::decompress(&self.0, data, num_values)
        }
    }

    let make_chunk = |values: &[u32]| {
        let mut padded = vec![0_u32; 1024];
        padded[..values.len()].copy_from_slice(values);
        let mut packed = vec![12_u32; 1 + 384];
        // SAFETY: `padded` holds 1024 values and `packed[1..]` exactly the 384 words that
        // 1024 12-bit values take.
        unsafe { <u32 as BitPacking>::unchecked_pack(12, &padded, &mut packed[1..]) };
        let payload = bytemuck::cast_slice::<u32, u8>(&packed);
        let mut chunk = vec![0_u8; 2];
        if has_large_chunk {
            chunk.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        } else {
            chunk.extend_from_slice(&(payload.len() as u16).to_le_bytes());
        }
        let padding =
            lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(chunk.len());
        chunk.resize(chunk.len() + padding, 0);
        chunk.extend_from_slice(payload);
        LanceBuffer::from(chunk)
    };
    let first = make_chunk(&(0..1024).collect::<Vec<u32>>());
    let second = make_chunk(&[7]);
    let instruction = |chunk_idx, items_in_chunk, start, count| ChunkDrainInstructions {
        chunk_instructions: ChunkInstructions {
            chunk_idx,
            preamble: PreambleAction::Absent,
            rows_to_skip: 0,
            rows_to_take: items_in_chunk,
            take_trailer: false,
        },
        rows_to_skip: start,
        rows_to_take: count,
        preamble_action: PreambleAction::Absent,
    };
    let loaded = |chunk_idx, data: LanceBuffer, items_in_chunk| LoadedChunk {
        data,
        items_in_chunk,
        chunk_idx,
    };
    let make_task = |decompressor: Arc<dyn MiniBlockDecompressor>| DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: decompressor,
        dictionary_data: None,
        def_meaning: Arc::from([]),
        num_buffers: 1,
        max_visible_level: 0,
        chunks: vec![loaded(0, first.clone(), 1024), loaded(1, second.clone(), 1)],
        instructions: vec![
            instruction(0, 1024, 0, 1024),
            instruction(0, 1024, 10, 10),
            instruction(0, 1024, 15, 10),
            instruction(1, 1, 0, 1),
        ],
        has_large_chunk,
        variable_plan: Default::default(),
    };
    CHUNK_PARSES.set(0);
    let direct = Box::new(make_task(Arc::new(InlineBitpacking::new(32))))
        .decode()
        .unwrap();
    assert_eq!(CHUNK_PARSES.get(), 2, "one header per touched chunk");
    let generic = Box::new(make_task(Arc::new(GenericBitpacking(
        InlineBitpacking::new(32),
    ))))
    .decode()
    .unwrap();
    let direct = direct.data.as_fixed_width_ref().unwrap();
    let generic = generic.data.as_fixed_width_ref().unwrap();
    assert_eq!(direct.data, generic.data);
    let expected = (0..1024)
        .chain(10..20)
        .chain(15..25)
        .chain(std::iter::once(7))
        .collect::<Vec<u32>>();
    assert_eq!(direct.data.borrow_to_typed_view::<u32>().as_ref(), expected);

    let mut malformed = make_task(Arc::new(InlineBitpacking::new(32)));
    malformed.chunks[0].data = LanceBuffer::from(vec![0, 0, 1]);
    let error = Box::new(malformed).decode().err().unwrap();
    assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
    assert!(error.to_string().contains("header needs"));

    let mut oversized = make_task(Arc::new(InlineBitpacking::new(32)));
    oversized.instructions[0].rows_to_take = u64::MAX;
    let error = Box::new(oversized).decode().err().unwrap();
    assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
    assert!(error.to_string().contains("selected value count overflow"));
}

#[cfg(feature = "bitpacking")]
#[test]
fn direct_bitpacking_supports_sparse_nullable_and_dictionary() {
    use crate::encodings::physical::value::ValueDecompressor;
    use arrow_buffer::BooleanBufferBuilder;

    #[derive(Debug)]
    struct GenericBitpacking(InlineBitpacking);
    impl MiniBlockDecompressor for GenericBitpacking {
        fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> crate::Result<DataBlock> {
            MiniBlockDecompressor::decompress(&self.0, data, num_values)
        }
    }

    let make_nullable_chunk = |values: &[u32], defs: &[u16]| {
        let mut padded = vec![0_u32; 1024];
        padded[..values.len()].copy_from_slice(values);
        let mut packed = vec![10_u32; 1 + 320];
        // SAFETY: `padded` has 1024 elements, width `10 <= 32`, and `packed[1..]` has exact length `1024 * 10 / 32 == 320`.
        unsafe { <u32 as BitPacking>::unchecked_pack(10, &padded, &mut packed[1..]) };
        let val_payload = bytemuck::cast_slice::<u32, u8>(&packed);
        let def_payload = bytemuck::cast_slice::<u16, u8>(defs);

        let mut chunk = Vec::new();
        chunk.extend_from_slice(&(defs.len() as u16).to_le_bytes());
        chunk.extend_from_slice(&(def_payload.len() as u16).to_le_bytes());
        chunk.extend_from_slice(&(val_payload.len() as u16).to_le_bytes());
        let pad0 = lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(chunk.len());
        chunk.resize(chunk.len() + pad0, 0);
        chunk.extend_from_slice(def_payload);
        let pad1 = lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(chunk.len());
        chunk.resize(chunk.len() + pad1, 0);
        chunk.extend_from_slice(val_payload);
        LanceBuffer::from(chunk)
    };

    let vals0: Vec<u32> = (0..1024).map(|i| (i * 3) % 512).collect();
    let defs0: Vec<u16> = (0..1024).map(|i| u16::from(i % 7 == 0)).collect();
    let vals1: Vec<u32> = (0..300).map(|i| (i * 5 + 1) % 512).collect();
    let defs1: Vec<u16> = (0..300).map(|i| u16::from(i % 5 == 2)).collect();

    let c0 = make_nullable_chunk(&vals0, &defs0);
    let c1 = make_nullable_chunk(&vals1, &defs1);

    let inst = |chunk_idx, items_in_chunk, start, count| ChunkDrainInstructions {
        chunk_instructions: ChunkInstructions {
            chunk_idx,
            preamble: PreambleAction::Absent,
            rows_to_skip: 0,
            rows_to_take: items_in_chunk,
            take_trailer: false,
        },
        rows_to_skip: start,
        rows_to_take: count,
        preamble_action: PreambleAction::Absent,
    };
    let loaded = |chunk_idx, data: LanceBuffer, items_in_chunk| LoadedChunk {
        data,
        items_in_chunk,
        chunk_idx,
    };

    let dict_block = Arc::new(DataBlock::FixedWidth(FixedWidthDataBlock {
        data: LanceBuffer::reinterpret_vec((0..512_u64).map(|v| v * 100).collect::<Vec<u64>>()),
        bits_per_value: 64,
        num_values: 512,
        block_info: BlockInfo::new(),
    }));
    let def_decomp: Arc<dyn crate::compression::BlockDecompressor> = Arc::new(
        ValueDecompressor::from_flat(&crate::format::metadata::Flat { bits_per_value: 16 }),
    );

    let make_task = |decompressor: Arc<dyn MiniBlockDecompressor>| DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: Some(def_decomp.clone()),
        value_decompressor: decompressor,
        dictionary_data: Some(dict_block.clone()),
        def_meaning: Arc::from([crate::repdef::DefinitionInterpretation::NullableItem]),
        num_buffers: 1,
        max_visible_level: 0,
        chunks: vec![loaded(0, c0.clone(), 1024), loaded(1, c1.clone(), 300)],
        instructions: vec![
            // Two sparse single-element takes in chunk 0 (exercises O(1) single-element path)
            inst(0, 1024, 7, 1),
            inst(0, 1024, 513, 2),
            // One sparse take in tail chunk 1
            inst(1, 300, 299, 1),
        ],
        has_large_chunk: false,
        variable_plan: Default::default(),
    };

    CHUNK_PARSES.set(0);
    let direct = Box::new(make_task(Arc::new(InlineBitpacking::new(32))))
        .decode()
        .unwrap();
    assert_eq!(CHUNK_PARSES.get(), 2, "one header per touched chunk");
    let generic = Box::new(make_task(Arc::new(GenericBitpacking(
        InlineBitpacking::new(32),
    ))))
    .decode()
    .unwrap();

    let DataBlock::Dictionary(direct_dict) = direct.data else {
        panic!("expected dictionary block");
    };
    let DataBlock::Dictionary(generic_dict) = generic.data else {
        panic!("expected dictionary block");
    };
    assert_eq!(direct_dict.indices.data, generic_dict.indices.data);

    let mut direct_validity = BooleanBufferBuilder::new(4);
    let mut generic_validity = BooleanBufferBuilder::new(4);
    let mut direct_repdef = direct.repdef;
    let mut generic_repdef = generic.repdef;
    direct_repdef
        .unravel_validity(&mut direct_validity)
        .unwrap();
    generic_repdef
        .unravel_validity(&mut generic_validity)
        .unwrap();
    let direct_bits = direct_validity.finish();
    let generic_bits = generic_validity.finish();
    assert_eq!(direct_bits, generic_bits);
    // Indices: c0[7] (7 % 7 == 0 -> null), c0[513] (valid), c0[514] (valid), c1[299] (valid)
    assert!(!direct_bits.value(0));
    assert!(direct_bits.value(1));
    assert!(direct_bits.value(2));
    assert!(direct_bits.value(3));
}

#[test]
fn decompress_range_matches_full_slice_for_rle_binary_and_value() {
    use crate::encodings::logical::primitive::miniblock::{
        MiniBlockCompressionContext, MiniBlockCompressor,
    };
    use crate::encodings::physical::binary::{BinaryMiniBlockDecompressor, BinaryMiniBlockEncoder};
    use crate::encodings::physical::rle::{RleDecompressor, RleEncoder, RunLengthWidth};
    use crate::encodings::physical::value::{ValueDecompressor, ValueEncoder};

    // 1. RleDecompressor
    let mut rle_vals = Vec::with_capacity(512);
    for run in 0..32_u64 {
        rle_vals.extend(std::iter::repeat_n(run * 17 + 3, 16));
    }
    let rle_block = DataBlock::FixedWidth(FixedWidthDataBlock {
        data: LanceBuffer::reinterpret_vec(rle_vals.clone()),
        bits_per_value: 64,
        num_values: 512,
        block_info: BlockInfo::new(),
    });
    let ctx = MiniBlockCompressionContext::new(0, false, false);
    let rle_enc = RleEncoder::with_run_length_width(RunLengthWidth::U8);
    let (rle_comp, _) = MiniBlockCompressor::compress(&rle_enc, ctx, rle_block).unwrap();
    let rle_dec = RleDecompressor::with_run_length_width(64, RunLengthWidth::U8);
    for range in [0..0, 0..1, 15..18, 255..256, 0..512] {
        let sub = rle_dec
            .decompress_range(rle_comp.data.clone(), 512, range.clone())
            .unwrap();
        let got = sub
            .as_fixed_width_ref()
            .unwrap()
            .data
            .borrow_to_typed_view::<u64>();
        assert_eq!(
            got.as_ref(),
            &rle_vals[range.start as usize..range.end as usize]
        );
    }

    // 2. BinaryMiniBlockDecompressor (Legacy 32-bit)
    let strings: Vec<Vec<u8>> = (0..64)
        .map(|i| format!("entry-{i:04}-payload").into_bytes())
        .collect();
    let mut offsets = Vec::with_capacity(65);
    let mut raw_bytes = Vec::new();
    offsets.push(0_u32);
    for s in &strings {
        raw_bytes.extend_from_slice(s);
        offsets.push(raw_bytes.len() as u32);
    }
    let bin_block = DataBlock::VariableWidth(crate::data::VariableWidthBlock {
        data: LanceBuffer::from(raw_bytes),
        offsets: LanceBuffer::reinterpret_vec(offsets),
        bits_per_offset: 32,
        num_values: 64,
        block_info: BlockInfo::new(),
    });
    let bin_enc = BinaryMiniBlockEncoder::default();
    let (bin_comp, _) = MiniBlockCompressor::compress(&bin_enc, ctx, bin_block).unwrap();
    let bin_dec = BinaryMiniBlockDecompressor::new(32).unwrap();
    for range in [0..0, 0..1, 17..20, 63..64, 0..64] {
        let sub = bin_dec
            .decompress_range(bin_comp.data.clone(), 64, range.clone())
            .unwrap();
        let vw = sub.as_variable_width_ref().unwrap();
        assert_eq!(vw.num_values, range.end - range.start);
        let sub_offs = vw.offsets.borrow_to_typed_view::<u32>();
        assert_eq!(sub_offs[0], 0);
        for (local_idx, orig_idx) in (range.start as usize..range.end as usize).enumerate() {
            let s = sub_offs[local_idx] as usize;
            let e = sub_offs[local_idx + 1] as usize;
            assert_eq!(&vw.data[s..e], strings[orig_idx].as_slice());
        }
    }

    // 3. ValueDecompressor (Flat 64-bit)
    let val_block = DataBlock::FixedWidth(FixedWidthDataBlock {
        data: LanceBuffer::reinterpret_vec((0..128_u64).collect::<Vec<u64>>()),
        bits_per_value: 64,
        num_values: 128,
        block_info: BlockInfo::new(),
    });
    let val_enc = ValueEncoder::default();
    let (val_comp, _) = MiniBlockCompressor::compress(&val_enc, ctx, val_block).unwrap();
    let val_dec =
        ValueDecompressor::from_flat(&crate::format::metadata::Flat { bits_per_value: 64 });
    for range in [0..0, 5..6, 60..75, 0..128] {
        let sub = val_dec
            .decompress_range(val_comp.data.clone(), 128, range.clone())
            .unwrap();
        let got = sub
            .as_fixed_width_ref()
            .unwrap()
            .data
            .borrow_to_typed_view::<u64>();
        let expected: Vec<u64> = (range.start..range.end).collect();
        assert_eq!(got.as_ref(), expected.as_slice());
    }
}
