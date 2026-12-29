// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, FixedSizeListArray, Int32Array, LargeBinaryArray,
    LargeStringArray, ListArray, StringArray,
};
use arrow_schema::{DataType, Field};
use bytes::Bytes;
#[cfg(feature = "bitpacking")]
use lance_bitpacking::BitPacking;
use lance_core::cache::DeepSizeOf;
use rand::{RngCore, SeedableRng, rngs::StdRng};
use rstest::rstest;

use crate::buffer::LanceBuffer;
use crate::compression::{
    BlockCompressor, BlockDecompressor, DecompressionStrategy, DefaultDecompressionStrategy,
    MiniBlockDecompressor, PlanarDecompressionStrategy,
};
use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock, VariableWidthBlock};
use crate::decoder::{
    CANDIDATE_BATCH_SIZES, ListReadMode, LoadedPageShard, StructuralFieldDecoder,
};
use crate::decoder::{DecodePageTask, StructuralPageDecoder};
use crate::encodings::logical::primitive::chunk_index::{
    MiniBlockChunkIndex, PrefixSums, RowMapping,
};
use crate::encodings::logical::primitive::miniblock::{
    MiniBlockCompressionContext, MiniBlockCompressor,
};
use crate::encodings::logical::primitive::tests::encoded_u16_frame;
use crate::encodings::logical::primitive::{
    LoadedChunk, MINIBLOCK_ALIGNMENT, SimpleAllNullScheduler, StructuralPageScheduler,
    StructuralPrimitiveFieldDecoder,
};
#[cfg(feature = "zstd")]
use crate::encodings::logical::r#struct::StructuralStructDecoder;
use crate::encodings::physical::binary::{
    BinaryMiniBlockDecompressor, BinaryMiniBlockEncoder, VariableEncoder,
};
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::bitpacking::{CHUNK_PARSES, InlineBitpacking};
use crate::encodings::physical::block::{
    CompressionConfig, CompressionScheme, GeneralBufferCompressor,
};
use crate::encodings::physical::delta::DeltaEncoder;
use crate::encodings::physical::fsst::{
    FsstBlockDecompressor, FsstBlockEncoder, FsstMiniBlockEncoder,
};
use crate::encodings::physical::general::{
    GeneralMiniBlockCompressor, GeneralMiniBlockDecompressor,
};
use crate::encodings::physical::rle::{RleDecompressor, RunLengthWidth};
use crate::encodings::physical::value::{ValueDecompressor, ValueEncoder};
use crate::format::{EncodingUtils, metadata};
use crate::repdef::{CompositeRepDefUnraveler, DefinitionInterpretation};
use crate::testing::SimulatedScheduler;

use super::{
    ChunkDrainInstructions, ChunkInstructions, ChunkRepDefCursor, DecodeMiniBlockTask,
    MiniBlockDecoder, MiniBlockScheduler, MiniBlockSchedulerDictionary, PreambleAction,
    RepetitionIndex, StructuralProjection, Words, build_chunk_index, ensure_scheduled_rows,
};

mod dictionary_and_bitpacking;
mod scheduling_and_levels;
mod single_fixed;
mod variable_bridge;

#[rstest]
fn test_fsl_value_plane_stored_allocations(
    #[values(false, true)] has_dictionary: bool,
    #[values(false, true)] is_nullable: bool,
) {
    #[derive(Debug)]
    struct MetadataOnly;
    impl MiniBlockDecompressor for MetadataOnly {
        fn decompress(&self, _: Vec<LanceBuffer>, _: u64) -> crate::Result<DataBlock> {
            panic!("allocation planning must not decompress values");
        }
    }
    let chunk = miniblock_chunk(&[0; 16], false);
    let stored_bytes = chunk.len() as u64;
    let decoder = MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(MetadataOnly),
        def_meaning: Arc::from([if is_nullable {
            DefinitionInterpretation::NullableItem
        } else {
            DefinitionInterpretation::AllValidItem
        }]),
        loaded_chunks: VecDeque::from([LoadedChunk {
            data: chunk,
            items_in_chunk: 4,
            chunk_idx: 0,
        }]),
        instructions: [0, 3]
            .into_iter()
            .map(|rows_to_skip| ChunkInstructions {
                chunk_idx: 0,
                preamble: PreambleAction::Absent,
                rows_to_skip,
                rows_to_take: 1,
                take_trailer: false,
            })
            .collect(),
        offset_in_current_chunk: 0,
        num_rows: 2,
        num_buffers: 1,
        dictionary: has_dictionary.then(|| {
            Arc::new(DataBlock::AllNull(crate::data::AllNullDataBlock {
                num_values: 1,
            }))
        }),
        dictionary_max_value_size: Default::default(),
        has_large_chunk: false,
    };
    assert_eq!(
        decoder.decoded_repeated_bytes(0, Some(0)).unwrap(),
        Default::default()
    );
    for rows in [1, 2, 1] {
        let result = decoder.decoded_repeated_bytes(rows, Some(0));
        if is_nullable {
            let error = result.unwrap_err();
            assert!(matches!(error, lance_core::Error::NotSupported { .. }));
            assert!(error.to_string().contains("requires ordinary list values"));
        } else {
            let estimate = result.unwrap();
            let dictionary_bytes = if has_dictionary { 64 } else { 0 };
            let indices = if has_dictionary { 4 * 8 } else { 0 };
            assert_eq!(
                estimate.bytes,
                dictionary_bytes + 2 * (stored_bytes + indices)
            );
            assert_eq!(estimate.max_items, 4);
        }
    }
    let fixed = decoder.decoded_repeated_bytes(1, Some(32));
    if !is_nullable && !has_dictionary {
        let estimate = fixed.unwrap();
        assert_eq!(estimate.bytes, 2 * (stored_bytes + 4 * 4));
        assert_eq!(estimate.max_items, 4);
    } else {
        assert!(matches!(fixed, Err(lance_core::Error::NotSupported { .. })));
    }
    assert_eq!(decoder.offset_in_current_chunk, 0);
    assert_eq!(decoder.instructions.len(), 2);
    assert_eq!(decoder.loaded_chunks.len(), 1);
}

#[rstest]
#[case::fixed(Some(32), false)]
#[case::boolean(Some(1), false)]
#[case::fsl(Some(0), false)]
#[case::overflow(Some(u64::MAX), true)]
#[case::unknown_variable(None, true)]
fn test_plan_decoded_bytes_list_metadata_only(
    #[case] bits_per_value: Option<u64>,
    #[case] is_unsupported: bool,
    #[values(false, true)] has_dictionary: bool,
    #[values(false, true)] has_continuations: bool,
    #[values(false, true)] is_nullable: bool,
) {
    #[derive(Debug)]
    struct MetadataOnly;
    impl BlockDecompressor for MetadataOnly {
        fn decompress(&self, _: Option<LanceBuffer>, _: u64) -> crate::Result<DataBlock> {
            panic!("planning must not decompress repetition levels");
        }
    }
    impl MiniBlockDecompressor for MetadataOnly {
        fn decompress(&self, _: Vec<LanceBuffer>, _: u64) -> crate::Result<DataBlock> {
            panic!("planning must not decompress values");
        }
    }
    // A metadata-only codec needs no payload. Empty inner lists make the
    // structural count larger than the leaf count.
    let mut chunk = 64_u16.to_le_bytes().to_vec();
    chunk.extend_from_slice(&[0; 4]);
    chunk.resize(MINIBLOCK_ALIGNMENT, 0);
    let dictionary = has_dictionary.then(|| {
        Arc::new(match bits_per_value {
            Some(0) => DataBlock::from_decoded_array(Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new("item", DataType::Int32, false)),
                2,
                Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
                None,
            ))),
            Some(bits_per_value) => DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::empty(),
                bits_per_value,
                num_values: 1,
                block_info: BlockInfo::new(),
            }),
            None => {
                DataBlock::from_decoded_array(Arc::new(StringArray::from(vec!["", "a", "longest"])))
            }
        })
    });
    let num_chunks = if has_continuations { 3 } else { 1 };
    let dictionary_bytes = dictionary
        .as_ref()
        .map_or(0, |dictionary| dictionary.data_size());
    let decoder = MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: Some(Arc::new(MetadataOnly)),
        def_decompressor: None,
        value_decompressor: Arc::new(MetadataOnly),
        def_meaning: if is_nullable {
            Arc::from([
                DefinitionInterpretation::NullableItem,
                DefinitionInterpretation::NullableAndEmptyableList,
                DefinitionInterpretation::NullableList,
            ])
        } else {
            Arc::from([
                DefinitionInterpretation::AllValidItem,
                DefinitionInterpretation::EmptyableList,
                DefinitionInterpretation::AllValidList,
            ])
        },
        loaded_chunks: (0..num_chunks)
            .map(|chunk_idx| LoadedChunk {
                data: LanceBuffer::from(chunk.clone()),
                items_in_chunk: 32,
                chunk_idx,
            })
            .collect(),
        instructions: (0..num_chunks)
            .map(|chunk_idx| ChunkInstructions {
                chunk_idx,
                preamble: if chunk_idx == 0 {
                    PreambleAction::Absent
                } else {
                    PreambleAction::Take
                },
                rows_to_skip: 0,
                rows_to_take: u64::from(chunk_idx == 0),
                take_trailer: chunk_idx + 1 < num_chunks,
            })
            .collect(),
        offset_in_current_chunk: 0,
        num_rows: 1,
        num_buffers: 1,
        dictionary,
        dictionary_max_value_size: Default::default(),
        has_large_chunk: false,
    };
    let result = decoder.decoded_repeated_bytes(1, bits_per_value);
    if is_unsupported && !(has_dictionary && bits_per_value.is_none()) {
        let err = result.unwrap_err();
        assert!(matches!(err, lance_core::Error::NotSupported { .. }));
        assert!(
            err.to_string().contains("unavailable") || err.to_string().contains("overflowed u64"),
            "{err}"
        );
    } else {
        let estimate = result.unwrap();
        assert_eq!(estimate.max_items, 64 * num_chunks as u64);
        assert_eq!(
            decoder.decoded_repeated_bytes(1, bits_per_value).unwrap(),
            estimate
        );
        let per_chunk = if has_dictionary {
            let expanded = match bits_per_value {
                Some(bits) => (64 * bits).div_ceil(8),
                None => 64 * 7 + 65 * 4,
            };
            expanded + 32 * 8 + chunk.len() as u64
        } else {
            (32 * bits_per_value.unwrap()).div_ceil(8) + chunk.len() as u64
        };
        assert_eq!(
            estimate.bytes,
            dictionary_bytes
                + 2 * per_chunk * num_chunks as u64
                + u64::from(is_nullable) * 3 * 64
                + u64::from(bits_per_value == Some(1)) * 64
                + u64::from(has_dictionary && bits_per_value == Some(0)) * 64
        );
    }
    assert_eq!(
        decoder.decoded_repeated_dictionary_bytes(0).unwrap(),
        Default::default()
    );
    let retained = decoder.decoded_repeated_dictionary_bytes(1);
    if has_dictionary {
        let retained = retained.unwrap();
        assert_eq!(retained.max_items, 64 * num_chunks as u64);
        // Count null/empty structural slots, not just the 32 stored keys,
        // and retain the dictionary once even across continuation chunks.
        assert_eq!(
            retained.bytes,
            dictionary_bytes
                + 2 * (64 * 8 + chunk.len() as u64) * num_chunks as u64
                + u64::from(is_nullable) * 2 * 64
        );
        assert_eq!(
            decoder.decoded_repeated_dictionary_bytes(1).unwrap(),
            retained
        );
    } else {
        let error = retained.unwrap_err();
        assert!(matches!(error, lance_core::Error::NotSupported { .. }));
        assert!(
            error
                .to_string()
                .contains("materialized retained dictionary buffers")
        );
    }
    assert_eq!(decoder.offset_in_current_chunk, 0);
    assert_eq!(decoder.instructions.len(), num_chunks);
    assert_eq!(decoder.loaded_chunks.len(), num_chunks);
}

#[rstest]
fn test_miniblock_cancelled_tasks_release_exhausted_input(
    #[values(false, true)] disjoint_selections: bool,
    #[values(1, 2)] batch_size: u64,
) {
    // Cancellation drops tasks before decoding. Track the input allocation,
    // including when a partial drain or a later selection still needs it.
    let owner: Arc<[u8]> = Arc::from([0_u8; 16]);
    let weak = Arc::downgrade(&owner);
    let instructions = if disjoint_selections {
        [(0, 1), (2, 1)].as_slice()
    } else {
        [(0, 2)].as_slice()
    }
    .iter()
    .map(|&(rows_to_skip, rows_to_take)| ChunkInstructions {
        chunk_idx: 0,
        preamble: PreambleAction::Absent,
        rows_to_skip,
        rows_to_take,
        take_trailer: false,
    })
    .collect();
    let mut decoder = MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(32).unwrap()),
        def_meaning: Arc::from([]),
        loaded_chunks: VecDeque::from([LoadedChunk {
            data: LanceBuffer::reinterpret_slice(owner),
            items_in_chunk: if disjoint_selections { 3 } else { 2 },
            chunk_idx: 0,
        }]),
        instructions,
        offset_in_current_chunk: 0,
        num_rows: 2,
        num_buffers: 1,
        dictionary: None,
        dictionary_max_value_size: Default::default(),
        has_large_chunk: false,
    };

    let input = decoder.loaded_chunks[0].data.clone().into_buffer();
    let first = decoder.drain(batch_size).unwrap();
    // The observer and task each hold one reference. Only a split batch
    // leaves another on the decoder, even for disjoint selections.
    assert_eq!(input.strong_count(), 2 + usize::from(batch_size == 1));
    drop(input);
    assert!(weak.upgrade().is_some());
    if batch_size == 1 {
        drop(first);
        assert!(weak.upgrade().is_some(), "remaining selection needs input");
        let last = decoder.drain(1).unwrap();
        assert!(weak.upgrade().is_some(), "pending task needs input");
        drop(last);
    } else {
        drop(first);
    }
    assert!(weak.upgrade().is_none(), "exhausted decoder retains input");
    std::hint::black_box(&decoder);
}

#[test]
fn test_miniblock_decode_uses_exact_fixed_width_output_size() {
    #[derive(Debug)]
    struct FixedWidthMiniBlockDecompressor;

    impl MiniBlockDecompressor for FixedWidthMiniBlockDecompressor {
        fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> crate::Result<DataBlock> {
            assert_eq!(data.len(), 1);
            Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                data: data.into_iter().next().unwrap(),
                bits_per_value: 32,
                num_values,
                block_info: BlockInfo::new(),
            }))
        }

        fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
            num_values.checked_mul(4)
        }
    }

    let num_rows = 512;
    let expected_size = num_rows * 4;
    let mut chunk_data = Vec::new();
    chunk_data.extend_from_slice(&0_u16.to_le_bytes());
    chunk_data.extend_from_slice(&(expected_size as u16).to_le_bytes());
    let header_padding =
        lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(chunk_data.len());
    chunk_data.resize(chunk_data.len() + header_padding, 0);
    chunk_data.resize(chunk_data.len() + expected_size as usize, 7);

    let task = DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(FixedWidthMiniBlockDecompressor),
        dictionary_data: None,
        def_meaning: Arc::from([]),
        num_buffers: 1,
        max_visible_level: 0,
        instructions: vec![ChunkDrainInstructions {
            chunk_instructions: ChunkInstructions {
                chunk_idx: 0,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: num_rows,
                take_trailer: false,
            },
            rows_to_skip: 0,
            rows_to_take: num_rows,
            preamble_action: PreambleAction::Absent,
        }],
        chunks: vec![LoadedChunk {
            data: LanceBuffer::from(chunk_data),
            items_in_chunk: num_rows,
            chunk_idx: 0,
        }],
        has_large_chunk: false,
        variable_plan: Default::default(),
    };

    let decoded = Box::new(task).decode().unwrap();
    let values = decoded.data.as_fixed_width_ref().unwrap();
    assert_eq!(values.data.len(), expected_size as usize);
    assert_eq!(
        values.data.clone().into_buffer().capacity(),
        expected_size as usize
    );
}

// Exercise the builder directly with overlapping and out-of-order ranges,
// independent of how the scheduler normalizes user requests.
fn sparse_task(
    data: LanceBuffer,
    items_in_chunk: u64,
    codec: Arc<dyn MiniBlockDecompressor>,
) -> DecodeMiniBlockTask {
    DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: codec,
        dictionary_data: None,
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        num_buffers: 1,
        max_visible_level: 0,
        chunks: vec![LoadedChunk {
            data,
            items_in_chunk,
            chunk_idx: 0,
        }],
        instructions: [(2, 2), (0, 1), (2, 1), (2, 2)]
            .into_iter()
            .map(|(rows_to_skip, rows_to_take)| ChunkDrainInstructions {
                chunk_instructions: ChunkInstructions {
                    chunk_idx: 0,
                    preamble: PreambleAction::Absent,
                    rows_to_skip,
                    rows_to_take,
                    take_trailer: false,
                },
                rows_to_skip: 0,
                rows_to_take,
                preamble_action: PreambleAction::Absent,
            })
            .collect(),
        has_large_chunk: false,
        variable_plan: Default::default(),
    }
}

#[rstest]
fn test_sparse_nullable_builder_capacity(#[values(false, true)] repeated: bool) {
    let flat = |bits_per_value| {
        Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
            bits_per_value,
        }))
    };
    let mut chunk = Vec::new();
    let header: &[u16] = if repeated {
        &[6, 12, 12, 6]
    } else {
        &[6, 12, 6]
    };
    chunk.extend_from_slice(bytemuck::cast_slice(header));
    chunk.resize(8, 0);
    if repeated {
        // [a, b], [c], [null], [e, f]
        chunk.extend_from_slice(bytemuck::cast_slice(&[1_u16, 0, 1, 1, 1, 0, 0, 0]));
    }
    chunk.extend_from_slice(bytemuck::cast_slice(&[0_u16, 0, 0, 1, 0, 0, 0, 0]));
    chunk.extend_from_slice(b"abcdef");
    let mut task = sparse_task(LanceBuffer::from(chunk), 6, flat(8));
    task.def_decompressor = Some(flat(16));
    task.max_visible_level = 1;
    task.def_meaning = if repeated {
        task.rep_decompressor = Some(flat(16));
        Arc::from([
            DefinitionInterpretation::NullableItem,
            DefinitionInterpretation::AllValidList,
        ])
    } else {
        Arc::from([DefinitionInterpretation::NullableItem])
    };
    let mut decoded = Box::new(task).decode().unwrap();
    let values = decoded.data.as_fixed_width_ref().unwrap();
    let expected: &[u8] = if repeated { b"defabddef" } else { b"cdaccd" };
    assert_eq!(values.data.as_ref(), expected);
    assert_eq!(values.data.clone().into_buffer().capacity(), expected.len());
    let mut validity = arrow_buffer::BooleanBufferBuilder::new(expected.len());
    decoded.repdef.unravel_validity(&mut validity).unwrap();
    assert!(
        validity
            .finish()
            .iter()
            .eq(expected.iter().map(|&v| v != b'd'))
    );
    if repeated {
        let mut offsets = Vec::<i32>::new();
        decoded.repdef.unravel_offsets(&mut offsets, None).unwrap();
        assert_eq!(offsets, [0, 1, 3, 5, 6, 7, 9]);
    }
}

#[rstest]
#[case::single_chunk(false, false)]
#[case::partial_only(true, false)]
#[case::partial_then_complete_twice(true, true)]
fn test_sparse_binary_builder_capacity(
    #[case] cross_chunk: bool,
    #[case] repeat_complete: bool,
    #[values(32, 64)] bits: u8,
) {
    let payload = binary_value_buffer(&[b"a", &[0; 8192], b"xyz", b""], bits);
    let mut task = sparse_task(
        miniblock_chunk(&payload, false),
        4,
        Arc::new(BinaryMiniBlockDecompressor::new(bits).unwrap()),
    );
    if cross_chunk {
        let second = miniblock_chunk(&binary_value_buffer(&[b"a", b"", b"xyz", b""], bits), false);
        task.chunks.push(LoadedChunk {
            data: second.clone(),
            items_in_chunk: 4,
            chunk_idx: 1,
        });
        for inst in &mut task.instructions[1..] {
            inst.chunk_instructions.chunk_idx = 1;
        }
        if repeat_complete {
            // The first read of chunk 1 is partial. Both later reads are complete.
            for inst in &mut task.instructions[2..] {
                inst.chunk_instructions.rows_to_skip = 0;
                inst.chunk_instructions.rows_to_take = 4;
                inst.rows_to_take = 4;
            }
        }
        let first = task
            .value_decompressor
            .decompress_range(vec![LanceBuffer::from(payload)], 4, 2..4)
            .unwrap();
        let expected = if repeat_complete {
            second.len() as u64
        } else {
            0
        };
        assert_eq!(
            task.builder_capacity(&first, std::iter::once(0..2)),
            Some(expected)
        );
    }
    let decoded = Box::new(task).decode().unwrap();
    let values = decoded.data.as_variable_width_ref().unwrap();
    let (expected, offsets): (&[u8], &[i64]) = if repeat_complete {
        (b"xyzaaxyzaxyz", &[0, 3, 3, 4, 5, 5, 8, 8, 9, 9, 12, 12])
    } else {
        (b"xyzaxyzxyz", &[0, 3, 3, 4, 7, 10, 10])
    };
    assert_eq!(values.data.as_ref(), expected);
    if !cross_chunk {
        assert_eq!(
            values.data.clone().into_buffer().capacity(),
            values.data.len()
        );
    }
    assert_eq!(values.bits_per_offset, bits);
    if bits == 32 {
        let actual = values
            .offsets
            .borrow_to_typed_view::<i32>()
            .iter()
            .copied()
            .map(i64::from)
            .collect::<Vec<_>>();
        assert_eq!(actual, offsets);
    } else {
        assert_eq!(
            values.offsets.borrow_to_typed_view::<i64>().as_ref(),
            offsets
        );
    }
}

fn binary_value_buffer(values: &[&[u8]], bits_per_offset: u8) -> Vec<u8> {
    let header_bytes = (values.len() as u64 + 1) * u64::from(bits_per_offset / 8);
    let mut offsets = vec![header_bytes];
    let mut current = header_bytes;
    for value in values {
        current += value.len() as u64;
        offsets.push(current);
    }
    let mut buffer = if bits_per_offset == 32 {
        offsets
            .into_iter()
            .flat_map(|o| (o as u32).to_le_bytes())
            .collect::<Vec<_>>()
    } else {
        offsets
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect::<Vec<_>>()
    };
    for value in values {
        buffer.extend_from_slice(value);
    }
    buffer.resize(
        buffer
            .len()
            .next_multiple_of(usize::from(bits_per_offset / 8)),
        0,
    );
    buffer
}

fn miniblock_chunk(value_buffer: &[u8], large_header: bool) -> LanceBuffer {
    let mut chunk = Vec::new();
    chunk.extend_from_slice(&0_u16.to_le_bytes());
    if large_header {
        chunk.extend_from_slice(&(value_buffer.len() as u32).to_le_bytes());
    } else {
        chunk.extend_from_slice(&(value_buffer.len() as u16).to_le_bytes());
    }
    let padding = lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(chunk.len());
    chunk.resize(chunk.len() + padding, 0);
    chunk.extend_from_slice(value_buffer);
    let padding = lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(chunk.len());
    chunk.resize(chunk.len() + padding, 0);
    LanceBuffer::from(chunk.into_boxed_slice().into_vec())
}

#[rstest]
#[tokio::test]
async fn scattered_take_decodes_each_chunk_once(#[values(false, true)] dictionary: bool) {
    #[derive(Debug)]
    struct Counted<T> {
        inner: T,
        calls: AtomicUsize,
    }
    impl MiniBlockDecompressor for Counted<Box<dyn MiniBlockDecompressor>> {
        fn decompress(&self, data: Vec<LanceBuffer>, count: u64) -> crate::Result<DataBlock> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.decompress(data, count)
        }
        fn decompress_range(
            &self,
            data: Vec<LanceBuffer>,
            count: u64,
            range: std::ops::Range<u64>,
        ) -> crate::Result<DataBlock> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.decompress_range(data, count, range)
        }
        fn decoded_size_bytes(&self, count: u64) -> Option<u64> {
            self.inner.decoded_size_bytes(count)
        }
    }
    impl BlockDecompressor for Counted<ValueDecompressor> {
        fn decompress(&self, data: Option<LanceBuffer>, count: u64) -> crate::Result<DataBlock> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            BlockDecompressor::decompress(&self.inner, data, count)
        }
    }

    let flat = || ValueDecompressor::from_flat(&metadata::Flat { bits_per_value: 32 });
    let values = Arc::new(Counted {
        inner: if dictionary {
            Box::new(flat()) as Box<dyn MiniBlockDecompressor>
        } else {
            Box::new(BinaryMiniBlockDecompressor::new(32).unwrap())
        },
        calls: AtomicUsize::new(0),
    });
    let dict = Arc::new(Counted {
        inner: flat(),
        calls: AtomicUsize::new(0),
    });
    let mut data = Vec::new();
    let mut meta = Vec::new();
    for base in [0u32, 1024] {
        let rows = (base..base + 1024)
            .map(|i| (i % 31).to_le_bytes())
            .collect::<Vec<_>>();
        let payload = if dictionary {
            rows.concat()
        } else {
            binary_value_buffer(&rows.iter().map(|r| r.as_slice()).collect::<Vec<_>>(), 32)
        };
        let chunk = miniblock_chunk(&payload, false);
        let word = (((chunk.len() / MINIBLOCK_ALIGNMENT - 1) << 4) | 10) as u16;
        meta.extend_from_slice(&word.to_le_bytes());
        data.extend_from_slice(&chunk);
    }
    let dict_bytes = (0..31u32)
        .flat_map(|i| (i * 7).to_le_bytes())
        .collect::<Vec<_>>();
    let dict_location = (data.len() as u64, dict_bytes.len() as u64);
    let mut scheduler = super::MiniBlockScheduler {
        allow_sharding: false,
        structural_projection: None,
        structural_cache: None,
        buffers: super::MiniBlockBuffers {
            chunk_data: (0, data.len() as u64),
            chunk_metadata: (dict_location.0 + dict_location.1, meta.len() as u64),
            dictionary: dictionary.then_some(dict_location),
            repetition_index: None,
            metadata_word_bytes: 2,
        },
        priority: 0,
        items_in_page: 2048,
        repetition_index: None,
        num_buffers: 1,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: values.clone(),
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        dictionary: dictionary.then(|| MiniBlockSchedulerDictionary {
            dictionary_decompressor: dict.clone(),
            dictionary_buf_position_and_size: dict_location,
            dictionary_data_alignment: 4,
            num_dictionary_items: 31,
        }),
        page_meta: None,
        has_large_chunk: false,
    };
    let io: Arc<dyn crate::EncodingsIo> = Arc::new(SimulatedScheduler::new(data.into()));
    let mut buffers = vec![Bytes::from(meta)];
    if dictionary {
        buffers.push(Bytes::from(dict_bytes));
    }
    let init = scheduler
        .init_layout()
        .unwrap()
        .with_buffers(buffers)
        .unwrap();
    let state = scheduler.init_from_buffers(init, &io).await.unwrap();
    scheduler.try_load(&state).unwrap();

    let read = async |ranges: &[std::ops::Range<u64>]| {
        let task = scheduler
            .schedule_ranges(ranges, &io)
            .unwrap()
            .pop()
            .unwrap();
        let mut decoder = task.decoder_fut.await.unwrap();
        let page = decoder.drain(task.num_rows).unwrap().decode().unwrap();
        let capacity = match &page.data {
            DataBlock::Dictionary(d) => d.indices.data.clone().into_buffer().capacity(),
            DataBlock::VariableWidth(v) => v.data.clone().into_buffer().capacity(),
            other => panic!("unexpected block {other:?}"),
        };
        let ty = if dictionary {
            DataType::UInt32
        } else {
            DataType::Binary
        };
        (
            arrow_array::make_array(page.data.into_arrow(ty, true).unwrap()),
            capacity,
        )
    };
    let (scan, _) = read(&[0..2048]).await;
    assert_eq!(values.calls.swap(0, Ordering::Relaxed), 2);
    let indices = (0..2048u32).step_by(10).collect::<Vec<_>>();
    let ranges = indices
        .iter()
        .map(|&i| u64::from(i)..u64::from(i) + 1)
        .collect::<Vec<_>>();
    let (actual, capacity) = read(&ranges).await;
    let expected =
        arrow_select::take::take(&scan, &arrow_array::UInt32Array::from(indices), None).unwrap();
    assert_eq!(&actual, &expected);
    assert_eq!(dict.calls.load(Ordering::Relaxed), usize::from(dictionary));
    assert_eq!(values.calls.load(Ordering::Relaxed), 2);
    // Both the binary values and the dictionary keys are four bytes each.
    // Allow geometric growth but no reservation for unselected rows.
    assert!(
        capacity <= 2 * actual.len() * 4,
        "retained {capacity} bytes"
    );
}

#[rstest]
fn test_miniblock_single_binary_value_retains_only_compact_owned_input(
    #[values(32, 64)] bits_per_offset: u8,
    #[values(false, true)] large_header: bool,
    #[values(0, 1024, 2049)] payload_len: usize,
    #[values("owned", "shared", "custom", "oversized", "sliced")] ownership: &str,
) {
    let expected = vec![b'x'; payload_len];
    let chunk = miniblock_chunk(
        &binary_value_buffer(&[expected.as_slice()], bits_per_offset),
        large_header,
    );
    let mut alias = None;
    let mut owner = None;
    let chunk = match ownership {
        "owned" => chunk,
        "shared" => {
            alias = Some(chunk.clone());
            chunk
        }
        "custom" => {
            let mut backing = chunk.to_vec();
            backing.resize(backing.len() + 4096, 0);
            let backing: Arc<[u8]> = backing.into();
            owner = Some(Arc::downgrade(&backing));
            LanceBuffer::reinterpret_slice(backing).slice_with_length(0, chunk.len())
        }
        "oversized" => {
            let mut backing = Vec::with_capacity(chunk.len() + 4096);
            backing.extend_from_slice(&chunk);
            LanceBuffer::from(backing)
        }
        "sliced" => {
            let mut backing = vec![0; 16];
            backing.extend_from_slice(&chunk);
            LanceBuffer::from(backing).slice_with_length(16, chunk.len())
        }
        _ => unreachable!(),
    };
    let input_ptr = chunk.as_ptr();
    let task = DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(bits_per_offset).unwrap()),
        dictionary_data: None,
        def_meaning: Arc::from([]),
        num_buffers: 1,
        max_visible_level: 0,
        instructions: vec![ChunkDrainInstructions {
            chunk_instructions: ChunkInstructions {
                chunk_idx: 0,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: 1,
                take_trailer: false,
            },
            rows_to_skip: 0,
            rows_to_take: 1,
            preamble_action: PreambleAction::Absent,
        }],
        chunks: vec![LoadedChunk {
            data: chunk,
            items_in_chunk: 1,
            chunk_idx: 0,
        }],
        has_large_chunk: large_header,
        variable_plan: Default::default(),
    };
    let decoded = Box::new(task).decode().unwrap();
    let values = decoded.data.as_variable_width_ref().unwrap();
    assert_eq!(values.num_values, 1);
    assert_eq!(values.data.as_ref(), expected.as_slice());
    if bits_per_offset == 32 {
        assert_eq!(
            values.offsets.borrow_to_typed_view::<u32>().as_ref(),
            &[0, payload_len as u32]
        );
    } else {
        assert_eq!(
            values.offsets.borrow_to_typed_view::<u64>().as_ref(),
            &[0, payload_len as u64]
        );
    }
    assert!(values.data.clone().into_buffer().capacity() <= payload_len + 64);
    if ownership == "owned" {
        assert_eq!(
            values.data.as_ptr(),
            input_ptr,
            "reuse the proven owned allocation"
        );
    }
    if let Some(alias) = alias {
        assert_eq!(alias.as_ptr(), input_ptr);
        assert_ne!(values.data.as_ptr(), input_ptr);
    }
    if let Some(owner) = owner {
        assert!(
            owner.upgrade().is_none(),
            "result must release hidden backing"
        );
    }
}

#[rstest]
fn test_miniblock_selected_binary_value_reuses_only_compact_exhausted_input(
    #[values(32, 64)] bits_per_offset: u8,
    #[values(false, true)] large_header: bool,
    #[values(0, 128)] other_len: usize,
    #[values("first", "last", "partial")] selection: &str,
) {
    let expected = vec![b'x'; 1024];
    let other = vec![b'y'; other_len];
    let values = if selection == "last" {
        [other.as_slice(), expected.as_slice()]
    } else {
        [expected.as_slice(), other.as_slice()]
    };
    let chunk = miniblock_chunk(&binary_value_buffer(&values, bits_per_offset), large_header);
    let input_ptr = chunk.as_ptr();
    let selected_rows = if selection == "partial" { 2 } else { 1 };
    let mut decoder = MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(bits_per_offset).unwrap()),
        def_meaning: Arc::from([]),
        loaded_chunks: VecDeque::from([LoadedChunk {
            data: chunk,
            items_in_chunk: 2,
            chunk_idx: 0,
        }]),
        instructions: VecDeque::from([ChunkInstructions {
            chunk_idx: 0,
            preamble: PreambleAction::Absent,
            rows_to_skip: u64::from(selection == "last"),
            rows_to_take: selected_rows,
            take_trailer: false,
        }]),
        offset_in_current_chunk: 0,
        num_rows: selected_rows,
        num_buffers: 1,
        dictionary: None,
        dictionary_max_value_size: Default::default(),
        has_large_chunk: large_header,
    };

    let decoded = decoder.drain(1).unwrap().decode().unwrap();
    let data = decoded.data.as_variable_width_ref().unwrap();
    assert_eq!(data.num_values, 1);
    assert_eq!(data.data.as_ref(), expected.as_slice());
    let offsets = if bits_per_offset == 32 {
        data.offsets
            .borrow_to_typed_view::<u32>()
            .iter()
            .map(|&value| u64::from(value))
            .collect::<Vec<_>>()
    } else {
        data.offsets.borrow_to_typed_view::<u64>().to_vec()
    };
    assert_eq!(offsets, [0, expected.len() as u64]);
    assert!(data.data.clone().into_buffer().capacity() <= expected.len() + 64);
    if selection != "partial" && other_len == 0 {
        // The other value and headers fit inside the retained-byte bound.
        // Selecting one row must not force a second payload allocation.
        assert_eq!(
            data.data.as_ptr(),
            input_ptr,
            "reuse exhausted compact input"
        );
    } else {
        assert_ne!(data.data.as_ptr(), input_ptr);
    }
    if selection == "partial" {
        // A live parent still owns the same input. Reusing it above would
        // corrupt the later row, even when its payload is empty.
        let remaining = decoder.drain(1).unwrap().decode().unwrap();
        let remaining = remaining.data.as_variable_width_ref().unwrap();
        assert_eq!(remaining.num_values, 1);
        assert_eq!(remaining.data.as_ref(), other.as_slice());
        assert!(remaining.data.clone().into_buffer().capacity() <= other_len + 64);
    }
}

fn binary_decoder(
    bits: u8,
    large_header: bool,
    chunks: Vec<(LanceBuffer, u64)>,
) -> MiniBlockDecoder {
    let num_rows = chunks.iter().map(|(_, rows)| *rows).sum();
    let mut loaded_chunks = VecDeque::with_capacity(chunks.len());
    let mut instructions = VecDeque::with_capacity(chunks.len());
    for (chunk_idx, (data, rows)) in chunks.into_iter().enumerate() {
        loaded_chunks.push_back(LoadedChunk {
            data,
            items_in_chunk: rows,
            chunk_idx,
        });
        instructions.push_back(ChunkInstructions {
            chunk_idx,
            preamble: PreambleAction::Absent,
            rows_to_skip: 0,
            rows_to_take: rows,
            take_trailer: false,
        });
    }
    MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(bits).unwrap()),
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        loaded_chunks,
        instructions,
        offset_in_current_chunk: 0,
        num_rows,
        num_buffers: 1,
        dictionary: None,
        dictionary_max_value_size: Default::default(),
        has_large_chunk: large_header,
    }
}

#[rstest]
fn test_miniblock_binary_scan(
    #[values(32, 64)] bits: u8,
    #[values("owned", "custom", "prefix", "suffix", "joined")] mode: &str,
) {
    let first = binary_value_buffer(&[b"ab", b"", b"c"], bits);
    let mut chunk = miniblock_chunk(&first, true);
    let mut owner = None;
    if mode == "custom" {
        let mut bytes = chunk.to_vec();
        bytes.resize(bytes.len() + 4096, 0);
        let backing: Arc<[u8]> = bytes.into();
        owner = Some(Arc::downgrade(&backing));
        chunk = LanceBuffer::reinterpret_slice(backing).slice_with_length(0, chunk.len());
    } else if matches!(mode, "prefix" | "suffix") {
        let start = if mode == "prefix" { 0 } else { 4096 };
        let mut bytes = vec![0xff; chunk.len() + 4096];
        bytes[start..start + chunk.len()].copy_from_slice(&chunk);
        chunk = LanceBuffer::from(bytes).slice_with_length(start, chunk.len());
    }
    let payload = chunk
        .as_ptr()
        .wrapping_add(MINIBLOCK_ALIGNMENT + 4 * usize::from(bits / 8));
    let mut chunks = vec![(chunk, 3)];
    let mut expected = vec![0u64, 2, 2, 3];
    if mode == "joined" {
        chunks.push((
            miniblock_chunk(&binary_value_buffer(&[b"de", b"fgh"], bits), true),
            2,
        ));
        expected.extend([5, 8]);
    }
    let mut decoder = binary_decoder(bits, true, chunks);
    let rows = decoder.num_rows;
    let planned = decoder.decoded_bytes(rows).unwrap();
    let decoded = decoder.drain(rows).unwrap().decode().unwrap();
    let values = decoded.data.as_variable_width_ref().unwrap();
    assert_eq!(values.data.as_ptr() == payload, mode == "owned");
    assert!(owner.is_none_or(|weak| weak.upgrade().is_none()));
    assert_eq!(values.num_values, rows);
    assert_eq!(values.bits_per_offset, bits);
    assert_eq!(
        values.data.as_ref(),
        &b"abcdefgh"[..*expected.last().unwrap() as usize]
    );
    let offsets = if bits == 32 {
        values
            .offsets
            .borrow_to_typed_view::<u32>()
            .iter()
            .copied()
            .map(u64::from)
            .collect::<Vec<_>>()
    } else {
        values.offsets.borrow_to_typed_view::<u64>().to_vec()
    };
    assert_eq!(offsets, expected);
    let capacity = values.data.clone().into_buffer().capacity();
    assert!(capacity as u64 <= planned);
    assert!(decoded.data.data_size() <= planned);
    let retained = capacity + values.offsets.clone().into_buffer().capacity();
    assert!(retained as u64 <= 2 * planned);
    if mode != "owned" {
        assert_eq!(capacity, values.data.len());
    }
}

#[rstest]
fn test_miniblock_binary_scan_repeated_last_chunk(#[values(32, 64)] bits: u8) {
    let mut decoder = binary_decoder(
        bits,
        true,
        vec![
            (
                miniblock_chunk(&binary_value_buffer(&[b"a"], bits), true),
                1,
            ),
            (
                miniblock_chunk(&binary_value_buffer(&[b"bc"], bits), true),
                1,
            ),
        ],
    );
    // Every selection covers a whole chunk, but joining the two inputs
    // directly would drop the final repeated index.
    decoder
        .instructions
        .push_back(decoder.instructions[1].clone());
    decoder.num_rows = 3;
    let prefix = decoder.decoded_bytes(2).unwrap();
    let planned = decoder.decoded_bytes(3).unwrap();
    // The repeated selection adds its payload and two offsets, but no new input chunk.
    assert_eq!(planned, prefix + 2 + 2 * u64::from(bits / 8));
    let decoded = decoder.drain(3).unwrap().decode().unwrap();
    let values = decoded.data.as_variable_width_ref().unwrap();
    assert_eq!(values.num_values, 3);
    assert_eq!(values.bits_per_offset, bits);
    if bits == 32 {
        assert_eq!(
            values.offsets.borrow_to_typed_view::<u32>().as_ref(),
            &[0, 1, 3, 5]
        );
    } else {
        assert_eq!(
            values.offsets.borrow_to_typed_view::<u64>().as_ref(),
            &[0, 1, 3, 5]
        );
    }
    assert_eq!(values.data.as_ref(), b"abcbc");
    assert!(decoded.data.data_size() <= planned);
}

#[test]
fn test_miniblock_binary_scan_checks_interior_offsets() {
    let good = binary_value_buffer(&[b"ab", b"cd"], 32);
    let mut bad = good.clone();
    bad[4..8].copy_from_slice(&17u32.to_le_bytes());
    let mut decoder = binary_decoder(
        32,
        true,
        vec![
            (miniblock_chunk(&good, true), 2),
            (miniblock_chunk(&bad, true), 2),
        ],
    );
    let error = decoder.drain(4).unwrap().decode().unwrap_err();
    assert!(error.to_string().contains("offset at position 2 decreases"));
}

#[rstest::rstest]
fn test_miniblock_planned_binary_bytes_bound_partial_drain(
    #[values(32, 64)] bits_per_offset: u8,
    #[values(false, true)] large_header: bool,
) {
    let values = [
        vec![b'a'; 1024],
        vec![b'b'; 8192],
        vec![b'c'; 1024],
        vec![b'd'; 8192],
        vec![b'e'; 1024],
    ];
    let slices = values.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let chunk_data = miniblock_chunk(&binary_value_buffer(&slices, bits_per_offset), large_header);
    let chunk_size = chunk_data.len() as u64;
    let mut decoder = binary_decoder(
        bits_per_offset,
        large_header,
        vec![(chunk_data, values.len() as u64)],
    );

    let first = decoder.drain(2).unwrap().decode().unwrap();
    let planned = decoder.decoded_bytes(3).unwrap();
    let actual = decoder.drain(3).unwrap().decode().unwrap();
    assert_eq!(planned, chunk_size.max(actual.data.data_size()));
    for (decoded, selected) in [(first, &values[..2]), (actual, &values[2..])] {
        let data = decoded.data.as_variable_width_ref().unwrap();
        let offsets = if bits_per_offset == 32 {
            data.offsets
                .borrow_to_typed_view::<u32>()
                .iter()
                .map(|&v| v as usize)
                .collect::<Vec<_>>()
        } else {
            data.offsets
                .borrow_to_typed_view::<u64>()
                .iter()
                .map(|&v| v as usize)
                .collect::<Vec<_>>()
        };
        assert_eq!(data.num_values as usize, selected.len());
        for (row, expected) in selected.iter().enumerate() {
            assert_eq!(
                &data.data[offsets[row]..offsets[row + 1]],
                expected.as_slice()
            );
        }
        // A partial decode must not reserve output for unrelated chunk
        // values: that prevents compact consumers from reusing its buffer.
        let buffer = data.data.clone().into_buffer();
        assert!(
            buffer.capacity() <= buffer.len() + 64,
            "selected {} bytes retained {} bytes",
            buffer.len(),
            buffer.capacity()
        );
    }
}

#[rstest]
#[case::utf8(DataType::Utf8)]
#[case::large_utf8(DataType::LargeUtf8)]
#[case::binary(DataType::Binary)]
#[case::large_binary(DataType::LargeBinary)]
fn test_miniblock_planned_variable_field_bytes(
    #[case] data_type: DataType,
    #[values(false, true)] nullable: bool,
    #[values("flat", "range", "delta")] offset_codec: &str,
    #[values(false, true)] disjoint: bool,
    #[values(1, 4, 16)] batch_size: u64,
) {
    let bits_per_offset = if matches!(data_type, DataType::Utf8 | DataType::Binary) {
        32
    } else {
        64
    };
    let mut field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("value", data_type.clone(), nullable)),
        true,
    );
    let mut expected = Vec::new();
    for page_idx in 0..2 {
        let mut chunks = VecDeque::new();
        let mut value_encoding = None;
        for chunk_idx in 0..2 {
            let mut offsets = vec![0_u64];
            let mut values = Vec::new();
            let mut defs = Vec::new();
            for i in 0..4 {
                let row = page_idx * 8 + chunk_idx * 4 + i;
                let length = if offset_codec == "range" {
                    3
                } else {
                    [0, 3, 257, 1][i]
                };
                let value = char::from(b'a' + row as u8).to_string().repeat(length);
                let is_null = nullable && row % 3 == 0;
                if !disjoint || i != 1 {
                    expected.push((!is_null).then_some(value.clone()));
                }
                values.extend_from_slice(value.as_bytes());
                offsets.push(values.len() as u64);
                defs.extend_from_slice(&u16::from(is_null).to_le_bytes());
            }
            let (payload, encoding) = if offset_codec == "delta" {
                let data = if bits_per_offset == 32 {
                    LanceBuffer::reinterpret_vec(
                        offsets.iter().map(|&v| v as u32).collect::<Vec<_>>(),
                    )
                } else {
                    LanceBuffer::reinterpret_vec(offsets)
                };
                DeltaEncoder::new(bits_per_offset, 0, Box::new(ValueEncoder::default()))
                    .compress(DataBlock::FixedWidth(FixedWidthDataBlock {
                        data,
                        bits_per_value: bits_per_offset,
                        num_values: 5,
                        block_info: BlockInfo::default(),
                    }))
                    .unwrap()
            } else if offset_codec == "flat" {
                let slices = offsets
                    .windows(2)
                    .map(|pair| &values[pair[0] as usize..pair[1] as usize])
                    .collect::<Vec<_>>();
                values = binary_value_buffer(&slices, bits_per_offset as u8);
                (None, EncodingUtils::flat(bits_per_offset))
            } else {
                (None, EncodingUtils::range(bits_per_offset, 0, 3))
            };
            value_encoding = Some(metadata::Variable {
                offsets: Some(Box::new(encoding)),
            });
            let mut sections = Vec::new();
            if nullable {
                sections.push(LanceBuffer::from(defs));
            }
            sections.extend(payload);
            sections.push(LanceBuffer::from(values));
            let mut chunk = 4_u16.to_le_bytes().to_vec();
            for section in &sections {
                chunk.extend_from_slice(&(section.len() as u16).to_le_bytes());
            }
            for section in sections {
                chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
                chunk.extend_from_slice(&section);
            }
            chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
            chunks.push_back(LoadedChunk {
                data: LanceBuffer::from(chunk),
                items_in_chunk: 4,
                chunk_idx,
            });
        }
        let page = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: nullable.then(|| {
                Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                    bits_per_value: 16,
                })) as Arc<dyn BlockDecompressor>
            }),
            value_decompressor: Arc::new(
                BinaryMiniBlockDecompressor::from_variable(&value_encoding.unwrap()).unwrap(),
            ),
            def_meaning: Arc::from([if nullable {
                DefinitionInterpretation::NullableItem
            } else {
                DefinitionInterpretation::AllValidItem
            }]),
            instructions: chunks
                .iter()
                .flat_map(|chunk| {
                    let ranges = if disjoint {
                        &[(0, 1), (2, 2)][..]
                    } else {
                        &[(0, 4)][..]
                    };
                    ranges
                        .iter()
                        .map(move |&(rows_to_skip, rows_to_take)| ChunkInstructions {
                            chunk_idx: chunk.chunk_idx,
                            preamble: PreambleAction::Absent,
                            rows_to_skip,
                            rows_to_take,
                            take_trailer: false,
                        })
                })
                .collect(),
            loaded_chunks: chunks,
            offset_in_current_chunk: 0,
            num_rows: if disjoint { 6 } else { 8 },
            num_buffers: 1 + u64::from(offset_codec == "delta"),
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: false,
        };
        field
            .accept_page(LoadedPageShard {
                decoder: Box::new(page),
                path: VecDeque::new(),
            })
            .unwrap();
    }

    let num_rows = expected.len() as u64;
    let mut start = 0;
    while start < num_rows {
        let count = batch_size.min(num_rows - start);
        assert_eq!(field.plan_decoded_bytes(0).unwrap(), [0; 8]);
        let planned = field.plan_decoded_bytes(num_rows - start).unwrap();
        assert_eq!(field.plan_decoded_bytes(num_rows - start).unwrap(), planned);
        let decoded = field.drain(count).unwrap().decode().unwrap();
        let end = start + count;
        let expected_array = arrow_cast::cast(
            &StringArray::from(expected[start as usize..end as usize].to_vec()),
            &data_type,
        )
        .unwrap();
        assert_eq!(decoded.array.as_ref(), expected_array.as_ref());
        let data = decoded.array.to_data();
        let actual_bytes = data
            .buffers()
            .iter()
            .map(|buffer| buffer.len() as u64)
            .sum::<u64>()
            + data
                .nulls()
                .map_or(0, |nulls| nulls.len().div_ceil(8) as u64);
        let candidate = CANDIDATE_BATCH_SIZES
            .iter()
            .position(|&n| u64::from(n) >= count)
            .unwrap();
        assert!(planned[candidate] >= actual_bytes);
        start = end;
    }
    assert_eq!(start, num_rows);
    assert_eq!(field.plan_decoded_bytes(0).unwrap(), [0; 8]);
}

#[rstest]
#[case::generic_contiguous(true, false)]
#[case::generic_disjoint(true, true)]
#[case::flat_disjoint(false, true)]
fn test_miniblock_planned_variable_retained_capacity(
    #[case] generic: bool,
    #[case] disjoint: bool,
    #[values(4, 64, 256)] rows_per_chunk: u64,
    #[values(32, 64)] bits_per_offset: u64,
    #[values(false, true)] cross_chunk: bool,
    #[values(0, 256)] value_length: usize,
) {
    let data_type = if bits_per_offset == 32 {
        DataType::Utf8
    } else {
        DataType::LargeUtf8
    };
    let chunk_items = rows_per_chunk + u64::from(disjoint);
    let has_large_chunk = chunk_items * value_length as u64
        + (chunk_items + 1) * (bits_per_offset / 8)
        > u64::from(u16::MAX);
    let chunks: VecDeque<_> = (0..2)
        .map(|chunk_idx| {
            let value = vec![b'a' + chunk_idx as u8; value_length];
            let buffer = if generic {
                value.repeat(chunk_items as usize)
            } else {
                binary_value_buffer(
                    &vec![value.as_slice(); chunk_items as usize],
                    bits_per_offset as u8,
                )
            };
            let data = miniblock_chunk(&buffer, has_large_chunk);
            LoadedChunk {
                data,
                items_in_chunk: chunk_items,
                chunk_idx,
            }
        })
        .collect();
    let page = MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(
            BinaryMiniBlockDecompressor::from_variable(&metadata::Variable {
                offsets: Some(Box::new(if generic && value_length == 0 {
                    EncodingUtils::constant(Some(Bytes::from(vec![
                        0;
                        (bits_per_offset / 8) as usize
                    ])))
                } else if generic {
                    EncodingUtils::range(bits_per_offset, 0, value_length as u64)
                } else {
                    EncodingUtils::flat(bits_per_offset)
                })),
            })
            .unwrap(),
        ),
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        instructions: chunks
            .iter()
            .flat_map(|chunk| {
                let ranges = if disjoint {
                    vec![(0, rows_per_chunk - 1), (rows_per_chunk, 1)]
                } else {
                    vec![(0, rows_per_chunk)]
                };
                ranges
                    .into_iter()
                    .map(move |(rows_to_skip, rows_to_take)| ChunkInstructions {
                        chunk_idx: chunk.chunk_idx,
                        preamble: PreambleAction::Absent,
                        rows_to_skip,
                        rows_to_take,
                        take_trailer: false,
                    })
            })
            .collect(),
        loaded_chunks: chunks,
        offset_in_current_chunk: 0,
        num_rows: rows_per_chunk * 2,
        num_buffers: 1,
        dictionary: None,
        dictionary_max_value_size: Default::default(),
        has_large_chunk,
    };
    let mut field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("value", data_type, false)),
        true,
    );
    field
        .accept_page(LoadedPageShard {
            decoder: Box::new(page),
            path: VecDeque::new(),
        })
        .unwrap();
    field.drain(1).unwrap().decode().unwrap();
    let count = rows_per_chunk - u64::from(!cross_chunk);
    let estimates = field.plan_decoded_bytes(count).unwrap();
    assert_eq!(field.plan_decoded_bytes(count).unwrap(), estimates);
    let decoded = field.drain(count).unwrap().decode().unwrap();
    let candidate = CANDIDATE_BATCH_SIZES
        .iter()
        .position(|&n| u64::from(n) >= count)
        .unwrap();
    // Bound both buffer capacities before the batch planner adds its offsets
    // and validity margin.
    let budget = 2 * estimates[candidate];
    let retained = decoded.array.get_buffer_memory_size() as u64;
    assert_eq!(decoded.array.len() as u64, count);
    assert!(
        retained <= budget,
        "retained {retained} bytes, budget {budget}"
    );
}

#[rstest]
#[case::contiguous_large(false, u64::MAX - 8, Some(u64::MAX - 8))]
#[case::disjoint_small(true, 4, Some(20))]
#[case::disjoint_large(true, u64::MAX / 2 - 8, Some(u64::MAX - 17))]
#[case::disjoint_overflow(true, u64::MAX / 2 + 1, None)]
fn test_miniblock_disjoint_allocation_overflow(
    #[case] disjoint: bool,
    #[case] decoded_bytes: u64,
    #[case] expected: Option<u64>,
) {
    #[derive(Debug)]
    struct EstimateOnly(u64);

    impl MiniBlockDecompressor for EstimateOnly {
        fn decompress(&self, _: Vec<LanceBuffer>, _: u64) -> crate::Result<DataBlock> {
            panic!("planning must not decompress values");
        }

        fn decoded_bytes_from_chunk(&self, _: &[LanceBuffer], _: u64, _: u64) -> Option<u64> {
            Some(self.0)
        }
    }

    let data = miniblock_chunk(&[0; 8], false);
    assert_eq!(data.len(), 16);
    let ranges = if disjoint {
        &[(0, 1), (2, 1)][..]
    } else {
        &[(0, 2)][..]
    };
    let decoder = MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(EstimateOnly(decoded_bytes)),
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        instructions: ranges
            .iter()
            .map(|&(rows_to_skip, rows_to_take)| ChunkInstructions {
                chunk_idx: 0,
                preamble: PreambleAction::Absent,
                rows_to_skip,
                rows_to_take,
                take_trailer: false,
            })
            .collect(),
        loaded_chunks: VecDeque::from([LoadedChunk {
            data,
            items_in_chunk: 3,
            chunk_idx: 0,
        }]),
        offset_in_current_chunk: 0,
        num_rows: 2,
        num_buffers: 1,
        dictionary: None,
        dictionary_max_value_size: Default::default(),
        has_large_chunk: false,
    };
    for _ in 0..2 {
        let estimate = decoder.decoded_bytes(2);
        if let Some(expected) = expected {
            assert_eq!(estimate.unwrap(), expected);
        } else {
            let error = estimate.unwrap_err();
            assert!(matches!(error, lance_core::Error::NotSupported { .. }));
            assert!(
                error
                    .to_string()
                    .contains("miniblock decoded byte count overflowed"),
                "{error}"
            );
        }
    }
}

#[cfg(feature = "zstd")]
#[rstest]
#[case::non_nullable(false, false, false)]
#[case::nullable_field(true, false, false)]
#[case::nullable_struct(false, true, false)]
#[case::nullable_struct_and_field(true, true, false)]
#[case::multiple_children(false, false, true)]
fn test_miniblock_planned_general_large_bound(
    #[case] is_field_nullable: bool,
    #[case] is_struct_nullable: bool,
    #[case] has_other_child: bool,
    #[values(false, true)] is_large: bool,
    #[values(32, 64)] bits_per_offset: u8,
) {
    let bound = if is_large { u64::MAX - 7 } else { 1024 };
    let data = miniblock_chunk(&bound.to_le_bytes(), false);
    let encoding = EncodingUtils::wrapped(
        CompressionConfig::new(CompressionScheme::Zstd, None),
        EncodingUtils::variable(EncodingUtils::flat(u64::from(bits_per_offset))),
    )
    .unwrap();
    let strategy = DefaultDecompressionStrategy::default();
    let page = MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: strategy
            .create_miniblock_decompressor(&encoding, &strategy)
            .unwrap()
            .into(),
        def_meaning: Arc::from([]),
        loaded_chunks: VecDeque::from([LoadedChunk {
            data,
            items_in_chunk: 64,
            chunk_idx: 0,
        }]),
        instructions: VecDeque::from([ChunkInstructions {
            chunk_idx: 0,
            preamble: PreambleAction::Absent,
            rows_to_skip: 0,
            rows_to_take: 64,
            take_trailer: false,
        }]),
        offset_in_current_chunk: 0,
        num_rows: 64,
        num_buffers: 1,
        dictionary: None,
        dictionary_max_value_size: Default::default(),
        has_large_chunk: false,
    };
    let data_type = if bits_per_offset == 32 {
        DataType::Utf8
    } else {
        DataType::LargeUtf8
    };
    let mut fields = vec![Field::new("value", data_type, is_field_nullable)];
    if has_other_child {
        fields.push(Field::new("id", DataType::Int64, false));
    }
    let mut decoder =
        StructuralStructDecoder::new(fields.into(), false, false, is_struct_nullable).unwrap();
    decoder
        .accept_page(LoadedPageShard {
            decoder: Box::new(page),
            path: VecDeque::from([0]),
        })
        .unwrap();
    let result = decoder.plan_decoded_bytes(64);
    if is_large && (is_field_nullable || is_struct_nullable || has_other_child) {
        let error = result.unwrap_err();
        assert!(matches!(error, lance_core::Error::NotSupported { .. }));
        assert!(error.to_string().contains("overflowed u64"), "{error}");
    } else {
        let expected = CANDIDATE_BATCH_SIZES.map(|candidate| {
            let rows = u64::from(candidate).min(64);
            bound
                + u64::from(is_field_nullable || is_struct_nullable) * rows.div_ceil(8)
                + u64::from(is_struct_nullable) * rows.div_ceil(8)
                + u64::from(has_other_child) * rows * 8
        });
        assert_eq!(result.unwrap(), expected);
    }
}

#[rstest]
#[case::full(false)]
#[case::sparse(true)]
fn test_general_binary_builder_capacity(
    #[case] sparse: bool,
    #[values(CompressionScheme::Zstd, CompressionScheme::Lz4)] scheme: CompressionScheme,
) {
    let compression = CompressionConfig::new(scheme, None);
    let compressor = GeneralBufferCompressor::get_compressor(compression).unwrap();
    let mut rng = StdRng::seed_from_u64(42);
    let mut expected = Vec::new();
    let chunks = (0..4)
        .map(|index| {
            // Leave just enough repetition to make the stored size fall
            // slightly short of the payload when appending the last chunk.
            let mut large = vec![0; 16384];
            rng.fill_bytes(&mut large[512..]);
            let rows: [&[u8]; 4] = [&[index], &large, b"last", b""];
            let mut compressed = Vec::new();
            compressor
                .compress(&binary_value_buffer(&rows, 32), &mut compressed)
                .unwrap();
            let chunk = miniblock_chunk(&compressed, true);
            assert!((large.len() * 9 / 10..large.len()).contains(&chunk.len()));
            if sparse {
                expected.extend([rows[0].to_vec(), rows[2].to_vec()]);
            } else {
                expected.extend(rows.map(<[u8]>::to_vec));
            }
            (chunk, 4)
        })
        .collect();
    let mut decoder = binary_decoder(32, true, chunks);
    decoder.value_decompressor = Arc::new(GeneralMiniBlockDecompressor::new(
        Box::new(BinaryMiniBlockDecompressor::new(32).unwrap()),
        compression,
    ));
    if sparse {
        decoder.instructions = decoder
            .instructions
            .iter()
            .flat_map(|inst| {
                [0, 2].map(|rows_to_skip| ChunkInstructions {
                    rows_to_skip,
                    rows_to_take: 1,
                    ..inst.clone()
                })
            })
            .collect();
    }
    let expected = BinaryArray::from_iter_values(expected);
    let decoded = decoder
        .drain(expected.len() as u64)
        .unwrap()
        .decode()
        .unwrap()
        .data;
    let actual = BinaryArray::from(decoded.into_arrow(DataType::Binary, true).unwrap());
    assert_eq!(actual, expected);
    let capacity = actual.values().capacity();
    let payload = expected.value_data().len();
    assert!(
        capacity <= payload + 64,
        "retained {capacity} bytes for {payload} bytes of payload"
    );
}

#[cfg(feature = "zstd")]
#[rstest]
fn test_general_binary_builder_capacity_rejects_oversized_prefix(
    #[values(1_u64 << 40, u64::MAX - 7)] declared: u64,
) {
    let compression = CompressionConfig::new(CompressionScheme::Zstd, None);
    let mut task = sparse_task(
        miniblock_chunk(&[], false),
        4,
        Arc::new(GeneralMiniBlockDecompressor::new(
            Box::new(BinaryMiniBlockDecompressor::new(64).unwrap()),
            compression,
        )),
    );
    // The first chunk is partially selected. Only the second, corrupt
    // chunk contributes to the hint, which we inspect before allocation.
    task.instructions.truncate(2);
    task.instructions[1].chunk_instructions.chunk_idx = 1;
    task.chunks.push(LoadedChunk {
        data: miniblock_chunk(&declared.to_le_bytes(), false),
        items_in_chunk: 1,
        chunk_idx: 1,
    });
    let first = DataBlock::from_arrays(
        &[Arc::new(LargeBinaryArray::from_iter_values([b"a", b"b"]))],
        2,
    );
    assert_eq!(
        task.builder_capacity(&first, std::iter::once(0..2)),
        Some(task.chunks[1].data.len() as u64)
    );
}

#[rstest]
#[case::full(&[64])]
#[case::partial(&[1, 32, 31])]
fn test_miniblock_planned_general_bytes(
    #[case] batch_sizes: &[u64],
    #[values(CompressionScheme::Lz4, CompressionScheme::Zstd)] scheme: CompressionScheme,
    #[values(32, 64)] bits_per_offset: u8,
    #[values(false, true)] large_header: bool,
    #[values(false, true)] is_fsst_encoded: bool,
) {
    let compression = CompressionConfig::new(scheme, None);
    let values = (0..64)
        .map(|row| {
            if row == 0 {
                String::new()
            } else {
                format!("{row}: {}", "abcdefgh".repeat(128))
            }
        })
        .collect::<Vec<_>>();
    let expected: ArrayRef = if bits_per_offset == 32 {
        Arc::new(StringArray::from(values.clone()))
    } else {
        Arc::new(LargeStringArray::from(values.clone()))
    };
    let inner: Box<dyn MiniBlockCompressor> = if is_fsst_encoded {
        Box::new(FsstMiniBlockEncoder::new(Some(4096)))
    } else {
        Box::new(BinaryMiniBlockEncoder::new(Some(4096)))
    };
    let (encoded, encoding) = GeneralMiniBlockCompressor::new(inner, compression)
        .compress(
            MiniBlockCompressionContext::new(0, true, true),
            DataBlock::from_arrays(std::slice::from_ref(&expected), expected.len() as u64),
        )
        .unwrap();
    assert!(matches!(
        encoding.compression,
        Some(metadata::compressive_encoding::Compression::General(_))
    ));
    assert!(encoded.chunks.len() > 1);
    let frame = GeneralBufferCompressor::get_compressor(compression).unwrap();
    let mut chunk_bounds = Vec::new();
    let mut byte_offset = 0;
    let mut row_offset = 0;
    let mut general_bytes = 0;
    let chunks = encoded
        .chunks
        .iter()
        .enumerate()
        .map(|(chunk_idx, chunk)| {
            let num_rows = if chunk.log_num_values == 0 {
                encoded.num_values - row_offset
            } else {
                1_u64 << chunk.log_num_values
            };
            let size = chunk.buffer_sizes[0] as usize;
            let compressed = encoded.data[0].slice_with_length(byte_offset, size);
            let raw_size = frame.exact_decompressed_size_of_value(&compressed).unwrap();
            general_bytes += raw_size;
            let data = miniblock_chunk(&compressed, large_header);
            let bound = raw_size * if is_fsst_encoded { 8 } else { 1 };
            chunk_bounds.push((
                row_offset..row_offset + num_rows,
                bound.max(data.len() as u64),
            ));
            row_offset += num_rows;
            byte_offset += size;
            LoadedChunk {
                data,
                items_in_chunk: num_rows,
                chunk_idx,
            }
        })
        .collect();
    assert_eq!(row_offset, values.len() as u64);
    if is_fsst_encoded {
        // Ensure the fixture needs an FSST expansion bound, not just General's prefix.
        assert!(general_bytes < values.iter().map(|value| value.len() as u64).sum::<u64>());
    }
    let strategy = DefaultDecompressionStrategy::default();
    let mut decoder = MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: strategy
            .create_miniblock_decompressor(&encoding, &strategy)
            .unwrap()
            .into(),
        def_meaning: Arc::from([]),
        loaded_chunks: chunks,
        instructions: chunk_bounds
            .iter()
            .enumerate()
            .map(|(chunk_idx, (rows, _))| ChunkInstructions {
                chunk_idx,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: rows.end - rows.start,
                take_trailer: false,
            })
            .collect(),
        offset_in_current_chunk: 0,
        num_rows: values.len() as u64,
        num_buffers: 1,
        dictionary: None,
        dictionary_max_value_size: Default::default(),
        has_large_chunk: large_header,
    };

    let mut start = 0;
    for &num_rows in batch_sizes {
        let end = start + num_rows;
        assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
        let planned = decoder.decoded_bytes(num_rows).unwrap();
        assert_eq!(decoder.decoded_bytes(num_rows).unwrap(), planned);
        assert_eq!(
            planned,
            chunk_bounds
                .iter()
                .filter(|(rows, _)| rows.start < end && rows.end > start)
                .map(|(_, bound)| bound)
                .sum::<u64>()
        );
        let decoded = decoder.drain(num_rows).unwrap().decode().unwrap().data;
        assert!(planned >= decoded.data_size());
        let data = decoded.as_variable_width_ref().unwrap();
        assert_eq!(data.num_values, num_rows);
        let offsets = if bits_per_offset == 32 {
            data.offsets
                .borrow_to_typed_view::<u32>()
                .iter()
                .map(|&offset| u64::from(offset))
                .collect::<Vec<_>>()
        } else {
            data.offsets.borrow_to_typed_view::<u64>().to_vec()
        };
        for (row, expected) in values[start as usize..end as usize].iter().enumerate() {
            assert_eq!(
                &data.data[offsets[row] as usize..offsets[row + 1] as usize],
                expected.as_bytes()
            );
        }
        start = end;
    }
    assert_eq!(start, values.len() as u64);
    assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
}

#[rstest]
#[case::full(&[8])]
#[case::partial(&[1, 4, 3])]
fn test_miniblock_planned_packed_struct_bytes(
    #[case] batch_sizes: &[u64],
    #[values(false, true)] large_header: bool,
) {
    let chunks = (0..2)
        .map(|chunk_idx| {
            let mut values = Vec::new();
            for id in (chunk_idx * 4)..(chunk_idx * 4 + 4) {
                values.extend_from_slice(&(id as i32).to_le_bytes());
                values.extend_from_slice(&(100 + id as i64).to_le_bytes());
            }
            let data = miniblock_chunk(&values, large_header);
            LoadedChunk {
                data,
                items_in_chunk: 4,
                chunk_idx,
            }
        })
        .collect::<VecDeque<_>>();
    let chunk_sizes = chunks
        .iter()
        .map(|chunk| chunk.data.len() as u64)
        .collect::<Vec<_>>();
    let encoding = EncodingUtils::packed_struct(EncodingUtils::flat(96), vec![32, 64]);
    let strategy = DefaultDecompressionStrategy::default();
    let mut decoder = MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: strategy
            .create_miniblock_decompressor(&encoding, &strategy)
            .unwrap()
            .into(),
        def_meaning: Arc::from([]),
        loaded_chunks: chunks,
        instructions: (0..2)
            .map(|chunk_idx| ChunkInstructions {
                chunk_idx,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: 4,
                take_trailer: false,
            })
            .collect(),
        offset_in_current_chunk: 0,
        num_rows: 8,
        num_buffers: 1,
        dictionary: None,
        dictionary_max_value_size: Default::default(),
        has_large_chunk: large_header,
    };

    let mut start = 0;
    for &num_rows in batch_sizes {
        let end = start + num_rows;
        assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
        let planned = decoder.decoded_bytes(num_rows).unwrap();
        assert_eq!(decoder.decoded_bytes(num_rows).unwrap(), planned);
        // Page planning retains the full chunk bound for a partial selection.
        let expected = chunk_sizes[(start / 4) as usize..=((end - 1) / 4) as usize]
            .iter()
            .sum::<u64>();
        assert_eq!(planned, expected);
        let decoded = decoder.drain(num_rows).unwrap().decode().unwrap().data;
        assert!(planned >= decoded.data_size());
        let fields = &decoded.as_struct_ref().unwrap().children;
        let ids = fields[0]
            .as_fixed_width_ref()
            .unwrap()
            .data
            .borrow_to_typed_slice::<i32>();
        let values = fields[1]
            .as_fixed_width_ref()
            .unwrap()
            .data
            .borrow_to_typed_slice::<i64>();
        assert_eq!(
            ids.as_ref(),
            &(start as i32..end as i32).collect::<Vec<_>>()
        );
        assert_eq!(
            values.as_ref(),
            &(100 + start as i64..100 + end as i64).collect::<Vec<_>>()
        );
        start = end;
    }
    assert_eq!(start, 8);
    assert_eq!(decoder.decoded_bytes(0).unwrap(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dictionary_init_keeps_decode_lease_after_cancellation() {
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    use futures::FutureExt;

    use crate::EncodingsIo;

    #[derive(Debug)]
    struct AdmittedIo(Arc<()>);

    impl EncodingsIo for AdmittedIo {
        fn has_payload_read_budget(&self) -> bool {
            true
        }

        fn decode_reservation(&self) -> Option<Arc<dyn Send + Sync>> {
            Some(self.0.clone())
        }

        fn with_decode_budget(&self, _bytes: u64) -> crate::Result<Option<Arc<dyn EncodingsIo>>> {
            Ok(Some(Arc::new(Self(self.0.clone()))))
        }

        fn submit_request(
            &self,
            _: Vec<std::ops::Range<u64>>,
            _: u64,
        ) -> futures::future::BoxFuture<'static, crate::Result<Vec<Bytes>>> {
            async { unreachable!() }.boxed()
        }
    }

    struct ReleaseOnDrop(Arc<AtomicBool>);

    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[derive(Debug)]
    struct CpuDictionary {
        started: Arc<AtomicBool>,
        release: Arc<AtomicBool>,
        finished: Arc<AtomicBool>,
    }

    impl BlockDecompressor for CpuDictionary {
        fn decompress(
            &self,
            data: Option<LanceBuffer>,
            num_values: u64,
        ) -> crate::Result<DataBlock> {
            self.started.store(true, Ordering::SeqCst);
            let deadline = Instant::now() + Duration::from_secs(5);
            while !self.release.load(Ordering::SeqCst) && Instant::now() < deadline {
                std::hint::spin_loop();
            }
            let result = BlockDecompressor::decompress(
                &ValueDecompressor::from_flat(&metadata::Flat { bits_per_value: 32 }),
                data,
                num_values,
            );
            self.finished.store(true, Ordering::SeqCst);
            result
        }
    }

    let started = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let _release_guard = ReleaseOnDrop(release.clone());
    let finished = Arc::new(AtomicBool::new(false));
    let lease = Arc::new(());
    let weak = Arc::downgrade(&lease);
    let raw_io: Arc<dyn EncodingsIo> = Arc::new(AdmittedIo(lease));
    // Exercise the full production wrapper chain (`StructuralMetadataIo` ->
    // `SchedulerContext` / `RequestBatch` + nested `RequestBatch` + `LateReadGuard`)
    // and drop all wrapper handles before asserting the detached CPU lease.
    let cache = lance_core::cache::LanceCache::with_capacity(1024);
    let metadata_wrapped = super::super::structure::StructuralMetadataIo::wrap(
        raw_io,
        Some(lance_core::cache::WeakLanceCache::from(&cache)),
    );
    assert!(metadata_wrapped.has_payload_read_budget());
    assert!(metadata_wrapped.decode_reservation().is_some());
    let metadata_rebudgeted = metadata_wrapped
        .with_decode_budget(64)
        .unwrap()
        .expect("StructuralMetadataIo::with_decode_budget");
    let context = crate::decoder::SchedulerContext::new(
        metadata_rebudgeted,
        Arc::new(lance_core::cache::LanceCache::no_cache()),
    );
    assert!(context.io().has_payload_read_budget());
    assert!(context.io().decode_reservation().is_some());
    assert!(context.io().with_decode_budget(64).unwrap().is_some());
    let late_guard: Arc<dyn EncodingsIo> = Arc::new(context.late_read_guard());
    assert!(late_guard.has_payload_read_budget());
    assert!(late_guard.decode_reservation().is_some());
    assert!(late_guard.with_decode_budget(64).unwrap().is_some());
    let io = context.io().clone();
    drop((late_guard, context, metadata_wrapped));
    let chunk = miniblock_chunk(&0u32.to_le_bytes(), false);
    let word = (((chunk.len() / MINIBLOCK_ALIGNMENT - 1) << 4) as u16).to_le_bytes();
    let dict = Bytes::from(vec![0u8; 16 * 1024]);
    let dict_location = (chunk.len() as u64, dict.len() as u64);
    let mut scheduler = MiniBlockScheduler {
        allow_sharding: false,
        structural_projection: None,
        structural_cache: None,
        buffers: super::MiniBlockBuffers {
            chunk_data: (0, chunk.len() as u64),
            chunk_metadata: (0, 2),
            dictionary: Some(dict_location),
            repetition_index: None,
            metadata_word_bytes: 2,
        },
        priority: 0,
        items_in_page: 1,
        repetition_index: None,
        num_buffers: 1,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
            bits_per_value: 32,
        })),
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        dictionary: Some(MiniBlockSchedulerDictionary {
            dictionary_decompressor: Arc::new(CpuDictionary {
                started: started.clone(),
                release: release.clone(),
                finished: finished.clone(),
            }),
            dictionary_buf_position_and_size: dict_location,
            dictionary_data_alignment: 4,
            num_dictionary_items: 4096,
        }),
        page_meta: None,
        has_large_chunk: false,
    };
    let init = scheduler
        .init_layout()
        .unwrap()
        .with_buffers(vec![Bytes::copy_from_slice(&word), dict])
        .unwrap();
    let waiter = tokio::spawn(async move {
        let res = scheduler.init_from_buffers(init, &io).await;
        drop(io);
        res
    });
    tokio::time::timeout(Duration::from_secs(3), async {
        while !started.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    waiter.abort();
    assert!(waiter.await.map(|_| ()).unwrap_err().is_cancelled());
    assert!(
        !finished.load(Ordering::SeqCst),
        "CPU work must still be in flight at the assertion"
    );
    assert!(
        weak.upgrade().is_some(),
        "detached dictionary initialization released the decode lease while CPU work was in flight"
    );
    release.store(true, Ordering::SeqCst);
    tokio::time::timeout(Duration::from_secs(3), async {
        while !finished.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while weak.upgrade().is_some() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("decode lease must be released once detached dictionary CPU work finishes");
}
