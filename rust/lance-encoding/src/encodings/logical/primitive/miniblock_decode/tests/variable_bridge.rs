// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{Array, ArrayRef, BooleanArray, ListArray, StringArray};
use arrow_buffer::BooleanBufferBuilder;
use arrow_schema::{DataType, Field};
use lance_core::Result;
use lance_core::error::Error;
use rstest::rstest;

use super::{
    ChunkDrainInstructions, ChunkInstructions, DecodeMiniBlockTask, LoadedChunk, MiniBlockDecoder,
    PreambleAction, binary_value_buffer, miniblock_chunk,
};
use crate::buffer::LanceBuffer;
use crate::compression::{
    BlockDecompressor, DecompressionStrategy, DefaultDecompressionStrategy, MiniBlockDecompressor,
    SelectedVariableRanges, VariableWidthOffsets,
};
use crate::data::{
    AllNullDataBlock, BlockInfo, DataBlock, FixedWidthDataBlock, VariableWidthBlock,
};
use crate::decoder::{
    CANDIDATE_BATCH_SIZES, DecodePageTask, DecodedPage, ListReadMode, LoadedPageShard,
    StructuralFieldDecoder, StructuralPageDecoder, VariablePageDecodePlan,
};
use crate::encodings::logical::list::StructuralListDecoder;
use crate::encodings::logical::primitive::StructuralPrimitiveFieldDecoder;
use crate::encodings::logical::primitive::miniblock::{
    MiniBlockCompressionContext, MiniBlockCompressor,
};
use crate::encodings::logical::primitive::structure::StructuralProjection;
use crate::encodings::physical::binary::BinaryMiniBlockDecompressor;
use crate::encodings::physical::fsst::FsstMiniBlockEncoder;
use crate::encodings::physical::value::ValueDecompressor;
use crate::format::{EncodingUtils, metadata};
use crate::repdef::{
    CompositeRepDefUnraveler, DefinitionInterpretation, RepDefUnraveler, max_visible_level,
};

fn drain_inst(chunk_idx: usize, skip: u64, take: u64) -> ChunkDrainInstructions {
    ChunkDrainInstructions {
        chunk_instructions: ChunkInstructions {
            chunk_idx,
            preamble: PreambleAction::Absent,
            rows_to_skip: 0,
            rows_to_take: skip + take,
            take_trailer: false,
        },
        rows_to_skip: skip,
        rows_to_take: take,
        preamble_action: PreambleAction::Absent,
    }
}

#[derive(Debug)]
struct CountingLevelsDecompressor {
    calls: Arc<AtomicUsize>,
}

impl BlockDecompressor for CountingLevelsDecompressor {
    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let data = data.ok_or_else(|| Error::internal("expected level buffer payload"))?;
        Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            data,
            bits_per_value: 16,
            num_values,
            block_info: BlockInfo::new(),
        }))
    }
}

#[derive(Debug)]
struct ReportingVariableDecompressor {
    bits_per_offset: u8,
    bytes_per_chunk: u64,
}

impl MiniBlockDecompressor for ReportingVariableDecompressor {
    fn decompress(&self, _data: Vec<LanceBuffer>, _num_values: u64) -> Result<DataBlock> {
        Err(Error::internal("unexpected fallback decompress"))
    }

    fn supports_variable_range_plan(&self) -> bool {
        true
    }

    fn plan_variable_ranges(
        &self,
        _chunk_buffers: &[LanceBuffer],
        _num_values: u64,
        _ranges: &[Range<u64>],
    ) -> Option<(u8, u64, Option<SelectedVariableRanges>)> {
        Some((self.bits_per_offset, self.bytes_per_chunk, None))
    }

    fn decompress_ranges_into(
        &self,
        _chunk_buffers: Vec<LanceBuffer>,
        _num_values: u64,
        _ranges: &[Range<u64>],
        _out_data: &mut Vec<u8>,
        _out_offsets: &mut VariableWidthOffsets,
    ) -> Result<()> {
        Err(Error::internal("unexpected decompress_ranges_into"))
    }
}

#[derive(Debug)]
struct ConstantVariableDecoder {
    value: &'static [u8],
    remaining: u64,
}

#[derive(Debug)]
struct ConstantVariableTask {
    value: &'static [u8],
    count: u64,
}

impl DecodePageTask for ConstantVariableTask {
    fn variable_decode_plan(&self) -> Option<VariablePageDecodePlan> {
        Some(VariablePageDecodePlan {
            num_values: self.count,
            decompressed_bytes: self.count * self.value.len() as u64,
            bits_per_offset: 32,
        })
    }

    fn decode_variable_into(
        self: Box<Self>,
        out_data: &mut Vec<u8>,
        out_offsets: &mut VariableWidthOffsets,
    ) -> Result<RepDefUnraveler> {
        let VariableWidthOffsets::U32(offsets) = out_offsets else {
            return Err(Error::invalid_input("expected U32 offsets"));
        };
        for _ in 0..self.count {
            out_data.extend_from_slice(self.value);
            offsets.push(out_data.len() as u32);
        }
        Ok(RepDefUnraveler::new(
            None,
            None,
            Arc::from([DefinitionInterpretation::AllValidItem]),
            self.count,
        ))
    }

    fn decode(self: Box<Self>) -> Result<DecodedPage> {
        Err(Error::internal("expected zero-concat bridge"))
    }
}

impl StructuralPageDecoder for ConstantVariableDecoder {
    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn DecodePageTask>> {
        let count = num_rows.min(self.remaining);
        self.remaining -= count;
        Ok(Box::new(ConstantVariableTask {
            value: self.value,
            count,
        }))
    }

    fn num_rows(&self) -> u64 {
        self.remaining
    }
}

fn make_legacy_binary_task(
    chunks_vals: &[&[&[u8]]],
    bits_per_offset: u8,
    instructions: Vec<ChunkDrainInstructions>,
    def_per_chunk: Option<&[&[u16]]>,
    rep_per_chunk: Option<&[&[u16]]>,
    def_meaning: Arc<[DefinitionInterpretation]>,
    level_calls: Option<Arc<AtomicUsize>>,
) -> DecodeMiniBlockTask {
    let has_large_chunk = true;
    let has_rep = rep_per_chunk.is_some();
    let has_def = def_per_chunk.is_some();
    let chunks = chunks_vals
        .iter()
        .enumerate()
        .map(|(idx, vals)| {
            let value_bytes = binary_value_buffer(vals, bits_per_offset);
            let num_levels = def_per_chunk
                .map(|d| d[idx].len())
                .or_else(|| rep_per_chunk.map(|r| r[idx].len()))
                .unwrap_or(vals.len()) as u16;
            let mut buf = Vec::new();
            buf.extend_from_slice(&num_levels.to_le_bytes());
            let rep_bytes = rep_per_chunk.map(|r| {
                r[idx]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>()
            });
            let def_bytes = def_per_chunk.map(|d| {
                d[idx]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>()
            });
            if let Some(ref rb) = rep_bytes {
                buf.extend_from_slice(&(rb.len() as u16).to_le_bytes());
            }
            if let Some(ref db) = def_bytes {
                buf.extend_from_slice(&(db.len() as u16).to_le_bytes());
            }
            buf.extend_from_slice(&(value_bytes.len() as u32).to_le_bytes());
            let pad =
                lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(buf.len());
            buf.resize(buf.len() + pad, 0);
            if let Some(rb) = rep_bytes {
                buf.extend_from_slice(&rb);
                let pad =
                    lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(buf.len());
                buf.resize(buf.len() + pad, 0);
            }
            if let Some(db) = def_bytes {
                buf.extend_from_slice(&db);
                let pad =
                    lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(buf.len());
                buf.resize(buf.len() + pad, 0);
            }
            buf.extend_from_slice(&value_bytes);
            LoadedChunk {
                data: LanceBuffer::from(buf),
                items_in_chunk: vals.len() as u64,
                chunk_idx: idx,
            }
        })
        .collect();
    let make_dec = || -> Arc<dyn BlockDecompressor> {
        if let Some(ref c) = level_calls {
            Arc::new(CountingLevelsDecompressor {
                calls: Arc::clone(c),
            })
        } else {
            Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 16,
            }))
        }
    };
    let max_vis = max_visible_level(&def_meaning);
    DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: has_rep.then(make_dec),
        def_decompressor: has_def.then(make_dec),
        value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(bits_per_offset).unwrap()),
        dictionary_data: None,
        def_meaning,
        num_buffers: 1,
        max_visible_level: max_vis,
        chunks,
        instructions,
        has_large_chunk,
        variable_plan: Default::default(),
    }
}

fn miniblock_decoder_from_values(
    values: &[&[u8]],
    bits_per_offset: u8,
    chunk_idx: usize,
) -> MiniBlockDecoder {
    let chunk_data = miniblock_chunk(&binary_value_buffer(values, bits_per_offset), true);
    MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(bits_per_offset).unwrap()),
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        instructions: VecDeque::from([ChunkInstructions {
            chunk_idx,
            preamble: PreambleAction::Absent,
            rows_to_skip: 0,
            rows_to_take: values.len() as u64,
            take_trailer: false,
        }]),
        loaded_chunks: VecDeque::from([LoadedChunk {
            data: chunk_data,
            items_in_chunk: values.len() as u64,
            chunk_idx,
        }]),
        offset_in_current_chunk: 0,
        num_rows: values.len() as u64,
        num_buffers: 1,
        dictionary: None,
        dictionary_max_value_size: Default::default(),
        has_large_chunk: true,
    }
}

#[cfg(feature = "lz4")]
fn generic_miniblock_decoder_from_values(
    values: &[&[u8]],
    bits_per_offset: u8,
    chunk_idx: usize,
) -> MiniBlockDecoder {
    use crate::encodings::physical::block::{
        CompressionConfig, CompressionScheme, GeneralBufferCompressor,
    };

    let mut payload = Vec::new();
    let mut offsets_bytes = Vec::new();
    if bits_per_offset == 32 {
        offsets_bytes.extend_from_slice(&0_u32.to_le_bytes());
    } else {
        offsets_bytes.extend_from_slice(&0_u64.to_le_bytes());
    }
    for &v in values {
        payload.extend_from_slice(v);
        if bits_per_offset == 32 {
            offsets_bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        } else {
            offsets_bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        }
    }
    let cfg = CompressionConfig::new(CompressionScheme::Lz4, None);
    let mut compressed_offsets = Vec::new();
    GeneralBufferCompressor::get_compressor(cfg)
        .unwrap()
        .compress(&offsets_bytes, &mut compressed_offsets)
        .unwrap();
    let offsets_meta =
        EncodingUtils::wrapped(cfg, EncodingUtils::flat(u64::from(bits_per_offset))).unwrap();
    let value_decompressor = Arc::new(
        BinaryMiniBlockDecompressor::from_variable(&metadata::Variable {
            offsets: Some(Box::new(offsets_meta)),
        })
        .unwrap(),
    );

    let mut buf = Vec::new();
    buf.extend_from_slice(&(values.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(compressed_offsets.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    let pad = lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(buf.len());
    buf.resize(buf.len() + pad, 0);
    buf.extend_from_slice(&compressed_offsets);
    let pad = lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(buf.len());
    buf.resize(buf.len() + pad, 0);
    buf.extend_from_slice(&payload);

    MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor,
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        instructions: VecDeque::from([ChunkInstructions {
            chunk_idx,
            preamble: PreambleAction::Absent,
            rows_to_skip: 0,
            rows_to_take: values.len() as u64,
            take_trailer: false,
        }]),
        loaded_chunks: VecDeque::from([LoadedChunk {
            data: LanceBuffer::from(buf),
            items_in_chunk: values.len() as u64,
            chunk_idx,
        }]),
        offset_in_current_chunk: 0,
        num_rows: values.len() as u64,
        num_buffers: 2,
        dictionary: None,
        dictionary_max_value_size: Default::default(),
        has_large_chunk: true,
    }
}

#[rstest]
#[case::utf8_32(32)]
#[case::utf8_64(64)]
fn test_decode_miniblock_task_bridges_disjoint_and_caches_levels(#[case] bits_per_offset: u8) {
    let calls = Arc::new(AtomicUsize::new(0));
    let def_meaning = Arc::from([DefinitionInterpretation::NullableItem]);
    // 2 chunks, nullable strings (null rows occupy an empty slot in value buffers).
    let task = make_legacy_binary_task(
        &[&[b"aa", b"", b"bbbb", b""], &[b"", b"c", b"ddd"]],
        bits_per_offset,
        vec![
            drain_inst(0, 0, 2),
            drain_inst(0, 3, 1), // null
            drain_inst(1, 1, 2),
        ],
        Some(&[&[0, 0, 0, 1], &[1, 0, 0]]),
        None,
        def_meaning,
        Some(Arc::clone(&calls)),
    );
    // Plan twice: levels decode only once across plan + decode_variable_into.
    let plan = task.variable_decode_plan().expect("should bridge");
    assert_eq!(task.variable_decode_plan(), Some(plan));
    assert_eq!(
        plan,
        VariablePageDecodePlan {
            num_values: 5,
            decompressed_bytes: 2 + 0 + 0 + 1 + 3,
            bits_per_offset,
        }
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2, "2 chunks decoded once");

    let mut out_data = Vec::new();
    let mut out_offsets = if bits_per_offset == 32 {
        VariableWidthOffsets::U32(vec![0])
    } else {
        VariableWidthOffsets::U64(vec![0])
    };
    let mut unraveler = Box::new(task)
        .decode_variable_into(&mut out_data, &mut out_offsets)
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2, "levels must be cached");
    assert_eq!(out_data, b"aacddd");
    match out_offsets {
        VariableWidthOffsets::U32(offs) => assert_eq!(offs, vec![0, 2, 2, 2, 3, 6]),
        VariableWidthOffsets::U64(offs) => assert_eq!(offs, vec![0, 2, 2, 2, 3, 6]),
    }
    let mut validity_builder = BooleanBufferBuilder::new(5);
    unraveler.unravel_validity(&mut validity_builder).unwrap();
    let validity = validity_builder.finish();
    assert_eq!(
        validity.iter().collect::<Vec<_>>(),
        vec![true, true, false, true, true]
    );
}

#[test]
fn test_decode_miniblock_task_all_null_empty_list_shard_bridges_cleanly() {
    let def_meaning = Arc::from([
        DefinitionInterpretation::NullableAndEmptyableList,
        DefinitionInterpretation::AllValidItem,
    ]);
    let task = make_legacy_binary_task(
        &[&[b"hello"]],
        32,
        vec![drain_inst(0, 0, 2)],
        Some(&[&[2, 1, 0]]), // null list (def=2), empty list (def=1), then item (def=0)
        Some(&[&[1, 1, 1]]),
        def_meaning,
        None,
    );
    let plan = task
        .variable_decode_plan()
        .expect("empty shard should bridge");
    assert_eq!(plan.num_values, 0);
    assert_eq!(plan.decompressed_bytes, 0);
    assert_eq!(plan.bits_per_offset, 32);

    let mut out_data = Vec::new();
    let mut out_offsets = VariableWidthOffsets::U32(vec![0]);
    let unraveler = Box::new(task)
        .decode_variable_into(&mut out_data, &mut out_offsets)
        .unwrap();
    assert!(out_data.is_empty());
    match out_offsets {
        VariableWidthOffsets::U32(offs) => assert_eq!(offs, vec![0]),
        _ => panic!("expected U32 offsets"),
    }
    let mut composite = CompositeRepDefUnraveler::new(vec![unraveler]);
    let (offsets, validity) = composite.unravel_offsets::<i32>().unwrap();
    assert_eq!(offsets.as_ref(), &[0, 0, 0]);
    // In NullableAndEmptyableList, def=1 is null list and def=2 is empty list.
    assert_eq!(
        validity.unwrap().iter().collect::<Vec<_>>(),
        vec![true, false]
    );
}

#[test]
fn test_decode_miniblock_task_direct_decode_variable_into_without_plan() {
    let task = make_legacy_binary_task(
        &[&[b"one", b"two"]],
        32,
        vec![drain_inst(0, 0, 2)],
        None,
        None,
        Arc::from([DefinitionInterpretation::AllValidItem]),
        None,
    );
    let mut out_data = Vec::new();
    let mut out_offsets = VariableWidthOffsets::U32(vec![0]);
    let mut unraveler = Box::new(task)
        .decode_variable_into(&mut out_data, &mut out_offsets)
        .unwrap();
    let mut validity_builder = BooleanBufferBuilder::new(2);
    unraveler.unravel_validity(&mut validity_builder).unwrap();
    assert_eq!(
        validity_builder.finish().iter().collect::<Vec<_>>(),
        vec![true, true]
    );
    assert_eq!(out_data, b"onetwo");
    match out_offsets {
        VariableWidthOffsets::U32(offs) => assert_eq!(offs, vec![0, 3, 6]),
        _ => panic!("expected U32"),
    }
}

#[test]
fn test_decode_miniblock_task_variable_plan_fallbacks() {
    // 1. i32::MAX overflow across two chunks returns None.
    let overflow_task = DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(ReportingVariableDecompressor {
            bits_per_offset: 32,
            bytes_per_chunk: (i32::MAX as u64 / 2) + 16,
        }),
        dictionary_data: None,
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        num_buffers: 1,
        max_visible_level: 0,
        chunks: vec![
            LoadedChunk {
                data: miniblock_chunk(&[], true),
                items_in_chunk: 1,
                chunk_idx: 0,
            },
            LoadedChunk {
                data: miniblock_chunk(&[], true),
                items_in_chunk: 1,
                chunk_idx: 1,
            },
        ],
        instructions: vec![drain_inst(0, 0, 1), drain_inst(1, 0, 1)],
        has_large_chunk: true,
        variable_plan: Default::default(),
    };
    assert_eq!(overflow_task.variable_decode_plan(), None);

    // 2. dictionary_data.is_some() returns None.
    let mut dict_task = make_legacy_binary_task(
        &[&[b"x"]],
        32,
        vec![drain_inst(0, 0, 1)],
        None,
        None,
        Arc::from([DefinitionInterpretation::AllValidItem]),
        None,
    );
    dict_task.dictionary_data = Some(Arc::new(DataBlock::AllNull(AllNullDataBlock {
        num_values: 1,
    })));
    assert_eq!(dict_task.variable_decode_plan(), None);

    // 3. structural_projection.is_some() returns None.
    let mut proj_task = make_legacy_binary_task(
        &[&[b"x"]],
        32,
        vec![drain_inst(0, 0, 1)],
        None,
        None,
        Arc::from([DefinitionInterpretation::AllValidItem]),
        None,
    );
    proj_task.structural_projection = Some(StructuralProjection {
        mode: ListReadMode::Length,
        data_type: DataType::Utf8,
    });
    assert_eq!(proj_task.variable_decode_plan(), None);

    // 4. Empty chunks/instructions return None.
    let empty_task = DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(32).unwrap()),
        dictionary_data: None,
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        num_buffers: 1,
        max_visible_level: 0,
        chunks: vec![],
        instructions: vec![],
        has_large_chunk: true,
        variable_plan: Default::default(),
    };
    assert_eq!(empty_task.variable_decode_plan(), None);

    // 5. Corrupt chunk offset returns None from variable_decode_plan and Err from decode().
    let mut bad_bytes = Vec::new();
    for off in [12_u32, 16, 14] {
        bad_bytes.extend_from_slice(&off.to_le_bytes());
    }
    bad_bytes.extend_from_slice(b"abcd");
    let corrupt_task = DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(32).unwrap()),
        dictionary_data: None,
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        num_buffers: 1,
        max_visible_level: 0,
        chunks: vec![LoadedChunk {
            data: miniblock_chunk(&bad_bytes, true),
            items_in_chunk: 2,
            chunk_idx: 0,
        }],
        instructions: vec![drain_inst(0, 0, 2)],
        has_large_chunk: true,
        variable_plan: Default::default(),
    };
    assert_eq!(corrupt_task.variable_decode_plan(), None);
    assert!(matches!(
        Box::new(corrupt_task).decode(),
        Err(Error::CorruptFile { .. })
    ));

    // 6. Unsupported codec skips rep/def level decoding during variable_decode_plan().
    let calls = Arc::new(AtomicUsize::new(0));
    let unsupported_task = DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: Some(Arc::new(CountingLevelsDecompressor {
            calls: Arc::clone(&calls),
        })),
        value_decompressor: Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
            bits_per_value: 8,
        })),
        dictionary_data: None,
        def_meaning: Arc::from([DefinitionInterpretation::NullableItem]),
        num_buffers: 1,
        max_visible_level: 0,
        chunks: vec![LoadedChunk {
            data: miniblock_chunk(&[1, 2], true),
            items_in_chunk: 2,
            chunk_idx: 0,
        }],
        instructions: vec![drain_inst(0, 0, 2)],
        has_large_chunk: true,
        variable_plan: Default::default(),
    };
    assert_eq!(unsupported_task.variable_decode_plan(), None);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[cfg(feature = "lz4")]
#[rstest]
#[case::generic_32(32)]
#[case::generic_64(64)]
fn test_composite_bridges_generic_miniblock_pages(#[case] bits_per_offset: u8) {
    let dt = if bits_per_offset == 32 {
        DataType::Utf8
    } else {
        DataType::LargeUtf8
    };
    let mut field =
        StructuralPrimitiveFieldDecoder::new(&Arc::new(Field::new("v", dt.clone(), false)), true);
    let d0 = generic_miniblock_decoder_from_values(&[b"alpha", b"", b"be"], bits_per_offset, 0);
    let d1 = generic_miniblock_decoder_from_values(&[b"gamma", b"z"], bits_per_offset, 0);
    field
        .accept_page(LoadedPageShard {
            decoder: Box::new(d0),
            path: VecDeque::new(),
        })
        .unwrap();
    field
        .accept_page(LoadedPageShard {
            decoder: Box::new(d1),
            path: VecDeque::new(),
        })
        .unwrap();
    let decoded = field.drain(5).unwrap().decode().unwrap();
    assert_eq!(decoded.array.len(), 5);
    let data = decoded.array.to_data();
    let bytes_per_off = usize::from(bits_per_offset / 8);
    assert_eq!(data.buffers()[0].capacity(), 6 * bytes_per_off);
    assert_eq!(data.buffers()[1].capacity(), 13);
}

#[test]
fn test_composite_bridges_miniblock_with_constant_and_dictionary() {
    // 1. MiniBlock + Constant through StructuralPrimitiveFieldDecoder -> StructuralCompositeDecodeArrayTask.
    let mut field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("v", DataType::Utf8, false)),
        true,
    );
    field
        .accept_page(LoadedPageShard {
            decoder: Box::new(miniblock_decoder_from_values(&[b"aa", b"bbb"], 32, 0)),
            path: VecDeque::new(),
        })
        .unwrap();
    field
        .accept_page(LoadedPageShard {
            decoder: Box::new(ConstantVariableDecoder {
                value: b"cc",
                remaining: 2,
            }),
            path: VecDeque::new(),
        })
        .unwrap();
    let decoded = field.drain(4).unwrap().decode().unwrap();
    let arr = decoded
        .array
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(
        arr.iter().collect::<Vec<_>>(),
        vec![Some("aa"), Some("bbb"), Some("cc"), Some("cc")]
    );
    let data = arr.to_data();
    assert_eq!(data.buffers()[0].capacity(), 5 * 4);
    assert_eq!(data.buffers()[1].capacity(), 9);

    // 2. MiniBlock + Dictionary-encoded MiniBlock via prepare_dictionary_pages.
    let dict_values = DataBlock::VariableWidth(VariableWidthBlock {
        bits_per_offset: 32,
        data: LanceBuffer::from(b"xxxyy".to_vec()),
        offsets: LanceBuffer::reinterpret_vec(vec![0_u32, 3, 5]),
        num_values: 2,
        block_info: BlockInfo::new(),
    });
    let idx_bytes: Vec<u8> = [1_u32, 0, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
    let dict_decoder = MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
            bits_per_value: 32,
        })),
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        instructions: VecDeque::from([ChunkInstructions {
            chunk_idx: 0,
            preamble: PreambleAction::Absent,
            rows_to_skip: 0,
            rows_to_take: 3,
            take_trailer: false,
        }]),
        loaded_chunks: VecDeque::from([LoadedChunk {
            data: miniblock_chunk(&idx_bytes, true),
            items_in_chunk: 3,
            chunk_idx: 0,
        }]),
        offset_in_current_chunk: 0,
        num_rows: 3,
        num_buffers: 1,
        dictionary: Some(Arc::new(dict_values)),
        dictionary_max_value_size: Default::default(),
        has_large_chunk: true,
    };
    let mut mixed = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("v", DataType::Utf8, false)),
        true,
    );
    mixed
        .accept_page(LoadedPageShard {
            decoder: Box::new(miniblock_decoder_from_values(&[b"aa", b"bbb"], 32, 0)),
            path: VecDeque::new(),
        })
        .unwrap();
    mixed
        .accept_page(LoadedPageShard {
            decoder: Box::new(dict_decoder),
            path: VecDeque::new(),
        })
        .unwrap();
    let decoded = mixed.drain(5).unwrap().decode().unwrap();
    let arr = decoded
        .array
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(
        arr.iter().collect::<Vec<_>>(),
        vec![Some("aa"), Some("bbb"), Some("yy"), Some("xxx"), Some("yy")]
    );
    let data = arr.to_data();
    assert_eq!(data.buffers()[0].capacity(), 6 * 4);
    assert_eq!(data.buffers()[1].capacity(), 2 + 3 + 2 + 3 + 2);
}

#[test]
fn test_sharded_miniblock_retained_bytes_strictly_bounded() {
    // Utf8, LargeUtf8, Binary, LargeBinary across 2 sharded MiniBlockDecoders.
    for (dt, bits) in [
        (DataType::Utf8, 32_u8),
        (DataType::LargeUtf8, 64_u8),
        (DataType::Binary, 32_u8),
        (DataType::LargeBinary, 64_u8),
    ] {
        let rows_per_shard = 16;
        let total_rows = (rows_per_shard * 2) as u64;
        let mut field = StructuralPrimitiveFieldDecoder::new(
            &Arc::new(Field::new("v", dt.clone(), false)),
            true,
        );
        for shard in 0..2_u32 {
            let values: Vec<Vec<u8>> = (0..rows_per_shard)
                .map(|i| vec![b'a' + (shard as u8 * 2 + (i % 2) as u8); 16 + (i % 7)])
                .collect();
            let refs: Vec<&[u8]> = values.iter().map(|v| v.as_slice()).collect();
            field
                .accept_page(LoadedPageShard {
                    decoder: Box::new(miniblock_decoder_from_values(&refs, bits, 0)),
                    path: VecDeque::new(),
                })
                .unwrap();
        }
        let estimates = field.plan_decoded_bytes(total_rows).unwrap();
        let candidate = CANDIDATE_BATCH_SIZES
            .iter()
            .position(|&n| u64::from(n) >= total_rows)
            .unwrap();
        let budget = estimates[candidate];
        let decoded = field.drain(total_rows).unwrap().decode().unwrap();
        assert_eq!(decoded.array.len() as u64, total_rows);
        let retained = decoded.array.get_buffer_memory_size() as u64;
        assert!(
            retained <= budget,
            "{dt:?}: retained {retained} > budget {budget}"
        );
        // Zero-concat bridge reserves exact 1x payload + offsets buffers.
        let data = decoded.array.to_data();
        assert_eq!(data.buffers()[0].capacity(), data.buffers()[0].len());
        assert_eq!(data.buffers()[1].capacity(), data.buffers()[1].len());
    }

    // List<Utf8> leaf across 2 sharded MiniBlockDecoders (null list, empty list, values).
    let mut list_leaf_field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("item", DataType::Utf8, false)),
        true,
    );
    let def_meaning = Arc::from([
        DefinitionInterpretation::NullableAndEmptyableList,
        DefinitionInterpretation::AllValidItem,
    ]);
    for shard in 0..2_usize {
        let vals: Vec<&[u8]> = vec![b"hello", b"world", b"lance"];
        let rep = vec![1_u16, 0, 1, 1, 1];
        let def = vec![0_u16, 0, 1, 2, 0];
        let val_buf = binary_value_buffer(&vals, 32);
        let mut buf = Vec::new();
        buf.extend_from_slice(&(rep.len() as u16).to_le_bytes());
        let rep_b: Vec<u8> = rep.iter().flat_map(|v| v.to_le_bytes()).collect();
        let def_b: Vec<u8> = def.iter().flat_map(|v| v.to_le_bytes()).collect();
        buf.extend_from_slice(&(rep_b.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(def_b.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(val_buf.len() as u32).to_le_bytes());
        let pad = lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(buf.len());
        buf.resize(buf.len() + pad, 0);
        buf.extend_from_slice(&rep_b);
        let pad = lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(buf.len());
        buf.resize(buf.len() + pad, 0);
        buf.extend_from_slice(&def_b);
        let pad = lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(buf.len());
        buf.resize(buf.len() + pad, 0);
        buf.extend_from_slice(&val_buf);
        let decoder = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: Some(Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 16,
            }))),
            def_decompressor: Some(Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 16,
            }))),
            value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(32).unwrap()),
            def_meaning: Arc::clone(&def_meaning),
            instructions: VecDeque::from([ChunkInstructions {
                chunk_idx: shard,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: 4,
                take_trailer: false,
            }]),
            loaded_chunks: VecDeque::from([LoadedChunk {
                data: LanceBuffer::from(buf),
                items_in_chunk: 3,
                chunk_idx: shard,
            }]),
            offset_in_current_chunk: 0,
            num_rows: 4,
            num_buffers: 1,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: true,
        };
        list_leaf_field
            .accept_page(LoadedPageShard {
                decoder: Box::new(decoder),
                path: VecDeque::new(),
            })
            .unwrap();
    }
    let decoded = list_leaf_field.drain(8).unwrap().decode().unwrap();
    assert_eq!(decoded.array.len(), 6);
    let data = decoded.array.to_data();
    assert_eq!(data.buffers()[0].capacity(), data.buffers()[0].len());
    assert_eq!(data.buffers()[1].capacity(), data.buffers()[1].len());

    // Boolean across 2 sharded MiniBlockDecoders (512 bits/shard -> 128 bytes exact,
    // avoiding Arrow's 64-byte minimum buffer alignment padding).
    let mut bool_field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("b", DataType::Boolean, false)),
        true,
    );
    let bool_bytes = vec![0b1010_1100_u8; 64];
    for shard in 0..2_usize {
        let dec = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 1,
            })),
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            instructions: VecDeque::from([ChunkInstructions {
                chunk_idx: shard,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: 512,
                take_trailer: false,
            }]),
            loaded_chunks: VecDeque::from([LoadedChunk {
                data: miniblock_chunk(&bool_bytes, false),
                items_in_chunk: 512,
                chunk_idx: shard,
            }]),
            offset_in_current_chunk: 0,
            num_rows: 512,
            num_buffers: 1,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: false,
        };
        bool_field
            .accept_page(LoadedPageShard {
                decoder: Box::new(dec),
                path: VecDeque::new(),
            })
            .unwrap();
    }
    let estimates = bool_field.plan_decoded_bytes(1024).unwrap();
    let candidate = CANDIDATE_BATCH_SIZES
        .iter()
        .position(|&n| u64::from(n) >= 1024)
        .unwrap();
    let decoded = bool_field.drain(1024).unwrap().decode().unwrap();
    let bool_arr = decoded
        .array
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();
    assert_eq!(bool_arr.len(), 1024);
    assert!(
        decoded.array.get_buffer_memory_size() as u64 <= estimates[candidate],
        "Boolean retained {} > budget {}",
        decoded.array.get_buffer_memory_size(),
        estimates[candidate]
    );

    // Dictionary-encoded Utf8 across 2 sharded MiniBlockDecoders.
    let dict_values = DataBlock::VariableWidth(VariableWidthBlock {
        bits_per_offset: 32,
        data: LanceBuffer::from(b"alpha_tagbeta_tag_gamma_tag".to_vec()),
        offsets: LanceBuffer::reinterpret_vec(vec![0_u32, 9, 17, 27]),
        num_values: 3,
        block_info: BlockInfo::new(),
    });
    let idx_bytes: Vec<u8> = (0..16_u32).flat_map(|i| (i % 3).to_le_bytes()).collect();
    let mut dict_field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("d", DataType::Utf8, false)),
        true,
    );
    for shard in 0..2_usize {
        let dec = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 32,
            })),
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            instructions: VecDeque::from([ChunkInstructions {
                chunk_idx: shard,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: 16,
                take_trailer: false,
            }]),
            loaded_chunks: VecDeque::from([LoadedChunk {
                data: miniblock_chunk(&idx_bytes, true),
                items_in_chunk: 16,
                chunk_idx: shard,
            }]),
            offset_in_current_chunk: 0,
            num_rows: 16,
            num_buffers: 1,
            dictionary: Some(Arc::new(dict_values.clone())),
            dictionary_max_value_size: Default::default(),
            has_large_chunk: true,
        };
        dict_field
            .accept_page(LoadedPageShard {
                decoder: Box::new(dec),
                path: VecDeque::new(),
            })
            .unwrap();
    }
    let estimates = dict_field.plan_decoded_bytes(32).unwrap();
    let candidate = CANDIDATE_BATCH_SIZES
        .iter()
        .position(|&n| u64::from(n) >= 32)
        .unwrap();
    let decoded = dict_field.drain(32).unwrap().decode().unwrap();
    assert_eq!(decoded.array.len(), 32);
    let data = decoded.array.to_data();
    assert_eq!(data.buffers()[0].capacity(), data.buffers()[0].len());
    assert_eq!(data.buffers()[1].capacity(), data.buffers()[1].len());
    assert!(
        decoded.array.get_buffer_memory_size() as u64 <= estimates[candidate],
        "dict retained {} > budget {}",
        decoded.array.get_buffer_memory_size(),
        estimates[candidate]
    );

    // FSST across 2 sharded MiniBlockDecoders (fallback path still respects budget).
    let fsst_rows: Vec<String> = (0..64)
        .map(|i| format!("the_quick_brown_fox_jumps_over_the_lazy_dog_{i:04}"))
        .collect();
    let arr: ArrayRef = Arc::new(StringArray::from(fsst_rows));
    let fsst_block = DataBlock::from_array(arr);
    let fsst_enc = FsstMiniBlockEncoder::new(Some(4096));
    let (fsst_compressed, fsst_meta) = fsst_enc
        .compress(MiniBlockCompressionContext::new(0, true, true), fsst_block)
        .unwrap();
    let strategy = DefaultDecompressionStrategy::default();
    let fsst_dec: Arc<dyn MiniBlockDecompressor> = Arc::from(
        strategy
            .create_miniblock_decompressor(&fsst_meta, &strategy)
            .unwrap(),
    );
    let mut fsst_field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("fsst", DataType::Utf8, false)),
        true,
    );
    let first_chunk = &fsst_compressed.chunks[0];
    let first_chunk_values = if first_chunk.log_num_values == 0 {
        fsst_compressed.num_values
    } else {
        1_u64 << first_chunk.log_num_values
    };
    let first_buf =
        fsst_compressed.data[0].slice_with_length(0, first_chunk.buffer_sizes[0] as usize);
    let chunk_raw = miniblock_chunk(&first_buf, true);
    for _shard in 0..2_u32 {
        let dec = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::clone(&fsst_dec),
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            instructions: VecDeque::from([ChunkInstructions {
                chunk_idx: 0,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: first_chunk_values,
                take_trailer: false,
            }]),
            loaded_chunks: VecDeque::from([LoadedChunk {
                data: chunk_raw.clone(),
                items_in_chunk: first_chunk_values,
                chunk_idx: 0,
            }]),
            offset_in_current_chunk: 0,
            num_rows: first_chunk_values,
            num_buffers: fsst_compressed.data.len() as u64,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: true,
        };
        fsst_field
            .accept_page(LoadedPageShard {
                decoder: Box::new(dec),
                path: VecDeque::new(),
            })
            .unwrap();
    }
    let total = first_chunk_values * 2;
    let estimates = fsst_field.plan_decoded_bytes(total).unwrap();
    let candidate = CANDIDATE_BATCH_SIZES
        .iter()
        .position(|&n| u64::from(n) >= total)
        .unwrap();
    let decoded = fsst_field.drain(total).unwrap().decode().unwrap();
    let retained = decoded.array.get_buffer_memory_size() as u64;
    assert!(
        retained <= estimates[candidate],
        "FSST retained {retained} > estimate {}",
        estimates[candidate]
    );

    // Sparse/disjoint FSST read across 2 sharded MiniBlockDecoders.
    let mut sparse_fsst_field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("fsst_sparse", DataType::Utf8, false)),
        true,
    );
    let mut expected_sparse_fsst = Vec::new();
    for _shard in 0..2_u32 {
        let range_a = 2_u64..7_u64;
        let range_b = 18_u64..25_u64;
        for i in range_a.clone().chain(range_b.clone()) {
            expected_sparse_fsst.push(format!(
                "the_quick_brown_fox_jumps_over_the_lazy_dog_{i:04}"
            ));
        }
        let dec = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::clone(&fsst_dec),
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            instructions: VecDeque::from([
                ChunkInstructions {
                    chunk_idx: 0,
                    preamble: PreambleAction::Absent,
                    rows_to_skip: range_a.start,
                    rows_to_take: range_a.end - range_a.start,
                    take_trailer: false,
                },
                ChunkInstructions {
                    chunk_idx: 0,
                    preamble: PreambleAction::Absent,
                    rows_to_skip: range_b.start,
                    rows_to_take: range_b.end - range_b.start,
                    take_trailer: false,
                },
            ]),
            loaded_chunks: VecDeque::from([LoadedChunk {
                data: chunk_raw.clone(),
                items_in_chunk: first_chunk_values,
                chunk_idx: 0,
            }]),
            offset_in_current_chunk: 0,
            num_rows: (range_a.end - range_a.start) + (range_b.end - range_b.start),
            num_buffers: fsst_compressed.data.len() as u64,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: true,
        };
        sparse_fsst_field
            .accept_page(LoadedPageShard {
                decoder: Box::new(dec),
                path: VecDeque::new(),
            })
            .unwrap();
    }
    let sparse_total = expected_sparse_fsst.len() as u64;
    let sparse_estimates = sparse_fsst_field.plan_decoded_bytes(sparse_total).unwrap();
    let sparse_candidate = CANDIDATE_BATCH_SIZES
        .iter()
        .position(|&n| u64::from(n) >= sparse_total)
        .unwrap();
    let sparse_decoded = sparse_fsst_field
        .drain(sparse_total)
        .unwrap()
        .decode()
        .unwrap();
    let sparse_arr = sparse_decoded
        .array
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let actual_sparse_fsst: Vec<String> = (0..sparse_arr.len())
        .map(|i| sparse_arr.value(i).to_string())
        .collect();
    assert_eq!(actual_sparse_fsst, expected_sparse_fsst);
    let sparse_retained = sparse_decoded.array.get_buffer_memory_size() as u64;
    assert!(
        sparse_retained <= sparse_estimates[sparse_candidate],
        "sparse FSST retained {sparse_retained} > estimate {}",
        sparse_estimates[sparse_candidate]
    );
}

#[test]
fn test_short_bool_and_list_bool_sharded_miniblock() {
    // Short Boolean shards: 10 rows = 5 + 5 across 2 MiniBlockDecoders.
    // Arrow aligns allocations to 64 bytes, so buffer_memory_size is 64 bytes even
    // though 10 packed bits occupy 2 bytes.
    let mut short_bool_field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("b_short", DataType::Boolean, false)),
        true,
    );
    let shard0_bits = [0b0001_0101_u8]; // [true, false, true, false, true]
    let shard1_bits = [0b0000_1010_u8]; // [false, true, false, true, false]
    for (shard, bytes) in [(&shard0_bits[..], 0_usize), (&shard1_bits[..], 1_usize)]
        .into_iter()
        .map(|(b, idx)| (idx, b))
    {
        let dec = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 1,
            })),
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            instructions: VecDeque::from([ChunkInstructions {
                chunk_idx: shard,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: 5,
                take_trailer: false,
            }]),
            loaded_chunks: VecDeque::from([LoadedChunk {
                data: miniblock_chunk(bytes, false),
                items_in_chunk: 5,
                chunk_idx: shard,
            }]),
            offset_in_current_chunk: 0,
            num_rows: 5,
            num_buffers: 1,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: false,
        };
        short_bool_field
            .accept_page(LoadedPageShard {
                decoder: Box::new(dec),
                path: VecDeque::new(),
            })
            .unwrap();
    }
    let bool_estimates = short_bool_field.plan_decoded_bytes(10).unwrap();
    let bool_candidate = CANDIDATE_BATCH_SIZES
        .iter()
        .position(|&n| u64::from(n) >= 10)
        .unwrap();
    let bool_decoded = short_bool_field.drain(10).unwrap().decode().unwrap();
    let bool_arr = bool_decoded
        .array
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();
    let expected_bool = BooleanArray::from(vec![
        true, false, true, false, true, false, true, false, true, false,
    ]);
    assert_eq!(bool_arr, &expected_bool);
    assert_eq!(
        bool_decoded
            .array
            .to_data()
            .get_slice_memory_size()
            .unwrap() as u64,
        bool_estimates[bool_candidate]
    );
    // Two-shard concat retains the same Arrow 64-byte minimum buffer capacity
    // as a single unsharded 10-row MiniBlockDecoder (zero sharding bloat).
    let mut unsharded_bool_field = StructuralPrimitiveFieldDecoder::new(
        &Arc::new(Field::new("b_short", DataType::Boolean, false)),
        true,
    );
    let single_dec = MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
            bits_per_value: 1,
        })),
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        instructions: VecDeque::from([ChunkInstructions {
            chunk_idx: 0,
            preamble: PreambleAction::Absent,
            rows_to_skip: 0,
            rows_to_take: 10,
            take_trailer: false,
        }]),
        loaded_chunks: VecDeque::from([LoadedChunk {
            data: miniblock_chunk(&[0b0101_0101_u8, 0b0000_0001_u8], false),
            items_in_chunk: 10,
            chunk_idx: 0,
        }]),
        offset_in_current_chunk: 0,
        num_rows: 10,
        num_buffers: 1,
        dictionary: None,
        dictionary_max_value_size: Default::default(),
        has_large_chunk: false,
    };
    unsharded_bool_field
        .accept_page(LoadedPageShard {
            decoder: Box::new(single_dec),
            path: VecDeque::new(),
        })
        .unwrap();
    let unsharded_decoded = unsharded_bool_field.drain(10).unwrap().decode().unwrap();
    let unsharded_bool_arr = unsharded_decoded
        .array
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();
    assert_eq!(unsharded_bool_arr, &expected_bool);
    assert_eq!(
        bool_decoded.array.get_buffer_memory_size(),
        unsharded_decoded.array.get_buffer_memory_size(),
        "sharded {} vs unsharded {} (expected_bool {})",
        bool_decoded.array.get_buffer_memory_size(),
        unsharded_decoded.array.get_buffer_memory_size(),
        expected_bool.get_buffer_memory_size(),
    );

    // Short List<Boolean> across 2 sharded MiniBlockDecoders.
    let item_field = Arc::new(Field::new("item", DataType::Boolean, false));
    let mut bool_leaf = StructuralPrimitiveFieldDecoder::new(&item_field, true);
    let def_meaning = Arc::from([
        DefinitionInterpretation::AllValidItem,
        DefinitionInterpretation::NullableAndEmptyableList,
    ]);
    for shard in 0..2_usize {
        // 4 list rows: [true, false], null, [], [true]
        let rep = vec![1_u16, 0, 1, 1, 1];
        let def = vec![0_u16, 0, 1, 2, 0];
        let val_buf = [0b0000_0101_u8]; // 3 packed items: [true, false, true]
        let mut buf = Vec::new();
        buf.extend_from_slice(&(rep.len() as u16).to_le_bytes());
        let rep_b: Vec<u8> = rep.iter().flat_map(|v| v.to_le_bytes()).collect();
        let def_b: Vec<u8> = def.iter().flat_map(|v| v.to_le_bytes()).collect();
        buf.extend_from_slice(&(rep_b.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(def_b.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(val_buf.len() as u32).to_le_bytes());
        let pad = lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(buf.len());
        buf.resize(buf.len() + pad, 0);
        buf.extend_from_slice(&rep_b);
        let pad = lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(buf.len());
        buf.resize(buf.len() + pad, 0);
        buf.extend_from_slice(&def_b);
        let pad = lance_core::utils::bit::pad_bytes::<{ super::MINIBLOCK_ALIGNMENT }>(buf.len());
        buf.resize(buf.len() + pad, 0);
        buf.extend_from_slice(&val_buf);
        let dec = MiniBlockDecoder {
            structural_projection: None,
            rep_decompressor: Some(Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 16,
            }))),
            def_decompressor: Some(Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 16,
            }))),
            value_decompressor: Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 1,
            })),
            def_meaning: Arc::clone(&def_meaning),
            instructions: VecDeque::from([ChunkInstructions {
                chunk_idx: shard,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: 4,
                take_trailer: false,
            }]),
            loaded_chunks: VecDeque::from([LoadedChunk {
                data: LanceBuffer::from(buf),
                items_in_chunk: 3,
                chunk_idx: shard,
            }]),
            offset_in_current_chunk: 0,
            num_rows: 4,
            num_buffers: 1,
            dictionary: None,
            dictionary_max_value_size: Default::default(),
            has_large_chunk: true,
        };
        bool_leaf
            .accept_page(LoadedPageShard {
                decoder: Box::new(dec),
                path: VecDeque::new(),
            })
            .unwrap();
    }
    let mut list_decoder =
        StructuralListDecoder::new(Box::new(bool_leaf), DataType::List(item_field));
    let planned = list_decoder.decoded_repeated_bytes(8).unwrap();
    let decoded = list_decoder.drain(8).unwrap().decode().unwrap();
    let list_arr = decoded.array.as_any().downcast_ref::<ListArray>().unwrap();
    assert_eq!(list_arr.len(), 8);
    let actual_lists: Vec<Option<Vec<bool>>> = (0..list_arr.len())
        .map(|i| {
            if list_arr.is_null(i) {
                None
            } else {
                let vals = list_arr.value(i);
                let b = vals.as_any().downcast_ref::<BooleanArray>().unwrap();
                Some((0..b.len()).map(|j| b.value(j)).collect())
            }
        })
        .collect();
    assert_eq!(
        actual_lists,
        vec![
            Some(vec![true, false]),
            None,
            Some(vec![]),
            Some(vec![true]),
            Some(vec![true, false]),
            None,
            Some(vec![]),
            Some(vec![true]),
        ]
    );
    assert!(
        decoded.array.get_buffer_memory_size() as u64 <= planned.bytes,
        "List<Boolean> retained {} > planned {}",
        decoded.array.get_buffer_memory_size(),
        planned.bytes
    );
}
