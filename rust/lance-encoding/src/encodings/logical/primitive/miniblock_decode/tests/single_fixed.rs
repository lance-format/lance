// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[cfg(feature = "bitpacking")]
use crate::encodings::physical::alp::{AlpMiniBlockDecompressor, AlpMiniBlockEncoder};
use crate::encodings::physical::byte_stream_split::{
    ByteStreamSplitDecompressor, ByteStreamSplitEncoder,
};
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::integer_bitpacking::{
    IntegerMiniBlockCompressor, IntegerMiniBlockDecompressor,
};
#[cfg(feature = "bitpacking")]
use crate::statistics::ComputeStat;

#[derive(Debug)]
struct SpySingleFixedDecompressor {
    inner: Arc<dyn MiniBlockDecompressor>,
    disable_capability: bool,
    override_value_bytes: Option<usize>,
    none_after_single_calls: Option<usize>,
    single_calls: Arc<AtomicUsize>,
    range_calls: Arc<AtomicUsize>,
}

impl SpySingleFixedDecompressor {
    fn new(
        inner: Arc<dyn MiniBlockDecompressor>,
        single_calls: Arc<AtomicUsize>,
        range_calls: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            inner,
            disable_capability: false,
            override_value_bytes: None,
            none_after_single_calls: None,
            single_calls,
            range_calls,
        }
    }
}

impl MiniBlockDecompressor for SpySingleFixedDecompressor {
    fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> lance_core::Result<DataBlock> {
        self.inner.decompress(data, num_values)
    }

    fn decompress_range(
        &self,
        data: Vec<LanceBuffer>,
        num_values: u64,
        range: std::ops::Range<u64>,
    ) -> lance_core::Result<DataBlock> {
        self.range_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.decompress_range(data, num_values, range)
    }

    fn decompress_single_fixed(
        &self,
        buffers: &[&[u8]],
        num_values: u64,
        row_idx: u64,
        out: &mut [u8],
    ) -> Option<lance_core::Result<()>> {
        let call_idx = self.single_calls.fetch_add(1, Ordering::Relaxed);
        if self
            .none_after_single_calls
            .is_some_and(|limit| call_idx >= limit)
        {
            return None;
        }
        self.inner
            .decompress_single_fixed(buffers, num_values, row_idx, out)
    }

    fn single_fixed_value_bytes(&self) -> Option<usize> {
        if self.disable_capability {
            return None;
        }
        self.override_value_bytes
            .or_else(|| self.inner.single_fixed_value_bytes())
    }

    fn single_fixed_is_random_access(&self, buffers: &[&[u8]]) -> bool {
        self.inner.single_fixed_is_random_access(buffers)
    }

    fn num_buffers(&self) -> usize {
        self.inner.num_buffers()
    }

    fn allocates_output(&self) -> bool {
        self.inner.allocates_output()
    }

    fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
        self.inner.decoded_size_bytes(num_values)
    }
}

#[derive(Debug)]
struct SpyDefDecompressor {
    inner: Arc<dyn BlockDecompressor>,
    force_single_none: bool,
    single_calls: Arc<AtomicUsize>,
    full_calls: Arc<AtomicUsize>,
}

impl BlockDecompressor for SpyDefDecompressor {
    fn decompress(
        &self,
        data: Option<LanceBuffer>,
        num_values: u64,
    ) -> lance_core::Result<DataBlock> {
        self.full_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.decompress(data, num_values)
    }

    fn decompress_single_u16(
        &self,
        data: &[u8],
        num_values: u64,
        index: usize,
    ) -> Option<lance_core::Result<u16>> {
        self.single_calls.fetch_add(1, Ordering::Relaxed);
        if self.force_single_none {
            return None;
        }
        self.inner.decompress_single_u16(data, num_values, index)
    }

    fn infer_num_values(&self, data: &LanceBuffer) -> lance_core::Result<Option<u64>> {
        self.inner.infer_num_values(data)
    }

    fn infer_u16_wrapped_count(
        &self,
        data: &LanceBuffer,
        declared_num_levels: u16,
    ) -> lance_core::Result<Option<u64>> {
        self.inner
            .infer_u16_wrapped_count(data, declared_num_levels)
    }
}

fn pack_miniblock_chunk(
    chunk_idx: usize,
    items_in_chunk: u64,
    def_buf: Option<&[u8]>,
    value_bufs: &[&[u8]],
    has_large_chunk: bool,
) -> LoadedChunk {
    let mut chunk = Vec::new();
    let num_levels = if def_buf.is_some() {
        items_in_chunk as u16
    } else {
        0u16
    };
    chunk.extend_from_slice(&num_levels.to_le_bytes());
    if let Some(def) = def_buf {
        chunk.extend_from_slice(&(def.len() as u16).to_le_bytes());
    }
    for buf in value_bufs {
        if has_large_chunk {
            chunk.extend_from_slice(&(buf.len() as u32).to_le_bytes());
        } else {
            chunk.extend_from_slice(&(buf.len() as u16).to_le_bytes());
        }
    }
    chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
    if let Some(def) = def_buf {
        chunk.extend_from_slice(def);
        chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
    }
    for buf in value_bufs {
        chunk.extend_from_slice(buf);
        chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
    }
    LoadedChunk {
        data: LanceBuffer::from(chunk),
        items_in_chunk,
        chunk_idx,
    }
}

fn drain_inst(chunk_idx: usize, start: u64, len: u64) -> ChunkDrainInstructions {
    ChunkDrainInstructions {
        chunk_instructions: ChunkInstructions {
            chunk_idx,
            rows_to_skip: start,
            rows_to_take: len,
            preamble: PreambleAction::Absent,
            take_trailer: false,
        },
        rows_to_skip: 0,
        rows_to_take: len,
        preamble_action: PreambleAction::Absent,
    }
}

fn unravel_all_validity_layers(
    repdef: &mut crate::repdef::RepDefUnraveler,
    num_rows: usize,
    num_layers: usize,
) -> Vec<Vec<bool>> {
    (0..num_layers)
        .map(|_| {
            let mut builder = arrow_buffer::BooleanBufferBuilder::new(num_rows);
            repdef.unravel_validity(&mut builder).unwrap();
            builder.finish().iter().collect()
        })
        .collect()
}

#[test]
fn test_decode_single_fixed_dispatches_and_matches_legacy_path_and_partial_fallback() {
    // 5 chunks of 64 f64 values each, encoded with ByteStreamSplit + RLE def levels.
    // Chunk 0: all valid (def == 0), 1 scattered row -> single_fixed + single_u16 (defbuf stays None until chunk 1).
    // Chunk 1: has nulls (def == 1 at even rows), 3 scattered rows -> single_fixed + single_u16 (lazy defbuf init!).
    // Chunk 2: contiguous range of 12 rows -> range fallback + full def decode.
    // Chunk 3: 10 scattered rows (> MAX_SINGLE_FIXED_ROWS_PER_CHUNK) -> range fallback + full def decode.
    // Chunk 4: empty selection (rows_to_take == 0) + 1 single row (test mixed empty + non-empty).
    let items_per_chunk = 64u64;
    let bss_encoder = ByteStreamSplitEncoder::new(64);
    let bss_decompressor: Arc<dyn MiniBlockDecompressor> =
        Arc::new(ByteStreamSplitDecompressor::new(64));
    let rle_def_decompressor: Arc<dyn BlockDecompressor> = Arc::new(RleDecompressor::new(16));

    let mut raw_values_per_chunk = Vec::new();
    let mut raw_defs_per_chunk = Vec::new();

    for c in 0..5usize {
        let vals: Vec<f64> = (0..items_per_chunk)
            .map(|i| (c as f64) * 1000.0 + (i as f64) * 1.25)
            .collect();
        let defs: Vec<u16> = (0..items_per_chunk as usize)
            .map(|i| if c == 1 && i % 2 == 0 { 1 } else { 0 })
            .collect();
        raw_values_per_chunk.push(vals);
        raw_defs_per_chunk.push(defs);
    }

    for has_large_chunk in [false, true] {
        let mut task_chunks = Vec::new();
        for c in 0..5usize {
            let raw_bytes: Vec<u8> = raw_values_per_chunk[c]
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect();
            let block = DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::from(raw_bytes),
                bits_per_value: 64,
                num_values: items_per_chunk,
                block_info: BlockInfo::new(),
            });
            let (compressed, _) = bss_encoder
                .compress(MiniBlockCompressionContext::new(0, true, true), block)
                .unwrap();
            let buf = compressed.data.into_iter().next().unwrap();
            let def_frame = encoded_u16_frame(&raw_defs_per_chunk[c], RunLengthWidth::U8);
            task_chunks.push(pack_miniblock_chunk(
                c,
                items_per_chunk,
                Some(def_frame.as_ref()),
                &[buf.as_ref()],
                has_large_chunk,
            ));
        }

        let make_instructions = || {
            let mut instructions = vec![
                drain_inst(0, 7, 1), // chunk 0: single (valid)
                drain_inst(1, 2, 1), // chunk 1: 3 scattered (null, valid, null)
                drain_inst(1, 15, 1),
                drain_inst(1, 60, 1),
                drain_inst(2, 10, 12), // chunk 2: contiguous 12-row range
            ];
            for r in (0..10u64).map(|k| k * 6) {
                instructions.push(drain_inst(3, r, 1)); // chunk 3: 10 scattered (> 8)
            }
            instructions.push(drain_inst(4, 20, 0)); // chunk 4: empty + single
            instructions.push(drain_inst(4, 33, 1));
            instructions
        };
        let instructions = make_instructions();

        let mut expected_vals = Vec::new();
        let mut expected_defs = Vec::new();
        for inst in &instructions {
            let c = inst.chunk_instructions.chunk_idx;
            let s = inst.chunk_instructions.rows_to_skip as usize;
            let e = s + inst.rows_to_take as usize;
            expected_vals.extend_from_slice(&raw_values_per_chunk[c][s..e]);
            expected_defs.extend_from_slice(&raw_defs_per_chunk[c][s..e]);
        }
        let expected_valid: Vec<bool> = expected_defs.iter().map(|&d| d == 0).collect();

        // 1. New single-fixed dispatch path.
        let val_single = Arc::new(AtomicUsize::new(0));
        let val_range = Arc::new(AtomicUsize::new(0));
        let def_single = Arc::new(AtomicUsize::new(0));
        let def_full = Arc::new(AtomicUsize::new(0));
        let task = Box::new(DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: Some(Arc::new(SpyDefDecompressor {
                inner: rle_def_decompressor.clone(),
                force_single_none: false,
                single_calls: def_single.clone(),
                full_calls: def_full.clone(),
            })),
            value_decompressor: Arc::new(SpySingleFixedDecompressor::new(
                bss_decompressor.clone(),
                val_single.clone(),
                val_range.clone(),
            )),
            dictionary_data: None,
            def_meaning: Arc::from([DefinitionInterpretation::NullableItem]),
            num_buffers: 1,
            max_visible_level: 1,
            chunks: task_chunks.clone(),
            instructions,
            has_large_chunk,
            variable_plan: Default::default(),
        });
        let mut decoded = task.decode().unwrap();
        let DataBlock::FixedWidth(fw) = decoded.data else {
            panic!("expected FixedWidthDataBlock");
        };
        assert_eq!(fw.bits_per_value, 64);
        assert_eq!(fw.num_values, expected_vals.len() as u64);
        assert_eq!(fw.data.as_ptr() as usize % 8, 0);
        let actual_vals: Vec<f64> = fw
            .data
            .as_ref()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect();
        assert_eq!(actual_vals, expected_vals);
        let actual_valid =
            unravel_all_validity_layers(&mut decoded.repdef, expected_valid.len(), 1);
        assert_eq!(actual_valid[0], expected_valid);
        // Chunks 0 (1) + 1 (3) + 4 (1) = 5 single calls; chunks 2 + 3 = 2 range/full calls.
        assert_eq!(val_single.load(Ordering::Relaxed), 5);
        assert_eq!(val_range.load(Ordering::Relaxed), 2);
        assert_eq!(def_single.load(Ordering::Relaxed), 5);
        assert_eq!(def_full.load(Ordering::Relaxed), 2);

        // 2. Direct comparison against the legacy `DecodeMiniBlockTask::decode` path
        //    (single_fixed_value_bytes() -> None).
        let legacy_val_single = Arc::new(AtomicUsize::new(0));
        let legacy_val_range = Arc::new(AtomicUsize::new(0));
        let mut legacy_spy = SpySingleFixedDecompressor::new(
            bss_decompressor.clone(),
            legacy_val_single.clone(),
            legacy_val_range.clone(),
        );
        legacy_spy.disable_capability = true;
        let legacy_task = Box::new(DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: Some(rle_def_decompressor.clone()),
            value_decompressor: Arc::new(legacy_spy),
            dictionary_data: None,
            def_meaning: Arc::from([DefinitionInterpretation::NullableItem]),
            num_buffers: 1,
            max_visible_level: 1,
            chunks: task_chunks.clone(),
            instructions: make_instructions(),
            has_large_chunk,
            variable_plan: Default::default(),
        });
        let mut legacy_decoded = legacy_task.decode().unwrap();
        let DataBlock::FixedWidth(legacy_fw) = legacy_decoded.data else {
            panic!("expected FixedWidthDataBlock on legacy path");
        };
        assert_eq!(fw.data.as_ref(), legacy_fw.data.as_ref());
        assert_eq!(
            unravel_all_validity_layers(&mut legacy_decoded.repdef, expected_valid.len(), 1),
            actual_valid
        );
        assert_eq!(legacy_val_single.load(Ordering::Relaxed), 0);
        assert_eq!(legacy_val_range.load(Ordering::Relaxed), 5);

        // 3. Mid-chunk partial fallback: allow chunk 0 (1 call) + chunk 1 row 0 (1 call)
        //    to write bytes into `output`, then return `None` on chunk 1 row 1 so the
        //    already-written partial chunk prefix is truncated and overwritten by range fallback.
        let fb_val_single = Arc::new(AtomicUsize::new(0));
        let fb_val_range = Arc::new(AtomicUsize::new(0));
        let fb_def_single = Arc::new(AtomicUsize::new(0));
        let fb_def_full = Arc::new(AtomicUsize::new(0));
        let mut partial_spy = SpySingleFixedDecompressor::new(
            bss_decompressor.clone(),
            fb_val_single.clone(),
            fb_val_range.clone(),
        );
        partial_spy.none_after_single_calls = Some(2);
        let fb_task = Box::new(DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: Some(Arc::new(SpyDefDecompressor {
                inner: rle_def_decompressor.clone(),
                force_single_none: true,
                single_calls: fb_def_single.clone(),
                full_calls: fb_def_full.clone(),
            })),
            value_decompressor: Arc::new(partial_spy),
            dictionary_data: None,
            def_meaning: Arc::from([DefinitionInterpretation::NullableItem]),
            num_buffers: 1,
            max_visible_level: 1,
            chunks: task_chunks,
            instructions: make_instructions(),
            has_large_chunk,
            variable_plan: Default::default(),
        });
        let mut fb_decoded = fb_task.decode().unwrap();
        let DataBlock::FixedWidth(fb_fw) = fb_decoded.data else {
            panic!("expected FixedWidthDataBlock on partial fallback");
        };
        assert_eq!(fb_fw.data.as_ref(), legacy_fw.data.as_ref());
        assert_eq!(
            unravel_all_validity_layers(&mut fb_decoded.repdef, expected_valid.len(), 1),
            actual_valid
        );
        // Chunk 0: 1 ok; Chunk 1: row 0 ok + row 1 None -> fallback; Chunk 4: 1 None -> fallback.
        assert_eq!(fb_val_single.load(Ordering::Relaxed), 4);
        assert_eq!(fb_val_range.load(Ordering::Relaxed), 4);
        assert_eq!(fb_def_single.load(Ordering::Relaxed), 3);
        assert_eq!(fb_def_full.load(Ordering::Relaxed), 5);
    }

    // Verify 16-byte (Decimal128) ValueDecompressor preserves >=16-byte alignment on single take.
    let val_dec: Arc<dyn MiniBlockDecompressor> =
        Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
            bits_per_value: 128,
        }));
    let raw_i128: Vec<i128> = (0..16i128).map(|i| i * 1_000_000_000_000 + 7).collect();
    let raw_bytes: Vec<u8> = raw_i128.iter().flat_map(|v| v.to_le_bytes()).collect();
    let chunk = pack_miniblock_chunk(0, 16, None, &[&raw_bytes], false);
    let task = Box::new(DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: val_dec,
        dictionary_data: None,
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        num_buffers: 1,
        max_visible_level: 0,
        chunks: vec![chunk],
        instructions: vec![drain_inst(0, 11, 1)],
        has_large_chunk: false,
        variable_plan: Default::default(),
    });
    let decoded = task.decode().unwrap();
    let DataBlock::FixedWidth(fw) = decoded.data else {
        panic!("expected FixedWidthDataBlock for i128");
    };
    assert_eq!(fw.bits_per_value, 128);
    assert_eq!(fw.data.as_ptr() as usize % 16, 0);
    assert_eq!(
        i128::from_le_bytes(fw.data.as_ref().try_into().unwrap()),
        raw_i128[11]
    );
}

#[test]
fn test_decode_single_fixed_alp_wrapped_levels_dictionary_and_corrupt_guards() {
    // 1. Multi-buffer (num_buffers == 4) ALP-FOR and ALP-RD match the legacy decode path
    //    and exercise 4-buffer alignment slicing in `split_miniblock_chunk_slices`.
    #[cfg(feature = "bitpacking")]
    {
        let alp_encoder = AlpMiniBlockEncoder::new(64);
        let alp_decompressor: Arc<dyn MiniBlockDecompressor> = Arc::new(
            AlpMiniBlockDecompressor::from_description(&metadata::Alp { bits_per_value: 64 })
                .unwrap(),
        );
        let datasets: [(&str, Vec<f64>, u8, u8); 2] = [
            // Non-monotonic decimal series -> ALP-FOR (neither MODE_DELTA=0x01 nor MODE_RD=0x04)
            (
                "alp_for",
                (0..1024usize)
                    .map(|i| ((i * 73) % 10_000) as f64 / 100.0)
                    .collect(),
                0x05,
                0x00,
            ),
            // High-entropy finite floats -> ALP-RD (MODE_RD=0x04)
            (
                "alp_rd",
                (0..1024u64)
                    .map(|i| {
                        let bits = 0x4000_0000_0000_0000_u64
                            | ((i.wrapping_mul(0x9E37_79B9_7F4A_7C15)) & 0x000F_FFFF_FFFF_FFFF);
                        f64::from_bits(bits)
                    })
                    .collect(),
                0xFF,
                0x04,
            ),
        ];
        for (label, vals, mode_mask, expected_mode) in datasets {
            let raw: Vec<u8> = vals
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect();
            let block = DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::from(raw),
                bits_per_value: 64,
                num_values: vals.len() as u64,
                block_info: BlockInfo::new(),
            });
            let (compressed, _) = MiniBlockCompressor::compress(
                &alp_encoder,
                MiniBlockCompressionContext::new(0, true, true),
                block,
            )
            .unwrap();
            assert_eq!(compressed.data.len(), 4);
            assert_eq!(
                compressed.data[1][0] & mode_mask,
                expected_mode,
                "unexpected ALP mode for {label}: {:#04x}",
                compressed.data[1][0]
            );
            let chunk = pack_miniblock_chunk(
                0,
                vals.len() as u64,
                None,
                &[
                    compressed.data[0].as_ref(),
                    compressed.data[1].as_ref(),
                    compressed.data[2].as_ref(),
                    compressed.data[3].as_ref(),
                ],
                false,
            );
            let make_inst = || {
                vec![
                    drain_inst(0, 0, 1),
                    drain_inst(0, 127, 1),
                    drain_inst(0, 513, 1),
                    drain_inst(0, 1023, 1),
                ]
            };

            let single_calls = Arc::new(AtomicUsize::new(0));
            let range_calls = Arc::new(AtomicUsize::new(0));
            let fast_task = Box::new(DecodeMiniBlockTask {
                structural_projection: None,
                rep_decompressor: None,
                def_decompressor: None,
                value_decompressor: Arc::new(SpySingleFixedDecompressor::new(
                    alp_decompressor.clone(),
                    single_calls.clone(),
                    range_calls.clone(),
                )),
                dictionary_data: None,
                def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
                num_buffers: 4,
                max_visible_level: 0,
                chunks: vec![chunk.clone()],
                instructions: make_inst(),
                has_large_chunk: false,
                variable_plan: Default::default(),
            });
            let fast_decoded = fast_task.decode().unwrap();
            let DataBlock::FixedWidth(fast_fw) = fast_decoded.data else {
                panic!("expected FixedWidthDataBlock for ALP");
            };
            assert_eq!(single_calls.load(Ordering::Relaxed), 4);
            assert_eq!(range_calls.load(Ordering::Relaxed), 0);

            let legacy_single = Arc::new(AtomicUsize::new(0));
            let legacy_range = Arc::new(AtomicUsize::new(0));
            let mut legacy_spy = SpySingleFixedDecompressor::new(
                alp_decompressor.clone(),
                legacy_single.clone(),
                legacy_range.clone(),
            );
            legacy_spy.disable_capability = true;
            let legacy_task = Box::new(DecodeMiniBlockTask {
                structural_projection: None,
                rep_decompressor: None,
                def_decompressor: None,
                value_decompressor: Arc::new(legacy_spy),
                dictionary_data: None,
                def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
                num_buffers: 4,
                max_visible_level: 0,
                chunks: vec![chunk],
                instructions: make_inst(),
                has_large_chunk: false,
                variable_plan: Default::default(),
            });
            let legacy_decoded = legacy_task.decode().unwrap();
            let DataBlock::FixedWidth(legacy_fw) = legacy_decoded.data else {
                panic!("expected FixedWidthDataBlock for legacy ALP");
            };
            assert_eq!(fast_fw.data.as_ref(), legacy_fw.data.as_ref());
            assert_eq!(legacy_single.load(Ordering::Relaxed), 0);
            assert_eq!(legacy_range.load(Ordering::Relaxed), 1);
        }
    }

    // 2. Wrapped u16 header `num_levels == 0` for 65,536 rows, 2-level nullable def_meaning,
    //    and >64 KiB value payload (`has_large_chunk = true`) matches legacy path identically.
    {
        let count = 65_536u64;
        let vals: Vec<u32> = (0..count as u32)
            .map(|i| i.wrapping_mul(37) ^ 0x55AA)
            .collect();
        let raw_vals: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(raw_vals.len() > u16::MAX as usize);
        let mut defs = vec![0u16; count as usize];
        defs[123] = 1; // inner nullable item null
        defs[65_530] = 2; // outer nullable struct null
        let def_frame = encoded_u16_frame(&defs, RunLengthWidth::U8);
        let chunk = pack_miniblock_chunk(0, count, Some(def_frame.as_ref()), &[&raw_vals], true);
        // Verify header num_levels truly wrapped to 0.
        assert_eq!(u16::from_le_bytes([chunk.data[0], chunk.data[1]]), 0);

        let val_dec: Arc<dyn MiniBlockDecompressor> =
            Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 32,
            }));
        let def_dec: Arc<dyn BlockDecompressor> = Arc::new(RleDecompressor::new(16));
        let def_meaning: Arc<[DefinitionInterpretation]> = Arc::from([
            DefinitionInterpretation::NullableItem,
            DefinitionInterpretation::NullableItem,
        ]);
        let make_inst = || {
            vec![
                drain_inst(0, 5, 1),
                drain_inst(0, 123, 1),
                drain_inst(0, 65_530, 1),
                drain_inst(0, 65_535, 1),
            ]
        };

        let single_calls = Arc::new(AtomicUsize::new(0));
        let range_calls = Arc::new(AtomicUsize::new(0));
        let def_single = Arc::new(AtomicUsize::new(0));
        let def_full = Arc::new(AtomicUsize::new(0));
        let mut fast = Box::new(DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: Some(Arc::new(SpyDefDecompressor {
                inner: def_dec.clone(),
                force_single_none: false,
                single_calls: def_single.clone(),
                full_calls: def_full.clone(),
            })),
            value_decompressor: Arc::new(SpySingleFixedDecompressor::new(
                val_dec.clone(),
                single_calls.clone(),
                range_calls.clone(),
            )),
            dictionary_data: None,
            def_meaning: def_meaning.clone(),
            num_buffers: 1,
            max_visible_level: 2,
            chunks: vec![chunk.clone()],
            instructions: make_inst(),
            has_large_chunk: true,
            variable_plan: Default::default(),
        })
        .decode()
        .unwrap();

        let mut legacy_spy = SpySingleFixedDecompressor::new(
            val_dec,
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        );
        legacy_spy.disable_capability = true;
        let mut legacy = Box::new(DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: Some(def_dec),
            value_decompressor: Arc::new(legacy_spy),
            dictionary_data: None,
            def_meaning,
            num_buffers: 1,
            max_visible_level: 2,
            chunks: vec![chunk],
            instructions: make_inst(),
            has_large_chunk: true,
            variable_plan: Default::default(),
        })
        .decode()
        .unwrap();

        let (DataBlock::FixedWidth(fast_fw), DataBlock::FixedWidth(legacy_fw)) =
            (fast.data, legacy.data)
        else {
            panic!("expected FixedWidthDataBlock for wrapped-levels test");
        };
        assert_eq!(fast_fw.data.as_ref(), legacy_fw.data.as_ref());
        assert_eq!(
            unravel_all_validity_layers(&mut fast.repdef, 4, 2),
            unravel_all_validity_layers(&mut legacy.repdef, 4, 2)
        );
        assert_eq!(single_calls.load(Ordering::Relaxed), 4);
        assert_eq!(range_calls.load(Ordering::Relaxed), 0);
        assert_eq!(def_single.load(Ordering::Relaxed), 4);
        assert_eq!(def_full.load(Ordering::Relaxed), 0);
    }

    // 3. Dictionary-encoded IntegerMiniBlockDecompressor skips decode_integer_bitpacking
    //    (because dictionary_data.is_some()) and hits decode_single_fixed_values.
    #[cfg(feature = "bitpacking")]
    {
        let indices: Vec<u32> = (0..64u32).map(|i| i % 5).collect();
        let raw_idx: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut block = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::from(raw_idx),
            bits_per_value: 32,
            num_values: 64,
            block_info: BlockInfo::new(),
        });
        block.compute_stat();
        let (compressed, _) = IntegerMiniBlockCompressor::new(Box::new(ValueEncoder::default()))
            .compress(MiniBlockCompressionContext::new(0, true, true), block)
            .unwrap();
        let buf = compressed.data.into_iter().next().unwrap();
        let chunk = pack_miniblock_chunk(0, 64, None, &[buf.as_ref()], false);

        let dict_block = Arc::new(DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::from(
                [10i64, 20, 30, 40, 50]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
            bits_per_value: 64,
            num_values: 5,
            block_info: BlockInfo::new(),
        }));
        let single_calls = Arc::new(AtomicUsize::new(0));
        let range_calls = Arc::new(AtomicUsize::new(0));
        let task = Box::new(DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(SpySingleFixedDecompressor::new(
                Arc::new(IntegerMiniBlockDecompressor::new(32).unwrap()),
                single_calls.clone(),
                range_calls.clone(),
            )),
            dictionary_data: Some(dict_block),
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            num_buffers: 1,
            max_visible_level: 0,
            chunks: vec![chunk],
            instructions: vec![drain_inst(0, 3, 1), drain_inst(0, 59, 1)],
            has_large_chunk: false,
            variable_plan: Default::default(),
        });
        let decoded = task.decode().unwrap();
        let DataBlock::Dictionary(dict) = decoded.data else {
            panic!("expected DictionaryDataBlock");
        };
        let actual: Vec<u32> = dict
            .indices
            .data
            .as_ref()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        assert_eq!(actual, vec![indices[3], indices[59]]);
        assert_eq!(single_calls.load(Ordering::Relaxed), 2);
        assert_eq!(range_calls.load(Ordering::Relaxed), 0);
    }

    // 4. Corrupt Flat width near u64::MAX must return Err cleanly without layout/alloc panic.
    let huge_flat: Arc<dyn MiniBlockDecompressor> =
        Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
            bits_per_value: u64::MAX - 7,
        }));
    let empty_chunk = LoadedChunk {
        data: LanceBuffer::from(vec![0u8; 8]),
        items_in_chunk: 8,
        chunk_idx: 0,
    };
    let huge_flat_task = Box::new(DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: huge_flat,
        dictionary_data: None,
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        num_buffers: 1,
        max_visible_level: 0,
        chunks: vec![empty_chunk.clone()],
        instructions: vec![
            drain_inst(0, 0, 1),
            drain_inst(0, 2, 1),
            drain_inst(0, 4, 1),
            drain_inst(0, 6, 1),
        ],
        has_large_chunk: false,
        variable_plan: Default::default(),
    });
    assert!(huge_flat_task.decode().is_err());

    // 5. Output byte size <= isize::MAX that overflows Arrow allocator alignment must fail
    //    cleanly in `decode_single_fixed_values` instead of panicking in `MutableBuffer`.
    let val_dec: Arc<dyn MiniBlockDecompressor> =
        Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
            bits_per_value: 64,
        }));
    let mut layout_spy = SpySingleFixedDecompressor::new(
        val_dec.clone(),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    );
    layout_spy.override_value_bytes = Some((isize::MAX as usize) / 8);
    let layout_task = Box::new(DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: Arc::new(layout_spy),
        dictionary_data: None,
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        num_buffers: 1,
        max_visible_level: 0,
        chunks: vec![empty_chunk],
        instructions: (0..8u64).map(|row| drain_inst(0, row, 1)).collect(),
        has_large_chunk: false,
        variable_plan: Default::default(),
    });
    let layout_err = layout_task.decode().unwrap_err();
    assert!(
        layout_err.to_string().contains("allocator layout limit"),
        "unexpected error: {layout_err}"
    );

    // 6. Corrupt selection exceeding chunk items must hit `decode_single_fixed_values`
    //    and return Err before allocating output.
    let raw_bytes: Vec<u8> = (0..8u64).flat_map(|v| v.to_le_bytes()).collect();
    let chunk = pack_miniblock_chunk(0, 8, None, &[&raw_bytes], false);
    let oob_task = Box::new(DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: val_dec.clone(),
        dictionary_data: None,
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        num_buffers: 1,
        max_visible_level: 0,
        chunks: vec![chunk],
        instructions: vec![drain_inst(0, 0, 1), drain_inst(0, 8, 1)],
        has_large_chunk: false,
        variable_plan: Default::default(),
    });
    let oob_err = oob_task.decode().unwrap_err();
    assert!(
        oob_err.to_string().contains("is greater than chunk items"),
        "unexpected error: {oob_err}"
    );

    // 7. Truncated chunk header must fail cleanly in split_miniblock_chunk_slices.
    let truncated_chunk = LoadedChunk {
        data: LanceBuffer::from(vec![0u8; 2]),
        items_in_chunk: 8,
        chunk_idx: 0,
    };
    let trunc_task = Box::new(DecodeMiniBlockTask {
        structural_projection: None,
        rep_decompressor: None,
        def_decompressor: None,
        value_decompressor: val_dec,
        dictionary_data: None,
        def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
        num_buffers: 1,
        max_visible_level: 0,
        chunks: vec![truncated_chunk],
        instructions: vec![drain_inst(0, 0, 1)],
        has_large_chunk: false,
        variable_plan: Default::default(),
    });
    let err = trunc_task.decode().unwrap_err();
    assert!(
        err.to_string().contains("truncated mini-block header"),
        "unexpected error: {err}"
    );
}

#[cfg(feature = "bitpacking")]
#[test]
fn test_decode_single_fixed_delta_chunks_fallback_on_multi_row() {
    // 1. ALP-DELTA with non-zero residual bit width:
    //    - 1-row selection stays on `decompress_single_fixed`.
    //    - Multi-row selection falls back to `decompress_range` so prefix sums are not
    //      recomputed per row, while matching legacy output bit-for-bit.
    {
        let alp_encoder = AlpMiniBlockEncoder::new(64);
        let alp_decompressor: Arc<dyn MiniBlockDecompressor> = Arc::new(
            AlpMiniBlockDecompressor::from_description(&metadata::Alp { bits_per_value: 64 })
                .unwrap(),
        );
        let vals: Vec<f64> = (0..1024usize)
            .map(|i| 1_000_000.0 + (i as f64) * 10.0 + ((i * 37) % 13) as f64 * 0.1)
            .collect();
        let raw: Vec<u8> = vals
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let block = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::from(raw),
            bits_per_value: 64,
            num_values: vals.len() as u64,
            block_info: BlockInfo::new(),
        });
        let (compressed, _) = MiniBlockCompressor::compress(
            &alp_encoder,
            MiniBlockCompressionContext::new(0, true, true),
            block,
        )
        .unwrap();
        assert_eq!(compressed.data.len(), 4);
        // Header byte 0 has MODE_DELTA (0x01) set and bit_width (byte 3) > 0.
        assert_ne!(compressed.data[1][0] & 0x01, 0);
        assert_ne!(compressed.data[1][3], 0);
        let chunk = pack_miniblock_chunk(
            0,
            vals.len() as u64,
            None,
            &[
                compressed.data[0].as_ref(),
                compressed.data[1].as_ref(),
                compressed.data[2].as_ref(),
                compressed.data[3].as_ref(),
            ],
            false,
        );

        // Single-row take uses decompress_single_fixed.
        let single_calls = Arc::new(AtomicUsize::new(0));
        let range_calls = Arc::new(AtomicUsize::new(0));
        let single_decoded = Box::new(DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(SpySingleFixedDecompressor::new(
                alp_decompressor.clone(),
                single_calls.clone(),
                range_calls.clone(),
            )),
            dictionary_data: None,
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            num_buffers: 4,
            max_visible_level: 0,
            chunks: vec![chunk.clone()],
            instructions: vec![drain_inst(0, 513, 1)],
            has_large_chunk: false,
            variable_plan: Default::default(),
        })
        .decode()
        .unwrap();
        let DataBlock::FixedWidth(single_fw) = single_decoded.data else {
            panic!("expected FixedWidthDataBlock");
        };
        assert_eq!(
            f64::from_le_bytes(single_fw.data.as_ref().try_into().unwrap()),
            vals[513]
        );
        assert_eq!(single_calls.load(Ordering::Relaxed), 1);
        assert_eq!(range_calls.load(Ordering::Relaxed), 0);

        // Multi-row take falls back to decompress_range and matches legacy output.
        let make_multi = || {
            vec![
                drain_inst(0, 500, 1),
                drain_inst(0, 502, 1),
                drain_inst(0, 504, 1),
                drain_inst(0, 506, 1),
            ]
        };
        let multi_single = Arc::new(AtomicUsize::new(0));
        let multi_range = Arc::new(AtomicUsize::new(0));
        let multi_decoded = Box::new(DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(SpySingleFixedDecompressor::new(
                alp_decompressor.clone(),
                multi_single.clone(),
                multi_range.clone(),
            )),
            dictionary_data: None,
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            num_buffers: 4,
            max_visible_level: 0,
            chunks: vec![chunk.clone()],
            instructions: make_multi(),
            has_large_chunk: false,
            variable_plan: Default::default(),
        })
        .decode()
        .unwrap();
        let mut legacy_spy = SpySingleFixedDecompressor::new(
            alp_decompressor.clone(),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        );
        legacy_spy.disable_capability = true;
        let legacy_decoded = Box::new(DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(legacy_spy),
            dictionary_data: None,
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            num_buffers: 4,
            max_visible_level: 0,
            chunks: vec![chunk],
            instructions: make_multi(),
            has_large_chunk: false,
            variable_plan: Default::default(),
        })
        .decode()
        .unwrap();
        let (DataBlock::FixedWidth(multi_fw), DataBlock::FixedWidth(legacy_fw)) =
            (multi_decoded.data, legacy_decoded.data)
        else {
            panic!("expected FixedWidthDataBlock for ALP-DELTA multi-row");
        };
        assert_eq!(multi_fw.data.as_ref(), legacy_fw.data.as_ref());
        assert_eq!(multi_single.load(Ordering::Relaxed), 0);
        assert_eq!(multi_range.load(Ordering::Relaxed), 1);

        // Zero-bitwidth ALP-DELTA: empty packed buffer is random-access, while a non-empty
        // raw tail still sums residuals from the tail start and must return `false`.
        let zero_bw_delta_hdr = [0x01u8, 0, 0, 0];
        let rd_hdr = [0x04u8, 16, 4, 0];
        assert!(alp_decompressor.single_fixed_is_random_access(&[
            &[],
            &zero_bw_delta_hdr,
            &[],
            &[]
        ]));
        assert!(!alp_decompressor.single_fixed_is_random_access(&[
            &[0u8; 8],
            &zero_bw_delta_hdr,
            &[],
            &[]
        ]));
        assert!(alp_decompressor.single_fixed_is_random_access(&[&[0u8; 8], &rd_hdr, &[], &[]]));
    }

    // 2. Dictionary-wrapped IntegerMiniBlockDecompressor in Frame::Delta with width > 0:
    //    - 1-row take uses `decompress_single_fixed`.
    //    - Multi-row take falls back to `decompress_range` instead of repeating O(row) scans.
    {
        let indices: Vec<u32> = (0..1024u32).map(|i| i * 3 + ((i * 7) % 5)).collect();
        let raw_idx: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut block = DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::from(raw_idx),
            bits_per_value: 32,
            num_values: indices.len() as u64,
            block_info: BlockInfo::new(),
        });
        block.compute_stat();
        let (compressed, _) = IntegerMiniBlockCompressor::new(Box::new(ValueEncoder::default()))
            .compress(MiniBlockCompressionContext::new(0, true, true), block)
            .unwrap();
        let buf = compressed.data.into_iter().next().unwrap();
        // Control word: mode == 1 (delta) and width > 0.
        let control = u32::from_le_bytes(buf.as_ref()[..4].try_into().unwrap());
        assert_eq!(control & 3, 1);
        assert_ne!(control >> 2, 0);
        let chunk = pack_miniblock_chunk(0, indices.len() as u64, None, &[buf.as_ref()], false);

        let dict_block = Arc::new(DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::from(vec![0u8; 8 * 4096]),
            bits_per_value: 64,
            num_values: 4096,
            block_info: BlockInfo::new(),
        }));
        let int_dec: Arc<dyn MiniBlockDecompressor> =
            Arc::new(IntegerMiniBlockDecompressor::new(32).unwrap());

        let single_calls = Arc::new(AtomicUsize::new(0));
        let range_calls = Arc::new(AtomicUsize::new(0));
        let single_decoded = Box::new(DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(SpySingleFixedDecompressor::new(
                int_dec.clone(),
                single_calls.clone(),
                range_calls.clone(),
            )),
            dictionary_data: Some(dict_block.clone()),
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            num_buffers: 1,
            max_visible_level: 0,
            chunks: vec![chunk.clone()],
            instructions: vec![drain_inst(0, 513, 1)],
            has_large_chunk: false,
            variable_plan: Default::default(),
        })
        .decode()
        .unwrap();
        let DataBlock::Dictionary(single_dict) = single_decoded.data else {
            panic!("expected DictionaryDataBlock");
        };
        assert_eq!(
            u32::from_le_bytes(single_dict.indices.data.as_ref().try_into().unwrap()),
            indices[513]
        );
        assert_eq!(single_calls.load(Ordering::Relaxed), 1);
        assert_eq!(range_calls.load(Ordering::Relaxed), 0);

        let multi_single = Arc::new(AtomicUsize::new(0));
        let multi_range = Arc::new(AtomicUsize::new(0));
        let multi_decoded = Box::new(DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: None,
            def_decompressor: None,
            value_decompressor: Arc::new(SpySingleFixedDecompressor::new(
                int_dec,
                multi_single.clone(),
                multi_range.clone(),
            )),
            dictionary_data: Some(dict_block),
            def_meaning: Arc::from([DefinitionInterpretation::AllValidItem]),
            num_buffers: 1,
            max_visible_level: 0,
            chunks: vec![chunk],
            instructions: vec![
                drain_inst(0, 500, 1),
                drain_inst(0, 502, 1),
                drain_inst(0, 504, 1),
                drain_inst(0, 506, 1),
            ],
            has_large_chunk: false,
            variable_plan: Default::default(),
        })
        .decode()
        .unwrap();
        let DataBlock::Dictionary(multi_dict) = multi_decoded.data else {
            panic!("expected DictionaryDataBlock");
        };
        let actual: Vec<u32> = multi_dict
            .indices
            .data
            .as_ref()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        assert_eq!(
            actual,
            vec![indices[500], indices[502], indices[504], indices[506]]
        );
        assert_eq!(multi_single.load(Ordering::Relaxed), 0);
        assert_eq!(multi_range.load(Ordering::Relaxed), 1);
    }
}
