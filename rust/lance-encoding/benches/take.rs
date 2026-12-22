// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, hint::black_box, sync::Arc};

use arrow_array::{
    ArrayRef, FixedSizeListArray, Float32Array, Float64Array, Int64Array, RecordBatch, StringArray,
    StructArray, UInt8Array, UInt32Array,
};
use arrow_schema::{DataType, Field, Fields, Schema};
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use futures::StreamExt;
use lance_core::{Result, cache::LanceCache, datatypes::Field as LanceField};
use lance_encoding::{
    BufferScheduler, EncodingsIo,
    buffer::LanceBuffer,
    compression::{
        BlockCompressor, CompressionStrategy, MiniBlockDecompressor, field_metadata_params,
        finalize_miniblock_compressor, try_alp_miniblock, try_bitpacking_block,
        try_bitpacking_miniblock, try_raw_block, try_raw_fixed_size_list_miniblock,
        try_raw_fixed_width_miniblock, try_raw_per_value,
    },
    compression_config::{AlpMode, BssMode, CompressionFieldParams},
    data::{BlockInfo, DataBlock, DataBlockBuilder, FixedWidthDataBlock},
    decoder::{
        DecodeBatchScheduler, DecoderConfig, DecoderPlugins, EncodedBatchLayout, FilterExpression,
        create_decode_stream,
    },
    encoder::{EncodingOptions, encode_batch},
    encodings::{
        logical::primitive::{
            fullzip::PerValueCompressor,
            miniblock::{MiniBlockCompressionContext, MiniBlockCompressor},
        },
        physical::alp::{AlpMiniBlockDecompressor, AlpMiniBlockEncoder},
    },
    format::metadata::compressive_encoding::Compression,
};
use tokio::sync::mpsc::unbounded_channel;

pub mod common;
use common::{BenchEncoding, encoding_strategy, encoding_strategy_with_compression};

const NUM_ROWS: usize = 262_144;
const NUM_TAKES: usize = 512;

fn metadata(bss_on: bool) -> HashMap<String, String> {
    let mut metadata = HashMap::from([
        (
            "lance-encoding:structural-encoding".to_string(),
            "miniblock".to_string(),
        ),
        // Disable dictionary encoding so the bench exercises the primitive
        // value pages (bitpack, RLE, BSS, raw) selected by the encoder.
        (
            "lance-encoding:dict-divisor".to_string(),
            "100000".to_string(),
        ),
        // Explicit compression is required for the miniblock path to wrap
        // pages in a general-purpose codec (see compression.rs BSS gating).
        ("lance-encoding:compression".to_string(), "zstd".to_string()),
        (
            "lance-encoding:compression-level".to_string(),
            "3".to_string(),
        ),
    ]);
    // Automatic BSS would hide the integer bitpacking and RLE paths.
    metadata.insert(
        "lance-encoding:bss".to_string(),
        if bss_on { "on" } else { "off" }.to_string(),
    );
    metadata
}

fn corpora() -> Vec<(&'static str, ArrayRef, bool)> {
    vec![
        (
            "i64_narrow",
            Arc::new(Int64Array::from_iter_values(
                (0..NUM_ROWS).map(|i| (i % 65_536) as i64),
            )),
            false,
        ),
        (
            "i64_runs",
            Arc::new(Int64Array::from_iter_values(
                (0..NUM_ROWS).map(|i| (i / 64) as i64),
            )),
            false,
        ),
        (
            "i64_random",
            Arc::new(Int64Array::from_iter_values(
                (0..NUM_ROWS).map(|_| rand::random::<i64>()),
            )),
            false,
        ),
        (
            "f64_clustered",
            Arc::new(Float64Array::from_iter_values(
                (0..NUM_ROWS).map(|i| 1.0 + (i % 1024) as f64 * 1e-9),
            )),
            true,
        ),
        (
            "f64_random",
            Arc::new(Float64Array::from_iter_values(
                (0..NUM_ROWS).map(|_| rand::random::<f64>()),
            )),
            false,
        ),
    ]
}

async fn decode_take(
    encoded: &lance_encoding::encoder::EncodedBatch,
    indices: &[u64],
    cache: Arc<LanceCache>,
) -> RecordBatch {
    let io_scheduler = Arc::new(BufferScheduler::new(encoded.data.clone())) as Arc<dyn EncodingsIo>;
    let filter = FilterExpression::no_filter();
    let mut decode_scheduler = DecodeBatchScheduler::try_new(
        encoded.schema.as_ref(),
        &encoded.top_level_columns,
        &encoded.page_table,
        &vec![],
        encoded.num_rows,
        Arc::<DecoderPlugins>::default(),
        io_scheduler.clone(),
        cache,
        &filter,
        &DecoderConfig::default(),
    )
    .await
    .unwrap();
    let (tx, rx) = unbounded_channel();
    decode_scheduler.schedule_take(indices, &filter, tx, io_scheduler);
    let mut stream = create_decode_stream(
        &encoded.schema,
        indices.len() as u64,
        indices.len() as u32,
        true,
        false,
        true,
        rx,
        None,
    )
    .unwrap();
    stream.next().await.unwrap().task.await.unwrap()
}

fn bench_take(c: &mut Criterion) {
    let mut take_indices = (0..NUM_TAKES)
        .map(|index| (index as u64).wrapping_mul(104_729).wrapping_add(8_191) % NUM_ROWS as u64)
        .collect::<Vec<_>>();
    take_indices.sort_unstable();
    take_indices.dedup();

    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut group = c.benchmark_group("primitive_take");

    for (corpus, array, bss_on) in corpora() {
        let field =
            Field::new("value", array.data_type().clone(), false).with_metadata(metadata(bss_on));
        let schema = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap());
        let encoded = rt
            .block_on(encode_batch(
                &batch,
                lance_schema,
                encoding_strategy(common::BenchEncoding::StructuralU32).as_ref(),
                &EncodingOptions::default(),
            ))
            .unwrap();
        let encoded_bytes = encoded.data.len();
        let suffix = format!("{corpus}/{encoded_bytes}B");

        group.throughput(Throughput::Elements(NUM_ROWS as u64));
        group.bench_function(format!("scan/{suffix}"), |bencher| {
            bencher.iter(|| {
                let decoded = rt
                    .block_on(lance_encoding::decoder::decode_batch(
                        &encoded,
                        &FilterExpression::no_filter(),
                        Arc::<DecoderPlugins>::default(),
                        false,
                        EncodedBatchLayout::Structural,
                        Some(Arc::new(LanceCache::no_cache())),
                    ))
                    .unwrap();
                assert_eq!(decoded.num_rows(), NUM_ROWS);
            })
        });

        for cache_mode in ["cold", "warm"] {
            let cache = if cache_mode == "cold" {
                Arc::new(LanceCache::no_cache())
            } else {
                Arc::new(LanceCache::with_capacity(64 * 1024 * 1024))
            };
            group.throughput(Throughput::Elements(take_indices.len() as u64));
            group.bench_function(format!("take/{suffix}/{cache_mode}"), |bencher| {
                bencher.iter(|| {
                    let decoded = rt.block_on(decode_take(&encoded, &take_indices, cache.clone()));
                    assert_eq!(decoded.num_rows(), take_indices.len());
                })
            });
        }
    }
}

fn bench_transparent_take(c: &mut Criterion) {
    // End-to-end mini-block take & scan for FSST and PackedStruct using real encoder chunks.
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut e2e_group = c.benchmark_group("transparent_take_e2e");
    let mut take_indices = (0..NUM_TAKES)
        .map(|index| (index as u64).wrapping_mul(104_729).wrapping_add(8_191) % NUM_ROWS as u64)
        .collect::<Vec<_>>();
    take_indices.sort_unstable();
    take_indices.dedup();

    let fsst_array: ArrayRef = Arc::new(StringArray::from_iter_values((0..NUM_ROWS).map(|i| {
        format!(
            "https://storage.example.org/datasets/production/partition-{:04}/record-{:06}.parquet",
            i % 64,
            i
        )
    })));
    let fsst_meta = HashMap::from([
        (
            "lance-encoding:structural-encoding".to_string(),
            "miniblock".to_string(),
        ),
        (
            "lance-encoding:dict-divisor".to_string(),
            "100000".to_string(),
        ),
        ("lance-encoding:compression".to_string(), "fsst".to_string()),
    ]);

    let struct_fields = Fields::from(vec![
        Arc::new(Field::new("a", DataType::UInt8, false)),
        Arc::new(Field::new("b", DataType::UInt32, false)),
        Arc::new(Field::new("c", DataType::Float64, false)),
    ]);
    let packed_array: ArrayRef = Arc::new(StructArray::from(vec![
        (
            struct_fields[0].clone(),
            Arc::new(UInt8Array::from_iter_values(
                (0..NUM_ROWS).map(|i| (i & 0xff) as u8),
            )) as ArrayRef,
        ),
        (
            struct_fields[1].clone(),
            Arc::new(UInt32Array::from_iter_values(
                (0..NUM_ROWS).map(|i| i as u32),
            )) as ArrayRef,
        ),
        (
            struct_fields[2].clone(),
            Arc::new(Float64Array::from_iter_values(
                (0..NUM_ROWS).map(|i| i as f64 * 0.25),
            )) as ArrayRef,
        ),
    ]));
    let packed_meta = HashMap::from([
        (
            "lance-encoding:structural-encoding".to_string(),
            "miniblock".to_string(),
        ),
        ("lance-encoding:packed".to_string(), "true".to_string()),
    ]);

    for (name, array, field_meta) in [
        ("utf8_fsst", fsst_array, fsst_meta),
        ("struct_packed", packed_array, packed_meta),
    ] {
        let field = Field::new("value", array.data_type().clone(), false).with_metadata(field_meta);
        let schema = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap());
        let encoded = rt
            .block_on(encode_batch(
                &batch,
                lance_schema,
                encoding_strategy(common::BenchEncoding::StructuralU32).as_ref(),
                &EncodingOptions::default(),
            ))
            .unwrap();

        e2e_group.throughput(Throughput::Elements(NUM_ROWS as u64));
        e2e_group.bench_function(format!("scan/{name}"), |bencher| {
            bencher.iter(|| {
                let decoded = rt
                    .block_on(lance_encoding::decoder::decode_batch(
                        &encoded,
                        &FilterExpression::no_filter(),
                        Arc::<DecoderPlugins>::default(),
                        false,
                        EncodedBatchLayout::Structural,
                        Some(Arc::new(LanceCache::no_cache())),
                    ))
                    .unwrap();
                assert_eq!(decoded.num_rows(), NUM_ROWS);
            })
        });

        let cache = Arc::new(LanceCache::no_cache());
        e2e_group.throughput(Throughput::Elements(take_indices.len() as u64));
        e2e_group.bench_function(format!("take/{name}/cold"), |bencher| {
            bencher.iter(|| {
                let decoded = rt.block_on(decode_take(&encoded, &take_indices, cache.clone()));
                assert_eq!(decoded.num_rows(), take_indices.len());
            })
        });
    }
    e2e_group.finish();
}

#[derive(Debug, Default)]
struct AlpBenchCompressionStrategy;

impl CompressionStrategy for AlpBenchCompressionStrategy {
    fn create_block_compressor(
        &self,
        _field: &LanceField,
        data: &DataBlock,
    ) -> Result<Box<dyn BlockCompressor>> {
        try_bitpacking_block(data)
            .or_else(|| try_raw_block(data))
            .ok_or_else(|| lance_core::Error::not_supported("unsupported block type"))
    }

    fn create_per_value(
        &self,
        _field: &LanceField,
        data: &DataBlock,
    ) -> Result<Box<dyn PerValueCompressor>> {
        try_raw_per_value(data)
            .ok_or_else(|| lance_core::Error::not_supported("unsupported per-value type"))
    }

    fn create_miniblock_compressor(
        &self,
        field: &LanceField,
        data: &DataBlock,
    ) -> Result<Box<dyn MiniBlockCompressor>> {
        let params = field_metadata_params(field);
        let compressor = try_alp_miniblock(field, data, &params)
            .or_else(|| try_bitpacking_miniblock(data))
            .or_else(|| try_raw_fixed_width_miniblock(data))
            .or_else(|| try_raw_fixed_size_list_miniblock(data))
            .ok_or_else(|| lance_core::Error::not_supported("unsupported mini-block type"))?;
        finalize_miniblock_compressor(data, compressor, &params)
    }

    fn minichunk_size(&self, field: &LanceField) -> Result<Option<u64>> {
        Ok(field_metadata_params(field)
            .minichunk_size
            .map(|size| size as u64))
    }

    fn fixed_size_list_miniblock_params(
        &self,
        field: &LanceField,
    ) -> Option<CompressionFieldParams> {
        matches!(field.data_type(), DataType::FixedSizeList(_, _)).then(|| CompressionFieldParams {
            alp: Some(AlpMode::On),
            bss: Some(BssMode::Off),
            ..Default::default()
        })
    }
}

fn encode_alp_chunk(
    bits_per_value: u64,
    raw_bytes: Vec<u8>,
    num_values: u64,
) -> (AlpMiniBlockDecompressor, Vec<LanceBuffer>) {
    let encoder = AlpMiniBlockEncoder::new(bits_per_value);
    let block = DataBlock::FixedWidth(FixedWidthDataBlock {
        data: LanceBuffer::from(raw_bytes),
        bits_per_value,
        num_values,
        block_info: BlockInfo::new(),
    });
    let (compressed, encoding) = encoder
        .compress(MiniBlockCompressionContext::new(0, true, true), block)
        .unwrap();
    let Some(Compression::Alp(desc)) = encoding.compression.as_ref() else {
        panic!("expected ALP encoding, got {:?}", encoding.compression);
    };
    assert_eq!(compressed.chunks.len(), 1);
    let chunk = &compressed.chunks[0];
    let buffers = chunk
        .buffer_sizes
        .iter()
        .zip(compressed.data.iter())
        .map(|(&sz, buf)| buf.slice_with_length(0, sz as usize))
        .collect();
    let decompressor = AlpMiniBlockDecompressor::from_description(desc).unwrap();
    (decompressor, buffers)
}

fn bench_alp_take(c: &mut Criterion) {
    // 1. Direct AlpMiniBlockDecompressor micro-benchmarks across FOR, Delta, and ALP-RD.
    let mut micro_group = c.benchmark_group("alp_decompress");
    let chunk_n = 1024usize;

    let mut f32_for_vals: Vec<f32> = (0..chunk_n)
        .map(|i| (((i * 73) % 10_000) as f32) / 100.0)
        .collect();
    for idx in (17..chunk_n).step_by(50) {
        f32_for_vals[idx] = f32::from_bits(0x7FC0_0000 | (idx as u32));
    }
    f32_for_vals[3] = -0.0;
    let f32_for_bytes: Vec<u8> = f32_for_vals
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let (f32_for_dec, f32_for_bufs) = encode_alp_chunk(32, f32_for_bytes, chunk_n as u64);
    assert_eq!(
        f32_for_bufs[1][0] & 0b0101,
        0,
        "expected FOR mode for f32_for_exc"
    );

    let mut f64_delta_vals: Vec<f64> = (0..chunk_n)
        .map(|i| (10_000 + (i as i64) * 3 + ((i % 7) as i64)) as f64 / 100.0)
        .collect();
    for idx in (23..chunk_n).step_by(64) {
        f64_delta_vals[idx] = f64::from_bits(0x7FF8_0000_0000_0000 | (idx as u64));
    }
    let f64_delta_bytes: Vec<u8> = f64_delta_vals
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let (f64_delta_dec, f64_delta_bufs) = encode_alp_chunk(64, f64_delta_bytes, chunk_n as u64);
    assert_ne!(
        f64_delta_bufs[1][0] & 0b0001,
        0,
        "expected Delta mode for f64_delta_exc"
    );

    let mut state = 0x517c_c1b7_2722_0a95_u64;
    let f64_rd_vals: Vec<f64> = (0..chunk_n)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Full-precision mantissas around +/-1000.0 exceed i64 range when scaled
            // to 15+ decimal digits, so decimal ALP falls through to ALP-RD.
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let frac = (state as f64) * (1.0 / (u64::MAX as f64));
            sign * (1000.0 + (i % 16) as f64 + frac)
        })
        .collect();
    let f64_rd_bytes: Vec<u8> = f64_rd_vals
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let (f64_rd_dec, f64_rd_bufs) = encode_alp_chunk(64, f64_rd_bytes, chunk_n as u64);
    assert_eq!(f64_rd_bufs[1][0], 0b0100, "expected RD mode for f64_rd");

    for (name, dec, bufs, width) in [
        ("f32_for_exc", &f32_for_dec, &f32_for_bufs, 4usize),
        ("f64_delta_exc", &f64_delta_dec, &f64_delta_bufs, 8usize),
        ("f64_rd", &f64_rd_dec, &f64_rd_bufs, 8usize),
    ] {
        let num_values = chunk_n as u64;
        let point_range = 513u64..514u64;
        let narrow_range = 512u64..528u64;
        let full_range = 0u64..num_values;

        for (case_name, range) in [
            ("point_1", point_range.clone()),
            ("narrow_16", narrow_range),
            ("full_1024", full_range),
        ] {
            let count = range.end - range.start;
            micro_group.throughput(Throughput::Elements(count));
            micro_group.bench_function(format!("{name}/{case_name}/decompress_range"), |b| {
                b.iter(|| {
                    let out = dec
                        .decompress_range(
                            black_box(bufs.clone()),
                            num_values,
                            black_box(range.clone()),
                        )
                        .unwrap();
                    black_box(out);
                })
            });
            if range != (0..num_values) {
                micro_group.bench_function(format!("{name}/{case_name}/full_plus_slice"), |b| {
                    b.iter(|| {
                        let block = dec.decompress(black_box(bufs.clone()), num_values).unwrap();
                        let mut builder = DataBlockBuilder::with_capacity_estimate(
                            dec.decoded_size_bytes(count).unwrap_or(64),
                        );
                        builder.append(&block, black_box(range.clone())).unwrap();
                        black_box(builder.finish());
                    })
                });
            }
        }

        let buf_refs: Vec<&[u8]> = bufs.iter().map(AsRef::as_ref).collect();
        let mut single_out = vec![0u8; width];
        if dec
            .decompress_single_fixed(&buf_refs, num_values, point_range.start, &mut single_out)
            .is_some()
        {
            micro_group.throughput(Throughput::Elements(1));
            micro_group.bench_function(format!("{name}/point_1/decompress_single_fixed"), |b| {
                b.iter(|| {
                    dec.decompress_single_fixed(
                        black_box(&buf_refs),
                        num_values,
                        black_box(point_range.start),
                        black_box(&mut single_out),
                    )
                    .unwrap()
                    .unwrap();
                    black_box(&single_out);
                })
            });
        }
    }
    micro_group.finish();

    // 2. End-to-end mini-block take & scan for scalar ALP and multi-block FSL<f32> ALP.
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut e2e_group = c.benchmark_group("alp_take_e2e");
    let strategy = encoding_strategy_with_compression(
        BenchEncoding::StructuralSparse,
        Arc::new(AlpBenchCompressionStrategy),
    );
    let alp_meta = HashMap::from([
        (
            "lance-encoding:structural-encoding".to_string(),
            "miniblock".to_string(),
        ),
        (
            "lance-encoding:dict-divisor".to_string(),
            "100000".to_string(),
        ),
        ("lance-encoding:alp".to_string(), "on".to_string()),
        ("lance-encoding:bss".to_string(), "off".to_string()),
    ]);

    let scalar_f32: ArrayRef = Arc::new(Float32Array::from_iter_values((0..NUM_ROWS).map(|i| {
        if i % 64 == 17 {
            f32::from_bits(0x7FC0_0000 | (i as u32 & 0xffff))
        } else {
            ((i * 73) % 10_000) as f32 / 100.0
        }
    })));
    let mut rd_state = 0x517c_c1b7_2722_0a95_u64;
    let scalar_f64_rd: ArrayRef =
        Arc::new(Float64Array::from_iter_values((0..NUM_ROWS).map(|i| {
            rd_state ^= rd_state << 13;
            rd_state ^= rd_state >> 7;
            rd_state ^= rd_state << 17;
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let frac = (rd_state as f64) * (1.0 / (u64::MAX as f64));
            sign * (1000.0 + (i % 16) as f64 + frac)
        })));

    let mut scalar_takes = (0..NUM_TAKES)
        .map(|index| (index as u64).wrapping_mul(104_729).wrapping_add(8_191) % NUM_ROWS as u64)
        .collect::<Vec<_>>();
    scalar_takes.sort_unstable();
    scalar_takes.dedup();

    for (name, array) in [("f32_alp_for", scalar_f32), ("f64_alp_rd", scalar_f64_rd)] {
        let field =
            Field::new("value", array.data_type().clone(), false).with_metadata(alp_meta.clone());
        let schema = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap());
        let encoded = rt
            .block_on(encode_batch(
                &batch,
                lance_schema,
                strategy.as_ref(),
                &EncodingOptions::default(),
            ))
            .unwrap();
        assert!(
            format!("{:?}", encoded.page_table).contains("Alp("),
            "expected ALP encoding for {name}, got {:?}",
            encoded.page_table
        );

        e2e_group.throughput(Throughput::Elements(NUM_ROWS as u64));
        e2e_group.bench_function(format!("scan/{name}"), |bencher| {
            bencher.iter(|| {
                let decoded = rt
                    .block_on(lance_encoding::decoder::decode_batch(
                        &encoded,
                        &FilterExpression::no_filter(),
                        Arc::<DecoderPlugins>::default(),
                        false,
                        EncodedBatchLayout::Structural,
                        Some(Arc::new(LanceCache::no_cache())),
                    ))
                    .unwrap();
                assert_eq!(decoded.num_rows(), NUM_ROWS);
            })
        });

        let cache = Arc::new(LanceCache::no_cache());
        e2e_group.throughput(Throughput::Elements(scalar_takes.len() as u64));
        e2e_group.bench_function(format!("take/{name}/cold"), |bencher| {
            bencher.iter(|| {
                let decoded = rt.block_on(decode_take(&encoded, &scalar_takes, cache.clone()));
                assert_eq!(decoded.num_rows(), scalar_takes.len());
            })
        });
    }

    // Multi-block FixedSizeList<f32> (dim=128, 64 vectors = 8,192 items = 8 FastLanes blocks
    // per chunk, and dim=768, 8 vectors = 6,144 items = 6 FastLanes blocks per chunk).
    for (name, num_vecs, dim, minichunk_bytes) in [
        ("fsl_f32_dim128_8blk", 4096usize, 128usize, "32768"),
        ("fsl_f32_dim768_6blk", 1024usize, 768usize, "24576"),
    ] {
        let flat_vals: Vec<f32> = (0..num_vecs * dim)
            .map(|i| {
                let v = ((i as u32).wrapping_mul(2_654_435_761) >> 28) as f32;
                v / 10.0
            })
            .collect();
        let fsl_array: ArrayRef = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            dim as i32,
            Arc::new(Float32Array::from(flat_vals)),
            None,
        ));
        let mut fsl_meta = alp_meta.clone();
        fsl_meta.insert(
            "lance-encoding:minichunk-size".to_string(),
            minichunk_bytes.to_string(),
        );
        let field = Field::new("vec", fsl_array.data_type().clone(), false).with_metadata(fsl_meta);
        let schema = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![fsl_array]).unwrap();
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap());
        let encoded = rt
            .block_on(encode_batch(
                &batch,
                lance_schema,
                strategy.as_ref(),
                &EncodingOptions::default(),
            ))
            .unwrap();
        assert!(
            format!("{:?}", encoded.page_table).contains("Alp("),
            "expected ALP encoding for {name}, got {:?}",
            encoded.page_table
        );

        let single_vec = [num_vecs as u64 / 2 + 3];
        let cache = Arc::new(LanceCache::no_cache());
        e2e_group.throughput(Throughput::Elements(1));
        e2e_group.bench_function(format!("take_single_vec/{name}/cold"), |bencher| {
            bencher.iter(|| {
                let decoded = rt.block_on(decode_take(&encoded, &single_vec, cache.clone()));
                assert_eq!(decoded.num_rows(), 1);
            })
        });

        e2e_group.throughput(Throughput::Elements(num_vecs as u64));
        e2e_group.bench_function(format!("scan/{name}"), |bencher| {
            bencher.iter(|| {
                let decoded = rt
                    .block_on(lance_encoding::decoder::decode_batch(
                        &encoded,
                        &FilterExpression::no_filter(),
                        Arc::<DecoderPlugins>::default(),
                        false,
                        EncodedBatchLayout::Structural,
                        Some(Arc::new(LanceCache::no_cache())),
                    ))
                    .unwrap();
                assert_eq!(decoded.num_rows(), num_vecs);
            })
        });
    }
    e2e_group.finish();
}

#[cfg(target_os = "linux")]
criterion_group!(
    name=benches;
    config = Criterion::default().significance_level(0.1).sample_size(10)
        .with_profiler(lance_testing::pprof::PProfProfiler::new(100, lance_testing::pprof::Output::Flamegraph(None)));
    targets = bench_take, bench_transparent_take, bench_alp_take);

#[cfg(not(target_os = "linux"))]
criterion_group!(
    name=benches;
    config = Criterion::default().significance_level(0.1).sample_size(10);
    targets = bench_take, bench_transparent_take, bench_alp_take);

criterion_main!(benches);
