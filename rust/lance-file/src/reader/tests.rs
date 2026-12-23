// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! File reads, decoding, selection, byte estimates and scheduling.

use crate::reader::{
    EncodedBatchReaderExt, FileReader, FileReaderOptions, ProjectedFileReader, ReaderProjection,
};
use crate::testing::{FsFixture, WrittenFile, open_lance_file, test_cache, write_lance_file};
use crate::version::{ConcreteFileVersion, LanceFileVersion};
use crate::versions;
use crate::writer::{FileWriterOptions, PAGE_BUFFER_ALIGNMENT};
use arrow_array::{
    Array, ArrayRef, BinaryArray, Date32Array, Date64Array, DictionaryArray,
    DurationNanosecondArray, FixedSizeListArray, Float32Array, Int8Array, Int16Array, Int32Array,
    Int64Array, LargeBinaryArray, ListArray, RecordBatch, RecordBatchIterator, StringArray,
    Time32SecondArray, Time64NanosecondArray, TimestampMicrosecondArray, TimestampNanosecondArray,
    UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    builder::{ListBuilder, StringBuilder},
    cast::AsArray,
    types::{Float32Type, Float64Type, Int8Type, Int32Type, UInt32Type},
};
use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema};
use arrow_select::concat::concat_batches;
use bytes::Bytes;
use futures::{StreamExt, prelude::stream::TryStreamExt};
use lance_arrow::{BLOB_META_KEY, RecordBatchExt};
use lance_core::{ArrowResult, cache::LanceCache, datatypes::Schema};
use lance_datagen::{ArrayGeneratorExt, BatchCount, ByteCount, RowCount, array, gen_batch};
use lance_encoding::decoder::DecoderConfig;
use lance_encoding::format::pb23::{self, compressive_encoding::Compression};
use lance_encoding::{
    constants::{
        COMPRESSION_META_KEY, DICT_VALUES_COMPRESSION_META_KEY, MINICHUNK_SIZE_META_KEY,
        STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_MINIBLOCK,
        STRUCTURAL_ENCODING_SPARSE,
    },
    decoder::{
        DecodeBatchScheduler, DecoderPlugins, EncodedBatchLayout, FilterExpression, PageEncoding,
        ReadBatchTask, decode_batch,
    },
    encoder::{EncodedBatch, EncodingOptions, encode_batch},
    encodings::logical::primitive::miniblock::MAX_MINIBLOCK_VALUES,
    format::metadata::{self, page_layout::Layout},
};
use lance_io::{
    ReadBatchParams, read_budget::ReadMemoryBudget, scheduler::IoStats, stream::RecordBatchStream,
    utils::CachedFileSize,
};
use rstest::rstest;
use std::{
    collections::{BTreeMap, HashMap},
    pin::Pin,
    process::Command,
    sync::{Arc, Mutex},
};
use tokio::sync::mpsc;

async fn open_integer_bitpacking_file(fs: &FsFixture) -> FileReader {
    let scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    FileReader::try_open(
        scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap()
}

#[rstest]
#[case::full_zip(STRUCTURAL_ENCODING_FULLZIP, false)]
#[case::mini_block(STRUCTURAL_ENCODING_MINIBLOCK, false)]
#[case::dictionary(STRUCTURAL_ENCODING_MINIBLOCK, true)]
#[tokio::test]
async fn budgeted_cursor_text_retains_nullable_page_output(
    #[case] layout: &str,
    #[case] dictionary: bool,
) {
    use lance_io::scheduler::PayloadReadBudget;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    #[derive(Debug)]
    struct Budget {
        live: Arc<AtomicU64>,
        limit: AtomicU64,
    }

    struct Lease(Arc<AtomicU64>, u64);

    impl Drop for Lease {
        fn drop(&mut self) {
            self.0.fetch_sub(self.1, Relaxed);
        }
    }

    impl PayloadReadBudget for Budget {
        fn reserve(&self, bytes: u64) -> lance_core::Result<Box<dyn Send + Sync>> {
            self.live
                .fetch_update(Relaxed, Relaxed, |current| {
                    current
                        .checked_add(bytes)
                        .filter(|&next| next <= self.limit.load(Relaxed))
                })
                .map_err(|_| lance_core::Error::backpressure("test text budget exhausted"))?;
            Ok(Box::new(Lease(self.live.clone(), bytes)))
        }
    }

    let mut metadata = HashMap::from([
        (STRUCTURAL_ENCODING_META_KEY.into(), layout.into()),
        (COMPRESSION_META_KEY.into(), "lz4".into()),
    ]);
    if dictionary {
        metadata.insert(DICT_VALUES_COMPRESSION_META_KEY.into(), "zstd".into());
    }
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("text", DataType::Utf8, true).with_metadata(metadata),
    ]));
    let text = StringArray::from_iter((0..1200).map(|row| {
        let value = if dictionary { row % 8 } else { row };
        (row % 7 != 0).then(|| format!("document {value} {}", "wide text ".repeat(200)))
    }));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(text)]).unwrap();
    let fs = FsFixture::default();
    let written = write_lance_file(
        RecordBatchIterator::new(vec![Ok(batch.clone())], schema),
        &fs,
        ConcreteFileVersion::V2_2,
        FileWriterOptions::default(),
    )
    .await;
    let budget = Arc::new(Budget {
        live: Arc::new(AtomicU64::new(0)),
        limit: AtomicU64::new(32 << 20),
    });
    let scheduler = fs
        .scheduler
        .open_file_with_payload_read_budget(
            &fs.tmp_path,
            0,
            &CachedFileSize::unknown(),
            budget.clone(),
        )
        .await
        .unwrap();
    let reader = FileReader::try_open(
        scheduler,
        None,
        Arc::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let projection = ReaderProjection {
        schema: written.schema,
        column_indices: vec![0],
    };
    let page = &reader.metadata().column_infos[0].page_infos[0];
    let PageEncoding::Structural(encoding) = &page.encoding else {
        panic!("expected a structural page")
    };
    assert!(match &encoding.layout {
        Some(Layout::FullZipLayout(_)) => layout == STRUCTURAL_ENCODING_FULLZIP,
        Some(Layout::MiniBlockLayout(page)) => {
            if dictionary {
                assert!(
                    page.dictionary.is_some(),
                    "fixture should exercise dictionary expansion"
                );
            }
            layout == STRUCTURAL_ENCODING_MINIBLOCK
        }
        _ => false,
    });

    // Unbudgeted reader must refuse `read_cursor_text_page` before reading payloads.
    let unbudgeted_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let unbudgeted_reader = FileReader::try_open(
        unbudgeted_scheduler,
        None,
        Arc::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    fs.object_store.io_stats_incremental();
    let unbudgeted_err = unbudgeted_reader
        .read_cursor_text_page(13..19, projection.clone(), 16 << 20)
        .await
        .unwrap_err();
    assert!(unbudgeted_err.is_backpressure(), "{unbudgeted_err}");
    assert_eq!(fs.object_store.io_stats_incremental().read_iops, 0);
    drop(unbudgeted_reader);

    let metadata_charge = budget.live.load(Relaxed);
    budget.limit.store(metadata_charge + 4095, Relaxed);
    fs.object_store.io_stats_incremental();
    let error = reader
        .read_cursor_text_page(13..19, projection.clone(), 16 << 20)
        .await
        .unwrap_err();
    assert!(error.is_backpressure(), "{error}");
    assert_eq!(fs.object_store.io_stats_incremental().read_iops, 0);
    assert_eq!(budget.live.load(Relaxed), metadata_charge);

    budget.limit.store(32 << 20, Relaxed);
    let result = reader
        .read_cursor_text_page(13..19, projection.clone(), 16 << 20)
        .await
        .unwrap();
    assert_eq!(result.column(0), batch.slice(13, 6).column(0));
    if layout == STRUCTURAL_ENCODING_FULLZIP {
        assert_eq!(page.buffer_offsets_and_sizes.len(), 2);
        let (start, size) = page.buffer_offsets_and_sizes[0];
        assert!(
            fs.object_store
                .io_stats_incremental()
                .requests
                .into_iter()
                .filter_map(|request| request.range)
                .all(|range| range.start > start || range.end < start + size)
        );
        let narrow = reader
            .read_cursor_text_page(
                13..19,
                projection.clone(),
                page.num_rows * 96 + (1 << 20) + 8_000,
            )
            .await
            .unwrap();
        assert_eq!(narrow.num_rows(), 1);
        assert_eq!(narrow.column(0), batch.slice(13, 1).column(0));

        // Unsupported codec inside `bounded_page_decode_bytes` must fail immediately
        // without wasting retry reads narrowing `13..19`.
        let mut bad_meta = Arc::try_unwrap(reader.metadata.without_retained_global_buffers())
            .expect("unique metadata clone");
        let mut bad_col = (*bad_meta.column_infos[0]).clone();
        let mut bad_enc = encoding.clone();
        let Some(Layout::FullZipLayout(fz)) = &mut bad_enc.layout else {
            unreachable!()
        };
        fz.value_compression = Some(metadata::CompressiveEncoding {
            compression: Some(metadata::compressive_encoding::Compression::Flat(
                metadata::Flat { bits_per_value: 32 },
            )),
        });
        bad_col.page_infos = Arc::from([lance_encoding::decoder::PageInfo {
            num_rows: page.num_rows,
            priority: page.priority,
            encoding: PageEncoding::Structural(bad_enc),
            buffer_offsets_and_sizes: page.buffer_offsets_and_sizes.clone(),
        }]);
        bad_meta.column_infos = vec![Arc::new(bad_col)];
        let bad_reader = FileReader {
            core: reader.core.clone(),
            metadata: Arc::new(bad_meta),
        };
        fs.object_store.io_stats_incremental();
        let bad_err = bad_reader
            .read_cursor_text_page(13..19, projection.clone(), 16 << 20)
            .await
            .unwrap_err();
        assert!(bad_err.is_backpressure(), "{bad_err}");
        assert!(bad_err.to_string().contains("cannot bound"), "{bad_err}");
        assert_eq!(
            fs.object_store.io_stats_incremental().read_iops,
            2,
            "unsupported codec must fail on first slice read without halving retries"
        );
    }

    // Cancel an in-flight `read_cursor_text_page` at its first poll and verify all temporary leases release.
    {
        let mut fut = Box::pin(reader.read_cursor_text_page(25..40, projection, 16 << 20));
        let waker = futures::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(fut.as_mut().poll(&mut cx).is_pending());
    }
    for _ in 0..50 {
        if budget.live.load(Relaxed)
            == metadata_charge
                + (result.get_array_memory_size() as u64).min(budget.live.load(Relaxed))
        {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    let slice = result.slice(1, 1);
    drop(result);
    drop(reader);
    for _ in 0..50 {
        // Wait for any detached cancelled task to release; `slice` must still retain its decode lease.
        tokio::task::yield_now().await;
    }
    assert!(budget.live.load(Relaxed) > 0);
    drop(slice);
    for _ in 0..50 {
        if budget.live.load(Relaxed) == 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(budget.live.load(Relaxed), 0);
}

#[tokio::test]
async fn budgeted_cursor_text_whole_page_fullzip_sharded_admits_offsets() {
    use lance_io::scheduler::PayloadReadBudget;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    #[derive(Debug)]
    struct Budget {
        live: Arc<AtomicU64>,
        limit: AtomicU64,
    }

    struct Lease(Arc<AtomicU64>, u64);

    impl Drop for Lease {
        fn drop(&mut self) {
            self.0.fetch_sub(self.1, Relaxed);
        }
    }

    impl PayloadReadBudget for Budget {
        fn reserve(&self, bytes: u64) -> lance_core::Result<Box<dyn Send + Sync>> {
            self.live
                .fetch_update(Relaxed, Relaxed, |current| {
                    current
                        .checked_add(bytes)
                        .filter(|&next| next <= self.limit.load(Relaxed))
                })
                .map_err(|_| lance_core::Error::backpressure("test text budget exhausted"))?;
            Ok(Box::new(Lease(self.live.clone(), bytes)))
        }
    }

    async fn verify_sharded_fullzip(rows: usize, row_bytes: usize, inspection_bytes: u64) {
        let metadata = HashMap::from([
            (
                STRUCTURAL_ENCODING_META_KEY.into(),
                STRUCTURAL_ENCODING_FULLZIP.into(),
            ),
            (COMPRESSION_META_KEY.into(), "none".into()),
        ]);
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("text", DataType::Utf8, true).with_metadata(metadata),
        ]));
        let payload = "x".repeat(row_bytes);
        let text = StringArray::from_iter(
            (0..rows).map(|row| (row % 11 != 0).then(|| format!("{row:08}:{payload}"))),
        );
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(text)]).unwrap();
        let fs = FsFixture::default();
        let max_page = ((rows * (row_bytes + 32)) as u64)
            .saturating_mul(2)
            .max(16 << 20);
        let written = write_lance_file(
            RecordBatchIterator::new(vec![Ok(batch.clone())], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions {
                data_cache_bytes: Some(max_page),
                max_page_bytes: Some(max_page),
                ..Default::default()
            },
        )
        .await;
        let budget = Arc::new(Budget {
            live: Arc::new(AtomicU64::new(0)),
            limit: AtomicU64::new(inspection_bytes.saturating_mul(2)),
        });
        let scheduler = fs
            .scheduler
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                budget.clone(),
            )
            .await
            .unwrap();
        let reader = FileReader::try_open(
            scheduler,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let pages = &reader.metadata().column_infos[0].page_infos;
        assert_eq!(pages.len(), 1, "expected a single oversized FullZip page");
        assert_eq!(pages[0].buffer_offsets_and_sizes.len(), 2);
        let projection = ReaderProjection {
            schema: written.schema,
            column_indices: vec![0],
        };
        let metadata_charge = budget.live.load(Relaxed);
        let decoded = reader
            .read_cursor_text_page(0..rows as u64, projection, inspection_bytes)
            .await
            .unwrap();
        assert_eq!(decoded.num_rows(), rows);
        assert_eq!(decoded.column(0), batch.column(0));
        let slice = decoded.slice(1, 2);
        drop((decoded, reader));
        assert!(budget.live.load(Relaxed) > 0);
        drop(slice);
        for _ in 0..50 {
            if budget.live.load(Relaxed) == metadata_charge || budget.live.load(Relaxed) == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(budget.live.load(Relaxed), 0);
    }

    const CGROUP_CHILD_ENV: &str = "LANCE_TEST_CURSOR_TEXT_256M_CGROUP";
    if std::env::var_os(CGROUP_CHILD_ENV).is_some() {
        assert_eq!(
            lance_core::memory::cgroup_memory_limit_bytes(),
            Some(256 << 20),
            "expected child to run inside 256 MiB cgroup"
        );
        // 5 MiB plain text page under a 256 MiB cgroup: fits 32 MiB inspection
        // budget while exceeding the 4 MiB constrained FullZip shard threshold.
        verify_sharded_fullzip(96, 56 * 1024, 32 << 20).await;
        return;
    }

    // 1) Unconditional sharded whole-page FullZip (> 64 MiB uncapped split threshold) on all hosts.
    verify_sharded_fullzip(72, 1024 * 1024, 512 << 20).await;

    // 2) On Linux with user systemd cgroups available, also verify the exact 5 MiB page under 256 MiB cgroup.
    #[cfg(target_os = "linux")]
    if let Ok(probe) = std::process::Command::new("systemd-run")
        .args([
            "--user",
            "--wait",
            "--collect",
            "-p",
            "MemoryMax=268435456",
            "-p",
            "MemorySwapMax=0",
            "true",
        ])
        .output()
        && probe.status.success()
    {
        let child = std::process::Command::new("systemd-run")
            .args([
                "--user",
                "--wait",
                "--collect",
                "-p",
                "MemoryMax=268435456",
                "-p",
                "MemorySwapMax=0",
                &format!("--setenv={CGROUP_CHILD_ENV}=1"),
            ])
            .arg(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "reader::tests::budgeted_cursor_text_whole_page_fullzip_sharded_admits_offsets",
                "--nocapture",
            ])
            .output()
            .unwrap();
        assert!(
            child.status.success(),
            "256 MiB cgroup 5 MiB FullZip child failed: stdout={}\nstderr={}",
            String::from_utf8_lossy(&child.stdout),
            String::from_utf8_lossy(&child.stderr)
        );
    }
}

fn chunked_file_value_compression(
    encoding: &PageEncoding,
) -> &metadata::compressive_encoding::Compression {
    match encoding {
        PageEncoding::Planar(layout) => {
            use lance_encoding::format::pb23::value_plane::Codec;
            let Some(Codec::Chunked(values)) = layout
                .values
                .as_ref()
                .and_then(|plane| plane.codec.as_ref())
            else {
                panic!("expected planar chunked values in {layout:?}");
            };
            values
                .compression
                .as_ref()
                .unwrap()
                .compression
                .as_ref()
                .unwrap()
        }
        PageEncoding::Structural(layout) => {
            let Some(metadata::page_layout::Layout::MiniBlockLayout(layout)) =
                layout.layout.as_ref()
            else {
                panic!("expected structural mini-block values in {layout:?}");
            };
            layout
                .value_compression
                .as_ref()
                .unwrap()
                .compression
                .as_ref()
                .unwrap()
        }
        PageEncoding::Legacy(_) => panic!("expected mini-block values"),
    }
}

async fn read_integer_bitpacking_file(reader: &FileReader, params: ReadBatchParams) -> RecordBatch {
    let stream = reader
        .read_stream(params, 941, 2, FilterExpression::no_filter())
        .await
        .unwrap();
    let schema = stream.schema();
    concat_batches(&schema, &stream.try_collect::<Vec<_>>().await.unwrap()).unwrap()
}

#[tokio::test]
async fn test_integer_bitpacking_file_physical_types() {
    let narrow = || (0..283).map(|i| (i * 5 % 11) as i64 - 5);
    // High cardinality keeps the default writer from using dictionary indices for 32- and 64-bit values.
    let stride = || -141i64..142;
    let base = 1_700_000_000_000_000i64;
    let arrays: Vec<(&str, ArrayRef)> = vec![
        (
            "i8",
            Arc::new(Int8Array::from(
                narrow().map(|v| v as i8).collect::<Vec<_>>(),
            )),
        ),
        (
            "i16",
            Arc::new(Int16Array::from(
                narrow().map(|v| v as i16).collect::<Vec<_>>(),
            )),
        ),
        (
            "i32",
            Arc::new(Int32Array::from(
                stride().map(|v| v as i32).collect::<Vec<_>>(),
            )),
        ),
        (
            "i64",
            Arc::new(Int64Array::from(stride().collect::<Vec<_>>())),
        ),
        (
            "u8",
            Arc::new(UInt8Array::from(
                narrow().map(|v| (240 + v) as u8).collect::<Vec<_>>(),
            )),
        ),
        (
            "u16",
            Arc::new(UInt16Array::from(
                narrow().map(|v| (60_000 + v) as u16).collect::<Vec<_>>(),
            )),
        ),
        (
            "u32",
            Arc::new(UInt32Array::from(
                stride()
                    .map(|v| (3_000_000_000 + v) as u32)
                    .collect::<Vec<_>>(),
            )),
        ),
        (
            "u64",
            Arc::new(UInt64Array::from(
                stride().map(|v| (base + v) as u64).collect::<Vec<_>>(),
            )),
        ),
        (
            "date32",
            Arc::new(Date32Array::from(
                stride().map(|v| v as i32).collect::<Vec<_>>(),
            )),
        ),
        (
            "date64",
            Arc::new(Date64Array::from(
                stride().map(|v| 86_400_000 * v).collect::<Vec<_>>(),
            )),
        ),
        (
            "time32",
            Arc::new(Time32SecondArray::from(
                stride().map(|v| (40_000 + v) as i32).collect::<Vec<_>>(),
            )),
        ),
        (
            "time64",
            Arc::new(Time64NanosecondArray::from(
                stride().map(|v| 40_000_000_000 + v).collect::<Vec<_>>(),
            )),
        ),
        (
            "duration",
            Arc::new(DurationNanosecondArray::from(stride().collect::<Vec<_>>())),
        ),
        (
            "timestamp_ns",
            Arc::new(
                TimestampNanosecondArray::from(
                    stride().map(|v| base * 1000 + v).collect::<Vec<_>>(),
                )
                .with_timezone("UTC"),
            ),
        ),
        (
            "timestamp_us",
            Arc::new(TimestampMicrosecondArray::from(
                stride().map(|v| base + v).collect::<Vec<_>>(),
            )),
        ),
    ];
    let batch = RecordBatch::try_from_iter(arrays).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new([Ok(batch.clone())].into_iter(), batch.schema()),
        &fs,
        ConcreteFileVersion::V2_3,
        FileWriterOptions::default(),
    )
    .await;
    let reader = open_integer_bitpacking_file(&fs).await;
    for (column, field) in reader
        .metadata()
        .column_infos
        .iter()
        .zip(batch.schema().fields())
    {
        for page in column.page_infos.iter() {
            let metadata::compressive_encoding::Compression::IntegerBitpacking(desc) =
                chunked_file_value_compression(&page.encoding)
            else {
                panic!(
                    "{} did not select integer bitpacking: {:?}",
                    field.name(),
                    page.encoding
                );
            };
            assert_eq!(
                Some(desc.bits_per_value as usize / 8),
                field.data_type().primitive_width()
            );
        }
    }
    let actual = read_integer_bitpacking_file(&reader, ReadBatchParams::RangeFull).await;
    assert_eq!(actual.columns(), batch.columns());
}

#[rstest]
#[case::dense(false)]
#[case::sparse(true)]
#[tokio::test]
async fn test_integer_bitpacking_file_scan_range_take(#[case] sparse: bool) {
    use lance_encoding::format::pb23;
    let mut field = Field::new("id", DataType::Int64, true);
    if sparse {
        field = field.with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_SPARSE.to_string(),
        )]));
    }
    let schema = Arc::new(ArrowSchema::new(vec![field]));
    const BATCH_ROWS: usize = 2317;
    let batches = (0..3)
        .map(|batch_id| {
            let rows = batch_id * BATCH_ROWS..(batch_id + 1) * BATCH_ROWS;
            let validity = NullBuffer::from(rows.clone().map(|i| i % 113 != 0).collect::<Vec<_>>());
            let values = rows
                .map(|i| {
                    let value = 1_700_000_000_000i64 + i as i64 * 100 + (i % 7) as i64;
                    if i == 93 {
                        value.wrapping_add(i64::MIN)
                    } else {
                        value
                    }
                })
                .collect::<Vec<_>>();
            let array = Int64Array::new(values.into(), Some(validity));
            RecordBatch::try_new(schema.clone(), vec![Arc::new(array)]).unwrap()
        })
        .collect::<Vec<_>>();
    let expected = concat_batches(&schema, &batches).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        &fs,
        ConcreteFileVersion::V2_3,
        FileWriterOptions {
            data_cache_bytes: Some(1),
            ..Default::default()
        },
    )
    .await;
    let reader = open_integer_bitpacking_file(&fs).await;
    let file = fs.object_store.read_one_all(&fs.tmp_path).await.unwrap();
    let pages = &reader.metadata().column_infos[0].page_infos;
    assert_eq!(pages.len(), 3);
    let max_chunk_values = (*MAX_MINIBLOCK_VALUES).min(1024);
    for (index, page) in pages.iter().enumerate() {
        let PageEncoding::Planar(layout) = &page.encoding else {
            panic!("expected planar pages")
        };
        assert_eq!(layout.sparse().is_some(), sparse);
        assert!(matches!(
            chunked_file_value_compression(&page.encoding),
            metadata::compressive_encoding::Compression::IntegerBitpacking(_)
        ));
        let Some(pb23::value_plane::Codec::Chunked(values)) =
            layout.values.as_ref().unwrap().codec.as_ref()
        else {
            panic!()
        };
        assert_eq!(values.levels.is_some(), !sparse);

        let (offset, size) = page.buffer_offsets_and_sizes[0];
        let (words, remainder) = file[offset as usize..(offset + size) as usize].as_chunks::<4>();
        assert!(remainder.is_empty());
        let (last, nonfinal) = words.split_last().unwrap();
        let nulls = if sparse {
            expected
                .column(0)
                .slice(index * BATCH_ROWS, BATCH_ROWS)
                .null_count()
        } else {
            0
        };
        let mut remaining = (BATCH_ROWS - nulls) as u64;
        assert_eq!(values.num_items, remaining);
        for word in nonfinal {
            let count = 1_u64 << (u32::from_le_bytes(*word) & 15);
            assert!(
                count <= max_chunk_values,
                "chunk count {count} exceeds {max_chunk_values}"
            );
            remaining = remaining.checked_sub(count).unwrap();
        }
        assert_eq!(u32::from_le_bytes(*last) & 15, 0);
        assert!(
            (1..=max_chunk_values).contains(&remaining),
            "invalid tail count {remaining}"
        );
    }
    let all = read_integer_bitpacking_file(&reader, ReadBatchParams::RangeFull).await;
    assert_eq!(all.columns(), expected.columns());
    let selection = 1019..(BATCH_ROWS + 1072);
    let range =
        read_integer_bitpacking_file(&reader, ReadBatchParams::Range(selection.clone())).await;
    assert_eq!(
        range.columns(),
        expected.slice(selection.start, selection.len()).columns()
    );
    let points = UInt32Array::from(vec![0, 1, 93, 113, 513, 1023, 1024, 2316, 2317, 4471, 6950]);
    let taken =
        read_integer_bitpacking_file(&reader, ReadBatchParams::Indices(points.clone())).await;
    assert_eq!(
        taken.column(0),
        &arrow_select::take::take(expected.column(0), &points, None).unwrap()
    );

    // Split a scattered take across both chunk and page boundaries, with
    // multiple batch decodes in flight. Nulls must stay in selection order.
    let indices = UInt32Array::from_iter_values((0..all.num_rows() as u32).step_by(10));
    let tasks = reader
        .read_tasks(
            ReadBatchParams::Indices(indices.clone()),
            128,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let batches = collect_read_tasks(tasks, 8).await;
    assert_eq!(batches.len(), indices.len().div_ceil(128));
    assert_eq!(
        concat_batches(&all.schema(), &batches).unwrap(),
        arrow_select::take::take_record_batch(&all, &indices).unwrap()
    );
}

#[rstest]
#[case::single_page(ConcreteFileVersion::V2_2, 1)]
#[case::multiple_pages(ConcreteFileVersion::V2_3, 4)]
#[tokio::test]
async fn scattered_take_matches_arrow(#[case] version: ConcreteFileVersion, #[case] pages: usize) {
    const ROWS: usize = 65_536;
    const BATCH_SIZE: u32 = 4096;
    let rows = 0..ROWS as u32;
    let keys = Int8Array::from_iter_values(rows.clone().map(|i| (i % 3) as i8));
    let dictionary = DictionaryArray::<Int8Type>::new(
        keys,
        Arc::new(StringArray::from(vec!["one", "two", "three"])),
    );
    let packed = UInt32Array::from_iter_values(rows.clone());
    let nullable = UInt32Array::from_iter(rows.clone().map(|i| (i % 7 != 0).then_some(i)));
    let binary = BinaryArray::from_iter(rows.map(|i| (i % 13 != 0).then_some(i.to_le_bytes())));
    let batch = RecordBatch::try_from_iter([
        ("packed", Arc::new(packed) as ArrayRef),
        ("nullable", Arc::new(nullable) as ArrayRef),
        ("dictionary", Arc::new(dictionary) as ArrayRef),
        ("binary", Arc::new(binary) as ArrayRef),
    ])
    .unwrap();
    let fs = FsFixture::default();
    let page_rows = ROWS / pages;
    let batches = (0..pages).map(|i| Ok(batch.slice(i * page_rows, page_rows)));
    write_lance_file(
        RecordBatchIterator::new(batches, batch.schema()),
        &fs,
        version,
        FileWriterOptions {
            data_cache_bytes: Some(1),
            ..Default::default()
        },
    )
    .await;
    let reader = open_lance_file(&fs, Arc::default(), FileReaderOptions::default()).await;
    let packed_pages = &reader.metadata().column_infos[0].page_infos;
    assert_eq!(packed_pages.len(), pages);
    assert!(matches!(
        chunked_file_value_compression(&packed_pages[0].encoding),
        metadata::compressive_encoding::Compression::InlineBitpacking(_)
            | metadata::compressive_encoding::Compression::IntegerBitpacking(_)
    ));
    let all = read_integer_bitpacking_file(&reader, ReadBatchParams::RangeFull).await;
    assert_eq!(all.columns(), batch.columns());
    for stride in [100, 10] {
        let indices = UInt32Array::from_iter_values((0..ROWS as u32).step_by(stride));
        let tasks = reader
            .read_tasks(
                ReadBatchParams::Indices(indices.clone()),
                BATCH_SIZE,
                None,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let batches = collect_read_tasks(tasks, 4).await;
        if stride == 100 {
            assert_eq!(batches.len(), 1);
        } else {
            assert!(batches.len() > indices.len().div_ceil(BATCH_SIZE as usize));
        }
        assert!(batches.iter().all(|b| b.num_rows() <= BATCH_SIZE as usize));
        assert_eq!(
            concat_batches(&all.schema(), &batches).unwrap(),
            arrow_select::take::take_record_batch(&all, &indices).unwrap()
        );
    }
}

#[tokio::test]
async fn test_v2_0_dictionary_nulls_stay_in_indices() {
    // 2.0 files store null rows as a null dictionary value. Reads must return them as
    // null indices over the written values: pandas cannot convert null categories.
    let values = StringArray::from(vec!["a", "b"]);
    let keys = Int8Array::from(vec![Some(0), Some(1), None, Some(0), None]);
    let dictionary = DictionaryArray::<Int8Type>::new(keys, Arc::new(values.clone()));
    let batch =
        RecordBatch::try_from_iter([("c", Arc::new(dictionary.clone()) as ArrayRef)]).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fs,
        ConcreteFileVersion::V2_0,
        FileWriterOptions::default(),
    )
    .await;
    let reader = open_lance_file(&fs, Arc::default(), FileReaderOptions::default()).await;

    let scanned = reader
        .read_stream(
            ReadBatchParams::RangeFull,
            1024,
            16,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let take = UInt32Array::from(vec![1, 2, 4]);
    let tasks = reader
        .read_tasks(
            ReadBatchParams::Indices(take.clone()),
            1024,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let taken = collect_read_tasks(tasks, 1).await;
    let expected_take = arrow_select::take::take(&dictionary, &take, None).unwrap();

    for (read, expected) in [
        (&scanned, &dictionary as &dyn Array),
        (&taken, expected_take.as_ref()),
    ] {
        assert_eq!(read.len(), 1);
        let column = read[0].column(0);
        assert_eq!(column.as_ref(), expected);
        let column = column.as_dictionary::<Int8Type>();
        assert_eq!(column.values().as_ref(), &values as &dyn Array);
        assert_eq!(column.keys().nulls(), expected.logical_nulls().as_ref());
    }
}

#[tokio::test]
async fn test_integer_bitpacking_file_selection_accounts_for_levels() {
    // The 19 values span 44 bits. With no levels, the Flat and FOR chunk data
    // both round up to 192 bytes. With definition levels, Flat needs 256
    // bytes while FOR still fits in 192.
    let extreme = (1i64 << 43) - 1;
    let values = Int64Array::from(
        (0..19)
            .map(|row| match row {
                1 => Some(-extreme),
                2 => Some(extreme),
                // Keep the definition stream large enough to cross a buffer boundary.
                row if row > 3 && row % 2 == 0 => None,
                _ => Some(i64::from(row)),
            })
            .collect::<Vec<_>>(),
    );
    let batch = RecordBatch::try_from_iter([("id", Arc::new(values) as ArrayRef)]).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new([Ok(batch.clone())].into_iter(), batch.schema()),
        &fs,
        ConcreteFileVersion::V2_3,
        FileWriterOptions::default(),
    )
    .await;
    let reader = open_integer_bitpacking_file(&fs).await;
    let page = &reader.metadata().column_infos[0].page_infos[0];
    assert!(
        matches!(
            chunked_file_value_compression(&page.encoding),
            metadata::compressive_encoding::Compression::IntegerBitpacking(_)
        ),
        "unexpected page encoding {:?}",
        page.encoding
    );
    assert_eq!(page.buffer_offsets_and_sizes[1].1.next_multiple_of(64), 192);
    let actual = read_integer_bitpacking_file(&reader, ReadBatchParams::RangeFull).await;
    assert_eq!(actual.columns(), batch.columns());
}

#[rstest]
#[case::full_width(ConcreteFileVersion::V2_3, "random", None, "flat")]
#[case::existing_bitpacking(ConcreteFileVersion::V2_3, "narrow", None, "inline")]
#[case::explicit_none(ConcreteFileVersion::V2_3, "stride", Some("none"), "flat")]
// Integer bitpacking stores a constant stride in a few bytes per chunk,
// well below what zstd produces for the same page.
#[case::explicit_zstd(ConcreteFileVersion::V2_3, "stride", Some("zstd"), "integer")]
#[case::v2_0(ConcreteFileVersion::V2_0, "stride", None, "legacy")]
#[case::v2_1(ConcreteFileVersion::V2_1, "stride", None, "inline")]
#[case::v2_2(ConcreteFileVersion::V2_2, "stride", None, "inline")]
#[tokio::test]
async fn test_integer_bitpacking_file_fallback(
    #[case] version: ConcreteFileVersion,
    #[case] workload: &str,
    #[case] compression: Option<&str>,
    #[case] expected_codec: &str,
) {
    use metadata::compressive_encoding::Compression;
    let mut state = 0x432f_27b0_d619_50bau64;
    let values = (0..2048)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            match workload {
                "random" => state,
                "narrow" => state & 2047,
                "stride" => 1_700_000_000_000_000 + 177 * i,
                _ => unreachable!(),
            }
        })
        .collect::<Vec<_>>();
    let mut field = Field::new("values", DataType::UInt64, false);
    if let Some(compression) = compression {
        field = field.with_metadata(HashMap::from([(
            lance_encoding::constants::COMPRESSION_META_KEY.to_string(),
            compression.to_string(),
        )]));
    }
    let schema = Arc::new(ArrowSchema::new(vec![field]));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(UInt64Array::from(values))]).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new([Ok(batch.clone())].into_iter(), schema),
        &fs,
        version,
        FileWriterOptions::default(),
    )
    .await;
    let reader = open_integer_bitpacking_file(&fs).await;
    assert_eq!(reader.metadata().version, version);
    for page in reader.metadata().column_infos[0].page_infos.iter() {
        let actual_codec = if matches!(page.encoding, PageEncoding::Legacy(_)) {
            "legacy"
        } else {
            match chunked_file_value_compression(&page.encoding) {
                Compression::Flat(_) => "flat",
                Compression::InlineBitpacking(_) => "inline",
                Compression::General(_) => "general",
                Compression::IntegerBitpacking(_) => "integer",
                other => panic!("unexpected compression {other:?}"),
            }
        };
        assert_eq!(actual_codec, expected_codec);
    }
    let actual = read_integer_bitpacking_file(&reader, ReadBatchParams::RangeFull).await;
    assert_eq!(actual.columns(), batch.columns());
}

fn footer_version(bytes: &[u8]) -> (u16, u16) {
    let version_start = bytes.len() - 8;
    (
        u16::from_le_bytes([bytes[version_start], bytes[version_start + 1]]),
        u16::from_le_bytes([bytes[version_start + 2], bytes[version_start + 3]]),
    )
}

#[rstest]
#[tokio::test]
async fn repeated_variable_values_across_pages(
    #[values(
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Binary,
        DataType::LargeBinary
    )]
    data_type: DataType,
) {
    let batches = (0..4)
        .map(|page| {
            let values = StringArray::from_iter((0..128).map(|row| {
                if row % 13 == 0 {
                    return None;
                }
                Some(match page {
                    0 => "left".to_owned(),
                    1 if row % 2 == 0 => String::new(),
                    1 => "dictionary entry β".to_owned(),
                    2 => "right".to_owned(),
                    _ => format!("unique value {row}"),
                })
            }));
            let array = arrow_cast::cast(&values, &data_type).unwrap();
            RecordBatch::try_from_iter([("payload", array)]).unwrap()
        })
        .collect::<Vec<_>>();
    let schema = batches[0].schema();
    let expected = concat_batches(&schema, &batches).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        &fs,
        ConcreteFileVersion::V2_2,
        FileWriterOptions {
            data_cache_bytes: Some(1),
            ..Default::default()
        },
    )
    .await;
    let reader = FileReader::try_open(
        fs.scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let pages = &reader.metadata().column_infos[0].page_infos;
    assert_eq!(pages.len(), 4);
    let layouts = pages
        .iter()
        .map(|page| match &page.encoding {
            PageEncoding::Structural(layout) => layout.layout.as_ref().unwrap(),
            other => panic!("unexpected page encoding: {other:?}"),
        })
        .collect::<Vec<_>>();
    assert!(matches!(layouts[0], Layout::ConstantLayout(_)));
    assert!(matches!(layouts[1], Layout::MiniBlockLayout(layout) if layout.dictionary.is_some()));
    assert!(matches!(layouts[2], Layout::ConstantLayout(_)));
    assert!(matches!(layouts[3], Layout::MiniBlockLayout(layout) if layout.dictionary.is_none()));

    // The first read bridges three pages. The second reaches a page without
    // a direct decode plan and must preserve the already prepared dictionary.
    for end in [350, 500] {
        let range = 64..end;
        let batch = reader
            .read_stream(
                ReadBatchParams::Range(range.clone()),
                range.len() as u32,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(
            batch[0].column(0),
            expected.slice(range.start, range.len()).column(0)
        );
    }
}

#[tokio::test]
async fn constant_list_leaves_across_pages() {
    let batches = ["", "β"].map(|scalar| {
        let mut list = ListBuilder::new(StringBuilder::new());
        list.append(false);
        list.append(true);
        list.values().append_value(scalar);
        list.values().append_null();
        list.values().append_value(scalar);
        list.append(true);
        RecordBatch::try_from_iter([("payload", Arc::new(list.finish()) as _)]).unwrap()
    });
    let schema = batches[0].schema();
    let expected = concat_batches(&schema, &batches).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        &fs,
        ConcreteFileVersion::V2_2,
        FileWriterOptions {
            data_cache_bytes: Some(1),
            ..Default::default()
        },
    )
    .await;
    let batches = crate::testing::read_lance_file(
        &fs,
        Arc::<DecoderPlugins>::default(),
        FilterExpression::no_filter(),
    )
    .await;
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].column(0), expected.column(0));
}

#[rstest]
#[tokio::test]
async fn test_list_structure_multiple_pages_omit_payload(
    #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)] version: ConcreteFileVersion,
    #[values(
        lance_encoding::decoder::ListReadMode::Length,
        lance_encoding::decoder::ListReadMode::NonEmpty
    )]
    mode: lance_encoding::decoder::ListReadMode,
) {
    let payloads = (1..=3)
        .map(|seed| {
            let mut state = seed * 0x9E37_79B9_u64;
            (0..4096)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state as u8
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let item = Arc::new(Field::new("item", DataType::LargeBinary, true));
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "images",
        DataType::List(item.clone()),
        true,
    )]));
    let batches = payloads
        .iter()
        .map(|payload| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(ListArray::new(
                    item.clone(),
                    OffsetBuffer::new(vec![0_i32, 1].into()),
                    Arc::new(arrow_array::LargeBinaryArray::from_iter_values([payload])),
                    None,
                )) as arrow_array::ArrayRef],
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let fs = FsFixture::default();
    let written = write_lance_file(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        &fs,
        version,
        FileWriterOptions {
            data_cache_bytes: Some(1),
            max_page_bytes: Some(4096),
            ..Default::default()
        },
    )
    .await;
    let raw = fs.object_store.read_one_all(&fs.tmp_path).await.unwrap();
    let payload_ranges = payloads
        .iter()
        .map(|payload| {
            let start = raw
                .windows(payload.len())
                .position(|bytes| bytes == payload)
                .expect("inline uncompressed fixture payload");
            start as u64..(start + payload.len()) as u64
        })
        .collect::<Vec<_>>();
    fs.object_store.io_stats_incremental();
    let scheduler = fs
        .scheduler
        .open_reader(fs.object_store.open(&fs.tmp_path).await.unwrap().into());
    let field_id = written.schema.field("images").unwrap().id;
    let cache = test_cache();
    let options = FileReaderOptions {
        decoder_config: DecoderConfig {
            list_structure: Arc::new(BTreeMap::from([(field_id, mode)])),
            cache_repetition_index: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let reader = FileReader::try_open(
        scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &cache,
        options,
    )
    .await
    .unwrap();
    assert!(
        reader.metadata().column_infos[0].page_infos.len() >= 2,
        "must exercise initialization across page gaps"
    );
    let batches = reader
        .read_stream(
            lance_io::ReadBatchParams::RangeFull,
            1,
            2,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
    for batch in batches {
        assert_eq!(batch.column(0).as_list::<i32>().value_length(0), 1);
    }
    let stats = fs.object_store.io_stats_incremental();
    assert!(stats.read_iops > 0);
    for request in stats.requests {
        if let Some(range) = request.range {
            assert!(
                !payload_ranges
                    .iter()
                    .any(|payload| range.start < payload.end && payload.start < range.end),
                "metadata initialization or data read crossed a payload: {range:?}"
            );
        } else {
            assert_eq!(request.method, "head");
        }
    }
    let cached_batches = reader
        .read_stream(
            lance_io::ReadBatchParams::RangeFull,
            1,
            2,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(
        cached_batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        3
    );
    assert_eq!(
        fs.object_store.io_stats_incremental().read_iops,
        0,
        "repeated structural reads should reuse cached metadata without retaining payloads"
    );
}

#[rstest]
#[tokio::test]
async fn test_list_structure_long_rows(
    #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)] version: ConcreteFileVersion,
    #[values(false, true)] nested_struct: bool,
    #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)] structural_encoding: &str,
) {
    // The middle list crosses chunk boundaries. Unique fixed-width payloads
    // also exercise omission without relying on binary length headers.
    let mut state = 0x9E37_79B9_u64;
    let payloads = (0..3000)
        .map(|_| {
            (0..32)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state as u8
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let leaf_field = Arc::new(Field::new("item", DataType::FixedSizeBinary(32), false));
    let leaf: arrow_array::ArrayRef =
        Arc::new(arrow_array::FixedSizeBinaryArray::try_from_iter(payloads.iter()).unwrap());
    let (field, values): (_, arrow_array::ArrayRef) = if nested_struct {
        let fields: Fields = vec![leaf_field].into();
        (
            Arc::new(Field::new("item", DataType::Struct(fields.clone()), false)),
            Arc::new(arrow_array::StructArray::new(fields, vec![leaf], None)),
        )
    } else {
        (leaf_field, leaf)
    };
    let lists = Arc::new(ListArray::new(
        field,
        OffsetBuffer::new(vec![0_i32, 0, 1, 2050, 2050, 2700, 3000].into()),
        values,
        Some(NullBuffer::from(vec![false, true, true, true, true, true])),
    ));
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("items", lists.data_type().clone(), true).with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            structural_encoding.to_string(),
        )])),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![lists]).unwrap();
    let fs = FsFixture::default();
    let written = write_lance_file(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &fs,
        version,
        FileWriterOptions::default(),
    )
    .await;
    let raw = fs.object_store.read_one_all(&fs.tmp_path).await.unwrap();
    let payload_ranges = [0, 1024, 2999].map(|index| {
        let start = raw
            .windows(32)
            .position(|bytes| bytes == payloads[index])
            .unwrap();
        start as u64..(start + 32) as u64
    });
    fs.object_store.io_stats_incremental();
    let scheduler = fs
        .scheduler
        .open_reader(fs.object_store.open(&fs.tmp_path).await.unwrap().into());
    let options = FileReaderOptions {
        decoder_config: DecoderConfig {
            list_structure: Arc::new(BTreeMap::from([(
                written.schema.field("items").unwrap().id,
                lance_encoding::decoder::ListReadMode::Length,
            )])),
            ..Default::default()
        },
        ..Default::default()
    };
    let reader = FileReader::try_open(
        scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        options,
    )
    .await
    .unwrap();
    for page in reader.metadata().column_infos[0].page_infos.iter() {
        let layout = match &page.encoding {
            PageEncoding::Structural(layout) => layout.as_ref().clone(),
            PageEncoding::Planar(layout) => layout.dense_execution_layout().unwrap(),
            PageEncoding::Legacy(_) => panic!("expected current-format fixture"),
        };
        assert!(
            matches!(
                (structural_encoding, layout.layout),
                (
                    STRUCTURAL_ENCODING_FULLZIP,
                    Some(metadata::page_layout::Layout::FullZipLayout(_))
                ) | (
                    STRUCTURAL_ENCODING_MINIBLOCK,
                    Some(metadata::page_layout::Layout::MiniBlockLayout(_))
                )
            ),
            "fixture must exercise the requested page encoding"
        );
    }
    for indices in [vec![0, 2, 3, 5], vec![1, 2, 4]] {
        let batches = reader
            .read_stream(
                lance_io::ReadBatchParams::Indices(UInt32Array::from(indices.clone())),
                1,
                2,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let actual = batches
            .iter()
            .flat_map(|batch| {
                let lists = batch.column(0).as_list::<i32>();
                (0..lists.len())
                    .map(|row| lists.is_valid(row).then(|| lists.value_length(row)))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let lengths = [None, Some(1), Some(2049), Some(0), Some(650), Some(300)];
        assert_eq!(
            actual,
            indices
                .iter()
                .map(|i| lengths[*i as usize])
                .collect::<Vec<_>>()
        );
    }
    let stats = fs.object_store.io_stats_incremental();
    assert!(stats.read_iops > 0);
    for request in stats.requests {
        if let Some(range) = request.range {
            assert!(
                !payload_ranges
                    .iter()
                    .any(|payload| { range.start < payload.end && payload.start < range.end }),
                "selected list read fixed-width payload: {range:?}"
            );
        } else {
            assert_eq!(request.method, "head");
        }
    }
}

/// A nullable list of nullable lists whose inner list is long enough to cross chunks.
pub(super) fn dense_repetition_index_batch(long_list_len: i32) -> RecordBatch {
    let metadata = HashMap::from([
        (
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            STRUCTURAL_ENCODING_MINIBLOCK.to_owned(),
        ),
        ("lance-encoding:compression".to_owned(), "none".to_owned()),
    ]);
    let values = Int32Array::from_iter((0..long_list_len + 6).map(|i| (i % 41 != 0).then_some(i)));
    let inner = ListArray::new(
        Arc::new(Field::new("item", DataType::Int32, true).with_metadata(metadata.clone())),
        OffsetBuffer::new(
            vec![
                0,
                0,
                2,
                long_list_len + 2,
                long_list_len + 2,
                long_list_len + 3,
                long_list_len + 6,
            ]
            .into(),
        ),
        Arc::new(values),
        Some(NullBuffer::from(vec![false, true, true, true, true, true])),
    );
    let inner_field = Arc::new(Field::new("item", inner.data_type().clone(), true));
    let lists = ListArray::new(
        inner_field,
        OffsetBuffer::new(vec![0, 0, 1, 2, 4, 4, 5, 6].into()),
        Arc::new(inner),
        Some(NullBuffer::from(vec![
            false, true, true, true, true, true, true,
        ])),
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("lists", lists.data_type().clone(), true).with_metadata(metadata),
    ]));
    RecordBatch::try_new(schema, vec![Arc::new(lists)]).unwrap()
}

#[rstest]
#[case::flat_fallback(ConcreteFileVersion::V2_3, 2201, false)]
#[case::packed(ConcreteFileVersion::V2_3, 19003, true)]
#[case::stable_v2_1(ConcreteFileVersion::V2_1, 19003, false)]
#[case::stable_v2_2(ConcreteFileVersion::V2_2, 19003, false)]
#[tokio::test]
async fn test_dense_repetition_index_nested_file_reads(
    #[case] version: ConcreteFileVersion,
    #[case] long_list_len: i32,
    #[case] is_packed: bool,
) {
    let batch = dense_repetition_index_batch(long_list_len);
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fs,
        version,
        FileWriterOptions::default(),
    )
    .await;
    let reader = FileReader::try_open(
        fs.scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let pages = &reader.metadata().column_infos[0].page_infos;
    assert_eq!(pages.len(), 1);
    let page = &pages[0];
    let chunk_word_bytes = if version == ConcreteFileVersion::V2_1 {
        2
    } else {
        4
    };
    let num_chunks = page.buffer_offsets_and_sizes[0].1 / chunk_word_bytes;
    assert!(num_chunks > 1, "the long list must cross chunks");
    let index_size = page.buffer_offsets_and_sizes[2].1;
    match &page.encoding {
        PageEncoding::Planar(layout) => {
            let Some(pb23::value_plane::Codec::Chunked(chunked)) =
                layout.values.as_ref().unwrap().codec.as_ref()
            else {
                panic!("expected Dense MiniBlock");
            };
            let levels = chunked.levels.as_ref().unwrap();
            assert_eq!(levels.repetition_index_depth, 1);
            assert_eq!(levels.repetition_index.is_some(), is_packed);
            let execution = layout.dense_execution_layout().unwrap();
            let Some(metadata::page_layout::Layout::MiniBlockLayout(miniblock)) = execution.layout
            else {
                panic!("expected dense MiniBlock execution metadata");
            };
            assert_eq!(
                miniblock.repetition_index.as_deref(),
                levels.repetition_index.as_ref()
            );
        }
        PageEncoding::Structural(layout) => {
            let Some(metadata::page_layout::Layout::MiniBlockLayout(levels)) =
                layout.layout.as_ref()
            else {
                panic!("expected stable MiniBlock");
            };
            assert_eq!(levels.repetition_index_depth, 1);
            assert!(levels.repetition_index.is_none());
        }
        _ => panic!("expected a mini-block page"),
    }
    if is_packed {
        assert!((1..num_chunks * 16).contains(&index_size));
    } else {
        assert_eq!(index_size, num_chunks * 16);
    }

    // The long list at row 3 crosses both trailer and preamble boundaries.
    // Range and take must preserve its contents, null inner lists and empty lists.
    let indices = arrow_array::PrimitiveArray::<UInt32Type>::from(vec![0, 1, 3, 4, 6]);
    for (selection, expected) in [
        (ReadBatchParams::RangeFull, batch.clone()),
        (ReadBatchParams::Range(3..5), batch.slice(3, 2)),
        (
            ReadBatchParams::Indices(indices.clone()),
            arrow_select::take::take_record_batch(&batch, &indices).unwrap(),
        ),
    ] {
        let actual = reader
            .read_stream(selection, 2, 2, FilterExpression::no_filter())
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(
            &concat_batches(&actual[0].schema(), &actual).unwrap()["lists"],
            &expected["lists"]
        );
    }
}

/// Corrupts the flat repetition index of a written file in place and reopens it.
///
/// Patching the on-disk bytes keeps the real page layout, buffer alignment and file
/// size, so the reader is exercised against a file a writer could have produced.
async fn read_corrupt_flat_index_file(
    corrupt_index: impl FnOnce(&mut Vec<u64>, u64),
) -> lance_core::Error {
    let batch = dense_repetition_index_batch(2201);
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fs,
        ConcreteFileVersion::V2_3,
        FileWriterOptions::default(),
    )
    .await;
    let reader = FileReader::try_open(
        fs.scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let pages = &reader.metadata().column_infos[0].page_infos;
    assert_eq!(pages.len(), 1);
    let page = &pages[0];
    let PageEncoding::Planar(layout) = &page.encoding else {
        panic!("expected Planar metadata");
    };
    let Some(pb23::value_plane::Codec::Chunked(values)) =
        layout.values.as_ref().unwrap().codec.as_ref()
    else {
        panic!("expected dense MiniBlock metadata");
    };
    let levels = values.levels.as_ref().unwrap();
    assert_eq!(levels.repetition_index_depth, 1);
    // The fixture keeps the flat u64 index, so its stride is depth + 1.
    assert!(levels.repetition_index.is_none());
    assert!(values.dictionary.is_none());
    let buffers = &page.buffer_offsets_and_sizes;
    let num_chunks = buffers[0].1 / 4;
    let (index_start, index_bytes) = buffers[2];
    assert!(num_chunks >= 2);
    assert_eq!(index_bytes, num_chunks * 16);

    let mut file = fs
        .object_store
        .read_one_all(&fs.tmp_path)
        .await
        .unwrap()
        .to_vec();
    let mut words = file[index_start as usize..(index_start + index_bytes) as usize]
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(u64::from_le_bytes)
        .collect::<Vec<_>>();
    corrupt_index(&mut words, page.num_rows);
    for (position, word) in words.iter().enumerate() {
        let offset = index_start as usize + position * 8;
        file[offset..offset + 8].copy_from_slice(&word.to_le_bytes());
    }
    fs.object_store
        .put(&fs.tmp_path, &Bytes::from(file))
        .await
        .unwrap();

    let reader = FileReader::try_open(
        fs.scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    async {
        reader
            .read_stream(
                ReadBatchParams::RangeFull,
                8,
                1,
                FilterExpression::no_filter(),
            )
            .await?
            .try_collect::<Vec<_>>()
            .await
    }
    .await
    .expect_err("a corrupt flat repetition index must fail")
}

#[rstest]
#[case::zero_row_chunk(
    |words: &mut Vec<u64>, _| {
        words.fill(0);
        words[0] = 1;
    },
    "invalid row mapping for chunk 1"
)]
#[case::row_end_overflow(
    |words: &mut Vec<u64>, _| {
        words.fill(0);
        words[..2].copy_from_slice(&[u64::MAX, 1]);
    },
    "invalid row mapping for chunk 0"
)]
#[case::prefix_overflow(
    |words: &mut Vec<u64>, _| {
        words.fill(0);
        words[0] = 1;
        words[2] = u64::MAX;
    },
    "invalid row mapping for chunk 1"
)]
#[case::preamble_underflow(
    |words: &mut Vec<u64>, _| {
        words.fill(0);
        words[1] = 1;
    },
    "invalid row mapping for chunk 1"
)]
#[case::final_trailer(
    |words: &mut Vec<u64>, rows| {
        // Every chunk continues the previous list, so every chunk still starts a
        // row, but the page ends inside a list instead of on a row boundary.
        words.fill(0);
        for word in words.chunks_mut(2) {
            word[1] = 1;
        }
        words[0] = rows - 1;
    },
    "final trailer=true"
)]
#[tokio::test]
async fn test_dense_repetition_index_rejects_corrupt_flat_index(
    #[case] corrupt_index: fn(&mut Vec<u64>, u64),
    #[case] expected_error: &str,
) {
    let error = read_corrupt_flat_index_file(corrupt_index).await;
    assert!(
        matches!(error, lance_core::Error::CorruptFile { .. }),
        "{error}"
    );
    assert!(error.to_string().contains(expected_error), "{error}");
}

#[rstest]
#[case::dictionary(true)]
#[case::max_levels_with_empty_lists(false)]
#[tokio::test]
async fn test_dense_repetition_index_metadata_only(#[case] has_dictionary: bool) {
    let (num_rows, offsets, values): (_, _, arrow_array::ArrayRef) = if has_dictionary {
        let num_rows = 8192;
        let values = StringArray::from_iter_values(
            (0..num_rows).map(|i| ["spring", "summer", "autumn", "winter"][i as usize % 4]),
        );
        (
            num_rows,
            (0..=num_rows).collect::<Vec<_>>(),
            Arc::new(values),
        )
    } else {
        // Every row contributes a repetition level, even empty lists. Two
        // different values keep the page on the dense value path.
        let num_rows = i32::from(u16::MAX);
        let mut offsets = vec![0; (num_rows - 1) as usize];
        offsets.extend([1, 2]);
        (num_rows, offsets, Arc::new(Int32Array::from(vec![7, 13])))
    };
    let field = Arc::new(Field::new("item", values.data_type().clone(), false));
    let lists = ListArray::new(field, OffsetBuffer::new(offsets.into()), values, None);
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("lists", lists.data_type().clone(), false).with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            STRUCTURAL_ENCODING_MINIBLOCK.to_owned(),
        )])),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(lists)]).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new([Ok(batch.clone())], schema),
        &fs,
        ConcreteFileVersion::V2_3,
        FileWriterOptions::default(),
    )
    .await;
    // Use the normal local reader directly so a small fixture does not
    // arrive in its entirety during file open.
    let scheduler = fs
        .scheduler
        .open_reader(fs.object_store.open(&fs.tmp_path).await.unwrap().into());
    let reader = FileReader::try_open(
        scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let pages = &reader.metadata().column_infos[0].page_infos;
    assert_eq!(pages.len(), 1);
    let page = &pages[0];
    let PageEncoding::Planar(layout) = &page.encoding else {
        panic!("expected Planar");
    };
    let Some(pb23::value_plane::Codec::Chunked(chunked)) =
        layout.values.as_ref().unwrap().codec.as_ref()
    else {
        panic!("expected Dense MiniBlock");
    };
    let levels = chunked.levels.as_ref().unwrap();
    assert_eq!(chunked.dictionary.is_some(), has_dictionary);
    assert_eq!(levels.repetition_index_depth, 1);
    let num_chunks = page.buffer_offsets_and_sizes[0].1 / 4;
    if has_dictionary {
        assert!(num_chunks > 1);
        assert!(page.buffer_offsets_and_sizes[2].1 > 0);
    } else {
        assert_eq!(num_chunks, 1);
    }
    let Some(Compression::Constant(constant)) = levels
        .repetition_index
        .as_ref()
        .unwrap()
        .compression
        .as_ref()
    else {
        panic!("expected metadata-only Constant");
    };
    let expected = (num_rows as u32 / num_chunks as u32).to_le_bytes();
    assert_eq!(constant.value.as_deref().unwrap(), expected);
    let index_ordinal = 2 + usize::from(has_dictionary);
    assert_eq!(page.buffer_offsets_and_sizes.len(), index_ordinal + 1);
    assert_eq!(page.buffer_offsets_and_sizes[index_ordinal].1, 0);

    fs.object_store.io_stats_incremental();
    let start = num_rows as usize - 3;
    let actual = reader
        .read_stream(
            ReadBatchParams::Range(start..num_rows as usize),
            3,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(&actual[0]["lists"], &batch.slice(start, 3)["lists"]);
    let stats = fs.object_store.io_stats_incremental();
    let reads_buffer = |ordinal: usize| {
        let (offset, size) = page.buffer_offsets_and_sizes[ordinal];
        stats.requests.iter().any(|request| {
            request
                .range
                .as_ref()
                .is_some_and(|range| range.start <= offset && offset + size <= range.end)
        })
    };
    assert!(reads_buffer(0), "cold read must initialize chunk metadata");
    if has_dictionary {
        assert!(reads_buffer(2), "cold read must initialize the dictionary");
    }
    assert!(
        stats
            .requests
            .iter()
            .all(|req| req.range.as_ref().is_none_or(|r| !r.is_empty()))
    );
}

#[rstest]
#[tokio::test]
async fn test_fsl_struct_with_list_first_roundtrip(
    #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)] version: ConcreteFileVersion,
    #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)] structural_encoding: &str,
) {
    // The struct retains its first child's repdef, so a list must come before
    // the primitive sibling to reach fixed-size-list decimation with repetition levels.
    let struct_fields = Fields::from(vec![
        Field::new(
            "values",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
        Field::new("id", DataType::Int32, false),
    ]);
    let data_type = DataType::FixedSizeList(
        Arc::new(Field::new("item", DataType::Struct(struct_fields), true)),
        2,
    );
    let data = gen_batch()
        .col(
            "items",
            array::rand_type(&data_type).with_metadata(HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                structural_encoding.to_string(),
            )])),
        )
        .into_reader_rows(RowCount::from(8), BatchCount::from(1));
    let fs = FsFixture::default();
    let written = write_lance_file(data, &fs, version, FileWriterOptions::default()).await;

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let actual = reader
        .read_stream(
            lance_io::ReadBatchParams::RangeFull,
            8,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let actual = concat_batches(&actual[0].schema(), &actual).unwrap();
    let expected = concat_batches(&written.data[0].schema(), &written.data).unwrap();
    assert_eq!(actual.column(0).to_data(), expected.column(0).to_data());
}

#[rstest::rstest]
#[case("nullable")]
#[case("rle")]
#[case("dictionary")]
#[case("binary_range")]
#[case("binary_delta")]
#[case("vector_dictionary")]
#[case("tensor_zstd")]
#[case("tensor_axis-on_zstd")]
#[case("tensor_axis-auto_zstd")]
#[case("tensor_axis-off_zstd")]
#[case("tensor_axis-auto_dense_lz4")]
#[case("tensor_axis-auto_noise_zstd")]
#[case("tensor_axis-auto_noise_dense_lz4")]
#[tokio::test]
async fn sparse_file_writer_reader_scan_range_and_take_roundtrip(#[case] kind: &str) {
    let fs = FsFixture::default();
    let sparse_metadata = HashMap::from([(
        STRUCTURAL_ENCODING_META_KEY.to_string(),
        STRUCTURAL_ENCODING_SPARSE.to_string(),
    )]);
    let value_field =
        Field::new("values", DataType::Int32, true).with_metadata(sparse_metadata.clone());
    let item_field = Arc::new(Field::new("item", DataType::Int32, true));
    let list_field = Field::new("items", DataType::List(item_field.clone()), true)
        .with_metadata(sparse_metadata);
    let arrow_schema = Arc::new(ArrowSchema::new(vec![value_field, list_field]));
    let list = ListArray::try_new(
        item_field,
        OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2, 2, 2, 3, 3, 5])),
        Arc::new(Int32Array::from(vec![
            Some(1),
            None,
            Some(3),
            Some(4),
            Some(5),
        ])),
        Some(NullBuffer::from(vec![true, false, true, true, true, true])),
    )
    .unwrap();
    let mut batch = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![
                Some(10),
                None,
                Some(30),
                Some(40),
                None,
                Some(60),
            ])),
            Arc::new(list),
        ],
    )
    .unwrap();
    if matches!(kind, "rle" | "dictionary") {
        let counts = (0..2048).map(|i| {
            if kind == "rle" {
                i / 128 + 1
            } else {
                [1, 31, 127][i % 3]
            }
        });
        let mut offsets = vec![0_i32];
        for count in counts {
            offsets.push(offsets.last().unwrap() + count as i32);
        }
        let values = Int32Array::from_iter_values(0..*offsets.last().unwrap());
        let list = ListArray::try_new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            OffsetBuffer::new(ScalarBuffer::from(offsets)),
            Arc::new(values),
            None,
        )
        .unwrap();
        batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..2048)),
                Arc::new(list),
            ],
        )
        .unwrap();
    }
    if kind.starts_with("binary_") {
        let metadata = HashMap::from([
            (
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            ),
            ("lance-encoding:compression".to_string(), "none".to_string()),
            (
                "lance-encoding:dict-divisor".to_string(),
                "100000".to_string(),
            ),
        ]);
        let values = Arc::new(StringArray::from_iter_values((0..2048).map(|i| {
            let len = if kind == "binary_range" {
                8
            } else {
                [4, 10, 5, 8][i % 4]
            };
            char::from(b'a' + (i % 26) as u8).to_string().repeat(len)
        })));
        let item =
            Arc::new(Field::new("item", DataType::Utf8, true).with_metadata(metadata.clone()));
        let lists = ListArray::try_new(
            item.clone(),
            OffsetBuffer::new(ScalarBuffer::from((0..=2048).collect::<Vec<i32>>())),
            values.clone(),
            None,
        )
        .unwrap();
        batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                Field::new("values", DataType::Utf8, true).with_metadata(metadata.clone()),
                Field::new("items", DataType::List(item), true).with_metadata(metadata),
            ])),
            vec![values, Arc::new(lists)],
        )
        .unwrap();
    }
    if kind == "vector_dictionary" || kind.starts_with("tensor_") {
        let rows = if kind.starts_with("tensor_") {
            32
        } else {
            2048
        };
        let mut vectors = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            64,
            Arc::new(Float32Array::from(
                (0..rows * 64)
                    .map(|i| (i % 7 != 0).then_some((i % (17 * 64)) as f32 / 10.0))
                    .collect::<Vec<_>>(),
            )),
            Some(NullBuffer::from(
                (0..rows).map(|i| i % 8 != 0).collect::<Vec<_>>(),
            )),
        ));
        let mut metadata = HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_SPARSE.to_string(),
        )]);
        if kind == "tensor_zstd" {
            metadata.insert("lance-encoding:axis-delta".into(), "off".into());
            vectors = Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new("item", DataType::Int32, true)),
                64,
                Arc::new(arrow_array::Int32Array::from(
                    (0..rows * 64)
                        .map(|i| (i % 7 != 0).then_some(i % (17 * 64)))
                        .collect::<Vec<_>>(),
                )),
                Some(NullBuffer::from(
                    (0..rows).map(|i| i % 8 != 0).collect::<Vec<_>>(),
                )),
            ));
        }
        if kind.starts_with("tensor_") {
            metadata.insert(
                "lance-encoding:compression".to_string(),
                if kind.ends_with("lz4") { "lz4" } else { "zstd" }.to_string(),
            );
            metadata.insert(
                "lance-encoding:compression-level".to_string(),
                "3".to_string(),
            );
        }
        if kind.contains("axis-") {
            let mode = kind
                .split('_')
                .nth(1)
                .unwrap()
                .strip_prefix("axis-")
                .unwrap();
            metadata.insert(
                "lance-encoding:axis-delta".into(),
                if mode == "off" {
                    "off".into()
                } else {
                    format!("{mode}:1")
                },
            );
            metadata.insert(
                "ARROW:extension:name".into(),
                "arrow.fixed_shape_tensor".into(),
            );
            metadata.insert(
                "ARROW:extension:metadata".into(),
                r#"{"shape":[16,16,3]}"#.into(),
            );
            if kind.contains("dense") {
                metadata.insert(STRUCTURAL_ENCODING_META_KEY.into(), "fullzip".into());
            }
            let mut noise = 137_u32;
            vectors = Arc::new(FixedSizeListArray::new(
                Arc::new(Field::new("item", DataType::Int32, true)),
                768,
                Arc::new(arrow_array::Int32Array::from(
                    (0..rows * 768)
                        .map(|i| {
                            if kind.contains("noise") {
                                noise ^= noise << 13;
                                noise ^= noise >> 17;
                                noise ^= noise << 5;
                                noise as i32
                            } else {
                                (i * 131) - 100_000
                            }
                        })
                        .collect::<Vec<_>>(),
                )),
                Some(NullBuffer::from(
                    (0..rows).map(|i| i % 8 != 0).collect::<Vec<_>>(),
                )),
            ));
        }
        let item = Arc::new(
            Field::new("item", vectors.data_type().clone(), true).with_metadata(metadata.clone()),
        );
        let lists = Arc::new(ListArray::new(
            item.clone(),
            OffsetBuffer::new(ScalarBuffer::from((0..=rows).collect::<Vec<i32>>())),
            vectors.clone(),
            None,
        ));
        batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                Field::new("values", vectors.data_type().clone(), true)
                    .with_metadata(metadata.clone()),
                Field::new("items", DataType::List(item), false).with_metadata(metadata),
            ])),
            vec![vectors, lists],
        )
        .unwrap();
    }
    let input = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    write_lance_file(
        input,
        &fs,
        ConcreteFileVersion::V2_3,
        FileWriterOptions::default(),
    )
    .await;

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(file_reader.metadata().column_infos.len(), 2);
    if kind.starts_with("tensor_") {
        for column in &file_reader.metadata().column_infos {
            for page in column.page_infos.iter() {
                let PageEncoding::Planar(layout) = &page.encoding else {
                    panic!("expected Planar page")
                };
                let Some(lance_encoding::format::pb23::value_plane::Codec::Zipped(values)) =
                    layout.values.as_ref().and_then(|v| v.codec.as_ref())
                else {
                    panic!("expected zipped tensors")
                };
                if kind.contains("noise") {
                    assert!(matches!(
                        values.compression.as_ref().unwrap().compression,
                        Some(metadata::compressive_encoding::Compression::FixedSizeList(
                            _
                        ))
                    ));
                    assert!(matches!(
                        values.addressing,
                        Some(
                            lance_encoding::format::pb23::zipped_values::Addressing::BitsPerValue(
                                _
                            )
                        )
                    ));
                    continue;
                }
                let Some(metadata::compressive_encoding::Compression::General(general)) =
                    &values.compression.as_ref().unwrap().compression
                else {
                    panic!("expected generally compressed tensors");
                };
                assert_eq!(
                    matches!(
                        general.values.as_ref().unwrap().compression,
                        Some(metadata::compressive_encoding::Compression::AxisDelta(_))
                    ),
                    kind.contains("axis-on") || kind.contains("axis-auto")
                );
            }
        }
    }
    if kind == "vector_dictionary" {
        for column in &file_reader.metadata().column_infos {
            for page in column.page_infos.iter() {
                let PageEncoding::Planar(layout) = &page.encoding else {
                    panic!("expected Planar vector page");
                };
                let Some(lance_encoding::format::pb23::value_plane::Codec::Chunked(values)) =
                    layout.values.as_ref().and_then(|v| v.codec.as_ref())
                else {
                    panic!("expected dictionary vector indices");
                };
                let dictionary = values.dictionary.as_ref().unwrap();
                assert!((1..1024).contains(&dictionary.num_items));
                assert!(dictionary.encoding().is_ok());
            }
        }
    }
    if matches!(kind, "rle" | "dictionary") {
        let PageEncoding::Planar(layout) =
            &file_reader.metadata().column_infos[1].page_infos[0].encoding
        else {
            panic!("expected structural page")
        };
        let Some(sparse) = layout.sparse() else {
            panic!("expected sparse page")
        };
        let counts = sparse
            .layers
            .iter()
            .find_map(|layer| {
                if let Some(lance_encoding::format::pb23::sparse_structural_layer::Layer::List(
                    list,
                )) = &layer.layer
                {
                    list.counts.as_ref()
                } else {
                    None
                }
            })
            .unwrap();
        assert!(
            matches!(
                (kind, &counts.compression),
                (
                    "rle",
                    Some(metadata::compressive_encoding::Compression::Rle(_))
                ) | (
                    "dictionary",
                    Some(metadata::compressive_encoding::Compression::Dictionary(_))
                )
            ),
            "unexpected count codec: {counts:?}"
        );
    }
    if kind.starts_with("binary_") {
        for column in &file_reader.metadata().column_infos {
            let PageEncoding::Planar(layout) = &column.page_infos[0].encoding else {
                panic!("expected structural page")
            };
            let Some(lance_encoding::format::pb23::value_plane::Codec::Chunked(values)) =
                layout.values.as_ref().and_then(|v| v.codec.as_ref())
            else {
                panic!("expected chunked values")
            };
            let Some(metadata::compressive_encoding::Compression::Variable(variable)) =
                &values.compression.as_ref().unwrap().compression
            else {
                panic!("expected variable values")
            };
            let offsets = &variable.offsets.as_ref().unwrap().compression;
            if kind == "binary_range" {
                assert!(matches!(
                    offsets,
                    Some(metadata::compressive_encoding::Compression::Range(_))
                ));
            } else {
                assert!(matches!(
                    offsets,
                    Some(metadata::compressive_encoding::Compression::MonotonicDelta(
                        _
                    ))
                ));
            }
        }
    }
    assert!(
        file_reader
            .metadata()
            .column_infos
            .iter()
            .flat_map(|column| column.page_infos.iter())
            .all(|page| {
                matches!(
                    &page.encoding,
                    PageEncoding::Planar(layout)
                        if layout.structure.is_some() && layout.values.is_some()
                )
            })
    );

    let scan = file_reader
        .read_stream(
            lance_io::ReadBatchParams::RangeFull,
            1024,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(
        arrow_select::concat::concat_batches(&batch.schema(), &scan).unwrap(),
        batch
    );

    let range = file_reader
        .read_stream(
            lance_io::ReadBatchParams::Range(1..5),
            1024,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(range, vec![batch.slice(1, 4)]);

    let indices = UInt32Array::from(vec![0, 3, 5]);
    let take = file_reader
        .read_stream(
            lance_io::ReadBatchParams::Indices(indices.clone()),
            1024,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(take, vec![batch.take(&indices).unwrap()]);
}

#[rstest]
#[tokio::test]
async fn fsst_dictionary_file_roundtrip(#[values(false, true)] large: bool) {
    // The distinct values alone exceed the FSST training threshold.
    let items = (0..128)
        .map(|i| format!("category-{i:03}-").repeat(24))
        .collect::<Vec<_>>();
    let rows = (0..1024).map(|row| match row % 131 {
        0 => None,
        1 => Some(""),
        _ => Some(items[row % items.len()].as_str()),
    });
    let values: ArrayRef = if large {
        Arc::new(LargeBinaryArray::from_iter(
            rows.map(|s| s.map(str::as_bytes)),
        ))
    } else {
        Arc::new(StringArray::from_iter(rows))
    };
    let field =
        Field::new("category", values.data_type().clone(), true).with_metadata(HashMap::from([(
            DICT_VALUES_COMPRESSION_META_KEY.to_string(),
            "fsst".to_string(),
        )]));
    let batch =
        RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![values]).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fs,
        ConcreteFileVersion::V2_3,
        FileWriterOptions::default(),
    )
    .await;
    let reader = open_lance_file(&fs, Arc::default(), FileReaderOptions::default()).await;
    let PageEncoding::Planar(layout) = &reader.metadata().column_infos[0].page_infos[0].encoding
    else {
        panic!("expected Planar page");
    };
    let Some(pb23::value_plane::Codec::Chunked(chunked)) =
        layout.values.as_ref().and_then(|v| v.codec.as_ref())
    else {
        panic!("expected dictionary indices");
    };
    let dictionary = chunked.dictionary.as_ref().unwrap().encoding().unwrap();
    let Some(Compression::Fsst(fsst)) = &dictionary.compression else {
        panic!("expected FSST dictionary");
    };
    assert_eq!(fsst.symbol_table[3], 1, "expected trained FSST table");
    let stream = reader
        .read_stream(
            ReadBatchParams::RangeFull,
            257,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let actual = concat_batches(
        &stream.schema(),
        &stream.try_collect::<Vec<_>>().await.unwrap(),
    )
    .unwrap();
    assert_eq!(actual.column(0), batch.column(0));
}

#[tokio::test]
async fn full_int8_dictionary_v2_2_roundtrip() {
    let fs = FsFixture::default();
    let values = Arc::new(StringArray::from(
        (0..=i8::MAX)
            .map(|value| format!("value-{value}"))
            .collect::<Vec<_>>(),
    ));
    let keys = Int8Array::from((0..=i8::MAX).collect::<Vec<_>>());
    let dictionary = Arc::new(DictionaryArray::<Int8Type>::new(keys, values));
    let arrow_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "dictionary",
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
        true,
    )]));
    let batch = RecordBatch::try_new(arrow_schema.clone(), vec![dictionary]).unwrap();

    write_lance_file(
        RecordBatchIterator::new([Ok(batch.clone())], arrow_schema),
        &fs,
        ConcreteFileVersion::V2_2,
        FileWriterOptions::default(),
    )
    .await;

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let actual = file_reader
        .read_stream(
            lance_io::ReadBatchParams::RangeFull,
            1024,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    assert_eq!(actual, vec![batch]);
}

pub(super) async fn create_some_file(fs: &FsFixture, version: ConcreteFileVersion) -> WrittenFile {
    let location_type = DataType::Struct(Fields::from(vec![
        Field::new("x", DataType::Float64, true),
        Field::new("y", DataType::Float64, true),
    ]));
    let categories_type = DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));

    let mut reader = gen_batch()
        .col("score", array::rand::<Float64Type>())
        .col("location", array::rand_type(&location_type))
        .col("categories", array::rand_type(&categories_type))
        .col("binary", array::rand_type(&DataType::Binary));
    if version == ConcreteFileVersion::V2_0 {
        reader = reader.col("large_bin", array::rand_type(&DataType::LargeBinary));
    }
    let reader = reader.into_reader_rows(RowCount::from(1000), BatchCount::from(100));

    write_lance_file(reader, fs, version, FileWriterOptions::default()).await
}

/// A dictionary's stored bytes say nothing reliable about what its values
/// decode to: the dictionary can be compressed, and values repeat unevenly.
/// So a dictionary page's decoded size is left unknown, for the scan to
/// measure.
#[rstest]
#[tokio::test]
async fn test_estimate_read_leaves_dictionary_pages_unknown(
    #[values(ConcreteFileVersion::V2_1, ConcreteFileVersion::V2_2)] version: ConcreteFileVersion,
) {
    const ROWS: usize = 8192;
    // 100 distinct compressible 512-byte strings.
    let values: Vec<String> = (0..ROWS)
        .map(|row| format!("{:03}", row % 100).repeat(171)[..512].to_string())
        .collect();
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "text",
        DataType::Utf8,
        false,
    )]));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(StringArray::from(values))]).unwrap();
    let fs = FsFixture::default();
    let data = RecordBatchIterator::new(vec![Ok(batch)], schema);
    write_lance_file(data, &fs, version, FileWriterOptions::default()).await;
    let file_reader = open_lance_file(
        &fs,
        Arc::<DecoderPlugins>::default(),
        FileReaderOptions::default(),
    )
    .await;
    assert!(
        file_reader.metadata().column_infos[0]
            .page_infos
            .iter()
            .any(|page| super::mini_block_buffers(page)
                .is_some_and(|buffers| buffers.dictionary.is_some())),
        "{version:?}: the column is not dictionary encoded"
    );
    let estimate = file_reader
        .estimate_read(&[0..ROWS as u64], None)
        .await
        .unwrap();
    assert!(estimate.unknown_bytes > 0, "{version:?} {estimate:?}");
    assert_eq!(
        estimate.unknown_bytes, estimate.decoded_bytes,
        "{version:?} {estimate:?}"
    );
}

/// Fixed-width values decode to their width however they are stored, so
/// only the strings' decoded size is left unknown.
#[rstest]
#[tokio::test]
async fn test_estimate_read_knows_fixed_width_decoded_size(
    #[values(
        ConcreteFileVersion::V2_0,
        ConcreteFileVersion::V2_1,
        ConcreteFileVersion::V2_2,
        ConcreteFileVersion::V2_3
    )]
    version: ConcreteFileVersion,
) {
    const ROWS: u64 = 4096;
    let fs = FsFixture::default();
    let data = gen_batch()
        .col("constant", array::fill::<arrow_array::types::Int64Type>(7))
        .col("vector", array::rand_vec::<Float32Type>(8.into()))
        .col("flag", array::cycle::<Int8Type>(vec![0, 1]))
        .col("digest", array::rand_fsb(16))
        .col("text", array::rand_utf8(16.into(), false))
        .into_reader_rows(RowCount::from(ROWS), BatchCount::from(1));
    write_lance_file(data, &fs, version, FileWriterOptions::default()).await;
    let file_reader = open_lance_file(
        &fs,
        Arc::<DecoderPlugins>::default(),
        FileReaderOptions::default(),
    )
    .await;
    for rows in [0..ROWS, 100..1100] {
        let estimate = file_reader
            .estimate_read(std::slice::from_ref(&rows), None)
            .await
            .unwrap();
        let fixed = (rows.end - rows.start) * (8 + 8 * 4 + 1 + 16);
        assert_eq!(
            estimate.decoded_bytes - estimate.unknown_bytes,
            fixed,
            "{version:?} {estimate:?}"
        );
        assert!(estimate.unknown_bytes > 0, "{version:?} {estimate:?}");
    }
}

#[rstest]
#[tokio::test]
async fn test_estimate_read(
    #[values(
        ConcreteFileVersion::V2_0,
        ConcreteFileVersion::V2_1,
        ConcreteFileVersion::V2_2,
        ConcreteFileVersion::V2_3
    )]
    version: ConcreteFileVersion,
) {
    const ROWS: u64 = 64 * 1024;
    const BIG_BYTES_PER_ROW: u64 = 1024;
    const DIMENSION: u32 = 128;
    const POINTS_PER_ROW: u64 = 16;
    let point = DataType::Struct(Fields::from(vec![Field::new("x", DataType::Int64, true)]));
    let points_type = DataType::FixedSizeList(
        Arc::new(Field::new("item", point, true)),
        POINTS_PER_ROW as i32,
    );
    let fs = FsFixture::default();
    // Fixed-size lists of structs are written from 2.2 on.
    let with_points = !matches!(
        version,
        ConcreteFileVersion::V2_0 | ConcreteFileVersion::V2_1
    );
    let mut data = gen_batch()
        .col("small", array::step::<Int32Type>())
        .col(
            "big",
            array::rand_fixedbin(ByteCount::from(BIG_BYTES_PER_ROW), true),
        )
        .col("vector", array::rand_vec::<Float32Type>(DIMENSION.into()));
    if with_points {
        data = data.col("points", array::rand_type(&points_type)).col(
            "images",
            array::rand_list_any(array::rand_fixedbin(ByteCount::from(256), true), false),
        );
    }
    let data = data.into_reader_rows(RowCount::from(ROWS / 16), BatchCount::from(16));
    let written_file = write_lance_file(data, &fs, version, FileWriterOptions::default()).await;
    let file_reader = open_lance_file(
        &fs,
        Arc::<DecoderPlugins>::default(),
        FileReaderOptions::default(),
    )
    .await;
    let field_id_mapping = written_file
        .field_id_mapping
        .iter()
        .copied()
        .collect::<BTreeMap<_, _>>();
    let projection = |column: &str| {
        versions::reader_projection_from_field_ids(
            file_reader.metadata().version(),
            &written_file.schema.project(&[column]).unwrap(),
            &field_id_mapping,
        )
        .unwrap()
    };
    let estimate = |ranges: Vec<std::ops::Range<u64>>, column: &str| {
        let projection = projection(column);
        let file_reader = &file_reader;
        async move {
            file_reader
                .estimate_read(&ranges, Some(projection))
                .await
                .unwrap()
                .bytes
        }
    };

    // Random binary does not compress, so the big column is its raw size.
    let big = estimate(vec![0..ROWS], "big").await;
    assert!(
        (ROWS * BIG_BYTES_PER_ROW..ROWS * BIG_BYTES_PER_ROW * 11 / 10).contains(&big),
        "{big}"
    );
    // A projection is charged only for its own columns.
    let small = estimate(vec![0..ROWS], "small").await;
    assert!(small < ROWS * 8, "{small}");
    // Partly read pages count in proportion to the rows read.
    let half = estimate(vec![0..ROWS / 4, ROWS / 2..ROWS * 3 / 4], "big").await;
    assert!(half.abs_diff(big / 2) < big / 20, "{half} vs {big}");
    // Vectors are estimated by row like any column.
    let vector_bytes = ROWS * DIMENSION as u64 * 4;
    let vector = estimate(vec![0..ROWS], "vector").await;
    assert!(
        (vector_bytes..vector_bytes * 11 / 10).contains(&vector),
        "{vector}"
    );
    let half = estimate(vec![0..ROWS / 4, ROWS / 2..ROWS * 3 / 4], "vector").await;
    assert!(
        half.abs_diff(vector / 2) < vector / 20,
        "{half} vs {vector}"
    );
    assert_eq!(estimate(vec![], "big").await, 0);
    // Many scattered ranges cost what they cost one at a time.
    let scattered: Vec<_> = (0..ROWS).step_by(97).map(|row| row..row + 13).collect();
    let mut one_at_a_time = 0;
    for range in &scattered {
        one_at_a_time += estimate(vec![range.clone()], "big").await;
    }
    let together = estimate(scattered.clone(), "big").await;
    assert!(
        together.abs_diff(one_at_a_time) <= scattered.len() as u64,
        "{together} vs {one_at_a_time}"
    );
    if !with_points {
        return;
    }
    // A fixed-size list of structs stores its children per item.
    let points_bytes = ROWS * POINTS_PER_ROW * 8;
    let points = estimate(vec![0..ROWS], "points").await;
    assert!(
        (points_bytes..points_bytes * 13 / 10).contains(&points),
        "{points}"
    );
    let half = estimate(vec![0..ROWS / 4, ROWS / 2..ROWS * 3 / 4], "points").await;
    assert!(
        half.abs_diff(points / 2) < points / 20,
        "{half} vs {points}"
    );

    // A list read for its structure only skips its values' pages.
    let images = estimate(vec![0..ROWS], "images").await;
    let options = FileReaderOptions {
        decoder_config: DecoderConfig {
            list_structure: Arc::new(BTreeMap::from([(
                written_file.schema.field("images").unwrap().id,
                lance_encoding::decoder::ListReadMode::Length,
            )])),
            ..Default::default()
        },
        ..Default::default()
    };
    let structure_reader = open_lance_file(&fs, Arc::<DecoderPlugins>::default(), options).await;
    let structure = structure_reader
        .estimate_read(&[0..ROWS], Some(projection("images")))
        .await
        .unwrap()
        .bytes;
    assert!(structure < images / 20, "{structure} vs {images}");
    assert_eq!(
        structure_reader
            .estimate_read(&[0..ROWS], Some(projection("big")))
            .await
            .unwrap()
            .bytes,
        big
    );
}

/// Column shapes whose read estimates are checked against what reads load.
#[derive(Clone, Copy, Debug)]
enum EstimatedShape {
    Int,
    Utf8,
    VarBinary,
    FixedBinary,
    ListOfBinary,
    Vector,
    Struct,
    /// Values of 256 KiB to 1 MiB, past the per-value compression threshold.
    LargeBinary,
    /// Few distinct strings, dictionary encoded.
    LowCardinality,
    AllNull,
}

impl EstimatedShape {
    /// The column's generator and the rows of a file of a few MB.
    fn generator(self) -> (Box<dyn lance_datagen::ArrayGenerator>, u64) {
        match self {
            Self::Int => (array::step::<Int32Type>(), 64 * 1024),
            Self::Utf8 => (array::rand_utf8(ByteCount::from(100), false), 16 * 1024),
            Self::VarBinary => (
                array::rand_varbin(ByteCount::from(1), ByteCount::from(8192)),
                2048,
            ),
            Self::FixedBinary => (array::rand_fixedbin(ByteCount::from(2048), true), 4096),
            Self::ListOfBinary => (
                array::rand_list_any(array::rand_fixedbin(ByteCount::from(4096), true), false),
                1024,
            ),
            Self::Vector => (array::rand_vec::<Float32Type>(128.into()), 8192),
            Self::Struct => (
                array::rand_struct(Fields::from(vec![
                    Field::new("a", DataType::Int32, true),
                    Field::new("b", DataType::Utf8, true),
                ])),
                16 * 1024,
            ),
            Self::LowCardinality => (
                array::cycle_utf8_literals(&["red", "green", "blue", "yellow"]),
                64 * 1024,
            ),
            Self::AllNull => (
                array::rand_utf8(ByteCount::from(100), false).with_random_nulls(1.0),
                16 * 1024,
            ),
            Self::LargeBinary => (
                array::rand_varbin(ByteCount::from(256 * 1024), ByteCount::from(1024 * 1024)),
                64,
            ),
        }
    }
}

/// The estimate a budgeted read reserves covers what the read loads, for every
/// file version, column shape and page size, whole files and parts of them.
#[rstest]
#[tokio::test]
async fn test_estimate_covers_bytes_read(
    #[values(
        ConcreteFileVersion::V2_0,
        ConcreteFileVersion::V2_1,
        ConcreteFileVersion::V2_2,
        ConcreteFileVersion::V2_3
    )]
    version: ConcreteFileVersion,
    #[values(
        EstimatedShape::Int,
        EstimatedShape::Utf8,
        EstimatedShape::VarBinary,
        EstimatedShape::FixedBinary,
        EstimatedShape::ListOfBinary,
        EstimatedShape::Vector,
        EstimatedShape::Struct,
        EstimatedShape::LargeBinary,
        EstimatedShape::LowCardinality,
        EstimatedShape::AllNull
    )]
    shape: EstimatedShape,
    #[values(None, Some(64 * 1024))] max_page_bytes: Option<u64>,
) {
    let (generator, rows) = shape.generator();
    let fs = FsFixture::default();
    let data = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", generator)
        .into_reader_rows(RowCount::from(rows), BatchCount::from(1));
    let options = FileWriterOptions {
        max_page_bytes,
        data_cache_bytes: max_page_bytes,
        ..Default::default()
    };
    let written = write_lance_file(data, &fs, version, options).await;
    let field_id_mapping = written
        .field_id_mapping
        .iter()
        .copied()
        .collect::<BTreeMap<_, _>>();
    let unit = rows / 16;
    let cases: Vec<(&str, Vec<std::ops::Range<u64>>)> = vec![
        ("whole", vec![0..rows]),
        ("first unit", vec![0..unit]),
        ("middle unit", vec![rows / 2..rows / 2 + unit]),
        (
            "scattered",
            (0..rows - 2)
                .step_by((rows / 40).max(3) as usize)
                .map(|row| row..row + 2)
                .collect(),
        ),
    ];
    for (name, ranges) in cases {
        // A fresh reader and cache per case, so no case finds pages another
        // loaded already cached.
        let reader = open_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FileReaderOptions::default(),
        )
        .await;
        let projection = versions::reader_projection_from_field_ids(
            reader.metadata().version(),
            &written.schema.project(&["value"]).unwrap(),
            &field_id_mapping,
        )
        .unwrap();
        fs.object_store.io_stats_incremental();
        let estimate = reader
            .estimate_read(&ranges, Some(projection.clone()))
            .await
            .unwrap()
            .bytes as f64;
        // Estimates come from metadata the reader already holds.
        assert_eq!(
            fs.object_store.io_stats_incremental().read_iops,
            0,
            "{name}: estimating issued reads"
        );
        let _: Vec<RecordBatch> = reader
            .read_stream_projected(
                ReadBatchParams::Ranges(ranges.into()),
                1024,
                4,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let read = fs.object_store.io_stats_incremental().read_bytes as f64;
        assert!(
            read <= 1.5 * estimate,
            "{name}: reads {read} bytes but estimates {estimate}"
        );
        // Stable formats are estimated closely enough not to hold back reads.
        if matches!(
            version,
            ConcreteFileVersion::V2_1 | ConcreteFileVersion::V2_2
        ) {
            assert!(
                estimate <= 1.5 * read + 4096.0,
                "{name}: estimates {estimate} bytes but reads {read}"
            );
        }
    }
}

type Transformer = Box<dyn Fn(&RecordBatch) -> RecordBatch>;

pub(super) async fn verify_expected(
    expected: &[RecordBatch],
    mut actual: Pin<Box<dyn RecordBatchStream>>,
    read_size: u32,
    transform: Option<Transformer>,
) {
    let mut remaining = expected.iter().map(|batch| batch.num_rows()).sum::<usize>() as u32;
    let mut expected_iter = expected.iter().map(|batch| {
        if let Some(transform) = &transform {
            transform(batch)
        } else {
            batch.clone()
        }
    });
    let mut next_expected = expected_iter.next().unwrap().clone();
    while let Some(actual) = actual.next().await {
        let mut actual = actual.unwrap();
        let mut rows_to_verify = actual.num_rows() as u32;
        let expected_length = remaining.min(read_size);
        assert_eq!(expected_length, rows_to_verify);

        while rows_to_verify > 0 {
            let next_slice_len = (next_expected.num_rows() as u32).min(rows_to_verify);
            assert_eq!(
                next_expected.slice(0, next_slice_len as usize),
                actual.slice(0, next_slice_len as usize)
            );
            remaining -= next_slice_len;
            rows_to_verify -= next_slice_len;
            if remaining > 0 {
                if next_slice_len == next_expected.num_rows() as u32 {
                    next_expected = expected_iter.next().unwrap().clone();
                } else {
                    next_expected = next_expected.slice(
                        next_slice_len as usize,
                        next_expected.num_rows() - next_slice_len as usize,
                    );
                }
            }
            if rows_to_verify > 0 {
                actual = actual.slice(
                    next_slice_len as usize,
                    actual.num_rows() - next_slice_len as usize,
                );
            }
        }
    }
    assert_eq!(remaining, 0);
}

pub(super) async fn collect_read_tasks(
    tasks: Pin<Box<dyn futures::Stream<Item = ReadBatchTask> + Send>>,
    readahead: usize,
) -> Vec<RecordBatch> {
    tasks
        .map(|task| task.task)
        .buffered(readahead)
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
}

/// Writes `batch` to a fresh file, overwrites `patch` bytes at `patch_offset`
/// into the single occurrence of `pattern`, and reads the file back with the
/// default reader configuration.
async fn read_file_with_mutated_bytes(
    version: LanceFileVersion,
    section: &str,
    batch: RecordBatch,
    pattern: &[u8],
    patch_offset: usize,
    patch: &[u8],
) -> lance_core::Result<Vec<RecordBatch>> {
    let fs = FsFixture::default();
    let schema = batch.schema();
    write_lance_file(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &fs,
        version.resolve(),
        FileWriterOptions::default(),
    )
    .await;

    let mut bytes = fs
        .object_store
        .read_one_all(&fs.tmp_path)
        .await
        .unwrap()
        .to_vec();
    let matches = bytes
        .windows(pattern.len())
        .enumerate()
        .filter_map(|(position, window)| (window == pattern).then_some(position))
        .collect::<Vec<_>>();
    assert_eq!(
        matches.len(),
        1,
        "expected the byte pattern to appear exactly once in the file"
    );
    let patch_start = matches[0] + patch_offset;
    bytes[patch_start..patch_start + patch.len()].copy_from_slice(patch);
    fs.object_store.put(&fs.tmp_path, &bytes).await.unwrap();

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let result = file_reader
        .read_stream(
            lance_io::ReadBatchParams::RangeFull,
            1024,
            16,
            FilterExpression::no_filter(),
        )
        .await?
        .try_collect::<Vec<_>>()
        .await;
    if let Err(error) = &result {
        super::error_context_tests::check_decode_errors(file_reader, &fs, section, error).await;
    }
    result
}

#[tokio::test]
async fn test_reader_rejects_excess_miniblock_row_counts() {
    let batch =
        arrow_array::record_batch!(("id", UInt64, (0..2048_u64).collect::<Vec<_>>())).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &fs,
        ConcreteFileVersion::V2_1,
        FileWriterOptions::default(),
    )
    .await;

    let mut bytes = fs
        .object_store
        .read_one_all(&fs.tmp_path)
        .await
        .unwrap()
        .to_vec();
    // V2.1 places this column's first mini-block metadata word at byte zero.
    // The issue's mutation makes its non-final item count exceed the page total.
    bytes[0] ^= 0xf7;
    fs.object_store.put(&fs.tmp_path, &bytes).await.unwrap();

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let result = file_reader
        .read_stream(
            lance_io::ReadBatchParams::RangeFull,
            1024,
            16,
            FilterExpression::no_filter(),
        )
        .await;
    let error = match result {
        Ok(stream) => stream
            .try_collect::<Vec<_>>()
            .await
            .expect_err("excess mini-block row counts must fail the read"),
        Err(error) => error,
    };
    assert!(
        matches!(error, lance_core::Error::CorruptFile { .. }),
        "expected CorruptFile, got: {error}"
    );
    assert!(
        error.to_string().contains("exceeding items_in_page"),
        "unexpected message: {error}"
    );
}

/// A corrupt file whose variable-width offsets point outside the value bytes
/// must fail with a typed error under the default reader configuration
/// (`validate_on_decode` disabled) instead of materializing values outside
/// the data buffer.
///
/// Uses a dictionary-encoded string column because its values page stores
/// the offsets verbatim, so flipping the tail offset in the file reaches the
/// Arrow conversion boundary without being rejected by an intermediate
/// decompressor.
#[rstest]
#[tokio::test]
async fn test_default_reader_rejects_out_of_bounds_variable_width_offsets(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2, LanceFileVersion::V2_3)]
    version: LanceFileVersion,
) {
    use arrow_array::{Array, DictionaryArray, Int32Array, StringArray};

    let values = StringArray::from(vec!["alpha", "beta", "gamma"]);
    let indices = Int32Array::from((0..300).map(|i| i % 3).collect::<Vec<i32>>());
    let dictionary = DictionaryArray::new(indices, Arc::new(values));
    let arrow_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "category",
        dictionary.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(arrow_schema, vec![Arc::new(dictionary)]).unwrap();

    // The dictionary values page stores the value offsets as plain
    // little-endian i32s ending with [5, 9, 14] (2.1 also stores the leading
    // zero, 2.2+ omits it).  If a future encoding change stops storing these
    // offsets verbatim this lookup fails loudly and the test needs a new
    // byte pattern.  The patch rewrites the tail offset so it points far
    // beyond the value bytes.
    let offsets_tail_pattern = [5_i32, 9, 14]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<u8>>();
    let error = read_file_with_mutated_bytes(
        version,
        "variable width data block",
        batch,
        &offsets_tail_pattern,
        8,
        &100_000_i32.to_le_bytes(),
    )
    .await
    .expect_err("out-of-bounds offsets must fail the read");
    assert!(
        matches!(error, lance_core::Error::CorruptFile { .. }),
        "expected CorruptFile, got: {error}"
    );
    assert!(
        error
            .to_string()
            .contains("failed to decode column 'category' (id 0)"),
        "expected column context, got: {error}"
    );
    assert!(
        error.to_string().contains("out of bounds"),
        "unexpected message: {error}"
    );
}

/// Storage dictionaries expand their values through `DataBlockBuilder`
/// before the final Arrow layout validation.  Corrupt dictionary offsets
/// must therefore fail at the append boundary instead of reaching a slice
/// operation with a decreasing range.
#[rstest]
#[tokio::test]
async fn test_default_reader_rejects_non_monotonic_storage_dictionary_offsets(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2, LanceFileVersion::V2_3)]
    version: LanceFileVersion,
) {
    use arrow_array::StringArray;

    let metadata = HashMap::from([
        (
            "lance-encoding:dict-size-ratio".to_string(),
            "0.99".to_string(),
        ),
        (
            "lance-encoding:dict-values-compression".to_string(),
            "none".to_string(),
        ),
    ]);
    let arrow_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("category", DataType::Utf8, false).with_metadata(metadata),
    ]));
    let values = (0..300)
        .map(|index| match index % 3 {
            0 => "alpha",
            1 => "beta",
            _ => "gamma",
        })
        .collect::<Vec<_>>();
    let batch =
        RecordBatch::try_new(arrow_schema, vec![Arc::new(StringArray::from(values))]).unwrap();

    let offsets_tail_pattern = [5_i32, 9, 14]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<u8>>();
    let error = read_file_with_mutated_bytes(
        version,
        "variable width data block",
        batch,
        &offsets_tail_pattern,
        4,
        &2_i32.to_le_bytes(),
    )
    .await
    .expect_err("non-monotonic dictionary offsets must fail the read");
    assert!(
        matches!(error, lance_core::Error::CorruptFile { .. }),
        "expected CorruptFile, got: {error}"
    );
    assert!(
        error.to_string().contains("decreases"),
        "unexpected message: {error}"
    );
}

/// Same contract as the test above, but for a plain (non-dictionary) string
/// column: the mini-block chunk stores chunk-relative value offsets that are
/// used to slice the chunk, so a corrupt tail offset must surface as a typed
/// error from the chunk decompressor instead of a panic in the decode task.
#[rstest]
#[tokio::test]
async fn test_default_reader_rejects_out_of_bounds_miniblock_offsets(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2, LanceFileVersion::V2_3)]
    version: LanceFileVersion,
) {
    use arrow_array::StringArray;

    let arrow_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "strings",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(
        arrow_schema,
        vec![Arc::new(StringArray::from(vec!["alpha", "beta", "gamma"]))],
    )
    .unwrap();

    // For ["alpha", "beta", "gamma"] the chunk stores LE i32 offsets
    // [16, 21, 25, 30] (chunk-relative: a 16-byte offsets region precedes
    // the value bytes).  The patch rewrites the tail offset to point far
    // past the chunk.
    let chunk_offsets_pattern = [16_i32, 21, 25, 30]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<u8>>();
    let error = read_file_with_mutated_bytes(
        version,
        "binary mini-block",
        batch,
        &chunk_offsets_pattern,
        12,
        &100_000_i32.to_le_bytes(),
    )
    .await
    .expect_err("an out-of-bounds chunk offset must fail the read");
    assert!(
        matches!(error, lance_core::Error::CorruptFile { .. }),
        "expected CorruptFile, got: {error}"
    );
    assert!(
        error.to_string().contains("out of bounds"),
        "unexpected message: {error}"
    );
}

#[rstest]
#[case::row_batches(None)]
#[case::byte_target(Some(32 * 1024))]
#[tokio::test]
async fn test_read_legacy_wrapped_bitpacked_levels(#[case] batch_size_bytes: Option<u64>) {
    use arrow_array::{Array, Float16Array, Int64Array, LargeListArray};

    let fs = FsFixture::default();
    fs.object_store
        .put(
            &fs.tmp_path,
            include_bytes!("../../../../test_data/v6.0.1/wrapped_bitpacked_levels.lance"),
        )
        .await
        .unwrap();
    let file = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let reader = FileReader::try_open(
        file,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions {
            batch_size_bytes,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    // Keep the full historical scan in row mode. In byte mode, the dense
    // prefix exceeds the target, and the boundary ranges still exercise
    // null transitions, wrapped levels and the final populated row.
    let primary_range = if batch_size_bytes.is_some() {
        0..16
    } else {
        0..70065
    };
    for batch_size in [128, 2048, 8192] {
        for range in [primary_range.clone(), 60..72, 65530..65550, 70060..70065] {
            let batches = reader
                .read_stream(
                    lance_io::ReadBatchParams::Range(range.clone()),
                    batch_size,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            if batch_size_bytes.is_some() && range == (0..16) {
                // Every row cap exceeds this range, so only the byte target
                // should require more than one batch for its dense vectors.
                assert!(batches.len() > 1);
            }
            let mut row = range.start;
            for batch in batches {
                assert!((1..=batch_size as usize).contains(&batch.num_rows()));
                let ids = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let vectors = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<LargeListArray>()
                    .unwrap();
                for i in 0..batch.num_rows() {
                    assert_eq!(ids.value(i), row as i64);
                    assert_eq!(vectors.is_null(i), (64..70064).contains(&row));
                    if vectors.is_valid(i) {
                        let value = vectors.value(i);
                        let value = value.as_any().downcast_ref::<Float16Array>().unwrap();
                        assert_eq!(value.len(), 2048);
                        for (j, scalar) in value.values().iter().enumerate() {
                            assert_eq!(scalar.to_f32(), j as f32);
                        }
                    }
                    row += 1;
                }
            }
            assert_eq!(row, range.end);
        }
    }
}

#[tokio::test]
async fn test_round_trip() {
    let fs = FsFixture::default();

    let WrittenFile { data, .. } = create_some_file(&fs, ConcreteFileVersion::V2_0).await;

    let file_size = fs.object_store.size(&fs.tmp_path).await.unwrap();
    let footer = fs
        .object_store
        .open(&fs.tmp_path)
        .await
        .unwrap()
        .get_range_u64(file_size - 8..file_size)
        .await
        .unwrap();
    assert_eq!(footer_version(&footer), (0, 3));
    assert_eq!(
        crate::determine_file_version(
            &fs.object_store,
            &fs.tmp_path,
            Some(usize::try_from(file_size).unwrap())
        )
        .await
        .unwrap(),
        ConcreteFileVersion::V2_0
    );

    for read_size in [32, 1024, 1024 * 1024] {
        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        assert_eq!(
            (
                file_reader.metadata().major_version,
                file_reader.metadata().minor_version
            ),
            (0, 3)
        );
        let schema = file_reader.schema();
        assert_eq!(schema.metadata.get("foo").unwrap(), "bar");

        let batch_stream = file_reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                read_size,
                16,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();

        verify_expected(&data, batch_stream, read_size, None).await;
    }
}

#[rstest]
#[test_log::test(tokio::test)]
async fn test_encoded_batch_round_trip(
    // TODO: Add V2_1 (currently fails)
    #[values(ConcreteFileVersion::V2_0)] version: ConcreteFileVersion,
) {
    let data = gen_batch()
        .col("x", array::rand::<Int32Type>())
        .col("y", array::rand_utf8(ByteCount::from(16), false))
        .into_batch_rows(RowCount::from(10000))
        .unwrap();

    let lance_schema = Arc::new(Schema::try_from(data.schema().as_ref()).unwrap());

    let encoding_options = EncodingOptions {
        cache_bytes_per_column: 4096,
        max_page_bytes: 32 * 1024 * 1024,
        keep_original_array: true,
        buffer_alignment: 64,
    };

    let encoding_strategy = crate::versions::v2_0::encoding_strategy();

    let encoded_batch = encode_batch(
        &data,
        lance_schema.clone(),
        encoding_strategy.as_ref(),
        &encoding_options,
    )
    .await
    .unwrap();

    // Test self described
    let bytes = versions::encode_self_described_batch(version, &encoded_batch).unwrap();
    assert_eq!(footer_version(&bytes), (2, 0));

    let decoded_batch = EncodedBatch::try_from_self_described_lance(bytes).unwrap();

    let decoded = decode_batch(
        &decoded_batch,
        &FilterExpression::no_filter(),
        Arc::<DecoderPlugins>::default(),
        false,
        EncodedBatchLayout::Array,
        None,
    )
    .await
    .unwrap();

    assert_eq!(data, decoded);

    // Test mini
    let bytes = versions::encode_mini_batch(version, &encoded_batch).unwrap();
    assert_eq!(footer_version(&bytes), (2, 0));
    let decoded_batch = EncodedBatch::try_from_mini_lance(bytes, lance_schema.as_ref()).unwrap();
    let decoded = decode_batch(
        &decoded_batch,
        &FilterExpression::no_filter(),
        Arc::<DecoderPlugins>::default(),
        false,
        EncodedBatchLayout::Array,
        None,
    )
    .await
    .unwrap();

    assert_eq!(data, decoded);
}

#[test_log::test(tokio::test)]
async fn test_compressing_buffer() {
    let fs = FsFixture::default();

    let written_file = create_some_file(&fs, ConcreteFileVersion::V2_0).await;
    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();

    // We can specify the projection as part of the read operation via read_stream_projected
    let file_reader = FileReader::try_open(
        file_scheduler.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    let mut projection = written_file.schema.project(&["score"]).unwrap();
    for field in projection.fields.iter_mut() {
        field
            .metadata
            .insert("lance:compression".to_string(), "zstd".to_string());
    }
    let projection = ReaderProjection {
        column_indices: projection.fields.iter().map(|f| f.id as u32).collect(),
        schema: Arc::new(projection),
    };

    let batch_stream = file_reader
        .read_stream_projected(
            lance_io::ReadBatchParams::RangeFull,
            1024,
            16,
            projection.clone(),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();

    let projection_arrow = Arc::new(ArrowSchema::from(projection.schema.as_ref()));
    verify_expected(
        &written_file.data,
        batch_stream,
        1024,
        Some(Box::new(move |batch: &RecordBatch| {
            batch.project_by_schema(&projection_arrow).unwrap()
        })),
    )
    .await;
}

#[tokio::test]
async fn test_read_all() {
    let fs = FsFixture::default();
    let WrittenFile { data, .. } = create_some_file(&fs, ConcreteFileVersion::V2_0).await;
    let total_rows = data.iter().map(|batch| batch.num_rows()).sum::<usize>();

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    let batches = file_reader
        .read_stream(
            lance_io::ReadBatchParams::RangeFull,
            total_rows as u32,
            16,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), total_rows);
}

/// The writer cuts a column into many small pages when its buffer is
/// small (or, for nested columns, when the rep/def levels of a page hit
/// the mini-block budget). Reading them must not cost one request per page.
#[rstest]
#[tokio::test]
async fn binary_slices_file_reader_crosses_pages_and_preserves_fallback(
    #[values(
        ConcreteFileVersion::V2_0,
        ConcreteFileVersion::V2_1,
        ConcreteFileVersion::V2_2,
        ConcreteFileVersion::V2_3
    )]
    version: ConcreteFileVersion,
    #[values(STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_FULLZIP)] encoding: &str,
) {
    let values = (0..6).map(|row| vec![b'a' + row; 8192]).collect::<Vec<_>>();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::UInt32, false),
        Field::new("payload", DataType::LargeBinary, false).with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            encoding.to_owned(),
        )])),
    ]));
    let batches = values
        .chunks(2)
        .enumerate()
        .map(|(batch, values)| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(UInt32Array::from(vec![
                        batch as u32 * 2,
                        batch as u32 * 2 + 1,
                    ])),
                    Arc::new(LargeBinaryArray::from_iter_values(values)),
                ],
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        &fs,
        version,
        FileWriterOptions {
            data_cache_bytes: Some(1),
            ..Default::default()
        },
    )
    .await;
    let scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let reader = FileReader::try_open(
        scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    assert!(reader.metadata().column_infos[1].page_infos.len() >= 2);
    fs.object_store.io_stats_incremental();
    let slices = [120..137, 0..0, 3..11, 5..9];
    for row in [0, 2, 5] {
        let selected = reader.try_prepare_binary_value(1, row).await.unwrap();
        if encoding == STRUCTURAL_ENCODING_MINIBLOCK && version != ConcreteFileVersion::V2_0 {
            let value = selected.expect("current binary mini-block must support byte reads");
            assert_eq!(value.len(), values[row as usize].len() as u64);
            let before = fs.object_store.io_stats_snapshot();
            let again = reader
                .try_prepare_binary_value(1, row)
                .await
                .unwrap()
                .unwrap();
            let after = fs.object_store.io_stats_snapshot();
            assert_eq!(again.len(), value.len());
            assert_eq!(
                before.read_iops, after.read_iops,
                "cached preparation must not issue metadata reads"
            );
            assert_eq!(before.read_bytes, after.read_bytes);
            let selected = value.read_slices(&slices).await.unwrap();
            let tail = value
                .read_slices(&[value.len() - 1..value.len()])
                .await
                .unwrap();
            assert_eq!(tail[0].as_ref(), &values[row as usize][8191..]);
            for (bytes, slice) in selected.iter().zip(&slices) {
                assert_eq!(
                    bytes.as_ref(),
                    &values[row as usize][slice.start as usize..slice.end as usize]
                );
            }
        } else {
            assert!(
                selected.is_none(),
                "unsupported layouts must request ordinary decoding"
            );
        }
    }
    let stats = fs.object_store.io_stats_incremental();
    assert!(
        stats.read_bytes < 8192,
        "byte selections must not read a complete value: {}",
        stats.read_bytes
    );
    let error = reader.try_prepare_binary_value(2, 0).await.unwrap_err();
    assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
    assert!(error.to_string().contains("physical columns"));
    let error = reader.try_prepare_binary_value(1, 6).await.unwrap_err();
    assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
    assert!(error.to_string().contains("outside physical column"));
    // The optional reader must leave ordinary scanning and unsupported
    // encodings intact, including values on either side of page boundaries.
    let batches = reader
        .read_stream(
            ReadBatchParams::RangeFull,
            100,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let actual = concat_batches(&batches[0].schema(), &batches).unwrap();
    for (row, value) in values.iter().enumerate() {
        assert_eq!(actual["payload"].as_binary::<i64>().value(row), value);
    }
}

#[tokio::test]
async fn binary_slices_file_reader_uses_physical_column_row_domain() {
    let schema = ArrowSchema::new(vec![
        Field::new("short", DataType::Int32, false),
        Field::new("payload", DataType::LargeBinary, false).with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            STRUCTURAL_ENCODING_MINIBLOCK.to_owned(),
        )])),
    ]);
    let fs = FsFixture::default();
    let mut writer = versions::v2_3::create_writer(
        fs.object_store.create(&fs.tmp_path).await.unwrap(),
        Schema::try_from(&schema).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    writer
        .write_column(0, Arc::new(Int32Array::from(vec![1])))
        .await
        .unwrap();
    let values = [vec![b'a'; 1024], vec![b'b'; 1024], vec![b'c'; 1024]];
    writer
        .write_column(1, Arc::new(LargeBinaryArray::from_iter_values(&values)))
        .await
        .unwrap();
    writer.finish().await.unwrap();
    let scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let reader = FileReader::try_open(
        scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(reader.column_num_rows(0).unwrap(), 1);
    assert_eq!(reader.column_num_rows(1).unwrap(), 3);
    let error = reader.try_prepare_binary_value(0, 1).await.unwrap_err();
    assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
    assert!(error.to_string().contains("outside physical column"));
    let selected = reader
        .try_prepare_binary_value(1, 2)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(selected.len(), 1024);
    let selected = selected.read_slices(&[4..12]).await.unwrap();
    assert_eq!(selected[0].as_ref(), &values[2][4..12]);
    let error = reader.try_prepare_binary_value(1, 3).await.unwrap_err();
    assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
    assert!(error.to_string().contains("outside physical column"));
}

#[tokio::test]
async fn test_read_batches_page_reads_into_one_request() {
    let fs = FsFixture::default();
    // Every batch is 40 KiB of values, so the 64 KiB buffer flushes a page
    // after every second batch.
    let reader = gen_batch()
        .col("x", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(10_000), BatchCount::from(10));
    write_lance_file(
        reader,
        &fs,
        ConcreteFileVersion::V2_1,
        FileWriterOptions {
            data_cache_bytes: Some(64 * 1024),
            ..Default::default()
        },
    )
    .await;

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let num_pages = file_reader.metadata().column_infos[0].page_infos.len();
    assert!(
        num_pages > 4,
        "the writer must cut several pages, got {num_pages}"
    );

    let read_all = || async {
        file_reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                100_000,
                16,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
    };
    // The first read also initializes the page metadata; the cache keeps
    // it, so the second read is data I/O only.
    read_all().await;
    fs.object_store.io_stats_incremental();
    let batches = read_all().await;
    assert_eq!(
        batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
        100_000
    );
    let stats = fs.object_store.io_stats_incremental();
    assert_eq!(
        stats.read_iops, 1,
        "{num_pages} adjacent pages must be read together, not one request each"
    );
}

/// Read `ranges` of every column through a clone of `reader` that merges
/// requested byte ranges at most `gap` bytes apart (the store's block size
/// when `None`), returning the batch and the requests the read made.
async fn read_ranges_with_gap(
    reader: &FileReader,
    ranges: &[std::ops::Range<u64>],
    gap: Option<u64>,
) -> (RecordBatch, u64) {
    let stats = IoStats::new();
    let mut reader = reader.with_io_stats(stats.recorder());
    if let Some(gap) = gap {
        reader = reader.with_coalesce_gap(gap);
    }
    let batches = reader
        .read_stream(
            lance_io::ReadBatchParams::Ranges(ranges.into()),
            u32::MAX,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
    (batch, stats.snapshot().iops)
}

/// A reader's coalescing gap changes only the requests that a read of
/// scattered rows makes: every gap returns the same batch, a wider gap
/// makes no more requests than a narrower one, and a gap that covers the
/// file makes at most one request per column page.
#[rstest]
#[case::v2_0(ConcreteFileVersion::V2_0)]
#[case::v2_2(ConcreteFileVersion::V2_2)]
#[tokio::test]
async fn test_coalesce_gap_keeps_ranges_reads(#[case] version: ConcreteFileVersion) {
    const PAGES: u32 = 4;
    const PAGE_ROWS: u64 = 1024;
    let fs = FsFixture::default();
    let codes = DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, true)), 64);
    let reader = gen_batch()
        .col("x", array::step::<Int32Type>())
        .col("codes", array::rand_type(&codes))
        .into_reader_rows(RowCount::from(PAGE_ROWS), BatchCount::from(PAGES));
    // Without a cache, every written batch is a page of each column.
    let WrittenFile { data, .. } = write_lance_file(
        reader,
        &fs,
        version,
        FileWriterOptions {
            data_cache_bytes: Some(1),
            ..Default::default()
        },
    )
    .await;
    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let num_pages = file_reader
        .metadata()
        .column_infos
        .iter()
        .map(|column| column.page_infos.len() as u64)
        .sum::<u64>();
    assert!(
        num_pages >= 2 * u64::from(PAGES),
        "the writer must cut a page of each column per batch, got {num_pages}"
    );

    // Single rows 97 apart, a run across the end of the first page and
    // a run inside a page.
    let rows = (0..PAGE_ROWS * u64::from(PAGES))
        .filter(|row| {
            row.is_multiple_of(97) || (1020..1030).contains(row) || (3000..3003).contains(row)
        })
        .collect::<Vec<_>>();
    let mut ranges: Vec<std::ops::Range<u64>> = Vec::new();
    for &row in &rows {
        match ranges.last_mut() {
            Some(last) if last.end == row => last.end += 1,
            _ => ranges.push(row..row + 1),
        }
    }
    let indices = UInt32Array::from_iter_values(rows.iter().map(|&row| row as u32));
    let expected = concat_batches(&data[0].schema(), &data)
        .unwrap()
        .take(&indices)
        .unwrap();

    // The first read also initializes the page metadata; the cache keeps
    // it, so the reads below are data I/O only.
    let (baseline, _) = read_ranges_with_gap(&file_reader, &ranges, None).await;
    assert_eq!(baseline.columns(), expected.columns());
    let mut requests = Vec::new();
    for gap in [0, 64 * 1024, 256 * 1024, 1024 * 1024, u64::MAX] {
        let (batch, gap_requests) = read_ranges_with_gap(&file_reader, &ranges, Some(gap)).await;
        assert_eq!(batch, baseline, "gap={gap}");
        requests.push(gap_requests);
    }
    assert!(
        requests.windows(2).all(|pair| pair[1] <= pair[0]),
        "{requests:?}"
    );
    let covering = requests[requests.len() - 1];
    assert!(
        covering <= num_pages,
        "{covering} requests for {num_pages} column pages"
    );
    if version == ConcreteFileVersion::V2_0 {
        // Each run of each column is its own request at gap 0.
        assert!(requests[0] > covering, "{requests:?}");
    }
}

#[rstest]
#[tokio::test]
async fn test_take_batches_column_reads_into_one_request(
    #[values(ConcreteFileVersion::V2_0, ConcreteFileVersion::V2_1)] version: ConcreteFileVersion,
) {
    let fs = FsFixture::default();
    // 16 int32 columns of 256 rows: one 1 KiB page each, written back to
    // back, so one row's reads sit within the local 4 KiB block size.
    let mut generator = gen_batch();
    for i in 0..16 {
        generator = generator.col(format!("c{i}"), array::step::<Int32Type>());
    }
    write_lance_file(
        generator.into_reader_rows(RowCount::from(256), BatchCount::from(1)),
        &fs,
        version,
        FileWriterOptions::default(),
    )
    .await;

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    let take = |row: u32| {
        let file_reader = &file_reader;
        async move {
            file_reader
                .read_stream(
                    lance_io::ReadBatchParams::Indices(UInt32Array::from(vec![row])),
                    1,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
        }
    };
    // The first take also initializes the page metadata; the cache keeps
    // it, so the second take is data I/O only.
    take(3).await;
    fs.object_store.io_stats_incremental();
    let batches = take(200).await;
    let stats = fs.object_store.io_stats_incremental();
    assert_eq!(
        stats.read_iops, 1,
        "one row across 16 adjacent column pages must be one request, not one per column"
    );
    assert_eq!(batches[0].num_columns(), 16);
    for column in batches[0].columns() {
        assert_eq!(column.as_primitive::<Int32Type>().value(0), 200);
    }
}

#[rstest]
#[tokio::test]
async fn test_blocking_take(
    #[values(
        ConcreteFileVersion::V2_0,
        ConcreteFileVersion::V2_1,
        ConcreteFileVersion::V2_2
    )]
    version: ConcreteFileVersion,
) {
    let fs = FsFixture::default();
    let WrittenFile { data, schema, .. } = create_some_file(&fs, version).await;
    let total_rows = data.iter().map(|batch| batch.num_rows()).sum::<usize>();

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler.clone(),
        Some(versions::reader_projection_from_column_names(version, &schema, &["score"]).unwrap()),
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    let batches = tokio::task::spawn_blocking(move || {
        file_reader
            .read_stream_projected_blocking(
                lance_io::ReadBatchParams::Indices(UInt32Array::from(vec![0, 1, 2, 3, 4])),
                total_rows as u32,
                None,
                FilterExpression::no_filter(),
            )
            .unwrap()
            .collect::<ArrowResult<Vec<_>>>()
            .unwrap()
    })
    .await
    .unwrap();

    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 5);
    assert_eq!(batches[0].num_columns(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_drop_in_progress() {
    let fs = FsFixture::default();
    let WrittenFile { data, .. } = create_some_file(&fs, ConcreteFileVersion::V2_0).await;
    let total_rows = data.iter().map(|batch| batch.num_rows()).sum::<usize>();

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    let mut batches = file_reader
        .read_stream(
            lance_io::ReadBatchParams::RangeFull,
            (total_rows / 10) as u32,
            16,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();

    drop(file_reader);

    let batch = batches.next().await.unwrap().unwrap();
    assert!(batch.num_rows() > 0);

    // Drop in-progress scan
    drop(batches);
}

#[tokio::test]
async fn drop_while_scheduling() {
    // This is a bit of a white-box test, pokes at the internals.  We want to
    // test the case where the read stream is dropped before the scheduling
    // thread finishes.  We can't do that in a black-box fashion because the
    // scheduling thread runs in the background and there is no easy way to
    // pause / gate it.

    // It's a regression for a bug where the scheduling thread would panic
    // if the stream was dropped before it finished.

    let fs = FsFixture::default();
    let written_file = create_some_file(&fs, ConcreteFileVersion::V2_0).await;
    let total_rows = written_file
        .data
        .iter()
        .map(|batch| batch.num_rows())
        .sum::<usize>();

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    let projection = versions::reader_projection_from_whole_schema(
        &written_file.schema,
        ConcreteFileVersion::V2_0,
    );
    let column_infos = file_reader.metadata().column_infos.clone();
    let mut decode_scheduler = DecodeBatchScheduler::try_new(
        &projection.schema,
        &projection.column_indices,
        &column_infos,
        &vec![],
        total_rows as u64,
        Arc::<DecoderPlugins>::default(),
        file_reader.scheduler(),
        test_cache(),
        &FilterExpression::no_filter(),
        &DecoderConfig::default(),
    )
    .await
    .unwrap();

    let range = 0..total_rows as u64;

    let (tx, rx) = mpsc::unbounded_channel();

    // Simulate the stream / decoder being dropped
    drop(rx);

    // Scheduling should not panic
    decode_scheduler.schedule_range(
        range,
        &FilterExpression::no_filter(),
        tx,
        file_reader.scheduler(),
    )
}

#[tokio::test(flavor = "current_thread")]
async fn test_read_empty_range() {
    // Setting the log facade's maximum level affects every test in the process.
    const CHILD_ENV: &str = "LANCE_TEST_EMPTY_FILE_READ_DEBUG_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                std::thread::current().name().unwrap(),
                "--nocapture",
            ])
            .env(CHILD_ENV, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "child test failed: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
        return;
    }

    const READER_TARGET: &str = "lance_file::reader";
    struct ReaderLogger(Mutex<Vec<String>>);
    static LOGGER: ReaderLogger = ReaderLogger(Mutex::new(Vec::new()));
    impl log::Log for ReaderLogger {
        fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
            metadata.target() == READER_TARGET && metadata.level() == log::Level::Debug
        }

        fn log(&self, record: &log::Record<'_>) {
            if self.enabled(record.metadata()) {
                self.0.lock().unwrap().push(record.args().to_string());
            }
        }

        fn flush(&self) {}
    }
    log::set_logger(&LOGGER).unwrap();
    log::set_max_level(log::LevelFilter::Debug);
    assert!(log::log_enabled!(target: READER_TARGET, log::Level::Debug));

    let fs = FsFixture::default();
    let version = ConcreteFileVersion::V2_0;
    let WrittenFile { data, schema, .. } = create_some_file(&fs, version).await;
    let row_count = data.iter().map(RecordBatch::num_rows).sum::<usize>() as u64;
    let projection =
        versions::reader_projection_from_column_names(version, &schema, &["score"]).unwrap();

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_reader = FileReader::try_open(
        file_scheduler,
        Some(projection),
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    let score = data[0].project(&[0]).unwrap();
    let expected_schema = score.schema();
    let expected_index_row = score.slice(4, 1);
    let expected_rows =
        concat_batches(&expected_schema, &[score.slice(0, 2), score.slice(4, 2)]).unwrap();
    for (params, expected) in [
        (ReadBatchParams::Range(0..0), &[][..]),
        (ReadBatchParams::Ranges(Arc::new([])), &[]),
        (
            ReadBatchParams::Ranges(Arc::new([row_count..row_count])),
            &[],
        ),
        (
            ReadBatchParams::Indices(UInt32Array::from(Vec::<u32>::new())),
            &[],
        ),
        (
            ReadBatchParams::Indices(UInt32Array::from(vec![4])),
            std::slice::from_ref(&expected_index_row),
        ),
        (
            ReadBatchParams::Ranges(Arc::new([0..2, 4..6])),
            std::slice::from_ref(&expected_rows),
        ),
        (
            ReadBatchParams::Ranges(Arc::new([0..2, 2..2, 4..6])),
            std::slice::from_ref(&expected_rows),
        ),
    ] {
        let stream = file_reader
            .read_stream(params.clone(), 1024, 16, FilterExpression::no_filter())
            .await
            .unwrap();
        assert_eq!(stream.schema(), expected_schema, "{params:?}");
        assert_eq!(
            stream.try_collect::<Vec<_>>().await.unwrap(),
            expected,
            "{params:?}"
        );

        let file_reader = file_reader.clone();
        let expected_schema = expected_schema.clone();
        let (batches, params) = tokio::task::spawn_blocking(move || {
            let reader = file_reader
                .read_stream_projected_blocking(
                    params.clone(),
                    1024,
                    None,
                    FilterExpression::no_filter(),
                )
                .unwrap();
            assert_eq!(reader.schema(), expected_schema, "{params:?}");
            (reader.collect::<ArrowResult<Vec<_>>>().unwrap(), params)
        })
        .await
        .unwrap();
        assert_eq!(batches, expected, "{params:?}");
    }

    let past_end = row_count + 1;
    let params = ReadBatchParams::Ranges(Arc::new([past_end..past_end]));
    let async_error = file_reader
        .read_stream(params.clone(), 1024, 16, FilterExpression::no_filter())
        .await
        .map(drop)
        .unwrap_err();
    let blocking_error = tokio::task::spawn_blocking(move || {
        file_reader
            .read_stream_projected_blocking(params, 1024, None, FilterExpression::no_filter())
            .map(drop)
            .unwrap_err()
    })
    .await
    .unwrap();
    for error in [async_error, blocking_error] {
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("cannot read"), "{error}");
    }

    let messages = LOGGER.0.lock().unwrap();
    // The single-index selection logs once for each reader API.
    assert_eq!(
        messages
            .iter()
            .filter(|message| message.starts_with("Taking 1 rows with span Some(4..=4),"))
            .count(),
        2,
        "{messages:?}"
    );
}

#[rstest]
#[case::v2_0(ConcreteFileVersion::V2_0)]
#[case::v2_1(ConcreteFileVersion::V2_1)]
#[case::v2_2(ConcreteFileVersion::V2_2)]
#[tokio::test]
async fn test_read_reversed_range(#[case] version: ConcreteFileVersion) {
    let fs = FsFixture::default();
    create_some_file(&fs, version).await;
    let file_reader = Arc::new(
        FileReader::try_open(
            fs.scheduler
                .open_file(&fs.tmp_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap(),
    );

    // Built as struct literals because clippy rejects a literal reversed range.
    let reversed = std::ops::Range { start: 7, end: 3 };
    for params in [
        ReadBatchParams::Range(reversed.clone()),
        ReadBatchParams::Ranges(Arc::new([0..2, reversed.start as u64..reversed.end as u64])),
    ] {
        let async_error = file_reader
            .read_stream(params.clone(), 1024, 16, FilterExpression::no_filter())
            .await
            .map(drop)
            .unwrap_err();
        let file_reader = file_reader.clone();
        let blocking_params = params.clone();
        let blocking_error = tokio::task::spawn_blocking(move || {
            file_reader
                .read_stream_projected_blocking(
                    blocking_params,
                    1024,
                    None,
                    FilterExpression::no_filter(),
                )
                .map(drop)
                .unwrap_err()
        })
        .await
        .unwrap();
        for error in [async_error, blocking_error] {
            assert!(
                matches!(error, lance_core::Error::InvalidInput { .. }),
                "{params:?}: {error}"
            );
            assert!(error.to_string().contains("reversed range"), "{error}");
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum ByteBudgetReadMode {
    Stream,
    Tasks,
}

async fn read_byte_budget_batches(
    reader: &FileReader,
    params: ReadBatchParams,
    row_limit: u32,
    readahead: u32,
    mode: ByteBudgetReadMode,
) -> Vec<RecordBatch> {
    let expected_schema = Arc::new(ArrowSchema::from(reader.schema().as_ref()));
    let batches = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        match mode {
            ByteBudgetReadMode::Stream => {
                let stream = reader
                    .read_stream(params, row_limit, readahead, FilterExpression::no_filter())
                    .await
                    .unwrap();
                assert_eq!(stream.schema(), expected_schema);
                stream.try_collect::<Vec<_>>().await.unwrap()
            }
            ByteBudgetReadMode::Tasks => {
                let tasks = reader
                    .read_tasks(params, row_limit, None, FilterExpression::no_filter())
                    .await
                    .unwrap();
                tasks
                    .map(|task| async move {
                        let batch = task.task.await.unwrap();
                        assert_eq!(batch.num_rows(), task.num_rows as usize);
                        batch
                    })
                    .buffered(readahead as usize)
                    .collect::<Vec<_>>()
                    .await
            }
        }
    })
    .await
    .expect("a byte-targeted read must make progress");
    for batch in &batches {
        assert!((1..=row_limit as usize).contains(&batch.num_rows()));
        // File metadata is exposed by the stream schema; decoded batches retain
        // the field definitions, including field metadata, without that footer map.
        assert_eq!(batch.schema().fields(), expected_schema.fields());
    }
    batches
}

#[rstest]
#[case::empty(0)]
#[case::single_row(1)]
#[case::nonempty(7)]
#[tokio::test]
async fn test_byte_budget_empty_file_and_selections(
    #[case] rows: i64,
    #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)] version: ConcreteFileVersion,
    #[values(ByteBudgetReadMode::Stream, ByteBudgetReadMode::Tasks)] mode: ByteBudgetReadMode,
) {
    let input = RecordBatch::try_from_iter([(
        "id",
        Arc::new(Int64Array::from((0..rows).collect::<Vec<_>>())) as ArrayRef,
    )])
    .unwrap();
    let fs = FsFixture::default();
    let inputs = (rows > 0).then(|| Ok(input.clone()));
    write_lance_file(
        RecordBatchIterator::new(inputs, input.schema()),
        &fs,
        version,
        FileWriterOptions::default(),
    )
    .await;

    for target in [None, Some(0), Some(1)] {
        let reader = open_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FileReaderOptions {
                batch_size_bytes: target,
                ..Default::default()
            },
        )
        .await;
        for selection in [
            ReadBatchParams::Range(0..0),
            ReadBatchParams::Range(rows as usize..rows as usize),
            ReadBatchParams::Ranges(Arc::new([])),
            ReadBatchParams::Indices(UInt32Array::from(Vec::<u32>::new())),
        ] {
            assert!(
                read_byte_budget_batches(&reader, selection, 3, 4, mode)
                    .await
                    .is_empty()
            );
        }
        // Empty reads must not poison a later read using the same reader.
        let batches =
            read_byte_budget_batches(&reader, ReadBatchParams::RangeFull, 3, 4, mode).await;
        if rows == 0 {
            assert!(batches.is_empty());
        } else {
            let actual = concat_batches(&batches[0].schema(), &batches).unwrap();
            assert_eq!(actual.columns(), input.columns());
            if target.is_some() {
                // Even a target smaller than one value must make progress.
                assert!(batches.iter().all(|batch| batch.num_rows() == 1));
            }
        }
    }
}

#[rstest]
#[case::miniblock(ConcreteFileVersion::V2_2, STRUCTURAL_ENCODING_MINIBLOCK)]
#[case::dense_planar(ConcreteFileVersion::V2_3, STRUCTURAL_ENCODING_MINIBLOCK)]
#[case::sparse_planar(ConcreteFileVersion::V2_3, STRUCTURAL_ENCODING_SPARSE)]
#[tokio::test]
async fn test_byte_budget_crosses_single_row_pages(
    #[case] version: ConcreteFileVersion,
    #[case] layout: &str,
    #[values(ByteBudgetReadMode::Stream, ByteBudgetReadMode::Tasks)] mode: ByteBudgetReadMode,
) {
    let field = Field::new("id", DataType::Int64, true).with_metadata(HashMap::from([(
        STRUCTURAL_ENCODING_META_KEY.to_owned(),
        layout.to_owned(),
    )]));
    let schema = Arc::new(ArrowSchema::new(vec![field]));
    let input = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from(
            (0..19)
                .map(|row| (!matches!(row, 3 | 12)).then_some(row))
                .collect::<Vec<_>>(),
        ))],
    )
    .unwrap();
    let fs = FsFixture::default();
    let page_rows = [1, 7, 1, 9, 1];
    let mut start = 0;
    let pages = page_rows.map(|rows| {
        let page = Ok(input.slice(start, rows));
        start += rows;
        page
    });
    write_lance_file(
        RecordBatchIterator::new(pages, schema),
        &fs,
        version,
        FileWriterOptions {
            data_cache_bytes: Some(1),
            ..Default::default()
        },
    )
    .await;

    for target in [None, Some(1), Some(24), Some(4096)] {
        let reader = open_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FileReaderOptions {
                batch_size_bytes: target,
                ..Default::default()
            },
        )
        .await;
        for page_info in reader.metadata().column_infos[0].page_infos.iter() {
            match &page_info.encoding {
                PageEncoding::Structural(page) => {
                    if page_info.num_rows == 1 {
                        assert!(matches!(page.layout, Some(Layout::ConstantLayout(_))));
                    } else {
                        assert!(matches!(page.layout, Some(Layout::MiniBlockLayout(_))));
                    }
                }
                PageEncoding::Planar(page) => {
                    // Singleton pages are all valid and stay dense. Nulls in
                    // both larger pages make their sparse structure nontrivial.
                    assert_eq!(
                        page.sparse().is_some(),
                        layout == STRUCTURAL_ENCODING_SPARSE && page_info.num_rows > 1
                    );
                }
                PageEncoding::Legacy(_) => panic!("expected structural pages"),
            }
        }
        assert_eq!(
            reader.metadata().column_infos[0]
                .page_infos
                .iter()
                .map(|page| page.num_rows)
                .collect::<Vec<_>>(),
            page_rows.map(|rows| rows as u64)
        );
        let ranges = [0..1, 3..11, 12..14, 17..19];
        let range_batches = ranges
            .iter()
            .map(|range| input.slice(range.start, range.len()))
            .collect::<Vec<_>>();
        let range_values = concat_batches(&input.schema(), &range_batches).unwrap();
        let indices = UInt32Array::from(vec![0, 3, 7, 8, 9, 12, 17, 18]);
        let taken = arrow_select::take::take(input.column(0), &indices, None).unwrap();
        for (selection, expected) in [
            (ReadBatchParams::RangeFull, input.column(0).clone()),
            (ReadBatchParams::Range(7..10), input.column(0).slice(7, 3)),
            (
                ReadBatchParams::Ranges(
                    ranges
                        .map(|range| range.start as u64..range.end as u64)
                        .into(),
                ),
                range_values.column(0).clone(),
            ),
            (ReadBatchParams::Indices(indices), taken),
        ] {
            let is_full_read = matches!(&selection, ReadBatchParams::RangeFull);
            let batches = read_byte_budget_batches(&reader, selection, 8, 4, mode).await;
            let actual = concat_batches(&batches[0].schema(), &batches).unwrap();
            assert_eq!(actual.column(0), &expected);
            assert_eq!(actual.schema().fields(), input.schema().fields());
            if is_full_read && matches!(target, None | Some(4096)) {
                // The first two batches span both singleton and larger pages.
                assert_eq!(
                    batches
                        .iter()
                        .map(RecordBatch::num_rows)
                        .collect::<Vec<_>>(),
                    [8, 8, 3]
                );
            }
            if let Some(target) = target {
                // This checks logical Int64 bytes, not the capacity of shared page buffers.
                assert!(batches.iter().all(|batch| {
                    batch.num_rows() == 1 || batch.num_rows() * 8 <= target as usize
                }));
            }
        }
    }
}

#[rstest]
#[case::miniblock(ConcreteFileVersion::V2_2, STRUCTURAL_ENCODING_MINIBLOCK)]
#[case::dense_planar(ConcreteFileVersion::V2_3, STRUCTURAL_ENCODING_MINIBLOCK)]
#[case::sparse_planar(ConcreteFileVersion::V2_3, STRUCTURAL_ENCODING_SPARSE)]
#[tokio::test]
async fn test_byte_budget_feedback_across_variable_pages(
    #[case] version: ConcreteFileVersion,
    #[case] layout: &str,
    #[values(DataType::Utf8, DataType::LargeBinary)] data_type: DataType,
    #[values(1, 4)] readahead: u32,
) {
    const ROWS: usize = 1024;
    const WIDE_START: usize = 128;
    const WIDE_END: usize = 896;
    const TARGET: u64 = 4096;
    const ROW_LIMIT: u32 = 64;
    let field = Field::new("value", data_type.clone(), true).with_metadata(HashMap::from([
        (STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.to_owned()),
        (COMPRESSION_META_KEY.to_owned(), "none".to_owned()),
    ]));
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::UInt32, false),
        field,
    ]));
    let values = StringArray::from_iter((0..ROWS).map(|row| {
        if row == WIDE_START {
            Some("x".repeat(64 * 1024))
        } else if row % 13 == 0 {
            None
        } else if row % 17 == 0 {
            Some(String::new())
        } else {
            let width = if (WIDE_START..WIDE_END).contains(&row) {
                512
            } else {
                8
            };
            Some(format!("{row:04}-{}", "v".repeat(width)))
        }
    }));
    let input = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from((0..ROWS as u32).collect::<Vec<_>>())),
            arrow_cast::cast(&values, &data_type).unwrap(),
        ],
    )
    .unwrap();
    let fs = FsFixture::default();
    // Page boundaries differ from both the row cap and the width transitions.
    write_lance_file(
        RecordBatchIterator::new(
            (0..ROWS)
                .step_by(37)
                .map(|start| Ok(input.slice(start, 37.min(ROWS - start)))),
            schema,
        ),
        &fs,
        version,
        FileWriterOptions {
            data_cache_bytes: Some(1),
            ..Default::default()
        },
    )
    .await;
    let reader = open_lance_file(
        &fs,
        Arc::<DecoderPlugins>::default(),
        FileReaderOptions {
            batch_size_bytes: Some(TARGET),
            ..Default::default()
        },
    )
    .await;
    assert!(reader.metadata().column_infos[1].page_infos.len() > 3);
    for page in reader.metadata().column_infos[1].page_infos.iter() {
        match &page.encoding {
            PageEncoding::Structural(page) => {
                assert!(matches!(page.layout, Some(Layout::MiniBlockLayout(_))));
            }
            PageEncoding::Planar(page) => {
                assert_eq!(
                    page.sparse().is_some(),
                    layout == STRUCTURAL_ENCODING_SPARSE
                );
            }
            PageEncoding::Legacy(_) => panic!("expected structural pages"),
        }
    }
    let batches = read_byte_budget_batches(
        &reader,
        ReadBatchParams::RangeFull,
        ROW_LIMIT,
        readahead,
        ByteBudgetReadMode::Stream,
    )
    .await;
    let actual = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(actual.columns(), input.columns());
    assert_eq!(actual.schema().fields(), input.schema().fields());
    // A sudden large row may overshoot the approximate target. The wide region
    // exceeds the readahead window so feedback can affect later batches even
    // if the first four wide batches were planned before any finished decoding.
    assert!(batches.iter().any(|batch| {
        let ids = batch["id"].as_primitive::<UInt32Type>();
        if ids.value(0) < (WIDE_START + 4 * ROW_LIMIT as usize) as u32
            || ids.value(batch.num_rows() - 1) >= WIDE_END as u32
        {
            return false;
        }
        let value = &batch["value"];
        let values_and_offsets = match data_type {
            DataType::Utf8 => {
                let offsets = value.as_string::<i32>().value_offsets();
                (offsets.last().unwrap() - offsets[0]) as usize + std::mem::size_of_val(offsets)
            }
            DataType::LargeBinary => {
                let offsets = value.as_binary::<i64>().value_offsets();
                (offsets.last().unwrap() - offsets[0]) as usize + std::mem::size_of_val(offsets)
            }
            _ => unreachable!(),
        };
        // Count the selected values, offsets and validity, not the capacity of
        // page buffers shared with other batches. The schema-only 60-row batch
        // would exceed this target even without the oversized row.
        let logical_bytes =
            batch.num_rows() * 4 + values_and_offsets + batch.num_rows().div_ceil(8);
        logical_bytes <= TARGET as usize
    }));
    for selection in [
        ReadBatchParams::Range(WIDE_START..WIDE_START + 1),
        ReadBatchParams::Indices(UInt32Array::from(vec![WIDE_START as u32])),
    ] {
        let batches = read_byte_budget_batches(
            &reader,
            selection,
            ROW_LIMIT,
            readahead,
            ByteBudgetReadMode::Tasks,
        )
        .await;
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].columns(), input.slice(WIDE_START, 1).columns());
    }
}

#[tokio::test]
async fn byte_views_project_empty_file() {
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::UInt32, false),
        Field::new("text", DataType::Utf8, true),
    ]));
    let fs = FsFixture::default();
    let written = write_lance_file(
        RecordBatchIterator::new([], schema),
        &fs,
        ConcreteFileVersion::V2_2,
        FileWriterOptions::default(),
    )
    .await;
    let reader = open_lance_file(&fs, Arc::<DecoderPlugins>::default(), Default::default()).await;
    let projection = ReaderProjection {
        schema: Arc::new(written.schema.project(&["text"]).unwrap()),
        column_indices: vec![1],
    };
    let mut stream = reader
        .read_stream_with_byte_views(
            ReadBatchParams::RangeFull,
            4,
            1,
            Some(projection),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    assert_eq!(
        stream.schema().as_ref(),
        &ArrowSchema::new(vec![Field::new("text", DataType::Utf8View, true)])
    );
    assert!(stream.next().await.is_none());

    let invalid = reader
        .read_stream_with_byte_views(
            ReadBatchParams::Range(0..1),
            4,
            1,
            None,
            FilterExpression::no_filter(),
        )
        .await;
    assert!(matches!(
        invalid,
        Err(error @ lance_core::Error::InvalidInput { .. }) if error.to_string().contains("0 rows")
    ));
}

#[tokio::test]
async fn byte_view_ranges_cross_pages_and_batches() {
    let values = (0..48)
        .map(|row| format!("long string value {row:02}"))
        .collect::<Vec<_>>();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("text", DataType::LargeUtf8, false).with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.into(),
            STRUCTURAL_ENCODING_FULLZIP.into(),
        )])),
    ]));
    let input = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(arrow_array::LargeStringArray::from_iter_values(
            &values,
        ))],
    )
    .unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new(
            (0..48).step_by(4).map(|start| Ok(input.slice(start, 4))),
            schema,
        ),
        &fs,
        ConcreteFileVersion::V2_2,
        FileWriterOptions {
            data_cache_bytes: Some(1),
            ..Default::default()
        },
    )
    .await;
    let reader = open_lance_file(
        &fs,
        Arc::<DecoderPlugins>::default(),
        FileReaderOptions {
            batch_size_bytes: Some(1024),
            ..Default::default()
        },
    )
    .await;
    assert!(reader.metadata().column_infos[0].page_infos.len() > 4);
    let batches = reader
        .read_stream_with_byte_views(
            ReadBatchParams::Range(2..46),
            10,
            1,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert!(batches.len() >= 5);
    assert!(
        batches
            .iter()
            .any(|batch| batch["text"].as_string_view().data_buffers().len() > 1)
    );
    let actual = batches
        .iter()
        .flat_map(|batch| batch["text"].as_string_view().iter().map(Option::unwrap))
        .collect::<Vec<_>>();
    assert_eq!(actual, values[2..46]);
}

#[tokio::test]
async fn byte_views_are_scoped_to_the_read() {
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("text", DataType::Utf8, true).with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.into(),
            STRUCTURAL_ENCODING_MINIBLOCK.into(),
        )])),
        Field::new("bytes", DataType::Binary, true).with_metadata(HashMap::from([(
            STRUCTURAL_ENCODING_META_KEY.into(),
            STRUCTURAL_ENCODING_FULLZIP.into(),
        )])),
        Field::new("blob", DataType::LargeBinary, true)
            .with_metadata(HashMap::from([(BLOB_META_KEY.into(), "true".into())])),
        Field::new("id", DataType::UInt32, false),
    ]));
    let text = StringArray::from(vec![
        Some(""),
        Some("skip"),
        None,
        Some("a long string with λ"),
    ]);
    let bytes = LargeBinaryArray::from(vec![
        Some(b"".as_slice()),
        Some(b"skip"),
        None,
        Some(b"a long binary value\xff"),
    ]);
    let input = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(text),
            arrow_cast::cast(&bytes, &DataType::Binary).unwrap(),
            Arc::new(bytes),
            Arc::new(UInt32Array::from(vec![0, 1, 2, 3])),
        ],
    )
    .unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new([Ok(input.clone())], schema),
        &fs,
        ConcreteFileVersion::V2_1,
        FileWriterOptions::default(),
    )
    .await;
    let reader = open_lance_file(
        &fs,
        Arc::<DecoderPlugins>::default(),
        FileReaderOptions::default(),
    )
    .await;
    let stream = reader
        .read_stream_with_byte_views(
            ReadBatchParams::Indices(UInt32Array::from(vec![0, 2, 3])),
            2,
            2,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let output = stream.schema();
    let ordinary = reader
        .read_stream(
            ReadBatchParams::RangeFull,
            2,
            0,
            FilterExpression::no_filter(),
        )
        .await;
    assert!(matches!(
        ordinary,
        Err(lance_core::Error::InvalidInput { .. })
    ));
    for (batch_size, readahead) in [(0, 1), (1, 0)] {
        let result = reader
            .read_stream_with_byte_views(
                ReadBatchParams::RangeFull,
                batch_size,
                readahead,
                None,
                FilterExpression::no_filter(),
            )
            .await;
        assert!(matches!(
            result,
            Err(lance_core::Error::InvalidInput { .. })
        ));
    }
    let mut empty = reader
        .read_stream_with_byte_views(
            ReadBatchParams::Range(2..2),
            4,
            1,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    assert_eq!(empty.schema(), output);
    assert!(empty.next().await.is_none());
    let mut direct = reader
        .read_stream_with_byte_views(
            ReadBatchParams::Range(1..4),
            4,
            1,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let range = direct.try_next().await.unwrap().unwrap();
    assert_eq!(range.schema(), output);
    assert_eq!(
        range["text"].as_string_view().iter().collect::<Vec<_>>(),
        [Some("skip"), None, Some("a long string with λ")]
    );
    assert!(direct.next().await.is_none());
    assert_eq!(output.field(0).data_type(), &DataType::Utf8View);
    assert_eq!(output.field(1).data_type(), &DataType::BinaryView);
    assert_eq!(output.field(2).data_type(), &DataType::BinaryView);
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    assert!(batches.iter().all(|batch| batch.schema() == output));
    let actual = concat_batches(&output, &batches).unwrap();
    assert_eq!(
        actual["text"].as_string_view().iter().collect::<Vec<_>>(),
        [Some(""), None, Some("a long string with λ")]
    );
    for name in ["bytes", "blob"] {
        assert_eq!(
            actual[name].as_binary_view().iter().collect::<Vec<_>>(),
            [
                Some(b"".as_slice()),
                None,
                Some(b"a long binary value\xff".as_slice())
            ]
        );
    }
    assert_eq!(
        actual["id"].as_primitive::<UInt32Type>().values().as_ref(),
        &[0, 2, 3]
    );
    let ordinary = reader
        .read_stream(
            ReadBatchParams::RangeFull,
            4,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let schema = ordinary.schema();
    let batches = ordinary.try_collect::<Vec<_>>().await.unwrap();
    assert_eq!(
        concat_batches(&schema, &batches).unwrap().columns(),
        input.columns()
    );
}

#[rstest]
#[case::probe_only(32 * 1024, 128)]
#[case::fits_all(1024 * 1024, 4096)]
#[tokio::test]
async fn test_byte_sized_read_plans_sparse_utf8_ranges(
    #[case] target: u64,
    #[case] first_batch_rows: usize,
) {
    let fs = FsFixture::default();
    let strings =
        StringArray::from_iter_values((0..8192).map(|row| format!("{row:04x}-row-{row:04x}")));
    let field = Field::new("text", DataType::Utf8, false).with_metadata(HashMap::from([(
        STRUCTURAL_ENCODING_META_KEY.to_string(),
        STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
    )]));
    let schema = Arc::new(ArrowSchema::new(vec![field]));
    let input = RecordBatch::try_new(schema.clone(), vec![Arc::new(strings)]).unwrap();
    write_lance_file(
        RecordBatchIterator::new([Ok(input)], schema),
        &fs,
        ConcreteFileVersion::V2_2,
        FileWriterOptions::default(),
    )
    .await;

    let reader = FileReader::try_open(
        fs.scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions {
            batch_size_bytes: Some(target),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let ranges = (0..8192)
        .step_by(2)
        .map(|row| row..row + 1)
        .collect::<Vec<_>>();
    let batches = reader
        .read_stream(
            ReadBatchParams::Ranges(ranges.into()),
            8192,
            4,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let first = &batches[0];
    let capacity = first.column(0).get_buffer_memory_size();
    // Charging a whole chunk per range would keep even the 1 MiB
    // budget at the 128-row probe instead of admitting all selected rows.
    assert_eq!(first.num_rows(), first_batch_rows, "retained {capacity} B");
    assert!(capacity <= target as usize);
    let output = concat_batches(&batches[0].schema(), &batches).unwrap();
    let expected = StringArray::from_iter_values(
        (0..8192)
            .step_by(2)
            .map(|row| format!("{row:04x}-row-{row:04x}")),
    );
    assert_eq!(output.column(0).as_string::<i32>(), &expected);
}

#[tokio::test]
async fn test_reused_reader_keeps_decoded_byte_budget_for_zstd_miniblocks() {
    let fs = FsFixture::default();
    // Unique prefixes avoid dictionary encoding while the suffix compresses well.
    let suffix = "x".repeat(252);
    let strings = StringArray::from_iter_values((0..1024).map(|row| format!("{row:04x}{suffix}")));
    let field = Field::new("text", DataType::Utf8, false).with_metadata(HashMap::from([
        (
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            STRUCTURAL_ENCODING_MINIBLOCK.to_owned(),
        ),
        (COMPRESSION_META_KEY.to_owned(), "zstd".to_owned()),
        (MINICHUNK_SIZE_META_KEY.to_owned(), "4096".to_owned()),
    ]));
    let schema = Arc::new(ArrowSchema::new(vec![field]));
    let input = RecordBatch::try_new(schema.clone(), vec![Arc::new(strings)]).unwrap();
    let range = 128..896;
    let expected = input.slice(range.start, range.len());
    write_lance_file(
        RecordBatchIterator::new([Ok(input)], schema),
        &fs,
        ConcreteFileVersion::V2_2,
        FileWriterOptions::default(),
    )
    .await;

    let target = 160 * 1024;
    let mut reader = FileReader::try_open(
        fs.scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions {
            batch_size_bytes: Some(target),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let pages = &reader.metadata().column_infos[0].page_infos;
    assert_eq!(pages.len(), 1);
    let metadata::compressive_encoding::Compression::General(compression) =
        chunked_file_value_compression(&pages[0].encoding)
    else {
        panic!("expected general-purpose compression on the mini-block values");
    };
    assert_eq!(
        compression.compression.as_ref().unwrap().scheme(),
        metadata::CompressionScheme::Zstd
    );
    assert!(pages[0].buffer_offsets_and_sizes[1].1 < target / 4);

    // Keep the pool's cache active so an unpooled read would reread the page's chunk index.
    reader.core.cache = Arc::new(LanceCache::no_cache());
    let cold_stats = IoStats::new();
    let warm_stats = IoStats::new();
    for stats in [&cold_stats, &warm_stats] {
        let batches = reader
            .with_io_stats(stats.recorder())
            .read_stream(
                ReadBatchParams::Range(range.clone()),
                1024,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        // The 128-row probe can grow to 256 rows with the decoded byte estimate.
        // Using compressed sizes would admit all 768 rows at once.
        assert_eq!(batches[0].num_rows(), 256);
        let output = concat_batches(&batches[0].schema(), &batches).unwrap();
        assert_eq!(output.columns(), expected.columns());
    }
    assert!(reader.core.base_plan.get().unwrap().scheduler.is_some());
    let cold_bytes = cold_stats.snapshot().bytes_read;
    let warm_bytes = warm_stats.snapshot().bytes_read;
    assert!(
        warm_bytes < cold_bytes,
        "expected the reused scheduler to skip reading the chunk index ({warm_bytes} vs {cold_bytes} bytes read)"
    );
}

#[rstest]
#[tokio::test]
async fn unit_pages_merge_padding_but_skip_unprojected_payload(
    #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)] version: ConcreteFileVersion,
) {
    let fs = FsFixture::default();
    let input = gen_batch()
        .col("a", array::rand::<Float32Type>())
        .col("b", array::rand::<Float32Type>())
        .col("payload", array::rand_fsb(4096))
        .col("c", array::rand::<Float32Type>())
        .into_batch_rows(450.into())
        .unwrap();
    let written = write_lance_file(
        RecordBatchIterator::new([Ok(input.clone())], input.schema()),
        &fs,
        version,
        FileWriterOptions::default(),
    )
    .await;
    let file = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap()
        .without_prefetch()
        .with_block_size(4 << 20);
    let max_iop_size = file.max_iop_size();
    let projection = ReaderProjection {
        schema: Arc::new(written.schema.project(&["a", "b", "c"]).unwrap()),
        column_indices: vec![0, 1, 3],
    };
    let reader = ProjectedFileReader::try_open(
        file,
        Some(projection),
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    // Resolve metadata before measuring the physical page reads.
    let plan = reader.core.resolve_plan(None, false).await.unwrap();
    let buffers = plan
        .prepared
        .column_infos
        .iter()
        .flat_map(|column| column.page_infos.iter())
        .flat_map(|page| page.buffer_offsets_and_sizes.iter());
    let alignment = PAGE_BUFFER_ALIGNMENT as u64;
    let encoded: u64 = buffers.clone().map(|(_, len)| len).sum();
    let padded: u64 = buffers
        .map(|(_, len)| len.next_multiple_of(alignment))
        .sum();
    assert!(padded > encoded);
    let budget = Arc::new(ReadMemoryBudget::new(32 << 20));
    let stats = IoStats::new();
    let mut reader = reader.with_io_stats(stats.recorder());
    reader.enable_unit_pages(budget.clone(), max_iop_size);
    let expected = input.project(&[0, 1, 3]).unwrap();
    for start in [0, 225] {
        let batches = reader
            .read_tasks(
                ReadBatchParams::Ranges(Arc::from([start..start + 225])),
                225,
                None,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .map(|t| t.task)
            .buffered(1)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(batches, [expected.slice(start as usize, 225)]);
        assert_eq!(budget.reserved_bytes(), padded);
        let io = stats.snapshot();
        // One read on either side of the payload, shared across both units.
        assert_eq!(io.iops, 2);
        assert!(io.bytes_read > encoded && io.bytes_read <= padded);
    }
    drop(reader);
    assert_eq!(budget.reserved_bytes(), 0);
}

#[tokio::test]
async fn test_single_get_index_built_lazily() {
    let _guard = super::single_get::tests::ENV_LOCK.lock().await;
    let fs = FsFixture::default();
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "x",
        DataType::UInt64,
        false,
    )]));
    let values = UInt64Array::from_iter_values(0..64);
    let input = RecordBatch::try_new(schema.clone(), vec![Arc::new(values)]).unwrap();
    write_lance_file(
        RecordBatchIterator::new([Ok(input)], schema.clone()),
        &fs,
        ConcreteFileVersion::V2_2,
        FileWriterOptions::default(),
    )
    .await;

    let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap();
    let projected = ProjectedFileReader::try_open(
        fs.scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap(),
        Some(ReaderProjection {
            schema: Arc::new(lance_schema),
            column_indices: vec![0],
        }),
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let tasks = projected
        .read_tasks(
            ReadBatchParams::Range(0..1),
            16,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let batches: Vec<_> = tasks
        .map(|t| t.task)
        .buffered(1)
        .try_collect()
        .await
        .unwrap();
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let projected_plan = projected.core.base_plan.get().unwrap();
    assert!(projected_plan.scheduler.is_some());
    assert!(
        projected_plan.single_get_index.get().is_none(),
        "read_tasks should not eagerly build SingleGetIndex"
    );

    let reader = FileReader::try_open(
        fs.scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    // Indices and multi-range stream reads do not qualify for single-GET.
    let indices_batches: Vec<_> = reader
        .read_stream(
            ReadBatchParams::Indices(arrow_array::UInt32Array::from(vec![0, 5])),
            16,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        indices_batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        2
    );
    let plan = reader.core.base_plan.get().unwrap();
    assert!(plan.scheduler.is_some());
    assert!(
        plan.single_get_index.get().is_none(),
        "Indices read_stream should not initialize SingleGetIndex"
    );

    let multi_range_batches: Vec<_> = reader
        .read_stream(
            ReadBatchParams::Ranges(Arc::from([0..2, 10..12])),
            16,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        multi_range_batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        4
    );
    assert!(
        plan.single_get_index.get().is_none(),
        "multi-range read_stream should not initialize SingleGetIndex"
    );

    // A single contiguous range read lazily initializes and caches the index.
    let range_batches: Vec<_> = reader
        .read_stream(
            ReadBatchParams::Range(0..4),
            16,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        range_batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        4
    );
    let first_ptr = plan
        .single_get_index
        .get()
        .expect("contiguous range read_stream should initialize SingleGetIndex")
        .as_ref()
        .expect("flat single-page column should build SingleGetIndex")
        as *const super::single_get::SingleGetIndex;

    let second_batches: Vec<_> = reader
        .read_stream(
            ReadBatchParams::Range(4..8),
            16,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        second_batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        4
    );
    let second_ptr = plan.single_get_index.get().unwrap().as_ref().unwrap()
        as *const super::single_get::SingleGetIndex;
    assert!(std::ptr::eq(first_ptr, second_ptr));
}
