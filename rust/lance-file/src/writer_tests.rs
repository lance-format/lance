// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

/// A failed page must not drop another encoder's still-owned work. The
/// second future stands in for an already-dispatched encoder join handle.
pub async fn assert_page_encoder_failure_drains<F, Fut>(write: F)
where
    F: FnOnce(futures::stream::FuturesOrdered<lance_encoding::encoder::EncodeTask>) -> Fut,
    Fut: std::future::Future<Output = lance_core::Result<()>>,
{
    let started = std::sync::Arc::new(tokio::sync::Notify::new());
    let failed = std::sync::Arc::new(tokio::sync::Notify::new());
    let release = std::sync::Arc::new(tokio::sync::Notify::new());
    let finished = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut tasks = futures::stream::FuturesOrdered::new();
    let start_wait = started.clone();
    let first_failed = failed.clone();
    tasks.push_back(Box::pin(async move {
        start_wait.notified().await;
        first_failed.notify_one();
        Err(lance_core::Error::execution("first page encoder failed"))
    }) as lance_encoding::encoder::EncodeTask);
    let finish = finished.clone();
    let continue_work = release.clone();
    tasks.push_back(Box::pin(async move {
        started.notify_one();
        continue_work.notified().await;
        finish.store(true, std::sync::atomic::Ordering::SeqCst);
        Err(lance_core::Error::execution("later page encoder failed"))
    }) as lance_encoding::encoder::EncodeTask);
    let operation = write(tasks);
    tokio::pin!(operation);
    tokio::select! {
        biased;
        result = &mut operation => panic!("writer returned before the remaining encoder drained: {result:?}"),
        _ = failed.notified() => {},
    }
    assert!(!finished.load(std::sync::atomic::Ordering::SeqCst));
    assert!(matches!(
        futures::poll!(&mut operation),
        std::task::Poll::Pending
    ));
    release.notify_one();
    let error = operation.await.unwrap_err();
    assert!(matches!(error, lance_core::Error::Execution { .. }));
    assert!(error.to_string().contains("first page encoder failed"));
    assert!(finished.load(std::sync::atomic::Ordering::SeqCst));
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::ptr::NonNull;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::reader::{FileReader, FileReaderOptions, ReaderProjection, describe_encoding};
    use crate::testing::FsFixture;
    use crate::version::ConcreteFileVersion;
    use crate::versions;
    use crate::writer::{
        ENV_LANCE_FILE_WRITER_MAX_PAGE_BYTES, FieldTypeMismatch, FileWriter, FileWriterOptions,
    };
    use arrow_array::builder::{Float32Builder, Int32Builder, StringDictionaryBuilder};
    use arrow_array::types::{Float16Type, Float64Type, Int32Type};
    use arrow_array::{
        Array, ArrayRef, ArrowPrimitiveType, FixedSizeListArray, Float16Array, Float32Array,
        Int32Array, Int64Array, LargeBinaryArray, ListArray, RecordBatch, RecordBatchReader,
        StringArray, StructArray, UInt32Array, UInt64Array,
    };
    use arrow_buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
    use arrow_schema::{
        DataType, Field, Field as ArrowField, Fields as ArrowFields, Schema, Schema as ArrowSchema,
    };
    use futures::TryStreamExt;
    use lance_arrow::json::{ARROW_JSON_EXT_NAME, JSON_EXT_NAME, JsonArray, json_field};
    use lance_arrow::{ARROW_EXT_NAME_KEY, FixedSizeListArrayExt};
    use lance_core::cache::LanceCache;
    use lance_core::datatypes::Schema as LanceSchema;
    use lance_core::utils::tempfile::TempObjFile;
    use lance_datagen::{BatchCount, RowCount, array, gen_batch};
    use lance_encoding::compression_config::{CompressionFieldParams, CompressionParams};
    use lance_encoding::constants::{
        ALP_META_KEY, BSS_META_KEY, COMPRESSION_META_KEY, DICT_DIVISOR_META_KEY,
        DICT_SIZE_RATIO_META_KEY, MINICHUNK_SIZE_META_KEY, PACKED_STRUCT_META_KEY,
        RLE_THRESHOLD_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
        STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_SPARSE,
    };
    use lance_encoding::decoder::{DecoderPlugins, FilterExpression, PageEncoding, PageInfo};
    use lance_encoding::encoder::{
        BatchEncoder, ColumnIndexSequence, EncodingOptions, FieldEncodingContext, OutOfLineBuffers,
        encode_batch,
    };
    use lance_encoding::format::{metadata, metadata::compressive_encoding::Compression, pb23};
    use lance_encoding::repdef::RepDefBuilder;
    use lance_io::ReadBatchParams;
    use lance_io::storage::Storage;
    use lance_io::traits::Writer;
    use lance_io::utils::CachedFileSize;
    use rstest::rstest;

    fn create_writer(
        object_writer: Box<dyn Writer>,
        schema: LanceSchema,
        version: ConcreteFileVersion,
        options: FileWriterOptions,
    ) -> lance_core::Result<FileWriter> {
        versions::create_writer(version, object_writer, schema, options)
    }

    #[rstest]
    #[tokio::test]
    async fn metadata_size_opens_current_file_in_one_read(
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        let fs = FsFixture::default();
        let num_columns = 128;
        let arrow_schema = Arc::new(ArrowSchema::new(
            (0..num_columns)
                .map(|index| ArrowField::new(format!("value_{index}"), DataType::Int32, false))
                .collect::<Vec<_>>(),
        ));
        let schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
        let batch = RecordBatch::try_new(
            arrow_schema,
            (0..num_columns)
                .map(|index| {
                    Arc::new(Int32Array::from(vec![index, index + 1, index + 2])) as ArrayRef
                })
                .collect(),
        )
        .unwrap();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            schema,
            version,
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        let result = writer.finish_with_metadata_size().await.unwrap();
        let summary = result.summary();
        assert!(result.metadata_size_bytes().get() >= crate::reader::FOOTER_LEN as u64);
        assert!(result.metadata_size_bytes().get() <= summary.size_bytes);

        fs.storage.io_stats_incremental();
        let scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::new(summary.size_bytes))
            .await
            .unwrap()
            .with_metadata_read_size(result.metadata_size_bytes().get() as usize)
            .unwrap();
        let metadata = FileReader::read_all_metadata(&scheduler).await.unwrap();
        let stats = fs.storage.io_stats_incremental();
        assert_eq!(metadata.num_rows, 3);
        assert_eq!(stats.read_iops, 1);
    }

    fn create_v2_1_writer_with_compression(
        object_writer: Box<dyn Writer>,
        schema: LanceSchema,
        options: FileWriterOptions,
        compression: CompressionParams,
    ) -> lance_core::Result<FileWriter> {
        versions::v2_1::create_writer_with_compression(object_writer, schema, options, compression)
            .map(Into::into)
    }

    fn create_v2_3_writer_with_compression(
        object_writer: Box<dyn Writer>,
        schema: LanceSchema,
        options: FileWriterOptions,
        compression: CompressionParams,
    ) -> lance_core::Result<FileWriter> {
        versions::v2_3::create_writer_with_compression(object_writer, schema, options, compression)
            .map(Into::into)
    }

    fn create_minichunk_writer(
        version: ConcreteFileVersion,
        writer: Box<dyn Writer>,
        schema: LanceSchema,
        params: CompressionParams,
    ) -> lance_core::Result<FileWriter> {
        let options = FileWriterOptions::default();
        match version {
            ConcreteFileVersion::V2_1 => {
                create_v2_1_writer_with_compression(writer, schema, options, params)
            }
            ConcreteFileVersion::V2_2 => {
                versions::v2_2::create_writer_with_compression(writer, schema, options, params)
                    .map(Into::into)
            }
            ConcreteFileVersion::V2_3 => {
                create_v2_3_writer_with_compression(writer, schema, options, params)
            }
            _ => panic!("expected a structural writer"),
        }
    }

    async fn write_minichunk_fixture(
        fs: &FsFixture,
        version: ConcreteFileVersion,
        batch: &RecordBatch,
        params: CompressionParams,
    ) -> FileReader {
        let object_writer = fs.storage.create(&fs.tmp_path).await.unwrap();
        let schema = LanceSchema::try_from(batch.schema_ref().as_ref()).unwrap();
        let mut writer = create_minichunk_writer(version, object_writer, schema, params).unwrap();
        writer.write_batch(batch).await.unwrap();
        let summary = writer.finish().await.unwrap();
        let file = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::new(summary.size_bytes))
            .await
            .unwrap();
        FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap()
    }

    async fn minichunk_words(
        fs: &FsFixture,
        page: &PageInfo,
        version: ConcreteFileVersion,
    ) -> Vec<u32> {
        let (offset, size) = page.buffer_offsets_and_sizes[0];
        let bytes = fs
            .storage
            .open(&fs.tmp_path)
            .await
            .unwrap()
            .get_range_u64(offset..offset + size)
            .await
            .unwrap();
        if version == ConcreteFileVersion::V2_1 {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|word| u32::from(u16::from_le_bytes(*word)))
                .collect()
        } else {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect()
        }
    }

    fn minichunk_value_encoding(page: &PageInfo) -> &metadata::compressive_encoding::Compression {
        let encoding = match &page.encoding {
            PageEncoding::Structural(page) => {
                let Some(metadata::page_layout::Layout::MiniBlockLayout(layout)) = &page.layout
                else {
                    panic!("expected a mini-block page");
                };
                &layout.value_compression
            }
            PageEncoding::Planar(page) => {
                let Some(pb23::value_plane::Codec::Chunked(values)) =
                    page.values.as_ref().unwrap().codec.as_ref()
                else {
                    panic!("expected chunked planar values");
                };
                &values.compression
            }
            _ => panic!("expected a structural page"),
        };
        encoding.as_ref().unwrap().compression.as_ref().unwrap()
    }

    async fn assert_minichunk_scan_and_take(reader: &FileReader, batch: &RecordBatch) {
        let rows = batch.num_rows() as u32;
        let indices = UInt32Array::from(vec![0, 1, rows / 4, rows / 2, rows * 3 / 4, rows - 1]);
        let taken = arrow_select::take::take_record_batch(batch, &indices).unwrap();
        for (selection, expected) in [
            (ReadBatchParams::RangeFull, batch),
            (ReadBatchParams::Indices(indices), &taken),
        ] {
            let batches = reader
                .read_stream(selection, 4096, 2, FilterExpression::no_filter())
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let actual =
                arrow_select::concat::concat_batches(batch.schema_ref(), &batches).unwrap();
            assert_eq!(&actual, expected);
        }
    }

    #[rstest]
    #[case::default_flat(None, "none", 9)]
    #[case::default_inline(None, "zstd", 10)]
    #[case::target_4k(Some(4096), "zstd", 9)]
    #[case::target_8k_inline(Some(8192), "zstd", 10)]
    #[case::target_32k(Some(32768), "zstd", 12)]
    #[case::target_64k(Some(65536), "lz4", 13)]
    #[case::target_256k(Some(262144), "zstd", 15)]
    #[case::target_32k_uncompressed(Some(32768), "none", 12)]
    #[case::above_count_limit(Some(1048576), "none", 15)]
    #[tokio::test]
    async fn test_fixed_width_minichunk_size_in_file(
        #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)]
        version: ConcreteFileVersion,
        #[case] target: Option<u64>,
        #[case] codec: &str,
        #[case] log_values: u32,
    ) {
        let values_per_chunk = 1usize << log_values;
        // Give inline bitpacking whole 1024-value units, including when the
        // requested General chunk size would be different. Its estimator
        // charges a full packed unit for a partial tail.
        let rows = (2 * values_per_chunk).max(4096) + 1024;
        // All values need 63 bits and have shared high bytes. RLE and dictionary
        // are inapplicable, but inline bitpacking and general compression both help.
        let array = Int64Array::from_iter_values((0..rows).map(|row| (1_i64 << 62) | row as i64));
        let mut metadata = HashMap::from([
            (COMPRESSION_META_KEY.into(), codec.into()),
            (BSS_META_KEY.into(), "off".into()),
            (DICT_DIVISOR_META_KEY.into(), "1000000".into()),
            (RLE_THRESHOLD_META_KEY.into(), "0".into()),
        ]);
        if let Some(target) = target {
            metadata.insert(MINICHUNK_SIZE_META_KEY.into(), target.to_string());
        }
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("data", DataType::Int64, false).with_metadata(metadata),
        ]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(array)]).unwrap();
        let fs = FsFixture::default();
        let mut params = CompressionParams::new();
        if target.is_some() {
            params.columns.insert(
                "data".into(),
                CompressionFieldParams {
                    minichunk_size: Some(16384),
                    ..Default::default()
                },
            );
        }
        let reader = write_minichunk_fixture(&fs, version, &batch, params).await;
        let pages = &reader.metadata().column_infos[0].page_infos;
        assert_eq!(pages.len(), 1);
        let page = &pages[0];
        let words = minichunk_words(&fs, page, version).await;
        assert_eq!(words.len(), rows.div_ceil(values_per_chunk));
        let (tail, chunks) = words.split_last().unwrap();
        assert!(
            chunks.iter().all(|word| word & 15 == log_values),
            "{words:?}"
        );
        if !rows.is_multiple_of(values_per_chunk) {
            assert_eq!(tail & 15, 0);
        }
        let encoding = minichunk_value_encoding(page);
        if codec == "none" {
            assert!(matches!(encoding, Compression::Flat(_)), "{encoding:?}");
            assert_eq!(((words[0] >> 4) + 1) as usize * 8, 8 + values_per_chunk * 8);
        } else {
            let Compression::General(general) = encoding else {
                panic!("expected {codec} compression, got {encoding:?}");
            };
            let expected_scheme = if codec == "zstd" {
                metadata::CompressionScheme::Zstd
            } else {
                metadata::CompressionScheme::Lz4
            };
            assert_eq!(
                general.compression.as_ref().unwrap().scheme,
                expected_scheme as i32
            );
            let inner = general
                .values
                .as_ref()
                .unwrap()
                .compression
                .as_ref()
                .unwrap();
            if log_values == 10 {
                assert!(
                    matches!(inner, Compression::InlineBitpacking(_)),
                    "{inner:?}"
                );
            } else {
                assert!(matches!(inner, Compression::Flat(_)), "{inner:?}");
            }
            assert!(page.buffer_offsets_and_sizes[1].1 < (rows * 8) as u64);
        }
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    #[tokio::test]
    async fn test_integer_bitpacking_respects_explicit_minichunk_size() {
        // Unique, full-width values select Flat on the configured paths. Their
        // constant stride selects IntegerBitpacking with the default settings.
        let rows = 769_usize;
        let values: ArrayRef = Arc::new(Int64Array::from_iter_values(
            (0..rows).map(|row| i64::MIN + row as i64),
        ));
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("default", DataType::Int64, false),
            ArrowField::new("metadata", DataType::Int64, false).with_metadata(HashMap::from([(
                MINICHUNK_SIZE_META_KEY.into(),
                "2048".into(),
            )])),
            ArrowField::new("programmatic", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(schema, vec![values; 3]).unwrap();
        let mut params = CompressionParams::new();
        params.columns.insert(
            "programmatic".into(),
            CompressionFieldParams {
                minichunk_size: Some(1024),
                ..Default::default()
            },
        );
        let fs = FsFixture::default();
        let version = ConcreteFileVersion::V2_3;
        let reader = write_minichunk_fixture(&fs, version, &batch, params).await;
        let columns = &reader.metadata().column_infos;
        assert!(matches!(
            minichunk_value_encoding(&columns[0].page_infos[0]),
            Compression::IntegerBitpacking(_)
        ));
        for (column, log_values) in columns[1..].iter().zip([8, 7]) {
            assert_eq!(column.page_infos.len(), 1);
            let page = &column.page_infos[0];
            assert!(matches!(
                minichunk_value_encoding(page),
                Compression::Flat(_)
            ));
            let words = minichunk_words(&fs, page, version).await;
            assert_eq!(words.len(), rows.div_ceil(1 << log_values));
            let (tail, full) = words.split_last().unwrap();
            assert!(full.iter().all(|word| word & 15 == log_values));
            assert_eq!(tail & 15, 0);
        }
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    #[tokio::test]
    async fn test_v2_3_rle_singleton_minichunk_size_respects_final_chunk() {
        // No adjacent values are equal. The repeated bit patterns still let
        // the RLE child codecs win when their chunk boundaries are compatible.
        let values: ArrayRef = Arc::new(Int64Array::from_iter_values(
            (0..800).map(|row| i64::MIN + row % 2),
        ));
        let fields = [("two_chunks", "4096"), ("one_chunk", "8192")].map(|(name, target)| {
            ArrowField::new(name, DataType::Int64, false).with_metadata(HashMap::from([
                (COMPRESSION_META_KEY.into(), "zstd".into()),
                (BSS_META_KEY.into(), "off".into()),
                (DICT_DIVISOR_META_KEY.into(), "1000000".into()),
                (MINICHUNK_SIZE_META_KEY.into(), target.into()),
            ]))
        });
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(fields.to_vec())),
            vec![values; fields.len()],
        )
        .unwrap();
        let version = ConcreteFileVersion::V2_3;
        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(&fs, version, &batch, CompressionParams::new()).await;
        let pages = &reader.metadata().column_infos;
        let two_chunks = &pages[0].page_infos[0];
        let words = minichunk_words(&fs, two_chunks, version).await;
        assert_eq!(
            words.iter().map(|word| word & 15).collect::<Vec<_>>(),
            [9, 0]
        );
        let Compression::General(general) = minichunk_value_encoding(two_chunks) else {
            panic!("expected General on the requested 512-value chunks");
        };
        assert!(matches!(
            general.values.as_ref().unwrap().compression.as_ref(),
            Some(Compression::Flat(_))
        ));

        // The RLE byte budget fits all 800 singleton runs in one final chunk.
        let one_chunk = &pages[1].page_infos[0];
        assert_eq!(minichunk_words(&fs, one_chunk, version).await.len(), 1);
        let encoding = minichunk_value_encoding(one_chunk);
        let inner = match encoding {
            Compression::General(general) => general
                .values
                .as_ref()
                .unwrap()
                .compression
                .as_ref()
                .unwrap(),
            other => other,
        };
        assert!(matches!(inner, Compression::Rle(_)), "{encoding:?}");
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    /// An explicit `lz4` or `zstd` request keeps the 2.3 codecs that store
    /// these columns smaller: integer bitpacking for ids, plain index codecs
    /// for dictionary indices, and FSST for short text.
    #[rstest]
    #[case::lz4("lz4")]
    #[case::zstd("zstd")]
    #[tokio::test]
    async fn test_v2_3_explicit_general_compression_keeps_domain_codecs(#[case] codec: &str) {
        let rows = 100_000_usize;
        let ids = UInt64Array::from_iter_values(0..rows as u64);
        // Fifty distinct values with no runs, so the page uses a dictionary.
        let categories = arrow_array::Float64Array::from_iter_values(
            (0..rows).map(|row| (row * 7 % 50) as f64 + 0.5),
        );
        // Distinct passages of a few hundred bytes drawn from a small vocabulary.
        let words = [
            "the",
            "history",
            "of",
            "city",
            "river",
            "was",
            "founded",
            "in",
            "century",
            "population",
            "grew",
            "during",
            "industrial",
            "railway",
            "region",
            "markets",
        ];
        let text = StringArray::from_iter_values((0..rows / 25).map(|row| {
            let mut state = (row as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            (0..60)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    words[(state % words.len() as u64) as usize]
                })
                .collect::<Vec<_>>()
                .join(" ")
        }));
        let compression = HashMap::from([(COMPRESSION_META_KEY.into(), codec.into())]);
        let mut text_metadata = compression.clone();
        text_metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.into(),
            STRUCTURAL_ENCODING_FULLZIP.into(),
        );
        text_metadata.insert(DICT_DIVISOR_META_KEY.into(), "1000000".into());
        let fields = [
            ArrowField::new("id", DataType::UInt64, false).with_metadata(compression.clone()),
            ArrowField::new("category", DataType::Float64, false).with_metadata(compression),
        ];
        let numeric = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(fields.to_vec())),
            vec![Arc::new(ids), Arc::new(categories)],
        )
        .unwrap();
        let text = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new("text", DataType::Utf8, false).with_metadata(text_metadata),
            ])),
            vec![Arc::new(text)],
        )
        .unwrap();
        let version = ConcreteFileVersion::V2_3;

        let fs = FsFixture::default();
        let reader =
            write_minichunk_fixture(&fs, version, &numeric, CompressionParams::new()).await;
        let columns = &reader.metadata().column_infos;
        for page in columns[0].page_infos.iter() {
            assert!(
                matches!(
                    minichunk_value_encoding(page),
                    Compression::IntegerBitpacking(_)
                ),
                "{:?}",
                minichunk_value_encoding(page)
            );
        }
        let id_bytes: u64 = columns[0]
            .page_infos
            .iter()
            .flat_map(|page| page.buffer_offsets_and_sizes.iter().map(|(_, size)| size))
            .sum();
        assert!(id_bytes < (rows as u64) * 8 / 16, "{id_bytes} bytes");
        for page in columns[1].page_infos.iter() {
            let PageEncoding::Planar(layout) = &page.encoding else {
                panic!("expected a planar page");
            };
            let Some(pb23::value_plane::Codec::Chunked(values)) =
                layout.values.as_ref().unwrap().codec.as_ref()
            else {
                panic!("expected chunked dictionary values");
            };
            assert!(
                values.dictionary.is_some(),
                "expected dictionary indices: {values:?}"
            );
            let indices = match minichunk_value_encoding(page) {
                Compression::General(general) => general
                    .values
                    .as_ref()
                    .unwrap()
                    .compression
                    .as_ref()
                    .unwrap(),
                other => other,
            };
            assert!(
                !matches!(indices, Compression::ByteStreamSplit(_)),
                "{indices:?}"
            );
        }
        assert_minichunk_scan_and_take(&reader, &numeric).await;

        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(&fs, version, &text, CompressionParams::new()).await;
        for page in reader.metadata().column_infos[0].page_infos.iter() {
            let PageEncoding::Planar(layout) = &page.encoding else {
                panic!("expected a planar page");
            };
            let Some(pb23::value_plane::Codec::Zipped(values)) =
                layout.values.as_ref().unwrap().codec.as_ref()
            else {
                panic!("expected zipped text values, got {layout:?}");
            };
            assert!(
                matches!(
                    values.compression.as_ref().unwrap().compression,
                    Some(Compression::Fsst(_))
                ),
                "{:?}",
                values.compression
            );
        }
        assert_minichunk_scan_and_take(&reader, &text).await;
    }

    /// Lance 2.1 and 2.2 writers keep the requested codec: short text stays
    /// per-value zstd and automatic BSS still splits integers.
    #[rstest]
    #[tokio::test]
    async fn test_explicit_general_compression_unchanged_before_v2_3(
        #[values(ConcreteFileVersion::V2_1, ConcreteFileVersion::V2_2)]
        version: ConcreteFileVersion,
    ) {
        let rows = 12_000;
        let text = StringArray::from_iter_values((0..rows).map(|i| format!("compressme{i}")));
        // A few varying low bytes, which pass the BSS entropy check.
        let ints =
            Int32Array::from_iter_values((0..rows).map(|row| 0x1000_0000 + (row * 37 % 4096)));
        let metadata = |structural: &str| {
            HashMap::from([
                (COMPRESSION_META_KEY.into(), "zstd".into()),
                (STRUCTURAL_ENCODING_META_KEY.into(), structural.into()),
                (DICT_DIVISOR_META_KEY.into(), "1000000".into()),
                (DICT_SIZE_RATIO_META_KEY.into(), "0.0001".into()),
            ])
        };
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("text", DataType::Utf8, false)
                .with_metadata(metadata(STRUCTURAL_ENCODING_FULLZIP)),
            ArrowField::new("ints", DataType::Int32, false)
                .with_metadata(metadata(STRUCTURAL_ENCODING_MINIBLOCK)),
        ]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(text), Arc::new(ints)]).unwrap();

        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(&fs, version, &batch, CompressionParams::new()).await;
        let columns = &reader.metadata().column_infos;
        for page in columns[0].page_infos.iter() {
            let PageEncoding::Structural(layout) = &page.encoding else {
                panic!("expected a structural page");
            };
            let Some(metadata::page_layout::Layout::FullZipLayout(full_zip)) = &layout.layout
            else {
                panic!("expected a full-zip page, got {layout:?}");
            };
            let compression = full_zip.value_compression.as_ref().unwrap();
            let Some(Compression::General(general)) = &compression.compression else {
                panic!("expected per-value zstd, got {compression:?}");
            };
            assert_eq!(
                general.compression.as_ref().unwrap().scheme,
                metadata::CompressionScheme::Zstd as i32
            );
        }
        for page in columns[1].page_infos.iter() {
            let Compression::General(general) = minichunk_value_encoding(page) else {
                panic!("expected General, got {:?}", minichunk_value_encoding(page));
            };
            let inner = general
                .values
                .as_ref()
                .unwrap()
                .compression
                .as_ref()
                .unwrap();
            assert!(
                matches!(inner, Compression::ByteStreamSplit(_)),
                "{inner:?}"
            );
        }
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    /// Integer bitpacking compares itself with a measured RLE fallback whose
    /// chunks hold different value counts. The definition levels written with
    /// the selected chunks must follow that exact partition.
    #[tokio::test]
    async fn test_v2_3_measured_rle_fallback_with_non_uniform_chunks_round_trips() {
        let values = Int64Array::from_iter((0_i64..2048).map(|i| match i {
            1333 => None,
            0..960 if i % 2 == 0 => Some(i64::MIN),
            0..960 => Some(i64::MAX - 77),
            _ => Some(17),
        }));
        let field =
            ArrowField::new("values", DataType::Int64, true).with_metadata(HashMap::from([
                (COMPRESSION_META_KEY.into(), "zstd".into()),
                (
                    STRUCTURAL_ENCODING_META_KEY.into(),
                    STRUCTURAL_ENCODING_MINIBLOCK.into(),
                ),
                (DICT_DIVISOR_META_KEY.into(), "1000000".into()),
                (DICT_SIZE_RATIO_META_KEY.into(), "0.0001".into()),
            ]));
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(values)]).unwrap();

        let fs = FsFixture::default();
        crate::testing::write_lance_file(
            arrow_array::RecordBatchIterator::new([Ok(batch.clone())], schema),
            &fs,
            ConcreteFileVersion::V2_3,
            FileWriterOptions::default(),
        )
        .await;
        let batches = crate::testing::read_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FilterExpression::no_filter(),
        )
        .await;
        let actual = arrow_select::concat::concat_batches(batch.schema_ref(), &batches).unwrap();
        assert_eq!(actual, batch);
    }

    /// Pages of at least 8 MiB compress asynchronously. With definition levels
    /// they must still consider integer bitpacking against the General codec.
    #[tokio::test]
    async fn test_v2_3_large_nullable_page_keeps_integer_bitpacking() {
        let rows = 1_100_000_i64;
        // A null slot breaks the stride of its chunk, so keep nulls sparse.
        let values = Int64Array::from_iter(
            (0..rows).map(|i| (i % 100_003 != 7).then_some(1_000_000_000 + i * 3)),
        );
        let field =
            ArrowField::new("values", DataType::Int64, true).with_metadata(HashMap::from([
                (COMPRESSION_META_KEY.into(), "zstd".into()),
                (
                    STRUCTURAL_ENCODING_META_KEY.into(),
                    STRUCTURAL_ENCODING_MINIBLOCK.into(),
                ),
            ]));
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field])),
            vec![Arc::new(values)],
        )
        .unwrap();
        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(
            &fs,
            ConcreteFileVersion::V2_3,
            &batch,
            CompressionParams::new(),
        )
        .await;
        let pages = &reader.metadata().column_infos[0].page_infos;
        assert_eq!(pages.len(), 1);
        assert!(
            matches!(
                minichunk_value_encoding(&pages[0]),
                Compression::IntegerBitpacking(_)
            ),
            "{:?}",
            minichunk_value_encoding(&pages[0])
        );
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    #[tokio::test]
    async fn test_v2_3_minichunk_float_codec_precedence() {
        let rows = 16 * 1024 + 37;
        // The first 64 values used in the entropy check vary in only two bytes,
        // each with eight equally frequent byte values (1.5 bits/byte on average).
        let values: ArrayRef = Arc::new(Float32Array::from_iter_values(
            (0..rows).map(|i| (i + 1024) as f32 * 0.25),
        ));
        let fields = [
            ("auto_small", "zstd", "auto", "auto", 4096),
            ("auto_large", "zstd", "auto", "off", 32768),
            ("force_alp", "zstd", "on", "off", 32768),
            ("force_split", "lz4", "auto", "on", 65536),
            ("force_none", "none", "on", "on", 65536),
        ]
        .map(|(name, compression, alp, bss, target)| {
            ArrowField::new(name, DataType::Float32, false).with_metadata(HashMap::from([
                (COMPRESSION_META_KEY.into(), compression.into()),
                (ALP_META_KEY.into(), alp.into()),
                (BSS_META_KEY.into(), bss.into()),
                (MINICHUNK_SIZE_META_KEY.into(), target.to_string()),
            ]))
        });
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(fields.to_vec())),
            vec![values; fields.len()],
        )
        .unwrap();
        let version = ConcreteFileVersion::V2_3;
        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(&fs, version, &batch, CompressionParams::new()).await;
        let columns = &reader.metadata().column_infos;
        for (column, expected_log) in columns.iter().zip([10, 13, 10, 14, 14]) {
            let page = &column.page_infos[0];
            let words = minichunk_words(&fs, page, version).await;
            assert_eq!(words[0] & 15, expected_log);
        }
        let encoding = |i: usize| minichunk_value_encoding(&columns[i].page_infos[0]);
        let inner = |i| match encoding(i) {
            Compression::General(general) => general
                .values
                .as_ref()
                .unwrap()
                .compression
                .as_ref()
                .unwrap(),
            other => other,
        };
        assert!(matches!(inner(0), Compression::Alp(_)), "{:?}", encoding(0));
        assert!(
            matches!(encoding(1), Compression::General(_))
                && matches!(inner(1), Compression::Flat(_)),
            "{:?}",
            encoding(1)
        );
        assert!(matches!(inner(2), Compression::Alp(_)), "{:?}", encoding(2));
        assert!(
            matches!(encoding(3), Compression::General(_))
                && matches!(inner(3), Compression::ByteStreamSplit(_)),
            "{:?}",
            encoding(3)
        );
        assert!(
            matches!(encoding(4), Compression::Flat(_)),
            "{:?}",
            encoding(4)
        );
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    /// Half-precision floats in `[1, 2)` keep the sign and exponent in their
    /// high byte, which 16-bit byte stream split turns into a constant stream.
    fn half_float_column(kind: &str, fsl: bool, nullable: bool) -> (ArrowField, ArrayRef) {
        let rows = 4099;
        let dimension = if fsl { 3 } else { 1 };
        let words: Vec<u16> = (0..rows * dimension)
            .map(|index| 0x3c00 | ((index * 37) % 1021) as u16)
            .collect();
        let validity =
            nullable.then(|| NullBuffer::from_iter((0..words.len()).map(|i| i % 11 != 3)));
        let (item_type, mut item_metadata) = match kind {
            "float16" => (DataType::Float16, HashMap::new()),
            "bfloat16" => (
                DataType::FixedSizeBinary(2),
                HashMap::from([
                    (
                        ARROW_EXT_NAME_KEY.to_string(),
                        lance_arrow::bfloat16::BFLOAT16_EXT_NAME.to_string(),
                    ),
                    (lance_arrow::ARROW_EXT_META_KEY.to_string(), String::new()),
                ]),
            ),
            "fixed_size_binary" => (DataType::FixedSizeBinary(2), HashMap::new()),
            _ => unreachable!(),
        };
        // Both types store the 16-bit patterns as two little-endian bytes.
        let items = arrow_array::make_array(
            arrow_data::ArrayData::try_new(
                item_type.clone(),
                words.len(),
                validity.map(|validity| validity.into_inner().into_inner()),
                0,
                vec![Buffer::from_vec(words)],
                vec![],
            )
            .unwrap(),
        );
        let compression = HashMap::from([
            (COMPRESSION_META_KEY.to_string(), "zstd".to_string()),
            (BSS_META_KEY.to_string(), "auto".to_string()),
        ]);
        if !fsl {
            item_metadata.extend(compression);
            let field = ArrowField::new("value", item_type, nullable).with_metadata(item_metadata);
            return (field, items);
        }
        let item = Arc::new(ArrowField::new("item", item_type, true).with_metadata(item_metadata));
        let list = FixedSizeListArray::new(item, dimension, items, None);
        let field =
            ArrowField::new("value", list.data_type().clone(), false).with_metadata(compression);
        (field, Arc::new(list))
    }

    fn inner_value_compression(encoding: &Compression) -> &Compression {
        match encoding {
            Compression::FixedSizeList(list) => {
                inner_value_compression(list.values.as_ref().unwrap().compression.as_ref().unwrap())
            }
            Compression::General(general) => inner_value_compression(
                general
                    .values
                    .as_ref()
                    .unwrap()
                    .compression
                    .as_ref()
                    .unwrap(),
            ),
            other => other,
        }
    }

    #[rstest]
    #[case::float16(ConcreteFileVersion::V2_3, "float16", false, false, true)]
    #[case::float16_nullable(ConcreteFileVersion::V2_3, "float16", false, true, true)]
    #[case::float16_fsl(ConcreteFileVersion::V2_3, "float16", true, false, true)]
    #[case::float16_fsl_nullable(ConcreteFileVersion::V2_3, "float16", true, true, true)]
    #[case::bfloat16(ConcreteFileVersion::V2_3, "bfloat16", false, false, true)]
    #[case::bfloat16_fsl(ConcreteFileVersion::V2_3, "bfloat16", true, false, true)]
    #[case::plain_fixed_size_binary(
        ConcreteFileVersion::V2_3,
        "fixed_size_binary",
        false,
        false,
        false
    )]
    #[case::plain_fixed_size_binary_fsl(
        ConcreteFileVersion::V2_3,
        "fixed_size_binary",
        true,
        false,
        false
    )]
    #[case::stable_v2_1_float16(ConcreteFileVersion::V2_1, "float16", false, false, false)]
    #[case::stable_v2_2_float16(ConcreteFileVersion::V2_2, "float16", false, false, false)]
    #[case::stable_v2_2_bfloat16_fsl(ConcreteFileVersion::V2_2, "bfloat16", true, false, false)]
    #[tokio::test]
    async fn test_half_float_byte_stream_split(
        #[case] version: ConcreteFileVersion,
        #[case] kind: &str,
        #[case] fsl: bool,
        #[case] nullable: bool,
        #[case] expect_split: bool,
    ) {
        let (field, array) = half_float_column(kind, fsl, nullable);
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(&fs, version, &batch, CompressionParams::new()).await;
        for page in reader.metadata().column_infos[0].page_infos.iter() {
            let compression = minichunk_value_encoding(page);
            let leaf = inner_value_compression(compression);
            if expect_split {
                assert_eq!(
                    leaf,
                    &Compression::ByteStreamSplit(metadata::ByteStreamSplit { bits_per_value: 16 }),
                    "{compression:?}"
                );
            } else {
                assert!(
                    !matches!(leaf, Compression::ByteStreamSplit(_)),
                    "{compression:?}"
                );
            }
        }
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    #[rstest]
    #[case::v2_2_dense(ConcreteFileVersion::V2_2, false, false)]
    #[case::v2_3_dense(ConcreteFileVersion::V2_3, false, false)]
    #[case::v2_3_sparse(ConcreteFileVersion::V2_3, true, false)]
    #[case::v2_3_sparse_split(ConcreteFileVersion::V2_3, true, true)]
    #[tokio::test]
    async fn test_nested_minichunk_size_at_leaf(
        #[case] version: ConcreteFileVersion,
        #[case] sparse: bool,
        #[case] bss: bool,
    ) {
        let rows = 400;
        let mut values = Vec::new();
        let mut offsets = vec![0];
        let mut validity = Vec::with_capacity(rows);
        for row in 0..rows {
            let valid = row % 11 != 0;
            validity.push(valid);
            if valid && row % 13 != 0 {
                values.extend((0..257).map(|item| {
                    (item % 61 != 0).then_some((1_i64 << 62) | (row * 257 + item) as i64)
                }));
            }
            offsets.push(values.len() as i32);
        }
        let leaf: ArrayRef = if bss {
            Arc::new(Float32Array::from_iter(values.into_iter().map(|value| {
                value.map(|value| (value & ((1 << 62) - 1)) as f32 / 100.0)
            })))
        } else {
            Arc::new(Int64Array::from(values))
        };
        let item = Arc::new(
            ArrowField::new("item", leaf.data_type().clone(), true).with_metadata(HashMap::from([
                (MINICHUNK_SIZE_META_KEY.into(), "262144".into()),
                (
                    COMPRESSION_META_KEY.into(),
                    if bss { "lz4" } else { "zstd" }.into(),
                ),
                (BSS_META_KEY.into(), if bss { "on" } else { "off" }.into()),
                (DICT_DIVISOR_META_KEY.into(), "1000000".into()),
                (RLE_THRESHOLD_META_KEY.into(), "0".into()),
            ])),
        );
        let list = ListArray::new(
            item,
            OffsetBuffer::new(offsets.into()),
            leaf,
            Some(validity.into()),
        );
        let value_field = Arc::new(ArrowField::new("value", list.data_type().clone(), true));
        let structure = StructArray::from(vec![(value_field, Arc::new(list) as ArrayRef)]);
        let root = ArrowField::new("data", structure.data_type().clone(), false).with_metadata(
            HashMap::from([
                (MINICHUNK_SIZE_META_KEY.into(), "4096".into()),
                (
                    STRUCTURAL_ENCODING_META_KEY.into(),
                    if sparse {
                        STRUCTURAL_ENCODING_SPARSE
                    } else {
                        STRUCTURAL_ENCODING_MINIBLOCK
                    }
                    .into(),
                ),
            ]),
        );
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![root])),
            vec![Arc::new(structure)],
        )
        .unwrap();
        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(&fs, version, &batch, CompressionParams::new()).await;
        let pages = &reader.metadata().column_infos[0].page_infos;
        let mut saw_full_chunk = false;
        for page in pages.iter() {
            if let PageEncoding::Planar(layout) = &page.encoding {
                assert_eq!(layout.sparse().is_some(), sparse);
            }
            let words = minichunk_words(&fs, page, version).await;
            saw_full_chunk |= words.iter().any(|word| word & 15 == 15);
            if words.len() > 1 {
                let Compression::General(general) = minichunk_value_encoding(page) else {
                    panic!("expected general compression on the list leaf");
                };
                let inner = general
                    .values
                    .as_ref()
                    .unwrap()
                    .compression
                    .as_ref()
                    .unwrap();
                assert_eq!(matches!(inner, Compression::ByteStreamSplit(_)), bss);
            }
        }
        assert!(saw_full_chunk, "expected a persisted 32,768-value chunk");
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    #[rstest]
    #[tokio::test]
    async fn test_fixed_size_list_minichunk_size_in_file(
        #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)]
        version: ConcreteFileVersion,
    ) {
        let rows = 4099;
        let values = Int64Array::from_iter((0..rows * 4).map(|i| (i % 7 != 0).then_some(i as i64)));
        let vectors = FixedSizeListArray::new(
            Arc::new(ArrowField::new("item", DataType::Int64, true)),
            4,
            Arc::new(values),
            None,
        );
        let field = ArrowField::new("vectors", vectors.data_type().clone(), false).with_metadata(
            HashMap::from([
                (COMPRESSION_META_KEY.into(), "none".into()),
                (
                    STRUCTURAL_ENCODING_META_KEY.into(),
                    STRUCTURAL_ENCODING_MINIBLOCK.into(),
                ),
            ]),
        );
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field])),
            vec![Arc::new(vectors)],
        )
        .unwrap();
        let mut params = CompressionParams::new();
        params.columns.insert(
            "vectors".into(),
            CompressionFieldParams {
                // 2048 rows hold 64 KiB of values plus 1 KiB of item validity bits.
                minichunk_size: Some(65 * 1024),
                ..Default::default()
            },
        );
        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(&fs, version, &batch, params).await;
        let page = &reader.metadata().column_infos[0].page_infos[0];
        let words = minichunk_words(&fs, page, version).await;
        assert_eq!(
            words.iter().map(|word| word & 15).collect::<Vec<_>>(),
            [11, 11, 0]
        );
        assert!(matches!(
            minichunk_value_encoding(page),
            metadata::compressive_encoding::Compression::FixedSizeList(_)
        ));
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    /// Float tensor shapes for default codec selection of fixed-size lists.
    #[derive(Clone, Copy, Debug)]
    enum FloatTensor {
        /// f16 values widened to f32, as in Cohere embeddings.
        WidenedF16,
        /// bf16 values widened to f32.
        WidenedBf16,
        /// Full-precision f32 values with a narrow exponent range and non-zero
        /// low mantissa bits (no trailing zero bits, so ShiftedBitpacking does
        /// not apply, while BSS + LZ4 compresses the exponent/sign streams).
        NarrowExponent,
        /// Full-precision f32 noise that general compression cannot shrink.
        FullPrecision,
        /// Two-decimal values that ALP encodes exactly.
        Decimal,
        /// One-decimal values with periodic NaNs in component 0 (1.17% overall)
        /// that used to alias with a fixed-stride 32-value ALP sample.
        DecimalWithFirstComponentNans,
    }

    impl FloatTensor {
        fn values(self, count: usize) -> Vec<f32> {
            if matches!(self, Self::DecimalWithFirstComponentNans) {
                let mut x = 57u64;
                return (0..count)
                    .map(|i| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        if i % 64 == 0 && (i / 2048) % 4 != 0 {
                            f32::NAN
                        } else {
                            (x % 256) as f32 / 10.0
                        }
                    })
                    .collect();
            }
            let mut state = 0x9e37_79b9_7f4a_7c15_u64;
            let mut unit = move || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 40) as f32 / (1 << 24) as f32 - 0.5
            };
            (0..count)
                .map(|index| match self {
                    Self::WidenedF16 => {
                        <Float16Type as ArrowPrimitiveType>::Native::from_f32(unit() * 0.2).to_f32()
                    }
                    Self::WidenedBf16 => f32::from_bits(unit().to_bits() & 0xffff_0000),
                    Self::NarrowExponent => {
                        let base =
                            <Float16Type as ArrowPrimitiveType>::Native::from_f32(unit() * 0.2)
                                .to_f32()
                                .to_bits();
                        f32::from_bits(base | ((index as u32) & 1))
                    }
                    Self::FullPrecision => (unit() + unit() + unit() + unit()) * 0.05,
                    // Distinct across the page so dictionary encoding does not apply.
                    Self::Decimal => (index % 100_000) as f32 / 100.0 + (unit() * 4.0).round(),
                    Self::DecimalWithFirstComponentNans => unreachable!(),
                })
                .collect()
        }
    }

    /// The leaf codec of a fixed-size-list value plane.
    #[derive(Debug, PartialEq)]
    enum FloatLeaf {
        Split(metadata::CompressionScheme),
        Shifted,
        Alp,
        Flat,
        Other,
    }

    fn float_leaf(page: &PageInfo) -> (FloatLeaf, bool) {
        let PageEncoding::Planar(layout) = &page.encoding else {
            panic!("expected a planar page, got {:?}", page.encoding);
        };
        let (mut encoding, chunked) = match layout.values.as_ref().unwrap().codec.as_ref() {
            Some(pb23::value_plane::Codec::Chunked(values)) => {
                (values.compression.as_ref().unwrap(), true)
            }
            Some(pb23::value_plane::Codec::Zipped(values)) => {
                (values.compression.as_ref().unwrap(), false)
            }
            other => panic!("unexpected value plane {other:?}"),
        };
        while let Some(Compression::FixedSizeList(list)) = &encoding.compression {
            encoding = list.values.as_deref().unwrap();
        }
        let leaf = match encoding.compression.as_ref().unwrap() {
            Compression::General(general)
                if matches!(
                    general
                        .values
                        .as_deref()
                        .and_then(|v| v.compression.as_ref()),
                    Some(Compression::ByteStreamSplit(_))
                ) =>
            {
                FloatLeaf::Split(general.compression.as_ref().unwrap().scheme())
            }
            Compression::ShiftedBitpacking(_) => FloatLeaf::Shifted,
            Compression::Alp(_) => FloatLeaf::Alp,
            Compression::Flat(_) => FloatLeaf::Flat,
            _ => FloatLeaf::Other,
        };
        (leaf, chunked)
    }

    const LZ4_SPLIT: FloatLeaf = FloatLeaf::Split(metadata::CompressionScheme::Lz4);

    /// Lance 2.3 stores trailing-zero float tensors (such as widened f16/bf16
    /// embeddings) with lossless ShiftedBitpacking by default, and stores other
    /// compressible float tensors as chunked ByteStreamSplit + LZ4. ALP keeps
    /// precedence where it applies, and explicit codec or layout requests,
    /// small pages, wide rows and sparse pages keep their original encoding.
    #[rstest]
    #[case::widened_f16(FloatTensor::WidenedF16, 1024, 64, &[], false, FloatLeaf::Shifted)]
    #[case::widened_bf16(FloatTensor::WidenedBf16, 512, 128, &[], false, FloatLeaf::Shifted)]
    #[case::narrow_exponent_split(FloatTensor::NarrowExponent, 1024, 64, &[], false, LZ4_SPLIT)]
    #[case::full_precision(FloatTensor::FullPrecision, 1024, 64, &[], false, FloatLeaf::Flat)]
    #[case::decimal_prefers_alp(FloatTensor::Decimal, 64, 1024, &[], false, FloatLeaf::Alp)]
    #[case::decimal_first_component_nans_prefers_alp(
        FloatTensor::DecimalWithFirstComponentNans,
        64,
        1024,
        &[],
        false,
        FloatLeaf::Alp
    )]
    #[case::wide_rows(FloatTensor::NarrowExponent, 16384, 8, &[], false, FloatLeaf::Flat)]
    #[case::small_page(FloatTensor::NarrowExponent, 1024, 8, &[], false, FloatLeaf::Flat)]
    #[case::compression_none(
        FloatTensor::WidenedF16, 1024, 64, &[(COMPRESSION_META_KEY, "none")], false, FloatLeaf::Flat
    )]
    #[case::bss_off(FloatTensor::NarrowExponent, 1024, 64, &[(BSS_META_KEY, "off")], false, FloatLeaf::Flat)]
    #[case::fullzip(
        FloatTensor::NarrowExponent,
        1024,
        64,
        &[(STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_FULLZIP)],
        false,
        FloatLeaf::Flat
    )]
    #[case::zstd(
        FloatTensor::WidenedF16,
        1024,
        64,
        &[(COMPRESSION_META_KEY, "zstd"), (BSS_META_KEY, "on")],
        false,
        FloatLeaf::Split(metadata::CompressionScheme::Zstd)
    )]
    #[case::sparse_nulls(FloatTensor::NarrowExponent, 1024, 64, &[], true, FloatLeaf::Flat)]
    #[tokio::test]
    async fn test_v2_3_float_fixed_size_list_default_split(
        #[case] tensor: FloatTensor,
        #[case] dimension: i32,
        #[case] rows: usize,
        #[case] metadata: &[(&str, &str)],
        #[case] mostly_null: bool,
        #[case] expected: FloatLeaf,
    ) {
        let values = Float32Array::from(tensor.values(rows * dimension as usize));
        let nulls = mostly_null.then(|| NullBuffer::from_iter((0..rows).map(|row| row % 3 == 0)));
        let vectors = FixedSizeListArray::new(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            dimension,
            Arc::new(values),
            nulls,
        );
        let metadata = metadata
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect::<HashMap<_, _>>();
        let field =
            ArrowField::new("vectors", vectors.data_type().clone(), true).with_metadata(metadata);
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field])),
            vec![Arc::new(vectors)],
        )
        .unwrap();
        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(
            &fs,
            ConcreteFileVersion::V2_3,
            &batch,
            CompressionParams::new(),
        )
        .await;
        let page = &reader.metadata().column_infos[0].page_infos[0];
        let (leaf, chunked) = float_leaf(page);
        assert_eq!(leaf, expected, "{:?}", page.encoding);
        // Split and ALP leaves are chunked; Flat and ShiftedBitpacking wide rows stay zipped.
        assert_eq!(
            chunked,
            matches!(leaf, FloatLeaf::Split(_) | FloatLeaf::Alp) || dimension <= 64
        );
        if let PageEncoding::Planar(layout) = &page.encoding {
            assert_eq!(layout.sparse().is_some(), mostly_null);
        }
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    /// When default BSS + LZ4 is cheaper than ShiftedBitpacking on raw bytes
    /// but fails its own 15% Flat savings threshold, ShiftedBitpacking must
    /// still win instead of both candidates being dropped to Flat.
    #[tokio::test]
    async fn test_v2_3_rejected_default_split_preserves_shifted_bitpacking() {
        let rows = 4096usize;
        let dim = 64usize;
        let rows_per_chunk = 32usize;
        let num_chunks = rows / rows_per_chunk;
        let probe_chunks: [usize; 4] = std::array::from_fn(|i| i * (num_chunks - 1) / 3);
        let mut state = 0x1234_5678_9abc_def1_u64;
        // All values have 4 trailing zero bits (b = 28, ~87.5% of Flat), so
        // ShiftedBitpacking qualifies without replacing default split (< 25%
        // savings). Zeroing 18 chunks including the 4 probe points lets the
        // probe pass and puts full-page BSS+LZ4 right around 86% of Flat
        // (cheaper than ShiftedBitpacking, yet rejected by the 85% gate).
        let values: Vec<f32> = (0..rows * dim)
            .map(|idx| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let chunk = (idx / dim) / rows_per_chunk;
                if probe_chunks.contains(&chunk) || (1..=14).contains(&chunk) {
                    0.0
                } else {
                    f32::from_bits((state as u32) & !0xf)
                }
            })
            .collect();
        let vectors = FixedSizeListArray::new(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            dim as i32,
            Arc::new(Float32Array::from(values)),
            None,
        );
        let field = ArrowField::new("vectors", vectors.data_type().clone(), false).with_metadata(
            HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
            )]),
        );
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field])),
            vec![Arc::new(vectors)],
        )
        .unwrap();
        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(
            &fs,
            ConcreteFileVersion::V2_3,
            &batch,
            CompressionParams::new(),
        )
        .await;
        let page = &reader.metadata().column_infos[0].page_infos[0];
        let (leaf, chunked) = float_leaf(page);
        assert_eq!(leaf, FloatLeaf::Shifted, "{:?}", page.encoding);
        assert!(chunked);
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    /// On pages >= 8 MiB, dirty bytes inside outer null list rows must not
    /// prevent deferred_bss_config from recognizing ShiftedBitpacking.
    #[tokio::test]
    async fn test_v2_3_large_nullable_fsl_dirty_nulls_keep_shifted_bitpacking() {
        let rows = 32768usize;
        let dim = 64usize;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let values: Vec<f32> = (0..rows * dim)
            .map(|idx| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let row = idx / dim;
                if row.is_multiple_of(11) {
                    // Dirty non-zero trailing bit inside a null outer list row.
                    f32::from_bits(1)
                } else {
                    let unit = (state >> 40) as f32 / (1 << 24) as f32 - 0.5;
                    f32::from_bits(unit.to_bits() & 0xffff_0000)
                }
            })
            .collect();
        let nulls = NullBuffer::from_iter((0..rows).map(|row| !row.is_multiple_of(11)));
        let vectors = FixedSizeListArray::new(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            dim as i32,
            Arc::new(Float32Array::from(values)),
            Some(nulls),
        );
        let field = ArrowField::new("vectors", vectors.data_type().clone(), true);
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field])),
            vec![Arc::new(vectors)],
        )
        .unwrap();
        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(
            &fs,
            ConcreteFileVersion::V2_3,
            &batch,
            CompressionParams::new(),
        )
        .await;
        for page in reader.metadata().column_infos[0].page_infos.iter() {
            let (leaf, _) = float_leaf(page);
            assert_eq!(leaf, FloatLeaf::Shifted, "{:?}", page.encoding);
        }
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    /// Lance 2.2 keeps its original default for float tensors.
    #[tokio::test]
    async fn test_v2_2_float_fixed_size_list_default_unchanged() {
        let rows = 64;
        let values = Float32Array::from(FloatTensor::WidenedF16.values(rows * 1024));
        let vectors = FixedSizeListArray::new(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            1024,
            Arc::new(values),
            None,
        );
        let field = ArrowField::new("vectors", vectors.data_type().clone(), true);
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field])),
            vec![Arc::new(vectors)],
        )
        .unwrap();
        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(
            &fs,
            ConcreteFileVersion::V2_2,
            &batch,
            CompressionParams::new(),
        )
        .await;
        let page = &reader.metadata().column_infos[0].page_infos[0];
        let PageEncoding::Structural(layout) = &page.encoding else {
            panic!("expected a 2.2 structural page, got {:?}", page.encoding);
        };
        assert!(
            matches!(
                layout.layout,
                Some(metadata::page_layout::Layout::FullZipLayout(_))
            ),
            "{layout:?}"
        );
        assert!(!format!("{layout:?}").contains("ByteStreamSplit"));
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    #[derive(Clone, Copy, Debug)]
    enum Layer {
        List,
        Fsl(i32),
    }

    /// Fixed-size lists repeat the levels of an empty or null list once per item. A column
    /// that is mostly such lists has to be split into pages, as it is without them.
    #[rstest]
    #[case::list_of_fsl(&[Layer::List, Layer::Fsl(2)])]
    #[case::fsl_of_list(&[Layer::Fsl(2), Layer::List])]
    #[case::list_of_fsl_of_list(&[Layer::List, Layer::Fsl(2), Layer::List])]
    #[case::list_between_fsls(&[Layer::Fsl(2), Layer::List, Layer::Fsl(3)])]
    #[tokio::test]
    async fn test_sparse_lists_with_fixed_size_list_layers(
        #[case] layers: &[Layer],
        #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)]
        version: ConcreteFileVersion,
    ) {
        const NUM_ROWS: usize = 70_000;

        #[derive(Clone, Copy)]
        enum Slots {
            Lists(usize),
            Fixed(usize, i32),
        }

        // Size every layer from the outside in. Few lists have items, and the others
        // alternate between null and empty.
        let has_items = |index: usize| index.is_multiple_of(9_000);
        let mut num_slots = NUM_ROWS;
        let mut slots = Vec::new();
        for layer in layers {
            match layer {
                Layer::List => {
                    slots.push(Slots::Lists(num_slots));
                    num_slots = 2 * (0..num_slots).filter(|index| has_items(*index)).count();
                }
                Layer::Fsl(dimension) => {
                    slots.push(Slots::Fixed(num_slots, *dimension));
                    num_slots *= *dimension as usize;
                }
            }
        }

        let wrap = |child: ArrayRef| -> ArrayRef {
            Arc::new(StructArray::new(
                vec![ArrowField::new("x", child.data_type().clone(), true)].into(),
                vec![child],
                None,
            ))
        };
        let mut column = wrap(Arc::new(Int32Array::from_iter_values(0..num_slots as i32)));
        for slot in slots.into_iter().rev() {
            let item = Arc::new(ArrowField::new("item", column.data_type().clone(), true));
            column = wrap(match slot {
                Slots::Lists(len) => Arc::new(ListArray::new(
                    item,
                    OffsetBuffer::from_lengths(
                        (0..len).map(|index| if has_items(index) { 2 } else { 0 }),
                    ),
                    column,
                    Some(NullBuffer::from_iter(
                        (0..len).map(|index| has_items(index) || index % 2 == 0),
                    )),
                )),
                Slots::Fixed(len, dimension) => {
                    assert_eq!(column.len(), len * dimension as usize);
                    Arc::new(FixedSizeListArray::new(item, dimension, column, None))
                }
            });
        }
        // 2.3 only plans dense pages for these columns when mini-block is requested.
        let mut metadata = HashMap::new();
        if version == ConcreteFileVersion::V2_3 {
            metadata.insert(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
            );
        }
        let field = ArrowField::new("a", column.data_type().clone(), true).with_metadata(metadata);
        let batch =
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![column]).unwrap();
        assert_eq!(batch.num_rows(), NUM_ROWS);

        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(&fs, version, &batch, CompressionParams::new()).await;
        let pages = &reader.metadata().column_infos[0].page_infos;
        assert!(pages.len() > 1);
        // Pages count every fixed-size list item as a row, and must not split a real row.
        let page_rows_per_row = layers
            .iter()
            .map(|layer| match layer {
                Layer::List => 1,
                Layer::Fsl(dimension) => *dimension as u64,
            })
            .product::<u64>();
        assert!(
            pages
                .iter()
                .all(|page| page.num_rows.is_multiple_of(page_rows_per_row))
        );
        assert_eq!(
            pages.iter().map(|page| page.num_rows).sum::<u64>(),
            NUM_ROWS as u64 * page_rows_per_row
        );
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    #[rstest]
    #[tokio::test]
    async fn test_stable_miniblock_rejects_all_null_fixed_size_list_children(
        #[values(ConcreteFileVersion::V2_1, ConcreteFileVersion::V2_2)]
        version: ConcreteFileVersion,
    ) {
        let values = Arc::new(UInt64Array::new_null(6));
        let lists = FixedSizeListArray::new(
            Arc::new(ArrowField::new("item", DataType::UInt64, true)),
            3,
            values,
            None,
        );
        let field = ArrowField::new("lists", lists.data_type().clone(), false).with_metadata(
            HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.into(),
                STRUCTURAL_ENCODING_MINIBLOCK.into(),
            )]),
        );
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let lance_schema = LanceSchema::try_from(schema.as_ref()).unwrap();
        let batch = RecordBatch::try_new(schema, vec![Arc::new(lists)]).unwrap();
        let fs = FsFixture::default();
        let object_writer = fs.storage.create(&fs.tmp_path).await.unwrap();
        let mut writer = create_writer(
            object_writer,
            lance_schema,
            version,
            FileWriterOptions::default(),
        )
        .unwrap();
        let error = match writer.write_batch(&batch).await {
            Ok(()) => writer.finish().await.unwrap_err(),
            Err(error) => error,
        };
        assert!(
            matches!(error, lance_core::Error::NotSupported { .. }),
            "{error}"
        );
        assert!(
            error
                .to_string()
                .contains("All-null fixed-size list children require full-zip")
        );
    }

    #[rstest]
    #[case::malformed_metadata(ConcreteFileVersion::V2_2, "32KiB", 4u32)]
    #[case::negative_metadata(ConcreteFileVersion::V2_3, "-1", 2u32)]
    #[case::oversized_v2_1_metadata(ConcreteFileVersion::V2_1, "32768", 4u32)]
    #[tokio::test]
    async fn test_variable_minichunk_size_retains_legacy_metadata(
        #[case] version: ConcreteFileVersion,
        #[case] target: &str,
        #[case] values_per_chunk: u32,
    ) {
        let field = ArrowField::new("data", DataType::Utf8, false).with_metadata(HashMap::from([
            (MINICHUNK_SIZE_META_KEY.into(), target.into()),
            (COMPRESSION_META_KEY.into(), "none".into()),
            (DICT_DIVISOR_META_KEY.into(), "1000000".into()),
        ]));
        let array = StringArray::from_iter_values((0..12).map(|row| format!("{row:04}")));
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field])),
            vec![Arc::new(array)],
        )
        .unwrap();
        let mut params = CompressionParams::new();
        params.columns.insert(
            "data".into(),
            CompressionFieldParams {
                // Four strings with their offsets fit, but eight are over budget.
                minichunk_size: Some(64),
                ..Default::default()
            },
        );
        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(&fs, version, &batch, params).await;
        let page = &reader.metadata().column_infos[0].page_infos[0];
        let words = minichunk_words(&fs, page, version).await;
        assert_eq!(words.len(), batch.num_rows() / values_per_chunk as usize);
        let (last, nonfinal) = words.split_last().unwrap();
        assert_eq!(last & 15, 0);
        assert!(
            nonfinal
                .iter()
                .all(|word| word & 15 == values_per_chunk.ilog2()),
            "{words:?}"
        );
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    #[rstest]
    #[case::malformed_metadata(
        ConcreteFileVersion::V2_2,
        DataType::Int64,
        Some("32KiB"),
        None,
        "positive integer"
    )]
    #[case::zero_metadata(
        ConcreteFileVersion::V2_3,
        DataType::Int64,
        Some("0"),
        None,
        "positive byte count"
    )]
    #[case::negative_programmatic(ConcreteFileVersion::V2_3, DataType::Int64, None, Some(-1), "positive byte count")]
    #[case::v2_1_metadata(
        ConcreteFileVersion::V2_1,
        DataType::Int64,
        Some("8187"),
        None,
        "at most 8186"
    )]
    #[case::v2_1_shared_metadata(
        ConcreteFileVersion::V2_1,
        DataType::Int64,
        Some("32768"),
        None,
        "at most 8186"
    )]
    #[case::v2_1_programmatic(
        ConcreteFileVersion::V2_1,
        DataType::Int64,
        None,
        Some(32768),
        "at most 8186"
    )]
    #[case::v2_1_binary_programmatic(
        ConcreteFileVersion::V2_1,
        DataType::Utf8,
        Some("32768"),
        Some(32768),
        "at most 32767"
    )]
    #[case::binary_negative_programmatic(ConcreteFileVersion::V2_3, DataType::Utf8, Some("32KiB"), Some(-1), "positive byte count")]
    #[tokio::test]
    async fn test_minichunk_size_rejects_invalid_and_unsupported_settings(
        #[case] version: ConcreteFileVersion,
        #[case] data_type: DataType,
        #[case] metadata: Option<&str>,
        #[case] target: Option<i64>,
        #[case] message: &str,
    ) {
        let mut field = ArrowField::new("data", data_type, false);
        if let Some(metadata) = metadata {
            field = field.with_metadata(HashMap::from([(
                MINICHUNK_SIZE_META_KEY.into(),
                metadata.into(),
            )]));
        }
        let schema = LanceSchema::try_from(&ArrowSchema::new(vec![field])).unwrap();
        let mut params = CompressionParams::new();
        params.columns.insert(
            "data".into(),
            CompressionFieldParams {
                minichunk_size: target,
                ..Default::default()
            },
        );
        let fs = FsFixture::default();
        let writer = fs.storage.create(&fs.tmp_path).await.unwrap();
        let result = create_minichunk_writer(version, writer, schema, params);
        let error = result.err().expect("invalid configuration was accepted");
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "{error}"
        );
        let error = error.to_string();
        assert!(
            error.contains(MINICHUNK_SIZE_META_KEY) && error.contains(message),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_v2_1_fixed_width_minichunk_size_uses_stable_chunking() {
        let field = ArrowField::new("data", DataType::Int64, false).with_metadata(HashMap::from([
            (MINICHUNK_SIZE_META_KEY.into(), "2048".into()),
            (COMPRESSION_META_KEY.into(), "none".into()),
        ]));
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field])),
            vec![Arc::new(Int64Array::from_iter_values(0..2049))],
        )
        .unwrap();
        let version = ConcreteFileVersion::V2_1;
        let fs = FsFixture::default();
        let reader = write_minichunk_fixture(&fs, version, &batch, CompressionParams::new()).await;
        let page = &reader.metadata().column_infos[0].page_infos[0];
        let words = minichunk_words(&fs, page, version).await;
        // This is the complete u16 metadata recorded by Lance 14.0.3 for
        // the same input and option, including framed byte lengths.
        assert_eq!(words, [8201, 8201, 8201, 8201, 16]);
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    #[tokio::test]
    async fn test_v2_3_alp_rd_single_dictionary_default_compression() {
        // A slow linear drift whose pages collapse to a one-entry ALP-RD
        // dictionary writes an empty index stream (index_bits == 0). The files
        // must still read back end-to-end through the default Compress-All path;
        // this is the integration-level companion to the ALP-RD unit test.
        use futures::TryStreamExt;
        use lance_encoding::decoder::FilterExpression;
        use lance_io::ReadBatchParams;

        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "data",
            DataType::Float64,
            false,
        )]));
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
        let n = 65536usize;
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        let mut rng = SmallRng::seed_from_u64(0x05ee_da1b_2026_1023);
        let mut gauss = || {
            let u1: f64 = rng.random_range(1e-12..1.0);
            let u2: f64 = rng.random();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        let vals: Vec<f64> = (0..n)
            .map(|i| 1_000_000.0 + i as f64 * 0.1 + gauss() * 0.01)
            .collect();
        let expected_sum: f64 = vals.iter().sum();

        let path = TempObjFile::default();
        let storage = Storage::local();
        let mut writer = create_v2_3_writer_with_compression(
            storage.create(&path).await.unwrap(),
            lance_schema,
            FileWriterOptions::default(),
            CompressionParams::new(),
        )
        .unwrap();
        let arr = Arc::new(arrow_array::Float64Array::from(vals));
        let batch = RecordBatch::try_new(arrow_schema, vec![arr]).unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();

        let fs = FsFixture::default();
        let file_scheduler = fs
            .scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let stream = file_reader
            .read_stream(
                ReadBatchParams::RangeFull,
                1024,
                16,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let total: u64 = batches.iter().map(|b| b.num_rows() as u64).sum();
        assert_eq!(total, n as u64);
        let read_sum: f64 = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<arrow_array::Float64Array>()
                    .unwrap()
                    .iter()
                    .flatten()
            })
            .sum();
        assert_eq!(read_sum, expected_sum);
    }

    fn reader_projection_from_column_names(
        version: ConcreteFileVersion,
        schema: &LanceSchema,
        column_names: &[&str],
    ) -> lance_core::Result<ReaderProjection> {
        versions::reader_projection_from_column_names(version, schema, column_names)
    }

    #[tokio::test]
    async fn test_basic_write() {
        let tmp_path = TempObjFile::default();
        let obj_store = Arc::new(Storage::local());

        let reader = gen_batch()
            .col("score", array::rand::<Float64Type>())
            .into_reader_rows(RowCount::from(1000), BatchCount::from(10));

        let writer = obj_store.create(&tmp_path).await.unwrap();

        let lance_schema =
            lance_core::datatypes::Schema::try_from(reader.schema().as_ref()).unwrap();

        let mut file_writer = create_writer(
            writer,
            lance_schema,
            ConcreteFileVersion::V2_1,
            FileWriterOptions::default(),
        )
        .unwrap();

        for batch in reader {
            file_writer.write_batch(&batch.unwrap()).await.unwrap();
        }
        file_writer.add_schema_metadata("foo", "bar");
        file_writer.finish().await.unwrap();
        // Tests asserting the contents of the written file are in reader.rs
    }

    #[tokio::test]
    async fn test_sliced_batches_preserve_page_accumulation() {
        let expected =
            arrow_array::record_batch!(("id", UInt64, (0..1024).collect::<Vec<u64>>())).unwrap();
        let mut page_counts = Vec::with_capacity(2);
        for sliced in [false, true] {
            let batches = (0..1024).step_by(32).map(|offset| {
                if sliced {
                    Ok(expected.slice(offset, 32))
                } else {
                    arrow_array::record_batch!((
                        "id",
                        UInt64,
                        (offset as u64..offset as u64 + 32).collect::<Vec<_>>()
                    ))
                }
            });
            let input = arrow_array::RecordBatchIterator::new(batches, expected.schema());
            let fs = FsFixture::default();
            crate::testing::write_lance_file(
                input,
                &fs,
                ConcreteFileVersion::V2_1,
                FileWriterOptions {
                    data_cache_bytes: Some(4096),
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
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            page_counts.push(reader.metadata().column_metadatas[0].pages.len());
            let output = crate::testing::read_lance_file(
                &fs,
                Arc::<DecoderPlugins>::default(),
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await;
            let actual = arrow_select::concat::concat_batches(&expected.schema(), &output).unwrap();
            assert_eq!(actual, expected);
        }
        assert!(page_counts[0] < 32);
        assert_eq!(page_counts[0], page_counts[1]);
    }

    #[tokio::test]
    async fn test_write_batch_snapshots_foreign_values() {
        let owner = Arc::new((0..4096).map(AtomicU64::new).collect::<Vec<_>>());
        // SAFETY: `owner` holds 4096 initialized `AtomicU64`s, which have u64's size and
        // bit validity, so the pointer is valid for 4096 * 8 bytes, and the clone passed
        // as the allocation keeps them alive. The test stores into them only after
        // checking that no `Buffer` over them is left.
        let buffer = unsafe {
            Buffer::from_custom_allocation(
                NonNull::new(owner.as_ptr() as *mut u8).unwrap(),
                4096 * 8,
                owner.clone(),
            )
        };
        let input = UInt64Array::new(ScalarBuffer::new(buffer, 0, 4096), None).slice(17, 32);
        let batch = RecordBatch::try_from_iter([("id", Arc::new(input) as ArrayRef)]).unwrap();
        let fs = FsFixture::default();
        let sink = fs.storage.create(&fs.tmp_path).await.unwrap();
        let schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
        let mut writer = versions::create_writer(
            ConcreteFileVersion::V2_1,
            sink,
            schema,
            FileWriterOptions {
                data_cache_bytes: Some(4096),
                keep_original_array: Some(false),
                ..Default::default()
            },
        )
        .unwrap();

        writer.write_batch(&batch).await.unwrap();
        drop(batch);
        assert_eq!(
            Arc::strong_count(&owner),
            1,
            "the writer kept the foreign buffer"
        );
        owner[17].store(999, Ordering::Relaxed);
        writer.add_schema_metadata("foo", "bar");
        writer.finish().await.unwrap();

        let output = crate::testing::read_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await;
        let values = output[0]
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(values.value(0), 17);
    }

    #[tokio::test]
    async fn test_spare_batch_capacity_preserves_page_accumulation() {
        async fn page_count(capacity: usize) -> usize {
            let batches = (0..32)
                .map(|batch_index| {
                    let mut values = Vec::with_capacity(capacity);
                    values.extend(batch_index * 32..batch_index * 32 + 32);
                    RecordBatch::try_from_iter([(
                        "id",
                        Arc::new(UInt64Array::from(values)) as ArrayRef,
                    )])
                    .unwrap()
                })
                .collect::<Vec<_>>();
            let schema = batches[0].schema();
            let fs = FsFixture::default();
            crate::testing::write_lance_file(
                arrow_array::RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
                &fs,
                ConcreteFileVersion::V2_1,
                FileWriterOptions {
                    data_cache_bytes: Some(4096),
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
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            reader.metadata().column_metadatas[0].pages.len()
        }

        let compact_capacity = page_count(32).await;
        assert_eq!(compact_capacity, page_count(64).await);
        assert!(compact_capacity < 32);
    }

    #[rstest]
    #[case::v2_1(ConcreteFileVersion::V2_1)]
    #[case::v2_2(ConcreteFileVersion::V2_2)]
    #[case::v2_3(ConcreteFileVersion::V2_3)]
    #[tokio::test]
    async fn test_negative_dictionary_values_with_runt_tail(#[case] version: ConcreteFileVersion) {
        let values: Vec<i64> = (0..9216_u64)
            .map(|i| ((i.wrapping_mul(2_654_435_761) >> 7) % 1600) as i64 - 800)
            .collect();
        let batch = arrow_array::record_batch!(("f0", Int64, values)).unwrap();
        let reader = arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let fs = FsFixture::default();

        crate::testing::write_lance_file(reader, &fs, version, FileWriterOptions::default()).await;
        let read = crate::testing::read_lance_file(
            &fs,
            Arc::new(DecoderPlugins::default()),
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await;
        let read = arrow_select::concat::concat_batches(&read[0].schema(), &read).unwrap();
        assert_eq!(read, batch);
    }

    #[tokio::test]
    async fn test_write_empty() {
        let tmp_path = TempObjFile::default();
        let obj_store = Arc::new(Storage::local());

        let reader = gen_batch()
            .col("score", array::rand::<Float64Type>())
            .into_reader_rows(RowCount::from(0), BatchCount::from(0));

        let writer = obj_store.create(&tmp_path).await.unwrap();

        let lance_schema =
            lance_core::datatypes::Schema::try_from(reader.schema().as_ref()).unwrap();

        let mut file_writer = create_writer(
            writer,
            lance_schema,
            ConcreteFileVersion::V2_1,
            FileWriterOptions::default(),
        )
        .unwrap();

        for batch in reader {
            file_writer.write_batch(&batch.unwrap()).await.unwrap();
        }
        file_writer.add_schema_metadata("foo", "bar");
        file_writer.finish().await.unwrap();
    }

    // Read a single column back at an explicit range/index set, returning its
    // `Int32` values. Reading one column (or an equal-length group) at a time is
    // how unequal-length files are consumed: a full scan across columns of
    // differing lengths cannot form a single rectangular batch.
    async fn read_int32_column(
        reader: &FileReader,
        schema: &LanceSchema,
        version: ConcreteFileVersion,
        name: &str,
        params: lance_io::ReadBatchParams,
    ) -> Vec<Option<i32>> {
        use futures::TryStreamExt;
        use lance_encoding::decoder::FilterExpression;

        let projection = reader_projection_from_column_names(version, schema, &[name]).unwrap();
        let batches: Vec<RecordBatch> = reader
            .read_stream_projected(params, 1024, 16, projection, FilterExpression::no_filter())
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// A single file may hold columns of differing item counts, written by
    /// advancing each column's row counter independently (no shared global
    /// counter).
    #[rstest]
    #[tokio::test]
    async fn test_write_columns_unequal_lengths(
        #[values(ConcreteFileVersion::V2_0, ConcreteFileVersion::V2_1)]
        version: ConcreteFileVersion,
    ) {
        use lance_io::ReadBatchParams;

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
            ArrowField::new("c", DataType::Int32, true),
        ]));
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();

        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            lance_schema.clone(),
            version,
            FileWriterOptions::default(),
        )
        .unwrap();

        // Field "a" gets 5 values across two calls (appending), field "b" gets a
        // single value, and field "c" is never written (a zero-length column).
        let a1: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        let b: ArrayRef = Arc::new(Int32Array::from(vec![10]));
        writer.write_column(0, a1).await.unwrap();
        writer.write_column(1, b).await.unwrap();
        let a2: ArrayRef = Arc::new(Int32Array::from(vec![4, 5]));
        writer.write_column(0, a2).await.unwrap();
        // An empty array is a no-op whether or not the field already has rows:
        // field "a" keeps its 5 rows, field "c" stays a zero-length column.
        let empty: ArrayRef = Arc::new(Int32Array::from(Vec::<i32>::new()));
        writer.write_column(0, empty.clone()).await.unwrap();
        writer.write_column(2, empty).await.unwrap();

        let summary = writer.finish().await.unwrap();
        // The file's logical length is the longest column.
        assert_eq!(summary.num_rows, 5);

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        // Per-column row counts are recorded in / derivable from file metadata.
        assert_eq!(reader.num_rows(), 5);
        assert_eq!(reader.column_num_rows(0).unwrap(), 5);
        assert_eq!(reader.column_num_rows(1).unwrap(), 1);
        assert_eq!(reader.column_num_rows(2).unwrap(), 0);
        assert!(reader.column_num_rows(3).is_err());

        // Each column reads back independently at its own length.
        assert_eq!(
            read_int32_column(
                &reader,
                &lance_schema,
                version,
                "a",
                ReadBatchParams::Range(0..5)
            )
            .await,
            vec![Some(1), Some(2), Some(3), Some(4), Some(5)],
        );
        assert_eq!(
            read_int32_column(
                &reader,
                &lance_schema,
                version,
                "b",
                ReadBatchParams::Range(0..1)
            )
            .await,
            vec![Some(10)],
        );

        // Random access by position within the longer column returns the right
        // value even though other columns are shorter. (The take path requires
        // strictly increasing indices.)
        assert_eq!(
            read_int32_column(
                &reader,
                &lance_schema,
                version,
                "a",
                ReadBatchParams::Indices(arrow_array::UInt32Array::from(vec![0, 2, 4])),
            )
            .await,
            vec![Some(1), Some(3), Some(5)],
        );
    }

    /// Reading an unequal-length file:
    /// - a projection whose columns are equal length full-scans normally;
    /// - a full scan across columns of differing length is rejected up front,
    ///   before any batch is produced (even though a prefix would be rectangular);
    /// - a bounded read is valid as long as every projected column covers it;
    /// - a single-column `RangeFull` resolves to that column's own length, not
    ///   the file's (maximum) length.
    #[rstest]
    #[tokio::test]
    async fn test_read_unequal_length_projection(
        #[values(ConcreteFileVersion::V2_0, ConcreteFileVersion::V2_1)]
        version: ConcreteFileVersion,
    ) {
        use futures::TryStreamExt;
        use lance_encoding::decoder::FilterExpression;
        use lance_io::ReadBatchParams;

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
            ArrowField::new("c", DataType::Int32, true),
        ]));
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            lance_schema.clone(),
            version,
            FileWriterOptions::default(),
        )
        .unwrap();
        // "a" and "b" are equal length (5); "c" is shorter (1).
        writer
            .write_column(0, Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])))
            .await
            .unwrap();
        writer
            .write_column(1, Arc::new(Int32Array::from(vec![6, 7, 8, 9, 10])))
            .await
            .unwrap();
        writer
            .write_column(2, Arc::new(Int32Array::from(vec![100])))
            .await
            .unwrap();
        writer.finish().await.unwrap();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let read = |names: &'static [&'static str], params: ReadBatchParams| {
            let projection =
                reader_projection_from_column_names(version, &lance_schema, names).unwrap();
            async {
                match reader
                    .read_stream_projected(
                        params,
                        1024,
                        16,
                        projection,
                        FilterExpression::no_filter(),
                    )
                    .await
                {
                    Ok(stream) => stream.try_collect::<Vec<RecordBatch>>().await,
                    Err(e) => Err(e),
                }
            }
        };
        let col_values = |batches: &[RecordBatch], idx: usize| -> Vec<Option<i32>> {
            batches
                .iter()
                .flat_map(|b| {
                    b.column(idx)
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .unwrap()
                        .iter()
                        .collect::<Vec<_>>()
                })
                .collect()
        };

        // Equal-length projection [a, b] full-scans into rectangular batches.
        let batches = read(&["a", "b"], ReadBatchParams::RangeFull).await.unwrap();
        assert_eq!(
            col_values(&batches, 0),
            vec![Some(1), Some(2), Some(3), Some(4), Some(5)]
        );
        assert_eq!(
            col_values(&batches, 1),
            vec![Some(6), Some(7), Some(8), Some(9), Some(10)]
        );

        // A mismatched-length projection [a, c] (5 vs 1) is rejected before any
        // batch is yielded, regardless of the read params — its columns cannot
        // be combined into rectangular batches. The error names each column's
        // length so the caller can see which column is the odd one out.
        let err = read(&["a", "c"], ReadBatchParams::RangeFull)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("a=5") && err.contains("c=1"),
            "error should name each column's length, got: {err}"
        );
        assert!(
            read(&["a", "c"], ReadBatchParams::Range(0..1))
                .await
                .is_err(),
            "even a common-prefix read of unequal-length columns must error"
        );

        // A single-column RangeFull resolves to that column's own length.
        let batches = read(&["c"], ReadBatchParams::RangeFull).await.unwrap();
        assert_eq!(col_values(&batches, 0), vec![Some(100)]);
        let batches = read(&["a"], ReadBatchParams::RangeFull).await.unwrap();
        assert_eq!(
            col_values(&batches, 0),
            vec![Some(1), Some(2), Some(3), Some(4), Some(5)]
        );

        // RangeFrom/RangeTo likewise resolve against the projected column's own
        // length rather than the file's longest column.
        let batches = read(&["a"], ReadBatchParams::RangeFrom(2..)).await.unwrap();
        assert_eq!(col_values(&batches, 0), vec![Some(3), Some(4), Some(5)]);
        // RangeFrom on the short column "c" resolves to length 1, not 5.
        let batches = read(&["c"], ReadBatchParams::RangeFrom(0..)).await.unwrap();
        assert_eq!(col_values(&batches, 0), vec![Some(100)]);
        let batches = read(&["a"], ReadBatchParams::RangeTo(..3)).await.unwrap();
        assert_eq!(col_values(&batches, 0), vec![Some(1), Some(2), Some(3)]);
        // A bound past the projected column's length errors.
        assert!(
            read(&["a"], ReadBatchParams::RangeTo(..6)).await.is_err(),
            "RangeTo past the column length must error"
        );
        assert!(
            read(&["c"], ReadBatchParams::RangeFrom(2..)).await.is_err(),
            "RangeFrom past the column length must error"
        );
    }

    /// A struct and a list column each map to multiple physical columns, and a
    /// list's item column is longer than its top-level row count. The
    /// projection-length check must partition `column_indices` by top-level
    /// field and use each field's root column, so an ordinary (rectangular) file
    /// with nested columns still reads under the new validation path.
    #[rstest]
    #[tokio::test]
    async fn test_read_nested_columns_under_validation(
        #[values(ConcreteFileVersion::V2_0, ConcreteFileVersion::V2_1)]
        version: ConcreteFileVersion,
    ) {
        use arrow_array::types::Int32Type;
        use arrow_array::{ListArray, StructArray};
        use futures::TryStreamExt;
        use lance_encoding::decoder::FilterExpression;
        use lance_io::ReadBatchParams;

        let struct_type = DataType::Struct(
            vec![
                ArrowField::new("x", DataType::Int32, true),
                ArrowField::new("y", DataType::Int32, true),
            ]
            .into(),
        );
        let list_type = DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true)));
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("s", struct_type, true),
            ArrowField::new("lst", list_type, true),
        ]));
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();

        let a: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        let s: ArrayRef = Arc::new(StructArray::from(vec![
            (
                Arc::new(ArrowField::new("x", DataType::Int32, true)),
                Arc::new(Int32Array::from(vec![10, 20, 30])) as ArrayRef,
            ),
            (
                Arc::new(ArrowField::new("y", DataType::Int32, true)),
                Arc::new(Int32Array::from(vec![11, 21, 31])) as ArrayRef,
            ),
        ]));
        // 3 lists, 6 items: the item column is longer than the top-level rows.
        let lst: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
            Some(vec![Some(1), Some(2)]),
            Some(vec![Some(3)]),
            Some(vec![Some(4), Some(5), Some(6)]),
        ]));
        let batch = RecordBatch::try_new(arrow_schema.clone(), vec![a, s, lst]).unwrap();

        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            lance_schema.clone(),
            version,
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        // If `validate_field_length` mispartitioned the physical columns, the
        // length check would read the wrong root column (e.g. the list's item
        // column, length 6) and spuriously reject this rectangular file.
        for names in [&["a", "s", "lst"][..], &["a", "lst"][..], &["a", "s"][..]] {
            let projection =
                reader_projection_from_column_names(version, &lance_schema, names).unwrap();
            let batches: Vec<RecordBatch> = reader
                .read_stream_projected(
                    ReadBatchParams::RangeFull,
                    1024,
                    16,
                    projection,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
            assert_eq!(
                total_rows, 3,
                "projection {names:?} should read 3 top-level rows"
            );
        }
    }

    #[rstest]
    #[case::v2_2(ConcreteFileVersion::V2_2, false)]
    #[case::v2_3_dense(ConcreteFileVersion::V2_3, false)]
    #[case::v2_3_sparse(ConcreteFileVersion::V2_3, true)]
    #[tokio::test]
    async fn test_read_fixed_size_list_struct_with_scalar(
        #[case] version: ConcreteFileVersion,
        #[case] sparse: bool,
    ) {
        use lance_encoding::constants::{STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_SPARSE};

        let metadata = if sparse {
            HashMap::from([(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_SPARSE.to_string(),
            )])
        } else {
            HashMap::new()
        };
        let values = Arc::new(StructArray::from(vec![(
            Arc::new(Field::new("x", DataType::Int32, true)),
            Arc::new(Int32Array::from(vec![10, 20])) as ArrayRef,
        )]));
        let points = FixedSizeListArray::new(
            Arc::new(Field::new("item", values.data_type().clone(), true)),
            2,
            values,
            None,
        );
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                Field::new("id", DataType::Int64, true),
                Field::new("points", points.data_type().clone(), true).with_metadata(metadata),
            ])),
            vec![
                Arc::new(arrow_array::Int64Array::from(vec![1])) as ArrayRef,
                Arc::new(points) as ArrayRef,
            ],
        )
        .unwrap();
        let data = arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let fs = FsFixture::default();

        crate::testing::write_lance_file(data, &fs, version, FileWriterOptions::default()).await;
        let batches = crate::testing::read_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await;
        assert_eq!(batches, vec![batch]);
    }

    /// `write_column` rejects invalid inputs at the API boundary with
    /// descriptive errors: a writer without an explicit schema, an
    /// out-of-bounds field index, and a null written into a non-nullable field.
    #[tokio::test]
    async fn test_write_column_validation_errors() {
        // A lazy-schema writer cannot infer the schema from a single column.
        let fs = FsFixture::default();
        let mut lazy_writer = versions::v2_1::create_lazy_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            FileWriterOptions::default(),
        );
        let err = lazy_writer
            .write_column(0, Arc::new(Int32Array::from(vec![1, 2, 3])))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("explicit schema"),
            "expected explicit-schema error, got: {err}"
        );

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, true),
        ]));
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();

        // An out-of-bounds field index is rejected, naming the index and count.
        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            lance_schema.clone(),
            ConcreteFileVersion::V2_1,
            FileWriterOptions::default(),
        )
        .unwrap();
        let err = writer
            .write_column(5, Arc::new(Int32Array::from(vec![1])))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains('5') && err.contains('2'),
            "expected out-of-bounds error naming index 5 and 2 fields, got: {err}"
        );

        // A null in a non-nullable field ("a") is rejected.
        let err = writer
            .write_column(0, Arc::new(Int32Array::from(vec![Some(1), None, Some(3)])))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("non-null"),
            "expected nullability error, got: {err}"
        );
    }

    fn field_type_mismatch(error: lance_core::Error) -> FieldTypeMismatch {
        match error {
            lance_core::Error::InvalidInput { source, .. } => source
                .downcast_ref::<FieldTypeMismatch>()
                .unwrap_or_else(|| panic!("expected a field type mismatch, got: {source}"))
                .clone(),
            other => panic!("expected an invalid input error, got: {other}"),
        }
    }

    /// Arrow JSON text that skipped conversion to Lance JSONB is rejected
    /// before anything is encoded, naming the offending field.
    #[rstest]
    #[case::top_level(false)]
    #[case::nested_in_struct(true)]
    #[tokio::test]
    async fn test_writer_rejects_unconverted_arrow_json(
        #[case] nested: bool,
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        let arrow_json =
            ArrowField::new("j", DataType::Utf8, true).with_metadata(HashMap::from([(
                ARROW_EXT_NAME_KEY.to_string(),
                ARROW_JSON_EXT_NAME.to_string(),
            )]));
        let text: ArrayRef = Arc::new(StringArray::from(vec![r#"{"a":1}"#]));
        let in_struct = |field: ArrowField| {
            if nested {
                ArrowField::new("s", DataType::Struct(vec![field].into()), true)
            } else {
                field
            }
        };
        let jsonb: ArrayRef = Arc::new(JsonArray::try_from(text.clone()).unwrap().into_inner());
        let batch_of = |field: ArrowField, values: ArrayRef| {
            let field = in_struct(field);
            let values: ArrayRef = match field.data_type() {
                DataType::Struct(fields) => {
                    Arc::new(StructArray::new(fields.clone(), vec![values], None))
                }
                _ => values,
            };
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![values]).unwrap()
        };
        let converted = batch_of(json_field("j", true), jsonb);
        let batch = batch_of(arrow_json, text);
        let file_schema = LanceSchema::try_from(converted.schema().as_ref()).unwrap();

        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            file_schema,
            version,
            FileWriterOptions::default(),
        )
        .unwrap();
        // A batch with an accepted schema must not let a later, different
        // schema through.
        writer.write_batch(&converted).await.unwrap();
        let mismatch = field_type_mismatch(writer.write_batch(&batch).await.unwrap_err());
        assert_eq!(mismatch.field_path, if nested { "s.j" } else { "j" });
        assert_eq!(mismatch.expected.data_type(), &DataType::LargeBinary);
        assert_eq!(mismatch.expected.extension_type_name(), Some(JSON_EXT_NAME));
        assert_eq!(mismatch.actual.data_type(), &DataType::Utf8);
        assert_eq!(
            mismatch.actual.extension_type_name(),
            Some(ARROW_JSON_EXT_NAME)
        );
        // The rejected batch reached no encoder.
        assert_eq!(writer.finish().await.unwrap().num_rows, 1);
    }

    #[rstest]
    #[case::mismatched_first(true)]
    #[case::mismatched_unused(false)]
    #[tokio::test]
    async fn test_writer_checks_first_duplicate_column_type(
        #[case] mismatched_first: bool,
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        let expected =
            arrow_array::record_batch!(("b", Int32, [7, 8]), ("a", Int32, [11, 12])).unwrap();
        let schema = LanceSchema::try_from(expected.schema().as_ref()).unwrap();
        let values: ArrayRef = Arc::new(Int32Array::from(vec![11, 12]));
        let strings: ArrayRef = Arc::new(StringArray::from(vec!["first", "second"]));
        let (first, second) = if mismatched_first {
            (strings, values)
        } else {
            (values, strings)
        };
        let duplicate = RecordBatch::try_from_iter(vec![
            ("a", first),
            ("a", second),
            ("b", expected["b"].clone()),
        ])
        .unwrap();
        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            schema,
            version,
            FileWriterOptions::default(),
        )
        .unwrap();
        for _ in 0..2 {
            if mismatched_first {
                let mismatch =
                    field_type_mismatch(writer.write_batch(&duplicate).await.unwrap_err());
                assert_eq!(mismatch.field_path, "a");
                assert!(mismatch.to_string().contains("field `a` does not match"));
                assert_eq!(mismatch.expected.data_type(), &DataType::Int32);
                assert_eq!(mismatch.actual.data_type(), &DataType::Utf8);
                writer.write_batch(&expected).await.unwrap();
            } else {
                writer.write_batch(&duplicate).await.unwrap();
            }
        }
        assert_eq!(writer.finish().await.unwrap().num_rows, 4);
        let scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let batches: Vec<RecordBatch> = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                2,
                1,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let actual = arrow_select::concat::concat_batches(&expected.schema(), &batches).unwrap();
        let expected =
            arrow_select::concat::concat_batches(&expected.schema(), &[expected.clone(), expected])
                .unwrap();
        assert_eq!(actual, expected);
    }

    #[rstest]
    #[tokio::test]
    async fn test_write_column_rejects_mismatched_type(
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        let file_schema =
            LanceSchema::try_from(&ArrowSchema::new(vec![json_field("j", true)])).unwrap();
        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            file_schema,
            version,
            FileWriterOptions::default(),
        )
        .unwrap();
        let text: ArrayRef = Arc::new(StringArray::from(vec![r#"{"a":1}"#]));
        let mismatch = field_type_mismatch(writer.write_column(0, text).await.unwrap_err());
        assert_eq!(mismatch.field_path, "j");
        assert_eq!(mismatch.expected.data_type(), &DataType::LargeBinary);
        // A bare array carries no extension of its own.
        assert_eq!(mismatch.actual.data_type(), &DataType::Utf8);
        assert_eq!(mismatch.actual.extension_type_name(), None);
    }

    /// The value encoder stores each fixed-size list as one fixed-width value, so
    /// writing a list of strings or binaries fails with an error, not a panic.
    #[rstest]
    #[case::utf8(DataType::Utf8, false)]
    #[case::large_binary(DataType::LargeBinary, false)]
    #[case::nested_utf8(DataType::Utf8, true)]
    #[tokio::test]
    async fn test_writer_rejects_fixed_size_list_of_variable_width_items(
        #[case] item_type: DataType,
        #[case] nested: bool,
        #[values(false, true)] null_lists: bool,
        // Lists of 200-byte items are too wide for mini-block pages and use full zip.
        #[values(2, 200)] item_len: usize,
        // 2.3 sparse pages choose their compressors without the dense page path.
        #[values(
            (ConcreteFileVersion::V2_0, None),
            (ConcreteFileVersion::V2_1, None),
            (ConcreteFileVersion::V2_2, None),
            (ConcreteFileVersion::V2_3, None),
            (ConcreteFileVersion::V2_3, Some(STRUCTURAL_ENCODING_SPARSE))
        )]
        target: (ConcreteFileVersion, Option<&str>),
    ) {
        let (version, structural_encoding) = target;
        let items = (0..8).map(|i| format!("{i:0>item_len$}"));
        let values: ArrayRef = match item_type {
            DataType::Utf8 => Arc::new(StringArray::from_iter_values(items)),
            DataType::LargeBinary => Arc::new(LargeBinaryArray::from_iter_values(items)),
            _ => unreachable!(),
        };
        let item_field = Arc::new(ArrowField::new("item", item_type, true));
        // A null list makes the encoder write definition levels.
        let nulls = null_lists.then(|| NullBuffer::from(vec![true, false, true, true]));
        let mut tags: ArrayRef = Arc::new(FixedSizeListArray::new(item_field, 2, values, nulls));
        if nested {
            let item_field = Arc::new(ArrowField::new("item", tags.data_type().clone(), true));
            tags = Arc::new(FixedSizeListArray::new(item_field, 2, tags, None));
        }
        let metadata = structural_encoding.map(|encoding| {
            (
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                encoding.to_string(),
            )
        });
        let tags_field = ArrowField::new("tags", tags.data_type().clone(), true).with_metadata(
            metadata
                .into_iter()
                .collect::<std::collections::HashMap<_, _>>(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![tags_field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![tags]).unwrap();
        let fs = FsFixture::default();
        let result = async {
            let mut writer = create_writer(
                fs.storage.create(&fs.tmp_path).await?,
                LanceSchema::try_from(schema.as_ref())?,
                version,
                FileWriterOptions::default(),
            )?;
            writer.write_batch(&batch).await?;
            writer.finish().await
        }
        .await;
        let error = result.expect_err("a fixed-size list of variable-width items was written");
        assert!(
            matches!(error, lance_core::Error::NotSupported { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("FixedSizeList"), "{error}");
    }

    /// A row with more rep/def levels than one mini-block chunk holds is checked
    /// for full-zip support before any compressor is chosen.
    #[rstest]
    #[tokio::test]
    async fn test_writer_rejects_large_row_of_fixed_size_lists_of_strings(
        // 2.3 writes such a row as a sparse page, which has no such limit.
        #[values(ConcreteFileVersion::V2_1, ConcreteFileVersion::V2_2)]
        version: ConcreteFileVersion,
    ) {
        let item_field = Arc::new(ArrowField::new("item", DataType::Utf8, true));
        let items = Arc::new(StringArray::from(vec!["a", "b"]));
        let tags = FixedSizeListArray::new(item_field, 2, items, None);
        // One row of 70,000 lists, all empty but the first, has a level for each
        // list but a single value.
        let num_lists = 70_000;
        let offsets = std::iter::once(0).chain(std::iter::repeat_n(1, num_lists));
        let list_field = Arc::new(ArrowField::new("item", tags.data_type().clone(), true));
        let lists = ListArray::new(
            list_field,
            OffsetBuffer::new(ScalarBuffer::from_iter(offsets)),
            Arc::new(tags),
            None,
        );
        let row_field = Arc::new(ArrowField::new("item", lists.data_type().clone(), true));
        let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0, num_lists as i32]));
        let row: ArrayRef = Arc::new(ListArray::new(row_field, offsets, Arc::new(lists), None));
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "tags",
            row.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![row]).unwrap();
        let fs = FsFixture::default();
        let result = async {
            let mut writer = create_writer(
                fs.storage.create(&fs.tmp_path).await?,
                LanceSchema::try_from(schema.as_ref())?,
                version,
                FileWriterOptions::default(),
            )?;
            writer.write_batch(&batch).await?;
            writer.finish().await
        }
        .await;
        let error = result.expect_err("a fixed-size list of variable-width items was written");
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "{error}"
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_writer_rejects_fixed_size_list_of_dictionary_strings(
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        let mut builder = StringDictionaryBuilder::<Int32Type>::new();
        for i in 0..8 {
            builder.append_value(format!("item-{i}"));
        }
        let values: ArrayRef = Arc::new(builder.finish());
        let item_field = Arc::new(ArrowField::new("item", values.data_type().clone(), true));
        let tags = FixedSizeListArray::new(item_field, 2, values, None);
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "tags",
            tags.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(tags)]).unwrap();
        let fs = FsFixture::default();
        let result = async {
            let mut writer = create_writer(
                fs.storage.create(&fs.tmp_path).await?,
                LanceSchema::try_from(schema.as_ref())?,
                version,
                FileWriterOptions::default(),
            )?;
            writer.write_batch(&batch).await?;
            writer.finish().await
        }
        .await;
        let error = result.expect_err("fixed-size list of dictionary strings was written");
        assert!(
            matches!(error, lance_core::Error::NotSupported { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("FixedSizeList"), "{error}");
    }

    fn packed_metadata() -> HashMap<String, String> {
        HashMap::from([(PACKED_STRUCT_META_KEY.to_owned(), "true".to_owned())])
    }

    /// A packed `{a: Int32, <name>: child}` struct of three rows.
    fn packed_struct_with_child(name: &str, child: ArrayRef) -> StructArray {
        let fields = ArrowFields::from(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new(name, child.data_type().clone(), true),
        ]);
        StructArray::new(
            fields,
            vec![Arc::new(Int32Array::from(vec![1, 2, 3])), child],
            None,
        )
    }

    fn int32_lists() -> ListArray {
        ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
            Some(vec![Some(1)]),
            Some(vec![]),
            Some(vec![Some(2), Some(3)]),
        ])
    }

    async fn write_single_column(
        fs: &FsFixture,
        field: ArrowField,
        column: ArrayRef,
        version: ConcreteFileVersion,
    ) -> lance_core::Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![column]).unwrap();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await?,
            LanceSchema::try_from(schema.as_ref())?,
            version,
            FileWriterOptions::default(),
        )?;
        writer.write_batch(&batch).await?;
        writer.finish().await?;
        Ok(())
    }

    /// Packed structs are encoded as one primitive column, so a list-like
    /// child, even inside a nested struct, is rejected with an error naming the
    /// child instead of panicking while the column is converted to a data block.
    #[rstest]
    #[case::list("l", "List", false)]
    #[case::large_list("l", "LargeList", false)]
    #[case::map("m", "Map", false)]
    #[case::nested_struct("inner.l", "List", false)]
    #[case::packed_struct_in_list("l", "List", true)]
    #[tokio::test]
    async fn test_writer_rejects_packed_struct_with_list_child(
        #[case] child_path: &str,
        #[case] child_type: &str,
        #[case] in_list: bool,
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        use arrow_array::LargeListArray;
        use arrow_array::builder::MapBuilder;

        let child: ArrayRef = match (child_path, child_type) {
            (_, "LargeList") => Arc::new(LargeListArray::from_iter_primitive::<Int32Type, _, _>(
                vec![Some(vec![Some(1)]), Some(vec![]), Some(vec![Some(2)])],
            )),
            (_, "Map") => {
                let mut builder = MapBuilder::new(None, Int32Builder::new(), Int32Builder::new());
                for i in 0..3 {
                    builder.keys().append_value(i);
                    builder.values().append_value(i * 10);
                    builder.append(true).unwrap();
                }
                Arc::new(builder.finish())
            }
            ("inner.l", _) => {
                let lists: ArrayRef = Arc::new(int32_lists());
                Arc::new(StructArray::new(
                    ArrowFields::from(vec![
                        ArrowField::new("b", DataType::Int32, true),
                        ArrowField::new("l", lists.data_type().clone(), true),
                    ]),
                    vec![Arc::new(Int32Array::from(vec![4, 5, 6])), lists],
                    None,
                ))
            }
            _ => Arc::new(int32_lists()),
        };
        let top_name = child_path.split('.').next().unwrap();
        let packed = packed_struct_with_child(top_name, child);
        let packed_name = if in_list { "item" } else { "s" };
        let packed_field = ArrowField::new(packed_name, packed.data_type().clone(), true)
            .with_metadata(packed_metadata());
        let (field, column): (ArrowField, ArrayRef) = if in_list {
            let list = ListArray::new(
                Arc::new(packed_field),
                OffsetBuffer::new(ScalarBuffer::from(vec![0, 1, 3])),
                Arc::new(packed),
                None,
            );
            (
                ArrowField::new("s", list.data_type().clone(), true),
                Arc::new(list),
            )
        } else {
            (packed_field, Arc::new(packed))
        };

        let fs = FsFixture::default();
        let error = write_single_column(&fs, field, column, version)
            .await
            .expect_err("a packed struct with a list-like child was written");
        assert!(
            matches!(error, lance_core::Error::NotSupported { .. }),
            "{error}"
        );
        let message = error.to_string();
        assert!(
            message.contains(&format!("Packed struct field '{packed_name}'")),
            "{message}"
        );
        assert!(
            message.contains(&format!("child '{child_path}' of type {child_type}(")),
            "{message}"
        );
    }

    /// A struct nested in a packed 2.0 struct can be read back.
    #[tokio::test]
    async fn test_v2_0_packed_struct_with_struct_child_round_trips() {
        let inner = packed_struct_with_child(
            "x",
            Arc::new(arrow_array::Float64Array::from(vec![0.5, 1.5, 2.5])),
        );
        let packed = packed_struct_with_child("inner", Arc::new(inner));
        let field =
            ArrowField::new("s", packed.data_type().clone(), true).with_metadata(packed_metadata());
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let expected = RecordBatch::try_new(schema.clone(), vec![Arc::new(packed)]).unwrap();

        let fs = FsFixture::default();
        crate::testing::write_lance_file(
            arrow_array::RecordBatchIterator::new(vec![Ok(expected.clone())], schema.clone()),
            &fs,
            ConcreteFileVersion::V2_0,
            FileWriterOptions::default(),
        )
        .await;
        let output = crate::testing::read_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await;
        let actual = arrow_select::concat::concat_batches(&schema, &output).unwrap();
        assert_eq!(actual, expected);
    }

    /// Reading some children of a struct nested in a packed 2.0 struct, or its
    /// children in another order, returns the values written for each child.
    #[rstest]
    #[tokio::test]
    async fn test_v2_0_nested_packed_struct_projection(
        #[values(
            &["s.inner"],
            &["s.inner.y"],
            &["s.a", "s.inner.x"],
            &["s.a", "s.inner.y", "s.inner.x"]
        )]
        columns: &[&str],
        #[values(false, true)] blocking: bool,
    ) {
        use lance_arrow::RecordBatchExt;

        let ints = |values: Vec<i32>| Arc::new(Int32Array::from(values)) as ArrayRef;
        let inner = StructArray::new(
            ArrowFields::from(vec![
                ArrowField::new("x", DataType::Int32, false),
                ArrowField::new("y", DataType::Int32, false),
            ]),
            vec![ints(vec![10, 20, 30]), ints(vec![100, 200, 300])],
            None,
        );
        let packed = packed_struct_with_child("inner", Arc::new(inner));
        let field =
            ArrowField::new("s", packed.data_type().clone(), true).with_metadata(packed_metadata());
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let expected = RecordBatch::try_new(schema.clone(), vec![Arc::new(packed)]).unwrap();

        let fs = FsFixture::default();
        crate::testing::write_lance_file(
            arrow_array::RecordBatchIterator::new(vec![Ok(expected.clone())], schema.clone()),
            &fs,
            ConcreteFileVersion::V2_0,
            FileWriterOptions::default(),
        )
        .await;
        let reader = crate::testing::open_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FileReaderOptions::default(),
        )
        .await;
        let projection = versions::reader_projection_from_column_names(
            ConcreteFileVersion::V2_0,
            reader.schema(),
            columns,
        )
        .unwrap();
        let expected = expected
            .project_by_schema(&ArrowSchema::from(
                &reader.schema().project(columns).unwrap(),
            ))
            .unwrap();
        let batches = if blocking {
            tokio::task::spawn_blocking(move || {
                reader
                    .read_stream_projected_blocking(
                        ReadBatchParams::RangeFull,
                        2,
                        Some(projection),
                        FilterExpression::no_filter(),
                    )
                    .unwrap()
                    .collect::<std::result::Result<Vec<RecordBatch>, _>>()
                    .unwrap()
            })
            .await
            .unwrap()
        } else {
            reader
                .read_stream_projected(
                    ReadBatchParams::RangeFull,
                    2,
                    1,
                    projection,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
        };
        let actual = arrow_select::concat::concat_batches(&expected.schema(), &batches).unwrap();
        assert_eq!(actual, expected);
    }

    /// Packed structs whose children are values still round-trip: fixed-width
    /// children on every version and variable-width children from 2.2 on.
    #[rstest]
    #[case::fixed_v2_0(ConcreteFileVersion::V2_0, false)]
    #[case::fixed_v2_1(ConcreteFileVersion::V2_1, false)]
    #[case::fixed_v2_2(ConcreteFileVersion::V2_2, false)]
    #[case::fixed_v2_3(ConcreteFileVersion::V2_3, false)]
    #[case::variable_v2_2(ConcreteFileVersion::V2_2, true)]
    #[case::variable_v2_3(ConcreteFileVersion::V2_3, true)]
    #[tokio::test]
    async fn test_packed_struct_with_value_children_round_trips(
        #[case] version: ConcreteFileVersion,
        #[case] variable: bool,
    ) {
        let child: ArrayRef = if variable {
            Arc::new(StringArray::from(vec!["x", "", "yz"]))
        } else {
            Arc::new(arrow_array::Float64Array::from(vec![0.5, 1.5, 2.5]))
        };
        let packed = packed_struct_with_child("c", child);
        let field =
            ArrowField::new("s", packed.data_type().clone(), true).with_metadata(packed_metadata());
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let expected = RecordBatch::try_new(schema.clone(), vec![Arc::new(packed)]).unwrap();

        let fs = FsFixture::default();
        crate::testing::write_lance_file(
            arrow_array::RecordBatchIterator::new(vec![Ok(expected.clone())], schema.clone()),
            &fs,
            version,
            FileWriterOptions::default(),
        )
        .await;
        let output = crate::testing::read_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await;
        let actual = arrow_select::concat::concat_batches(&schema, &output).unwrap();
        assert_eq!(actual.column(0), expected.column(0));
    }

    /// One batch per page: lists of the `(a, b)` fields of their packed structs.
    type PackedListPages = Vec<Vec<Option<Vec<(i32, i64)>>>>;

    /// A list of packed structs round-trips when some pages hold no structs because
    /// every list in them is empty or null, including the first page of the column.
    #[rstest]
    #[case::only_empty_lists(vec![vec![Some(vec![]), None]])]
    #[case::empty_page_between(vec![
        vec![Some(vec![(1, 10)])],
        vec![Some(vec![]), None],
        vec![Some(vec![(2, 20), (3, 30)])],
    ])]
    #[case::empty_first_page(vec![vec![None, Some(vec![])], vec![Some(vec![(1, 10)])]])]
    #[tokio::test]
    async fn test_list_of_packed_struct_with_empty_pages_round_trips(
        #[case] batches: PackedListPages,
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2
        )]
        version: ConcreteFileVersion,
    ) {
        let struct_fields = ArrowFields::from(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int64, false),
        ]);
        let item_field = Arc::new(
            ArrowField::new("item", DataType::Struct(struct_fields.clone()), true)
                .with_metadata(packed_metadata()),
        );
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "boxes",
            DataType::List(item_field.clone()),
            true,
        )]));
        let batches = batches
            .into_iter()
            .map(|rows| {
                let lengths = rows.iter().map(|row| row.as_ref().map_or(0, Vec::len));
                let offsets = OffsetBuffer::from_lengths(lengths);
                let validity =
                    NullBuffer::from(rows.iter().map(Option::is_some).collect::<Vec<_>>());
                let values = rows.into_iter().flatten().flatten().collect::<Vec<_>>();
                let items = StructArray::new(
                    struct_fields.clone(),
                    vec![
                        Arc::new(Int32Array::from_iter_values(values.iter().map(|v| v.0))),
                        Arc::new(Int64Array::from_iter_values(values.iter().map(|v| v.1))),
                    ],
                    None,
                );
                let list =
                    ListArray::new(item_field.clone(), offsets, Arc::new(items), Some(validity));
                RecordBatch::try_new(schema.clone(), vec![Arc::new(list)]).unwrap()
            })
            .collect::<Vec<_>>();
        let expected = arrow_select::concat::concat_batches(&schema, &batches).unwrap();

        let fs = FsFixture::default();
        crate::testing::write_lance_file(
            arrow_array::RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone()),
            &fs,
            version,
            // Flush a page for every batch
            FileWriterOptions {
                data_cache_bytes: Some(1),
                ..Default::default()
            },
        )
        .await;
        let output = crate::testing::read_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await;
        let actual = arrow_select::concat::concat_batches(&schema, &output).unwrap();
        assert_eq!(actual, expected);
    }

    /// A packed struct with many fixed-width children round-trips on every version,
    /// including at row widths where other columns switch to full-zip pages.
    #[rstest]
    #[case::v2_0(ConcreteFileVersion::V2_0)]
    #[case::v2_1(ConcreteFileVersion::V2_1)]
    #[case::v2_2(ConcreteFileVersion::V2_2)]
    #[case::v2_3(ConcreteFileVersion::V2_3)]
    #[tokio::test]
    async fn test_wide_fixed_packed_struct_round_trips(
        #[case] version: ConcreteFileVersion,
        // 248 bytes per row is below the full-zip threshold, 256 reaches it, and
        // 4088 is the widest row that fits twice in a 2.1 mini-block chunk.
        #[values(31, 32, 511)] num_children: usize,
        #[values(false, true)] in_list: bool,
    ) {
        const NUM_ROWS: usize = 100;
        let (fields, children): (Vec<_>, Vec<_>) = (0..num_children)
            .map(|child| {
                let values = (0..NUM_ROWS).map(|row| (row * 1000 + child) as f64);
                (
                    ArrowField::new(format!("c{child}"), DataType::Float64, false),
                    Arc::new(arrow_array::Float64Array::from_iter_values(values)) as ArrayRef,
                )
            })
            .unzip();
        let packed = StructArray::new(fields.into(), children, None);
        let packed_field = ArrowField::new("item", packed.data_type().clone(), true)
            .with_metadata(packed_metadata());
        let (field, column): (ArrowField, ArrayRef) = if in_list {
            let offsets = [0, 0, 1, 40, 100];
            let list = ListArray::new(
                Arc::new(packed_field),
                OffsetBuffer::new(ScalarBuffer::from(offsets.to_vec())),
                Arc::new(packed),
                None,
            );
            (
                ArrowField::new("s", list.data_type().clone(), true),
                Arc::new(list),
            )
        } else {
            (packed_field, Arc::new(packed))
        };
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let expected = RecordBatch::try_new(schema.clone(), vec![column]).unwrap();

        let fs = FsFixture::default();
        crate::testing::write_lance_file(
            arrow_array::RecordBatchIterator::new(vec![Ok(expected.clone())], schema.clone()),
            &fs,
            version,
            FileWriterOptions::default(),
        )
        .await;
        let output = crate::testing::read_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await;
        let actual = arrow_select::concat::concat_batches(&schema, &output).unwrap();
        assert_eq!(actual, expected);
    }

    /// Writers only pack structs, so the packed key on a list or map leaves
    /// its children in their own columns. Readers must map columns the same
    /// way, or the full read fails and projected columns read a neighbor's data.
    #[rstest]
    #[case::list_v2_1(ConcreteFileVersion::V2_1, false)]
    #[case::list_v2_2(ConcreteFileVersion::V2_2, false)]
    #[case::list_v2_3(ConcreteFileVersion::V2_3, false)]
    #[case::map_v2_2(ConcreteFileVersion::V2_2, true)]
    #[case::map_v2_3(ConcreteFileVersion::V2_3, true)]
    #[tokio::test]
    async fn test_packed_key_on_non_struct_field_is_ignored(
        #[case] version: ConcreteFileVersion,
        #[case] map: bool,
    ) {
        let entries = StructArray::new(
            ArrowFields::from(vec![
                ArrowField::new("keys", DataType::Int32, false),
                ArrowField::new("values", DataType::Int32, true),
            ]),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
                Arc::new(Int32Array::from(vec![5, 6, 7, 8])),
            ],
            None,
        );
        let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0, 2, 3, 4]));
        let nested: ArrayRef = if map {
            Arc::new(arrow_array::MapArray::new(
                Arc::new(ArrowField::new(
                    "entries",
                    entries.data_type().clone(),
                    false,
                )),
                offsets,
                entries,
                None,
                false,
            ))
        } else {
            Arc::new(ListArray::new(
                Arc::new(ArrowField::new("item", entries.data_type().clone(), true)),
                offsets,
                Arc::new(entries),
                None,
            ))
        };
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", nested.data_type().clone(), true).with_metadata(packed_metadata()),
            ArrowField::new("b", DataType::Int32, true),
            ArrowField::new("c", DataType::Int32, true),
        ]));
        let expected = RecordBatch::try_new(
            schema.clone(),
            vec![
                nested,
                Arc::new(Int32Array::from(vec![10, 20, 30])),
                Arc::new(Int32Array::from(vec![100, 200, 300])),
            ],
        )
        .unwrap();

        let fs = FsFixture::default();
        crate::testing::write_lance_file(
            arrow_array::RecordBatchIterator::new(vec![Ok(expected.clone())], schema.clone()),
            &fs,
            version,
            FileWriterOptions::default(),
        )
        .await;
        let output = crate::testing::read_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FilterExpression::no_filter(),
        )
        .await;
        let actual = arrow_select::concat::concat_batches(&schema, &output).unwrap();
        assert_eq!(actual, expected);

        let reader = crate::testing::open_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FileReaderOptions::default(),
        )
        .await;
        let projection =
            reader_projection_from_column_names(version, reader.schema(), &["c"]).unwrap();
        let batches: Vec<RecordBatch> = reader
            .read_stream_projected(
                ReadBatchParams::RangeFull,
                1024,
                16,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].column(0), expected.column(2));
    }

    /// The slots of a null fixed-size list can hold valid structs. The writer clears
    /// the lists and maps in those slots, which must also work when they are required.
    #[rstest]
    #[case::list(false, false)]
    #[case::map(true, false)]
    #[case::nested_fixed_size_list(false, true)]
    #[tokio::test]
    async fn test_required_list_under_null_fixed_size_list(
        #[case] map: bool,
        #[case] nested: bool,
        #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)]
        version: ConcreteFileVersion,
        #[values(false, true)] null_parent_struct: bool,
    ) {
        fn structs(child: ArrayRef) -> ArrayRef {
            Arc::new(StructArray::new(
                vec![ArrowField::new("x", child.data_type().clone(), false)].into(),
                vec![child],
                None,
            ))
        }
        fn pairs(items: ArrayRef, validity: Option<NullBuffer>) -> ArrayRef {
            let field = ArrowField::new("item", items.data_type().clone(), true);
            Arc::new(FixedSizeListArray::new(Arc::new(field), 2, items, validity))
        }

        let num_rows = 3;
        let num_lists = if nested { num_rows * 4 } else { num_rows * 2 };
        let offsets = OffsetBuffer::from_lengths(vec![2; num_lists]);
        let values: ArrayRef = Arc::new(Int32Array::from_iter_values(0..num_lists as i32 * 2));
        let required: ArrayRef = if map {
            let entries = StructArray::new(
                vec![
                    ArrowField::new("keys", DataType::Int32, false),
                    ArrowField::new("values", DataType::Int32, true),
                ]
                .into(),
                vec![values.clone(), values],
                None,
            );
            let entries_field = ArrowField::new("entries", entries.data_type().clone(), false);
            Arc::new(arrow_array::MapArray::new(
                Arc::new(entries_field),
                offsets,
                entries,
                None,
                false,
            ))
        } else {
            let item_field = Arc::new(ArrowField::new("item", DataType::Int32, true));
            Arc::new(ListArray::new(item_field, offsets, values, None))
        };
        let mut items = structs(required);
        if nested {
            items = structs(pairs(items, None));
        }

        let validity = Some(NullBuffer::from(vec![true, false, true]));
        let column: ArrayRef = if null_parent_struct {
            let lists = pairs(items, None);
            Arc::new(StructArray::new(
                vec![ArrowField::new("f", lists.data_type().clone(), true)].into(),
                vec![lists],
                validity,
            ))
        } else {
            pairs(items, validity)
        };
        let expected = RecordBatch::try_from_iter_with_nullable([("a", column, true)]).unwrap();

        let fs = FsFixture::default();
        crate::testing::write_lance_file(
            arrow_array::RecordBatchIterator::new(vec![Ok(expected.clone())], expected.schema()),
            &fs,
            version,
            FileWriterOptions::default(),
        )
        .await;
        let output = crate::testing::read_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FilterExpression::no_filter(),
        )
        .await;
        let actual = arrow_select::concat::concat_batches(&expected.schema(), &output).unwrap();
        assert_eq!(actual, expected);
    }

    fn struct_array(fields: ArrowFields, nulls: Option<NullBuffer>) -> StructArray {
        StructArray::new(
            fields,
            vec![
                Arc::new(Int32Array::from(vec![10, 99, 30])),
                Arc::new(Int32Array::from(vec![11, 98, 31])),
            ],
            nulls,
        )
    }

    /// Writer preflight uses the same name-selected arrays as encoding, so a
    /// rejected reordered batch cannot leave earlier field encoders mutated.
    #[tokio::test]
    async fn test_v2_0_writer_atomically_rejects_reordered_null_structs() {
        let struct_fields: ArrowFields = vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
        ]
        .into();
        let struct_field = ArrowField::new("s", DataType::Struct(struct_fields.clone()), true);
        let writer_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, true),
            struct_field.clone(),
        ]));
        let batch_schema = Arc::new(ArrowSchema::new(vec![
            struct_field,
            ArrowField::new("id", DataType::Int32, true),
        ]));
        let null_structs = struct_array(
            struct_fields.clone(),
            Some(NullBuffer::from(vec![true, false, true])),
        );
        let invalid_batch = RecordBatch::try_new(
            batch_schema.clone(),
            vec![
                Arc::new(null_structs),
                Arc::new(Int32Array::from(vec![1, 2, 3])),
            ],
        )
        .unwrap();
        let lance_schema = LanceSchema::try_from(writer_schema.as_ref()).unwrap();

        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            lance_schema.clone(),
            ConcreteFileVersion::V2_0,
            FileWriterOptions::default(),
        )
        .unwrap();
        let error = writer.write_batch(&invalid_batch).await.unwrap_err();

        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        let message = error.to_string();
        assert!(message.contains("struct validity"), "{message}");
        assert!(message.contains("2.0"), "{message}");
        assert!(message.contains("1 null value"), "{message}");

        let valid_batch = RecordBatch::try_new(
            batch_schema,
            vec![
                Arc::new(struct_array(struct_fields, None)),
                Arc::new(Int32Array::from(vec![4, 5, 6])),
            ],
        )
        .unwrap();
        writer.write_batch(&valid_batch).await.unwrap();
        writer.finish().await.unwrap();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(
            read_int32_column(
                &reader,
                &lance_schema,
                ConcreteFileVersion::V2_0,
                "id",
                lance_io::ReadBatchParams::RangeFull,
            )
            .await,
            vec![Some(4), Some(5), Some(6)]
        );
    }

    /// The 2.1+ preflight must pair each field with the array encoding will select for
    /// it. Pairing `batch.columns()` positionally against the schema misreads a batch
    /// whose column order differs: it rejects a legal null in the nullable field while
    /// naming the non-nullable one, and lets a null through in the non-nullable field.
    #[rstest]
    #[case::null_in_nullable_field(true, true)]
    #[case::null_in_non_nullable_field(false, false)]
    #[tokio::test]
    async fn test_structural_writer_verifies_name_selected_nullability(
        #[values(
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
        #[case] null_in_nullable: bool,
        #[case] should_succeed: bool,
    ) {
        // The schema declares "a" non-nullable; the batch puts "b" first, so a
        // positional pairing would check "a" against "b"'s array. The batch's
        // columns are both nullable (what `record_batch!` builds); the writer's
        // schema is the contract being checked.
        let writer_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, true),
        ]));
        let with_null: Vec<Option<i32>> = vec![Some(1), None, Some(3)];
        let without_null: Vec<Option<i32>> = vec![Some(4), Some(5), Some(6)];
        let (b, a) = if null_in_nullable {
            (with_null, without_null)
        } else {
            (without_null, with_null)
        };
        let batch = arrow_array::record_batch!(("b", Int32, b), ("a", Int32, a)).unwrap();

        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            LanceSchema::try_from(writer_schema.as_ref()).unwrap(),
            version,
            FileWriterOptions::default(),
        )
        .unwrap();

        let result = writer.write_batch(&batch).await;
        if should_succeed {
            result.expect("a null in the nullable field must be accepted");
            writer.finish().await.unwrap();
        } else {
            let error = result.unwrap_err();
            assert!(
                matches!(error, lance_core::Error::InvalidInput { .. }),
                "expected InvalidInput, got: {error}"
            );
            assert!(
                error
                    .to_string()
                    .contains("field `a` contained null values"),
                "expected the error to name field `a`, got: {error}"
            );
        }
    }

    /// With two batch columns named `a`, encoding selects the first via
    /// `column_by_name`, so the nullability preflight must check that same first
    /// column. Non-nullable `a` sits at schema index 1, where a positional pairing
    /// would line it up with the second `a` (which carries a null) and wrongly
    /// reject; name selection validates the first `a` that is actually written.
    /// Guards against a future positional fast path reintroducing the mismatch.
    #[rstest]
    #[tokio::test]
    async fn test_structural_writer_checks_first_duplicate_column_nullability(
        #[values(
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        let writer_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("z", DataType::Int32, true),
            ArrowField::new("a", DataType::Int32, false),
        ]));
        let lance_schema = LanceSchema::try_from(writer_schema.as_ref()).unwrap();
        // Two columns named "a": the first is what `column_by_name` (and the
        // encoder) selects and is null-free; the second carries a null and must
        // be ignored by the name-selected check.
        let first_a: Vec<Option<i32>> = vec![Some(1), Some(2), Some(3)];
        let second_a: Vec<Option<i32>> = vec![Some(4), None, Some(6)];
        let z: Vec<Option<i32>> = vec![Some(7), Some(8), Some(9)];
        let batch = arrow_array::record_batch!(
            ("a", Int32, first_a),
            ("a", Int32, second_a),
            ("z", Int32, z)
        )
        .unwrap();

        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            lance_schema.clone(),
            version,
            FileWriterOptions::default(),
        )
        .unwrap();

        writer
            .write_batch(&batch)
            .await
            .expect("the first \"a\" is null-free, so the name-selected check accepts it");
        writer.finish().await.unwrap();

        // Read `a` back: the encoder must have written the first `a` (null-free),
        // not the second. A positional fast path on the encoding side would write
        // the second `a` and its null, passing the preflight but only failing here.
        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(
            read_int32_column(
                &reader,
                &lance_schema,
                version,
                "a",
                lance_io::ReadBatchParams::RangeFull,
            )
            .await,
            vec![Some(1), Some(2), Some(3)]
        );
    }

    /// A batch missing a column the schema names is rejected when arrays are
    /// selected by name, not written short. The type preflight leaves a missing
    /// column for this step (`check_batch` skips absent columns), so the error
    /// has to come from the name selection itself.
    #[rstest]
    #[tokio::test]
    async fn test_structural_writer_rejects_batch_missing_column(
        #[values(
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        // The schema names "a" and "b", both nullable so only the absence of a
        // column can fail the write; the batch carries only "a".
        let writer_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
        ]));
        let a: Vec<Option<i32>> = vec![Some(1), Some(2), Some(3)];
        let batch = arrow_array::record_batch!(("a", Int32, a)).unwrap();

        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            LanceSchema::try_from(writer_schema.as_ref()).unwrap(),
            version,
            FileWriterOptions::default(),
        )
        .unwrap();

        let error = writer.write_batch(&batch).await.unwrap_err();
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput, got: {error}"
        );
        assert!(
            error.to_string().contains("missing the column `b`"),
            "expected the error to name the missing column `b`, got: {error}"
        );
    }

    /// V2.0 null-struct validation applies only to list values that are logically
    /// encoded, excluding unselected backing values and values under null lists.
    #[rstest]
    #[case::non_empty_slice(1, 1, false, true)]
    #[case::empty_slice(1, 0, false, true)]
    #[case::garbage_under_null_list(0, 2, true, true)]
    #[case::selected_null_struct(0, 1, false, false)]
    #[tokio::test]
    async fn test_v2_0_writer_validates_logical_list_structs(
        #[case] offset: usize,
        #[case] len: usize,
        #[case] has_null_list: bool,
        #[case] should_succeed: bool,
    ) {
        let struct_fields: ArrowFields = vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
        ]
        .into();
        let struct_values = struct_array(
            struct_fields.clone(),
            Some(NullBuffer::from(vec![false, true, true])),
        );
        let item_field = Arc::new(ArrowField::new(
            "item",
            DataType::Struct(struct_fields),
            true,
        ));
        let list_nulls = has_null_list.then(|| NullBuffer::from(vec![false, true, true]));
        let list = ListArray::new(
            item_field,
            OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 1, 2, 3])),
            Arc::new(struct_values),
            list_nulls,
        );
        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "items",
            list.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![Arc::new(list.slice(offset, len))],
        )
        .unwrap();
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();

        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            lance_schema,
            ConcreteFileVersion::V2_0,
            FileWriterOptions::default(),
        )
        .unwrap();

        let result = writer.write_batch(&batch).await;
        if !should_succeed {
            let error = result.unwrap_err();
            assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
            assert!(error.to_string().contains("struct validity"));
            return;
        }
        result.unwrap();
        writer.finish().await.unwrap();
    }

    /// The 2.0 reader cannot decode a fixed-size list of structs, so the 2.0
    /// writer must refuse one instead of writing a file that cannot be read.
    #[tokio::test]
    async fn test_v2_0_writer_rejects_fixed_size_list_of_structs() {
        let struct_fields: ArrowFields = vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
        ]
        .into();
        let struct_values = struct_array(struct_fields.clone(), None);
        let item_field = Arc::new(ArrowField::new(
            "item",
            DataType::Struct(struct_fields),
            true,
        ));
        let list = FixedSizeListArray::new(item_field, 1, Arc::new(struct_values), None);
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("items", list.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3])), Arc::new(list)],
        )
        .unwrap();
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();

        let fs = FsFixture::default();
        let result = async {
            let mut writer = create_writer(
                fs.storage.create(&fs.tmp_path).await?,
                lance_schema,
                ConcreteFileVersion::V2_0,
                FileWriterOptions::default(),
            )?;
            writer.write_batch(&batch).await?;
            writer.finish().await
        }
        .await;
        let error = result.expect_err("a 2.0 fixed-size list of structs was written");
        assert!(
            matches!(error, lance_core::Error::NotSupported { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("FixedSizeList"), "{error}");
    }

    /// The public in-memory v2.0 encoder must enforce the invariant for both
    /// ordinary multi-column structs and packed structs.
    #[rstest]
    #[case::ordinary(false)]
    #[case::packed(true)]
    #[tokio::test]
    async fn test_v2_0_encoding_strategy_rejects_null_structs(#[case] is_packed: bool) {
        let struct_fields: ArrowFields = vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
        ]
        .into();
        let mut struct_field = ArrowField::new("s", DataType::Struct(struct_fields.clone()), true);
        if is_packed {
            struct_field = struct_field.with_metadata(HashMap::from([(
                PACKED_STRUCT_META_KEY.to_owned(),
                "true".to_owned(),
            )]));
        }
        let arrow_schema = Arc::new(ArrowSchema::new(vec![struct_field]));
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![Arc::new(struct_array(
                struct_fields,
                Some(NullBuffer::from(vec![true, false, true])),
            ))],
        )
        .unwrap();
        let lance_schema = Arc::new(LanceSchema::try_from(arrow_schema.as_ref()).unwrap());
        let strategy = versions::v2_0::encoding_strategy();

        let mut batch_encoder = BatchEncoder::try_new(
            lance_schema.as_ref(),
            strategy.as_ref(),
            &EncodingOptions::default(),
        )
        .unwrap();
        let mut external_buffers = OutOfLineBuffers::new(0, 64);
        let direct_result = batch_encoder.field_encoders[0].maybe_encode(
            batch.column(0).clone(),
            &mut external_buffers,
            RepDefBuilder::default(),
            0,
            batch.num_rows() as u64,
        );
        let Err(direct_error) = direct_result else {
            panic!("public BatchEncoder bypassed v2.0 validation");
        };
        assert!(matches!(
            direct_error,
            lance_core::Error::InvalidInput { .. }
        ));
        assert!(direct_error.to_string().contains("struct validity"));

        let options = EncodingOptions::default();
        let field = &lance_schema.fields[0];
        let context = FieldEncodingContext {
            strategy: strategy.as_ref(),
            options: &options,
            root_field_metadata: &field.metadata,
        };
        let mut column_index = ColumnIndexSequence::default();
        let mut factory_encoder = strategy
            .create_field_encoder(field, &mut column_index, &context)
            .unwrap();
        let factory_result = factory_encoder.maybe_encode(
            batch.column(0).clone(),
            &mut OutOfLineBuffers::new(0, 64),
            RepDefBuilder::default(),
            0,
            batch.num_rows() as u64,
        );
        let Err(factory_error) = factory_result else {
            panic!("public create_field_encoder bypassed v2.0 validation");
        };
        assert!(matches!(
            factory_error,
            lance_core::Error::InvalidInput { .. }
        ));
        assert!(factory_error.to_string().contains("struct validity"));

        let error = encode_batch(
            &batch,
            lance_schema,
            strategy.as_ref(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap_err();

        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        let message = error.to_string();
        assert!(message.contains("struct validity"), "{message}");
        assert!(message.contains("2.0"), "{message}");
        assert!(message.contains("1 null value"), "{message}");
    }

    #[test]
    fn test_v2_0_primitive_fsl_preparation_reuses_array() {
        let item_field = Arc::new(ArrowField::new("item", DataType::Float32, true));
        let array: ArrayRef = Arc::new(FixedSizeListArray::new(
            item_field.clone(),
            2,
            Arc::new(Float32Array::from(vec![0.0; 6])),
            Some(NullBuffer::from(vec![true, false, true])),
        ));
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "vector",
            DataType::FixedSizeList(item_field, 2),
            true,
        )]);
        let lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();
        let strategy = versions::v2_0::encoding_strategy();
        let options = EncodingOptions::default();
        let field = &lance_schema.fields[0];
        let context = FieldEncodingContext {
            strategy: strategy.as_ref(),
            options: &options,
            root_field_metadata: &field.metadata,
        };
        let mut column_index = ColumnIndexSequence::default();
        let mut encoder = strategy
            .create_field_encoder(field, &mut column_index, &context)
            .unwrap();

        let prepared = encoder.prepare_array(array.clone()).unwrap();

        assert!(Arc::ptr_eq(&prepared, &array));
    }

    /// The blocking read path applies the same projection-length validation as
    /// the async path: a short single column resolves to its own length, and a
    /// mismatched-length projection errors up front.
    #[rstest]
    #[tokio::test]
    async fn test_blocking_read_unequal_length(
        #[values(ConcreteFileVersion::V2_0, ConcreteFileVersion::V2_1)]
        version: ConcreteFileVersion,
    ) {
        use lance_encoding::decoder::FilterExpression;
        use lance_io::ReadBatchParams;

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("c", DataType::Int32, true),
        ]));
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            lance_schema.clone(),
            version,
            FileWriterOptions::default(),
        )
        .unwrap();
        writer
            .write_column(0, Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])))
            .await
            .unwrap();
        writer
            .write_column(1, Arc::new(Int32Array::from(vec![100])))
            .await
            .unwrap();
        writer.finish().await.unwrap();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = Arc::new(
            FileReader::try_open(
                file_scheduler,
                None,
                Arc::<DecoderPlugins>::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap(),
        );

        // Single short column: RangeFull resolves to its own length (1).
        let proj_c = reader_projection_from_column_names(version, &lance_schema, &["c"]).unwrap();
        let reader_c = reader.clone();
        let batches = tokio::task::spawn_blocking(move || {
            reader_c
                .read_stream_projected_blocking(
                    ReadBatchParams::RangeFull,
                    1024,
                    Some(proj_c),
                    FilterExpression::no_filter(),
                )
                .unwrap()
                .collect::<std::result::Result<Vec<RecordBatch>, _>>()
                .unwrap()
        })
        .await
        .unwrap();
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 1);

        // A mismatched projection [a, c] errors on the blocking path too.
        let proj_ac =
            reader_projection_from_column_names(version, &lance_schema, &["a", "c"]).unwrap();
        let reader_ac = reader.clone();
        let is_err = tokio::task::spawn_blocking(move || {
            reader_ac
                .read_stream_projected_blocking(
                    ReadBatchParams::RangeFull,
                    1024,
                    Some(proj_ac),
                    FilterExpression::no_filter(),
                )
                .is_err()
        })
        .await
        .unwrap();
        assert!(
            is_err,
            "blocking full scan across unequal-length columns must error"
        );
    }

    /// Files written the ordinary (rectangular) way keep equal column lengths,
    /// so the unequal-length support is backwards compatible.
    #[tokio::test]
    async fn test_write_batch_keeps_equal_lengths() {
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
        ]));
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();

        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            lance_schema,
            ConcreteFileVersion::V2_1,
            FileWriterOptions::default(),
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(Int32Array::from(vec![4, 5, 6])),
            ],
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        let summary = writer.finish().await.unwrap();
        assert_eq!(summary.num_rows, 3);

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(reader.column_num_rows(0).unwrap(), 3);
        assert_eq!(reader.column_num_rows(1).unwrap(), 3);
    }

    #[tokio::test]
    async fn test_max_page_bytes_enforced() {
        let arrow_field = Field::new("data", DataType::UInt64, false);
        let arrow_schema = Schema::new(vec![arrow_field]);
        let lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();

        // 8MiB
        let data: Vec<u64> = (0..1_000_000).collect();
        let array = UInt64Array::from(data);
        let batch =
            RecordBatch::try_new(arrow_schema.clone().into(), vec![Arc::new(array)]).unwrap();

        let options = FileWriterOptions {
            max_page_bytes: Some(1024 * 1024), // 1MB
            ..Default::default()
        };

        let path = TempObjFile::default();
        let storage = Storage::local();
        let mut writer = create_writer(
            storage.create(&path).await.unwrap(),
            lance_schema,
            ConcreteFileVersion::V2_0,
            options,
        )
        .unwrap();

        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();

        let fs = FsFixture::default();
        let file_scheduler = fs
            .scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let column_meta = file_reader.metadata();

        let mut total_page_num: u32 = 0;
        for (col_idx, col_metadata) in column_meta.column_metadatas.iter().enumerate() {
            assert!(
                !col_metadata.pages.is_empty(),
                "Column {} has no pages",
                col_idx
            );

            for (page_idx, page) in col_metadata.pages.iter().enumerate() {
                total_page_num += 1;
                let total_size: u64 = page.buffer_sizes.iter().sum();
                assert!(
                    total_size <= 1024 * 1024,
                    "Column {} Page {} size {} exceeds 1MB limit",
                    col_idx,
                    page_idx,
                    total_size
                );
            }
        }

        assert_eq!(total_page_num, 8)
    }

    /// Values above the 32 KiB per-value threshold get default zstd only when it saves space.
    #[rstest]
    #[case::random_binary(DataType::Binary, false)]
    #[case::random_large_binary(DataType::LargeBinary, false)]
    #[case::text_utf8(DataType::Utf8, true)]
    #[case::text_large_utf8(DataType::LargeUtf8, true)]
    #[tokio::test]
    async fn test_large_values_use_default_compression_only_when_compressible(
        #[case] data_type: DataType,
        #[case] compressible: bool,
        #[values(
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        use rand::{RngCore, SeedableRng, rngs::SmallRng};

        let mut rng = SmallRng::seed_from_u64(7);
        let values: Vec<Option<Vec<u8>>> = (0..24)
            .map(|row| match row % 3 {
                0 if compressible => Some(
                    (0..1200)
                        .map(|line| format!("row {row} line {line}: the quick brown fox\n"))
                        .collect::<String>()
                        .into_bytes(),
                ),
                0 => {
                    let mut bytes = vec![0u8; 48 * 1024];
                    rng.fill_bytes(&mut bytes);
                    Some(bytes)
                }
                1 => None,
                _ => Some(Vec::new()),
            })
            .collect();
        let column: ArrayRef = match data_type {
            DataType::Binary => Arc::new(arrow_array::BinaryArray::from_iter(values)),
            DataType::LargeBinary => Arc::new(LargeBinaryArray::from_iter(values)),
            DataType::Utf8 => {
                Arc::new(StringArray::from_iter(values.into_iter().map(|value| {
                    value.map(|bytes| String::from_utf8(bytes).unwrap())
                })))
            }
            DataType::LargeUtf8 => Arc::new(arrow_array::LargeStringArray::from_iter(
                values
                    .into_iter()
                    .map(|value| value.map(|bytes| String::from_utf8(bytes).unwrap())),
            )),
            _ => unreachable!(),
        };
        let fs = FsFixture::default();
        write_single_column(
            &fs,
            ArrowField::new("data", data_type, true),
            column.clone(),
            version,
        )
        .await
        .unwrap();

        let file_reader = crate::testing::open_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FileReaderOptions::default(),
        )
        .await;
        let pages = &file_reader.metadata().column_metadatas[0].pages;
        assert_eq!(pages.len(), 1);
        let encoding = describe_encoding(&pages[0]);
        let expected_scheme = if version == ConcreteFileVersion::V2_3 {
            "scheme: Zstd"
        } else {
            "CompressionAlgorithmZstd"
        };
        assert_eq!(
            encoding.contains(expected_scheme),
            compressible,
            "{encoding}"
        );

        let batches: Vec<RecordBatch> = file_reader
            .read_stream(
                ReadBatchParams::RangeFull,
                1024,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].column(0).to_data(), column.to_data());
    }

    #[rstest]
    #[case::v2_1(ConcreteFileVersion::V2_1)]
    #[case::v2_2(ConcreteFileVersion::V2_2)]
    #[case::v2_3(ConcreteFileVersion::V2_3)]
    #[tokio::test]
    async fn test_max_page_bytes_splits_wide_values(#[case] version: ConcreteFileVersion) {
        let suffix = "x".repeat(40 * 1024 - 8);
        let values: Vec<_> = (0..20).map(|row| format!("{row:08}{suffix}")).collect();
        let batch = arrow_array::record_batch!(("data", LargeUtf8, values)).unwrap();
        let lance_schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
        let options = FileWriterOptions {
            max_page_bytes: Some(200 * 1024),
            ..Default::default()
        };

        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            lance_schema,
            version,
            options,
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();

        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(file_reader.metadata().column_metadatas[0].pages.len(), 4);

        let batches: Vec<RecordBatch> = file_reader
            .read_stream(
                ReadBatchParams::RangeFull,
                20,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let read = arrow_select::concat::concat_batches(&batch.schema(), &batches).unwrap();
        assert_eq!(read, batch);
    }

    fn assert_zero_max_page_bytes_error(error: lance_core::Error) {
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "unexpected error: {error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("max_page_bytes must be greater than 0, got 0")
        );
    }

    #[rstest]
    #[case::schema_writer(false)]
    #[case::lazy_writer(true)]
    #[tokio::test]
    async fn test_zero_max_page_bytes_rejected(#[case] lazy: bool) {
        let path = TempObjFile::default();
        let storage = Storage::local();
        let object_writer = storage.create(&path).await.unwrap();
        let options = FileWriterOptions {
            max_page_bytes: Some(0),
            ..Default::default()
        };

        let error = if lazy {
            let mut writer =
                versions::create_lazy_writer(ConcreteFileVersion::V2_0, object_writer, options)
                    .unwrap();
            let batch = arrow_array::record_batch!(("data", UInt64, [1])).unwrap();
            writer.write_batch(&batch).await.unwrap_err()
        } else {
            let schema = LanceSchema::try_from(&Schema::new(vec![Field::new(
                "data",
                DataType::UInt64,
                false,
            )]))
            .unwrap();
            versions::create_writer(ConcreteFileVersion::V2_0, object_writer, schema, options)
                .err()
                .expect("zero max_page_bytes should fail")
        };

        assert_zero_max_page_bytes_error(error);
    }

    #[tokio::test]
    async fn test_v2_0_writer_rejects_zero_max_page_bytes() {
        let path = TempObjFile::default();
        let storage = Storage::local();
        let object_writer = storage.create(&path).await.unwrap();
        let schema = LanceSchema::try_from(&Schema::new(vec![Field::new(
            "data",
            DataType::UInt64,
            false,
        )]))
        .unwrap();
        let options = FileWriterOptions {
            max_page_bytes: Some(0),
            ..Default::default()
        };

        let error = versions::v2_0::create_writer(object_writer, schema, options)
            .err()
            .expect("zero max_page_bytes should fail");
        assert_zero_max_page_bytes_error(error);
    }

    #[tokio::test]
    async fn test_v2_1_lazy_writer_rejects_zero_max_page_bytes() {
        let path = TempObjFile::default();
        let storage = Storage::local();
        let object_writer = storage.create(&path).await.unwrap();
        let options = FileWriterOptions {
            max_page_bytes: Some(0),
            ..Default::default()
        };
        let batch = arrow_array::record_batch!(("data", UInt64, [1])).unwrap();

        let mut writer = versions::v2_1::create_lazy_writer(object_writer, options);
        let error = writer.write_batch(&batch).await.unwrap_err();
        assert_zero_max_page_bytes_error(error);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_max_page_bytes_env_var() {
        // `set_var` is unsound while other test threads may read the environment,
        // so instead the test re-runs itself in a child process that starts with
        // the variable set. libtest names the thread after the running test, so
        // the child's filter cannot drift from this test's name.
        const CHILD_ENV: &str = "LANCE_TEST_MAX_PAGE_BYTES_CHILD";
        if std::env::var_os(CHILD_ENV).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    std::thread::current().name().unwrap(),
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                // 2MiB
                .env(ENV_LANCE_FILE_WRITER_MAX_PAGE_BYTES, "2097152")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success(),
                "child test failed: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            // libtest also exits 0 when the filter matches no test.
            assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
            return;
        }

        let arrow_field = Field::new("data", DataType::UInt64, false);
        let arrow_schema = Schema::new(vec![arrow_field]);
        let lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();
        // 4MiB
        let data: Vec<u64> = (0..500_000).collect();
        let array = UInt64Array::from(data);
        let batch =
            RecordBatch::try_new(arrow_schema.clone().into(), vec![Arc::new(array)]).unwrap();

        let options = FileWriterOptions {
            max_page_bytes: None, // enforce env
            ..Default::default()
        };

        let path = TempObjFile::default();
        let storage = Storage::local();
        let mut writer = create_writer(
            storage.create(&path).await.unwrap(),
            lance_schema.clone(),
            ConcreteFileVersion::V2_0,
            options,
        )
        .unwrap();

        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();

        let fs = FsFixture::default();
        let file_scheduler = fs
            .scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        for col_metadata in file_reader.metadata().column_metadatas.iter() {
            // Without the variable, the 4MB of values stay in one page.
            assert_eq!(col_metadata.pages.len(), 2);
            for page in col_metadata.pages.iter() {
                let total_size: u64 = page.buffer_sizes.iter().sum();
                assert!(
                    total_size <= 2 * 1024 * 1024,
                    "Page size {} exceeds 2MB limit",
                    total_size
                );
            }
        }
    }

    #[tokio::test]
    async fn test_compression_overrides_end_to_end() {
        // Create test schema with different column types
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("customer_id", DataType::Int32, false),
            ArrowField::new("product_id", DataType::Int32, false),
            ArrowField::new("quantity", DataType::Int32, false),
            ArrowField::new("price", DataType::Float32, false),
            ArrowField::new("description", DataType::Utf8, false),
        ]));

        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();

        // Create test data with patterns suitable for different compression
        let mut customer_ids = Int32Builder::new();
        let mut product_ids = Int32Builder::new();
        let mut quantities = Int32Builder::new();
        let mut prices = Float32Builder::new();
        let mut descriptions = Vec::new();

        // Generate data with specific patterns:
        // - customer_id: highly repetitive (good for RLE)
        // - product_id: moderately repetitive (good for RLE)
        // - quantity: random values (not good for RLE)
        // - price: some repetition
        // - description: long strings (good for Zstd)
        for i in 0..10000 {
            // Customer ID repeats every 100 rows (100 unique customers)
            // This creates runs of 100 identical values
            customer_ids.append_value(i / 100);

            // Product ID has only 5 unique values with long runs
            product_ids.append_value(i / 2000);

            // Quantity is mostly 1 with occasional other values
            quantities.append_value(if i % 10 == 0 { 5 } else { 1 });

            // Price has only 3 unique values
            prices.append_value(match i % 3 {
                0 => 9.99,
                1 => 19.99,
                _ => 29.99,
            });

            // Descriptions are repetitive but we'll keep them simple
            descriptions.push(format!("Product {}", i / 2000));
        }

        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(customer_ids.finish()),
                Arc::new(product_ids.finish()),
                Arc::new(quantities.finish()),
                Arc::new(prices.finish()),
                Arc::new(StringArray::from(descriptions)),
            ],
        )
        .unwrap();

        // Configure compression parameters
        let mut params = CompressionParams::new();

        // RLE for ID columns (ends with _id)
        params.columns.insert(
            "*_id".to_string(),
            CompressionFieldParams {
                rle_threshold: Some(0.5), // Lower threshold to trigger RLE more easily
                compression: None,        // Will use default compression if any
                compression_level: None,
                bss: Some(lance_encoding::compression_config::BssMode::Off), // Explicitly disable BSS to ensure RLE is used
                alp: None,
                axis_delta: None,
                minichunk_size: None,
            },
        );

        // For now, we'll skip Zstd compression since it's not imported
        // In a real implementation, you could add other compression types here

        // Configure file writer options
        let options = FileWriterOptions {
            max_page_bytes: Some(64 * 1024), // 64KB pages
            ..Default::default()
        };

        // Write the file
        let path = TempObjFile::default();
        let storage = Storage::local();

        let mut writer = create_v2_1_writer_with_compression(
            storage.create(&path).await.unwrap(),
            lance_schema.clone(),
            options,
            params,
        )
        .unwrap();

        writer.write_batch(&batch).await.unwrap();
        writer.add_schema_metadata("compression_test", "configured_compression");
        writer.finish().await.unwrap();

        // Now write the same data without compression overrides for comparison
        let path_no_compression = TempObjFile::default();
        let default_options = FileWriterOptions {
            max_page_bytes: Some(64 * 1024),
            ..Default::default()
        };

        let mut writer_no_compression = create_writer(
            storage.create(&path_no_compression).await.unwrap(),
            lance_schema.clone(),
            ConcreteFileVersion::V2_1,
            default_options,
        )
        .unwrap();

        writer_no_compression.write_batch(&batch).await.unwrap();
        writer_no_compression.finish().await.unwrap();

        // Note: With our current data patterns and RLE compression, the compressed file
        // might actually be slightly larger due to compression metadata overhead.
        // This is expected and the test is mainly to verify the system works end-to-end.

        // Read back the compressed file and verify data integrity
        let fs = FsFixture::default();
        let file_scheduler = fs
            .scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();

        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        // Verify metadata
        let metadata = file_reader.metadata();
        assert_eq!(metadata.version(), ConcreteFileVersion::V2_1);

        let schema = file_reader.schema();
        assert_eq!(
            schema.metadata.get("compression_test"),
            Some(&"configured_compression".to_string())
        );

        // Verify the actual encodings used
        let column_metadatas = &metadata.column_metadatas;

        // Check customer_id column (index 0) - should use RLE due to our configuration
        assert!(!column_metadatas[0].pages.is_empty());
        let customer_id_encoding = describe_encoding(&column_metadatas[0].pages[0]);
        assert!(
            customer_id_encoding.contains("RLE") || customer_id_encoding.contains("Rle"),
            "customer_id column should use RLE encoding due to '*_id' pattern match, but got: {}",
            customer_id_encoding
        );

        // Check product_id column (index 1) - should use RLE due to our configuration
        assert!(!column_metadatas[1].pages.is_empty());
        let product_id_encoding = describe_encoding(&column_metadatas[1].pages[0]);
        assert!(
            product_id_encoding.contains("RLE") || product_id_encoding.contains("Rle"),
            "product_id column should use RLE encoding due to '*_id' pattern match, but got: {}",
            product_id_encoding
        );
    }

    #[tokio::test]
    async fn test_field_metadata_compression() {
        // Test that field metadata compression settings are respected
        let mut metadata = HashMap::new();
        metadata.insert(
            lance_encoding::constants::COMPRESSION_META_KEY.to_string(),
            "zstd".to_string(),
        );
        metadata.insert(
            lance_encoding::constants::COMPRESSION_LEVEL_META_KEY.to_string(),
            "6".to_string(),
        );

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("text", DataType::Utf8, false).with_metadata(metadata.clone()),
            ArrowField::new("data", DataType::Int32, false).with_metadata(HashMap::from([(
                lance_encoding::constants::COMPRESSION_META_KEY.to_string(),
                "none".to_string(),
            )])),
        ]));

        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();

        // Create test data
        let id_array = Int32Array::from_iter_values(0..1000);
        let text_array = StringArray::from_iter_values(
            (0..1000).map(|i| format!("test string {} repeated text", i)),
        );
        let data_array = Int32Array::from_iter_values((0..1000).map(|i| i * 2));

        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(id_array),
                Arc::new(text_array),
                Arc::new(data_array),
            ],
        )
        .unwrap();

        let path = TempObjFile::default();
        let storage = Storage::local();

        // Create encoding strategy that will read from field metadata
        let params = CompressionParams::new();
        let options = FileWriterOptions::default();
        let mut writer = create_v2_1_writer_with_compression(
            storage.create(&path).await.unwrap(),
            lance_schema.clone(),
            options,
            params,
        )
        .unwrap();

        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();

        // Read back metadata
        let fs = FsFixture::default();
        let file_scheduler = fs
            .scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let column_metadatas = &file_reader.metadata().column_metadatas;

        // The text column (index 1) should use zstd compression based on metadata
        let text_encoding = describe_encoding(&column_metadatas[1].pages[0]);
        // For string columns, we expect Binary encoding with zstd compression
        assert!(
            text_encoding.contains("Zstd"),
            "text column should use zstd compression from field metadata, but got: {}",
            text_encoding
        );

        // The data column (index 2) should use no compression based on metadata
        let data_encoding = describe_encoding(&column_metadatas[2].pages[0]);
        // For Int32 columns with "none" compression, we expect Flat encoding without compression
        assert!(
            data_encoding.contains("Flat") && data_encoding.contains("compression: None"),
            "data column should use no compression from field metadata, but got: {}",
            data_encoding
        );
    }

    #[tokio::test]
    async fn test_field_metadata_rle_threshold() {
        // Test that RLE threshold from field metadata is respected
        let mut metadata = HashMap::new();
        metadata.insert(
            lance_encoding::constants::RLE_THRESHOLD_META_KEY.to_string(),
            "0.9".to_string(),
        );
        // Also set compression to ensure RLE is used
        metadata.insert(
            lance_encoding::constants::COMPRESSION_META_KEY.to_string(),
            "lz4".to_string(),
        );
        // Explicitly disable BSS to ensure RLE is tested
        metadata.insert(
            lance_encoding::constants::BSS_META_KEY.to_string(),
            "off".to_string(),
        );

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("status", DataType::Int32, false).with_metadata(metadata),
        ]));

        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();

        // Create data with very high repetition (3 runs for 10000 values = 0.0003 ratio)
        let status_array = Int32Array::from_iter_values(
            std::iter::repeat_n(200, 8000)
                .chain(std::iter::repeat_n(404, 1500))
                .chain(std::iter::repeat_n(500, 500)),
        );

        let batch =
            RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(status_array)]).unwrap();

        let path = TempObjFile::default();
        let storage = Storage::local();

        // Create encoding strategy that will read from field metadata
        let params = CompressionParams::new();
        let options = FileWriterOptions::default();
        let mut writer = create_v2_1_writer_with_compression(
            storage.create(&path).await.unwrap(),
            lance_schema.clone(),
            options,
            params,
        )
        .unwrap();

        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();

        // Read back and check encoding
        let fs = FsFixture::default();
        let file_scheduler = fs
            .scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let column_metadatas = &file_reader.metadata().column_metadatas;
        let status_encoding = describe_encoding(&column_metadatas[0].pages[0]);
        assert!(
            status_encoding.contains("RLE") || status_encoding.contains("Rle"),
            "status column should use RLE encoding due to metadata threshold, but got: {}",
            status_encoding
        );
    }

    #[tokio::test]
    async fn test_v2_3_default_alp_auto_gate() {
        // With no ALP metadata, the v2.3 writer defaults to AlpMode::Auto: finite
        // decimal floats pass the entropy gate, high-entropy floats stay flat, and
        // run-heavy floats pick RLE instead of inflating 4-9x under ALP.
        use futures::TryStreamExt;
        use lance_encoding::decoder::FilterExpression;
        use lance_io::ReadBatchParams;

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("prices", DataType::Float64, false),
            ArrowField::new("random", DataType::Float64, false),
            ArrowField::new("runs", DataType::Float32, false),
        ]));
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();

        let n = 8192usize;
        let prices = arrow_array::Float64Array::from_iter_values(
            (0..n).map(|i| ((i * 73) % 10000) as f64 / 100.0),
        );
        // Reuse a fixed LCG so the test is deterministic across platforms. The
        // [-1e12, 1e12) range matches the high-entropy fixture used by the
        // `should_use_alp` unit test: near-uniform bytes in every position.
        let mut state = 0x05ee_da1b_2026_1023_u64;
        let random = arrow_array::Float64Array::from_iter_values((0..n).map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 * (2e12 / (1u64 << 53) as f64)) - 1e12
        }));
        let runs =
            arrow_array::Float32Array::from_iter_values((0..n).map(|i| match (i / 128) % 3 {
                0 => 0.0_f32,
                1 => 1.0_f32,
                _ => -1.0_f32,
            }));
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![Arc::new(prices), Arc::new(random), Arc::new(runs.clone())],
        )
        .unwrap();

        let path = TempObjFile::default();
        let storage = Storage::local();
        let mut writer = create_v2_3_writer_with_compression(
            storage.create(&path).await.unwrap(),
            lance_schema.clone(),
            FileWriterOptions::default(),
            CompressionParams::new(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();

        let fs = FsFixture::default();
        let file_scheduler = fs
            .scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let column_metadatas = &file_reader.metadata().column_metadatas;
        let prices_encoding = describe_encoding(&column_metadatas[0].pages[0]);
        let random_encoding = describe_encoding(&column_metadatas[1].pages[0]);
        let runs_encoding = describe_encoding(&column_metadatas[2].pages[0]);
        let runs_bytes: u64 = column_metadatas[2].pages[0].buffer_sizes.iter().sum();
        assert!(
            prices_encoding.contains("Alp"),
            "prices column should use ALP via the Auto gate, got: {prices_encoding}"
        );
        assert!(
            !random_encoding.contains("Alp"),
            "random column should stay flat under the Auto gate, got: {random_encoding}"
        );
        assert!(
            runs_encoding.contains("Rle") && !runs_encoding.contains("Alp"),
            "run-heavy float column should pick RLE over ALP under Auto, got: {runs_encoding}"
        );
        assert!(
            runs_bytes < 1024,
            "run-heavy float column should compress under 1 KiB with RLE, got {runs_bytes} bytes"
        );

        // All columns must round-trip bitwise; this also exercises the reader.
        let projection = reader_projection_from_column_names(
            ConcreteFileVersion::V2_3,
            &lance_schema,
            &["prices", "random", "runs"],
        )
        .unwrap();
        let batches: Vec<RecordBatch> = file_reader
            .read_stream_projected(
                ReadBatchParams::RangeFull,
                1024,
                16,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let got_prices: Vec<u64> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<arrow_array::Float64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
            })
            .collect();
        assert_eq!(
            got_prices,
            (0..n)
                .map(|i| (((i * 73) % 10000) as f64 / 100.0).to_bits())
                .collect::<Vec<_>>()
        );
        let got_runs: Vec<u32> = batches
            .iter()
            .flat_map(|b| {
                b.column(2)
                    .as_any()
                    .downcast_ref::<arrow_array::Float32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
            })
            .collect();
        assert_eq!(
            got_runs,
            runs.values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn test_field_metadata_alp_round_trip() {
        use futures::TryStreamExt;
        use lance_encoding::constants::ALP_META_KEY;
        use lance_encoding::decoder::FilterExpression;
        use lance_io::ReadBatchParams;

        let mut metadata = HashMap::new();
        metadata.insert(ALP_META_KEY.to_string(), "on".to_string());

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("price", DataType::Float32, false).with_metadata(metadata.clone()),
            ArrowField::new("sensor", DataType::Float64, false).with_metadata(metadata),
        ]));
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();

        let n = 8192usize;
        let prices =
            Float32Array::from_iter_values((0..n).map(|i| ((i * 73) % 10000) as f32 / 100.0));
        let sensors = arrow_array::Float64Array::from_iter_values(
            (0..n).map(|i| ((i * 73) % 10000) as f64 / 100.0),
        );
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![Arc::new(prices), Arc::new(sensors)],
        )
        .unwrap();

        let path = TempObjFile::default();
        let storage = Storage::local();
        let mut writer = create_v2_3_writer_with_compression(
            storage.create(&path).await.unwrap(),
            lance_schema.clone(),
            FileWriterOptions::default(),
            CompressionParams::new(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();

        let fs = FsFixture::default();
        let file_scheduler = fs
            .scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        // Both float columns should have been written with the ALP codec.
        let column_metadatas = &file_reader.metadata().column_metadatas;
        for (i, column) in ["price", "sensor"].iter().enumerate() {
            let encoding = describe_encoding(&column_metadatas[i].pages[0]);
            assert!(
                encoding.contains("Alp"),
                "column {column} should use ALP encoding, got: {encoding}"
            );
        }

        // Full pipeline round-trip must be bitwise identical.
        let projection = reader_projection_from_column_names(
            ConcreteFileVersion::V2_3,
            &lance_schema,
            &["price", "sensor"],
        )
        .unwrap();
        let batches: Vec<RecordBatch> = file_reader
            .read_stream_projected(
                ReadBatchParams::RangeFull,
                1024,
                16,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let got_prices: Vec<u32> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
            })
            .collect();
        let got_sensors: Vec<u64> = batches
            .iter()
            .flat_map(|b| {
                b.column(1)
                    .as_any()
                    .downcast_ref::<arrow_array::Float64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
            })
            .collect();
        assert_eq!(
            got_prices,
            (0..n)
                .map(|i| (((i * 73) % 10000) as f32 / 100.0).to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            got_sensors,
            (0..n)
                .map(|i| (((i * 73) % 10000) as f64 / 100.0).to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn test_large_page_split_on_read() {
        use arrow_array::Array;
        use futures::TryStreamExt;
        use lance_encoding::decoder::FilterExpression;
        use lance_io::ReadBatchParams;

        // Test that large pages written with relaxed limits can be split during read

        let arrow_field = ArrowField::new("data", DataType::Binary, false);
        let arrow_schema = ArrowSchema::new(vec![arrow_field]);
        let lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();

        // Create a large binary value (40MB) to trigger large page creation
        let large_value = vec![42u8; 40 * 1024 * 1024];
        let array = arrow_array::BinaryArray::from(vec![
            Some(large_value.as_slice()),
            Some(b"small value"),
        ]);
        let batch = RecordBatch::try_new(Arc::new(arrow_schema), vec![Arc::new(array)]).unwrap();

        // Write with relaxed page size limit (128MB)
        let options = FileWriterOptions {
            max_page_bytes: Some(128 * 1024 * 1024),
            ..Default::default()
        };

        let fs = FsFixture::default();
        let path = fs.tmp_path;

        let mut writer = create_writer(
            fs.storage.create(&path).await.unwrap(),
            lance_schema.clone(),
            ConcreteFileVersion::V2_1,
            options,
        )
        .unwrap();

        writer.write_batch(&batch).await.unwrap();
        let write_summary = writer.finish().await.unwrap();
        assert_eq!(write_summary.num_rows, 2);
        assert_eq!(
            write_summary.size_bytes,
            fs.storage.size(&path).await.unwrap()
        );

        // Read back with split configuration
        let file_scheduler = fs
            .scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();

        // Configure reader to split pages larger than 10MB into chunks
        let reader_options = FileReaderOptions {
            read_chunk_size: 10 * 1024 * 1024, // 10MB chunks
            ..Default::default()
        };

        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            reader_options,
        )
        .await
        .unwrap();

        // Read the data back
        let stream = file_reader
            .read_stream(
                ReadBatchParams::RangeFull,
                1024,
                10, // batch_readahead
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();

        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        assert_eq!(batches.len(), 1);

        // Verify the data is correctly read despite splitting
        let read_array = batches[0].column(0);
        let read_binary = read_array
            .as_any()
            .downcast_ref::<arrow_array::BinaryArray>()
            .unwrap();

        assert_eq!(read_binary.len(), 2);
        assert_eq!(read_binary.value(0).len(), 40 * 1024 * 1024);
        assert_eq!(read_binary.value(1), b"small value");

        // Verify first value matches what we wrote
        assert!(read_binary.value(0).iter().all(|&b| b == 42u8));
    }

    fn spill_config() -> (TempObjFile, Arc<Storage>) {
        let spill_path = TempObjFile::default();
        (spill_path, Arc::new(Storage::local()))
    }

    fn make_batches(num_batches: i32, num_cols: usize, rows_per_batch: i32) -> Vec<RecordBatch> {
        let fields: Vec<_> = (0..num_cols)
            .map(|c| ArrowField::new(format!("c{c}"), DataType::Int32, false))
            .collect();
        let schema = Arc::new(ArrowSchema::new(fields));
        (0..num_batches)
            .map(|i| {
                let cols: Vec<Arc<dyn arrow_array::Array>> = (0..num_cols)
                    .map(|c| {
                        let start = (i * rows_per_batch + c as i32) * 100;
                        Arc::new(Int32Array::from_iter_values(start..start + rows_per_batch))
                            as Arc<dyn arrow_array::Array>
                    })
                    .collect();
                RecordBatch::try_new(schema.clone(), cols).unwrap()
            })
            .collect()
    }

    async fn write_and_read_batches(
        batches: &[RecordBatch],
        spill: Option<(Arc<Storage>, lance_io::storage::Path)>,
    ) -> Vec<RecordBatch> {
        let fs = FsFixture::default();
        let lance_schema = LanceSchema::try_from(batches[0].schema().as_ref()).unwrap();
        let writer = fs.storage.create(&fs.tmp_path).await.unwrap();
        let mut file_writer = create_writer(
            writer,
            lance_schema,
            ConcreteFileVersion::V2_1,
            FileWriterOptions::default(),
        )
        .unwrap();
        if let Some((store, path)) = spill {
            file_writer = file_writer.with_page_metadata_spill(store, path);
        }
        for batch in batches {
            file_writer.write_batch(batch).await.unwrap();
        }
        file_writer.add_schema_metadata("foo", "bar");
        file_writer.finish().await.unwrap();

        crate::testing::read_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await
    }

    #[rstest::rstest]
    #[case::multi_col(20, 2, 100)]
    #[case::many_batches(50, 2, 100)]
    #[tokio::test]
    async fn test_page_metadata_spill_roundtrip(
        #[case] num_batches: i32,
        #[case] num_cols: usize,
        #[case] rows_per_batch: i32,
    ) {
        let batches = make_batches(num_batches, num_cols, rows_per_batch);
        let baseline = write_and_read_batches(&batches, None).await;
        let (spill_path, spill_store) = spill_config();
        let spilled =
            write_and_read_batches(&batches, Some((spill_store, spill_path.as_ref().clone())))
                .await;
        assert_eq!(baseline, spilled);
    }

    #[tokio::test]
    async fn test_page_metadata_spill_many_columns() {
        let batches = make_batches(10, 500, 100);
        let baseline = write_and_read_batches(&batches, None).await;
        let (spill_path, spill_store) = spill_config();
        let spilled =
            write_and_read_batches(&batches, Some((spill_store, spill_path.as_ref().clone())))
                .await;
        assert_eq!(baseline, spilled);
    }

    /// A smooth trajectory with a constant dimension, a NaN payload and a signed
    /// zero, so the round trip checks float bits rather than float equality.
    /// With `num_levels`, every value is instead one of that many levels.
    fn pcodec_trajectory(num_rows: usize, dimension: usize, num_levels: Option<usize>) -> Vec<f64> {
        let mut values: Vec<f64> = (0..num_rows * dimension)
            .map(|i| {
                let (row, item) = (i / dimension, i % dimension);
                match item {
                    _ if num_levels.is_some() => (i % num_levels.unwrap()) as f64,
                    0 if dimension > 1 => 1.0,
                    _ => (row as f64 * 0.01 * (item + 1) as f64).sin() * 100.0 + item as f64,
                }
            })
            .collect();
        values[dimension + 1] = f64::from_bits(0x7ff8_dead_beef_0001);
        values[2 * dimension + 1] = -0.0;
        values
    }

    /// Writes `array` as the 2.3 column "signal" and opens it again.
    async fn write_v2_3_signal(
        array: &ArrayRef,
        metadata: HashMap<String, String>,
        params: CompressionParams,
    ) -> lance_core::Result<(FileReader, LanceSchema)> {
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("signal", array.data_type().clone(), array.null_count() > 0)
                .with_metadata(metadata),
        ]));
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
        let batch = RecordBatch::try_new(arrow_schema, vec![array.clone()]).unwrap();

        let path = TempObjFile::default();
        let storage = Storage::local();
        let mut writer = create_v2_3_writer_with_compression(
            storage.create(&path).await.unwrap(),
            lance_schema.clone(),
            FileWriterOptions::default(),
            params,
        )
        .unwrap();
        writer.write_batch(&batch).await?;
        writer.finish().await?;

        let fs = FsFixture::default();
        let file_scheduler = fs
            .scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        Ok((file_reader, lance_schema))
    }

    async fn read_v2_3_signal(
        file_reader: &FileReader,
        lance_schema: &LanceSchema,
        params: lance_io::ReadBatchParams,
    ) -> ArrayRef {
        use futures::TryStreamExt;
        use lance_encoding::decoder::FilterExpression;

        let projection = reader_projection_from_column_names(
            ConcreteFileVersion::V2_3,
            lance_schema,
            &["signal"],
        )
        .unwrap();
        let batches: Vec<RecordBatch> = file_reader
            .read_stream_projected(params, 1024, 16, projection, FilterExpression::no_filter())
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let columns: Vec<&dyn Array> = batches.iter().map(|b| b.column(0).as_ref()).collect();
        arrow_select::concat::concat(&columns).unwrap()
    }

    fn pcodec_metadata() -> HashMap<String, String> {
        HashMap::from([(
            lance_encoding::constants::COMPRESSION_META_KEY.to_string(),
            "pcodec".to_string(),
        )])
    }

    fn page_encodings(file_reader: &FileReader) -> Vec<String> {
        file_reader.metadata().column_metadatas[0]
            .pages
            .iter()
            .map(describe_encoding)
            .collect()
    }

    #[rstest]
    #[case::narrow_f16(DataType::Float16, vec![6], None, 5000)]
    #[case::narrow_f32(DataType::Float32, vec![3], None, 5000)]
    #[case::nested_f64(DataType::Float64, vec![4, 4], None, 5000)]
    #[case::wide_f64(DataType::Float64, vec![64], None, 5000)]
    // Rows wider than half a chunk still need two rows per non-final chunk.
    #[case::very_wide_f64(DataType::Float64, vec![4096], None, 7)]
    #[case::scalar_f64(DataType::Float64, vec![], None, 5000)]
    // Few distinct values would otherwise be dictionary encoded.
    #[case::few_levels_f64(DataType::Float64, vec![], Some(4), 5000)]
    #[case::few_levels_vector_f64(DataType::Float64, vec![8], Some(4), 5000)]
    #[tokio::test]
    async fn test_v2_3_pcodec_round_trip(
        #[case] item_type: DataType,
        #[case] dims: Vec<i32>,
        #[case] num_levels: Option<usize>,
        #[case] num_rows: usize,
    ) {
        use lance_io::ReadBatchParams;

        let dimension = dims.iter().product::<i32>() as usize;
        let values = pcodec_trajectory(num_rows, dimension, num_levels);
        let mut array: ArrayRef = match item_type {
            DataType::Float16 => {
                Arc::new(Float16Array::from_iter_values(values.iter().map(|v| {
                    <Float16Type as ArrowPrimitiveType>::Native::from_f64(*v)
                })))
            }
            DataType::Float32 => Arc::new(Float32Array::from_iter_values(
                values.iter().map(|v| *v as f32),
            )),
            _ => Arc::new(arrow_array::Float64Array::from(values)),
        };
        for dim in dims.iter().rev() {
            let item = Arc::new(ArrowField::new("item", array.data_type().clone(), true));
            array = Arc::new(FixedSizeListArray::new(item, *dim, array, None));
        }
        let mut compression_metadata = pcodec_metadata();
        compression_metadata.insert(MINICHUNK_SIZE_META_KEY.into(), "65536".into());
        let (file_reader, lance_schema) =
            write_v2_3_signal(&array, compression_metadata, CompressionParams::new())
                .await
                .unwrap();
        for encoding in page_encodings(&file_reader) {
            assert!(
                encoding.contains("Pcodec"),
                "expected pcodec, got: {encoding}"
            );
        }

        // Arrow compares primitive values bytewise, so equality is bit-exact.
        let full = read_v2_3_signal(&file_reader, &lance_schema, ReadBatchParams::RangeFull).await;
        assert_eq!(full.to_data(), array.to_data());
        let last_row = num_rows as u32 - 1;
        for row in [0, 1, 2, 1023, 1024, last_row]
            .into_iter()
            .filter(|r| *r <= last_row)
        {
            let taken = read_v2_3_signal(
                &file_reader,
                &lance_schema,
                ReadBatchParams::Indices(arrow_array::UInt32Array::from(vec![row])),
            )
            .await;
            assert_eq!(taken.to_data(), array.slice(row as usize, 1).to_data());
        }
    }

    /// A `FixedSizeList<Float64, dimension>` trajectory with optional null
    /// items and null rows.
    fn pcodec_vectors(
        num_rows: usize,
        dimension: i32,
        item_validity: Option<NullBuffer>,
        row_validity: Option<NullBuffer>,
    ) -> ArrayRef {
        let values = pcodec_trajectory(num_rows, dimension as usize, None);
        let items = arrow_array::Float64Array::new(values.into(), item_validity);
        let item = Arc::new(ArrowField::new("item", DataType::Float64, true));
        Arc::new(FixedSizeListArray::new(
            item,
            dimension,
            Arc::new(items),
            row_validity,
        ))
    }

    #[rstest]
    // pcodec cannot hold null items, so wide rows fall back to full zip
    // instead of failing in a raw mini-block.
    #[case::wide_null_items(
        pcodec_vectors(64, 1024, Some(NullBuffer::from_iter((0..64 * 1024).map(|i| i != 5))), None),
        false
    )]
    // Mostly-null wide rows would otherwise be stored sparse and uncompressed.
    #[case::mostly_null_wide_rows(
        pcodec_vectors(5000, 64, None, Some(NullBuffer::from_iter((0..5000).map(|i| i % 4 == 0)))),
        true
    )]
    #[tokio::test]
    async fn test_v2_3_pcodec_routing(#[case] array: ArrayRef, #[case] expect_pcodec: bool) {
        let (file_reader, lance_schema) =
            write_v2_3_signal(&array, pcodec_metadata(), CompressionParams::new())
                .await
                .unwrap();
        for encoding in page_encodings(&file_reader) {
            assert_eq!(encoding.contains("Pcodec"), expect_pcodec, "{encoding}");
        }
        let full = read_v2_3_signal(
            &file_reader,
            &lance_schema,
            lance_io::ReadBatchParams::RangeFull,
        )
        .await;
        assert_eq!(full.to_data(), array.to_data());
    }

    #[tokio::test]
    async fn test_v2_3_pcodec_rejects_full_zip() {
        let array = pcodec_vectors(16, 16, None, None);
        let mut metadata = pcodec_metadata();
        metadata.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            "fullzip".to_string(),
        );
        let err = write_v2_3_signal(&array, metadata, CompressionParams::new())
            .await
            .unwrap_err();
        assert!(
            matches!(err, lance_core::Error::InvalidInput { .. }),
            "{err}"
        );
        assert!(
            err.to_string()
                .contains("Field 'signal' requests pcodec compression"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn test_v2_3_pcodec_params_keep_dictionary_buffers_writable() {
        // Configured through CompressionParams, pcodec does not disable the
        // dictionary, whose indices and values must keep their own compression.
        let array: ArrayRef = Arc::new(arrow_array::Float64Array::from(pcodec_trajectory(
            5000,
            1,
            Some(4),
        )));
        let mut params = CompressionParams::new();
        params.columns.insert(
            "signal".to_string(),
            CompressionFieldParams {
                compression: Some("pcodec".to_string()),
                ..Default::default()
            },
        );
        let (file_reader, lance_schema) = write_v2_3_signal(&array, HashMap::new(), params)
            .await
            .unwrap();
        let read = read_v2_3_signal(
            &file_reader,
            &lance_schema,
            lance_io::ReadBatchParams::RangeFull,
        )
        .await;
        assert_eq!(read.to_data(), array.to_data());
    }
    #[rstest]
    #[case::mixed(false)]
    #[case::all_null(true)]
    #[tokio::test]
    async fn test_write_fixed_size_list_masked_struct_nulls(
        #[case] all_null: bool,
        #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)]
        version: ConcreteFileVersion,
        #[values(false, true)] sliced: bool,
        #[values(false, true)] column_write: bool,
    ) {
        let valid = if all_null {
            vec![false; 4]
        } else {
            vec![true, false, true, false]
        };
        let child_valid: Vec<bool> = valid.iter().flat_map(|valid| [*valid; 2]).collect();
        let values = Int32Array::from(
            child_valid
                .iter()
                .enumerate()
                .map(|(i, valid)| valid.then_some(i as i32))
                .collect::<Vec<_>>(),
        );
        let entries = Arc::new(StructArray::new(
            vec![ArrowField::new("value", DataType::Int32, false)].into(),
            vec![Arc::new(values)],
            Some(NullBuffer::from(child_valid)),
        ));
        let lists = FixedSizeListArray::try_new(
            Arc::new(ArrowField::new("item", entries.data_type().clone(), false)),
            2,
            entries,
            Some(NullBuffer::from(valid)),
        )
        .unwrap();
        let lists = if sliced { lists.slice(1, 2) } else { lists };
        let batch =
            RecordBatch::try_from_iter(vec![("lists", Arc::new(lists) as ArrayRef)]).unwrap();
        let fs = FsFixture::default();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            LanceSchema::try_from(batch.schema().as_ref()).unwrap(),
            version,
            FileWriterOptions::default(),
        )
        .unwrap();
        if column_write {
            writer
                .write_column(0, batch["lists"].clone())
                .await
                .unwrap();
        } else {
            writer.write_batch(&batch).await.unwrap();
        }
        assert_eq!(
            writer.finish().await.unwrap().num_rows,
            batch.num_rows() as u64
        );
        let scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let batches: Vec<RecordBatch> = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                2,
                1,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let actual = arrow_select::concat::concat_batches(&batch.schema(), &batches).unwrap();
        assert_eq!(actual, batch);
    }

    /// Every visible value of the required child is equal, so 2.2 stores a constant
    /// page. The slots of a null fixed-size list hold valid items, which the page
    /// must not turn into nulls in the required child.
    #[rstest]
    #[case::int32(Arc::new(Int32Array::from(vec![0; 6])))]
    #[case::boolean(Arc::new(arrow_array::BooleanArray::from(vec![false; 6])))]
    #[case::utf8(Arc::new(StringArray::from(vec![""; 6])))]
    #[tokio::test]
    async fn test_constant_required_child_under_null_fixed_size_list(
        #[case] values: ArrayRef,
        #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)]
        version: ConcreteFileVersion,
        #[values(false, true)] null_parent_struct: bool,
        #[values(false, true)] all_null: bool,
    ) {
        let validity = Some(NullBuffer::from(vec![false, !all_null, false]));
        let items = StructArray::new(
            vec![ArrowField::new("x", values.data_type().clone(), false)].into(),
            vec![values],
            None,
        );
        let item_field = Arc::new(ArrowField::new("item", items.data_type().clone(), true));
        let list_validity = validity.clone().filter(|_| !null_parent_struct);
        let lists = FixedSizeListArray::new(item_field, 2, Arc::new(items), list_validity);
        let column: ArrayRef = if null_parent_struct {
            Arc::new(StructArray::new(
                vec![ArrowField::new("f", lists.data_type().clone(), true)].into(),
                vec![Arc::new(lists)],
                validity,
            ))
        } else {
            Arc::new(lists)
        };
        let expected = RecordBatch::try_from_iter_with_nullable([("a", column, true)]).unwrap();

        let fs = FsFixture::default();
        crate::testing::write_lance_file(
            arrow_array::RecordBatchIterator::new(vec![Ok(expected.clone())], expected.schema()),
            &fs,
            version,
            FileWriterOptions::default(),
        )
        .await;
        let output = crate::testing::read_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FilterExpression::no_filter(),
        )
        .await;
        let actual = arrow_select::concat::concat_batches(&expected.schema(), &output).unwrap();
        assert_eq!(actual, expected);
    }

    /// How the items of [`null_list_of_structs`] hold their fields.
    #[derive(Clone, Copy, Debug)]
    enum Items {
        /// The items are nullable and the last one is null.
        Nullable,
        /// Like `Nullable`, with the fields in a required struct inside each item.
        Nested,
        /// Like `Nullable`, with the fields in a fixed-size list inside each item. That
        /// list has two items, so every child is used twice.
        NestedList,
        /// Like `NestedList`, and the items of the inner list are required. The inner
        /// list in the null item is null, and so are the items it hides.
        NestedRequiredList,
        /// The items are required, so none is null.
        Required,
    }

    /// A column of fixed-size lists of two struct items. The first list is null.
    fn null_list_of_structs(
        (fields, children): (Vec<ArrowField>, Vec<ArrayRef>),
        items: Items,
        null_parent_struct: bool,
    ) -> RecordBatch {
        let num_items = children[0].len();
        let (fields, children) = match items {
            Items::Nested => {
                let inner = StructArray::new(fields.into(), children, None);
                (
                    vec![ArrowField::new("inner", inner.data_type().clone(), false)],
                    vec![Arc::new(inner) as ArrayRef],
                )
            }
            Items::NestedList | Items::NestedRequiredList => {
                let children = children
                    .iter()
                    .map(|child| {
                        arrow_select::concat::concat(&[child.as_ref(), child.as_ref()]).unwrap()
                    })
                    .collect();
                let nullable = matches!(items, Items::NestedList);
                let validity = (!nullable).then(|| {
                    NullBuffer::from_iter((0..num_items).map(|item| item != num_items - 1))
                });
                let hidden = validity.as_ref().map(|validity| validity.expand(2));
                let inner = StructArray::new(fields.into(), children, hidden);
                let item = ArrowField::new("item", inner.data_type().clone(), nullable);
                let lists = FixedSizeListArray::new(Arc::new(item), 2, Arc::new(inner), validity);
                (
                    vec![ArrowField::new("inner", lists.data_type().clone(), true)],
                    vec![Arc::new(lists) as ArrayRef],
                )
            }
            _ => (fields, children),
        };
        let item_nullable = !matches!(items, Items::Required);
        let item_validity = item_nullable
            .then(|| NullBuffer::from_iter((0..num_items).map(|item| item != num_items - 1)));
        let items = StructArray::new(fields.into(), children, item_validity);
        let item_field = Arc::new(ArrowField::new(
            "item",
            items.data_type().clone(),
            item_nullable,
        ));
        let validity = Some(NullBuffer::from_iter(
            (0..num_items / 2).map(|row| row != 0),
        ));
        let list_validity = validity.clone().filter(|_| !null_parent_struct);
        let lists = FixedSizeListArray::new(item_field, 2, Arc::new(items), list_validity);
        let column: ArrayRef = if null_parent_struct {
            Arc::new(StructArray::new(
                vec![ArrowField::new("f", lists.data_type().clone(), true)].into(),
                vec![Arc::new(lists)],
                validity,
            ))
        } else {
            Arc::new(lists)
        };
        RecordBatch::try_from_iter_with_nullable([("a", column, true)]).unwrap()
    }

    /// A required `x` beside a nullable `score`, for six items.
    fn x_and_score(score: ArrayRef) -> (Vec<ArrowField>, Vec<ArrayRef>) {
        (
            vec![
                ArrowField::new("x", DataType::Float32, false),
                ArrowField::new("score", DataType::Float32, true),
            ],
            vec![
                Arc::new(Float32Array::from(vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5])) as ArrayRef,
                score,
            ],
        )
    }

    /// `[[{a: 1, l: [[10]]}], null, [null]]` with a required `l`.
    fn required_nested_list_under_null_item() -> RecordBatch {
        let inner = ListArray::new(
            Arc::new(ArrowField::new("item", DataType::Int32, true)),
            OffsetBuffer::from_lengths([1]),
            Arc::new(Int32Array::from(vec![10])),
            None,
        );
        let l = ListArray::new(
            Arc::new(ArrowField::new("item", inner.data_type().clone(), true)),
            OffsetBuffer::from_lengths([1, 0]),
            Arc::new(inner),
            None,
        );
        let items = StructArray::new(
            vec![
                ArrowField::new("a", DataType::Int32, true),
                ArrowField::new("l", l.data_type().clone(), false),
            ]
            .into(),
            vec![Arc::new(Int32Array::from(vec![Some(1), None])), Arc::new(l)],
            Some(NullBuffer::from(vec![true, false])),
        );
        let lists = ListArray::new(
            Arc::new(ArrowField::new("item", items.data_type().clone(), true)),
            OffsetBuffer::from_lengths([1, 0, 1]),
            Arc::new(items),
            Some(NullBuffer::from(vec![true, false, true])),
        );
        RecordBatch::try_from_iter_with_nullable([("a", Arc::new(lists) as ArrayRef, true)])
            .unwrap()
    }

    async fn write_then_read(
        fs: &FsFixture,
        batches: Vec<RecordBatch>,
        version: ConcreteFileVersion,
        options: FileWriterOptions,
    ) -> RecordBatch {
        let schema = batches[0].schema();
        crate::testing::write_lance_file(
            arrow_array::RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone()),
            fs,
            version,
            options,
        )
        .await;
        let output = crate::testing::read_lance_file(
            fs,
            Arc::<DecoderPlugins>::default(),
            FilterExpression::no_filter(),
        )
        .await;
        arrow_select::concat::concat_batches(&schema, &output).unwrap()
    }

    /// For each column, whether each of its pages is sparse.
    async fn sparse_pages(fs: &FsFixture) -> Vec<Vec<bool>> {
        let file_scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let metadata = FileReader::read_all_metadata(&file_scheduler)
            .await
            .unwrap();
        let is_sparse = |page: &PageInfo| match &page.encoding {
            PageEncoding::Planar(layout) => layout.sparse().is_some(),
            _ => false,
        };
        metadata
            .column_infos
            .iter()
            .map(|column| column.page_infos.iter().map(is_sparse).collect())
            .collect()
    }

    /// Sibling pages can disagree about the slots that a null list hides. The page of
    /// the required child marks them null once any item is null. The sparse page that
    /// 2.3 writes for an all-null or constant sibling keeps them valid, and the struct
    /// takes its validity from that page.
    #[rstest]
    #[case::all_null(Arc::new(Float32Array::from(vec![None::<f32>; 6])))]
    #[case::constant(Arc::new(Float32Array::from(vec![1.0; 6])))]
    #[tokio::test]
    async fn test_required_child_beside_sparse_sibling_under_null_fixed_size_list(
        #[case] score: ArrayRef,
        #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)]
        version: ConcreteFileVersion,
        #[values(Items::Nullable, Items::Nested, Items::NestedRequiredList)] items: Items,
        #[values(false, true)] null_parent_struct: bool,
    ) {
        let expected = null_list_of_structs(x_and_score(score), items, null_parent_struct);
        let fs = FsFixture::default();
        let options = FileWriterOptions::default();
        let actual = write_then_read(&fs, vec![expected.clone()], version, options).await;
        assert_eq!(actual, expected);
    }

    /// The wide first child is flushed after every batch and the required child is
    /// written as one page. Only the last batch has a null item, so the first page of
    /// the wide child keeps the slots of the null list valid, while the page of the
    /// required child makes them null.
    #[rstest]
    #[tokio::test]
    async fn test_required_child_under_null_fixed_size_list_with_uneven_pages(
        #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)]
        version: ConcreteFileVersion,
        #[values(Items::Nullable, Items::Nested, Items::NestedRequiredList)] items: Items,
        #[values(false, true)] null_parent_struct: bool,
    ) {
        const ROWS: usize = 20;
        let wide = StringArray::from_iter_values(
            (0..ROWS * 2).map(|i| format!("{i:04}{}", "v".repeat(600))),
        );
        let x = Int32Array::from_iter_values(0..(ROWS * 2) as i32);
        let children = (
            vec![
                ArrowField::new("wide", DataType::Utf8, true),
                ArrowField::new("x", DataType::Int32, false),
            ],
            vec![Arc::new(wide) as ArrayRef, Arc::new(x) as ArrayRef],
        );
        let expected = null_list_of_structs(children, items, null_parent_struct);

        let fs = FsFixture::default();
        let batches = (0..ROWS / 4)
            .map(|batch| expected.slice(batch * 4, 4))
            .collect();
        let options = FileWriterOptions {
            data_cache_bytes: Some(4096),
            ..Default::default()
        };
        let actual = write_then_read(&fs, batches, version, options).await;

        let pages = sparse_pages(&fs).await;
        assert!(
            pages.len() == 2 && pages[0].len() > 1 && pages[1].len() == 1,
            "`wide` must have several pages and `x` one page, got {pages:?}"
        );
        assert_eq!(actual, expected);
    }

    /// In a 2.3 file `wide` gets a dense page and then a sparse one, because its last
    /// values are all null, and `empty` gets only sparse pages. The dense page marks the
    /// slots of the null list null and the sparse pages keep them valid.
    #[rstest]
    #[tokio::test]
    async fn test_siblings_with_dense_and_sparse_pages_under_null_fixed_size_list(
        #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)]
        version: ConcreteFileVersion,
        #[values(
            Items::Nullable,
            Items::Nested,
            Items::NestedList,
            Items::NestedRequiredList
        )]
        items: Items,
        #[values(false, true)] null_parent_struct: bool,
    ) {
        let batch = |wide: StringArray| {
            let empty = Int32Array::from(vec![None::<i32>; wide.len()]);
            let children = (
                vec![
                    ArrowField::new("wide", DataType::Utf8, true),
                    ArrowField::new("empty", DataType::Int32, true),
                ],
                vec![Arc::new(wide) as ArrayRef, Arc::new(empty) as ArrayRef],
            );
            null_list_of_structs(children, items, null_parent_struct)
        };
        let wide = (0..8).map(|i| format!("{i:04}{}", "v".repeat(1500)));
        let batches = vec![
            batch(StringArray::from_iter_values(wide)),
            batch(StringArray::from(vec![None::<&str>; 8])),
        ];
        let expected =
            arrow_select::concat::concat_batches(&batches[0].schema(), &batches).unwrap();

        let fs = FsFixture::default();
        let options = FileWriterOptions {
            data_cache_bytes: Some(4096),
            ..Default::default()
        };
        let actual = write_then_read(&fs, batches, version, options).await;
        if version == ConcreteFileVersion::V2_3 {
            let pages = sparse_pages(&fs).await;
            assert!(
                pages[0].contains(&false)
                    && pages[0].contains(&true)
                    && pages[1].iter().all(|sparse| *sparse),
                "`wide` must have both kinds of page and `empty` only sparse ones, got {pages:?}"
            );
        }
        assert_eq!(actual, expected);
    }

    /// Shapes close to the failing ones that hold no hidden null in a required child:
    /// required items under a null list, and a required list of lists under a null item.
    #[rstest]
    #[case::required_item(null_list_of_structs(
        x_and_score(Arc::new(Float32Array::from(vec![None::<f32>; 6]))),
        Items::Required,
        false
    ))]
    #[case::required_item_under_null_struct(null_list_of_structs(
        x_and_score(Arc::new(Float32Array::from(vec![None::<f32>; 6]))),
        Items::Required,
        true
    ))]
    #[case::required_nested_list(required_nested_list_under_null_item())]
    #[tokio::test]
    async fn test_required_child_without_hidden_nulls(
        #[case] expected: RecordBatch,
        #[values(ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3)]
        version: ConcreteFileVersion,
    ) {
        let fs = FsFixture::default();
        let options = FileWriterOptions::default();
        let actual = write_then_read(&fs, vec![expected.clone()], version, options).await;
        assert_eq!(actual, expected);
    }

    fn pq_code_batches(
        arrow_schema: &Arc<Schema>,
        num_batches: u64,
        width: i32,
    ) -> Vec<RecordBatch> {
        (0..num_batches)
            .map(|i| {
                let rows = 300 + (i as usize * 37) % 200;
                let ids = UInt64Array::from_iter_values((0..rows as u64).map(|r| i * 10_000 + r));
                let bytes = arrow_array::UInt8Array::from_iter_values(
                    (0..rows * width as usize).map(|b| (b as u64 * 31 + i * 7) as u8),
                );
                let codes = FixedSizeListArray::try_new_from_values(bytes, width).unwrap();
                RecordBatch::try_new(
                    arrow_schema.clone(),
                    vec![Arc::new(ids) as ArrayRef, Arc::new(codes) as ArrayRef],
                )
                .unwrap()
            })
            .collect()
    }

    /// Deferring page writes behind later batches' encodes writes the same bytes.
    #[rstest]
    #[case::v2_0(ConcreteFileVersion::V2_0)]
    #[case::v2_1(ConcreteFileVersion::V2_1)]
    #[case::v2_2(ConcreteFileVersion::V2_2)]
    #[case::v2_3(ConcreteFileVersion::V2_3)]
    #[tokio::test]
    async fn test_deferred_batch_writes_match_inline(#[case] version: ConcreteFileVersion) {
        let obj_store = Arc::new(Storage::local());
        let width = 64_i32;
        let arrow_schema = Arc::new(Schema::new(vec![
            Field::new("_rowid", DataType::UInt64, false),
            Field::new(
                "pq_code",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, true)), width),
                true,
            ),
        ]));
        let batches = pq_code_batches(&arrow_schema, 12, width);

        let mut outputs = Vec::new();
        for max_pending in [None, Some(0), Some(1), Some(4), Some(100)] {
            let tmp_path = TempObjFile::default();
            let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
            let mut writer = create_writer(
                obj_store.create(&tmp_path).await.unwrap(),
                lance_schema,
                version,
                FileWriterOptions::default(),
            )
            .unwrap();
            for batch in &batches {
                match max_pending {
                    None => writer.write_batch(batch).await.unwrap(),
                    Some(n) => writer.write_batch_deferred(batch, n).await.unwrap(),
                }
            }
            writer.add_schema_metadata("foo", "bar");
            writer.finish().await.unwrap();
            outputs.push(obj_store.read_one_all(&tmp_path).await.unwrap());
        }
        for output in &outputs[1..] {
            assert_eq!(&outputs[0], output);
        }
    }

    /// A writer that fails every write once `fail_after` bytes were accepted.
    struct FailingWriter {
        written: usize,
        fail_after: usize,
    }

    impl tokio::io::AsyncWrite for FailingWriter {
        fn poll_write(
            mut self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            buf: &[u8],
        ) -> std::task::Poll<std::io::Result<usize>> {
            if self.written >= self.fail_after {
                return std::task::Poll::Ready(Err(std::io::Error::other(
                    "injected write failure",
                )));
            }
            self.written += buf.len();
            std::task::Poll::Ready(Ok(buf.len()))
        }

        fn poll_flush(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }

        fn poll_shutdown(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }
    }

    #[lance_derive::async_trait]
    impl Writer for FailingWriter {
        async fn tell(&mut self) -> lance_core::Result<usize> {
            Ok(self.written)
        }

        async fn shutdown(&mut self) -> lance_core::Result<lance_io::object_writer::WriteResult> {
            Ok(lance_io::object_writer::WriteResult {
                size: self.written,
                e_tag: None,
            })
        }
    }

    /// When a deferred page write fails, the error is returned, the encodes
    /// still pending are drained, and the writer can no longer be finished.
    #[rstest]
    #[case::v2_0(ConcreteFileVersion::V2_0)]
    #[case::v2_1(ConcreteFileVersion::V2_1)]
    #[case::v2_2(ConcreteFileVersion::V2_2)]
    #[case::v2_3(ConcreteFileVersion::V2_3)]
    #[tokio::test]
    async fn test_deferred_batch_write_failure_drains_pending(
        #[case] version: ConcreteFileVersion,
    ) {
        let width = 64_i32;
        let arrow_schema = Arc::new(Schema::new(vec![
            Field::new("_rowid", DataType::UInt64, false),
            Field::new(
                "pq_code",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, true)), width),
                true,
            ),
        ]));
        let batches = pq_code_batches(&arrow_schema, 40, width);
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
        // Small buffers make every batch emit pages, so writes (and failures) happen early.
        let options = FileWriterOptions {
            data_cache_bytes: Some(1024),
            max_page_bytes: Some(1024),
            keep_original_array: None,
        };
        let mut writer = create_writer(
            Box::new(FailingWriter {
                written: 0,
                fail_after: 4096,
            }),
            lance_schema,
            version,
            options,
        )
        .unwrap();

        let mut failed = false;
        for batch in &batches {
            if writer.write_batch_deferred(batch, 4).await.is_err() {
                failed = true;
                break;
            }
        }
        assert!(failed, "the injected write failure was never hit");
        // The failed call drained the pending encodes and discarded their pages, so the
        // writer must refuse to produce a file that is missing them.
        assert!(writer.write_pending().await.is_err());
        assert!(writer.write_batch_deferred(&batches[0], 4).await.is_err());
        assert!(writer.write_batch(&batches[0]).await.is_err());
        assert!(writer.finish().await.is_err());
    }

    /// Interleaving deferred writes with `write_batch`, `tell` and
    /// `add_global_buffer` writes the same bytes as writing everything inline.
    #[tokio::test]
    async fn test_deferred_batch_writes_mixed_with_other_operations() {
        let obj_store = Arc::new(Storage::local());
        let width = 8_i32;
        let arrow_schema = Arc::new(Schema::new(vec![
            Field::new("_rowid", DataType::UInt64, false),
            Field::new(
                "pq_code",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, true)), width),
                true,
            ),
        ]));
        let batches = pq_code_batches(&arrow_schema, 6, width);

        let mut outputs = Vec::new();
        for deferred in [false, true] {
            let tmp_path = TempObjFile::default();
            let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
            let mut writer = create_writer(
                obj_store.create(&tmp_path).await.unwrap(),
                lance_schema,
                ConcreteFileVersion::V2_1,
                FileWriterOptions::default(),
            )
            .unwrap();
            for (i, batch) in batches.iter().enumerate() {
                if deferred && i % 3 != 2 {
                    writer.write_batch_deferred(batch, 4).await.unwrap();
                } else {
                    writer.write_batch(batch).await.unwrap();
                }
                if i == 1 {
                    writer.tell().await.unwrap();
                }
                if i == 3 {
                    writer
                        .add_global_buffer(bytes::Bytes::from_static(b"gb"))
                        .await
                        .unwrap();
                }
            }
            let summary = writer.finish().await.unwrap();
            let expected_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
            assert_eq!(summary.num_rows, expected_rows as u64);
            outputs.push(obj_store.read_one_all(&tmp_path).await.unwrap());
        }
        assert_eq!(outputs[0], outputs[1]);
    }

    /// A deferred batch that needs out-of-line buffers cannot be positioned
    /// while earlier batches are unwritten, so it is rejected.
    #[tokio::test]
    async fn test_deferred_batch_with_out_of_line_buffers_is_rejected() {
        let obj_store = Arc::new(Storage::local());
        let arrow_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("blob", DataType::LargeBinary, true).with_metadata(HashMap::from([(
                lance_arrow::BLOB_META_KEY.to_string(),
                "true".to_string(),
            )])),
        ]));
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(arrow_array::Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(arrow_array::LargeBinaryArray::from_iter_values([
                    b"abc".as_slice(),
                    b"defg".as_slice(),
                ])) as ArrayRef,
            ],
        )
        .unwrap();
        let tmp_path = TempObjFile::default();
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
        let mut writer = create_writer(
            obj_store.create(&tmp_path).await.unwrap(),
            lance_schema,
            ConcreteFileVersion::V2_1,
            FileWriterOptions::default(),
        )
        .unwrap();
        // With nothing pending the first batch is positioned correctly.
        writer.write_batch_deferred(&batch, 4).await.unwrap();
        let err = writer.write_batch_deferred(&batch, 4).await.unwrap_err();
        assert!(
            err.to_string().contains("out-of-line buffers"),
            "unexpected error: {err}"
        );
        // The encoders consumed the rejected batch, so the file cannot be completed.
        assert!(writer.write_batch_deferred(&batch, 4).await.is_err());
        assert!(writer.finish().await.is_err());
    }

    /// The number of rows stored in the pages of the first column of a finished file.
    async fn stored_rows(obj_store: &Storage, path: &lance_io::storage::Path) -> u64 {
        use prost::Message;
        let file = obj_store.read_one_all(path).await.unwrap();
        let footer = &file[file.len() - 40..];
        let table = u64::from_le_bytes(footer[8..16].try_into().unwrap()) as usize;
        let offset = u64::from_le_bytes(file[table..table + 8].try_into().unwrap()) as usize;
        let length = u64::from_le_bytes(file[table + 8..table + 16].try_into().unwrap()) as usize;
        let column =
            crate::format::pbfile::ColumnMetadata::decode(&file[offset..offset + length]).unwrap();
        column.pages.iter().map(|page| page.length).sum()
    }

    /// A batch rejected by validation leaves the accepted batches intact, so skipping it
    /// and finishing writes every accepted row.
    #[rstest]
    #[case::v2_0(ConcreteFileVersion::V2_0)]
    #[case::v2_1(ConcreteFileVersion::V2_1)]
    #[case::v2_2(ConcreteFileVersion::V2_2)]
    #[case::v2_3(ConcreteFileVersion::V2_3)]
    #[tokio::test]
    async fn test_deferred_batch_rejected_by_validation_keeps_accepted_rows(
        #[case] version: ConcreteFileVersion,
    ) {
        let obj_store = Arc::new(Storage::local());
        let good =
            arrow_array::record_batch!(("id", UInt64, (0..2048_u64).collect::<Vec<_>>())).unwrap();
        let bad = arrow_array::record_batch!(("id", Utf8, ["bad"])).unwrap();
        let tmp_path = TempObjFile::default();
        let mut writer = create_writer(
            obj_store.create(&tmp_path).await.unwrap(),
            LanceSchema::try_from(good.schema().as_ref()).unwrap(),
            version,
            FileWriterOptions {
                data_cache_bytes: Some(1024),
                max_page_bytes: Some(1024),
                keep_original_array: None,
            },
        )
        .unwrap();
        writer.write_batch_deferred(&good, 4).await.unwrap();
        assert!(writer.write_batch_deferred(&bad, 4).await.is_err());
        let summary = writer.finish().await.unwrap();
        assert_eq!(summary.num_rows, 2048);
        assert_eq!(stored_rows(&obj_store, &tmp_path).await, 2048);
    }
    /// Eight rows with nulls, both signs and each precision's largest magnitude.
    fn decimal32_and_decimal64_batch() -> RecordBatch {
        let units = [
            Some(-999_999_999),
            None,
            Some(5),
            Some(-1),
            Some(999_999_999),
            None,
            Some(0),
            Some(42),
        ];
        let d32 = arrow_array::Decimal32Array::from(units.to_vec())
            .with_precision_and_scale(9, 2)
            .unwrap();
        let d64 = arrow_array::Decimal64Array::from_iter(
            units
                .iter()
                .map(|v| v.map(|v| i64::from(v) * 1_000_000_000 - 1)),
        )
        .with_precision_and_scale(18, 2)
        .unwrap();
        RecordBatch::try_from_iter([
            ("d32", Arc::new(d32) as arrow_array::ArrayRef),
            ("d64", Arc::new(d64) as arrow_array::ArrayRef),
        ])
        .unwrap()
    }

    /// A standalone file records `decimal:32` and `decimal:64` in its own schema,
    /// so only file version 2.3 may write them.
    #[rstest]
    #[case::v2_0(ConcreteFileVersion::V2_0)]
    #[case::v2_1(ConcreteFileVersion::V2_1)]
    #[case::v2_2(ConcreteFileVersion::V2_2)]
    #[tokio::test]
    async fn test_decimal32_and_decimal64_files_require_v2_3(#[case] version: ConcreteFileVersion) {
        let batch = decimal32_and_decimal64_batch();
        let fs = FsFixture::default();
        let object_writer = fs.storage.create(&fs.tmp_path).await.unwrap();
        let schema = LanceSchema::try_from(batch.schema_ref().as_ref()).unwrap();
        let error = create_writer(object_writer, schema, version, FileWriterOptions::default())
            .err()
            .expect("only 2.3 files store Decimal32 and Decimal64");
        assert!(
            error.to_string().contains("Decimal32(9, 2)"),
            "{version}: {error}"
        );
    }

    #[tokio::test]
    async fn test_decimal32_and_decimal64_files_round_trip_on_v2_3() {
        let batch = decimal32_and_decimal64_batch();
        let fs = FsFixture::default();
        let object_writer = fs.storage.create(&fs.tmp_path).await.unwrap();
        let schema = LanceSchema::try_from(batch.schema_ref().as_ref()).unwrap();
        let mut writer = create_writer(
            object_writer,
            schema,
            ConcreteFileVersion::V2_3,
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        let summary = writer.finish().await.unwrap();
        let file = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::new(summary.size_bytes))
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert_minichunk_scan_and_take(&reader, &batch).await;
    }

    async fn write_primitive_fsl(
        fs: &FsFixture,
        lists: &FixedSizeListArray,
        version: ConcreteFileVersion,
        is_column_write: bool,
    ) -> u64 {
        let batch =
            RecordBatch::try_from_iter(vec![("lists", Arc::new(lists.clone()) as ArrayRef)])
                .unwrap();
        let schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
        let mut writer = create_writer(
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            schema,
            version,
            FileWriterOptions::default(),
        )
        .unwrap();
        for part in [batch.slice(0, 1), batch.slice(1, batch.num_rows() - 1)] {
            if is_column_write {
                writer.write_column(0, part.column(0).clone()).await
            } else {
                writer.write_batch(&part).await
            }
            .expect("Arrow-valid fixed-size lists should be writable");
        }
        writer.add_schema_metadata("foo", "bar");
        writer.finish().await.unwrap().size_bytes
    }

    #[rstest]
    #[case::masked_values(true, false)]
    #[case::sliced_masked_values(true, true)]
    #[case::nullable_item(false, false)]
    #[tokio::test]
    async fn test_primitive_fsl_masked_items(
        #[case] item_is_non_nullable: bool,
        #[case] is_sliced: bool,
        #[values(
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
        #[values(false, true)] is_column_write: bool,
    ) {
        let item = Arc::new(ArrowField::new(
            "item",
            DataType::Int32,
            !item_is_non_nullable,
        ));
        let values = Arc::new(Int32Array::from(vec![
            Some(1),
            Some(3),
            None,
            None,
            Some(7),
            item_is_non_nullable.then_some(9),
        ]));
        let lists = FixedSizeListArray::try_new(
            item,
            2,
            values,
            Some(NullBuffer::from(vec![true, false, true])),
        )
        .unwrap();
        let lists = if is_sliced { lists.slice(1, 2) } else { lists };
        let fs = FsFixture::default();
        let size = write_primitive_fsl(&fs, &lists, version, is_column_write).await;

        let batches = crate::testing::read_lance_file(
            &fs,
            Arc::default(),
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await;
        let batch = arrow_select::concat::concat_batches(&batches[0].schema(), &batches).unwrap();
        let output = batch["lists"]
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        assert_eq!(output.len(), lists.len());
        assert_eq!(output.nulls(), lists.nulls());
        for row in 0..lists.len() {
            if lists.is_valid(row) {
                assert_eq!(output.value(row).to_data(), lists.value(row).to_data());
            }
        }

        // The stable format already treats the primitive list item field
        // as nullable. Compare against writing the same data with that schema.
        if version != ConcreteFileVersion::V2_3 && item_is_non_nullable {
            let canonical = FixedSizeListArray::new(
                Arc::new(ArrowField::new("item", DataType::Int32, true)),
                2,
                lists.values().clone(),
                lists.nulls().cloned(),
            );
            let control = FsFixture::default();
            let control_size =
                write_primitive_fsl(&control, &canonical, version, is_column_write).await;
            let actual = fs
                .storage
                .open(&fs.tmp_path)
                .await
                .unwrap()
                .get_range_u64(0..size)
                .await
                .unwrap();
            let expected = control
                .storage
                .open(&control.tmp_path)
                .await
                .unwrap()
                .get_range_u64(0..control_size)
                .await
                .unwrap();
            assert_eq!(actual, expected);
        }
    }

    #[tokio::test]
    async fn test_primitive_fsl_masked_items_sparse_mixed_chunks() {
        let fs = FsFixture::default();
        let width = 64;
        let values = Int32Array::from_iter(
            (0..width)
                .map(Some)
                .chain(std::iter::repeat_n(None, 4 * width as usize)),
        );
        let lists = FixedSizeListArray::new(
            Arc::new(ArrowField::new("item", DataType::Int32, false)),
            width,
            Arc::new(values),
            Some(NullBuffer::from(vec![true, false, false, false, false])),
        );
        write_primitive_fsl(&fs, &lists, ConcreteFileVersion::V2_3, false).await;
        let scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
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
        assert_eq!(pages.len(), 1);
        assert!(matches!(
            &pages[0].encoding,
            lance_encoding::decoder::PageEncoding::Planar(layout) if layout.sparse().is_some()
        ));
        let batches = futures::TryStreamExt::try_collect::<Vec<RecordBatch>>(
            reader
                .read_stream(
                    lance_io::ReadBatchParams::RangeFull,
                    2,
                    1,
                    lance_encoding::decoder::FilterExpression::no_filter(),
                )
                .await
                .unwrap(),
        )
        .await
        .unwrap();
        let batch = arrow_select::concat::concat_batches(&batches[0].schema(), &batches).unwrap();
        let output = batch["lists"]
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        assert_eq!(output.nulls(), lists.nulls());
        assert_eq!(output.value(0).to_data(), lists.value(0).to_data());
    }

    #[rstest]
    #[case::v2_2_utf8(ConcreteFileVersion::V2_2, false)]
    #[case::v2_2_binary(ConcreteFileVersion::V2_2, true)]
    #[case::v2_3_utf8(ConcreteFileVersion::V2_3, false)]
    #[case::v2_3_binary(ConcreteFileVersion::V2_3, true)]
    #[tokio::test]
    async fn wide_view_arrays_flush_and_mixed_streaming_dict_round_trip(
        #[case] version: ConcreteFileVersion,
        #[case] is_binary: bool,
    ) {
        use arrow_array::{BinaryArray, BinaryViewArray, StringViewArray};

        let make_plain = |rows: &[Option<&[u8]>]| -> ArrayRef {
            if is_binary {
                Arc::new(BinaryArray::from(rows.to_vec()))
            } else {
                Arc::new(StringArray::from(
                    rows.iter()
                        .map(|opt| opt.map(|b| std::str::from_utf8(b).unwrap()))
                        .collect::<Vec<_>>(),
                ))
            }
        };
        let make_view = |rows: &[Option<&[u8]>]| -> ArrayRef {
            if is_binary {
                Arc::new(BinaryViewArray::from(rows.to_vec()))
            } else {
                Arc::new(StringViewArray::from(
                    rows.iter()
                        .map(|opt| opt.map(|b| std::str::from_utf8(b).unwrap()))
                        .collect::<Vec<_>>(),
                ))
            }
        };

        let v0 = vec![b'a'; 64 * 1024];
        let v1 = vec![b'b'; 64 * 1024];
        let v2 = vec![b'c'; 64 * 1024];
        let rows_a: Vec<Option<&[u8]>> = vec![
            Some(v0.as_slice()),
            None,
            Some(v1.as_slice()),
            Some(v0.as_slice()),
            Some(v1.as_slice()),
            Some(v0.as_slice()),
            None,
            Some(v1.as_slice()),
        ];
        let rows_b: Vec<Option<&[u8]>> = vec![
            Some(v2.as_slice()),
            Some(v0.as_slice()),
            None,
            Some(v2.as_slice()),
            Some(v1.as_slice()),
            Some(v2.as_slice()),
            Some(v0.as_slice()),
            None,
        ];

        let file_dt = if is_binary {
            DataType::Binary
        } else {
            DataType::Utf8
        };
        let arrow_schema = Arc::new(ArrowSchema::new(vec![Field::new("payload", file_dt, true)]));
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();

        async fn read_all(fs: &FsFixture) -> RecordBatch {
            let reader = crate::testing::open_lance_file(
                fs,
                Arc::<DecoderPlugins>::default(),
                FileReaderOptions::default(),
            )
            .await;
            let batches: Vec<RecordBatch> = reader
                .read_stream(
                    ReadBatchParams::RangeFull,
                    1024,
                    16,
                    lance_encoding::decoder::FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            arrow_select::concat::concat_batches(&batches[0].schema(), &batches).unwrap()
        }

        // Case 1: Utf8View / BinaryView batches exceeding data_cache_bytes on activation.
        {
            let fs = FsFixture::default();
            let sink = fs.storage.create(&fs.tmp_path).await.unwrap();
            let mut writer = versions::create_writer(
                version,
                sink,
                lance_schema.clone(),
                FileWriterOptions {
                    data_cache_bytes: Some(256 * 1024),
                    ..Default::default()
                },
            )
            .unwrap();
            let mut expected_rows = Vec::new();
            for rows in [&rows_a, &rows_b, &rows_a] {
                let batch = RecordBatch::try_from_iter([("payload", make_view(rows))]).unwrap();
                writer.write_batch(&batch).await.unwrap();
                expected_rows.extend_from_slice(rows);
            }
            writer.finish().await.unwrap();

            let actual = read_all(&fs).await;
            let expected = make_plain(&expected_rows);
            assert_eq!(actual.column(0).as_ref(), expected.as_ref());
        }

        // Case 2: Active streaming dictionary (plain Utf8/Binary) followed by a view batch
        // across a flush, then another plain batch.
        {
            let fs = FsFixture::default();
            let sink = fs.storage.create(&fs.tmp_path).await.unwrap();
            let mut writer = versions::create_writer(
                version,
                sink,
                lance_schema.clone(),
                FileWriterOptions {
                    data_cache_bytes: Some(256 * 1024),
                    ..Default::default()
                },
            )
            .unwrap();
            let mut expected_rows = Vec::new();
            let sequence: Vec<(&[Option<&[u8]>], bool)> = vec![
                (&rows_a, false),
                (&rows_a, false),
                (&rows_b, true),
                (&rows_a, false),
            ];
            for (rows, as_view) in sequence {
                let arr = if as_view {
                    make_view(rows)
                } else {
                    make_plain(rows)
                };
                let batch = RecordBatch::try_from_iter([("payload", arr)]).unwrap();
                writer.write_batch(&batch).await.unwrap();
                expected_rows.extend_from_slice(rows);
            }
            writer.finish().await.unwrap();

            let actual = read_all(&fs).await;
            let expected = make_plain(&expected_rows);
            assert_eq!(actual.column(0).as_ref(), expected.as_ref());
        }

        // Case 3: Mixed plain + view arrays flushed together in the same AccumulationQueue
        // page with keep_original_array=true, in BOTH input orders (plain->view & view->plain).
        for plain_first in [true, false] {
            let fs = FsFixture::default();
            let sink = fs.storage.create(&fs.tmp_path).await.unwrap();
            let mut writer = versions::create_writer(
                version,
                sink,
                lance_schema.clone(),
                FileWriterOptions {
                    data_cache_bytes: Some(256 * 1024),
                    keep_original_array: Some(true),
                    ..Default::default()
                },
            )
            .unwrap();
            let small_rows: Vec<Option<&[u8]>> = vec![Some(v0.as_slice()), None];
            let first = if plain_first {
                make_plain(&small_rows)
            } else {
                make_view(&small_rows)
            };
            let second = if plain_first {
                make_view(&rows_b)
            } else {
                make_plain(&rows_b)
            };
            writer
                .write_batch(&RecordBatch::try_from_iter([("payload", first)]).unwrap())
                .await
                .unwrap();
            writer
                .write_batch(&RecordBatch::try_from_iter([("payload", second)]).unwrap())
                .await
                .unwrap();
            writer.finish().await.unwrap();

            let actual = read_all(&fs).await;
            let mut expected_rows = small_rows;
            expected_rows.extend_from_slice(&rows_b);
            let expected = make_plain(&expected_rows);
            assert_eq!(actual.column(0).as_ref(), expected.as_ref());
        }
    }
}

#[cfg(test)]
mod resource_tests {
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        cell::Cell,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use arrow_array::{
        Array, ArrayRef, BinaryArray, FixedSizeListArray, Int32Array, ListArray, NullArray,
        RecordBatch, StringArray, StructArray,
        builder::{BinaryViewBuilder, StringViewBuilder},
        record_batch,
        types::Int32Type,
    };
    use arrow_buffer::{NullBuffer, OffsetBuffer};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use bytes::Bytes;
    use futures::{StreamExt, TryStreamExt, stream};
    use lance_core::{
        Error, Result, cache::LanceCache, datatypes::Schema, utils::tempfile::TempStdDir,
    };
    use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
    #[cfg(unix)]
    use lance_io::storage::{Storage, StorageOptionsAccessor, StorageParams, StorageRegistry};
    use lance_io::{
        ReadBatchParams,
        scheduler::{ScanScheduler, SchedulerConfig},
        spill::{LocalSpillStore, PreparedSpillIo, SpillResources, SpillStore},
        storage::{Path, providers::local::rooted_local_store_for_test},
        utils::CachedFileSize,
    };
    use rstest::rstest;
    use tokio::io::AsyncWriteExt;

    use crate::{
        reader::{FileReader, FileReaderOptions},
        testing::{FsFixture, open_lance_file},
        version::ConcreteFileVersion,
        writer::{EncodingResources, FileWriter, ResourceFileWriter},
    };

    #[derive(Debug)]
    struct Budget {
        used: Arc<AtomicUsize>,
        encode_jobs: Arc<AtomicUsize>,
        active_jobs: Arc<AtomicUsize>,
        stage_creations: AtomicUsize,
        limit: usize,
        refuse: Option<&'static str>,
    }

    struct Lease {
        used: Arc<AtomicUsize>,
        bytes: usize,
    }

    impl Drop for Lease {
        fn drop(&mut self) {
            self.used.fetch_sub(self.bytes, Ordering::SeqCst);
        }
    }

    struct Dispatch {
        _lease: Box<dyn Send + Sync>,
        active_jobs: Arc<AtomicUsize>,
    }

    struct ActiveJob(Box<Dispatch>);

    impl Drop for ActiveJob {
        fn drop(&mut self) {
            self.0.active_jobs.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl PreparedSpillIo for Dispatch {
        fn start(self: Box<Self>) -> Result<Box<dyn Send + Sync>> {
            self.active_jobs.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(ActiveJob(self)))
        }
    }

    impl SpillResources for Budget {
        fn check_open(&self, _: &str) -> Result<()> {
            Ok(())
        }

        fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>> {
            if self.refuse == Some(stage)
                || self
                    .used
                    .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |used| {
                        used.checked_add(bytes).filter(|sum| *sum <= self.limit)
                    })
                    .is_err()
            {
                return Err(Error::execution(format!(
                    "test budget refused {bytes} bytes for {stage}"
                )));
            }
            Ok(Box::new(Lease {
                used: self.used.clone(),
                bytes,
            }))
        }

        fn prepare_io(&self, stage: &'static str) -> Result<Box<dyn PreparedSpillIo>> {
            let lease = self.reserve(stage, 1024)?;
            if stage == "encode file batch" {
                self.encode_jobs.fetch_add(1, Ordering::SeqCst);
            }
            if stage == "create staged file" {
                self.stage_creations.fetch_add(1, Ordering::SeqCst);
            }
            Ok(Box::new(Dispatch {
                _lease: lease,
                active_jobs: self.active_jobs.clone(),
            }))
        }
    }

    impl Budget {
        fn new(refuse: Option<&'static str>) -> Arc<Self> {
            Self::with_limit(16 * 1024 * 1024, refuse)
        }

        fn with_limit(limit: usize, refuse: Option<&'static str>) -> Arc<Self> {
            Arc::new(Self {
                used: Arc::new(AtomicUsize::new(0)),
                encode_jobs: Arc::new(AtomicUsize::new(0)),
                active_jobs: Arc::new(AtomicUsize::new(0)),
                stage_creations: AtomicUsize::new(0),
                limit,
                refuse,
            })
        }
    }

    fn nested_batch() -> RecordBatch {
        let lists = ListArray::from_iter_primitive::<Int32Type, _, _>([
            Some(vec![Some(1), None]),
            None,
            Some(vec![]),
            Some(vec![Some(2)]),
        ]);
        let labels = StringArray::from(vec![Some("one"), None, Some(""), Some("two")]);
        let nested = StructArray::from(vec![
            (
                Arc::new(Field::new("items", lists.data_type().clone(), true)),
                Arc::new(lists) as ArrayRef,
            ),
            (
                Arc::new(Field::new("label", DataType::Utf8, true)),
                Arc::new(labels) as ArrayRef,
            ),
        ]);
        let vectors = FixedSizeListArray::from_iter_primitive::<Int32Type, _, _>(
            [
                Some(vec![Some(1), Some(2)]),
                None,
                Some(vec![Some(3), Some(4)]),
                Some(vec![Some(5), None]),
            ],
            2,
        );
        RecordBatch::try_from_iter_with_nullable(vec![
            (
                "id",
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as ArrayRef,
                false,
            ),
            ("nested", Arc::new(nested) as ArrayRef, false),
            ("vector", Arc::new(vectors) as ArrayRef, true),
            ("all_null", Arc::new(NullArray::new(4)) as ArrayRef, true),
        ])
        .unwrap()
    }

    async fn create(
        fs: &FsFixture,
        batch: &RecordBatch,
        version: ConcreteFileVersion,
        resources: EncodingResources,
    ) -> ResourceFileWriter {
        let schema = Schema::try_from(batch.schema_ref().as_ref()).unwrap();
        FileWriter::with_encoding_resources(&fs.storage, &fs.tmp_path, schema, version, resources)
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn invocation_can_drain_encodes_with_unwritten_pages() {
        let fs = FsFixture::default();
        let budget = Budget::new(None);
        let batch = record_batch!(("id", Int32, [1, 2, 3])).unwrap();
        let mut writer = create(
            &fs,
            &batch,
            ConcreteFileVersion::V2_2,
            EncodingResources::new(budget.clone()),
        )
        .await;
        let before_batch = budget.used.load(Ordering::SeqCst);
        let result: Result<()> = tokio::time::timeout(std::time::Duration::from_secs(2), async {
            let result = async {
                writer
                    .write_batch_deferred_with_resources(&batch, 1)
                    .await?;
                assert_eq!(budget.active_jobs.load(Ordering::SeqCst), 1);
                Err(Error::execution("training input failed"))
            }
            .await;
            // An invocation drains the dispatched work before returning its
            // result to the caller, which still owns the undrained writer.
            while budget.active_jobs.load(Ordering::SeqCst) != 0 {
                tokio::task::yield_now().await;
            }
            result
        })
        .await
        .expect("unwritten pages must not keep an encode in the active job count");
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("training input failed")
        );
        assert!(budget.used.load(Ordering::SeqCst) > before_batch);
        writer.abort();
        assert_eq!(budget.used.load(Ordering::SeqCst), 0);
        assert!(!fs.storage.exists(&fs.tmp_path).await.unwrap());
    }

    #[rstest]
    #[case::stable(ConcreteFileVersion::V2_2)]
    #[case::next(ConcreteFileVersion::V2_3)]
    #[tokio::test]
    async fn deferred_pages_share_field_metadata(#[case] version: ConcreteFileVersion) {
        let fs = FsFixture::default();
        let budget = Budget::new(None);
        let field = Field::new("id", DataType::Int32, false)
            .with_metadata([("payload".to_string(), "x".repeat(LEAF_METADATA_BYTES))].into());
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field])),
            vec![Arc::new(Int32Array::from(vec![1]))],
        )
        .unwrap();
        let mut writer = create(&fs, &batch, version, EncodingResources::new(budget.clone())).await;
        // Initialize the expected Arrow field before measuring deferred pages.
        writer.write_batch_with_resources(&batch).await.unwrap();

        let probe = MetadataProbe::start();
        for _ in 0..64 {
            writer
                .write_batch_deferred_with_resources(&batch, 64)
                .await
                .unwrap();
        }
        assert_eq!(
            probe.peak_bytes(),
            0,
            "queued encodes copied field metadata"
        );
        drop(probe);

        assert_eq!(writer.finish().await.unwrap().num_rows, 65);
        assert_eq!(budget.used.load(Ordering::SeqCst), 0);
    }

    #[rstest]
    #[case::immediate(false)]
    #[case::deferred(true)]
    #[tokio::test]
    async fn repeated_string_views_are_refused_before_dispatch(#[case] deferred: bool) {
        let fs = FsFixture::default();
        let budget = Budget::with_limit(1024 * 1024, None);
        let mut views = StringViewBuilder::new();
        let first = views.append_block(vec![b'a'; 8192].into());
        let second = views.append_block(vec![b'b'; 8192].into());
        for row in 0..256 {
            views
                .try_append_view(if row % 2 == 0 { first } else { second }, 0, 8192)
                .unwrap();
        }
        let batch =
            RecordBatch::try_from_iter([("value", Arc::new(views.finish()) as ArrayRef)]).unwrap();
        let schema = Schema::try_from(&ArrowSchema::new(vec![Field::new(
            "value",
            DataType::Utf8,
            false,
        )]))
        .unwrap();
        let mut writer = FileWriter::with_encoding_resources(
            &fs.storage,
            &fs.tmp_path,
            schema,
            ConcreteFileVersion::V2_2,
            EncodingResources::new(budget.clone()),
        )
        .await
        .unwrap();
        let weak = Arc::downgrade(&budget);
        let used = budget.used.clone();
        let encode_jobs = budget.encode_jobs.clone();
        drop(budget);
        let result = if deferred {
            writer.write_batch_deferred_with_resources(&batch, 1).await
        } else {
            writer.write_batch_with_resources(&batch).await
        };
        let error = result.unwrap_err();
        assert!(matches!(error, Error::Execution { .. }));
        assert!(error.to_string().contains("encode file batch"));
        assert_eq!(encode_jobs.load(Ordering::SeqCst), 0);
        assert!(writer.finish().await.is_err());
        assert!(!fs.storage.exists(&fs.tmp_path).await.unwrap());
        assert_eq!(used.load(Ordering::SeqCst), 0);
        assert!(weak.upgrade().is_none());
    }

    #[rstest]
    #[case::stable(ConcreteFileVersion::V2_2)]
    #[case::next(ConcreteFileVersion::V2_3)]
    #[tokio::test]
    async fn nested_binary_views_round_trip(
        #[case] version: ConcreteFileVersion,
        #[values(false, true)] deferred: bool,
    ) {
        let fs = FsFixture::default();
        let budget = Budget::new(None);
        let value = vec![0xdb; 8192];
        let mut builder = BinaryViewBuilder::new();
        let block = builder.append_block(value.clone().into());
        builder.try_append_view(block, 0, 8192).unwrap();
        builder.append_null();
        builder.try_append_view(block, 0, 8192).unwrap();
        let make_batch = |values: ArrayRef| {
            let item = Arc::new(Field::new("item", values.data_type().clone(), true));
            let list = ListArray::new(
                item,
                OffsetBuffer::new(vec![0, 2, 2, 3].into()),
                values,
                Some(NullBuffer::from(vec![true, false, true])),
            );
            let outer = StructArray::from(vec![(
                Arc::new(Field::new("items", list.data_type().clone(), true)),
                Arc::new(list) as ArrayRef,
            )]);
            RecordBatch::try_from_iter([("outer", Arc::new(outer) as ArrayRef)]).unwrap()
        };
        let batch = make_batch(Arc::new(builder.finish()));
        let expected = make_batch(Arc::new(BinaryArray::from(vec![
            Some(value.as_slice()),
            None,
            Some(value.as_slice()),
        ])));
        let mut writer = create(
            &fs,
            &expected,
            version,
            EncodingResources::new(budget.clone()),
        )
        .await;
        if deferred {
            writer
                .write_batch_deferred_with_resources(&batch, 1)
                .await
                .unwrap();
        } else {
            writer.write_batch_with_resources(&batch).await.unwrap();
        }
        writer.finish().await.unwrap();
        let reader = open_lance_file(&fs, Arc::default(), FileReaderOptions::default()).await;
        let batches: Vec<_> = reader
            .read_stream(
                ReadBatchParams::RangeFull,
                4,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].columns(), expected.columns());
    }

    const LEAF_METADATA_BYTES: usize = 96 * 1024;

    thread_local! {
        static METADATA_ALLOCATIONS: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    }

    struct MetadataAllocator;

    #[global_allocator]
    static ALLOCATOR: MetadataAllocator = MetadataAllocator;

    // SAFETY: Allocation and deallocation use the same system allocator and
    // layout. The thread-local counter performs no allocations.
    unsafe impl GlobalAlloc for MetadataAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            // SAFETY: The caller supplies the requested allocation layout.
            let ptr = unsafe { System.alloc(layout) };
            if !ptr.is_null() && layout.size() == LEAF_METADATA_BYTES {
                let _ = METADATA_ALLOCATIONS.try_with(|counter| {
                    if let Some((live, peak)) = counter.get() {
                        counter.set(Some((live + 1, peak.max(live + 1))));
                    }
                });
            }
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            if layout.size() == LEAF_METADATA_BYTES {
                let _ = METADATA_ALLOCATIONS.try_with(|counter| {
                    if let Some((live, peak)) = counter.get() {
                        counter.set(Some((live.saturating_sub(1), peak)));
                    }
                });
            }
            // SAFETY: The caller supplies a live allocation and its original layout.
            unsafe { System.dealloc(ptr, layout) };
        }
    }

    struct MetadataProbe;

    impl MetadataProbe {
        fn start() -> Self {
            METADATA_ALLOCATIONS.set(Some((0, 0)));
            Self
        }

        fn peak_bytes(&self) -> usize {
            METADATA_ALLOCATIONS.get().unwrap().1 * LEAF_METADATA_BYTES
        }
    }

    impl Drop for MetadataProbe {
        fn drop(&mut self) {
            METADATA_ALLOCATIONS.set(None);
        }
    }

    #[rstest]
    #[case::stable_lists(ConcreteFileVersion::V2_2, true)]
    #[case::stable_structs(ConcreteFileVersion::V2_2, false)]
    #[case::next_lists(ConcreteFileVersion::V2_3, true)]
    #[case::next_structs(ConcreteFileVersion::V2_3, false)]
    #[tokio::test]
    async fn nested_schema_metadata_stays_within_admission(
        #[case] version: ConcreteFileVersion,
        #[case] is_list: bool,
    ) {
        let fs = FsFixture::default();
        let metadata = "x".repeat(LEAF_METADATA_BYTES);
        let mut field = Field::new("leaf", DataType::Int32, true)
            .with_metadata([("payload".to_string(), metadata.clone())].into());
        for _ in 0..32 {
            let data_type = if is_list {
                DataType::List(Arc::new(field))
            } else {
                DataType::Struct(vec![field].into())
            };
            field = Field::new("parent", data_type, true);
        }
        let schema = Schema::try_from(&ArrowSchema::new(vec![field])).unwrap();
        let low = Budget::with_limit(1024 * 1024, None);
        let result = FileWriter::with_encoding_resources(
            &fs.storage,
            &fs.tmp_path,
            schema.clone(),
            version,
            EncodingResources::new(low.clone()),
        )
        .await;
        assert!(matches!(result, Err(Error::Execution { .. })));
        assert!(
            result
                .err()
                .unwrap()
                .to_string()
                .contains("file schema and finalization")
        );
        assert_eq!(low.used.load(Ordering::SeqCst), 0);
        assert_eq!(low.stage_creations.load(Ordering::SeqCst), 0);
        let directory =
            lance_io::local::path_to_filesystem(&fs.tmp_path.parent().unwrap()).unwrap();
        assert_eq!(std::fs::read_dir(directory).unwrap().count(), 0);

        let high = Budget::with_limit(2 * 1024 * 1024, None);
        let probe = MetadataProbe::start();
        let mut writer = FileWriter::with_encoding_resources(
            &fs.storage,
            &fs.tmp_path,
            schema.clone(),
            version,
            EncodingResources::new(high.clone()),
        )
        .await
        .unwrap();
        let admitted = high.used.load(Ordering::SeqCst);
        assert!(probe.peak_bytes() >= LEAF_METADATA_BYTES);
        assert!(probe.peak_bytes() <= admitted);
        writer.finish().await.unwrap();
        assert!(probe.peak_bytes() <= admitted);
        drop(probe);

        let reader = open_lance_file(&fs, Arc::default(), FileReaderOptions::default()).await;
        let leaf = reader.schema().fields_pre_order().last().unwrap();
        assert_eq!(leaf.metadata["payload"], metadata);
        assert_eq!(high.used.load(Ordering::SeqCst), 0);
    }

    #[rstest]
    #[case::finish(true)]
    #[case::abort(false)]
    #[tokio::test]
    async fn idle_terminal_writer_releases_owner(#[case] finish: bool) {
        let fs = FsFixture::default();
        let budget = Budget::new(None);
        let weak = Arc::downgrade(&budget);
        let batch = record_batch!(("id", Int32, [1, 2, 3])).unwrap();
        let mut writer = create(
            &fs,
            &batch,
            ConcreteFileVersion::V2_2,
            EncodingResources::new(budget),
        )
        .await;
        if finish {
            writer.finish().await.unwrap();
        } else {
            writer.abort();
        }
        assert!(weak.upgrade().is_none());
        assert!(writer.finish().await.is_err());
    }

    #[tokio::test]
    async fn rooted_file_validation_preserves_existing_destination() {
        let directory = TempStdDir::default();
        let storage =
            Arc::new(rooted_local_store_for_test(&directory, "file$resource-test".into()).unwrap());
        let budget = Budget::new(None);
        let batch = record_batch!(("id", Int32, [1, 2, 3])).unwrap();
        let schema = Schema::try_from(batch.schema_ref().as_ref()).unwrap();
        let resources = EncodingResources::new(budget.clone());
        let invalid = Path::parse("index#1").unwrap();
        let result = FileWriter::with_encoding_resources(
            &storage,
            &invalid,
            schema.clone(),
            ConcreteFileVersion::V2_2,
            resources.clone(),
        )
        .await;
        assert!(result.err().unwrap().to_string().contains("index#1"));
        assert_eq!(budget.stage_creations.load(Ordering::SeqCst), 0);
        assert_eq!(std::fs::read_dir(directory.as_ref()).unwrap().count(), 0);

        let valid = Path::parse("nested#1/index.lance").unwrap();
        let mut writer = FileWriter::with_encoding_resources(
            &storage,
            &valid,
            schema.clone(),
            ConcreteFileVersion::V2_2,
            resources.clone(),
        )
        .await
        .unwrap();
        writer.write_batch_with_resources(&batch).await.unwrap();
        writer.finish().await.unwrap();
        let mut duplicate = FileWriter::with_encoding_resources(
            &storage,
            &valid,
            schema,
            ConcreteFileVersion::V2_2,
            resources,
        )
        .await
        .unwrap();
        assert!(
            duplicate
                .finish()
                .await
                .unwrap_err()
                .to_string()
                .contains("publish staged output")
        );

        let scheduler = ScanScheduler::new(storage, SchedulerConfig::default_for_testing());
        let file = scheduler
            .open_file(&valid, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let batches: Vec<_> = reader
            .read_stream(
                ReadBatchParams::RangeFull,
                4,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches, [batch]);
        assert_eq!(budget.used.load(Ordering::SeqCst), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn resource_writer_honors_local_fsync() {
        let directory = TempStdDir::default();
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                [("local_fsync".into(), "true".into())].into(),
            ))),
            ..Default::default()
        };
        let (storage, root) = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
            directory.to_str().unwrap(),
            &params,
        )
        .await
        .unwrap();
        assert_eq!(storage.native_initial_manifest_fsync(), Some(true));
        let path = root.join("nested").join("index.lance");
        let budget = Budget::new(None);
        let batch = record_batch!(("id", Int32, [1, 2, 3])).unwrap();
        let schema = Schema::try_from(batch.schema_ref().as_ref()).unwrap();
        let mut writer = FileWriter::with_encoding_resources(
            &storage,
            &path,
            schema,
            ConcreteFileVersion::V2_2,
            EncodingResources::new(budget),
        )
        .await
        .unwrap();
        writer.write_batch_with_resources(&batch).await.unwrap();
        let summary = writer.finish().await.unwrap();
        assert_eq!(storage.size(&path).await.unwrap(), summary.size_bytes);
    }

    #[rstest]
    #[case::stable_resident(ConcreteFileVersion::V2_2, false)]
    #[case::stable_spilled(ConcreteFileVersion::V2_2, true)]
    #[case::next_spilled(ConcreteFileVersion::V2_3, true)]
    #[tokio::test]
    async fn test_resource_encoding_roundtrip(
        #[case] version: ConcreteFileVersion,
        #[case] spill: bool,
    ) {
        let fs = FsFixture::default();
        let budget = Budget::new(None);
        let mut resources = EncodingResources::new(budget.clone());
        let metrics = if spill {
            let (scratch, metrics) = LocalSpillStore::with_cap(8192)
                .unwrap()
                .scope_with_resources(None, budget.clone())
                .unwrap();
            resources = resources.with_shared_page_metadata_spill(scratch).unwrap();
            Some(metrics)
        } else {
            None
        };
        let batch = nested_batch();
        let mut writer = create(&fs, &batch, version, resources).await;
        writer
            .write_batch_deferred_with_resources(&batch, 1)
            .await
            .unwrap();
        let held = budget.used.load(Ordering::SeqCst);
        writer.write_pending().await.unwrap();
        assert!(budget.used.load(Ordering::SeqCst) < held);
        writer.write_batch_with_resources(&batch).await.unwrap();
        let first = writer
            .add_global_buffer_with_resources(Bytes::from_static(b" first "))
            .await
            .unwrap();
        let second = writer
            .add_global_buffer_stream_with_resources(stream::iter([
                Ok(Bytes::from_static(b"second ")),
                Ok(Bytes::from_static(b"buffer")),
            ]))
            .await
            .unwrap();
        assert!(!fs.storage.exists(&fs.tmp_path).await.unwrap());
        let mut published = false;
        let result = writer
            .finish_with_publication(|| published = true)
            .await
            .unwrap();
        assert!(published);
        assert_eq!(result.summary().num_rows, 8);
        let reader = open_lance_file(
            &fs,
            Arc::new(DecoderPlugins::default()),
            FileReaderOptions::default(),
        )
        .await;
        assert_eq!(reader.read_global_buffer(first).await.unwrap(), " first ");
        assert_eq!(
            reader.read_global_buffer(second).await.unwrap(),
            "second buffer"
        );
        let batches: Vec<RecordBatch> = reader
            .read_stream(
                ReadBatchParams::RangeFull,
                4,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.len(), 2);
        for actual in batches {
            assert_eq!(actual.columns(), batch.columns());
        }
        if let Some(metrics) = metrics {
            let usage = metrics.snapshot();
            assert!(usage.bytes_written > 0);
            assert_eq!(usage.charged_bytes, 0);
        }
        assert_eq!(budget.used.load(Ordering::SeqCst), 0);
    }

    #[rstest]
    #[case::batch("encode file batch")]
    #[case::metadata("resident page metadata")]
    #[case::finalization("finalize resource-aware file")]
    #[tokio::test]
    async fn test_resource_encoding_failure_cannot_publish(#[case] stage: &'static str) {
        let fs = FsFixture::default();
        let budget = Budget::new(Some(stage));
        let batch = record_batch!(("id", Int32, [5, 6, 7])).unwrap();
        let mut writer = create(
            &fs,
            &batch,
            ConcreteFileVersion::V2_2,
            EncodingResources::new(budget.clone()),
        )
        .await;
        let error = match writer.write_batch_with_resources(&batch).await {
            Ok(()) => writer.finish().await.unwrap_err(),
            Err(error) => error,
        };
        assert!(error.to_string().contains(stage));
        assert!(
            writer
                .finish()
                .await
                .unwrap_err()
                .to_string()
                .contains("no longer usable")
        );
        assert!(!fs.storage.exists(&fs.tmp_path).await.unwrap());
        assert_eq!(budget.used.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn test_shared_page_metadata_quota_failure() {
        let fs = FsFixture::default();
        let budget = Budget::new(None);
        let (scratch, metrics) = LocalSpillStore::with_cap(1)
            .unwrap()
            .scope_with_resources(None, budget.clone())
            .unwrap();
        let resources = EncodingResources::new(budget.clone())
            .with_shared_page_metadata_spill(scratch)
            .unwrap();
        let batch = record_batch!(("id", Int32, [5, 6, 7])).unwrap();
        let mut writer = create(&fs, &batch, ConcreteFileVersion::V2_2, resources).await;
        assert!(writer.write_batch_with_resources(&batch).await.is_err());
        assert_eq!(metrics.snapshot().quota_failures, 1);
        assert!(writer.finish().await.is_err());
        assert!(!fs.storage.exists(&fs.tmp_path).await.unwrap());
        assert_eq!(metrics.snapshot().charged_bytes, 0);
        assert_eq!(budget.used.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_shared_page_metadata_rejects_independent_pool() {
        let budget = Budget::new(None);
        let (scratch, _) = LocalSpillStore::with_cap(8192)
            .unwrap()
            .scope_with_resources(None, Budget::new(None))
            .unwrap();
        assert!(matches!(
            EncodingResources::new(budget).with_shared_page_metadata_spill(scratch),
            Err(Error::InvalidInput { .. })
        ));
    }

    #[tokio::test]
    async fn test_resource_encoding_cancelled_stream_cannot_publish() {
        let fs = FsFixture::default();
        let budget = Budget::new(None);
        let batch = record_batch!(("id", Int32, [1, 2, 3])).unwrap();
        let mut writer = create(
            &fs,
            &batch,
            ConcreteFileVersion::V2_2,
            EncodingResources::new(budget.clone()),
        )
        .await;
        let owner = Arc::downgrade(&budget);
        let used = budget.used.clone();
        drop(budget);
        {
            let stream =
                stream::once(async { Ok(Bytes::from_static(b"partial")) }).chain(stream::pending());
            let operation = writer.add_global_buffer_stream_with_resources(stream);
            tokio::pin!(operation);
            assert!(futures::poll!(&mut operation).is_pending());
        }
        assert!(writer.finish().await.is_err());
        assert!(!fs.storage.exists(&fs.tmp_path).await.unwrap());
        assert_eq!(used.load(Ordering::SeqCst), 0);
        assert!(owner.upgrade().is_none());
    }

    #[test]
    fn test_resource_encoding_cancelled_finish_retains_native_write() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let fs = FsFixture::default();
            let budget = Budget::new(None);
            let batch = record_batch!(("id", Int32, [1, 2, 3])).unwrap();
            let mut writer = create(
                &fs,
                &batch,
                ConcreteFileVersion::V2_2,
                EncodingResources::new(budget.clone()),
            )
            .await;
            writer.write_batch_with_resources(&batch).await.unwrap();

            let (started, wait_for_start) = tokio::sync::oneshot::channel();
            let (release, wait_for_release) = tokio::sync::oneshot::channel();
            let occupy_io = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                wait_for_release.blocking_recv().unwrap();
            });
            wait_for_start.await.unwrap();
            let mut published = false;
            {
                let operation = writer.finish_with_publication(|| published = true);
                tokio::pin!(operation);
                assert!(futures::poll!(&mut operation).is_pending());
            }
            assert!(budget.used.load(Ordering::SeqCst) > 0);
            assert!(!published);
            assert!(writer.finish().await.is_err());
            release.send(()).unwrap();
            occupy_io.await.unwrap();
            tokio::time::timeout(std::time::Duration::from_secs(2), async {
                while budget.used.load(Ordering::SeqCst) != 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            assert!(!fs.storage.exists(&fs.tmp_path).await.unwrap());
        });
    }

    #[test]
    fn test_resource_local_writer_reuses_pending_flush() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let fs = FsFixture::default();
            let budget = Budget::new(None);
            let (mut writer, output) = fs
                .storage
                .create_staged_with_resources(&fs.tmp_path, budget.clone())
                .await
                .unwrap();
            let (started, wait_for_start) = tokio::sync::oneshot::channel();
            let (release, wait_for_release) = tokio::sync::oneshot::channel();
            let occupy_io = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                wait_for_release.blocking_recv().unwrap();
            });
            wait_for_start.await.unwrap();
            let data = vec![0x42; 512 * 1024];
            let written = writer.write(&data).await.unwrap();
            assert!(written > 0 && written < data.len());
            assert_eq!(writer.tell().await.unwrap(), written);
            {
                let flush = writer.flush();
                tokio::pin!(flush);
                assert!(futures::poll!(&mut flush).is_pending());
            }
            release.send(()).unwrap();
            occupy_io.await.unwrap();
            writer.flush().await.unwrap();
            writer.write_all(&data[written..]).await.unwrap();
            let result = lance_io::traits::Writer::shutdown(writer.as_mut())
                .await
                .unwrap();
            assert_eq!(result.size, data.len());
            drop(writer);
            output.publish().unwrap();
            assert_eq!(
                fs.storage
                    .read_object(&fs.tmp_path)
                    .await
                    .unwrap()
                    .bytes()
                    .await
                    .unwrap(),
                data
            );
            assert_eq!(budget.used.load(Ordering::SeqCst), 0);
        });
    }

    #[tokio::test]
    async fn test_resource_local_cleanup_retry_retains_reservation() {
        let fs = FsFixture::default();
        let budget = Budget::new(None);
        let (writer, output) = fs
            .storage
            .create_staged_with_resources(&fs.tmp_path, budget.clone())
            .await
            .unwrap();
        drop(writer);

        let directory =
            lance_io::local::path_to_filesystem(&fs.tmp_path.parent().unwrap()).unwrap();
        let staged = std::fs::read_dir(&directory)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        // Exercise failed unlink even when the tests run with permission to
        // override directory modes. Retain the staged file inside the blocker.
        let displaced = directory.join("displaced");
        std::fs::rename(&staged, &displaced).unwrap();
        std::fs::create_dir(&staged).unwrap();
        std::fs::rename(&displaced, staged.join("data")).unwrap();
        drop(output);

        assert!(budget.used.load(Ordering::SeqCst) > 0);
        std::fs::remove_dir_all(&staged).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while budget.used.load(Ordering::SeqCst) != 0 {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert!(!fs.storage.exists(&fs.tmp_path).await.unwrap());
    }

    #[tokio::test]
    async fn test_resource_encoding_refuses_unaccounted_mutation() {
        let fs = FsFixture::default();
        let budget = Budget::new(None);
        let batch = record_batch!(("id", Int32, [1, 2, 3])).unwrap();
        let mut schema = Schema::try_from(batch.schema_ref().as_ref()).unwrap();
        schema.fields[0]
            .metadata
            .insert("lance-encoding:compression".into(), "zstd".into());
        let result = FileWriter::with_encoding_resources(
            &fs.storage,
            &fs.tmp_path,
            schema,
            ConcreteFileVersion::V2_2,
            EncodingResources::new(budget.clone()),
        )
        .await;
        assert!(matches!(result, Err(Error::NotSupported { .. })));
        assert!(!fs.storage.exists(&fs.tmp_path).await.unwrap());
        assert_eq!(budget.used.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn test_resource_encoding_does_not_replace_destination() {
        let fs = FsFixture::default();
        let budget = Budget::new(None);
        let batch = record_batch!(("id", Int32, [1, 2, 3])).unwrap();
        let mut writer = create(
            &fs,
            &batch,
            ConcreteFileVersion::V2_2,
            EncodingResources::new(budget.clone()),
        )
        .await;
        fs.storage.put(&fs.tmp_path, b"existing").await.unwrap();
        writer.write_batch_with_resources(&batch).await.unwrap();
        let mut published = false;
        assert!(
            writer
                .finish_with_publication(|| published = true)
                .await
                .unwrap_err()
                .to_string()
                .contains("publish staged output")
        );
        assert!(!published);
        assert_eq!(
            fs.storage
                .read_object(&fs.tmp_path)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap(),
            "existing"
        );
        assert_eq!(budget.used.load(Ordering::SeqCst), 0);
    }
}
