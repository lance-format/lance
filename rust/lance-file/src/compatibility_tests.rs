// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::builder::StringDictionaryBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::{Int8Type, Int32Type, Int64Type};
use arrow_array::{
    Array, ArrayRef, Int32Array, LargeBinaryArray, ListArray, RecordBatch, StringArray, UInt32Array,
};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use bytes::Bytes;
use futures::TryStreamExt;
use lance_core::cache::LanceCache;
use lance_core::datatypes::{FieldId, Schema as LanceSchema};
use lance_encoding::decoder::{DecoderPlugins, EncodedBatchLayout, FilterExpression, decode_batch};
use lance_encoding::encoder::{EncodedBatch, EncodingOptions, encode_batch};
use lance_encoding::format::metadata::{compressive_encoding::Compression, page_layout::Layout};
use lance_io::ReadBatchParams;
use lance_io::traits::Writer;
use lance_io::utils::CachedFileSize;
use rstest::rstest;
use tokio::io::AsyncWriteExt;

use crate::reader::{EncodedBatchReaderExt, FileReader, FileReaderOptions};
use crate::testing::{FsFixture, open_lance_file};
use crate::version::ConcreteFileVersion;
use crate::versions;
use crate::versions::v1::reader::FileReader as V1Reader;
use crate::versions::v1::writer::{
    FileWriter as V1Writer, FileWriterOptions as V1WriterOptions, NotSelfDescribing,
};
use crate::writer::FileWriterOptions;

mod fsl;

fn compatibility_fixture_batch() -> RecordBatch {
    let row_count = 4097;
    let ids = Arc::new(Int32Array::from_iter_values(0..row_count)) as ArrayRef;
    let names = Arc::new(StringArray::from_iter((0..row_count).map(|index| {
        (index % 7 != 0).then(|| format!("value-{index:04}-deterministic-fixture"))
    }))) as ArrayRef;
    let items = Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(
        (0..row_count).map(|index| {
            (index % 11 != 0).then(|| {
                vec![
                    Some(index),
                    (index % 5 != 0).then_some(index * 2),
                    Some(index * 3),
                ]
            })
        }),
    )) as ArrayRef;
    let mut categories = StringDictionaryBuilder::<Int8Type>::new();
    for index in 0..row_count {
        if index % 13 == 0 {
            categories.append_null();
        } else {
            categories
                .append(match index % 3 {
                    0 => "red",
                    1 => "green",
                    _ => "blue",
                })
                .unwrap();
        }
    }
    let categories = Arc::new(categories.finish()) as ArrayRef;
    let blobs = Arc::new(LargeBinaryArray::from_iter_values(
        (0..row_count).map(|index| format!("blob-{index:04}-deterministic-payload").into_bytes()),
    )) as ArrayRef;

    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, true).with_metadata(HashMap::from([(
            "lance-encoding:compression".to_string(),
            "none".to_string(),
        )])),
        Field::new(
            "items",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
        Field::new(
            "category",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            true,
        )
        .with_metadata(HashMap::from([(
            "lance-encoding:dict-values-compression".to_string(),
            "none".to_string(),
        )])),
        Field::new("blob", DataType::LargeBinary, true).with_metadata(HashMap::from([(
            "lance-encoding:blob".to_string(),
            "true".to_string(),
        )])),
    ]));
    RecordBatch::try_new(schema, vec![ids, names, items, categories, blobs]).unwrap()
}

fn v1_reader_expected_batch(batch: &RecordBatch) -> RecordBatch {
    // The V1 reader historically materializes null lists as empty, null child integers as zero,
    // and null dictionary keys as the first dictionary value.
    let items = Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(
        (0..batch.num_rows() as i32).map(|index| {
            Some(if index % 11 == 0 {
                Vec::new()
            } else {
                vec![
                    Some(index),
                    Some(if index % 5 == 0 { 0 } else { index * 2 }),
                    Some(index * 3),
                ]
            })
        }),
    )) as ArrayRef;
    let mut categories = StringDictionaryBuilder::<Int8Type>::new();
    for index in 0..batch.num_rows() {
        categories
            .append(if index % 13 == 0 {
                "green"
            } else {
                match index % 3 {
                    0 => "red",
                    1 => "green",
                    _ => "blue",
                }
            })
            .unwrap();
    }
    let categories = Arc::new(categories.finish()) as ArrayRef;
    let mut columns = batch.columns().to_vec();
    columns[2] = items;
    columns[3] = categories;
    RecordBatch::try_new(batch.schema(), columns).unwrap()
}

fn stable_fixture(version: ConcreteFileVersion) -> &'static [u8] {
    match version {
        ConcreteFileVersion::V1 => include_bytes!("../test_data/exact_versions/v1.lance"),
        ConcreteFileVersion::V2_0 => {
            include_bytes!("../test_data/exact_versions/v2_0.lance")
        }
        ConcreteFileVersion::V2_1 => {
            include_bytes!("../test_data/exact_versions/v2_1.lance")
        }
        ConcreteFileVersion::V2_2 => {
            include_bytes!("../test_data/exact_versions/v2_2.lance")
        }
        ConcreteFileVersion::V2_3 => {
            unreachable!("v2.3 is unstable and has no compatibility fixture")
        }
    }
}

fn assert_blob_column_eq(actual: &dyn Array, expected: &dyn Array) {
    let actual = actual.as_binary::<i64>();
    let expected = expected.as_binary::<i64>();
    assert_eq!(actual.len(), expected.len());
    for index in 0..actual.len() {
        assert_eq!(
            actual.is_null(index),
            expected.is_null(index),
            "blob validity differs at row {index}"
        );
        if actual.is_valid(index) {
            assert_eq!(
                actual.value(index),
                expected.value(index),
                "blob payload differs at row {index}"
            );
        }
    }
}

fn assert_record_batch_eq(actual: &RecordBatch, expected: &RecordBatch) {
    assert_eq!(actual.schema_ref(), expected.schema_ref());
    assert_eq!(actual.num_rows(), expected.num_rows());
    assert_eq!(actual.num_columns(), expected.num_columns());

    for column_index in 0..actual.num_columns() {
        if expected.schema().field(column_index).name() == "blob" {
            assert_blob_column_eq(
                actual.column(column_index).as_ref(),
                expected.column(column_index).as_ref(),
            );
        } else if actual.column(column_index).to_data() != expected.column(column_index).to_data() {
            let row_index = (0..actual.num_rows())
                .find(|row_index| {
                    actual.column(column_index).slice(*row_index, 1).to_data()
                        != expected.column(column_index).slice(*row_index, 1).to_data()
                })
                .unwrap();
            panic!(
                "column {} ({}) differs at row {}: actual={:?}, expected={:?}",
                column_index,
                expected.schema().field(column_index).name(),
                row_index,
                actual.column(column_index).slice(row_index, 1),
                expected.column(column_index).slice(row_index, 1)
            );
        }
    }
}

fn footer_version(bytes: &[u8]) -> (u16, u16) {
    let version_start = bytes.len() - 8;
    (
        u16::from_le_bytes([bytes[version_start], bytes[version_start + 1]]),
        u16::from_le_bytes([bytes[version_start + 2], bytes[version_start + 3]]),
    )
}

fn assert_wire_bytes_equal(actual: &[u8], expected: &[u8]) {
    if let Some(offset) = actual
        .iter()
        .zip(expected)
        .position(|(actual, expected)| actual != expected)
    {
        panic!(
            "wire fixture first differs at byte {offset}: actual={}, expected={}",
            actual[offset], expected[offset]
        );
    }
    assert_eq!(
        actual.len(),
        expected.len(),
        "wire fixture length changed after a common {}-byte prefix",
        actual.len().min(expected.len())
    );
}

async fn write_current_fixture(
    version: ConcreteFileVersion,
    batch: &RecordBatch,
    schema: &LanceSchema,
) -> Vec<u8> {
    let fs = FsFixture::default();
    let object_writer = fs.object_store.create(&fs.tmp_path).await.unwrap();
    let options = FileWriterOptions {
        data_cache_bytes: Some(1),
        max_page_bytes: Some(1024),
        ..Default::default()
    };
    let summary = match version {
        ConcreteFileVersion::V1 => {
            unreachable!("legacy fixtures use the legacy writer")
        }
        ConcreteFileVersion::V2_0 => {
            let mut writer =
                versions::v2_0::create_writer(object_writer, schema.clone(), options).unwrap();
            for offset in (0..batch.num_rows()).step_by(1024) {
                let slice = batch.slice(offset, (batch.num_rows() - offset).min(1024));
                writer.write_batch(&slice).await.unwrap();
            }
            writer.finish().await.unwrap()
        }
        ConcreteFileVersion::V2_1 => {
            let mut writer =
                versions::v2_1::create_writer(object_writer, schema.clone(), options).unwrap();
            for offset in (0..batch.num_rows()).step_by(1024) {
                let slice = batch.slice(offset, (batch.num_rows() - offset).min(1024));
                writer.write_batch(&slice).await.unwrap();
            }
            writer.finish().await.unwrap()
        }
        ConcreteFileVersion::V2_2 => {
            let mut writer =
                versions::v2_2::create_writer(object_writer, schema.clone(), options).unwrap();
            for offset in (0..batch.num_rows()).step_by(1024) {
                let slice = batch.slice(offset, (batch.num_rows() - offset).min(1024));
                writer.write_batch(&slice).await.unwrap();
            }
            writer.finish().await.unwrap()
        }
        ConcreteFileVersion::V2_3 => {
            let mut writer =
                versions::v2_3::create_writer(object_writer, schema.clone(), options).unwrap();
            for offset in (0..batch.num_rows()).step_by(1024) {
                let slice = batch.slice(offset, (batch.num_rows() - offset).min(1024));
                writer.write_batch(&slice).await.unwrap();
            }
            writer.finish().await.unwrap()
        }
    };
    fs.object_store
        .open(&fs.tmp_path)
        .await
        .unwrap()
        .get_range_u64(0..summary.size_bytes)
        .await
        .unwrap()
        .to_vec()
}

async fn write_v2_0_embedded_fixtures(batch: &RecordBatch, schema: &LanceSchema) -> (Bytes, Bytes) {
    let options = EncodingOptions {
        cache_bytes_per_column: 1,
        max_page_bytes: 1024,
        keep_original_array: true,
        buffer_alignment: 64,
    };
    let encoding_strategy = crate::versions::v2_0::encoding_strategy();
    let encoded_batch = encode_batch(
        batch,
        Arc::new(schema.clone()),
        encoding_strategy.as_ref(),
        &options,
    )
    .await
    .unwrap();

    (
        versions::v2_0::encode_self_described_batch(&encoded_batch).unwrap(),
        versions::v2_0::encode_mini_batch(&encoded_batch).unwrap(),
    )
}

async fn open_current_fixture(fs: &FsFixture, fixture: &[u8]) -> lance_core::Result<FileReader> {
    let mut fixture_writer = fs.object_store.create(&fs.tmp_path).await?;
    fixture_writer.write_all(fixture).await?;
    Writer::shutdown(fixture_writer.as_mut()).await?;
    let scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::new(fixture.len() as u64))
        .await?;
    FileReader::try_open(
        scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
}

async fn assert_current_reader_roundtrip(
    fixture: &[u8],
    version: ConcreteFileVersion,
    expected: &RecordBatch,
) -> FileReader {
    let fs = FsFixture::default();
    let reader = open_current_fixture(&fs, fixture).await.unwrap();
    assert_eq!(reader.metadata().version(), version);
    assert!(
        reader
            .metadata()
            .column_metadatas
            .iter()
            .any(|metadata| metadata.pages.len() > 1)
    );
    let batches = reader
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
    assert_eq!(
        batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        expected.num_rows()
    );
    assert!(
        batches
            .iter()
            .all(|actual| actual.schema_ref() == expected.schema_ref())
    );
    let mut row_offset = 0;
    for actual in &batches {
        let expected = expected.slice(row_offset, actual.num_rows());
        assert_record_batch_eq(actual, &expected);
        row_offset += actual.num_rows();
    }
    assert_eq!(row_offset, expected.num_rows());
    reader
}

#[rstest]
#[case::v2_0(ConcreteFileVersion::V2_0)]
#[case::v2_1(ConcreteFileVersion::V2_1)]
#[case::v2_2(ConcreteFileVersion::V2_2)]
#[tokio::test]
async fn stable_current_writer_and_reader_are_wire_compatible(
    #[case] version: ConcreteFileVersion,
) {
    let batch = compatibility_fixture_batch();
    let mut schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
    schema.set_dictionary(&batch).unwrap();

    let actual = write_current_fixture(version, &batch, &schema).await;
    let expected = stable_fixture(version);
    assert_wire_bytes_equal(&actual, expected);
    assert_eq!(
        footer_version(expected),
        version.to_standard_footer_numbers()
    );
    assert_current_reader_roundtrip(expected, version, &batch).await;
}

#[rstest]
#[case::v2_0(ConcreteFileVersion::V2_0)]
#[case::v2_1(ConcreteFileVersion::V2_1)]
#[case::v2_2(ConcreteFileVersion::V2_2)]
#[tokio::test]
async fn stable_fixtures_preserve_byte_budget_reads(#[case] version: ConcreteFileVersion) {
    let fs = FsFixture::default();
    fs.object_store
        .put(&fs.tmp_path, stable_fixture(version))
        .await
        .unwrap();
    let expected = compatibility_fixture_batch();
    let ranges = [0..1, 1023..1025, 4095..4097];
    let range_batches = ranges
        .iter()
        .map(|range| expected.slice(range.start, range.len()))
        .collect::<Vec<_>>();
    let selected_ranges =
        arrow_select::concat::concat_batches(&expected.schema(), &range_batches).unwrap();
    let indices = UInt32Array::from(vec![0, 1, 1023, 1024, 2048, 4096]);
    let taken = RecordBatch::try_new(
        expected.schema(),
        expected
            .columns()
            .iter()
            .map(|array| arrow_select::take::take(array, &indices, None).unwrap())
            .collect(),
    )
    .unwrap();
    for target in [None, Some(4096)] {
        let reader = open_lance_file(
            &fs,
            Arc::<DecoderPlugins>::default(),
            FileReaderOptions {
                batch_size_bytes: target,
                ..Default::default()
            },
        )
        .await;
        assert_eq!(reader.metadata().version(), version);
        for (selection, expected) in [
            (ReadBatchParams::RangeFull, expected.clone()),
            (ReadBatchParams::Range(1020..1030), expected.slice(1020, 10)),
            (
                ReadBatchParams::Ranges(
                    ranges
                        .clone()
                        .map(|range| range.start as u64..range.end as u64)
                        .into(),
                ),
                selected_ranges.clone(),
            ),
            (ReadBatchParams::Indices(indices.clone()), taken.clone()),
            (ReadBatchParams::Range(4097..4097), expected.slice(4097, 0)),
        ] {
            let batches = reader
                .read_stream(selection, 257, 4, FilterExpression::no_filter())
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let mut offset = 0;
            for batch in &batches {
                assert!((1..=257).contains(&batch.num_rows()));
                assert_record_batch_eq(batch, &expected.slice(offset, batch.num_rows()));
                offset += batch.num_rows();
            }
            assert_eq!(offset, expected.num_rows());
        }

        // A narrow projection must use its own width, even after mixed-type reads
        // have initialized the reader's scheduler and projection cache.
        let projection =
            versions::reader_projection_from_column_names(version, reader.schema(), &["id"])
                .unwrap();
        let batches = reader
            .read_stream_projected(
                ReadBatchParams::RangeFull,
                2048,
                4,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let actual = arrow_select::concat::concat_batches(&batches[0].schema(), &batches).unwrap();
        assert_record_batch_eq(&actual, &expected.project(&[0]).unwrap());
        assert!(batches.iter().all(|batch| batch.num_rows() <= 2048));
        if target.is_some() {
            // Bound logical Int32 bytes rather than shared buffer capacity.
            assert!(batches.iter().all(|batch| batch.num_rows() * 4 <= 4096));
        } else {
            assert_eq!(batches[0].num_rows(), 2048);
        }
    }
}

#[tokio::test]
async fn v2_0_embedded_writer_and_reader_are_wire_compatible() {
    let batch = compatibility_fixture_batch()
        .project(&[0, 1])
        .unwrap()
        .slice(0, 257);
    let mut schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
    schema.set_dictionary(&batch).unwrap();

    let (actual_self_described, actual_mini) = write_v2_0_embedded_fixtures(&batch, &schema).await;
    let expected_self_described =
        include_bytes!("../test_data/exact_versions/v2_0_self_described.lance");
    let expected_mini = include_bytes!("../test_data/exact_versions/v2_0_mini.lance");
    assert_wire_bytes_equal(&actual_self_described, expected_self_described);
    assert_wire_bytes_equal(&actual_mini, expected_mini);

    let expected_footer = ConcreteFileVersion::V2_0.to_embedded_footer_numbers();
    assert_eq!(footer_version(expected_self_described), expected_footer);
    assert_eq!(footer_version(expected_mini), expected_footer);

    let self_described =
        EncodedBatch::try_from_self_described_lance(Bytes::from_static(expected_self_described))
            .unwrap();
    let decoded = decode_batch(
        &self_described,
        &FilterExpression::no_filter(),
        Arc::<DecoderPlugins>::default(),
        false,
        EncodedBatchLayout::Array,
        None,
    )
    .await
    .unwrap();
    assert_record_batch_eq(&decoded, &batch);

    let mini =
        EncodedBatch::try_from_mini_lance(Bytes::from_static(expected_mini), &schema).unwrap();
    let decoded = decode_batch(
        &mini,
        &FilterExpression::no_filter(),
        Arc::<DecoderPlugins>::default(),
        false,
        EncodedBatchLayout::Array,
        None,
    )
    .await
    .unwrap();
    assert_record_batch_eq(&decoded, &batch);
}

#[tokio::test]
async fn v2_3_output_is_deterministic_within_the_current_revision() {
    // Blob v1 remains covered by the stable fixtures; 2.3 uses Blob v2 descriptors.
    let batch = compatibility_fixture_batch()
        .project(&[0, 1, 2, 3])
        .unwrap();
    let mut schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
    schema.set_dictionary(&batch).unwrap();

    let first = write_current_fixture(ConcreteFileVersion::V2_3, &batch, &schema).await;
    let second = write_current_fixture(ConcreteFileVersion::V2_3, &batch, &schema).await;
    assert_eq!(first, second);
    assert_eq!(
        footer_version(&first),
        ConcreteFileVersion::V2_3.to_standard_footer_numbers()
    );
    assert_current_reader_roundtrip(&first, ConcreteFileVersion::V2_3, &batch).await;
}

#[tokio::test]
async fn v1_writer_and_reader_are_wire_compatible() {
    let expected = stable_fixture(ConcreteFileVersion::V1);
    let batch = compatibility_fixture_batch();
    let mut schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
    schema.set_dictionary(&batch).unwrap();
    let fs = FsFixture::default();
    let mut writer = V1Writer::<NotSelfDescribing>::try_new(
        fs.object_store.as_ref(),
        &fs.tmp_path,
        schema.clone(),
        &V1WriterOptions {
            collect_stats_for_fields: Some(Vec::new()),
        },
    )
    .await
    .unwrap();
    for offset in (0..batch.num_rows()).step_by(1024) {
        let slice = batch.slice(offset, (batch.num_rows() - offset).min(1024));
        writer.write(std::slice::from_ref(&slice)).await.unwrap();
    }
    let summary = writer.finish().await.unwrap();
    let actual = fs
        .object_store
        .open(&fs.tmp_path)
        .await
        .unwrap()
        .get_range_u64(0..summary.size_bytes)
        .await
        .unwrap();
    assert_wire_bytes_equal(actual.as_ref(), expected);
    assert_eq!(
        footer_version(expected),
        ConcreteFileVersion::V1.to_standard_footer_numbers()
    );

    let fixture_fs = FsFixture::default();
    let mut fixture_writer = fixture_fs
        .object_store
        .create(&fixture_fs.tmp_path)
        .await
        .unwrap();
    fixture_writer.write_all(expected).await.unwrap();
    Writer::shutdown(fixture_writer.as_mut()).await.unwrap();
    let reader = V1Reader::try_new(
        fixture_fs.object_store.as_ref(),
        &fixture_fs.tmp_path,
        schema.clone(),
    )
    .await
    .unwrap();
    let actual_batch = reader
        .read_range(0..batch.num_rows(), &schema)
        .await
        .unwrap();
    assert_eq!(reader.num_batches(), 5);
    assert_record_batch_eq(&actual_batch, &v1_reader_expected_batch(&batch));
}

#[tokio::test]
async fn v1_released_page_stats_select_data_field_ids() {
    // This 0.10.5 file stores y and z under IDs 1 and 2 in physical slots 0 and 1.
    // Its statistics use a separate ID space: z's struct is 4, with leaves 5..=7.
    let fixture = include_bytes!(
        "../../../test_data/v0.10.5/corrupt_schema/data/c888f970-b7b3-4efb-9293-d7c6dc4996d2.lance"
    );
    let fs = FsFixture::default();
    let mut writer = fs.object_store.create(&fs.tmp_path).await.unwrap();
    writer.write_all(fixture).await.unwrap();
    Writer::shutdown(writer.as_mut()).await.unwrap();

    let mut schema = LanceSchema::try_from(&ArrowSchema::new(vec![
        Field::new("y", DataType::Int64, true),
        Field::new("z", DataType::Int64, true),
    ]))
    .unwrap();
    schema.fields[0].id = FieldId::from(1);
    schema.fields[1].id = FieldId::from(2);
    let reader = V1Reader::try_new_with_fragment_id(
        fs.object_store.as_ref(),
        &fs.tmp_path,
        schema,
        0,
        FieldId::from(1),
        FieldId::from(2),
        None,
    )
    .await
    .unwrap();

    let selected = [FieldId::from(2)];
    let projection = reader.page_stats_schema(&selected).unwrap();
    assert_eq!(projection.field_ids(), [4, 5, 6, 7].map(FieldId::from));
    let stats = reader.read_page_stats(&selected).await.unwrap().unwrap();
    assert_eq!(stats.num_columns(), 1);
    assert_eq!(stats.num_rows(), 1);
    let stats = stats.column_by_name("2").unwrap().as_struct();
    assert_eq!(stats.num_columns(), 3);
    assert_eq!(stats.null_count(), 0);
    for (name, expected) in [("null_count", 0), ("min_value", 0), ("max_value", 3)] {
        let values = stats
            .column_by_name(name)
            .unwrap()
            .as_primitive::<Int64Type>();
        assert_eq!(values.null_count(), 0);
        assert_eq!(values.values().as_ref(), &[expected]);
    }
    assert!(
        reader
            .read_page_stats(&[FieldId::from(99)])
            .await
            .unwrap()
            .is_none()
    );
}

#[rstest]
#[case::v2_1(ConcreteFileVersion::V2_1)]
#[case::v2_2(ConcreteFileVersion::V2_2)]
#[case::v2_3(ConcreteFileVersion::V2_3)]
#[tokio::test]
async fn generic_offsets_are_gated_by_file_version(
    #[case] version: ConcreteFileVersion,
    #[values(
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Binary,
        DataType::LargeBinary
    )]
    data_type: DataType,
    #[values(false, true)] variable_lengths: bool,
) {
    let values = StringArray::from_iter_values((0..4097).map(|index| {
        let length = if variable_lengths {
            [4, 10, 5, 8][index % 4]
        } else {
            16
        };
        format!("{index:04x}{}", "x".repeat(length - 4))
    }));
    let values = arrow_cast::cast(&values, &data_type).unwrap();
    let field = Field::new("value", data_type, false).with_metadata(HashMap::from([
        (
            "lance-encoding:structural-encoding".into(),
            "miniblock".into(),
        ),
        ("lance-encoding:compression".into(), "none".into()),
        ("lance-encoding:dict-divisor".into(), "100000".into()),
    ]));
    let batch =
        RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![values]).unwrap();
    let schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
    let bytes = write_current_fixture(version, &batch, &schema).await;
    let reader = assert_current_reader_roundtrip(&bytes, version, &batch).await;
    let pages = &reader.metadata().column_infos[0].page_infos;
    let mut generic_pages = 0;
    for page in pages.iter() {
        // Stable 2.2 and unstable 2.3 may encode the final single row as a constant page.
        if page.num_rows == 1 {
            continue;
        }
        let normalized = match &page.encoding {
            lance_encoding::decoder::PageEncoding::Structural(l) => l.as_ref().clone(),
            lance_encoding::decoder::PageEncoding::Planar(l) => l.dense_execution_layout().unwrap(),
            _ => panic!("expected structural page"),
        };
        let Some(Layout::MiniBlockLayout(layout)) = &normalized.layout else {
            panic!("expected mini-block layout");
        };
        let Some(Compression::Variable(variable)) = layout
            .value_compression
            .as_ref()
            .unwrap()
            .compression
            .as_ref()
        else {
            panic!("expected variable-width encoding");
        };
        let offsets = variable
            .offsets
            .as_ref()
            .unwrap()
            .compression
            .as_ref()
            .unwrap();
        if version == ConcreteFileVersion::V2_3 && page.num_rows > 1 {
            if variable_lengths {
                assert!(
                    matches!(offsets, Compression::MonotonicDelta(_)),
                    "{offsets:?}"
                );
            } else {
                assert!(matches!(offsets, Compression::Range(_)), "{offsets:?}");
            }
            generic_pages += 1;
        } else {
            assert!(matches!(offsets, Compression::Flat(_)), "{offsets:?}");
        }
    }
    if version == ConcreteFileVersion::V2_3 {
        assert!(generic_pages > 1);
        // The same persisted metadata must be rejected by the stable grammar, even
        // though both versions use u32 chunk framing.
        let error = versions::v2_2::decode_column_metadata(&reader.metadata().column_metadatas)
            .unwrap_err();
        assert!(matches!(&error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("lance.encodings21.PageLayout"));
    }
    let indices = UInt32Array::from(vec![0, 1023, 1024, 2048, 4096]);
    for (selection, expected) in [
        (ReadBatchParams::Range(1020..1030), batch.slice(1020, 10)),
        (
            ReadBatchParams::Indices(indices.clone()),
            arrow_select::take::take_record_batch(&batch, &indices).unwrap(),
        ),
    ] {
        let actual = reader
            .read_stream(selection, 1024, 1, FilterExpression::no_filter())
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let actual = arrow_select::concat::concat_batches(&batch.schema(), &actual).unwrap();
        assert_record_batch_eq(&actual, &expected);
    }
}

#[tokio::test]
async fn planar_planes_roundtrip_across_pages_and_reject_stable_envelopes() {
    use lance_encoding::{decoder::PageEncoding, format::pb23};
    let rows = 2048;
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from_iter_values(0..rows)),
        Arc::new(Int32Array::from_iter(
            (0..rows).map(|i| (i % 7 == 0).then_some(i)),
        )),
        Arc::new(StringArray::from_iter((0..rows).map(|i| {
            (i % 17 == 0).then(|| format!("{i}{}", "x".repeat(1024)))
        }))),
        Arc::new(Int32Array::from_iter(
            (0..rows).map(|i| (i % 11 == 0).then_some(42)),
        )),
        Arc::new(Int32Array::from(vec![None; rows as usize])),
    ];
    let fields = arrays
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let field = Field::new(format!("c{i}"), a.data_type().clone(), true);
            if i == 1 {
                field.with_metadata(HashMap::from([(
                    "lance-encoding:structural-encoding".to_owned(),
                    "sparse".to_owned(),
                )]))
            } else {
                field
            }
        })
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), arrays).unwrap();
    let schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
    let bytes = write_current_fixture(ConcreteFileVersion::V2_3, &batch, &schema).await;
    let reader = assert_current_reader_roundtrip(&bytes, ConcreteFileVersion::V2_3, &batch).await;
    for (i, column) in reader.metadata().column_infos.iter().enumerate() {
        for page in column.page_infos.iter() {
            let PageEncoding::Planar(layout) = &page.encoding else {
                panic!("expected planar page")
            };
            assert_eq!(layout.sparse().is_some(), i != 0);
            assert!(matches!(
                (i, layout.values.as_ref().unwrap().codec.as_ref().unwrap()),
                (0 | 1, pb23::value_plane::Codec::Chunked(_))
                    | (2, pb23::value_plane::Codec::Zipped(_))
                    | (3, pb23::value_plane::Codec::Constant(_))
                    | (4, pb23::value_plane::Codec::None(_))
            ));
        }
    }
    let indices = UInt32Array::from(vec![0, 1, 1023, 1024, 2047]);
    let expected = arrow_select::take::take_record_batch(&batch, &indices).unwrap();
    let batches = reader
        .read_stream(
            ReadBatchParams::Indices(indices),
            2,
            2,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let actual = arrow_select::concat::concat_batches(&batch.schema(), &batches).unwrap();
    assert_record_batch_eq(&actual, &expected);
    for decode in [
        versions::v2_1::decode_column_metadata,
        versions::v2_2::decode_column_metadata,
    ] {
        let error = decode(&reader.metadata().column_metadatas).unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("lance.encodings21.PageLayout"));
    }
}

#[tokio::test]
async fn planar_writer_rejects_blob_v1() {
    let batch = compatibility_fixture_batch();
    let schema = LanceSchema::try_from(batch.schema().as_ref()).unwrap();
    let fs = FsFixture::default();
    let object_writer = fs.object_store.create(&fs.tmp_path).await.unwrap();
    let result = versions::v2_3::create_writer(object_writer, schema, FileWriterOptions::default());
    let error = result.err().expect("Blob v1 must be rejected");
    assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
    assert!(error.to_string().contains("Blob v1"));
}
