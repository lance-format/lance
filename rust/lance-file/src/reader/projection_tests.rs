// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Column projection, lazy metadata loading and reusable projection plans.

use super::tests::{collect_read_tasks, create_some_file, verify_expected};
use crate::reader::{FileReader, FileReaderOptions, ProjectedFileReader, ReaderProjection};
use crate::testing::{FsFixture, WrittenFile, test_cache, write_lance_file};
use crate::version::ConcreteFileVersion;
use crate::versions;
use crate::writer::FileWriterOptions;
use arrow_array::{
    Array, ArrayRef, Int32Array, LargeBinaryArray, RecordBatch, RecordBatchIterator, StringArray,
    StructArray, UInt8Array, UInt32Array, UInt64Array,
    cast::AsArray,
    types::{Int32Type, UInt8Type, UInt32Type, UInt64Type},
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema};
use arrow_select::concat::concat_batches;
use futures::{StreamExt, prelude::stream::TryStreamExt};
use lance_arrow::{BLOB_META_KEY, RecordBatchExt};
use lance_core::{
    ArrowResult,
    datatypes::{FieldId, Schema},
};
use lance_datagen::{ArrayGeneratorExt, BatchCount, RowCount, array, gen_batch};
use lance_encoding::decoder::{DecoderConfig, DecoderPlugins, FilterExpression};
use lance_io::{ReadBatchParams, utils::CachedFileSize};
use log::debug;
use rstest::rstest;
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

async fn create_wide_direct_file(fs: &FsFixture, num_columns: usize) -> WrittenFile {
    let mut reader = gen_batch();
    for column_idx in 0..num_columns {
        reader = reader.col(format!("c{column_idx}"), array::step::<Int32Type>());
    }
    let reader = reader.into_reader_rows(RowCount::from(1000), BatchCount::from(100));

    write_lance_file(
        reader,
        fs,
        ConcreteFileVersion::V2_1,
        FileWriterOptions::default(),
    )
    .await
}

async fn create_wide_fixed_size_list_file(fs: &FsFixture, num_columns: usize) -> WrittenFile {
    let data_type =
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4);
    let mut reader = gen_batch();
    for column_idx in 0..num_columns {
        reader = reader.col(
            format!("c{column_idx}"),
            array::rand_type(&data_type).with_random_nulls(0.1),
        );
    }
    let reader = reader.into_reader_rows(RowCount::from(64), BatchCount::from(4));

    write_lance_file(
        reader,
        fs,
        ConcreteFileVersion::V2_1,
        FileWriterOptions::default(),
    )
    .await
}

async fn create_wide_structural_file(fs: &FsFixture, num_groups: usize) -> WrittenFile {
    let struct_type = DataType::Struct(Fields::from(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("y", DataType::Int32, true),
    ]));
    let list_type = DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
    let mut reader = gen_batch();
    for group_idx in 0..num_groups {
        reader = reader
            .col(
                format!("s{group_idx}"),
                array::rand_type(&struct_type).with_random_nulls(0.5),
            )
            .col(
                format!("l{group_idx}"),
                array::rand_type(&list_type).with_random_nulls(0.5),
            );
    }
    let reader = reader.into_reader_rows(RowCount::from(64), BatchCount::from(4));

    write_lance_file(
        reader,
        fs,
        ConcreteFileVersion::V2_1,
        FileWriterOptions::default(),
    )
    .await
}

#[rstest]
#[test_log::test(tokio::test)]
async fn test_projection(
    #[values(
        ConcreteFileVersion::V2_0,
        ConcreteFileVersion::V2_1,
        ConcreteFileVersion::V2_2
    )]
    version: ConcreteFileVersion,
) {
    let fs = FsFixture::default();

    let written_file = create_some_file(&fs, version).await;
    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();

    let field_id_mapping = written_file
        .field_id_mapping
        .iter()
        .copied()
        .collect::<BTreeMap<_, _>>();

    let empty_projection = ReaderProjection {
        column_indices: Vec::default(),
        schema: Arc::new(Schema::default()),
    };

    for columns in [
        vec!["score"],
        vec!["location"],
        vec!["categories"],
        vec!["score.x"],
        vec!["score", "categories"],
        vec!["score", "location"],
        vec!["location", "categories"],
        vec!["score.y", "location", "categories"],
    ] {
        debug!("Testing round trip with projection {:?}", columns);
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

        let projected_schema = written_file.schema.project(&columns).unwrap();
        let projection = versions::reader_projection_from_field_ids(
            file_reader.metadata().version(),
            &projected_schema,
            &field_id_mapping,
        )
        .unwrap();
        // Both ways of building a projection must agree, so reading the file
        // once per open mode covers both.
        assert_eq!(
            projection,
            versions::reader_projection_from_column_names(
                file_reader.metadata().version(),
                &written_file.schema,
                &columns,
            )
            .unwrap()
        );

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

        let projection_arrow = ArrowSchema::from(projection.schema.as_ref());
        verify_expected(
            &written_file.data,
            batch_stream,
            1024,
            Some(Box::new(move |batch: &RecordBatch| {
                batch.project_by_schema(&projection_arrow).unwrap()
            })),
        )
        .await;

        // We can also specify the projection as a base projection when we open the file
        let file_reader = FileReader::try_open(
            file_scheduler.clone(),
            Some(projection.clone()),
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let batch_stream = file_reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                1024,
                16,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();

        let projection_arrow = ArrowSchema::from(projection.schema.as_ref());
        verify_expected(
            &written_file.data,
            batch_stream,
            1024,
            Some(Box::new(move |batch: &RecordBatch| {
                batch.project_by_schema(&projection_arrow).unwrap()
            })),
        )
        .await;

        assert!(
            file_reader
                .read_stream_projected(
                    lance_io::ReadBatchParams::RangeFull,
                    1024,
                    16,
                    empty_projection.clone(),
                    FilterExpression::no_filter(),
                )
                .await
                .is_err()
        );
    }

    assert!(
        FileReader::try_open(
            file_scheduler.clone(),
            Some(empty_projection),
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .is_err()
    );

    let arrow_schema = ArrowSchema::new(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("y", DataType::Int32, true),
    ]);
    let schema = Schema::try_from(&arrow_schema).unwrap();

    let projection_with_dupes = ReaderProjection {
        column_indices: vec![0, 0],
        schema: Arc::new(schema),
    };

    assert!(
        FileReader::try_open(
            file_scheduler.clone(),
            Some(projection_with_dupes),
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .is_err()
    );
}

#[tokio::test]
async fn test_lazy_reader_direct_projection_matches_eager_reader() {
    let fs = FsFixture::default();
    let written_file = create_wide_direct_file(&fs, 16).await;

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let projection = versions::reader_projection_from_column_names(
        ConcreteFileVersion::V2_1,
        &written_file.schema,
        &["c10"],
    )
    .unwrap();

    let eager_reader = FileReader::try_open(
        file_scheduler.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let expected = eager_reader
        .read_stream_projected(
            lance_io::ReadBatchParams::RangeFull,
            127,
            16,
            projection.clone(),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let cache = test_cache();
    let lazy_reader = ProjectedFileReader::try_open(
        file_scheduler,
        Some(projection.clone()),
        Arc::<DecoderPlugins>::default(),
        &cache,
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let tasks = lazy_reader
        .read_tasks(
            lance_io::ReadBatchParams::RangeFull,
            127,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let actual = collect_read_tasks(tasks, 16).await;

    assert_eq!(expected, actual);
}

#[tokio::test]
async fn test_lazy_reader_loads_only_requested_column_metadata() {
    let fs = FsFixture::default();
    let written_file = create_wide_direct_file(&fs, 512).await;
    let cache = test_cache();

    let projection = versions::reader_projection_from_column_names(
        ConcreteFileVersion::V2_1,
        &written_file.schema,
        &["c0"],
    )
    .unwrap();
    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let lazy_reader = ProjectedFileReader::try_open(
        file_scheduler,
        Some(projection.clone()),
        Arc::<DecoderPlugins>::default(),
        &cache,
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        cache.size_bytes().await,
        0,
        "opening a lazy reader should not populate the column cache"
    );
    let selected_column = projection.column_indices[0] as usize;
    let requested_metadata_bytes = lazy_reader
        .metadata_index()
        .unwrap()
        .column_metadata_offsets[selected_column]
        .1;
    let total_metadata_bytes = lazy_reader
        .metadata_index()
        .unwrap()
        .column_metadata_offsets
        .iter()
        .map(|(_, length)| *length)
        .sum::<u64>();
    assert!(
        total_metadata_bytes > 8 * fs.storage.block_size() as u64,
        "test file metadata is too small to prove lazy loading: {total_metadata_bytes} bytes"
    );

    fs.storage.io_stats_incremental();
    let tasks = lazy_reader
        .read_tasks(
            lance_io::ReadBatchParams::Range(0..0),
            1024,
            Some(projection.clone()),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let batches = collect_read_tasks(tasks, 1).await;
    assert!(batches.is_empty());

    let stats = fs.storage.io_stats_incremental();
    assert!(
        stats.read_bytes < total_metadata_bytes / 2,
        "lazy read fetched too much metadata: read {} bytes, requested column metadata is {} bytes, total column metadata is {} bytes",
        stats.read_bytes,
        requested_metadata_bytes,
        total_metadata_bytes
    );

    // The empty range isolates column metadata from page data. Use the encoded
    // metadata for all 512 columns as a loose bound independent of allocator layout.
    let cached = cache.stats().await;
    assert_eq!(cached.num_entries, 1);
    assert!(
        cached.size_bytes > 0 && (cached.size_bytes as u64) < total_metadata_bytes,
        "one projected column cached {} bytes, entire metadata region is {total_metadata_bytes} bytes",
        cached.size_bytes
    );

    fs.storage.io_stats_incremental();
    let tasks = lazy_reader
        .read_tasks(
            lance_io::ReadBatchParams::Range(0..0),
            1024,
            Some(projection),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let batches = collect_read_tasks(tasks, 1).await;
    assert!(batches.is_empty());

    let stats = fs.storage.io_stats_incremental();
    assert_eq!(
        stats.read_iops, 0,
        "cached column metadata should avoid repeat metadata I/O"
    );
    assert_eq!(
        stats.read_bytes, 0,
        "cached column metadata should avoid repeat metadata reads"
    );
    assert_eq!(
        cache.size_bytes().await,
        cached.size_bytes,
        "repeating the same projection should not grow the cache"
    );
}

#[tokio::test]
async fn test_lazy_reader_serves_column_metadata_from_tail() {
    let fs = FsFixture::default();
    // Few columns: the whole column metadata region lands inside the tail
    // read performed at open, so decoding a column needs no request.
    let written_file = create_wide_direct_file(&fs, 2).await;

    let projection = versions::reader_projection_from_column_names(
        ConcreteFileVersion::V2_1,
        &written_file.schema,
        &["c1"],
    )
    .unwrap();
    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let lazy_reader = ProjectedFileReader::try_open(
        file_scheduler,
        Some(projection.clone()),
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    fs.storage.io_stats_incremental();
    let tasks = lazy_reader
        .read_tasks(
            lance_io::ReadBatchParams::Range(0..0),
            1024,
            Some(projection),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let batches = collect_read_tasks(tasks, 1).await;
    assert!(batches.is_empty());

    let stats = fs.storage.io_stats_incremental();
    assert_eq!(
        stats.read_iops, 0,
        "column metadata already captured by the tail read must not be fetched again"
    );
}

#[tokio::test]
async fn test_lazy_reader_fetches_only_columns_outside_the_tail() {
    let fs = FsFixture::default();
    // Many columns: the column metadata region outgrows the tail read, so the
    // retained window starts inside it. Columns before the window need a
    // request, columns inside it do not.
    let written_file = create_wide_direct_file(&fs, 128).await;

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let metadata_index = FileReader::read_metadata_index(&file_scheduler)
        .await
        .unwrap();
    let (window_start, window) = metadata_index
        .retained_column_metadata
        .as_ref()
        .expect("the tail must reach into the column metadata region");
    let offsets = &metadata_index.column_metadata_offsets;
    let (first_position, first_length) = offsets[0];
    let (last_position, last_length) = offsets[offsets.len() - 1];
    assert!(
        first_position + first_length <= *window_start,
        "c0 must lie before the retained window to be fetched"
    );
    assert!(
        last_position >= *window_start
            && last_position + last_length <= window_start + window.len() as u64,
        "the last column must lie inside the retained window"
    );

    let projection = versions::reader_projection_from_column_names(
        ConcreteFileVersion::V2_1,
        &written_file.schema,
        &["c0", "c127"],
    )
    .unwrap();
    let eager_reader = FileReader::try_open(
        file_scheduler.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let expected = eager_reader
        .read_stream_projected(
            lance_io::ReadBatchParams::RangeFull,
            127,
            16,
            projection.clone(),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let lazy_reader = ProjectedFileReader::try_open(
        file_scheduler,
        Some(projection.clone()),
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    fs.storage.io_stats_incremental();
    let tasks = lazy_reader
        .read_tasks(
            lance_io::ReadBatchParams::Range(0..0),
            127,
            Some(projection),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    assert!(collect_read_tasks(tasks, 1).await.is_empty());
    let stats = fs.storage.io_stats_incremental();
    assert_eq!(
        stats.read_iops, 1,
        "only the column outside the tail window needs a request"
    );
    assert_eq!(
        stats.read_bytes, first_length,
        "the request must cover exactly the uncovered column's metadata"
    );

    let tasks = lazy_reader
        .read_tasks(
            lance_io::ReadBatchParams::RangeFull,
            127,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    assert_eq!(expected, collect_read_tasks(tasks, 16).await);
}

#[rstest]
#[case::legacy_blob(ConcreteFileVersion::V2_1, true)]
#[case::blob_v2_2(ConcreteFileVersion::V2_2, true)]
#[case::blob_v2_3(ConcreteFileVersion::V2_3, true)]
#[case::packed_struct(ConcreteFileVersion::V2_3, false)]
#[tokio::test]
async fn test_lazy_reader_loads_only_selected_opaque_column_metadata(
    #[case] version: ConcreteFileVersion,
    #[case] is_blob: bool,
) {
    const TARGET_INDEX: usize = 37;
    const NUM_COLUMNS: usize = 80;
    let payloads = [Some(b"first".as_slice()), None, Some(b"second".as_slice())];
    let (field, values): (Field, ArrayRef) = match (is_blob, version) {
        (true, ConcreteFileVersion::V2_1) => (
            Field::new("target", DataType::LargeBinary, true)
                .with_metadata(HashMap::from([(BLOB_META_KEY.to_string(), "true".into())])),
            Arc::new(LargeBinaryArray::from(payloads.to_vec())),
        ),
        (true, _) => (
            prepared_blob_field("target"),
            Arc::new(prepared_blob_array(&payloads)),
        ),
        (false, _) => {
            let fields = Fields::from(vec![
                Field::new("left", DataType::Int32, false),
                Field::new("right", DataType::Int32, false),
            ]);
            let packed = StructArray::new(
                fields.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![2, 5, 8])),
                    Arc::new(Int32Array::from(vec![1, 3, 7])),
                ],
                None,
            );
            (
                Field::new("target", DataType::Struct(fields), false).with_metadata(HashMap::from(
                    [("lance-encoding:packed".into(), "true".into())],
                )),
                Arc::new(packed),
            )
        }
    };
    let mut columns = (0..NUM_COLUMNS - 1)
        .map(|column| Field::new(format!("c{column}"), DataType::Int32, false))
        .collect::<Vec<_>>();
    columns.insert(TARGET_INDEX, field);
    let filler = Arc::new(Int32Array::from(vec![100, 101, 102])) as ArrayRef;
    let mut arrays = vec![filler; NUM_COLUMNS - 1];
    arrays.insert(TARGET_INDEX, values.clone());
    let schema = Arc::new(ArrowSchema::new(columns));
    let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new([Ok(batch)], schema),
        &fs,
        version,
        FileWriterOptions::default(),
    )
    .await;

    // Read only the footer initially so the tail cannot satisfy a column read.
    let file = fs.storage.open(&fs.tmp_path).await.unwrap();
    let scheduler = fs
        .scheduler
        .open_reader(file.into())
        .with_block_size(0)
        .with_metadata_read_size(super::FOOTER_LEN)
        .unwrap();
    fs.storage.io_stats_incremental();
    let index = Arc::new(FileReader::read_metadata_index(&scheduler).await.unwrap());
    let mut projection =
        versions::reader_projection_from_column_names(version, &index.file_schema, &["target"])
            .unwrap();
    assert_eq!(projection.column_indices, [TARGET_INDEX as u32]);
    let field = &mut Arc::make_mut(&mut projection.schema).fields[0];
    field.name = "output".into();
    field.id = FieldId::from(0);

    let io = Arc::new(crate::LanceEncodingsIo::new(scheduler));
    let reader = ProjectedFileReader::try_open_with_metadata_index(
        io.clone(),
        (*fs.tmp_path).clone(),
        Some(projection.clone()),
        Arc::<DecoderPlugins>::default(),
        index.clone(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let tasks = reader
        .read_tasks(
            ReadBatchParams::RangeFull,
            1024,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let batches = collect_read_tasks(tasks, 1).await;
    let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
    let actual = &batch["output"];
    if is_blob && version != ConcreteFileVersion::V2_1 {
        assert_descriptor(actual.as_struct(), &[Some(5), None, Some(6)], 1);
    } else {
        assert_eq!(actual.to_data(), values.to_data());
    }
    assert_eq!(batch.num_rows(), 3);

    let (offset, length) = index.column_metadata_offsets[TARGET_INDEX];
    let metadata_start = index.column_metadata_offsets[0].0;
    let (last_offset, last_length) = index.column_metadata_offsets[NUM_COLUMNS - 1];
    let stats = fs.storage.io_stats_incremental();
    let ranges = stats
        .requests
        .into_iter()
        .filter_map(|request| request.range)
        .filter(|range| range.start < last_offset + last_length && range.end > metadata_start)
        .collect::<Vec<_>>();
    assert_eq!(ranges, [offset..offset + length]);

    if !is_blob {
        for reorder in [false, true] {
            let mut incomplete = projection.clone();
            let children = &mut Arc::make_mut(&mut incomplete.schema).fields[0].children;
            if reorder {
                children.swap(0, 1);
            } else {
                children.truncate(1);
            }
            let error = ProjectedFileReader::try_open_with_metadata_index(
                io.clone(),
                (*fs.tmp_path).clone(),
                Some(incomplete),
                Arc::<DecoderPlugins>::default(),
                index.clone(),
                &test_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap_err();
            assert!(matches!(error, lance_core::Error::NotSupported { .. }));
            assert!(
                error
                    .to_string()
                    .contains("stored layout of physical column 37")
            );
        }
    }
}

async fn assert_lazy_projection_matches_eager_and_reads_metadata_subset(
    fs: &FsFixture,
    projection: ReaderProjection,
    shape: &str,
) -> Vec<RecordBatch> {
    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let eager_reader = FileReader::try_open(
        file_scheduler.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let expected = eager_reader
        .read_stream_projected(
            lance_io::ReadBatchParams::RangeFull,
            127,
            16,
            projection.clone(),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let cache = test_cache();
    let lazy_reader = ProjectedFileReader::try_open(
        file_scheduler,
        Some(projection.clone()),
        Arc::<DecoderPlugins>::default(),
        &cache,
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let metadata_index = lazy_reader.metadata_index().unwrap();
    let requested_metadata_bytes = projection
        .column_indices
        .iter()
        .map(|column_index| metadata_index.column_metadata_offsets[*column_index as usize].1)
        .sum::<u64>();
    let total_metadata_bytes = metadata_index
        .column_metadata_offsets
        .iter()
        .map(|(_, length)| *length)
        .sum::<u64>();
    assert!(total_metadata_bytes > requested_metadata_bytes * 8);

    fs.storage.io_stats_incremental();
    let tasks = lazy_reader
        .read_tasks(
            lance_io::ReadBatchParams::Range(0..0),
            127,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    assert!(collect_read_tasks(tasks, 1).await.is_empty());
    let metadata_stats = fs.storage.io_stats_incremental();
    assert!(
        metadata_stats.read_bytes < total_metadata_bytes / 2,
        "lazy {shape} read fetched too much metadata: read {} bytes, requested column metadata is {} bytes, total column metadata is {} bytes",
        metadata_stats.read_bytes,
        requested_metadata_bytes,
        total_metadata_bytes
    );

    let tasks = lazy_reader
        .read_tasks(
            lance_io::ReadBatchParams::RangeFull,
            127,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let actual = collect_read_tasks(tasks, 16).await;
    assert_eq!(expected, actual);
    actual
}

#[tokio::test]
async fn test_lazy_reader_fixed_size_list_projection_matches_eager_reader() {
    let fs = FsFixture::default();
    let written_file = create_wide_fixed_size_list_file(&fs, 512).await;
    let projection = versions::reader_projection_from_column_names(
        ConcreteFileVersion::V2_1,
        &written_file.schema,
        &["c17", "c509"],
    )
    .unwrap();
    assert!(projection.prefers_indexed_metadata(512));
    assert_lazy_projection_matches_eager_and_reads_metadata_subset(
        &fs,
        projection,
        "fixed-size-list",
    )
    .await;
}

#[tokio::test]
async fn test_v2_0_rejects_indexed_metadata_reader() {
    let fs = FsFixture::default();
    let written_file = create_some_file(&fs, ConcreteFileVersion::V2_0).await;
    let projection = versions::reader_projection_from_column_names(
        ConcreteFileVersion::V2_0,
        &written_file.schema,
        &["score"],
    )
    .unwrap();
    assert!(projection.prefers_indexed_metadata(100));

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let err = ProjectedFileReader::try_open(
        file_scheduler,
        Some(projection),
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, lance_core::Error::NotSupported { .. }),
        "expected V2.0 indexed metadata open to fail, got {err:?}"
    );
}

#[tokio::test]
async fn test_lazy_reader_nested_projection_compacts_physical_columns() {
    let fs = FsFixture::default();
    let written_file = create_wide_structural_file(&fs, 128).await;
    let projection = versions::reader_projection_from_column_names(
        ConcreteFileVersion::V2_1,
        &written_file.schema,
        &["s97.y", "l4", "s3"],
    )
    .unwrap();

    assert_eq!(
        projection
            .schema
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        vec!["s97", "l4", "s3"]
    );
    assert_eq!(projection.schema.fields[0].children.len(), 1);
    assert_eq!(projection.schema.fields[0].children[0].name, "y");
    assert_eq!(projection.schema.fields[2].children.len(), 2);
    assert_eq!(projection.column_indices.len(), 4);
    assert!(
        projection
            .column_indices
            .windows(2)
            .any(|indices| indices[0] > indices[1]),
        "the projection must reorder physical columns to exercise compact remapping"
    );
    assert!(projection.prefers_indexed_metadata(128 * 4));
    let actual =
        assert_lazy_projection_matches_eager_and_reads_metadata_subset(&fs, projection, "nested")
            .await;
    assert!(
        actual
            .iter()
            .flat_map(|batch| batch.columns())
            .any(|column| column.null_count() > 0),
        "the structural projection must exercise nullable arrays"
    );
}

#[rstest]
#[case::blob(BLOB_META_KEY)]
#[case::packed_struct("lance-encoding:packed")]
#[tokio::test]
async fn test_lazy_reader_rejects_opaque_projection(#[case] metadata_key: &str) {
    let fs = FsFixture::default();
    let written_file = create_some_file(&fs, ConcreteFileVersion::V2_1).await;

    let ordinary_projection = versions::reader_projection_from_column_names(
        ConcreteFileVersion::V2_1,
        &written_file.schema,
        &["location.x"],
    )
    .unwrap();
    assert_eq!(ordinary_projection.schema.fields[0].children.len(), 1);
    assert!(ordinary_projection.prefers_indexed_metadata(100));

    let file_scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let err = ProjectedFileReader::try_open(
        file_scheduler.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, lance_core::Error::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );

    let mut projection = ordinary_projection;
    Arc::make_mut(&mut projection.schema).fields[0]
        .metadata
        .insert(metadata_key.to_string(), "true".to_string());
    // A matching count is only a prefilter. The file's column layout
    // rejects the forged marker even when the projection claims one column.
    assert!(projection.prefers_indexed_metadata(100));

    let err = ProjectedFileReader::try_open(
        file_scheduler.clone(),
        Some(projection.clone()),
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, lance_core::Error::NotSupported { .. }),
        "expected NotSupported for {metadata_key}, got {err:?}"
    );
    assert!(err.to_string().contains("stored layout of physical column"));

    let index = projection.column_indices[0];
    for (indices, message) in [
        (vec![index, index], "more than once"),
        (vec![u32::MAX], "columns in the file"),
    ] {
        let invalid = ReaderProjection {
            schema: projection.schema.clone(),
            column_indices: indices,
        };
        let error = ProjectedFileReader::try_open(
            file_scheduler.clone(),
            Some(invalid),
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }
}

// The projection-length validation lives in `DecodeEngine`, shared by the
// eager and the lazy (indexed) metadata providers. The indexed provider loads
// only the projected columns and renumbers them 0..N, so this checks that the
// renumbered `column_infos`/`column_indices` still line up for the length
// check: a mismatched-length projection is rejected through
// `ProjectedFileReader`, and a single short column resolves to its own length.
#[tokio::test]
async fn test_lazy_reader_validates_unequal_length_projection() {
    use arrow_array::Int32Array;
    use lance_io::ReadBatchParams;

    let arrow_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("c", DataType::Int32, true),
    ]));
    let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

    let fs = FsFixture::default();
    let mut writer = versions::v2_1::create_writer(
        fs.storage.create(&fs.tmp_path).await.unwrap(),
        lance_schema.clone(),
        FileWriterOptions::default(),
    )
    .unwrap();
    // "a" has 5 rows, "c" has 1 -- an unequal-length file.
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
    let cache = test_cache();
    let open_indexed = |names: &[&str]| {
        let projection = versions::reader_projection_from_column_names(
            ConcreteFileVersion::V2_1,
            &lance_schema,
            names,
        )
        .unwrap();
        ProjectedFileReader::try_open(
            file_scheduler.clone(),
            Some(projection),
            Arc::<DecoderPlugins>::default(),
            &cache,
            FileReaderOptions::default(),
        )
    };

    // A mismatched-length projection [a, c] (5 vs 1) is rejected at read time,
    // through the indexed provider's renumbered column infos.
    let lazy = open_indexed(&["a", "c"]).await.unwrap();
    // (`read_tasks` yields a stream, which is not `Debug`, so match rather
    // than `unwrap_err`.)
    let err = match lazy
        .read_tasks(
            ReadBatchParams::RangeFull,
            1024,
            None,
            FilterExpression::no_filter(),
        )
        .await
    {
        Ok(_) => panic!("expected the mismatched-length projection to be rejected"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("a=5") && err.contains("c=1"),
        "error should name each column's length, got: {err}"
    );

    // A single short column resolves to its own length (1), not the file's
    // longest column.
    let lazy = open_indexed(&["c"]).await.unwrap();
    let tasks = lazy
        .read_tasks(
            ReadBatchParams::RangeFull,
            1024,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let batches = collect_read_tasks(tasks, 16).await;
    let values: Vec<Option<i32>> = batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .iter()
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(values, vec![Some(100)]);
}

#[tokio::test]
async fn test_inline_projected_read_preserves_decode_batch_size() {
    let fs = FsFixture::default();
    let input = arrow_array::record_batch!(
        ("value", Utf8, ["a", "bb", "ccc", "dddd", "e", "ff"]),
        ("other", Int32, [0, 1, 2, 3, 4, 5])
    )
    .unwrap();
    write_lance_file(
        RecordBatchIterator::new([Ok(input.clone())], input.schema()),
        &fs,
        ConcreteFileVersion::V2_2,
        FileWriterOptions::default(),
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
        Arc::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let projection = versions::reader_projection_from_column_names(
        reader.version(),
        reader.schema(),
        &["value"],
    )
    .unwrap();
    let mut batches = reader
        .read_stream_projected_with_inline_decode(
            ReadBatchParams::Ranges(vec![0..2, 3..6].into()),
            2,
            2,
            projection,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let expected = input.project(&[0]).unwrap();
    for batch in [
        expected.slice(0, 2),
        expected.slice(3, 2),
        expected.slice(5, 1),
    ] {
        assert_eq!(batches.try_next().await.unwrap(), Some(batch));
    }
    assert!(batches.try_next().await.unwrap().is_none());
    assert!(batches.try_next().await.unwrap().is_none());
}

fn prepared_blob_field(name: &str) -> Field {
    Field::new(
        name,
        DataType::Struct(
            vec![
                Field::new("kind", DataType::UInt8, true),
                Field::new("data", DataType::LargeBinary, true),
                Field::new("uri", DataType::Utf8, true),
                Field::new("blob_id", DataType::UInt32, true),
                Field::new("blob_size", DataType::UInt64, true),
                Field::new("position", DataType::UInt64, true),
            ]
            .into(),
        ),
        true,
    )
    .with_metadata(HashMap::from([(
        lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
        lance_arrow::BLOB_V2_EXT_NAME.to_string(),
    )]))
}

fn prepared_blob_array(payloads: &[Option<&'static [u8]>]) -> StructArray {
    let blob_fields = Fields::from(vec![
        Field::new("kind", DataType::UInt8, true),
        Field::new("data", DataType::LargeBinary, true),
        Field::new("uri", DataType::Utf8, true),
        Field::new("blob_id", DataType::UInt32, true),
        Field::new("blob_size", DataType::UInt64, true),
        Field::new("position", DataType::UInt64, true),
    ]);
    let nulls = NullBuffer::from(payloads.iter().map(Option::is_some).collect::<Vec<_>>());
    StructArray::try_new(
        blob_fields,
        vec![
            Arc::new(UInt8Array::from(vec![0; payloads.len()])),
            Arc::new(LargeBinaryArray::from(payloads.to_vec())),
            Arc::new(StringArray::from(vec![None::<&str>; payloads.len()])),
            Arc::new(UInt32Array::from(vec![0; payloads.len()])),
            Arc::new(UInt64Array::from(vec![0; payloads.len()])),
            Arc::new(UInt64Array::from(vec![0; payloads.len()])),
        ],
        Some(nulls),
    )
    .unwrap()
}

/// Writes a v2.2 file with two top-level Blob v2 columns and one nested Blob
/// v2 column (in the prepared writer layout), plus optional legacy Blob v1
/// and ordinary `id` columns.
async fn write_blob_v2_raw_file(fs: &FsFixture, has_legacy_blob: bool, has_id: bool) {
    use arrow_array::ArrayRef;

    let blob_a = prepared_blob_array(&[Some(b"first".as_ref()), None, Some(b"".as_ref())]);
    let blob_b = prepared_blob_array(&[Some(b"second".as_ref()), Some(b"third".as_ref()), None]);
    let nested =
        prepared_blob_array(&[Some(b"nested-0".as_ref()), None, Some(b"nested-2".as_ref())]);
    let info = StructArray::try_new(
        Fields::from(vec![prepared_blob_field("payload")]),
        vec![Arc::new(nested) as ArrayRef],
        None,
    )
    .unwrap();

    let mut fields = Vec::new();
    let mut columns: Vec<ArrayRef> = Vec::new();
    if has_legacy_blob {
        fields.push(
            Field::new("legacy", DataType::LargeBinary, true).with_metadata(HashMap::from([(
                BLOB_META_KEY.to_string(),
                "true".to_string(),
            )])),
        );
        columns.push(Arc::new(LargeBinaryArray::from(vec![
            Some(b"legacy".as_ref()),
            Some(b"".as_ref()),
            None,
        ])));
    }
    if has_id {
        fields.push(Field::new("id", DataType::Int32, false));
        columns.push(Arc::new(Int32Array::from(vec![1, 2, 3])));
    }
    fields.push(prepared_blob_field("blob_a"));
    fields.push(prepared_blob_field("blob_b"));
    fields.push(Field::new(
        "info",
        DataType::Struct(Fields::from(vec![prepared_blob_field("payload")])),
        true,
    ));
    columns.push(Arc::new(blob_a));
    columns.push(Arc::new(blob_b));
    columns.push(Arc::new(info));
    let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns).unwrap();
    let schema = batch.schema();
    write_lance_file(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        fs,
        ConcreteFileVersion::V2_2,
        FileWriterOptions::default(),
    )
    .await;
}

fn descriptor_sizes(descriptor: &StructArray) -> Vec<Option<u64>> {
    descriptor
        .column_by_name("size")
        .unwrap()
        .as_primitive::<UInt64Type>()
        .iter()
        .collect()
}

fn descriptor_kinds(descriptor: &StructArray) -> Vec<Option<u8>> {
    descriptor
        .column_by_name("kind")
        .unwrap()
        .as_primitive::<UInt8Type>()
        .iter()
        .collect()
}

fn descriptor_blob_ids(descriptor: &StructArray) -> Vec<Option<u32>> {
    descriptor
        .column_by_name("blob_id")
        .unwrap()
        .as_primitive::<UInt32Type>()
        .iter()
        .collect()
}

fn assert_descriptor(descriptor: &StructArray, sizes: &[Option<u64>], null_row: usize) {
    assert_eq!(descriptor_sizes(descriptor), sizes);
    assert_eq!(
        descriptor_kinds(descriptor),
        sizes.iter().map(|size| size.map(|_| 0)).collect::<Vec<_>>()
    );
    assert_eq!(
        descriptor_blob_ids(descriptor),
        sizes.iter().map(|size| size.map(|_| 0)).collect::<Vec<_>>()
    );
    assert_eq!(descriptor.null_count(), 1);
    assert!(descriptor.is_null(null_row));
}

#[rstest]
#[case::blob_only(false, false)]
#[case::with_ordinary_column(false, true)]
#[case::with_legacy_blob(true, false)]
#[tokio::test]
async fn test_raw_reader_reads_blob_v2_descriptor_children(
    #[case] has_legacy_blob: bool,
    #[case] has_id: bool,
) {
    let fs = FsFixture::default();
    write_blob_v2_raw_file(&fs, has_legacy_blob, has_id).await;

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

    // The anonymous descriptor children must stay under their Blob parents
    // instead of being promoted to top-level fields.
    let schema = reader.schema();
    let expected_top_level = 3 + usize::from(has_legacy_blob) + usize::from(has_id);
    assert_eq!(schema.fields.len(), expected_top_level, "{schema:?}");
    let mut expected_names = Vec::new();
    if has_legacy_blob {
        expected_names.push("legacy");
    }
    if has_id {
        expected_names.push("id");
    }
    expected_names.extend(["blob_a", "blob_b", "info"]);
    assert_eq!(
        schema
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        expected_names
    );
    if has_legacy_blob {
        let legacy = schema.field("legacy").unwrap();
        assert!(legacy.is_blob());
        assert!(!legacy.is_blob_v2());
        assert!(legacy.children.is_empty());
    }
    for name in ["blob_a", "blob_b"] {
        let blob = schema.field(name).unwrap();
        assert!(blob.is_blob_v2());
        assert!(blob.parent_id == FieldId::UNASSIGNED);
        assert_eq!(
            blob.children.len(),
            lance_core::datatypes::BLOB_V2_DESC_LANCE_FIELD
                .children
                .len()
        );
    }
    let info = schema.field("info").unwrap();
    assert_eq!(info.children.len(), 1);
    let payload = &info.children[0];
    assert_eq!(payload.name, "payload");
    assert_eq!(payload.parent_id, info.id);
    assert!(payload.is_blob_v2());
    assert_eq!(
        payload.children.len(),
        lance_core::datatypes::BLOB_V2_DESC_LANCE_FIELD
            .children
            .len()
    );

    let batches = reader
        .read_stream(
            lance_io::ReadBatchParams::RangeFull,
            1024,
            16,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(batch.num_rows(), 3);
    assert_eq!(batch.num_columns(), expected_top_level);
    if has_legacy_blob {
        let legacy = batch["legacy"].as_binary::<i64>();
        assert_eq!(
            legacy.iter().collect::<Vec<_>>(),
            vec![Some(b"legacy".as_ref()), Some(b"".as_ref()), None]
        );
    }
    if has_id {
        assert_eq!(
            batch["id"]
                .as_primitive::<Int32Type>()
                .iter()
                .collect::<Vec<_>>(),
            vec![Some(1), Some(2), Some(3)]
        );
    }

    let blob_a = batch["blob_a"].as_struct();
    let blob_b = batch["blob_b"].as_struct();
    let nested = batch["info"]
        .as_struct()
        .column_by_name("payload")
        .unwrap()
        .as_struct();
    assert_descriptor(blob_a, &[Some(5), None, Some(0)], 1);
    assert_descriptor(blob_b, &[Some(6), Some(5), None], 2);
    assert_descriptor(nested, &[Some(8), None, Some(8)], 1);

    // An explicit projection of a top-level Blob and the nested Blob must
    // decode the same descriptor values as the default projection.
    let projection = versions::reader_projection_from_column_names(
        ConcreteFileVersion::V2_2,
        schema,
        &["blob_b", "info.payload"],
    )
    .unwrap();
    let projected = reader
        .read_stream_projected(
            lance_io::ReadBatchParams::RangeFull,
            1024,
            16,
            projection,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let projected = concat_batches(&projected[0].schema(), &projected).unwrap();
    assert_eq!(projected.num_columns(), 2);
    assert_eq!(projected["blob_b"].to_data(), batch["blob_b"].to_data());
    assert_eq!(
        projected["info"]
            .as_struct()
            .column_by_name("payload")
            .unwrap()
            .to_data(),
        batch["info"]
            .as_struct()
            .column_by_name("payload")
            .unwrap()
            .to_data()
    );
}

#[rstest]
#[case::non_contiguous("blob_b", vec!["kind", "size"], [Some(6), Some(5), None])]
#[case::nested_reordered("info.payload", vec!["size", "kind"], [Some(8), None, Some(8)])]
#[case::size_only("blob_a", vec!["size"], [Some(5), None, Some(0)])]
#[tokio::test]
async fn test_raw_reader_projects_blob_descriptor_subfields(
    #[case] field: &str,
    #[case] children: Vec<&str>,
    #[case] expected_sizes: [Option<u64>; 3],
    #[values("eager", "blocking", "indexed")] read_mode: &str,
) {
    let fs = FsFixture::default();
    write_blob_v2_raw_file(&fs, false, true).await;
    let scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let file_schema = FileReader::read_schema(&scheduler).await.unwrap();
    let paths: Vec<_> = std::iter::once("id".to_owned())
        .chain(children.iter().map(|child| format!("{field}.{child}")))
        .collect();
    let projection = versions::reader_projection_from_column_names(
        ConcreteFileVersion::V2_2,
        &file_schema,
        &paths.iter().map(String::as_str).collect::<Vec<_>>(),
    )
    .unwrap();
    let schema = Arc::new(ArrowSchema::from(projection.schema.as_ref()));
    let params = lance_io::ReadBatchParams::RangeFull;
    let batches = if read_mode == "indexed" {
        let reader = ProjectedFileReader::try_open(
            scheduler,
            Some(projection),
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let tasks = reader
            .read_tasks(params, 2, None, FilterExpression::no_filter())
            .await
            .unwrap();
        collect_read_tasks(tasks, 1).await
    } else {
        let reader = FileReader::try_open(
            scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        if read_mode == "blocking" {
            tokio::task::spawn_blocking(move || {
                reader
                    .read_stream_projected_blocking(
                        params,
                        2,
                        Some(projection),
                        FilterExpression::no_filter(),
                    )
                    .unwrap()
                    .collect::<ArrowResult<Vec<_>>>()
                    .unwrap()
            })
            .await
            .unwrap()
        } else {
            reader
                .read_stream_projected(params, 2, 1, projection, FilterExpression::no_filter())
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
        }
    };
    let batch = concat_batches(&schema, &batches).unwrap();
    assert_eq!(
        batch["id"].as_primitive::<Int32Type>().values().as_ref(),
        &[1, 2, 3]
    );
    let blob = batch.column_by_qualified_name(field).unwrap().as_struct();
    assert_eq!(blob.column_names(), children);
    assert_eq!(descriptor_sizes(blob), expected_sizes);
    for (row, size) in expected_sizes.iter().enumerate() {
        assert_eq!(blob.is_null(row), size.is_none());
    }
    if children.contains(&"kind") {
        assert_eq!(
            descriptor_kinds(blob),
            expected_sizes.map(|size| size.map(|_| 0))
        );
    }
}

// Exercises the projection length-validation walk in isolation, feeding
// synthetic per-column lengths so we can reach cases no current writer can
// actually produce -- in particular a struct whose children diverge in
// length, which the decoders would otherwise panic on or misread.
#[rstest]
fn test_validate_struct_child_lengths(#[values(false, true)] is_structural: bool) {
    let run = |dt: DataType, indices: &[u32], lengths: Vec<u64>| -> lance_core::Result<u64> {
        let arrow = ArrowSchema::new(vec![Field::new("s", dt, true)]);
        let schema = Schema::try_from(&arrow).unwrap();
        if is_structural {
            versions::v2_1::test_projection_length(&schema, indices, &lengths)
        } else {
            versions::v2_0::test_projection_length(&schema, indices, &lengths)
        }
    };

    let struct_ty = || {
        DataType::Struct(Fields::from(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
        ]))
    };

    // In 2.1 a struct contributes no column of its own (just its two leaves);
    // in 2.0 it also has its own column first.
    let (indices, equal, unequal): (&[u32], Vec<u64>, Vec<u64>) = if is_structural {
        (&[0, 1], vec![5, 5], vec![5, 3])
    } else {
        (&[0, 1, 2], vec![5, 5, 5], vec![5, 5, 3])
    };

    assert_eq!(run(struct_ty(), indices, equal).unwrap(), 5);

    let err = run(struct_ty(), indices, unequal).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("differing lengths") && msg.contains('b'),
        "expected a child-length error naming 'b', got: {msg}"
    );
}

#[test]
fn test_validate_fixed_size_list_struct_row_scale() {
    let fixed_size_list = DataType::FixedSizeList(
        Arc::new(Field::new(
            "item",
            DataType::Struct(Fields::from(vec![Field::new("x", DataType::Int32, true)])),
            true,
        )),
        2,
    );
    let arrow = ArrowSchema::new(vec![Field::new("points", fixed_size_list, true)]);
    let schema = Schema::try_from(&arrow).unwrap();

    assert_eq!(
        versions::v2_1::test_projection_length(&schema, &[0], &[4]).unwrap(),
        2
    );

    let err = versions::v2_1::test_projection_length(&schema, &[0], &[3]).unwrap_err();
    assert!(matches!(err, lance_core::Error::InvalidInput { .. }));
    assert!(
        err.to_string()
            .contains("dense page row count 3 is not divisible by fixed-size-list row scale 2"),
        "expected an invalid row-scale error, got: {err}"
    );
}

#[test]
fn test_validate_v2_0_unloaded_blob_projection_is_opaque() {
    let metadata = HashMap::from([(BLOB_META_KEY.to_string(), "true".to_string())]);
    let arrow = ArrowSchema::new(vec![
        Field::new("blob", DataType::LargeBinary, true).with_metadata(metadata),
    ]);
    let mut schema = Schema::try_from(&arrow).unwrap();
    schema.fields[0].unload();
    let projection = ReaderProjection {
        schema: Arc::new(schema),
        column_indices: vec![0],
    };
    let rows = versions::v2_0::test_projection_length(
        &projection.schema,
        &projection.column_indices,
        &[3],
    )
    .unwrap();

    assert_eq!(rows, 3);
}

#[test]
fn test_validate_length_list_and_empty_struct() {
    let validate = |dt: DataType,
                    is_structural: bool,
                    indices: &[u32],
                    lengths: Vec<u64>|
     -> lance_core::Result<u64> {
        let arrow = ArrowSchema::new(vec![Field::new("f", dt, true)]);
        let schema = Schema::try_from(&arrow).unwrap();
        if is_structural {
            versions::v2_1::test_projection_length(&schema, indices, &lengths)
        } else {
            versions::v2_0::test_projection_length(&schema, indices, &lengths)
        }
    };

    // A list's items have a different cardinality than its rows; that gap
    // must not be flagged as a mismatch. In 2.0 the list is an offsets column
    // (rows) plus an items column (item count); in 2.1 it is a single column
    // whose page rows are the top-level row count.
    let list_ty = DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
    assert_eq!(
        validate(list_ty.clone(), false, &[0, 1], vec![5, 17]).unwrap(),
        5
    );
    assert_eq!(validate(list_ty, true, &[0], vec![5]).unwrap(), 5);

    // A list of structs: the struct's children sit below the list boundary, so
    // their (item-count) lengths must NOT be compared against the list's row
    // count. In 2.0 each field has a column [list, struct, a, b] = [6, 6, 29,
    // 29]; the list resolves to its own row count (6) and the struct's longer
    // children are not flagged. (Regression: this previously errored because
    // the nested struct's children were checked against the struct's count.)
    let list_of_struct = DataType::List(Arc::new(Field::new(
        "item",
        DataType::Struct(Fields::from(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
        ])),
        true,
    )));
    assert_eq!(
        validate(
            list_of_struct.clone(),
            false,
            &[0, 1, 2, 3],
            vec![6, 6, 29, 29]
        )
        .unwrap(),
        6
    );
    // In 2.1 only the two leaves carry columns; still no false mismatch.
    assert_eq!(
        validate(list_of_struct, true, &[0, 1], vec![29, 29]).unwrap(),
        29
    );

    // An empty struct contributes a single column and validates to its length.
    let empty_struct = DataType::Struct(Fields::empty());
    assert_eq!(
        validate(empty_struct.clone(), false, &[0], vec![9]).unwrap(),
        9
    );
    assert_eq!(validate(empty_struct, true, &[0], vec![9]).unwrap(), 9);
}

#[rstest]
#[case::v2_2(ConcreteFileVersion::V2_2)]
#[case::v2_3(ConcreteFileVersion::V2_3)]
#[tokio::test]
async fn test_reusable_scheduler_rich_types_and_rotating_projections(
    #[case] version: ConcreteFileVersion,
) {
    use arrow_array::{
        BooleanArray, FixedSizeListArray, Float32Array, Float64Array, Int32Array, Int64Array,
        ListArray, StringArray, StructArray, UInt32Array,
    };
    use arrow_buffer::OffsetBuffer;
    use arrow_select::take::take_record_batch;
    use lance_core::cache::LanceCache;
    use lance_io::scheduler::IoStats;

    let num_rows = 256usize;
    let ids = Arc::new(Int64Array::from_iter_values(0..num_rows as i64));
    let rle_vals = Arc::new(Int32Array::from_iter((0..num_rows).map(|i| {
        if i % 11 == 0 {
            None
        } else {
            Some((i / 8) as i32)
        }
    })));
    let floats = Arc::new(Float64Array::from_iter((0..num_rows).map(|i| {
        if i % 7 == 0 {
            None
        } else {
            Some(i as f64 * 0.25)
        }
    })));
    let strings = Arc::new(StringArray::from_iter((0..num_rows).map(|i| {
        if i % 13 == 0 {
            None
        } else {
            Some(format!("val-{i:04}"))
        }
    })));
    let all_null = Arc::new(Int32Array::from(vec![None; num_rows]));
    let fsl_values = Arc::new(Float32Array::from_iter_values(
        (0..num_rows * 4).map(|i| i as f32 * 0.5),
    ));
    let fsl_item = Arc::new(Field::new("item", DataType::Float32, true));
    let fsl = Arc::new(FixedSizeListArray::try_new(fsl_item.clone(), 4, fsl_values, None).unwrap());
    let struct_fields = Fields::from(vec![
        Field::new("flag", DataType::Boolean, true),
        Field::new("tag", DataType::Utf8, true),
    ]);
    let nested_struct = Arc::new(
        StructArray::try_new(
            struct_fields.clone(),
            vec![
                Arc::new(BooleanArray::from_iter(
                    (0..num_rows).map(|i| (i % 5 != 0).then_some(i % 2 == 0)),
                )),
                Arc::new(StringArray::from_iter(
                    (0..num_rows).map(|i| (i % 9 != 0).then_some(format!("t{i}"))),
                )),
            ],
            None,
        )
        .unwrap(),
    );
    let mut list_offsets = Vec::with_capacity(num_rows + 1);
    let mut list_items = Vec::new();
    list_offsets.push(0i32);
    for i in 0..num_rows {
        for j in 0..(i % 4) {
            list_items.push((i * 10 + j) as i32);
        }
        list_offsets.push(list_items.len() as i32);
    }
    let list_item = Arc::new(Field::new("item", DataType::Int32, true));
    let nested_list = Arc::new(
        ListArray::try_new(
            list_item.clone(),
            OffsetBuffer::new(list_offsets.into()),
            Arc::new(Int32Array::from(list_items)),
            None,
        )
        .unwrap(),
    );

    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("rle", DataType::Int32, true),
        Field::new("flt", DataType::Float64, true),
        Field::new("str", DataType::Utf8, true),
        Field::new("empty", DataType::Int32, true),
        Field::new("vec", DataType::FixedSizeList(fsl_item, 4), false),
        Field::new("meta", DataType::Struct(struct_fields), false),
        Field::new("nums", DataType::List(list_item), false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            ids,
            rle_vals,
            floats,
            strings,
            all_null,
            fsl,
            nested_struct,
            nested_list,
        ],
    )
    .unwrap();

    let fs = FsFixture::default();
    let writer = fs.storage.create(&fs.tmp_path).await.unwrap();
    let mut writer = versions::create_writer(
        version,
        writer,
        Schema::try_from(schema.as_ref()).unwrap(),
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
    let reader_cache = LanceCache::with_capacity(4 * 1024 * 1024);
    let reader = FileReader::try_open(
        file_scheduler.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &reader_cache,
        FileReaderOptions {
            decoder_config: DecoderConfig {
                inline_scheduling: Some(true),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let take_rows =
        |rows: &[u32]| take_record_batch(&batch, &UInt32Array::from(rows.to_vec())).unwrap();

    // First async 1-row take initializes page schedulers.
    let first_stats = IoStats::new();
    let first_batches: Vec<RecordBatch> = reader
        .with_io_stats(first_stats.recorder())
        .read_stream(
            ReadBatchParams::Indices(UInt32Array::from(vec![17])),
            1024,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        concat_batches(&schema, &first_batches).unwrap(),
        take_rows(&[17])
    );

    // Second async 1-row take reuses initialized page schedulers (strictly fewer bytes).
    let second_stats = IoStats::new();
    let mut second_stream = reader
        .with_io_stats(second_stats.recorder())
        .read_stream(
            ReadBatchParams::Indices(UInt32Array::from(vec![201])),
            1024,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let second_batch = second_stream.next().await.unwrap().unwrap();
    assert_eq!(
        concat_batches(&schema, &[second_batch]).unwrap(),
        take_rows(&[201])
    );
    assert!(second_stream.next().await.is_none());
    assert!(
        second_stream.next().await.is_none(),
        "polling the direct stream again after EOF must return None"
    );
    assert!(
        second_stats.snapshot().bytes_read < first_stats.snapshot().bytes_read,
        "reused page schedulers should avoid re-reading page metadata ({} vs {})",
        second_stats.snapshot().bytes_read,
        first_stats.snapshot().bytes_read
    );

    // Blocking take + multi-row take must execute cleanly on a non-runtime
    // blocking thread and match exact rows across all rich types.
    let blocking_reader = reader.clone();
    let blocking_batches: Vec<RecordBatch> = tokio::task::spawn_blocking(move || {
        blocking_reader
            .read_stream_projected_blocking(
                ReadBatchParams::Indices(UInt32Array::from(vec![0, 11, 13, 128, 255])),
                1024,
                None,
                FilterExpression::no_filter(),
            )
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap()
    })
    .await
    .unwrap();
    assert_eq!(
        concat_batches(&schema, &blocking_batches).unwrap(),
        take_rows(&[0, 11, 13, 128, 255])
    );

    // Rotating projections share the same PageSchedulerPool and return exact columns.
    // Also verify that reopening the same file with the same `LanceCache` reuses
    // file-scoped page metadata (`PageDataCacheKey`) without re-reading it from disk.
    let cold_reader = FileReader::try_open(
        file_scheduler.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &LanceCache::with_capacity(4 * 1024 * 1024),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let reopened_reader = FileReader::try_open(
        file_scheduler.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &reader_cache,
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let overlapping_cols = &["id", "str", "meta"][..];
    let proj_overlap = versions::reader_projection_from_column_names(
        reader.version(),
        reader.schema(),
        overlapping_cols,
    )
    .unwrap();
    let cold_proj_stats = IoStats::new();
    let _cold_projected: Vec<RecordBatch> = cold_reader
        .with_io_stats(cold_proj_stats.recorder())
        .read_stream_projected(
            ReadBatchParams::Indices(UInt32Array::from(vec![42, 99])),
            1024,
            1,
            proj_overlap.clone(),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let warm_proj_stats = IoStats::new();
    let warm_projection_stream = reader
        .with_io_stats(warm_proj_stats.recorder())
        .read_stream_projected(
            ReadBatchParams::Indices(UInt32Array::from(vec![42, 99])),
            1024,
            1,
            proj_overlap.clone(),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();

    // Reopening can replace the retention slots while the first stream still
    // owns its read state. Both streams must return their projected rows.
    let entries_before_reopen = reader_cache.stats().await.num_entries;
    let hits_before_reopen = reader_cache.diagnostics().activity.hits;
    let reopened_proj_stats = IoStats::new();
    let reopened_projected: Vec<RecordBatch> = reopened_reader
        .with_io_stats(reopened_proj_stats.recorder())
        .read_stream_projected(
            ReadBatchParams::Indices(UInt32Array::from(vec![42, 99])),
            1024,
            1,
            proj_overlap,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert!(
        reopened_proj_stats.snapshot().bytes_read < cold_proj_stats.snapshot().bytes_read,
        "reopened reader sharing file-scoped LanceCache should reuse cached page metadata ({} vs {})",
        reopened_proj_stats.snapshot().bytes_read,
        cold_proj_stats.snapshot().bytes_read
    );

    assert!(reader_cache.diagnostics().activity.hits > hits_before_reopen);
    assert_eq!(
        reader_cache.stats().await.num_entries,
        entries_before_reopen,
        "reopening a file should reuse its page retention slots"
    );

    let warm_projected: Vec<RecordBatch> = warm_projection_stream.try_collect().await.unwrap();
    let overlap_col_indices: Vec<usize> = overlapping_cols
        .iter()
        .map(|name| schema.index_of(name).unwrap())
        .collect();
    let expected_overlap = take_rows(&[42, 99]).project(&overlap_col_indices).unwrap();
    for batches in [&warm_projected, &reopened_projected] {
        assert_eq!(
            concat_batches(&expected_overlap.schema(), batches).unwrap(),
            expected_overlap
        );
    }
    assert!(
        warm_proj_stats.snapshot().bytes_read < cold_proj_stats.snapshot().bytes_read,
        "overlapping projection should reuse pooled page schedulers across projections ({} vs {})",
        warm_proj_stats.snapshot().bytes_read,
        cold_proj_stats.snapshot().bytes_read
    );

    let second_cols = &["rle", "vec", "nums"][..];
    let second_proj = versions::reader_projection_from_column_names(
        reader.version(),
        reader.schema(),
        second_cols,
    )
    .unwrap();
    let second_projected: Vec<RecordBatch> = reader
        .read_stream_projected(
            ReadBatchParams::Indices(UInt32Array::from(vec![42, 99])),
            1024,
            1,
            second_proj,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let second_col_indices: Vec<usize> = second_cols
        .iter()
        .map(|name| schema.index_of(name).unwrap())
        .collect();
    let expected_second = take_rows(&[42, 99]).project(&second_col_indices).unwrap();
    assert_eq!(
        concat_batches(&expected_second.schema(), &second_projected).unwrap(),
        expected_second
    );
}

#[tokio::test]
async fn test_projection_cache_distinguishes_schema_metadata() {
    use arrow_array::{Int64Array, UInt32Array};
    use lance_core::cache::LanceCache;

    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![10, 20, 30])),
            Arc::new(Int64Array::from(vec![100, 200, 300])),
        ],
    )
    .unwrap();

    let fs = FsFixture::default();
    let writer = fs.storage.create(&fs.tmp_path).await.unwrap();
    let mut writer = versions::create_writer(
        ConcreteFileVersion::V2_2,
        writer,
        Schema::try_from(schema.as_ref()).unwrap(),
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
        &LanceCache::with_capacity(1024 * 1024),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    let base_proj =
        versions::reader_projection_from_column_names(reader.version(), reader.schema(), &["a"])
            .unwrap();

    let mut schema_v1 = base_proj.schema.as_ref().clone();
    schema_v1
        .metadata
        .insert("projection_tag".to_string(), "v1".to_string());
    let proj_v1 = ReaderProjection {
        schema: Arc::new(schema_v1),
        column_indices: base_proj.column_indices.clone(),
    };

    let mut schema_v2 = base_proj.schema.as_ref().clone();
    schema_v2
        .metadata
        .insert("projection_tag".to_string(), "v2".to_string());
    let proj_v2 = ReaderProjection {
        schema: Arc::new(schema_v2),
        column_indices: base_proj.column_indices,
    };

    let stream1 = reader
        .read_stream_projected(
            ReadBatchParams::Indices(UInt32Array::from(vec![0])),
            16,
            1,
            proj_v1.clone(),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    assert_eq!(
        stream1
            .schema()
            .metadata()
            .get("projection_tag")
            .map(String::as_str),
        Some("v1")
    );
    let batches1: Vec<RecordBatch> = stream1.try_collect().await.unwrap();
    assert_eq!(batches1[0].num_rows(), 1);

    let stream2 = reader
        .read_stream_projected(
            ReadBatchParams::Indices(UInt32Array::from(vec![1])),
            16,
            1,
            proj_v2.clone(),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    assert_eq!(
        stream2
            .schema()
            .metadata()
            .get("projection_tag")
            .map(String::as_str),
        Some("v2")
    );
    let batches2: Vec<RecordBatch> = stream2.try_collect().await.unwrap();
    assert_eq!(batches2[0].num_rows(), 1);

    // Blocking path must also preserve top-level schema metadata per projection.
    let blocking_reader = reader.clone();
    let (blocking_tag_1, blocking_tag_2) = tokio::task::spawn_blocking(move || {
        let r1 = blocking_reader
            .read_stream_projected_blocking(
                ReadBatchParams::Indices(UInt32Array::from(vec![0])),
                16,
                Some(proj_v1),
                FilterExpression::no_filter(),
            )
            .unwrap();
        let t1 = r1.schema().metadata().get("projection_tag").cloned();
        let r2 = blocking_reader
            .read_stream_projected_blocking(
                ReadBatchParams::Indices(UInt32Array::from(vec![1])),
                16,
                Some(proj_v2),
                FilterExpression::no_filter(),
            )
            .unwrap();
        let t2 = r2.schema().metadata().get("projection_tag").cloned();
        (t1, t2)
    })
    .await
    .unwrap();
    assert_eq!(blocking_tag_1.as_deref(), Some("v1"));
    assert_eq!(blocking_tag_2.as_deref(), Some("v2"));
}

/// A packed struct is one physical column that decodes its children by position,
/// so projecting some of them must not return a sibling's values.
#[rstest]
#[case::fixed_v2_0(ConcreteFileVersion::V2_0, false)]
#[case::fixed_v2_1(ConcreteFileVersion::V2_1, false)]
#[case::fixed_v2_2(ConcreteFileVersion::V2_2, false)]
#[case::fixed_v2_3(ConcreteFileVersion::V2_3, false)]
#[case::variable_v2_2(ConcreteFileVersion::V2_2, true)]
#[case::variable_v2_3(ConcreteFileVersion::V2_3, true)]
#[tokio::test]
async fn test_project_packed_struct_children(
    #[case] version: ConcreteFileVersion,
    #[case] has_strings: bool,
    #[values(
        &["s.b"],
        &["s.a"],
        &["s.c", "id"],
        &["s.a", "s.c"],
        &["s.c", "s.b", "s.a"],
        &["s"]
    )]
    columns: &[&str],
) {
    const NUM_ROWS: i32 = 100;
    let child = |base: i32| -> ArrayRef {
        let values = (0..NUM_ROWS).map(move |row| base + row);
        if has_strings {
            Arc::new(StringArray::from_iter_values(
                values.map(|value| format!("value-{value}")),
            ))
        } else {
            Arc::new(Int32Array::from_iter_values(values))
        }
    };
    let children = [("a", child(1000)), ("b", child(2000)), ("c", child(3000))];
    let struct_of = |names: &[&str]| -> ArrayRef {
        // Children come back in the requested order, matched by name.
        let (fields, arrays): (Vec<_>, Vec<_>) = names
            .iter()
            .map(|name| children.iter().find(|(child, _)| child == name).unwrap())
            .map(|(name, array)| {
                (
                    Field::new(*name, array.data_type().clone(), false),
                    array.clone(),
                )
            })
            .unzip();
        Arc::new(StructArray::new(fields.into(), arrays, None))
    };
    let id = Arc::new(Int32Array::from_iter_values(0..NUM_ROWS)) as ArrayRef;
    let batch_of = |names: &[&str], id_position: Option<usize>| {
        let packed = struct_of(names);
        let packed_field = Field::new("s", packed.data_type().clone(), false).with_metadata(
            HashMap::from([("lance-encoding:packed".to_string(), "true".to_string())]),
        );
        let mut fields = vec![packed_field];
        let mut arrays = vec![packed];
        if let Some(position) = id_position {
            fields.insert(position, Field::new("id", DataType::Int32, false));
            arrays.insert(position, id.clone());
        }
        RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), arrays).unwrap()
    };
    let written = batch_of(&["a", "b", "c"], Some(0));

    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new([Ok(written.clone())], written.schema()),
        &fs,
        version,
        FileWriterOptions::default(),
    )
    .await;

    let names = columns
        .iter()
        .filter_map(|column| column.strip_prefix("s."))
        .collect::<Vec<_>>();
    let names = if names.is_empty() {
        vec!["a", "b", "c"]
    } else {
        names
    };
    // Columns come back in the order they are requested, not in file order.
    let id_position = columns.iter().position(|column| *column == "id");
    let expected = batch_of(&names, id_position).slice(10, 50);
    let column_names = |batch: &RecordBatch| {
        let schema = batch.schema();
        let names = schema.fields().iter().map(|field| field.name().clone());
        names.collect::<Vec<_>>()
    };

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
    let projection =
        versions::reader_projection_from_column_names(version, reader.schema(), columns).unwrap();
    let batches = reader
        .read_stream_projected(
            ReadBatchParams::Range(10..60),
            16,
            4,
            projection.clone(),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let actual = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(column_names(&actual), column_names(&expected));
    assert_eq!(actual.columns(), expected.columns());

    let batches = tokio::task::spawn_blocking(move || {
        reader
            .read_stream_projected_blocking(
                ReadBatchParams::Range(10..60),
                16,
                Some(projection),
                FilterExpression::no_filter(),
            )
            .unwrap()
            .collect::<ArrowResult<Vec<_>>>()
            .unwrap()
    })
    .await
    .unwrap();
    let actual = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(column_names(&actual), column_names(&expected));
    assert_eq!(actual.columns(), expected.columns());
}

/// v11 could flag a struct as packed while storing its children in separate
/// columns. Positions in the footer schema then point at the wrong field, so
/// full reads must still work and a packed struct after it must still project
/// its own children.
#[rstest]
#[tokio::test]
async fn test_project_packed_struct_after_historical_unpacked_struct(
    #[values(ConcreteFileVersion::V2_1, ConcreteFileVersion::V2_2)] version: ConcreteFileVersion,
    #[values(&[], &["p.b"], &["q.c", "p.a"])] columns: &[&str],
) {
    let make_struct = |name: &str, count: usize, base: i32, packed: bool| {
        let fields = ["a", "b", "c"][..count]
            .iter()
            .map(|name| Field::new(*name, DataType::Int32, false))
            .collect::<Vec<_>>();
        let arrays = (0..count as i32)
            .map(|i| Arc::new(Int32Array::from(vec![base + i, base + i + 10])) as ArrayRef)
            .collect::<Vec<_>>();
        let array = Arc::new(StructArray::new(fields.into(), arrays, None)) as ArrayRef;
        let mut field = Field::new(name, array.data_type().clone(), false);
        if packed {
            field = field.with_metadata(HashMap::from([("packed".into(), "true".into())]));
        }
        (field, array)
    };
    let (fields, arrays): (Vec<_>, Vec<_>) = [
        make_struct("s", 2, 100, false),
        make_struct("p", 2, 200, true),
        make_struct("q", 3, 300, true),
    ]
    .into_iter()
    .unzip();
    let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), arrays).unwrap();
    let fs = FsFixture::default();
    let written = write_lance_file(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fs,
        version,
        FileWriterOptions::default(),
    )
    .await;
    let scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let mut metadata = FileReader::read_all_metadata(&scheduler).await.unwrap();
    // Restore the flag v11 wrote while storing s.a and s.b separately.
    Arc::make_mut(&mut metadata.file_schema).fields[0]
        .metadata
        .insert("packed".into(), "1".into());
    let mapping = written
        .field_id_mapping
        .into_iter()
        .collect::<BTreeMap<_, _>>();
    let (schema, expected) = if columns.is_empty() {
        (metadata.file_schema.as_ref().clone(), batch.clone())
    } else {
        let schema = metadata.file_schema.project(columns).unwrap();
        let expected = batch
            .project_by_schema(&ArrowSchema::from(&schema))
            .unwrap();
        (schema, expected)
    };
    let projection =
        versions::reader_projection_from_field_ids(version, &schema, &mapping).unwrap();
    let reader = FileReader::try_open_with_file_metadata(
        Arc::new(crate::LanceEncodingsIo::new(scheduler)),
        (*fs.tmp_path).clone(),
        Some(projection),
        Arc::<DecoderPlugins>::default(),
        Arc::new(metadata),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let batches = reader
        .read_stream(
            ReadBatchParams::RangeFull,
            16,
            1,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let actual = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(actual.columns(), expected.columns());
}

/// In the v11 layout a packed struct is resolved by field id. A projection whose
/// packed parent has an id the file does not know must be rejected rather than
/// decoded by position, which would return `p.a` under the name `p.b`.
#[rstest]
#[tokio::test]
async fn test_project_packed_struct_with_unknown_id_after_historical_unpacked_struct(
    #[values(ConcreteFileVersion::V2_1, ConcreteFileVersion::V2_2)] version: ConcreteFileVersion,
) {
    let make_struct = |name: &str, base: i32, packed: bool| {
        let fields = ["a", "b"]
            .iter()
            .map(|name| Field::new(*name, DataType::Int32, false))
            .collect::<Vec<_>>();
        let arrays = (0..2)
            .map(|i| Arc::new(Int32Array::from(vec![base + i, base + i + 10])) as ArrayRef)
            .collect::<Vec<_>>();
        let array = Arc::new(StructArray::new(fields.into(), arrays, None)) as ArrayRef;
        let mut field = Field::new(name, array.data_type().clone(), false);
        if packed {
            field = field.with_metadata(HashMap::from([("packed".into(), "true".into())]));
        }
        (field, array)
    };
    let (fields, arrays): (Vec<_>, Vec<_>) =
        [make_struct("s", 100, false), make_struct("p", 200, true)]
            .into_iter()
            .unzip();
    let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), arrays).unwrap();
    let fs = FsFixture::default();
    let written = write_lance_file(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fs,
        version,
        FileWriterOptions::default(),
    )
    .await;
    let scheduler = fs
        .scheduler
        .open_file(&fs.tmp_path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let mut metadata = FileReader::read_all_metadata(&scheduler).await.unwrap();
    // Restore the flag v11 wrote while storing s.a and s.b separately.
    Arc::make_mut(&mut metadata.file_schema).fields[0]
        .metadata
        .insert("packed".into(), "1".into());
    let mut mapping = written
        .field_id_mapping
        .into_iter()
        .collect::<BTreeMap<_, _>>();
    let mut schema = metadata.file_schema.project(&["p.b"]).unwrap();
    // Keep the physical column of `p` but give the projected parent an id the
    // file does not have.
    let unknown_id = FieldId::from(schema.max_field_id().unwrap().get() + 100);
    let column = mapping[&schema.fields[0].id];
    mapping.insert(unknown_id, column);
    schema.fields[0].id = unknown_id;
    let projection =
        versions::reader_projection_from_field_ids(version, &schema, &mapping).unwrap();
    let opened = FileReader::try_open_with_file_metadata(
        Arc::new(crate::LanceEncodingsIo::new(scheduler)),
        (*fs.tmp_path).clone(),
        Some(projection),
        Arc::<DecoderPlugins>::default(),
        Arc::new(metadata),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await;
    let result = match opened {
        Err(err) => Err(err.to_string()),
        Ok(reader) => match reader
            .read_stream(
                ReadBatchParams::RangeFull,
                16,
                1,
                FilterExpression::no_filter(),
            )
            .await
        {
            Err(err) => Err(err.to_string()),
            Ok(stream) => stream
                .try_collect::<Vec<_>>()
                .await
                .map_err(|err| err.to_string()),
        },
    };
    let err = result.expect_err("an unresolved packed struct must not decode by position");
    assert!(err.contains("packed struct 'p'"), "unexpected error: {err}");
}

/// A metadata-only rename keeps the ids and the order of a packed struct's
/// children. After swapping the names of `s.a` and `s.b`, `b` holds what was
/// written as `a` whether the read takes both children in order, only `b`, or
/// both in reverse order. With reassigned ids and unchanged names, the ids say
/// nothing about the file, so a reversed read matches the children by name.
///
/// Changing ids after the projection is built must not change which stored
/// child a projected child reads either: neither giving only the renamed
/// parent a new id, nor reassigning the ids of a projection of `s.b` (which
/// gives `b` the stored id of `a`) or of `s.b, s.a`. The same holds when the
/// schema is projected before the reader projection is built from it.
///
/// When the names and ids in the schema the projection is built from point to
/// different stored children, the read is an error rather than a guess:
/// swapping the names of `s.a` and `s.b` (keeping their ids) before building
/// the projection, and projecting the schema to `s.b` (or `s.b, s.a`) and
/// reassigning its ids (which gives `b` the stored id of `a`) record the same
/// name and id for different stored children. So do the same name swap
/// followed by a new id for the parent, and reassigned ids that overlap the
/// stored ones (`s`, `a` and `b` renumbered from 0, 1, 2 to 1, 2, 3 gives `a`
/// the stored id of `b`): a parent id other than the stored one does not tell
/// these apart.
#[rstest]
#[tokio::test]
async fn test_project_packed_struct_after_swapping_child_names(
    #[values(
        ConcreteFileVersion::V2_0,
        ConcreteFileVersion::V2_1,
        ConcreteFileVersion::V2_2,
        ConcreteFileVersion::V2_3
    )]
    version: ConcreteFileVersion,
    #[values(false, true)] is_blocking: bool,
    #[values(
        "swapped",
        "swapped_only_b",
        "swapped_reversed",
        "new_ids_reversed",
        "shifted_ids_only_a",
        "swapped_new_parent_id",
        "reassigned_only_b",
        "reassigned_reversed",
        "schema_first_only_b",
        "schema_first_reassigned_only_b",
        "schema_first_reassigned_reversed",
        "renamed_first",
        "renamed_first_only_b",
        "renamed_first_reversed",
        "renamed_first_new_parent_id",
        "renamed_first_new_parent_id_only_b",
        "renamed_first_new_parent_id_reversed"
    )]
    case: &str,
) {
    let children = vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ];
    let array = Arc::new(StructArray::new(
        children.into(),
        vec![
            Arc::new(Int32Array::from(vec![100, 101])) as ArrayRef,
            Arc::new(Int32Array::from(vec![200, 201])) as ArrayRef,
        ],
        None,
    )) as ArrayRef;
    let field = Field::new("s", array.data_type().clone(), false).with_metadata(HashMap::from([(
        "lance-encoding:packed".to_string(),
        "true".to_string(),
    )]));
    let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fs,
        version,
        FileWriterOptions::default(),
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
    let projection = if case == "new_ids_reversed" {
        let mut schema = reader.schema().as_ref().clone();
        schema
            .try_reassign_field_ids(Some(FieldId::from(100)))
            .unwrap();
        versions::reader_projection_from_column_names(version, &schema, &["s.b", "s.a"]).unwrap()
    } else if case == "reassigned_only_b" || case == "reassigned_reversed" {
        let columns: &[&str] = if case == "reassigned_only_b" {
            &["s.b"]
        } else {
            &["s.b", "s.a"]
        };
        let mut projection =
            versions::reader_projection_from_column_names(version, reader.schema(), columns)
                .unwrap();
        Arc::make_mut(&mut projection.schema)
            .try_reassign_field_ids(None)
            .unwrap();
        projection
    } else if let Some(variant) = case.strip_prefix("schema_first_") {
        // Project the schema first (optionally reassigning its ids) and only
        // then build the reader projection from it.
        let columns: &[&str] = if variant.ends_with("reversed") {
            &["s.b", "s.a"]
        } else {
            &["s.b"]
        };
        let mut schema = reader.schema().project(columns).unwrap();
        if variant.starts_with("reassigned") {
            schema.try_reassign_field_ids(None).unwrap();
        }
        versions::reader_projection_from_column_names(version, &schema, columns).unwrap()
    } else if let Some(variant) = case.strip_prefix("renamed_first") {
        // Swap the child names (keeping their ids) and only then build the
        // reader projection from the renamed schema.
        let mut schema = reader.schema().as_ref().clone();
        let fields = &mut schema.fields[0].children;
        fields[0].name = "b".into();
        fields[1].name = "a".into();
        let variant = match variant.strip_prefix("_new_parent_id") {
            Some(variant) => {
                let parent = &mut schema.fields[0];
                parent.id = FieldId::from(100);
                for child in &mut parent.children {
                    child.parent_id = parent.id;
                }
                variant
            }
            None => variant,
        };
        schema.validate().unwrap();
        let columns: &[&str] = match variant {
            "_only_b" => &["s.b"],
            "_reversed" => &["s.a", "s.b"],
            _ => &["s"],
        };
        versions::reader_projection_from_column_names(version, &schema, columns).unwrap()
    } else if case == "shifted_ids_only_a" {
        let mut schema = reader.schema().as_ref().clone();
        schema
            .try_reassign_field_ids(Some(FieldId::from(0)))
            .unwrap();
        versions::reader_projection_from_column_names(version, &schema, &["s.a"]).unwrap()
    } else {
        let mut projection =
            versions::reader_projection_from_column_names(version, reader.schema(), &["s"])
                .unwrap();
        let parent = &mut Arc::make_mut(&mut projection.schema).fields[0];
        if case == "swapped_new_parent_id" {
            parent.id = FieldId::from(100);
            for child in &mut parent.children {
                child.parent_id = parent.id;
            }
        }
        let fields = &mut parent.children;
        fields[0].name = "b".into();
        fields[1].name = "a".into();
        match case {
            "swapped_only_b" => fields.truncate(1),
            "swapped_reversed" => fields.reverse(),
            _ => {}
        }
        projection
    };
    let batches = if is_blocking {
        tokio::task::spawn_blocking(move || {
            reader
                .read_stream_projected_blocking(
                    ReadBatchParams::RangeFull,
                    16,
                    Some(projection),
                    FilterExpression::no_filter(),
                )
                .map_err(|err| err.to_string())
                .and_then(|stream| {
                    stream
                        .collect::<ArrowResult<Vec<_>>>()
                        .map_err(|err| err.to_string())
                })
        })
        .await
        .unwrap()
    } else {
        match reader
            .read_stream_projected(
                ReadBatchParams::RangeFull,
                16,
                1,
                projection,
                FilterExpression::no_filter(),
            )
            .await
        {
            Ok(stream) => stream
                .try_collect::<Vec<_>>()
                .await
                .map_err(|err| err.to_string()),
            Err(err) => Err(err.to_string()),
        }
    };
    if case.starts_with("renamed_first")
        || matches!(
            case,
            "shifted_ids_only_a"
                | "schema_first_reassigned_only_b"
                | "schema_first_reassigned_reversed"
        )
    {
        let err = batches.expect_err("an ambiguous packed struct child must not be read");
        assert!(
            err.contains("do not match the children stored"),
            "unexpected error: {err}"
        );
        return;
    }
    let batches = batches.unwrap();
    let actual = concat_batches(&batches[0].schema(), &batches).unwrap();
    let actual = actual.column(0).as_struct();
    let values = |name: &str| {
        actual
            .column_by_name(name)
            .unwrap()
            .as_primitive::<Int32Type>()
            .values()
            .to_vec()
    };
    let names = actual
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect::<Vec<_>>();
    match case {
        "swapped" | "swapped_new_parent_id" => {
            assert_eq!(names, ["b", "a"]);
            assert_eq!(values("b"), [100, 101]);
            assert_eq!(values("a"), [200, 201]);
        }
        "swapped_only_b" => {
            assert_eq!(names, ["b"]);
            assert_eq!(values("b"), [100, 101]);
        }
        "swapped_reversed" => {
            assert_eq!(names, ["a", "b"]);
            assert_eq!(values("b"), [100, 101]);
            assert_eq!(values("a"), [200, 201]);
        }
        "reassigned_only_b" | "schema_first_only_b" => {
            assert_eq!(names, ["b"]);
            assert_eq!(values("b"), [200, 201]);
        }
        _ => {
            assert_eq!(names, ["b", "a"]);
            assert_eq!(values("b"), [200, 201]);
            assert_eq!(values("a"), [100, 101]);
        }
    }
}

/// A projection of a whole packed struct built from column names needs no
/// projection after decoding, so byte-view reads accept it.
#[rstest]
#[tokio::test]
async fn test_byte_view_read_of_named_packed_struct_projection(
    #[values(
        ConcreteFileVersion::V2_1,
        ConcreteFileVersion::V2_2,
        ConcreteFileVersion::V2_3
    )]
    version: ConcreteFileVersion,
) {
    let children = vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ];
    let array = Arc::new(StructArray::new(
        children.into(),
        vec![
            Arc::new(Int32Array::from(vec![100, 101])) as ArrayRef,
            Arc::new(Int32Array::from(vec![200, 201])) as ArrayRef,
        ],
        None,
    )) as ArrayRef;
    let field = Field::new("s", array.data_type().clone(), false).with_metadata(HashMap::from([(
        "lance-encoding:packed".to_string(),
        "true".to_string(),
    )]));
    let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![array]).unwrap();
    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fs,
        version,
        FileWriterOptions::default(),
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
    let projection =
        versions::reader_projection_from_column_names(version, reader.schema(), &["s"]).unwrap();
    let batches = reader
        .read_stream_with_byte_views(
            ReadBatchParams::RangeFull,
            16,
            1,
            Some(projection),
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let actual = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(actual.columns(), batch.columns());
}
