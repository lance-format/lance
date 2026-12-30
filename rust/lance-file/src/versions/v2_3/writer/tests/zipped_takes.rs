// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use arrow_array::{RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use futures::{FutureExt, StreamExt, TryFutureExt, TryStreamExt, future::BoxFuture};
use lance_core::{Error, Result, cache::LanceCache};
use lance_encoding::{
    EncodingsIo,
    constants::{COMPRESSION_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY},
    decoder::{DecoderConfig, DecoderPlugins, FilterExpression},
};
use lance_io::storage::Path;
use lance_io::{
    ReadBatchParams,
    scheduler::{ScanScheduler, SchedulerConfig},
    storage::Storage,
};
use rstest::rstest;
use tokio::sync::Notify;

use crate::{
    io::LanceEncodingsIo,
    reader::{DEFAULT_READ_CHUNK_SIZE, FileReader, FileReaderOptions},
    writer::{FileWriterOptions, PAGE_BUFFER_ALIGNMENT},
};

use super::super::Writer;

async fn write_zipped_strings(
    store: &Storage,
    path: &Path,
    num_pages: usize,
    rows_per_page: usize,
    cluster_indices: bool,
) -> RecordBatch {
    let field = Field::new("text", DataType::Utf8, false).with_metadata(HashMap::from([
        (
            STRUCTURAL_ENCODING_META_KEY.into(),
            STRUCTURAL_ENCODING_FULLZIP.into(),
        ),
        (COMPRESSION_META_KEY.into(), "none".into()),
    ]));
    let strings = StringArray::from_iter_values(
        (0..num_pages * rows_per_page).map(|row| format!("{row:06}-{}", "v".repeat(25 + row % 13))),
    );
    let batch =
        RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![Arc::new(strings)]).unwrap();
    let mut writer = Writer::new_lazy(
        store.create(path).await.unwrap(),
        FileWriterOptions {
            data_cache_bytes: Some(1),
            ..Default::default()
        },
    );
    if !cluster_indices {
        // The same v2.3 grammar with indices next to their value buffers.
        writer.sink = writer.sink.with_page_buffer_tail(0);
    }
    for start in (0..batch.num_rows()).step_by(rows_per_page) {
        writer
            .write_batch(&batch.slice(start, rows_per_page))
            .await
            .unwrap();
    }
    writer.finish().await.unwrap();
    batch
}

async fn take_zipped_row(reader: &FileReader, row: usize) -> Result<RecordBatch> {
    let mut tasks = reader
        .read_tasks(
            ReadBatchParams::Indices(vec![row as u32].into()),
            1,
            None,
            FilterExpression::no_filter(),
        )
        .await?;
    let batch = tasks.next().await.unwrap().task.await?;
    assert!(tasks.next().await.is_none());
    Ok(batch)
}

fn read_ranges(store: &Storage, path: &Path) -> Vec<Range<u64>> {
    let stats = store.io_stats_incremental();
    let ranges = stats
        .requests
        .into_iter()
        .map(|request| {
            assert_eq!(request.method, "get_opts");
            assert_eq!(&request.path, path);
            request.range.unwrap()
        })
        .collect::<Vec<_>>();
    assert_eq!(stats.read_iops as usize, ranges.len());
    ranges
}

#[derive(Debug, PartialEq, Eq)]
enum ZippedReadCase {
    Clustered,
    Dispersed,
    OversizedIndex,
    Disabled,
    NoCache,
    TinyCache,
    LowReadBudget,
    SmallReadChunks,
    FullScan,
}

#[rstest]
#[case::clustered(ZippedReadCase::Clustered)]
#[case::dispersed(ZippedReadCase::Dispersed)]
#[case::oversized_index(ZippedReadCase::OversizedIndex)]
#[case::disabled(ZippedReadCase::Disabled)]
#[case::no_cache(ZippedReadCase::NoCache)]
#[case::tiny_cache(ZippedReadCase::TinyCache)]
#[case::low_read_budget(ZippedReadCase::LowReadBudget)]
#[case::small_read_chunks(ZippedReadCase::SmallReadChunks)]
#[case::full_scan(ZippedReadCase::FullScan)]
#[tokio::test]
async fn zipped_takes_read_only_index_and_value_ranges(#[case] case: ZippedReadCase) {
    let (num_pages, rows_per_page, num_takes) = match case {
        ZippedReadCase::Clustered => (200, 1024, 100),
        ZippedReadCase::OversizedIndex => (2, 4096, 2),
        _ => (24, 8, 2),
    };
    let (store, _) = Storage::from_uri("memory://").await.unwrap();
    let path = Path::from("zipped-takes.lance");
    let expected = write_zipped_strings(
        &store,
        &path,
        num_pages,
        rows_per_page,
        case != ZippedReadCase::Dispersed,
    )
    .await;
    let mut config = SchedulerConfig::default_for_testing();
    if case == ZippedReadCase::LowReadBudget {
        config.io_buffer_size_bytes = 256;
    }
    let scheduler = ScanScheduler::new(store.clone(), config);
    let size = store.size(&path).await.unwrap();
    let reader = store.open_range_reader(&path, Some(size)).await.unwrap();
    let file = scheduler.open_reader(reader.into()).with_block_size(0);
    let cache = match case {
        ZippedReadCase::NoCache => LanceCache::no_cache(),
        ZippedReadCase::TinyCache => LanceCache::with_capacity(4096),
        _ => LanceCache::with_capacity(16 * 1024 * 1024),
    };
    let options = FileReaderOptions {
        decoder_config: DecoderConfig {
            cache_repetition_index: case != ZippedReadCase::Disabled,
            ..Default::default()
        },
        read_chunk_size: if case == ZippedReadCase::SmallReadChunks {
            256
        } else {
            DEFAULT_READ_CHUNK_SIZE
        },
        ..Default::default()
    };
    let reader = FileReader::try_open(
        file.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &cache,
        options.clone(),
    )
    .await
    .unwrap();
    let metadata = reader.metadata();
    let pages = &metadata.column_infos[0].page_infos;
    assert_eq!(pages.len(), num_pages);
    let mut indices = Vec::with_capacity(num_pages);
    let mut data_offsets = Vec::with_capacity(num_pages);
    let mut payload_bytes = 0;
    let expect_dispersed = matches!(
        case,
        ZippedReadCase::Dispersed | ZippedReadCase::OversizedIndex
    );
    for page in pages.iter() {
        assert_eq!(page.num_rows as usize, rows_per_page);
        let &[(data_offset, data_size), (index_offset, index_size)] =
            page.buffer_offsets_and_sizes.as_ref()
        else {
            panic!("expected a zipped values buffer and a repetition index");
        };
        if expect_dispersed {
            assert_eq!(
                index_offset,
                (data_offset + data_size).next_multiple_of(PAGE_BUFFER_ALIGNMENT as u64)
            );
            assert_eq!(
                index_size > 16 * 1024,
                case == ZippedReadCase::OversizedIndex
            );
        }
        indices.push(index_offset..index_offset + index_size);
        data_offsets.push(data_offset);
        payload_bytes += data_size;
    }
    if !expect_dispersed {
        assert!(data_offsets.iter().all(|offset| *offset < indices[0].start));
        for indices in indices.windows(2) {
            assert_eq!(
                indices[0]
                    .end
                    .next_multiple_of(PAGE_BUFFER_ALIGNMENT as u64),
                indices[1].start
            );
        }
    }
    let block = indices[0].start..indices.last().unwrap().end;
    if case == ZippedReadCase::Clustered {
        // 1,024 rows plus the terminal offset at two bytes per entry.
        assert!(indices.iter().all(|index| index.end - index.start == 2050));
        assert_eq!(block.end - block.start, 422_338);
        assert!(payload_bytes < 10_000_000);
    }
    store.io_stats_incremental();
    if case == ZippedReadCase::FullScan {
        let batches = reader
            .read_tasks(
                ReadBatchParams::RangeFull,
                64,
                None,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .map(|task| task.task)
            .buffered(1)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let actual = arrow_select::concat::concat_batches(expected.schema_ref(), &batches).unwrap();
        assert_eq!(actual, expected);
        // With the zero coalescing gap, demand reads only the index ranges.
        // A speculative read would take the whole block, including padding.
        let mut index_reads = read_ranges(&store, &path)
            .into_iter()
            .filter(|range| range.start >= block.start)
            .collect::<Vec<_>>();
        index_reads.sort_unstable_by_key(|range| range.start);
        assert_eq!(index_reads, indices);
        return;
    }
    let strings = expected["text"]
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let payload_range = |page: usize, row_in_page: usize| {
        let first_row = page * rows_per_page;
        let row = first_row + row_in_page;
        // Uncompressed UTF-8 values have a four-byte length prefix.
        let start = data_offsets[page]
            + (strings.value_offsets()[row] - strings.value_offsets()[first_row]) as u64
            + 4 * row_in_page as u64;
        start..start + 4 + strings.value(row).len() as u64
    };

    let mut total_reads = 0;
    for take in 0..num_takes {
        let page = (101 + 97 * take) % num_pages;
        let row_in_page = (take + 1) % rows_per_page;
        let row = page * rows_per_page + row_in_page;
        // Like independent Dataset takes, reopen the reader against the
        // same file metadata and cache, with a fresh scheduler pool.
        let reopened;
        let current = if take == 0 {
            &reader
        } else {
            let io = Arc::new(
                LanceEncodingsIo::new(file.clone()).with_read_chunk_size(options.read_chunk_size),
            );
            reopened = FileReader::try_open_with_file_metadata(
                io,
                path.clone(),
                None,
                Arc::<DecoderPlugins>::default(),
                metadata.clone(),
                &cache,
                options.clone(),
            )
            .await
            .unwrap();
            &reopened
        };
        assert_eq!(
            take_zipped_row(current, row).await.unwrap(),
            expected.slice(row, 1)
        );
        let mut ranges = Vec::new();
        match case {
            ZippedReadCase::Clustered if take == 0 => ranges.push(block.clone()),
            ZippedReadCase::Clustered => (),
            // A one-row take reads too few rows to load an index this large,
            // so it reads the two entries around the row, as if uncached.
            ZippedReadCase::Disabled | ZippedReadCase::OversizedIndex => {
                let index = &indices[page];
                let width = (index.end - index.start) / (rows_per_page + 1) as u64;
                let start = index.start + row_in_page as u64 * width;
                ranges.push(start..start + 2 * width);
            }
            _ => ranges.push(indices[page].clone()),
        }
        ranges.push(payload_range(page, row_in_page));
        let actual = read_ranges(&store, &path);
        total_reads += actual.len();
        assert_eq!(actual, ranges, "take {take}, page {page}");
    }
    if case == ZippedReadCase::Clustered {
        assert_eq!(total_reads, 101);
        cache.clear().await;
        let row = 2 * rows_per_page + 1;
        assert_eq!(
            take_zipped_row(&reader, row).await.unwrap(),
            expected.slice(row, 1)
        );
        assert_eq!(
            read_ranges(&store, &path),
            [indices[2].clone(), payload_range(2, 1)]
        );
    }
}

/// Inject faults at the I/O boundary without changing the on-disk fixture.
#[derive(Debug)]
struct ClusterReadIo {
    inner: LanceEncodingsIo,
    block: Range<u64>,
    corrupt_index: Range<u64>,
    is_corrupt_at_storage: bool,
    attempts: AtomicUsize,
    started: Arc<Notify>,
    release: Arc<Notify>,
}

impl EncodingsIo for ClusterReadIo {
    fn max_single_prefetch_size(&self) -> Option<u64> {
        self.inner.max_single_prefetch_size()
    }

    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        if self.is_corrupt_at_storage
            && ranges.as_slice() == std::slice::from_ref(&self.corrupt_index)
        {
            return self
                .inner
                .submit_request(ranges, priority)
                .map_ok(|mut buffers| {
                    let mut index = buffers[0].to_vec();
                    index[..2].fill(u8::MAX);
                    buffers[0] = Bytes::from(index);
                    buffers
                })
                .boxed();
        }
        if ranges.as_slice() != std::slice::from_ref(&self.block) {
            return self.inner.submit_request(ranges, priority);
        }
        match self.attempts.fetch_add(1, Ordering::Relaxed) {
            0 => {
                return futures::future::ready(Err(Error::io("Injected index block read failure")))
                    .boxed();
            }
            1 => (),
            _ => {
                return futures::future::ready(Err(Error::io("Duplicate index block read")))
                    .boxed();
            }
        }
        let request = self.inner.submit_request(ranges, priority);
        let started = self.started.clone();
        let release = self.release.clone();
        let corrupt_index_start = (self.corrupt_index.start - self.block.start) as usize;
        async move {
            started.notify_one();
            release.notified().await;
            let mut buffers = request.await?;
            let mut block = buffers[0].to_vec();
            block[corrupt_index_start..corrupt_index_start + 2].fill(u8::MAX);
            buffers[0] = Bytes::from(block);
            Ok(buffers)
        }
        .boxed()
    }
}

#[rstest]
#[case::bad_prefetch_only(false)]
#[case::bad_stored_index(true)]
#[tokio::test]
async fn zipped_index_prefetch_retries_and_shares_reads_across_reopens(
    #[case] is_corrupt_at_storage: bool,
) {
    const ROWS_PER_PAGE: usize = 8;
    let (store, _) = Storage::from_uri("memory://").await.unwrap();
    let path = Path::from("zipped-prefetch-retry.lance");
    let expected = write_zipped_strings(&store, &path, 24, ROWS_PER_PAGE, true).await;
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::default_for_testing());
    let size = store.size(&path).await.unwrap();
    let reader = store.open_range_reader(&path, Some(size)).await.unwrap();
    let file = scheduler.open_reader(reader.into()).with_block_size(0);
    let metadata = Arc::new(FileReader::read_all_metadata(&file).await.unwrap());
    let pages = &metadata.column_infos[0].page_infos;
    let last = pages.last().unwrap().buffer_offsets_and_sizes[1];
    let corrupt_index = last.0..last.0 + last.1;
    let block = pages[0].buffer_offsets_and_sizes[1].0..corrupt_index.end;
    let io = Arc::new(ClusterReadIo {
        inner: LanceEncodingsIo::new(file),
        corrupt_index: corrupt_index.clone(),
        is_corrupt_at_storage,
        block: block.clone(),
        attempts: AtomicUsize::new(0),
        started: Arc::new(Notify::new()),
        release: Arc::new(Notify::new()),
    });
    let cache = LanceCache::with_capacity(16 * 1024 * 1024);
    let open = || {
        FileReader::try_open_with_file_metadata(
            io.clone(),
            path.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            metadata.clone(),
            &cache,
            FileReaderOptions {
                decoder_config: DecoderConfig {
                    cache_repetition_index: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
    };
    let reader = open().await.unwrap();
    let reopened = open().await.unwrap();
    store.io_stats_incremental();

    // A failed speculative read must fall back to the ordinary index read.
    assert_eq!(
        take_zipped_row(&reader, 1).await.unwrap(),
        expected.slice(1, 1)
    );
    assert_eq!(io.attempts.load(Ordering::Relaxed), 1);
    let first_index = pages[0].buffer_offsets_and_sizes[1];
    let fallback_ranges = read_ranges(&store, &path);
    assert_eq!(fallback_ranges.len(), 2);
    assert_eq!(
        fallback_ranges[0],
        first_index.0..first_index.0 + first_index.1
    );

    // Hold the retry in flight while a different pool requests another page.
    let first_row = 8 * ROWS_PER_PAGE + 1;
    let second_row = 13 * ROWS_PER_PAGE + 1;
    let first_take = tokio::spawn(async move {
        let result = take_zipped_row(&reader, first_row).await;
        (reader, result)
    });
    tokio::time::timeout(Duration::from_secs(5), io.started.notified())
        .await
        .unwrap();
    let second_take = take_zipped_row(&reopened, second_row);
    tokio::pin!(second_take);
    assert!(futures::poll!(&mut second_take).is_pending());
    io.release.notify_one();
    let (reader, first_result) = first_take.await.unwrap();
    assert_eq!(first_result.unwrap(), expected.slice(first_row, 1));
    assert_eq!(second_take.await.unwrap(), expected.slice(second_row, 1));
    assert_eq!(io.attempts.load(Ordering::Relaxed), 2);
    let ranges = read_ranges(&store, &path);
    assert_eq!(ranges.len(), 3);
    assert_eq!(ranges[0], block);

    // Reject the bad prefetched bytes and re-read the requested index before
    // deciding whether the stored page is corrupt.
    let bad_row = (pages.len() - 1) * ROWS_PER_PAGE + 1;
    let result = take_zipped_row(&reader, bad_row).await;
    let ranges = read_ranges(&store, &path);
    assert_eq!(ranges.first(), Some(&corrupt_index));
    if is_corrupt_at_storage {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(error.to_string().contains("repetition index offset"));
        assert_eq!(ranges, [corrupt_index]);
    } else {
        assert_eq!(result.unwrap(), expected.slice(bad_row, 1));
        assert_eq!(ranges.len(), 2);
        // The validated demand bytes replace the speculative entry for other pools.
        assert_eq!(
            take_zipped_row(&reopened, bad_row).await.unwrap(),
            expected.slice(bad_row, 1)
        );
        assert_eq!(read_ranges(&store, &path), [ranges[1].clone()]);
    }
    assert_eq!(io.attempts.load(Ordering::Relaxed), 2);
}

#[rstest]
#[case::quick(true)]
#[case::moka(false)]
#[tokio::test]
async fn test_blob_v2_mixed_direct_and_tile_take_through_chunked_io(#[case] use_quick: bool) {
    use arrow_array::{LargeBinaryArray, StructArray, UInt8Array, UInt32Array, UInt64Array};
    use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_V2_EXT_NAME};
    use lance_core::{
        cache::QuickCacheBackend,
        datatypes::{BLOB_V2_PREPARED_FIELDS, BlobKind},
    };

    // 40,960 rows x 16 B fixed-width Blob v2 descriptors = 640 KiB Buffer 0
    // (> 512 KiB small-page threshold so aligned 64 KiB tiling is active).
    const NUM_ROWS: usize = 40_960;
    let kind = Arc::new(UInt8Array::from(vec![BlobKind::Inline as u8; NUM_ROWS]));
    let data = Arc::new(LargeBinaryArray::from_iter_values(
        (0..NUM_ROWS).map(|i| vec![(i & 0xff) as u8; 1 + (i % 3)]),
    ));
    let uri = Arc::new(StringArray::from(vec![None::<&str>; NUM_ROWS]));
    let blob_id = Arc::new(UInt32Array::from(vec![None::<u32>; NUM_ROWS]));
    let blob_size = Arc::new(UInt64Array::from(vec![None::<u64>; NUM_ROWS]));
    let position = Arc::new(UInt64Array::from(vec![None::<u64>; NUM_ROWS]));
    let blob_struct = StructArray::try_new(
        BLOB_V2_PREPARED_FIELDS.clone(),
        vec![kind, data, uri, blob_id, blob_size, position],
        None,
    )
    .unwrap();
    let blob_field = Field::new(
        "blob",
        DataType::Struct(BLOB_V2_PREPARED_FIELDS.clone()),
        false,
    )
    .with_metadata(HashMap::from([(
        ARROW_EXT_NAME_KEY.to_string(),
        BLOB_V2_EXT_NAME.to_string(),
    )]));
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![blob_field])),
        vec![Arc::new(blob_struct)],
    )
    .unwrap();

    let store = Arc::new(Storage::memory());
    let path = Path::from("blob_v2_chunked_overlap.lance");
    let mut writer = Writer::new_lazy(
        store.create(&path).await.unwrap(),
        FileWriterOptions {
            data_cache_bytes: Some(16 * 1024 * 1024),
            ..Default::default()
        },
    );
    writer.write_batch(&batch).await.unwrap();
    writer.finish().await.unwrap();

    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::new(16 * 1024 * 1024));
    let size = store.size(&path).await.unwrap();
    let range_reader = store.open_range_reader(&path, Some(size)).await.unwrap();
    let file = scheduler.open_reader(range_reader.into());
    let cache = if use_quick {
        LanceCache::with_backend(Arc::new(QuickCacheBackend::with_capacity(16 * 1024 * 1024)))
    } else {
        LanceCache::with_capacity(16 * 1024 * 1024)
    };
    let options = FileReaderOptions {
        decoder_config: DecoderConfig {
            cache_repetition_index: true,
            ..Default::default()
        },
        // Match the 64 KiB tile width so the large direct range splits into
        // chunks that would misorder against an overlapping tile if unmerged.
        read_chunk_size: 64 * 1024,
        ..Default::default()
    };
    let reader = FileReader::try_open(
        file,
        None,
        Arc::<DecoderPlugins>::default(),
        &cache,
        options,
    )
    .await
    .unwrap();

    // Verify the file wrote a single 640 KiB fixed-width descriptor page.
    let pages = &reader.metadata().column_infos[0].page_infos;
    assert_eq!(pages.len(), 1);
    assert_eq!(
        pages[0].buffer_offsets_and_sizes[0].1,
        (NUM_ROWS * 16) as u64
    );

    // Collect reference descriptors via a full scan (which bypasses the tile
    // cache) so we assert exact equality across every descriptor field.
    let full_batches = reader
        .read_tasks(
            ReadBatchParams::RangeFull,
            NUM_ROWS as u32,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .map(|task| task.task)
        .buffered(1)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let full_descriptors =
        arrow_select::concat::concat_batches(&full_batches[0].schema(), &full_batches).unwrap();

    // Rows 2048..12284 -> bytes 32768..196544 (> 2 tiles, DirectRemote).
    // Row 12286        -> bytes 196576..196592 (expands to tile 131072..196608,
    //                     overlapping the direct range).
    let indices: Vec<u32> = (2048..12_284_u32).chain(std::iter::once(12_286)).collect();
    let indices_arr = UInt32Array::from(indices.clone());
    let expected_take =
        arrow_select::take::take_record_batch(&full_descriptors, &indices_arr).unwrap();

    let batches = reader
        .read_tasks(
            ReadBatchParams::Indices(indices.into()),
            NUM_ROWS as u32,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .map(|task| task.task)
        .buffered(1)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let result = arrow_select::concat::concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(result, expected_take);

    // Tile 2 (131072..196608) was cached during the merged read; re-taking row
    // 12286 must now hit RAM with zero I/O.
    store.io_stats_incremental();
    let warm = take_zipped_row(&reader, 12_286).await.unwrap();
    assert_eq!(warm, full_descriptors.slice(12_286, 1));
    assert!(
        read_ranges(&store, &path).is_empty(),
        "warm point read in tile 2 must not issue storage I/O"
    );
}
