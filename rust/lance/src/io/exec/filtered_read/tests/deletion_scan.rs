// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeSet;

use datafusion::prelude::{col, lit};
use lance_file::version::LanceFileVersion;
use lance_io::read_budget::ReadMemoryBudget;
use lance_table::io::deletion::write_deletion_file;

use super::*;
use crate::{dataset::builder::DatasetBuilder, session::Session};

#[tokio::test]
async fn exact_scan_ranges_and_imported_plans_with_deletions() {
    let dir = TempStrDir::default();
    let batch = arrow_array::record_batch!(("i", Int32, (0..16).collect::<Vec<_>>())).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 8,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.delete("i IN (2, 3, 7, 8, 10)").await.unwrap();
    let dataset = Arc::new(dataset);
    for explicit in [false, true] {
        let mut scan = dataset.scan();
        scan.batch_size(3).with_row_id().with_row_address();
        if explicit {
            scan.with_fragments(dataset.fragments().as_ref().clone());
        }
        scan.filter("i % 2 = 0").unwrap();
        scan.limit(Some(3), Some(1)).unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        assert_eq!(batch["i"].as_primitive::<Int32Type>().values(), &[4, 6, 12]);
        assert_eq!(
            batch[ROW_ID].as_primitive::<UInt64Type>().values(),
            &[4, 6, 12]
        );
        assert_eq!(
            batch[ROW_ADDR].as_primitive::<UInt64Type>().values(),
            &[4, 6, (1_u64 << 32) | 4]
        );
    }

    let mut scan = dataset.scan();
    scan.with_row_id().with_row_address().include_deleted_rows();
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 16);
    for row in 0..16 {
        let deleted = [2, 3, 7, 8, 10].contains(&row);
        assert_eq!(batch[ROW_ID].is_null(row), deleted);
        assert_eq!(batch[ROW_ADDR].is_null(row), deleted);
        assert_eq!(
            batch["i"].as_primitive::<Int32Type>().value(row),
            row as i32
        );
    }

    let mut full = RowAddrTreeMap::new();
    full.insert_fragment(0);
    let mut partial = RowAddrTreeMap::new();
    partial.insert_bitmap(0, RoaringBitmap::from_iter([1, 2, 4, 7]));
    for (rows, expected) in [(full, &[0_u64, 1, 4, 5, 6][..]), (partial, &[1, 4][..])] {
        let options = FilteredReadOptions::basic_full_read(&dataset).with_projection(
            dataset
                .empty_projection()
                .union_columns(["i"], OnMissing::Error)
                .unwrap()
                .with_row_addr(),
        );
        let plan = FilteredReadExec::try_new(dataset.clone(), options, None)
            .unwrap()
            .with_plan(FilteredReadPlan {
                rows,
                filters: HashMap::new(),
                scan_range_after_filter: None,
            })
            .await
            .unwrap();
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let schema = stream.schema();
        let output =
            concat_batches(&schema, &stream.try_collect::<Vec<_>>().await.unwrap()).unwrap();
        assert_eq!(
            output[ROW_ADDR].as_primitive::<UInt64Type>().values(),
            expected
        );
        assert!(
            output["i"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .map(|value| *value as u64)
                .eq(expected.iter().copied())
        );
    }
}

#[test]
fn test_trim_ranges() {
    let ranges = vec![0..10, 15..25, 30..40];

    assert_eq!(
        FilteredReadStream::trim_ranges(ranges.clone(), 0..25, &(0..10)),
        vec![0..10]
    );

    assert_eq!(
        FilteredReadStream::trim_ranges(ranges.clone(), 0..25, &(10..15)),
        vec![15..20]
    );

    assert_eq!(
        FilteredReadStream::trim_ranges(ranges.clone(), 0..25, &(15..20)),
        vec![20..25]
    );

    assert_eq!(
        FilteredReadStream::trim_ranges(ranges, 0..25, &(15..25)),
        vec![20..25, 30..35]
    );
}

#[test]
fn test_full_frag_range() {
    let dv = Arc::new(DeletionVector::Set(HashSet::from_iter([
        13, 52, 51, 51, 17,
    ])));
    let ranges = FilteredReadStream::full_frag_range(53, &Some(dv));
    let expected = vec![0..13, 14..17, 18..51];
    assert_eq!(ranges, expected);
}

const FRAGMENT_ROWS: i32 = 100;

fn is_deleted(value: i32) -> bool {
    let row = value % FRAGMENT_ROWS;
    match value / FRAGMENT_ROWS {
        0 => false,
        1 => row % 3 == 0,
        2 => row >= 50,
        // Deleted through its descriptor, see `scan_with_deletions_reads_live_rows`
        3 => true,
        _ => row < 10 || row == 42 || row == 99,
    }
}

/// Writes `fragments` fragments whose column `i` counts the rows of the table.
async fn write_counted(
    dir: &str,
    fragments: u32,
    version: LanceFileVersion,
    enable_stable_row_ids: bool,
) -> Dataset {
    let reader = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(
            RowCount::from(FRAGMENT_ROWS as u64),
            BatchCount::from(fragments),
        );
    let params = WriteParams {
        max_rows_per_file: FRAGMENT_ROWS as usize,
        data_storage_version: Some(version),
        enable_stable_row_ids,
        ..Default::default()
    };
    Dataset::write(reader, dir, Some(params)).await.unwrap()
}

/// Opens the table without anything cached, reading through its object store.
async fn open_cold(dir: &str, read_memory_limit: Option<u64>) -> Arc<Dataset> {
    let mut session = Session::default();
    if let Some(limit) = read_memory_limit {
        let budget = ReadMemoryBudget::new(limit)
            .with_min_unit_bytes(64)
            .unwrap();
        session = session.with_read_memory_budget(budget);
    }
    let dataset = DatasetBuilder::from_uri(format!("file-object-store://{dir}"))
        .with_session(Arc::new(session))
        .load()
        .await
        .unwrap();
    Arc::new(dataset)
}

/// A scan that stops early loads the deletions of the fragments it opened, not
/// those of the whole table.
#[rstest]
#[tokio::test]
async fn limited_scan_loads_deletions_of_opened_fragments(
    #[values(None, Some(1))] read_memory_limit: Option<u64>,
) {
    const FRAGMENTS: u32 = 40;
    let dir = TempStrDir::default();
    let mut dataset = write_counted(&dir, FRAGMENTS, LanceFileVersion::Stable, false).await;
    dataset.delete("i % 100 = 6").await.unwrap();
    let dataset = open_cold(&dir, read_memory_limit).await;
    assert!(
        dataset
            .fragments()
            .iter()
            .all(|fragment| fragment.deletion_file.is_some())
    );

    let mut scan = dataset.scan();
    scan.fragment_readahead(2).batch_readahead(1);
    scan.filter("i >= 5").unwrap();
    scan.limit(Some(3), None).unwrap();
    dataset.table_state.storage.io_stats_incremental();
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch["i"].as_primitive::<Int32Type>().values(), &[5, 7, 8]);

    let requests = dataset.table_state.storage.io_stats_incremental().requests;
    let loaded = requests
        .iter()
        .filter(|request| request.path.as_ref().contains("_deletions/"))
        .map(|request| &request.path)
        .collect::<HashSet<_>>();
    assert!(
        (1..=6).contains(&loaded.len()),
        "loaded {} of {FRAGMENTS} deletion files",
        loaded.len()
    );
}

/// Reads that load the deletions of each fragment as they open it return the
/// live rows, in the order of the fragments.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn scan_with_deletions_reads_live_rows(
    #[values(
        LanceFileVersion::V2_0,
        LanceFileVersion::V2_1,
        LanceFileVersion::V2_2,
        LanceFileVersion::V2_3
    )]
    version: LanceFileVersion,
    #[values(false, true)] stable_row_ids: bool,
    #[values(None, Some(1))] read_memory_limit: Option<u64>,
    #[values(1, 3)] partitions: usize,
) {
    let dir = TempStrDir::default();
    let mut dataset = write_counted(&dir, 5, version, stable_row_ids).await;
    dataset
        .delete(
            "(i >= 100 AND i < 200 AND i % 100 % 3 = 0) OR (i >= 250 AND i < 300) \
             OR (i >= 400 AND i < 410) OR i = 442 OR i = 499",
        )
        .await
        .unwrap();
    let dataset = open_cold(&dir, read_memory_limit).await;

    // Deletes remove a fragment without live rows from the manifest, but a
    // caller can still pass a descriptor of one.
    let mut fragments = dataset.fragments().as_ref().clone();
    fragments[3].deletion_file = write_deletion_file(
        &dataset.table_state.base,
        3,
        dataset.version().version,
        &DeletionVector::from_iter(0..FRAGMENT_ROWS as u32),
        &dataset.table_state.storage,
        0,
    )
    .await
    .unwrap();
    let mut reordered = fragments.iter().rev().cloned().collect::<Vec<_>>();
    reordered.push(fragments[1].clone());

    for fragments in [fragments, reordered] {
        let live = fragments
            .iter()
            .flat_map(|fragment| {
                let first = fragment.id as i32 * FRAGMENT_ROWS;
                first..first + FRAGMENT_ROWS
            })
            .filter(|value| !is_deleted(*value))
            .collect::<Vec<_>>();
        for (filter, range) in [
            (None, None),
            (Some((col("i") % lit(2)).eq(lit(0))), None),
            (Some((col("i") % lit(2)).eq(lit(0))), Some(3..120)),
        ] {
            let mut expected = live.clone();
            if filter.is_some() {
                expected.retain(|value| value % 2 == 0);
            }
            let mut options = FilteredReadOptions::basic_full_read(&dataset)
                .with_projection(dataset.full_projection().with_row_id().with_row_addr())
                .with_fragments(Arc::new(fragments.clone()))
                .with_batch_size(7)
                .with_filter(None, filter)
                .unwrap();
            if partitions > 1 {
                options = options
                    .with_threading_mode(FilteredReadThreadingMode::MultiplePartitions(partitions));
            }
            if let Some(range) = range {
                if partitions > 1 {
                    continue;
                }
                expected = expected[range.start as usize..range.end as usize].to_vec();
                options = options.with_scan_range_after_filter(range).unwrap();
            }
            let read = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
            let context = Arc::new(TaskContext::default());
            let batches = futures::future::try_join_all(
                (0..partitions)
                    .map(|partition| read.execute(partition, context.clone()).unwrap())
                    .map(|stream| stream.try_collect::<Vec<_>>()),
            )
            .await
            .unwrap()
            .concat();
            let output = concat_batches(&read.schema(), &batches).unwrap();
            let mut rows = itertools::izip!(
                output["i"].as_primitive::<Int32Type>().values(),
                output[ROW_ID].as_primitive::<UInt64Type>().values(),
                output[ROW_ADDR].as_primitive::<UInt64Type>().values(),
            )
            .map(|(value, id, address)| (*value, *id, *address))
            .collect::<Vec<_>>();
            let mut expected = expected
                .into_iter()
                .map(|value| {
                    let address = u64::from(RowAddress::new_from_parts(
                        (value / FRAGMENT_ROWS) as u32,
                        (value % FRAGMENT_ROWS) as u32,
                    ));
                    let id = if stable_row_ids {
                        value as u64
                    } else {
                        address
                    };
                    (value, id, address)
                })
                .collect::<Vec<_>>();
            if partitions > 1 {
                rows.sort_unstable();
                expected.sort_unstable();
            }
            assert_eq!(rows, expected);

            // The exported plan lists the live rows.
            let plan = read.get_or_create_plan(context).await.unwrap();
            let selected = plan.rows.row_addrs().unwrap().map(u64::from);
            let live = live
                .iter()
                .map(|value| (value / FRAGMENT_ROWS, value % FRAGMENT_ROWS))
                .map(|(fragment, row)| RowAddress::new_from_parts(fragment as u32, row as u32))
                .map(u64::from)
                .collect::<BTreeSet<_>>();
            assert!(selected.eq(live));
        }
    }
}

#[tokio::test]
async fn scan_of_indexed_fragments_without_index_reads_nothing() {
    let dataset = write_counted("memory://", 2, LanceFileVersion::Stable, false).await;
    let dataset = Arc::new(dataset);
    let options = FilteredReadOptions::basic_full_read(&dataset).with_only_indexed_fragments();
    let read = FilteredReadExec::try_new(dataset, options, None).unwrap();
    let batches = read
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
}
