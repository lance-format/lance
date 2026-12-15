// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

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
