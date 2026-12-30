// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[test]
fn vector_read_coalesces_nearby_matches_and_preserves_offsets() {
    let mut sparse = vec![0..1, 32..33, 1024..1026];
    assert!(FilteredReadStream::coalesce_vector_ranges(&mut sparse, 8, 128, None).is_none());
    assert_eq!(sparse, [0..1, 32..33, 1024..1026]);

    let last = u64::from(u32::MAX);
    let mut clustered = vec![65..66, 2..3, 17..19, last..last + 1];
    let selected =
        FilteredReadStream::coalesce_vector_ranges(&mut clustered, 8, 128, None).unwrap();
    assert_eq!(clustered, [2..19, 65..66, last..last + 1]);
    assert_eq!(
        selected.iter().collect::<Vec<_>>(),
        [2, 17, 18, 65, u32::MAX]
    );
}

#[test]
fn dispersed_vector_matches_stream_only_across_occupied_windows() {
    let distributed: Vec<_> = (10..640).step_by(100).map(|row| row..row + 1).collect();
    let mut ranges = distributed.clone();
    let selected =
        FilteredReadStream::coalesce_vector_ranges(&mut ranges, 8, 128, Some(640)).unwrap();
    assert_eq!(ranges, [10..611]);
    assert_eq!(
        selected.iter().collect::<Vec<_>>(),
        [10, 110, 210, 310, 410, 510, 610]
    );

    // The same hits are clustered at the start of a larger fragment.
    let mut ranges = distributed.clone();
    assert!(
        FilteredReadStream::coalesce_vector_ranges(&mut ranges, 8, 128, Some(65_536)).is_none()
    );
    assert_eq!(ranges, distributed);
    let mut sparse = vec![0..1, 200..201, 635..636];
    assert!(FilteredReadStream::coalesce_vector_ranges(&mut sparse, 8, 128, Some(640)).is_none());
}

#[test]
fn vector_offset_selection_handles_contiguous_gapped_and_nullable_addresses() {
    let selected = RoaringBitmap::from_iter([11, 13, u32::MAX]);
    let base = 7_u64 << 32;
    for offsets in [
        vec![Some(10), Some(11), Some(12), Some(13)],
        vec![Some(10), Some(13), Some(u32::MAX)],
        vec![Some(10), Some(12), Some(11), Some(13)],
        vec![None, Some(13)],
        vec![Some(u32::MAX - 1), Some(u32::MAX)],
        vec![],
    ] {
        let addresses = arrow_array::UInt64Array::from_iter(
            offsets.iter().map(|v| v.map(|row| base + u64::from(row))),
        );
        let actual = FilteredReadStream::vector_offset_mask(&addresses, &selected);
        let expected: Vec<_> = offsets
            .iter()
            .map(|v| v.map(|row| selected.contains(row)))
            .collect();
        assert_eq!(actual.iter().collect::<Vec<_>>(), expected);
    }
}

#[rstest]
#[case::single_outlier(8192, 1, 0, 1)]
#[case::mixed(8160, 1, 0, 32)]
#[case::cluster_after_outliers(8160, 1, 64, 0)]
#[case::cluster_between_outliers(8160, 1, 64, 64)]
#[case::two_clusters(8064, 2, 64, 64)]
#[case::four_clusters(8064, 4, 64, 64)]
#[case::ten_clusters(8064, 10, 64, 64)]
#[case::sixty_four_clusters(8064, 64, 64, 64)]
fn test_partial_fragment_ranges_with_distant_offset_and_few_deletions(
    #[case] clustered_rows: u32,
    #[case] run_count: u32,
    #[case] leading: u32,
    #[case] trailing: u32,
) {
    const PHYSICAL_ROWS: u32 = 10_000_000;
    let runs = (0..run_count).map(|index| {
        let start = (index + 1) * 100_000;
        let run_len = clustered_rows / run_count + u32::from(index < clustered_rows % run_count);
        start..start + run_len
    });
    let before = (0..leading).map(|index| index * 2);
    let after = (0..trailing).map(|index| 9_000_000 + index * 2);
    let mut requested: RoaringBitmap = before
        .clone()
        .chain(runs.clone().flatten())
        .chain(after.clone())
        .collect();
    requested.insert(PHYSICAL_ROWS);
    let first = runs.clone().next().unwrap();
    let deleted_offset = first.start + (first.end - first.start) / 2;
    let deleted = DeletionVector::Set(HashSet::from([deleted_offset]));

    let ranges = RowStreamRead::partial_fragment_ranges(
        &requested,
        u64::from(PHYSICAL_ROWS),
        Some(&deleted),
    );

    let expected = before
        .map(|offset| offset..offset + 1)
        .chain([first.start..deleted_offset, deleted_offset + 1..first.end])
        .chain(runs.skip(1))
        .chain(after.map(|offset| offset..offset + 1))
        .map(|range| u64::from(range.start)..u64::from(range.end))
        .collect::<Vec<_>>();
    assert_eq!(ranges, expected);
}

#[test]
fn test_partial_fragment_ranges_split_short_and_long_runs() {
    let requested: RoaringBitmap = [1, 2, 5, 7, 8, 10]
        .into_iter()
        .chain(100..500)
        .chain([u32::MAX - 1, u32::MAX])
        .collect();
    let deleted = DeletionVector::Set(HashSet::from([0, 2, 4, 7, 10, 100, 499, u32::MAX]));

    let ranges =
        RowStreamRead::partial_fragment_ranges(&requested, u64::from(u32::MAX) + 1, Some(&deleted));

    assert_eq!(
        ranges,
        vec![
            1..2,
            5..6,
            8..9,
            101..499,
            u64::from(u32::MAX - 1)..u64::from(u32::MAX),
        ]
    );
}

fn assert_partial_fragment_ranges(
    requested: &RoaringBitmap,
    physical_rows: u32,
    deleted: &DeletionVector,
) {
    let mut expected: Vec<Range<u64>> = Vec::new();
    for offset in requested.iter() {
        if offset >= physical_rows || deleted.contains(offset) {
            continue;
        }
        let start = u64::from(offset);
        if let Some(last) = expected.last_mut().filter(|range| range.end == start) {
            last.end += 1;
        } else {
            expected.push(start..start + 1);
        }
    }

    assert_eq!(
        RowStreamRead::partial_fragment_ranges(requested, u64::from(physical_rows), Some(deleted)),
        expected
    );
}

#[rstest]
#[case::dense_run(128, None, false)]
#[case::short_run(8191, Some(900_000_001), false)]
#[case::long_run(65_536, Some(900_000_001), false)]
#[case::scattered_survivors(8191, Some(900_000_001), true)]
fn test_partial_fragment_ranges_with_dispersed_bitmap_deletions(
    #[case] run_len: u32,
    #[case] distant: Option<u32>,
    #[case] delete_alternating: bool,
) {
    const PHYSICAL_ROWS: u32 = 1_000_000_000;
    let requested: RoaringBitmap = (0..run_len).chain(distant).chain([PHYSICAL_ROWS]).collect();
    let mut bitmap: RoaringBitmap = if delete_alternating {
        (0..run_len).step_by(2).collect()
    } else {
        RoaringBitmap::from_iter([run_len / 2])
    };
    bitmap.extend((0..(6000 - bitmap.len()) as u32).map(|index| 100_000 + index * 166_000));
    assert_eq!(bitmap.len(), 6000);
    assert_partial_fragment_ranges(&requested, PHYSICAL_ROWS, &DeletionVector::Bitmap(bitmap));
}

#[rstest]
#[case::outside_request((100_000..102_048).collect())]
#[case::alternating_in_request((0..4096).step_by(2).collect())]
fn test_partial_fragment_ranges_with_large_deletion_set(
    #[case] offsets: HashSet<u32>,
    #[values(false, true)] include_distant: bool,
) {
    let requested: RoaringBitmap = if include_distant {
        (0..8191).chain([500_000]).collect()
    } else {
        let dense: RoaringBitmap = (0..4096).collect();
        assert_eq!(dense.statistics().n_array_containers, 1);
        dense
    };
    assert_eq!(offsets.len(), 2048);
    assert_partial_fragment_ranges(&requested, 1_000_000, &DeletionVector::Set(offsets));
}

#[rstest]
#[case::short_runs(0)]
#[case::one_above_array_limit(453)]
#[case::at_array_limit(454)]
fn test_partial_fragment_ranges_with_bitset_and_set_deletions(#[case] extra_deletions: u32) {
    let requested: RoaringBitmap = (0..910).flat_map(|run| run * 10..run * 10 + 9).collect();
    assert_eq!(requested.len(), 8190);
    assert_eq!(requested.statistics().n_bitset_containers, 1);
    let offsets = (0..910)
        .flat_map(|run| run * 10..run * 10 + 4)
        .chain((0..extra_deletions).map(|run| run * 10 + 4))
        .collect();

    assert_partial_fragment_ranges(&requested, 1_000_000, &DeletionVector::Set(offsets));
}

#[rstest]
#[case::unpadded(0..0)]
#[case::padding_in_bitset(11_000..12_000)]
#[case::padding_in_other_container(100_000..101_000)]
fn test_partial_fragment_ranges_with_set_deletions_outside_bitset_span(
    #[case] padding: Range<u32>,
) {
    let requested: RoaringBitmap = (0..10_920).filter(|offset| offset % 12 < 9).collect();
    assert_eq!(requested.len(), 8190);
    assert_eq!(requested.statistics().n_bitset_containers, 1);
    let offsets = (0..10_920).step_by(3).chain(padding).collect();

    assert_partial_fragment_ranges(&requested, 1_000_000, &DeletionVector::Set(offsets));
}

#[test]
fn test_partial_fragment_ranges_with_bitmap_deletions_and_array_runs() {
    let runs = (0..16u32).map(|index| {
        let start = index * (1 << 20);
        start..start + 4096
    });
    let requested: RoaringBitmap = runs.flatten().collect();
    let layout = requested.statistics();
    assert_eq!(requested.len(), 65_536);
    assert_eq!(layout.n_containers, 16);
    assert_eq!(layout.n_array_containers, 16);

    let deleted: RoaringBitmap = (2048..8048).collect();
    let expected: RoaringBitmap = requested
        .iter()
        .filter(|&offset| !deleted.contains(offset))
        .collect();
    let ranges = RowStreamRead::partial_fragment_ranges(
        &requested,
        1 << 24,
        Some(&DeletionVector::Bitmap(deleted)),
    );

    assert_eq!(ranges, bitmap_to_ranges(&expected));
}

#[test]
fn test_trim_ranges_by_offset() {
    // Test case 1: No skip, take all
    let mut ranges = vec![0..10, 20..30, 40..50];
    let expected = ranges.clone();
    FilteredReadStream::trim_ranges_by_offset(&mut ranges, 0, 100);
    assert_eq!(ranges, expected);

    // Test case 2: Skip some, take all remaining
    let mut ranges = vec![0..10, 20..30, 40..50];
    FilteredReadStream::trim_ranges_by_offset(&mut ranges, 5, 100);
    assert_eq!(ranges, vec![5..10, 20..30, 40..50]);

    // Test case 3: Skip first range entirely
    let mut ranges = vec![0..10, 20..30, 40..50];
    FilteredReadStream::trim_ranges_by_offset(&mut ranges, 10, 100);
    assert_eq!(ranges, vec![20..30, 40..50]);

    // Test case 4: Skip into second range
    let mut ranges = vec![0..10, 20..30, 40..50];
    FilteredReadStream::trim_ranges_by_offset(&mut ranges, 15, 100);
    assert_eq!(ranges, vec![25..30, 40..50]);

    // Test case 5: Take limited rows
    let mut ranges = vec![0..10, 20..30, 40..50];
    FilteredReadStream::trim_ranges_by_offset(&mut ranges, 0, 15);
    assert_eq!(ranges, vec![0..10, 20..25]);

    // Test case 6: Skip and take limited
    let mut ranges = vec![0..10, 20..30, 40..50];
    FilteredReadStream::trim_ranges_by_offset(&mut ranges, 5, 10);
    assert_eq!(ranges, vec![5..10, 20..25]);

    // Test case 7: Skip all
    let mut ranges = vec![0..10, 20..30, 40..50];
    FilteredReadStream::trim_ranges_by_offset(&mut ranges, 100, 10);
    assert_eq!(ranges, vec![]);

    // Test case 8: Take 0
    let mut ranges = vec![0..10, 20..30, 40..50];
    FilteredReadStream::trim_ranges_by_offset(&mut ranges, 0, 0);
    assert_eq!(ranges, vec![]);
}

#[tokio::test]
async fn test_with_fetch_limit_pushdown() {
    // Test that with_fetch() properly updates scan ranges for limit pushdown
    let fixture = Arc::new(TestFixture::new().await);
    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    // Case 1: No filter, no existing scan_range - should set scan_range_before_filter
    {
        let plan = fixture.make_plan(base_options.clone()).await;
        assert_eq!(plan.options().scan_range_before_filter, None);
        assert_eq!(plan.fetch(), None);
        let new_plan = plan.with_fetch(Some(100)).unwrap();
        let new_plan = new_plan.downcast_ref::<FilteredReadExec>().unwrap();
        assert_eq!(new_plan.options().scan_range_before_filter, Some(0..100));
        assert_eq!(new_plan.fetch(), Some(100));
    }

    // Case 2: No filter with existing scan_range_before_filter - should reject (return None)
    {
        let options = base_options
            .clone()
            .with_scan_range_before_filter(50..200)
            .unwrap();
        let plan = fixture.make_plan(options).await;
        assert_eq!(plan.options().scan_range_before_filter, Some(50..200));
        assert_eq!(plan.fetch(), Some(150));

        // Should return None because scan_range_before_filter already exists
        let result = plan.with_fetch(Some(80));
        assert!(result.is_none());
    }

    // Case 3: With filter, no existing scan_range_after_filter - should set scan_range_after_filter
    {
        let filter_plan = fixture.filter_plan("fully_indexed < 200", false).await;
        let options = base_options.clone().with_filter_plan(filter_plan);
        let plan = fixture.make_plan(options).await;
        assert_eq!(plan.options().scan_range_after_filter, None);
        assert_eq!(plan.fetch(), None);
        let new_plan = plan.with_fetch(Some(50)).unwrap();
        let new_plan = new_plan.downcast_ref::<FilteredReadExec>().unwrap();
        assert_eq!(new_plan.options().scan_range_after_filter, Some(0..50));
        assert_eq!(new_plan.fetch(), Some(50));
    }

    // Case 4: With filter and existing scan_range_after_filter - should reject (return None)
    {
        let filter_plan = fixture.filter_plan("fully_indexed < 200", false).await;
        let options = base_options
            .clone()
            .with_filter_plan(filter_plan)
            .with_scan_range_after_filter(100..300)
            .unwrap();
        let plan = fixture.make_plan(options).await;
        assert_eq!(plan.options().scan_range_after_filter, Some(100..300));

        // Should return None because scan_range_after_filter already exists
        let result = plan.with_fetch(Some(50));
        assert!(result.is_none());
    }

    // Case 5: Multiple partitions mode - with_fetch should reject pushdown
    {
        let mut options = base_options.clone();
        options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(4);
        let filter_plan = fixture.filter_plan("fully_indexed < 200", false).await;
        options = options.with_filter_plan(filter_plan);
        let plan = fixture.make_plan(options).await;
        let result = plan.with_fetch(Some(100));
        assert!(result.is_none());
    }

    // Case 6: None limit value - should be rejected
    {
        let plan = fixture.make_plan(base_options.clone()).await;
        let result = plan.with_fetch(None);
        assert!(result.is_none());
    }

    // Case 7: index_input present with no filter (the external-row-mask
    // plain-scan shape) - with_fetch must reject before-filter pushdown, since
    // the index_input selects the rows and a raw before-filter range would trim
    // scan positions before that selection.
    {
        // Build a real scalar-index input, then attach it to options that carry
        // no filter of their own.
        let index_filter_plan = fixture.filter_plan("fully_indexed < 200", false).await;
        let index_input = fixture
            .index_input(&base_options.clone().with_filter_plan(index_filter_plan))
            .await;
        assert!(index_input.is_some(), "expected a scalar-index input");

        let plan =
            FilteredReadExec::try_new(fixture.dataset.clone(), base_options.clone(), index_input)
                .unwrap();
        assert!(plan.index_input().is_some());
        assert!(plan.options().full_filter.is_none() && plan.options().refine_filter.is_none());

        let result = plan.with_fetch(Some(100));
        assert!(
            result.is_none(),
            "with_fetch must reject before-filter pushdown when index_input is present"
        );
    }
}

#[tokio::test]
async fn test_with_fetch_limit_after_scalar_index_refine_filter() {
    let fixture = Arc::new(TestFixture::new().await);
    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);
    let filter_plan = fixture
        .filter_plan("fully_indexed < 50 AND not_indexed >= 10", true)
        .await;
    let options = base_options.with_filter_plan(filter_plan);
    let plan = fixture.make_plan(options).await;

    assert!(plan.index_input().is_some());
    assert!(plan.options().refine_filter.is_some());

    let limited_plan = plan.with_fetch(Some(10)).unwrap();
    let limited_plan = limited_plan.downcast_ref::<FilteredReadExec>().unwrap();
    assert_eq!(limited_plan.options().scan_range_after_filter, Some(0..10));

    let stream = limited_plan
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let actual_values = get_fully_indexed_values(batches).await;
    assert_eq!(actual_values, (10..20).collect::<Vec<_>>());
}

/// Refine-only options must not expose an exact unfiltered row count that
/// DataFusion could fold into `COUNT(*)`.
#[tokio::test]
async fn a_refine_filter_alone_leaves_the_row_count_inexact() {
    let fixture = Arc::new(TestFixture::new().await);
    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    let unfiltered = fixture.make_plan(base_options.clone()).await;
    let Precision::Exact(rows) = StatisticsContext::new()
        .compute(&unfiltered, &StatisticsArgs::new())
        .unwrap()
        .num_rows
    else {
        panic!("a read with nothing selecting rows knows how many it returns");
    };

    // Public fields can bypass the pairing check in `with_filter` and the
    // proto decoder.
    let filter_plan = fixture.filter_plan("fully_indexed < 50", false).await;
    let mut options = base_options;
    options.refine_filter = filter_plan.full_expr.clone();
    assert!(options.full_filter.is_none());
    let plan = fixture.make_plan(options).await;
    assert!(
        plan.input.row_set_plan().is_none(),
        "the refine filter has to be the only thing selecting rows here"
    );

    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    assert_eq!(stats.num_rows, Precision::Inexact(rows));
}

/// An inverted range is rejected where it is set, and cannot wrap the
/// subtraction that turns an after-filter range into a row cap.
#[tokio::test]
async fn an_inverted_scan_range_is_rejected_not_wrapped() {
    let fixture = Arc::new(TestFixture::new().await);
    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);
    // Built field by field because clippy rejects the literal form.
    let inverted = Range {
        start: 100u64,
        end: 50,
    };

    for result in [
        base_options
            .clone()
            .with_scan_range_before_filter(inverted.clone()),
        base_options
            .clone()
            .with_scan_range_after_filter(inverted.clone()),
    ] {
        let error = result.expect_err("an inverted range is not a window over any rows");
        assert!(matches!(error, Error::InvalidInput { .. }));
        let message = error.to_string();
        assert!(
            message.contains("(100)") && message.contains("(50)"),
            "the error should name both bounds, got: {message}"
        );
    }

    // The field is public, so the statistics have to hold without the setter.
    // A filter exercises the separate after-filter subtraction, which must
    // saturate even when validation was bypassed.
    let filter_plan = fixture.filter_plan("fully_indexed < 50", false).await;
    let mut options = base_options.with_filter_plan(filter_plan);
    options.scan_range_after_filter = Some(inverted);
    let plan = fixture.make_plan(options).await;

    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    assert_eq!(stats.num_rows, Precision::Inexact(0));
}

#[tokio::test]
async fn test_limit_pushdown_comprehensive() {
    let fixture = Arc::new(TestFixture::new().await);
    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    // Test 1: No index with limit - should pushdown to scan_range_before_filter
    let options = base_options
        .clone()
        .with_scan_range_before_filter(0..100)
        .unwrap();
    let plan = fixture.make_plan(options.clone()).await;
    assert_eq!(plan.options().scan_range_before_filter, Some(0..100));
    assert_eq!(plan.options().scan_range_after_filter, None);
    test_scan_range(&fixture, options, (0..100).collect(), "No index with limit").await;

    // Test 2: Exact match index with limit
    let filter_plan = fixture.filter_plan("fully_indexed < 50", false).await;
    let options = base_options
        .clone()
        .with_filter_plan(filter_plan)
        .with_scan_range_after_filter(0..25)
        .unwrap()
        .with_batch_size(10);
    let plan = fixture.make_plan(options.clone()).await;
    assert_eq!(plan.options().scan_range_after_filter, Some(0..25));
    assert_eq!(plan.options().scan_range_before_filter, None);
    test_scan_range(
        &fixture,
        options,
        (0..25).collect(),
        "Exact match index with limit",
    )
    .await;

    // Test 3: Regression test for batch boundary bug
    let filter_plan = fixture.filter_plan("not_indexed >= 0", false).await;
    let options = base_options
        .with_filter_plan(filter_plan)
        .with_scan_range_after_filter(0..250)
        .unwrap()
        .with_batch_size(50);
    let expected_values: Vec<u32> = (0..100).chain(250..400).take(250).collect();
    test_scan_range(
        &fixture,
        options,
        expected_values,
        "Batch boundary regression",
    )
    .await;
}

/// Helper to extract fully_indexed column values from batches
async fn get_fully_indexed_values(batches: Vec<RecordBatch>) -> Vec<u32> {
    batches
        .iter()
        .flat_map(|batch| {
            batch
                .column_by_name("fully_indexed")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::UInt32Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Helper to test scan range with expected values
async fn test_scan_range(
    fixture: &TestFixture,
    options: FilteredReadOptions,
    expected_values: Vec<u32>,
    test_description: &str,
) {
    let plan = fixture.make_plan(options).await;
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let actual_values = get_fully_indexed_values(batches).await;
    assert_eq!(
        actual_values, expected_values,
        "Failed test: {}",
        test_description
    );
}

/// Helper to compute expected values for scan range tests
/// Dataset layout: [0..100] deleted:[100..250] [250..400]
fn compute_range_values(range: Range<u64>) -> Vec<u32> {
    let mut result = Vec::new();
    for pos in range {
        if pos < 100 {
            result.push(pos as u32);
        } else if pos < 250 {
            // Positions 100-249 map to values 250-399
            result.push((250 + (pos - 100)) as u32);
        }
    }
    result
}

#[tokio::test]
async fn test_no_filter_scan_range_before_filter() {
    let fixture = Arc::new(TestFixture::new().await);
    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    // Test cases: (scan_range, description)
    let test_cases = vec![
        // Basic cases
        (0..50, "Limit from start"),
        (30..80, "Offset + limit"),
        (0..250, "Limit equals total rows"),
        (0..500, "Limit exceeds total rows"),
        // Edge cases
        (0..1, "Single row"),
        (99..100, "Last row of first fragment"),
        (100..101, "First row of second fragment (deleted area)"),
        (249..250, "Last available row"),
        // Fragment boundaries
        (0..100, "Entire first fragment"),
        (100..200, "Middle of dataset (deleted area)"),
        (50..150, "Across fragment boundary"),
        (90..110, "Around deletion boundary"),
        // Large offsets
        (200..250, "Large offset into second fragment"),
        (240..260, "Near end with overrun"),
        (300..400, "Beyond available data"),
        // Zero-width ranges
        (50..50, "Empty range in data"),
        (150..150, "Empty range in deleted area"),
        (400..400, "Empty range beyond data"),
    ];

    for (range, description) in test_cases {
        let options = base_options
            .clone()
            .with_scan_range_before_filter(range.clone())
            .unwrap();
        let expected = compute_range_values(range);
        test_scan_range(&fixture, options, expected, description).await;
    }
}

#[tokio::test]
async fn test_exact_match_filter_scan_range_after_filter() {
    let fixture = Arc::new(TestFixture::new().await);
    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    // Test cases: (filter, scan_range, expected_values, description)
    let test_cases = vec![
        // Basic limit tests with diverse ranges
        (
            "fully_indexed < 100",
            0..50,
            (0..50).collect(),
            "Limit < matches",
        ),
        (
            "fully_indexed < 100",
            20..50,
            (20..50).collect(),
            "Offset + limit within matches",
        ),
        (
            "fully_indexed < 100",
            0..100,
            (0..100).collect(),
            "Limit = matches",
        ),
        (
            "fully_indexed < 50",
            0..200,
            (0..50).collect(),
            "Limit > matches",
        ),
        ("fully_indexed < 100", 0..1, vec![0], "Single row"),
        (
            "fully_indexed < 100",
            99..100,
            vec![99],
            "Last matching row",
        ),
        (
            "fully_indexed < 100",
            5..15,
            (5..15).collect(),
            "Small window",
        ),
        (
            "fully_indexed < 100",
            90..110,
            (90..100).collect(),
            "Range beyond matches",
        ),
        (
            "fully_indexed < 100",
            45..55,
            (45..55).collect(),
            "Mid-range window",
        ),
        (
            "fully_indexed < 100",
            0..10000,
            (0..100).collect(),
            "Huge limit",
        ),
        // Range filter tests with more diverse ranges
        (
            "fully_indexed >= 50 AND fully_indexed < 80",
            0..20,
            (50..70).collect(),
            "Range filter with limit",
        ),
        (
            "fully_indexed >= 50 AND fully_indexed < 80",
            10..25,
            (60..75).collect(),
            "Range filter with offset+limit",
        ),
        (
            "fully_indexed >= 50 AND fully_indexed < 80",
            0..30,
            (50..80).collect(),
            "Range filter exact match",
        ),
        (
            "fully_indexed >= 50 AND fully_indexed < 80",
            0..100,
            (50..80).collect(),
            "Range filter limit exceeds",
        ),
        (
            "fully_indexed >= 50 AND fully_indexed < 80",
            0..5,
            (50..55).collect(),
            "First 5 rows",
        ),
        (
            "fully_indexed >= 50 AND fully_indexed < 80",
            25..30,
            (75..80).collect(),
            "Last 5 rows",
        ),
        (
            "fully_indexed >= 50 AND fully_indexed < 80",
            15..16,
            vec![65],
            "Single row middle",
        ),
        (
            "fully_indexed >= 50 AND fully_indexed < 80",
            2..8,
            (52..58).collect(),
            "Small offset window",
        ),
        (
            "fully_indexed >= 50 AND fully_indexed < 80",
            100..200,
            vec![],
            "Offset beyond data",
        ),
        // Boundary tests
        ("fully_indexed = 0", 0..10, vec![0], "Single value at start"),
        (
            "fully_indexed = 99",
            0..10,
            vec![99],
            "Single value at fragment end",
        ),
        (
            "fully_indexed = 250",
            0..10,
            vec![250],
            "Single value at second fragment start",
        ),
        (
            "fully_indexed = 399",
            0..10,
            vec![399],
            "Single value at dataset end",
        ),
        // Empty result tests
        (
            "fully_indexed = 150",
            0..10,
            vec![],
            "No match in deleted range",
        ),
        (
            "fully_indexed > 500",
            0..100,
            vec![],
            "No match beyond data",
        ),
        // Fragment boundary tests with diverse ranges
        (
            "fully_indexed > 200",
            0..100,
            (250..350).collect(),
            "Filter skips deleted fragment",
        ),
        (
            "fully_indexed >= 250",
            0..50,
            (250..300).collect(),
            "Start of second fragment",
        ),
        (
            "fully_indexed >= 350",
            0..100,
            (350..400).collect(),
            "End of second fragment",
        ),
        (
            "fully_indexed < 400",
            200..250,
            (350..400).collect(),
            "Large offset into second fragment",
        ),
        (
            "fully_indexed >= 250",
            0..1,
            vec![250],
            "First row second fragment",
        ),
        (
            "fully_indexed >= 250",
            149..150,
            vec![399],
            "Last row second fragment",
        ),
        (
            "fully_indexed >= 250",
            10..20,
            (260..270).collect(),
            "Small window in second",
        ),
        (
            "fully_indexed >= 250",
            75..100,
            (325..350).collect(),
            "Middle of second fragment",
        ),
        (
            "fully_indexed >= 250",
            100..200,
            (350..400).collect(),
            "End portion of second",
        ),
        (
            "fully_indexed >= 300",
            25..75,
            (325..375).collect(),
            "Mid to late second fragment",
        ),
        // Complex filters with various ranges
        (
            "fully_indexed IN (5, 15, 25, 35, 45)",
            0..10,
            vec![5, 15, 25, 35, 45],
            "IN clause all",
        ),
        (
            "fully_indexed IN (5, 15, 25, 35, 45)",
            0..3,
            vec![5, 15, 25],
            "IN clause first 3",
        ),
        (
            "fully_indexed IN (5, 15, 25, 35, 45)",
            2..4,
            vec![25, 35],
            "IN clause middle 2",
        ),
        (
            "fully_indexed IN (5, 15, 25, 35, 45)",
            1..5,
            vec![15, 25, 35, 45],
            "IN clause skip first",
        ),
        (
            "fully_indexed % 10 = 0",
            0..15,
            vec![
                0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 250, 260, 270, 280, 290,
            ],
            "Modulo all",
        ),
        (
            "fully_indexed % 10 = 0",
            0..3,
            vec![0, 10, 20],
            "Modulo first 3",
        ),
        (
            "fully_indexed % 10 = 0",
            5..10,
            vec![50, 60, 70, 80, 90],
            "Modulo middle range",
        ),
        (
            "fully_indexed % 10 = 0",
            8..12,
            vec![80, 90, 250, 260],
            "Modulo cross fragment",
        ),
        (
            "fully_indexed % 10 = 0",
            10..15,
            vec![250, 260, 270, 280, 290],
            "Modulo second fragment",
        ),
        (
            "fully_indexed >= 80 AND fully_indexed <= 280",
            0..50,
            vec![
                80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99,
                250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265,
                266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279,
            ],
            "Cross-fragment full",
        ),
        (
            "fully_indexed >= 80 AND fully_indexed <= 280",
            0..10,
            (80..90).collect(),
            "Cross-fragment first 10",
        ),
        (
            "fully_indexed >= 80 AND fully_indexed <= 280",
            15..25,
            vec![95, 96, 97, 98, 99, 250, 251, 252, 253, 254],
            "Cross-fragment boundary",
        ),
        (
            "fully_indexed >= 80 AND fully_indexed <= 280",
            20..40,
            (250..270).collect(),
            "Cross-fragment second only",
        ),
        (
            "fully_indexed >= 80 AND fully_indexed <= 280",
            18..22,
            vec![98, 99, 250, 251],
            "Cross-fragment exact boundary",
        ),
        // Edge cases
        ("fully_indexed < 400", 0..0, vec![], "Zero-width range"),
        (
            "fully_indexed >= 0",
            1000..2000,
            vec![],
            "Huge offset beyond data",
        ),
        (
            "fully_indexed BETWEEN 95 AND 255",
            3..8,
            vec![98, 99, 250, 251, 252],
            "BETWEEN crossing deletion",
        ),
    ];

    for (filter_expr, range, expected, description) in test_cases {
        let filter_plan = fixture.filter_plan(filter_expr, false).await;
        let options = base_options
            .clone()
            .with_filter_plan(filter_plan)
            .with_scan_range_after_filter(range)
            .unwrap();
        test_scan_range(&fixture, options, expected, description).await;
    }
}

#[tokio::test]
async fn test_at_least_match_filter_scan_range_after_filter() {
    let fixture = Arc::new(TestFixture::new().await);
    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    struct TestCase {
        filter: &'static str,
        scan_range: Range<u64>,
        validate: Box<dyn Fn(Vec<u32>)>,
    }

    let test_cases = vec![
        TestCase {
            filter: "recheck_idx = 'cat'",
            scan_range: 0..30,
            validate: Box::new(|values| {
                assert!(values.len() <= 30, "Should have at most 30 rows");
                for val in &values {
                    assert_eq!(*val % 3, 0, "Values should be multiples of 3");
                }
            }),
        },
        TestCase {
            filter: "recheck_idx = 'cat'",
            scan_range: 10..40,
            validate: Box::new(|values| {
                assert!(values.len() <= 30, "Should have at most 30 rows");
                assert!(
                    values[0] > 0,
                    "Should have skipped initial matches due to offset"
                );
                for val in &values {
                    assert_eq!(*val % 3, 0, "Values should be multiples of 3");
                }
            }),
        },
        TestCase {
            filter: "recheck_idx = 'cat' AND fully_indexed < 100",
            scan_range: 0..20,
            validate: Box::new(|values| {
                assert!(values.len() <= 20, "Should have at most 20 rows");
                for val in &values {
                    assert!(*val < 100, "Values should be < 100");
                    assert_eq!(*val % 3, 0, "Values should be multiples of 3");
                }
            }),
        },
    ];

    for test_case in test_cases {
        let filter_plan = fixture.filter_plan(test_case.filter, false).await;
        let options = base_options
            .clone()
            .with_filter_plan(filter_plan)
            .with_scan_range_after_filter(test_case.scan_range)
            .unwrap();

        let plan = fixture.make_plan(options).await;
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let values = get_fully_indexed_values(batches).await;
        (test_case.validate)(values);
    }
}

#[tokio::test]
async fn test_edge_cases_limit_pushdown() {
    let fixture = Arc::new(TestFixture::new().await);
    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    // Test 5.1: Batch boundary test (regression for original bug)
    let filter_plan = fixture.filter_plan("not_indexed >= 0", false).await;
    let options = base_options
        .clone()
        .with_filter_plan(filter_plan)
        .with_scan_range_after_filter(0..250)
        .unwrap()
        .with_batch_size(24);
    let plan = fixture.make_plan(options).await;
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 250);

    // Test 5.2: Empty result set
    let filter_plan = fixture.filter_plan("fully_indexed < 0", false).await;
    let options = base_options
        .clone()
        .with_filter_plan(filter_plan)
        .with_scan_range_after_filter(0..100)
        .unwrap();
    let plan = fixture.make_plan(options).await;
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let num_rows = stream
        .map_ok(|batch| batch.num_rows())
        .try_fold(0, |acc, val| std::future::ready(Ok(acc + val)))
        .await
        .unwrap();
    assert_eq!(num_rows, 0);

    // Test 5.3: Offset + Limit combination
    let options = base_options
        .clone()
        .with_scan_range_before_filter(100..150)
        .unwrap();
    let plan = fixture.make_plan(options).await;
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 50);

    // Due to fragment deletion, rows 100-199 don't exist
    // Row offset 100 starts at fragment 2 which has values 250+
    let all_values: Vec<u32> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column_by_name("fully_indexed")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::UInt32Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
                .collect::<Vec<_>>()
        })
        .collect();
    let expected: Vec<u32> = (250..300).collect();
    assert_eq!(all_values, expected);
}

#[tokio::test]
async fn test_metrics_with_limit_partial_fragment() {
    let fixture = TestFixture::new().await;
    let options = FilteredReadOptions::basic_full_read(&fixture.dataset).with_batch_size(10);
    let filtered_read =
        Arc::new(FilteredReadExec::try_new(fixture.dataset.clone(), options, None).unwrap());

    let batches = filtered_read
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .take(3)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 30);

    // Check metrics reflect partial fragment read
    let metrics = filtered_read.metrics().unwrap();

    // Should show approximately 30 rows scanned (might be slightly more due to buffering)
    // But should be significantly less than full fragment (100 rows)
    let rows_scanned = metrics
        .sum_by_name("rows_scanned")
        .map(|v| v.as_usize())
        .unwrap_or(0);
    assert!(
        (30..100).contains(&rows_scanned),
        "rows_scanned ({}) should be close to limit (30), not full fragment (100)",
        rows_scanned
    );

    // Should show 1 fragment was accessed
    let fragments_scanned = metrics
        .sum_by_name("fragments_scanned")
        .map(|v| v.as_usize())
        .unwrap_or(0);
    assert_eq!(fragments_scanned, 1);

    let ranges_scanned = metrics
        .sum_by_name("ranges_scanned")
        .map(|v| v.as_usize())
        .unwrap_or(0);
    assert!(ranges_scanned > 0, "Should have scanned some ranges");

    // Should have some IO metrics
    let iops = metrics
        .sum_by_name("iops")
        .map(|v| v.as_usize())
        .unwrap_or(0);
    assert!(iops > 0, "Should have recorded IO operations");
}

// Reproduces a bug where bytes_read (and iops/requests) stay at 0 when a filter matches
// no rows. io_metrics.record is only called inside inspect_ok on the output batch stream,
// so when the filter produces zero output batches, the I/O that did occur is never counted.
#[tokio::test]
async fn test_io_metrics_recorded_when_filter_matches_no_rows() {
    let fixture = TestFixture::new().await;
    // not_indexed values in the fixture go up to ~400; this filter matches nothing
    let filter_plan = fixture.filter_plan("not_indexed > 10000", false).await;
    let options =
        FilteredReadOptions::basic_full_read(&fixture.dataset).with_filter_plan(filter_plan);
    let filtered_read =
        Arc::new(FilteredReadExec::try_new(fixture.dataset.clone(), options, None).unwrap());

    let batches = filtered_read
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(
        batches.iter().map(|b| b.num_rows()).sum::<usize>(),
        0,
        "filter should match no rows"
    );

    let metrics = filtered_read.metrics().unwrap();

    let rows_scanned = metrics
        .sum_by_name("rows_scanned")
        .map(|v| v.as_usize())
        .unwrap_or(0);
    assert!(
        rows_scanned > 0,
        "rows_scanned ({}) should be > 0: data was read even though filter matched nothing",
        rows_scanned
    );

    let bytes_read = metrics
        .sum_by_name("bytes_read")
        .map(|v| v.as_usize())
        .unwrap_or(0);
    assert!(
        bytes_read > 0,
        "bytes_read ({}) should be > 0: io_metrics.record is only called when output batches \
         are produced, so bytes_read stays 0 even though I/O occurred",
        bytes_read
    );
}

#[tokio::test]
async fn test_io_metrics_recorded_when_budgeted_multipart_filter_matches_no_rows() {
    let fixture = TestFixture::new().await;
    let budgeted = Arc::new(
        crate::dataset::builder::DatasetBuilder::from_uri(fixture.dataset.uri())
            .with_session(Arc::new(
                crate::session::Session::default().with_read_memory_limit(64 * 1024 * 1024),
            ))
            .load()
            .await
            .unwrap(),
    );
    let filter_plan = fixture.filter_plan("not_indexed > 10000", false).await;
    let mut options = FilteredReadOptions::basic_full_read(&budgeted).with_filter_plan(filter_plan);
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(4);
    let filtered_read =
        Arc::new(FilteredReadExec::try_new(budgeted.clone(), options, None).unwrap());
    let ctx = Arc::new(TaskContext::default());
    let batches = futures::future::try_join_all((0..4).map(|p| {
        filtered_read
            .execute(p, ctx.clone())
            .unwrap()
            .try_collect::<Vec<_>>()
    }))
    .await
    .unwrap();
    assert_eq!(
        batches
            .iter()
            .flatten()
            .map(|b| b.num_rows())
            .sum::<usize>(),
        0,
        "filter should match no rows"
    );

    let metrics = filtered_read.metrics().unwrap();
    let rows_scanned = metrics
        .sum_by_name("rows_scanned")
        .map(|v| v.as_usize())
        .unwrap_or(0);
    assert!(
        rows_scanned > 0,
        "rows_scanned ({rows_scanned}) should be > 0"
    );
    let bytes_read = metrics
        .sum_by_name("bytes_read")
        .map(|v| v.as_usize())
        .unwrap_or(0);
    assert!(
        bytes_read > 0,
        "bytes_read ({bytes_read}) should be > 0 on budgeted multipart no-match scan"
    );
    let iops = metrics
        .sum_by_name("iops")
        .map(|v| v.as_usize())
        .unwrap_or(0);
    assert!(iops > 0, "iops ({iops}) should be > 0");
}

/// Test that direct execution gives the same result as get_plan + execute_with_plan
#[test_log::test(tokio::test)]
async fn test_plan_batch_trip() {
    let fixture = TestFixture::new().await;
    let ctx = Arc::new(TaskContext::default());

    // Test with filter
    let filter_plan = fixture.filter_plan("fully_indexed = 50", true).await;
    let options = FilteredReadOptions::basic_full_read(&fixture.dataset)
        .with_filter_plan(filter_plan.clone());

    // Path 1: Direct execution (no plan provided)
    let index_input = fixture.index_input(&options).await;
    let exec1 =
        FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), index_input).unwrap();
    let stream1 = exec1.execute(0, ctx.clone()).unwrap();
    let schema1 = stream1.schema();
    let batches1 = stream1.try_collect::<Vec<_>>().await.unwrap();
    let result1 = concat_batches(&schema1, &batches1).unwrap();

    // Path 2: Get plan first, then create new exec with plan via with_plan
    let index_input = fixture.index_input(&options).await;
    let exec2 =
        FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), index_input).unwrap();
    let plan = exec2.get_or_create_plan(ctx.clone()).await.unwrap();

    // Create new exec and use with_plan to set the plan
    let index_input = fixture.index_input(&options).await;
    let exec3 = FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), index_input)
        .unwrap()
        .with_plan(plan)
        .await
        .unwrap();
    let stream3 = exec3.execute(0, ctx.clone()).unwrap();
    let schema3 = stream3.schema();
    let batches3 = stream3.try_collect::<Vec<_>>().await.unwrap();
    let result3 = concat_batches(&schema3, &batches3).unwrap();

    // Results should match
    assert_eq!(result1.num_rows(), result3.num_rows());
    assert_eq!(result1.schema(), result3.schema());
    for i in 0..result1.num_columns() {
        assert_eq!(result1.column(i).as_ref(), result3.column(i).as_ref());
    }

    // Test with range scan
    let options = FilteredReadOptions::basic_full_read(&fixture.dataset)
        .with_scan_range_before_filter(10..50)
        .unwrap();

    // Path 1: Direct execution
    let exec1 = FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), None).unwrap();
    let stream1 = exec1.execute(0, ctx.clone()).unwrap();
    let schema1 = stream1.schema();
    let batches1 = stream1.try_collect::<Vec<_>>().await.unwrap();
    let result1 = concat_batches(&schema1, &batches1).unwrap();

    // Path 2: Get plan, then create new exec with_plan
    let exec2 = FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), None).unwrap();
    let plan = exec2.get_or_create_plan(ctx.clone()).await.unwrap();

    let exec3 = FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), None)
        .unwrap()
        .with_plan(plan)
        .await
        .unwrap();
    let stream3 = exec3.execute(0, ctx.clone()).unwrap();
    let schema3 = stream3.schema();
    let batches3 = stream3.try_collect::<Vec<_>>().await.unwrap();
    let result3 = concat_batches(&schema3, &batches3).unwrap();

    // Results should match
    assert_eq!(result1.num_rows(), result3.num_rows());
    for i in 0..result1.num_columns() {
        assert_eq!(result1.column(i).as_ref(), result3.column(i).as_ref());
    }
}

/// Verify that executing with target_partitions=1 produces the same results as the default
/// context and does not panic. This is a regression guard for the parallelism cap.
#[test_log::test(tokio::test)]
async fn test_target_partitions_cap_produces_correct_results() {
    use datafusion::prelude::SessionConfig;

    let fixture = TestFixture::new().await;

    let options = FilteredReadOptions::basic_full_read(&fixture.dataset);
    let plan = FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), None).unwrap();

    // Execute with default context (high thread count)
    let default_ctx = Arc::new(TaskContext::default());
    let stream = plan.execute(0, default_ctx).unwrap();
    let schema = stream.schema();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let default_result = concat_batches(&schema, &batches).unwrap();

    // Execute fresh plan with target_partitions=1
    let plan2 = FilteredReadExec::try_new(fixture.dataset.clone(), options, None).unwrap();
    let low_ctx = Arc::new(
        TaskContext::default()
            .with_session_config(SessionConfig::default().with_target_partitions(1)),
    );
    let stream2 = plan2.execute(0, low_ctx).unwrap();
    let schema2 = stream2.schema();
    let batches2 = stream2.try_collect::<Vec<_>>().await.unwrap();
    let capped_result = concat_batches(&schema2, &batches2).unwrap();

    assert_eq!(default_result.num_rows(), capped_result.num_rows());
}

fn null_check_schema() -> ArrowSchema {
    use arrow_schema::{Field as ArrowField, Fields};
    let narrow_wide = |narrow: ArrowField| {
        DataType::Struct(Fields::from(vec![
            narrow,
            ArrowField::new("data", DataType::LargeBinary, true),
        ]))
    };
    let list = |item: DataType| DataType::List(Arc::new(ArrowField::new("item", item, true)));
    let idx = || ArrowField::new("idx", DataType::Int32, true);
    ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("cells", list(narrow_wide(idx())), true),
        ArrowField::new(
            "st",
            DataType::Struct(Fields::from(vec![
                ArrowField::new("name", DataType::Utf8, true),
                ArrowField::new("flag", DataType::Boolean, true),
                ArrowField::new("data", DataType::LargeBinary, true),
            ])),
            true,
        ),
        ArrowField::new("deep", list(list(narrow_wide(idx()))), true),
        // The leaf under no list wins over the narrower one under a list
        ArrowField::new(
            "mix",
            DataType::Struct(Fields::from(vec![
                ArrowField::new("tags", list(DataType::Int8), true),
                ArrowField::new(
                    "inner",
                    narrow_wide(ArrowField::new("n", DataType::Int64, true)),
                    true,
                ),
                ArrowField::new("blob", DataType::LargeBinary, true),
            ])),
            true,
        ),
        ArrowField::new("raw", DataType::LargeBinary, true),
        ArrowField::new("rawlist", list(DataType::LargeBinary), true),
        ArrowField::new(
            "wide",
            DataType::Struct(Fields::from(vec![
                ArrowField::new("a", DataType::Utf8, true),
                ArrowField::new("b", DataType::LargeBinary, true),
            ])),
            true,
        ),
        ArrowField::new(
            "dict",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ),
        ArrowField::new(
            "dstruct",
            DataType::Struct(Fields::from(vec![
                ArrowField::new(
                    "d",
                    DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                    true,
                ),
                ArrowField::new("n", DataType::Int16, true),
            ])),
            true,
        ),
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                4,
            ),
            true,
        ),
        ArrowField::new(
            "fsl",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", narrow_wide(idx()), true)),
                2,
            ),
            true,
        ),
        ArrowField::new(
            "dotted",
            narrow_wide(ArrowField::new("a.b", DataType::Int32, true)),
            true,
        ),
        ArrowField::new(
            "tick",
            narrow_wide(ArrowField::new("a`b", DataType::Int32, true)),
            true,
        ),
        ArrowField::new("packed", narrow_wide(idx()), true).with_metadata(HashMap::from([(
            "lance-encoding:packed".to_string(),
            "true".to_string(),
        )])),
        ArrowField::new("lb", DataType::LargeBinary, true).with_metadata(HashMap::from([(
            "lance-encoding:blob".to_string(),
            "true".to_string(),
        )])),
        crate::blob::blob_field("b2", true),
        ArrowField::new(
            "m",
            DataType::Map(
                Arc::new(ArrowField::new(
                    "entries",
                    DataType::Struct(Fields::from(vec![
                        ArrowField::new("keys", DataType::Utf8, false),
                        ArrowField::new("values", DataType::Int32, true),
                    ])),
                    false,
                )),
                false,
            ),
            true,
        ),
    ])
}

#[rstest]
#[case::list_of_struct("cells IS NULL", &["cells.item.idx"])]
#[case::is_not_null("cells IS NOT NULL", &["cells.item.idx"])]
#[case::negated("NOT (cells IS NULL)", &["cells.item.idx"])]
#[case::with_other_column("cells IS NULL OR id > 5", &["cells.item.idx", "id"])]
#[case::both_checks("cells IS NULL AND NOT (cells IS NOT NULL)", &["cells.item.idx"])]
#[case::referenced_elsewhere("st IS NULL AND st.name = 'x'", &["st", "st.name"])]
#[case::struct_only_boolean_leaf("st IS NULL", &["st.flag"])]
#[case::nested_lists("deep IS NULL", &["deep.item.item.idx"])]
#[case::fewer_lists_beats_narrower("mix IS NULL", &["mix.inner.n"])]
#[case::bare_binary("raw IS NULL", &["raw"])]
#[case::list_of_binary("rawlist IS NULL", &["rawlist"])]
#[case::struct_of_wide("wide IS NULL", &["wide"])]
#[case::dictionary("dict IS NULL", &["dict"])]
#[case::dictionary_sibling("dstruct IS NULL", &["dstruct.n"])]
#[case::fixed_size_list("vec IS NULL", &["vec"])]
#[case::fixed_size_list_of_struct("fsl IS NULL", &["fsl.item.idx"])]
#[case::dotted_leaf("dotted IS NULL", &["dotted.`a.b`"])]
#[case::backtick_leaf("tick IS NULL", &["tick.`a``b`"])]
#[case::packed_struct("packed IS NULL", &["packed"])]
#[case::legacy_blob("lb IS NULL", &["lb"])]
#[case::blob_v2("b2 IS NULL", &["b2"])]
#[case::map("m IS NULL", &["m"])]
fn test_filter_read_columns(#[case] filter: &str, #[case] expected: &[&str]) {
    let arrow_schema = null_check_schema();
    let schema = Arc::new(LanceSchema::try_from(&arrow_schema).unwrap());
    let expr = Planner::new(Arc::new(arrow_schema))
        .parse_filter(filter)
        .unwrap();
    let columns = filter_read_columns(&expr, &Projection::empty(schema.clone()));
    assert_eq!(columns, expected);
    for column in &columns {
        assert!(
            schema.resolve(column).is_some(),
            "{column} does not resolve"
        );
    }
}

#[test]
fn test_filter_read_columns_projected_column_stays_whole() {
    let arrow_schema = null_check_schema();
    let schema = Arc::new(LanceSchema::try_from(&arrow_schema).unwrap());
    let expr = Planner::new(Arc::new(arrow_schema))
        .parse_filter("cells IS NULL")
        .unwrap();
    let projection = Projection::empty(schema.clone())
        .union_column("cells", OnMissing::Error)
        .unwrap();
    let columns = filter_read_columns(&expr, &projection);
    let read = projection
        .clone()
        .union_columns(columns, OnMissing::Error)
        .unwrap();
    assert_eq!(read.field_ids, projection.field_ids);
    assert_eq!(projected_column_names(&read), vec!["cells"]);

    let narrow = Projection::empty(schema)
        .union_columns(["id", "cells.item.idx"], OnMissing::Error)
        .unwrap();
    assert_eq!(
        projected_column_names(&narrow),
        vec!["id", "cells.item.idx"]
    );
}

/// The scan timers also reach the `metrics` facade, as cumulative counters
/// a scrape can read while a scan runs.
#[cfg(feature = "metrics")]
#[test]
fn test_scan_timers_reach_the_metrics_facade() {
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
    use metrics_util::debugging::{DebugValue, DebuggingRecorder};

    // A thread-local recorder: the counters are registered when the scan
    // starts, on this thread, so a current-thread runtime keeps every
    // increment on them visible to it.
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    metrics::with_local_recorder(&recorder, || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let dataset = gen_batch()
                    .col("x", array::step::<UInt32Type>())
                    .into_dataset(
                        "memory://scan_timers",
                        FragmentCount::from(4),
                        FragmentRowCount::from(16),
                    )
                    .await
                    .unwrap();
                let batch = dataset.scan().try_into_batch().await.unwrap();
                assert_eq!(batch.num_rows(), 64);

                let counters = |name: &str| {
                    snapshotter
                        .snapshot()
                        .into_vec()
                        .into_iter()
                        .filter_map(|(key, _, _, value)| {
                            let DebugValue::Counter(value) = value else {
                                return None;
                            };
                            if key.key().name() != name {
                                return None;
                            }
                            let labels = key
                                .key()
                                .labels()
                                .map(|label| (label.key().to_string(), label.value().to_string()))
                                .collect::<HashMap<_, _>>();
                            Some((labels, value))
                        })
                        .collect::<Vec<_>>()
                };
                let total_counter = |name: &str| {
                    counters(name)
                        .into_iter()
                        .map(|(_, value)| value)
                        .sum::<u64>()
                };
                let wait_before = total_counter(METRIC_SCAN_TASK_WAIT_TIME);
                let decode_before = total_counter(METRIC_SCAN_DECODE_TIME);

                let timer_metrics = ExecutionPlanMetricsSet::new();
                let partition_metrics = Arc::new(FilteredReadPartitionMetrics::new(
                    &timer_metrics,
                    0,
                    &dataset.table_state.storage,
                ));
                let mut cancelled = Box::pin({
                    let partition_metrics = partition_metrics.clone();
                    async move {
                        let _wait_timer = partition_metrics.task_wait_timer();
                        let _decode_timer = partition_metrics.decode_timer();
                        std::future::pending::<()>().await;
                    }
                });
                assert!(futures::poll!(cancelled.as_mut()).is_pending());
                drop(cancelled);

                assert!(partition_metrics.task_wait_time.value() > 0);
                assert!(
                    partition_metrics
                        .decode_time
                        .as_ref()
                        .expect("default partition metrics must record decode_time")
                        .value()
                        > 0
                );
                assert!(total_counter(METRIC_SCAN_TASK_WAIT_TIME) > wait_before);
                assert!(total_counter(METRIC_SCAN_DECODE_TIME) > decode_before);

                for name in [METRIC_SCAN_DECODE_TIME, METRIC_SCAN_TASK_WAIT_TIME] {
                    let recorded = counters(name);
                    assert_eq!(recorded.len(), 1, "{name}: {recorded:?}");
                    let (labels, value) = &recorded[0];
                    assert_eq!(labels.get("base").map(String::as_str), Some("memory"));
                    assert!(!labels.contains_key("dataset"), "{labels:?}");
                    assert!(*value > 0, "{name}: {recorded:?}");
                }
            });
    });
}
