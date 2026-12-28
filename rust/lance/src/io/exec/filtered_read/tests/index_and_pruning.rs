// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[rstest]
#[case::exact_end(1..4, false, 2)]
#[case::error_inside_page(1..5, true, 3)]
#[case::empty_page(3..3, false, 0)]
#[tokio::test]
async fn test_hard_range_releases_upstream_at_page_end(
    #[case] range: Range<u64>,
    #[case] expect_error: bool,
    #[case] expected_polls: usize,
) {
    struct CountDrop(Arc<AtomicUsize>);

    impl Drop for CountDrop {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    let polls = Arc::new(AtomicUsize::new(0));
    let drops = Arc::new(AtomicUsize::new(0));
    let guard = CountDrop(drops.clone());
    let counted_polls = polls.clone();
    let mut batches = [
        Ok(arrow_array::record_batch!(("idx", Int32, [0, 1])).unwrap()),
        Ok(arrow_array::record_batch!(("idx", Int32, [2, 3])).unwrap()),
        Err(Error::internal("upstream read error".to_string())),
    ]
    .into_iter();
    let upstream = futures::stream::poll_fn(move |_| {
        let _keep_alive = &guard;
        counted_polls.fetch_add(1, Ordering::Relaxed);
        Poll::Ready(batches.next())
    });
    let mut page = Box::pin(FilteredReadStream::apply_hard_range(upstream, range));
    if expected_polls != 0 {
        let first = page.try_next().await.unwrap().unwrap();
        assert_eq!(first["idx"].as_primitive::<Int32Type>().values(), &[1]);
        let last = page.try_next().await.unwrap().unwrap();
        assert_eq!(last["idx"].as_primitive::<Int32Type>().values(), &[2, 3]);
    }
    if expect_error {
        let error = page.try_next().await.unwrap_err();
        assert!(matches!(error, Error::Internal { .. }));
        assert!(error.to_string().contains("upstream read error"));
    } else {
        assert_eq!(drops.load(Ordering::Relaxed), 1);
        assert!(page.try_next().await.unwrap().is_none());
    }
    assert_eq!(polls.load(Ordering::Relaxed), expected_polls);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
}

#[test]
fn indexed_fragment_window_uses_heaviest_physical_projection() {
    let projection = |ty| {
        let schema = ArrowSchema::new(vec![arrow_schema::Field::new("value", ty, true)]);
        Projection::full(Arc::new(LanceSchema::try_from(&schema).unwrap()))
    };
    let id = projection(DataType::Int64);
    let text = projection(DataType::Utf8);
    let wide = projection(DataType::FixedSizeList(
        Arc::new(arrow_schema::Field::new("item", DataType::Int32, true)),
        64,
    ));
    let bytes = 64 << 20;
    let fragments = vec![(&id, Some(262144)); 41];
    // At eight bytes per value plus a validity bit, 31 whole fragments fit.
    assert_eq!(
        indexed_fragment_window(bytes, 128, fragments.iter().copied()),
        31
    );
    assert_eq!(
        indexed_fragment_window(bytes, 7, fragments.iter().copied()),
        7
    );
    assert_eq!(
        indexed_fragment_window(0, 128, fragments.iter().copied()),
        fragment_readahead_for_budget(0)
    );
    let row_ids = id.clone().with_row_id();
    for last in [
        (&text, Some(1)),
        (&wide, Some(1)),
        (&row_ids, Some(1)),
        (&id, None),
        (&id, Some(0)),
        (&id, Some(usize::MAX)),
    ] {
        let mut mixed = fragments.clone();
        *mixed.last_mut().unwrap() = last;
        assert_eq!(indexed_fragment_window(bytes, 128, mixed.into_iter()), 4);
    }
}

#[test]
fn filtered_fragment_window_respects_scan_and_environment_overrides() {
    let schema = ArrowSchema::new(vec![arrow_schema::Field::new("id", DataType::Int64, true)]);
    let id = Projection::full(Arc::new(LanceSchema::try_from(&schema).unwrap()));
    let mut options = FilteredReadOptions::new(id.clone());
    let window = |options: &FilteredReadOptions, env_override, bytes, indexed| {
        options.fragment_window(
            env_override,
            bytes,
            128,
            indexed,
            std::iter::repeat_n((&id, Some(262144)), 41),
        )
    };
    assert_eq!(window(&options, None, 32 << 20, true), 15);
    assert_eq!(window(&options, None, 64 << 20, true), 31);
    assert_eq!(window(&options, None, 64 << 20, false), 4);
    assert_eq!(window(&options, Some(7), 64 << 20, true), 7);
    options = options.with_fragment_readahead(3);
    assert_eq!(window(&options, Some(7), 64 << 20, true), 3);
    options = options.with_fragment_readahead(0);
    assert_eq!(window(&options, Some(7), 64 << 20, true), 1);
}

#[rstest]
#[case::unfiltered(None)]
#[case::filtered(Some("value > 2"))]
#[tokio::test]
async fn test_output_batches_preserve_schema_metadata(#[case] filter: Option<&str>) {
    let tmp_path = TempStrDir::default();
    let metadata = HashMap::from([(
        "embedding_functions".to_string(),
        "[{\"name\":\"test\"}]".to_string(),
    )]);
    let schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![arrow_schema::Field::new(
            "value",
            arrow_schema::DataType::Int32,
            true,
        )],
        metadata.clone(),
    ));
    let batch = arrow_array::record_batch!(("value", Int32, [1, 2, 3, 4]))
        .unwrap()
        .with_schema(schema.clone())
        .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let dataset = Arc::new(
        Dataset::write(
            reader,
            tmp_path.as_str(),
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    assert_eq!(dataset.get_fragments().len(), 2);

    let mut options = FilteredReadOptions::basic_full_read(&dataset);
    if let Some(filter) = filter {
        let arrow_schema = Arc::new(ArrowSchema::from(dataset.schema()));
        let planner = Planner::new(arrow_schema);
        let expr = planner.parse_filter(filter).unwrap();
        options = options.with_filter(Some(expr.clone()), Some(expr)).unwrap();
    }

    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let expected_schema = plan.schema();
    assert_eq!(expected_schema.metadata(), &metadata);
    let batches = plan
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    assert!(!batches.is_empty());
    assert!(
        batches
            .iter()
            .all(|batch| batch.schema() == expected_schema),
        "output schema metadata was not preserved with filter {filter:?}"
    );
}

/// An exact empty index result should finish without opening metadata for any covered
/// fragment. The invalid file paths are sentinels that make an attempted open fail, turning
/// the metadata-I/O behavior into a deterministic regression assertion.
#[rstest]
#[case::address(false)]
#[case::stable(true)]
#[tokio::test]
async fn test_exact_empty_index_skips_fragment_metadata(#[case] uses_stable_row_ids: bool) {
    let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;

    let mut fragments = dataset.fragments().as_ref().clone();
    for fragment in &mut fragments {
        fragment.physical_rows = None;
        fragment.files[0].path = "must-not-open.lance".to_string();
        if uses_stable_row_ids {
            fragment.row_id_meta = None;
        }
    }
    let index_input = index_result_input(
        IndexExprResult::exact(RowAddrMask::allow_nothing()),
        &fragments,
    );

    let options =
        FilteredReadOptions::basic_full_read(&dataset).with_fragments(Arc::new(fragments));
    let plan = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
    let batches = plan
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert!(batches.is_empty());
}

/// A sparse non-empty result should only open full metadata for candidate fragments,
/// regardless of whether the dataset uses stable row ids — the index mask is always
/// address-domain, so it never needs a fragment's row-id sequence to route candidates,
/// and must not open the data file or deletion metadata of non-candidate fragments.
#[rstest]
#[case::address(false)]
#[case::stable(true)]
#[tokio::test]
async fn test_sparse_index_skips_non_candidate_fragment_metadata(
    #[case] uses_stable_row_ids: bool,
) {
    let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;

    let mut fragments = dataset.fragments().as_ref().clone();
    for fragment in fragments.iter_mut().skip(1) {
        fragment.physical_rows = None;
        fragment.files[0].path = "must-not-open.lance".to_string();
    }
    let candidate: u64 = RowAddress::new_from_parts(0, 3).into();
    let candidates = RowAddrTreeMap::from_iter([candidate]);
    let index_input = index_result_input(
        IndexExprResult::exact(RowAddrMask::from_allowed(candidates)),
        &fragments,
    );

    let options =
        FilteredReadOptions::basic_full_read(&dataset).with_fragments(Arc::new(fragments));
    let plan = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let schema = stream.schema();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch = concat_batches(&schema, &batches).unwrap();

    assert_eq!(batch["value"].as_primitive::<UInt32Type>().values(), &[3]);
}

/// The scan path consumes an address-domain index mask directly: a mask entry
/// already names its `(fragment_id, offset)`, so routing it is arithmetic. It
/// must never reach for `RowIdSequence::mask_to_offset_ranges`, which costs
/// O(segments) per call, even on a stable-row-id dataset.
/// `subtract_ranges` is the block-list half of index-range routing, used for
/// every dataset, not only stable-row-id ones.
#[test]
fn test_subtract_ranges() {
    let subtract = FilteredReadStream::subtract_ranges;

    // No holes, and holes that miss entirely, leave the ranges alone.
    assert_eq!(subtract(&[0..10], &[]), vec![0..10]);
    assert_eq!(subtract(&[], &[0..10]), Vec::<Range<u64>>::new());
    assert_eq!(subtract(&[2..5], &[0..2, 5..9]), vec![2..5]);

    // A hole inside a range splits it; one covering it removes it.
    assert_eq!(subtract(&[0..10], &[4..6]), vec![0..4, 6..10]);
    assert_eq!(subtract(&[0..10], &[0..10]), Vec::<Range<u64>>::new());
    assert_eq!(subtract(&[0..10], &[2..4, 6..8]), vec![0..2, 4..6, 8..10]);

    // A hole touching an edge trims rather than splits.
    assert_eq!(subtract(&[0..10], &[0..3]), vec![3..10]);
    assert_eq!(subtract(&[0..10], &[7..10]), vec![0..7]);

    // A hole spanning two ranges must still apply to the second one: the
    // first range's pass consumes only the part that overlaps it.
    assert_eq!(subtract(&[0..5, 8..14], &[3..10]), vec![0..3, 10..14]);
    assert_eq!(
        subtract(&[0..5, 6..9, 20..24], &[3..22]),
        vec![0..3, 22..24]
    );

    // Holes past the end of every range contribute nothing.
    assert_eq!(subtract(&[0..5], &[8..9, 20..30]), vec![0..5]);
    assert_eq!(subtract(&[0..5, 8..10], &[12..14]), vec![0..5, 8..10]);
}

/// Both halves of `intersect_index_ranges` read the mask's selection for one
/// fragment directly off the address domain, including the whole-fragment
/// (`Full`) shortcut on either side.
#[test]
fn test_intersect_index_ranges_by_domain() {
    let to_read = vec![0..4u64, 8..12];
    let partial = |offsets: &[u32]| {
        let mut map = RowAddrTreeMap::new();
        for offset in offsets {
            map.insert(u64::from(RowAddress::new_from_parts(7, *offset)));
        }
        map
    };
    let full = || {
        let mut map = RowAddrTreeMap::new();
        map.insert_fragment(7);
        map
    };
    let intersect =
        |mask: &RowAddrMask| FilteredReadStream::intersect_index_ranges(&to_read, 7, mask);

    // Allow-list: nothing for this fragment, everything, or the overlap.
    assert_eq!(
        intersect(&RowAddrMask::from_allowed(RowAddrTreeMap::new())),
        Vec::<Range<u64>>::new()
    );
    assert_eq!(intersect(&RowAddrMask::from_allowed(full())), to_read);
    assert_eq!(
        intersect(&RowAddrMask::from_allowed(partial(&[1, 2, 6, 9, 10]))),
        vec![1..3, 9..11]
    );

    // Block-list: the same three shapes, inverted.
    assert_eq!(
        intersect(&RowAddrMask::from_block(RowAddrTreeMap::new())),
        to_read
    );
    assert_eq!(
        intersect(&RowAddrMask::from_block(full())),
        Vec::<Range<u64>>::new()
    );
    assert_eq!(
        intersect(&RowAddrMask::from_block(partial(&[1, 2, 6, 9, 10]))),
        vec![0..1, 3..4, 8..9, 11..12]
    );

    // Another fragment's entries never affect this one.
    let mut other = RowAddrTreeMap::new();
    other.insert_fragment(8);
    assert_eq!(
        FilteredReadStream::intersect_index_ranges(
            &to_read,
            7,
            &RowAddrMask::from_allowed(other.clone())
        ),
        Vec::<Range<u64>>::new()
    );
    assert_eq!(
        FilteredReadStream::intersect_index_ranges(&to_read, 7, &RowAddrMask::from_block(other)),
        to_read
    );
}

#[tokio::test(flavor = "current_thread")]
async fn test_dense_index_scan_never_consults_row_id_sequence() {
    let (_tmp_path, dataset) = metadata_pruning_dataset(true).await;
    let fragments = dataset.fragments().as_ref().clone();
    let mut addrs = RowAddrTreeMap::new();
    for fragment in &fragments {
        let start = u64::from(RowAddress::new_from_parts(fragment.id as u32, 0));
        let rows = fragment.physical_rows.unwrap() as u64;
        addrs.insert_range(start..start + rows);
    }
    let index_input = index_result_input(
        IndexExprResult::exact(RowAddrMask::from_allowed(addrs)),
        &fragments,
    );
    let options = FilteredReadOptions::basic_full_read(&dataset);
    let read = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
    let counter = MaskToOffsetRangesCounter::default();
    let subscriber = tracing_subscriber::registry().with(counter.clone());
    let _guard = tracing::subscriber::set_default(subscriber);

    let plan = read
        .get_or_create_plan(Arc::new(TaskContext::default()))
        .await
        .unwrap();

    assert_eq!(counter.count.load(Ordering::Relaxed), 0);
    assert_eq!(plan.rows.iter().count(), 4);
    for (_, selection) in plan.rows.iter() {
        let RowAddrSelection::Partial(offsets) = selection else {
            panic!("dense address-domain plan should contain explicit offsets");
        };
        assert_eq!(offsets.iter().collect_vec(), (0..10).collect_vec());
    }
}

/// Pruning must use the upper bound of an inexact result. The lower bound alone contains row
/// 3, while row 13 is only a possible match in the upper bound and must still be read.
#[rstest]
#[case::address(false, MaskDomain::RowAddress)]
#[case::stable(true, MaskDomain::RowAddress)]
#[case::stable_ids(true, MaskDomain::RowId)]
#[tokio::test]
async fn test_refined_index_prunes_from_upper_bound(
    #[case] uses_stable_row_ids: bool,
    #[case] domain: MaskDomain,
) {
    let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;

    let mut fragments = dataset.fragments().as_ref().clone();
    for fragment in fragments.iter_mut().skip(2) {
        fragment.physical_rows = None;
        fragment.files[0].path = "must-not-open.lance".to_string();
    }
    // Row 13 is at offset 3 in fragment 1.
    let possible_row = match domain {
        MaskDomain::RowAddress => RowAddress::new_from_parts(1, 3).into(),
        MaskDomain::RowId => 13,
    };
    let result = IndexExprResult::new(
        RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([3])),
        RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([3, possible_row])),
    )
    .with_domain(domain);
    let index_input = index_result_input(result, &fragments);

    let options =
        FilteredReadOptions::basic_full_read(&dataset).with_fragments(Arc::new(fragments));
    let plan = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let schema = stream.schema();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch = concat_batches(&schema, &batches).unwrap();

    assert_eq!(
        batch["value"].as_primitive::<UInt32Type>().values(),
        &[3, 13]
    );
}

#[rstest]
#[case::no_limit(None, vec![3, 13, 23, 33])]
#[case::limit_fallback(Some(0..10), vec![3, 13, 23, 33])]
#[case::offset_fallback(Some(1..10), vec![13, 23, 33])]
#[case::partial_limit_fallback(Some(0..3), vec![3, 13, 23])]
#[case::partial_offset_fallback(Some(1..3), vec![13, 23])]
#[case::first_match(Some(0..1), vec![3])]
#[tokio::test]
async fn test_at_least_index_preserves_candidates(
    #[case] scan_range: Option<Range<u64>>,
    #[case] expected_values: Vec<u32>,
    #[values(false, true)] uses_stable_row_ids: bool,
    // Fragments whose match (offset 3) the lower bound guarantees.
    #[values(vec![], vec![0], vec![1, 2, 3])] guaranteed_fragments: Vec<u32>,
) {
    let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;
    // An empty lower bound models untokenizable NGram needles; other results
    // can guarantee a match while leaving further rows to recheck, including
    // rows that come before the guaranteed ones.
    let guaranteed_rows = guaranteed_fragments
        .into_iter()
        .map(|fragment_id| {
            if uses_stable_row_ids {
                u64::from(fragment_id) * 10 + 3
            } else {
                RowAddress::new_from_parts(fragment_id, 3).into()
            }
        })
        .collect::<RowAddrTreeMap>();
    let index_input = index_result_input(
        IndexExprResult::at_least(RowAddrMask::from_allowed(guaranteed_rows)),
        dataset.fragments(),
    );
    let planner = Planner::new(Arc::new(arrow_schema::Schema::from(dataset.schema())));
    let filter = planner.parse_filter("value % 10 = 3").unwrap();
    let filter = planner.optimize_expr(filter).unwrap();
    let mut options = FilteredReadOptions::basic_full_read(&dataset)
        .with_filter(None, Some(filter))
        .unwrap();
    if let Some(scan_range) = scan_range {
        options = options.with_scan_range_after_filter(scan_range).unwrap();
    }
    let plan = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let schema = stream.schema();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch = concat_batches(&schema, &batches).unwrap();
    assert_eq!(
        batch["value"]
            .as_primitive::<UInt32Type>()
            .values()
            .as_ref(),
        expected_values.as_slice()
    );
}

/// The guaranteed matches of an `AtLeast` result can serve a limit on their own
/// only while no row that still needs a recheck comes before them.
#[rstest]
#[case::guaranteed_first(0..5, true)]
#[case::candidates_first(5..10, false)]
#[tokio::test]
async fn test_at_least_limit_pushdown_needs_guaranteed_prefix(
    #[case] guaranteed_rows: Range<u64>,
    #[case] is_pushed_down: bool,
    #[values(false, true)] uses_stable_row_ids: bool,
) {
    let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;
    // Fragment 0's row addresses and initial stable row ids are both 0..10.
    let index_input = index_result_input(
        IndexExprResult::at_least(RowAddrMask::from_allowed(RowAddrTreeMap::from(
            guaranteed_rows,
        ))),
        dataset.fragments(),
    );
    let planner = Planner::new(Arc::new(arrow_schema::Schema::from(dataset.schema())));
    let filter = planner.parse_filter("value < 1000").unwrap();
    let filter = planner.optimize_expr(filter).unwrap();
    let options = FilteredReadOptions::basic_full_read(&dataset)
        .with_filter(None, Some(filter))
        .unwrap()
        .with_scan_range_after_filter(1..4)
        .unwrap();
    let read = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();

    let plan = read
        .get_or_create_plan(Arc::new(TaskContext::default()))
        .await
        .unwrap();
    assert_eq!(plan.scan_range_after_filter.is_none(), is_pushed_down);

    let stream = read.execute(0, Arc::new(TaskContext::default())).unwrap();
    let schema = stream.schema();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch = concat_batches(&schema, &batches).unwrap();
    assert_eq!(
        batch["value"].as_primitive::<UInt32Type>().values(),
        &[1, 2, 3]
    );
}

/// An empty result only eliminates fragments covered by the index. Uncovered fragments must
/// still be scanned for a complete query, while fast search intentionally omits them.
#[rstest]
#[case::address_complete(false, false)]
#[case::address_fast(false, true)]
#[case::stable_complete(true, false)]
#[case::stable_fast(true, true)]
#[tokio::test]
async fn test_empty_index_preserves_uncovered_fragments(
    #[case] uses_stable_row_ids: bool,
    #[case] only_indexed_fragments: bool,
) {
    let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;

    let mut fragments = dataset.fragments().as_ref().clone();
    let covered: RoaringBitmap = fragments
        .iter()
        .take(3)
        .map(|fragment| fragment.id as u32)
        .collect();
    for fragment in fragments.iter_mut().take(3) {
        fragment.physical_rows = None;
        fragment.files[0].path = "must-not-open.lance".to_string();
        if uses_stable_row_ids {
            fragment.row_id_meta = None;
        }
    }
    let index_input = index_result_input_with_coverage(
        IndexExprResult::exact(RowAddrMask::allow_nothing()),
        &covered,
    );

    let mut options =
        FilteredReadOptions::basic_full_read(&dataset).with_fragments(Arc::new(fragments));
    if only_indexed_fragments {
        options = options.with_only_indexed_fragments();
    }
    let plan = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let schema = stream.schema();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch = concat_batches(&schema, &batches).unwrap();

    let expected = if only_indexed_fragments {
        UInt32Array::from(Vec::<u32>::new())
    } else {
        UInt32Array::from((30..40).collect::<Vec<_>>())
    };
    assert_eq!(batch["value"].as_ref(), &expected);
}

/// Limit pushdown must not discard an uncovered fragment that the caller
/// lists before the covered fragment satisfying the limit.  The pushdown
/// plan only mirrors covered fragments, so swapping it in would drop the
/// uncovered fragment's rows, which belong first in the caller's order.
#[rstest]
#[case::limit(0..2, vec![10, 11])]
#[case::offset_and_limit(1..3, vec![11, 12])]
#[tokio::test]
async fn test_limit_pushdown_keeps_preceding_uncovered_fragments(
    #[case] scan_range: Range<u64>,
    #[case] expected_values: Vec<u32>,
    #[values(false, true)] uses_stable_row_ids: bool,
) {
    let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;
    let all_fragments = dataset.fragments().as_ref().clone();
    let fragment = |id: u64| {
        all_fragments
            .iter()
            .find(|fragment| fragment.id == id)
            .unwrap()
            .clone()
    };
    // Uncovered fragment 1 precedes covered fragment 0 in the caller's
    // order; fragment 1 holds values 10..20, fragment 0 holds values 0..10.
    let fragments = Arc::new(vec![fragment(1), fragment(0)]);

    // Exact result covering only fragment 0, where every row matches.
    // (Fragment 0's row addresses and initial stable row ids are both 0..10.)
    let covered = RoaringBitmap::from_iter([0u32]);
    let index_input = index_result_input_with_coverage(
        IndexExprResult::exact(RowAddrMask::from_allowed(RowAddrTreeMap::from(0u64..10))),
        &covered,
    );

    let planner = Planner::new(Arc::new(arrow_schema::Schema::from(dataset.schema())));
    let filter = planner.parse_filter("value < 1000").unwrap();
    let filter = planner.optimize_expr(filter).unwrap();
    let options = FilteredReadOptions::basic_full_read(&dataset)
        .with_fragments(fragments)
        .with_filter(None, Some(filter))
        .unwrap()
        .with_scan_range_after_filter(scan_range)
        .unwrap();

    let plan = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let schema = stream.schema();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch = concat_batches(&schema, &batches).unwrap();

    assert_eq!(
        batch["value"]
            .as_primitive::<UInt32Type>()
            .values()
            .as_ref(),
        expected_values.as_slice(),
        "limit pushdown dropped the uncovered fragment preceding the covered one"
    );
}

/// Take-shaped masked reads consolidate their tiny per-fragment batches;
/// few-fragment and dense masked reads keep per-fragment boundaries.
#[test_log::test(tokio::test)]
async fn test_take_shaped_mask_consolidation() {
    // 20 fragments x 2000 rows, value = global row number
    let tmp_path = TempStrDir::default();
    let data = gen_batch()
        .col("value", array::step::<UInt32Type>())
        .into_reader_rows(RowCount::from(2000), BatchCount::from(20));
    let dataset = Arc::new(
        Dataset::write(
            data,
            tmp_path.as_str(),
            Some(WriteParams {
                max_rows_per_file: 2000,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let mask_input = |addrs: Vec<u64>| -> Arc<dyn ExecutionPlan> {
        let covered: RoaringBitmap = dataset.fragments().iter().map(|f| f.id as u32).collect();
        let batch =
            IndexExprResult::exact(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(addrs)))
                .serialize(&covered, IndexExprResultWireFormat::default())
                .unwrap();
        let schema = batch.schema();
        let stream = futures::stream::once(async move { Ok(batch) });
        Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
            schema, stream,
        ))))
    };
    let run = |input: Arc<dyn ExecutionPlan>| {
        let dataset = dataset.clone();
        async move {
            // Pin the batch size so batch-count assertions don't depend
            // on LANCE_DEFAULT_BATCH_SIZE
            let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(2000);
            let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
            let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
            stream.try_collect::<Vec<_>>().await.unwrap()
        }
    };
    let addr = |frag: u32, offset: u32| u64::from(RowAddress::new_from_parts(frag, offset));

    // Take shape: 20 fragments, 2 rows each -> one consolidated batch,
    // rows in fragment order
    let addrs: Vec<u64> = (0..20u32).flat_map(|f| [addr(f, 3), addr(f, 7)]).collect();
    let batches = run(mask_input(addrs)).await;
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 40);
    assert_eq!(batches.len(), 1);
    let expected =
        UInt32Array::from_iter_values((0..20u32).flat_map(|f| [f * 2000 + 3, f * 2000 + 7]));
    assert_eq!(batches[0].column(0).as_ref(), &expected);

    // Too few fragments -> inline path, one batch per fragment
    let batches = run(mask_input(vec![addr(0, 3), addr(1, 7)])).await;
    assert_eq!(batches.len(), 2);

    // Dense (2000 planned rows per fragment) -> inline path
    let addrs: Vec<u64> = (0..8u32)
        .flat_map(|f| (0..2000u32).map(move |o| addr(f, o)))
        .collect();
    let batches = run(mask_input(addrs)).await;
    assert_eq!(batches.len(), 8);
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 16000);
}

/// Round-trip every interval shape through the arrow wire format and
/// confirm the endpoints survive. Exercises both
/// `IndexExprResult::serialize` and `EvaluatedIndex::try_from_arrow`
/// so the schema names stay in sync.
#[test]
fn test_index_expr_result_serialize_roundtrip() {
    use lance_select::{RowAddrMask, RowAddrTreeMap};

    let mk = |rows: &[u64]| RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(rows));

    let mut frags = RoaringBitmap::new();
    frags.insert(0);
    frags.insert(7);

    let cases = vec![
        ("exact", IndexExprResult::exact(mk(&[1, 2, 3]))),
        ("at_most", IndexExprResult::at_most(mk(&[1, 2, 3]))),
        ("at_least", IndexExprResult::at_least(mk(&[1, 2]))),
        // Refined: non-empty lower strictly inside non-universe upper.
        ("refined", IndexExprResult::new(mk(&[1, 2]), mk(&[1, 2, 3]))),
    ];

    for (name, original) in cases {
        let batch = original
            .serialize(&frags, IndexExprResultWireFormat::default())
            .unwrap_or_else(|e| panic!("serialize {name}: {e}"));
        let decoded = EvaluatedIndex::try_from_arrow(&batch)
            .unwrap_or_else(|e| panic!("try_from_arrow {name}: {e}"));

        // The underlying RowAddrTreeMap is PartialEq; compare via mask
        // emptiness + symmetric difference being empty would be more
        // robust, but the canonical builders preserve representation.
        assert_eq!(
            decoded.index_result.lower, original.lower,
            "{name}: lower endpoint changed across batch-trip",
        );
        assert_eq!(
            decoded.index_result.upper, original.upper,
            "{name}: upper endpoint changed across batch-trip",
        );
        assert_eq!(
            decoded.applicable_fragments, frags,
            "{name}: applicable fragments changed across batch-trip",
        );
    }
}

#[test_log::test(tokio::test)]
async fn test_bloom_filter_is_not_null_prefilter() {
    let (_tmp_path, dataset) = dataset_with_bloom_filter_nulls().await;
    let arrow_schema = Arc::new(arrow_schema::Schema::from(dataset.schema()));
    let planner = Planner::new(arrow_schema);
    let expr = planner.parse_filter("value IS NOT NULL").unwrap();
    let index_info = dataset.scalar_index_info().await.unwrap();
    let filter_plan =
        create_filter_plan(planner.optimize_expr(expr).unwrap(), &index_info, true).unwrap();
    assert!(
        filter_plan.index_query.is_none(),
        "bloom filter IS NOT NULL should not use an index query"
    );

    let options = FilteredReadOptions::basic_full_read(&dataset).with_filter_plan(filter_plan);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let row_count: usize = batches.iter().map(|batch| batch.num_rows()).sum();

    assert_eq!(row_count, 3);
}

#[test_log::test(tokio::test)]
async fn test_range_no_scalar_index() {
    let fixture = TestFixture::new().await;

    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);
    // Basic full scan
    fixture
        .test_plan(base_options.clone(), &u32s(vec![0..100, 250..400]))
        .await;

    // Basic range scan (whole dataset, no filter)
    let options = base_options
        .clone()
        .with_scan_range_before_filter(25..125)
        .unwrap();
    fixture
        .test_plan(options, &u32s(vec![25..100, 250..275]))
        .await;

    // Range scan against user-specified fragments
    let options = base_options
        .clone()
        .with_fragments(fixture.frags(&[3, 2]))
        .with_scan_range_before_filter(25..125)
        .unwrap();
    fixture
        .test_plan(options, &u32s(vec![325..400, 250..275]))
        .await;

    // Range scan that goes past the end of the dataset (100 rows
    // requested, only 50 can be returned)
    let options = base_options
        .clone()
        .with_scan_range_before_filter(200..300)
        .unwrap();
    fixture.test_plan(options, &u32s(vec![350..400])).await;

    // Range scan that completely misses the dataset
    let options = base_options
        .clone()
        .with_scan_range_before_filter(300..400)
        .unwrap();
    fixture.test_plan(options, &u32s(vec![])).await;
}

/// The reported row count steers DataFusion's `COUNT(*)` folding and its limit
/// pushdown, so it has to match what the scan emits. `scan_range_before_filter`
/// slices the scanned fragments end to end, so a range reaching past the last of
/// those rows yields the rows up to it, not the range's full width.
#[rstest]
#[case::no_range(None, None, 250)]
#[case::within_the_dataset(None, Some(25..125), 100)]
#[case::past_the_last_row(None, Some(200..300), 50)]
#[case::starting_past_the_last_row(None, Some(300..400), 0)]
#[case::past_the_last_row_of_a_fragment_subset(Some(vec![2]), Some(25..125), 25)]
#[test_log::test(tokio::test)]
async fn test_range_statistics_match_the_scan(
    #[case] fragment_ids: Option<Vec<u32>>,
    #[case] range: Option<Range<u64>>,
    #[case] expected_rows: usize,
) {
    let fixture = TestFixture::new().await;

    let mut options = FilteredReadOptions::basic_full_read(&fixture.dataset);
    if let Some(fragment_ids) = fragment_ids {
        options = options.with_fragments(fixture.frags(&fragment_ids));
    }
    if let Some(range) = range {
        options = options.with_scan_range_before_filter(range).unwrap();
    }

    let plan = fixture.make_plan(options).await;

    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    assert_eq!(stats.num_rows, Precision::Exact(expected_rows));

    // The estimate is only worth anything if it matches what the scan emits.
    let batches = plan
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let scanned: usize = batches.iter().map(|batch| batch.num_rows()).sum();
    assert_eq!(scanned, expected_rows);
}

#[test_log::test(tokio::test)]
async fn test_batch_size() {
    let fixture = TestFixture::new().await;

    // First, test with the default batch size, which is bigger than any fragment in our
    // test dataset (we have tests for larger batch sizes in python, let's avoid duplicating
    // them here)
    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    let plan = fixture.make_plan(base_options.clone()).await;

    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch_sizes = batches.iter().map(|b| b.num_rows()).collect::<Vec<_>>();
    assert_eq!(batch_sizes, vec![100, 50, 100]);

    // Now, test with a batch size that is smaller than any fragment in our
    // test dataset
    let options = base_options.with_batch_size(35);

    let plan = fixture.make_plan(options).await;

    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch_sizes = batches.iter().map(|b| b.num_rows()).collect::<Vec<_>>();

    // Some batches will be smaller because we don't coalesce batches across fragments
    assert_eq!(batch_sizes, vec![35, 35, 30, 35, 15, 35, 35, 30]);
}

/// Each execution of a single-partition plan reads every row, however much
/// of an earlier execution was read.
#[tokio::test]
async fn test_reexecuting_reads_every_row() {
    let fixture = TestFixture::new().await;
    let options = FilteredReadOptions::basic_full_read(&fixture.dataset).with_batch_size(35);
    let plan = fixture.make_plan(options).await;

    let mut partial = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    partial.try_next().await.unwrap().unwrap();
    drop(partial);
    for _ in 0..2 {
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let rows = batches.iter().map(|b| b.num_rows()).sum::<usize>();
        assert_eq!(rows, 250);
    }
}

#[test_log::test(tokio::test)]
async fn test_recheck() {
    let fixture = TestFixture::new().await;

    // First, test with the default batch size, which is bigger than any fragment in our
    // test dataset (we have tests for larger batch sizes in python, let's avoid duplicating
    // them here)
    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    let filter_plan = fixture
        .filter_plan("contains(recheck_idx, 'cat')", true)
        .await;

    let options = base_options.clone().with_filter_plan(filter_plan);
    let plan = fixture.make_plan(options).await;

    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch_sizes = batches.iter().map(|b| b.num_rows()).collect::<Vec<_>>();
    assert_eq!(batch_sizes, vec![67]);
}

#[test_log::test(tokio::test)]
async fn test_projection() {
    let fixture = Arc::new(TestFixture::new().await);

    // By default we get all columns
    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    let check_projection = |projection: Option<Projection>, expected_columns: Vec<&'static str>| {
        let fixture = fixture.clone();
        let base_options = base_options.clone();
        async move {
            let mut options = base_options.clone();
            if let Some(projection) = projection {
                options = options.with_projection(projection);
            }
            let plan = fixture.make_plan(options).await;

            let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
            let batches = stream.try_collect::<Vec<_>>().await.unwrap();
            for batch in batches {
                assert_eq!(batch.num_columns(), expected_columns.len());
                for (i, col) in batch.schema().fields().iter().enumerate() {
                    assert_eq!(col.name(), expected_columns[i]);
                }
            }
        }
    };

    check_projection(
        None,
        vec![
            "fully_indexed",
            "partly_indexed",
            "not_indexed",
            "recheck_idx",
            "vector",
        ],
    )
    .await;
    let projection = fixture
        .dataset
        .empty_projection()
        .union_column("fully_indexed", OnMissing::Error)
        .unwrap();
    check_projection(Some(projection), vec!["fully_indexed"]).await;
    let row_id_only = fixture.dataset.empty_projection().with_row_id();
    check_projection(Some(row_id_only), vec!["_rowid"]).await;
    let row_addr_only = fixture.dataset.empty_projection().with_row_addr();
    check_projection(Some(row_addr_only), vec!["_rowaddr"]).await;
    let everything = fixture
        .dataset
        .full_projection()
        .with_row_addr()
        .with_row_id();
    check_projection(
        Some(everything),
        vec![
            "fully_indexed",
            "partly_indexed",
            "not_indexed",
            "recheck_idx",
            "vector",
            "_rowid",
            "_rowaddr",
        ],
    )
    .await;

    // It is an error to scan an empty projection
    let options = base_options
        .clone()
        .with_projection(fixture.dataset.empty_projection());
    let index_input = fixture.index_input(&options).await;
    let Err(Error::InvalidInput { source, .. }) =
        FilteredReadExec::try_new(fixture.dataset.clone(), options, index_input)
    else {
        panic!("Expected an InvalidInput error when given an empty projection");
    };
    assert!(source.to_string().contains("no columns were selected"));
}

#[test_log::test(tokio::test)]
async fn test_filter_no_scalar_index() {
    let fixture = Arc::new(TestFixture::new().await);

    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    // Basic filter
    let filter_plan = fixture.filter_plan("not_indexed >= 75", false).await;
    let options = base_options.clone().with_filter_plan(filter_plan);
    fixture
        .test_plan(options, &u32s(vec![75..100, 250..400]))
        .await;

    // Filter matches no rows
    let filter_plan = fixture.filter_plan("not_indexed >= 1000", false).await;
    let options = base_options.clone().with_filter_plan(filter_plan);
    fixture.test_plan(options, &u32s(vec![])).await;

    // Filter with before_filter scan range
    let filter_plan = fixture.filter_plan("not_indexed >= 75", false).await;
    let options = base_options
        .clone()
        .with_scan_range_before_filter(25..125)
        .unwrap()
        .with_filter_plan(filter_plan);
    fixture
        .test_plan(options, &u32s(vec![75..100, 250..275]))
        .await;

    // Filter removes all rows specified by the scan range
    let filter_plan = fixture.filter_plan("not_indexed >= 75", false).await;
    let options = base_options
        .clone()
        .with_scan_range_before_filter(25..50)
        .unwrap()
        .with_filter_plan(filter_plan);
    fixture.test_plan(options, &u32s(vec![])).await;

    // Can filter on columns with scalar index info, if use_scalar_index is false
    let filter_plan = fixture.filter_plan("fully_indexed >= 200", false).await;
    let options = base_options.clone().with_filter_plan(filter_plan);
    fixture.test_plan(options, &u32s(vec![250..400])).await;
}

/// Fragments that share a filter share its `Arc` and one planned physical
/// filter, so a scan plans the filter once rather than once per fragment
#[tokio::test]
async fn test_filter_planned_once_per_scan() {
    let fixture = TestFixture::new().await;
    let options = FilteredReadOptions::basic_full_read(&fixture.dataset)
        .with_filter_plan(fixture.filter_plan("not_indexed >= 75", false).await);
    let read = FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), None).unwrap();
    let plan = read
        .get_or_create_plan(Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let filters = plan.filters.values().collect::<Vec<_>>();
    assert_eq!(filters.len(), 3);
    assert!(filters.iter().all(|f| Arc::ptr_eq(f, filters[0])));

    let scoped = FilteredReadStream::plan_to_scoped_fragments(
        read.plan.get().unwrap(),
        fixture.dataset.fragments(),
        &fixture.dataset,
        &options,
        FilteredReadStream::make_scan_scheduler(&fixture.dataset, &options),
        FilteredReadStream::make_base_schedulers(&fixture.dataset, &options),
        true,
    )
    .unwrap();
    assert_eq!(scoped.len(), 3);
    let physical_filter = scoped[0].physical_filter.as_ref().unwrap();
    assert!(
        scoped
            .iter()
            .all(|s| Arc::ptr_eq(s.physical_filter.as_ref().unwrap(), physical_filter))
    );
}

#[test_log::test(tokio::test)]
async fn test_filter_scalar_index() {
    let fixture = Arc::new(TestFixture::new().await);

    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    for index in ["fully_indexed", "partly_indexed"] {
        // Basic filter
        let filter_plan = fixture.filter_plan(&format!("{index} >= 200"), true).await;
        let options = base_options.clone().with_filter_plan(filter_plan);
        fixture.test_plan(options, &u32s(vec![250..400])).await;

        let filter_plan = fixture
            .filter_plan(&format!("{index} >= 230 AND {index} < 270"), true)
            .await;
        let options = base_options.clone().with_filter_plan(filter_plan);
        fixture.test_plan(options, &u32s(vec![250..270])).await;

        // Filter with before filter scan range
        let filter_plan = fixture.filter_plan(&format!("{index} < 270"), true).await;
        let options = base_options
            .clone()
            .with_scan_range_before_filter(25..125)
            .unwrap()
            .with_filter_plan(filter_plan);
        fixture
            .test_plan(options, &u32s(vec![25..100, 250..270]))
            .await;

        // Query asks for a subset of columns that does not include the
        // filter columns.
        let filter_plan = fixture.filter_plan(&format!("{index} >= 200"), true).await;
        let options = base_options
            .clone()
            .with_projection(
                fixture
                    .dataset
                    .empty_projection()
                    .union_column("not_indexed", OnMissing::Error)
                    .unwrap(),
            )
            .with_filter_plan(filter_plan);
        fixture.test_plan(options, &u32s(vec![250..400])).await;
    }
}

#[test_log::test(tokio::test)]
async fn test_filter_empty_batches() {
    let fixture = Arc::new(TestFixture::new().await);

    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    let filter_plan = fixture.filter_plan("not_indexed == 317", false).await;
    let options = base_options
        .clone()
        .with_filter_plan(filter_plan)
        .with_batch_size(10);

    let plan = fixture.make_plan(options).await;

    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();

    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 1);
}

#[test_log::test(tokio::test)]
async fn test_with_deleted_rows() {
    let fixture = Arc::new(TestFixture::new().await);

    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    // Basic full scan
    fixture
        .test_plan(
            base_options.clone().with_deleted_rows().unwrap(),
            &u32s(vec![0..100, 200..400]),
        )
        .await;

    // With only row id
    let options = base_options
        .clone()
        .with_deleted_rows()
        .unwrap()
        .with_projection(fixture.dataset.empty_projection().with_row_id());
    let plan = fixture.make_plan(options).await;
    assert_eq!(
        StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap()
            .num_rows,
        Precision::Exact(300)
    );
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let num_rows = stream
        .map_ok(|batch| batch.num_rows())
        .try_fold(0, |acc, val| std::future::ready(Ok(acc + val)))
        .await
        .unwrap();
    assert_eq!(num_rows, 300);
    let mut scanner = fixture.dataset.scan();
    scanner.with_row_id().include_deleted_rows();
    assert_eq!(scanner.count_rows().await.unwrap(), 300);

    let mut selected = RowAddrTreeMap::new();
    selected.insert_fragment(2);
    let options = base_options
        .clone()
        .with_deleted_rows()
        .unwrap()
        .with_physical_row_addr_prefilter(Arc::new(selected));
    let plan = fixture.make_plan(options.clone()).await;
    assert_eq!(
        StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap()
            .num_rows,
        Precision::Inexact(100)
    );
    fixture.test_plan(options, &u32s(vec![200..300])).await;

    let filter = fixture.filter_plan("not_indexed >= 250", false).await;
    let options = base_options
        .with_deleted_rows()
        .unwrap()
        .with_filter_plan(filter);
    let plan = fixture.make_plan(options.clone()).await;
    assert_eq!(
        StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap()
            .num_rows,
        Precision::Inexact(300)
    );
    fixture.test_plan(options, &u32s(vec![250..400])).await;
}

/// A stale (not rebuilt after a delete) index hit drops on the live view
/// and returns as a null-_rowid tombstone with with_deleted_rows
#[test_log::test(tokio::test)]
async fn test_with_deleted_rows_stale_index() {
    let fixture = Arc::new(TestFixture::new().await);
    let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

    // Row 220 is deletion-vector-deleted but still in the index
    let filter_plan = fixture.filter_plan("fully_indexed == 220", true).await;

    // Live view: the stale index hit drops
    fixture
        .test_plan(
            base_options.clone().with_filter_plan(filter_plan),
            &u32s(vec![]),
        )
        .await;

    // Physical view: the tombstone returns
    let filter_plan = fixture.filter_plan("fully_indexed == 220", true).await;
    let options = base_options
        .with_deleted_rows()
        .unwrap()
        .with_filter_plan(filter_plan);
    let plan = fixture.make_plan(options).await;
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 1);
    let batch = batches.iter().find(|b| b.num_rows() > 0).unwrap();
    let values = batch
        .column_by_name("fully_indexed")
        .unwrap()
        .as_primitive::<UInt32Type>();
    assert_eq!(values.value(0), 220);
    let row_ids = batch
        .column_by_name(ROW_ID)
        .unwrap()
        .as_primitive::<UInt64Type>();
    assert!(row_ids.is_null(0));
}

#[test]
fn test_dv_to_ranges() {
    let dv = Arc::new(DeletionVector::from_iter(vec![1]));
    let ranges = DvToValidRanges::new(dv.iter().map(|i| i as u64), 2).collect::<Vec<_>>();
    assert_eq!(ranges, vec![0..1]);
}

#[rstest]
#[case::scan(false)]
#[case::row_stream(true)]
#[tokio::test]
async fn test_physical_selection_execution_validation(#[case] row_stream: bool) {
    let fixture = TestFixture::new().await;
    let dataset = fixture.dataset.clone();
    let mut source_options = FilteredReadOptions::new(dataset.empty_projection());
    source_options.projection.with_row_addr = true;
    let source =
        Arc::new(FilteredReadExec::try_new(dataset.clone(), source_options, None).unwrap());
    let options = FilteredReadOptions::basic_full_read(&dataset)
        .with_physical_row_addr_prefilter(Arc::new(RowAddrTreeMap::from_iter([999])));
    let input = row_stream.then_some(source as Arc<dyn ExecutionPlan>);
    let plan = FilteredReadExec::try_new(dataset, options, input).unwrap();
    let error = plan
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap_err();
    assert!(error.to_string().contains("physical_row_count"), "{error}");
}

#[tokio::test]
async fn test_statistics() {
    let fixture = Arc::new(TestFixture::new().await);

    let full_options = FilteredReadOptions::basic_full_read(&fixture.dataset);
    let full_plan = fixture.make_plan(full_options.clone()).await;
    // The fixture's utf8 column is seeded from the decoder's estimate, so the
    // whole row reports a width rather than withdrawing.
    assert_eq!(
        StatisticsContext::new()
            .compute(&full_plan, &StatisticsArgs::new())
            .unwrap()
            .total_byte_size,
        Precision::Inexact(25282)
    );

    // Exclude the variable-width string. The remaining integers and vector
    // use 33 bytes per row, including parent and child validity bits.
    let projection = fixture
        .dataset
        .empty_projection()
        .union_columns(
            ["fully_indexed", "partly_indexed", "not_indexed", "vector"],
            OnMissing::Error,
        )
        .unwrap();
    let base_options = full_options.with_projection(projection);

    let plan = fixture.make_plan(base_options.clone()).await;

    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    // With no filter and no range we have an exact count
    assert_eq!(stats.num_rows, Precision::Exact(250));
    assert_eq!(stats.total_byte_size, Precision::Inexact(8250));

    // A physical selection can exclude rows within a fragment, so the
    // fragment row count is only an upper bound until the read is planned.
    let mut physical_rows = RowAddrTreeMap::new();
    physical_rows.insert_range(0..3);
    let options = base_options
        .clone()
        .with_physical_row_addr_prefilter(Arc::new(physical_rows));
    let plan = fixture.make_plan(options).await;
    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    assert_eq!(stats.num_rows, Precision::Inexact(3));

    let mut full_fragment = RowAddrTreeMap::new();
    full_fragment.insert_fragment(0);
    let plan = fixture
        .make_plan(
            base_options
                .clone()
                .with_physical_row_addr_prefilter(Arc::new(full_fragment)),
        )
        .await;
    assert_eq!(
        StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap()
            .num_rows,
        Precision::Inexact(100)
    );

    let mut source_options = FilteredReadOptions::new(fixture.dataset.empty_projection());
    source_options.projection.with_row_addr = true;
    let source = fixture.make_plan(source_options).await;
    assert_eq!(
        StatisticsContext::new()
            .compute(&source, &StatisticsArgs::new())
            .unwrap()
            .num_rows,
        Precision::Exact(250)
    );
    let stream_plan = FilteredReadExec::try_new(
        fixture.dataset.clone(),
        base_options
            .clone()
            .with_physical_row_addr_prefilter(Arc::new(RowAddrTreeMap::from_iter([0]))),
        Some(Arc::new(source)),
    )
    .unwrap();
    assert_eq!(
        StatisticsContext::new()
            .compute(&stream_plan, &StatisticsArgs::new())
            .unwrap()
            .num_rows,
        Precision::Inexact(250)
    );

    // An unfiltered scan with a before-filter range still has an exact count.
    let options = base_options
        .clone()
        .with_scan_range_before_filter(25..125)
        .unwrap();
    let plan = fixture.make_plan(options).await;
    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    assert_eq!(stats.num_rows, Precision::Exact(100));
    assert_eq!(stats.total_byte_size, Precision::Inexact(3300));

    // A scalar-index input selects rows without any expression being set, so it
    // reaches the no-filter branch above while producing a subset of what the
    // fragments hold. The count there is an upper bound, not a promise.
    let index_filter_plan = fixture.filter_plan("fully_indexed < 200", false).await;
    let index_input = fixture
        .index_input(&base_options.clone().with_filter_plan(index_filter_plan))
        .await;
    assert!(index_input.is_some(), "expected a scalar-index input");
    let plan = FilteredReadExec::try_new(
        fixture.dataset.clone(),
        base_options.clone(),
        index_input.clone(),
    )
    .unwrap();
    assert!(plan.options().full_filter.is_none() && plan.options().refine_filter.is_none());
    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    assert_eq!(stats.num_rows, Precision::Inexact(250));
    assert_eq!(stats.total_byte_size, Precision::Inexact(8250));

    // A range also caps an index-selected read without a filter expression.
    let options = base_options
        .clone()
        .with_scan_range_after_filter(0..10)
        .unwrap();
    let plan = FilteredReadExec::try_new(fixture.dataset.clone(), options, index_input).unwrap();
    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    assert_eq!(stats.num_rows, Precision::Inexact(10));
    assert_eq!(stats.total_byte_size, Precision::Inexact(330));

    // `with_deleted_rows` emits the deleted rows as well, so the node produces
    // the fragments' physical rows (300) and not the live ones (250) that
    // `Fragment::num_rows` counts. Reporting the live count would under-report
    // what a join above has to hold.
    let options = base_options.clone().with_deleted_rows().unwrap();
    let plan = fixture.make_plan(options).await;
    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    assert_eq!(stats.num_rows, Precision::Exact(300));
    // Keeping deleted rows also adds a nullable row id: 41.125 bytes per row.
    assert_eq!(stats.total_byte_size, Precision::Inexact(12338));

    // A range that starts past the end leaves nothing at all.
    let options = base_options
        .clone()
        .with_scan_range_before_filter(300..400)
        .unwrap();
    let plan = fixture.make_plan(options).await;
    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    assert_eq!(stats.num_rows, Precision::Exact(0));
    assert_eq!(stats.total_byte_size, Precision::Inexact(0));

    // With a filter, we don't know the exact count but DF can make some guesses

    // In this case DF recognizes the expression as simple and without column stats it errs on
    // the side of nothing getting filtered out.
    let options = base_options
        .clone()
        .with_filter_plan(fixture.filter_plan("not_indexed >= 200", false).await);
    let plan = fixture.make_plan(options).await;
    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    assert_eq!(stats.num_rows, Precision::Inexact(250));
    assert_eq!(stats.total_byte_size, Precision::Inexact(8250));

    // In this case DF doesn't recognize the expression as simple and so it assumes a default
    // selectivity of 0.2
    let options = base_options
        .clone()
        .with_filter_plan(fixture.filter_plan("random() < 0.5", false).await);
    let plan = fixture.make_plan(options).await;
    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    assert_eq!(stats.num_rows, Precision::Inexact(50));
    assert_eq!(stats.total_byte_size, Precision::Inexact(1650));

    // An after-filter range is a limit: the count has to follow the rows the
    // limit leaves, not the rows the unlimited scan would have read.
    let options = base_options
        .clone()
        .with_filter_plan(fixture.filter_plan("random() < 0.5", false).await)
        .with_scan_range_after_filter(0..10)
        .unwrap();
    let plan = fixture.make_plan(options).await;
    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    assert_eq!(stats.num_rows, Precision::Inexact(10));
    assert_eq!(stats.total_byte_size, Precision::Inexact(330));

    // Filter columns not part of projection, make sure statistics using correct input schema
    let options = base_options
        .clone()
        .with_filter_plan(fixture.filter_plan("not_indexed >= 200", false).await)
        .with_projection(
            fixture
                .dataset
                .empty_projection()
                // Loading a vector here regresses a bug found during development where the input schema
                // to the filter exec in statistics was incorrect.
                .union_column("vector", OnMissing::Error)
                .unwrap(),
        );
    let plan = fixture.make_plan(options).await;
    let stats = StatisticsContext::new()
        .compute(&plan, &StatisticsArgs::new())
        .unwrap();
    assert_eq!(stats.num_rows, Precision::Inexact(250));
    assert_eq!(stats.column_statistics.len(), 1);
    // Only the vector is projected, so only the vector is billed: 16 bytes of
    // values, its own validity bit and one per float, or 16.625 a row.
    // `not_indexed` is read to evaluate the filter but never output.
    assert_eq!(stats.total_byte_size, Precision::Inexact(4157));
}

#[test_log::test(tokio::test)]
async fn test_limit_offset_with_deleted_rows() {
    // This test reproduces the issue from the Python test_limit_offset[stable] failure
    // Create a simple dataset with 10 rows (0-9)
    let tmp_path = TempStrDir::default();
    let mut dataset = gen_batch()
        .col("a", array::step::<UInt32Type>())
        .into_dataset(
            tmp_path.as_str(),
            FragmentCount::from(1),
            FragmentRowCount::from(10),
        )
        .await
        .unwrap();

    // Delete rows where a > 2 AND a < 7 (should delete a=3,4,5,6)
    // This leaves: a=0,1,2,7,8,9
    dataset.delete("a > 2 AND a < 7").await.unwrap();
    let dataset = Arc::new(dataset);

    // Test offset=3, limit=1 which should return a=7 (the 4th remaining row)
    let base_options = FilteredReadOptions::basic_full_read(&dataset);
    let options = base_options.with_scan_range_before_filter(3..4).unwrap();

    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let schema = stream.schema();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch = concat_batches(&schema, &batches).unwrap();

    // This should return 1 row with a=7
    assert_eq!(
        batch.num_rows(),
        1,
        "Expected 1 row but got {}",
        batch.num_rows()
    );

    if batch.num_rows() > 0 {
        let col = batch.column(0).as_primitive::<UInt32Type>();
        assert_eq!(col.value(0), 7, "Expected a=7 but got a={}", col.value(0));
    }
}
