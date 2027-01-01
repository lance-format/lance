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

/// Gate-1 Round-5 Mandatory Fix #1:
/// When an indexed fragment-slice scan has `physical_row_addr_prefilter` set (as constructed
/// by `split.rs:1212`) and the scalar index declines (`at_most(all_rows)`), `FilteredReadExec`
/// must preserve the physical slice restriction rather than clearing `physical_selection` to
/// `all_live_rows`.
#[test_log::test(tokio::test)]
async fn test_r5_declined_index_preserves_physical_row_addr_prefilter() {
    use lance_datafusion::exec::OneShotExec;
    use lance_select::{
        IndexExprResult, RowAddrMask, RowAddrTreeMap, result::IndexExprResultWireFormat,
    };

    let tmp_path = TempStrDir::default();
    let dataset = Arc::new(
        gen_batch()
            .col("a", array::step::<UInt32Type>())
            .into_dataset(
                tmp_path.as_str(),
                FragmentCount::from(1),
                FragmentRowCount::from(100),
            )
            .await
            .unwrap(),
    );

    // Physical slice restricts the scan strictly to rows 20..35 of fragment 0.
    let slice_addrs = RowAddrTreeMap::from_iter(20u64..35u64);
    let declined_batch = IndexExprResult::at_most(RowAddrMask::all_rows())
        .serialize(
            &[0u32].into_iter().collect(),
            IndexExprResultWireFormat::ThreeVariant,
        )
        .unwrap();
    let declined_input: Arc<dyn ExecutionPlan> = Arc::new(OneShotExec::from_batch(declined_batch));

    let filter_plan =
        FilterPlan::new_refine_only(datafusion_expr::col("a").gt_eq(datafusion_expr::lit(25u32)));
    let mut options = FilteredReadOptions::basic_full_read(&dataset)
        .with_physical_row_addr_prefilter(Arc::new(slice_addrs))
        .with_filter_plan(filter_plan);
    options.scalar_index_cost_gated = true;

    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(declined_input)).unwrap();
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let schema = stream.schema();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch = concat_batches(&schema, &batches).unwrap();

    // Expect ONLY rows in intersection(slice 20..35, filter a >= 25) == 25..35 (10 rows),
    // never leaking rows 35..100 from the rest of fragment 0!
    let got: Vec<u32> = batch
        .column_by_name("a")
        .unwrap()
        .as_primitive::<UInt32Type>()
        .values()
        .to_vec();
    let expected: Vec<u32> = (25u32..35u32).collect();
    assert_eq!(got, expected);
}

/// Gate-1 Round-5 Mandatory Fix #2:
/// On a deletion-heavy fragment exceeding 65_536 physical rows, an `all_live_rows` scan
/// (including after scalar-index decline) must stream through bounded `PhysicalReadWindows`
/// instead of materializing an unbounded `Vec<Range<u64>>` for all live runs at once.
#[test_log::test(tokio::test)]
async fn test_r5_all_live_rows_oversized_deletion_fragment_uses_bounded_windows() {
    use lance_datafusion::exec::OneShotExec;
    use lance_select::{IndexExprResult, RowAddrMask, result::IndexExprResultWireFormat};

    let tmp_path = TempStrDir::default();
    // 140_000 rows in a single fragment; delete every odd row (70_000 deletions > 65_536).
    let mut dataset = gen_batch()
        .col("a", array::step::<UInt32Type>())
        .into_dataset(
            tmp_path.as_str(),
            FragmentCount::from(1),
            FragmentRowCount::from(140_000),
        )
        .await
        .unwrap();
    dataset.delete("a % 2 = 1").await.unwrap();
    let dataset = Arc::new(dataset);

    let declined_batch = IndexExprResult::at_most(RowAddrMask::all_rows())
        .serialize(
            &[0u32].into_iter().collect(),
            IndexExprResultWireFormat::ThreeVariant,
        )
        .unwrap();
    let declined_input: Arc<dyn ExecutionPlan> = Arc::new(OneShotExec::from_batch(declined_batch));

    let filter_plan = FilterPlan::new_refine_only(
        datafusion_expr::col("a").gt_eq(datafusion_expr::lit(100_000u32)),
    );
    let mut options = FilteredReadOptions::basic_full_read(&dataset).with_filter_plan(filter_plan);
    options.scalar_index_cost_gated = true;

    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(declined_input)).unwrap();
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let schema = stream.schema();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch = concat_batches(&schema, &batches).unwrap();

    // Even rows in [100_000, 140_000): 20_000 rows.
    let col = batch
        .column_by_name("a")
        .unwrap()
        .as_primitive::<UInt32Type>();
    assert_eq!(col.len(), 20_000);
    assert_eq!(col.value(0), 100_000);
    assert_eq!(col.value(col.len() - 1), 139_998);
}

/// Step 2A Finding #1 regression guard:
/// External row masks (`with_row_id_prefilter` / literal `RecordBatchExec`) and
/// `ScalarIndexPolicy::RequireFull` MUST NEVER be discarded by the realized-budget
/// fallback even when the alternating mask is accompanied by a `.filter(...)`.
#[test_log::test(tokio::test)]
async fn test_external_row_id_prefilter_and_require_full_never_discard_mask() {
    use crate::dataset::scanner::ScalarIndexPolicy;
    use crate::index::DatasetIndexExt;
    use lance_datafusion::exec::OneShotExec;
    use lance_select::{IndexExprResult, RowAddrMask, result::IndexExprResultWireFormat};

    let tmp_path = TempStrDir::default();
    let mut dataset = gen_batch()
        .col("a", array::step::<UInt32Type>())
        .into_dataset(
            tmp_path.as_str(),
            FragmentCount::from(1),
            FragmentRowCount::from(400),
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["a"],
            lance_index::IndexType::BTree,
            Some("a_idx".into()),
            &lance_index::scalar::ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let dataset = Arc::new(dataset);

    // 1. Public `with_row_id_prefilter` with alternating rows + an extra filter:
    // the external mask MUST be preserved (never dropped even though full_filter is present).
    let alternating: RowAddrTreeMap = (0u64..400).step_by(2).collect();
    let mut scanner = dataset.scan();
    scanner.with_row_id_prefilter(RowAddrMask::from_allowed(alternating));
    scanner.filter("a >= 100").unwrap();
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
    let got: Vec<u32> = batch
        .column_by_name("a")
        .unwrap()
        .as_primitive::<UInt32Type>()
        .values()
        .to_vec();
    let expected: Vec<u32> = (100u32..400).step_by(2).collect();
    assert_eq!(got, expected);

    // 2. Direct non-cost-gated `OneShotExec` literal mask + full_filter must NOT
    // trigger fallback when `scalar_index_cost_gated` is false.
    let exact_even: RowAddrTreeMap = (0u64..400).step_by(2).collect();
    let mask_batch = IndexExprResult::exact(RowAddrMask::from_allowed(exact_even))
        .serialize(
            &[0u32].into_iter().collect(),
            IndexExprResultWireFormat::ThreeVariant,
        )
        .unwrap();
    let literal_input: Arc<dyn ExecutionPlan> = Arc::new(OneShotExec::from_batch(mask_batch));
    let opts = FilteredReadOptions::basic_full_read(&dataset).with_filter_plan(
        FilterPlan::new_refine_only(datafusion_expr::col("a").gt_eq(datafusion_expr::lit(200u32))),
    );
    assert!(!opts.scalar_index_cost_gated);
    let plan = FilteredReadExec::try_new(dataset.clone(), opts, Some(literal_input)).unwrap();
    let out: Vec<RecordBatch> = plan
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let out_batch = concat_batches(&out[0].schema(), &out).unwrap();
    let out_vals: Vec<u32> = out_batch
        .column_by_name("a")
        .unwrap()
        .as_primitive::<UInt32Type>()
        .values()
        .to_vec();
    assert_eq!(out_vals, (200u32..400).step_by(2).collect::<Vec<_>>());

    // 3. `ScalarIndexPolicy::RequireFull` must leave `scalar_index_cost_gated = false`
    // and attach no cost gate to `ScalarIndexExec`.
    let mut req_scanner = dataset.scan();
    req_scanner
        .scalar_index_policy(ScalarIndexPolicy::RequireFull)
        .filter("a >= 0")
        .unwrap();
    let req_plan = req_scanner.create_plan().await.unwrap();
    let mut found_fr = false;
    let _ = req_plan.apply(|node| {
        if let Some(fr) = node.downcast_ref::<FilteredReadExec>() {
            found_fr = true;
            assert!(!fr.options().scalar_index_cost_gated);
            if let Some(si) = fr
                .index_input()
                .and_then(|i| i.downcast_ref::<crate::io::exec::scalar_index::ScalarIndexExec>())
            {
                assert!(si.cost_gate().is_none());
            }
        }
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    });
    assert!(found_fr);
}

/// When an evaluated exact `AllowList` exceeds `working_set_cap_bytes` (so global
/// `plan_scan` range expansion would blow the working set), `FilteredReadExec`
/// must stream the mask through `physical_selection` / `FragmentOpener` rather
/// than discarding the index mask, while still honoring deletions and uncovered
/// fragments.
#[test_log::test(tokio::test)]
async fn test_large_allow_list_streams_via_physical_selection_with_deletions_and_uncovered() {
    use lance_datafusion::exec::OneShotExec;
    use lance_select::{IndexExprResult, RowAddrMask, result::IndexExprResultWireFormat};

    let tmp_path = TempStrDir::default();
    // 2 fragments of 200 rows each (fragment 0 covered, fragment 1 uncovered).
    let mut dataset = gen_batch()
        .col("a", array::step::<UInt32Type>())
        .into_dataset(
            tmp_path.as_str(),
            FragmentCount::from(2),
            FragmentRowCount::from(200),
        )
        .await
        .unwrap();
    // Delete every 10th row across both fragments.
    dataset.delete("a % 10 = 0").await.unwrap();
    let dataset = Arc::new(dataset);

    // Exact AllowList covering only fragment 0 with every even row (100 runs).
    let allowed: RowAddrTreeMap = (0u64..200).step_by(2).collect();
    let applicable: RoaringBitmap = [0u32].into_iter().collect();
    let index_batch = IndexExprResult::exact(RowAddrMask::from_allowed(allowed))
        .serialize(&applicable, IndexExprResultWireFormat::ThreeVariant)
        .unwrap();
    let index_input: Arc<dyn ExecutionPlan> = Arc::new(OneShotExec::from_batch(index_batch));

    // `full_filter = (a % 2 = 0)` applies to uncovered fragment 1; covered fragment 0
    // has `refine_filter = None` (exact index match skips recheck).
    let full_filter =
        (datafusion_expr::col("a") % datafusion_expr::lit(2u32)).eq(datafusion_expr::lit(0u32));
    let mut options = FilteredReadOptions::basic_full_read(&dataset)
        .with_filter(None, Some(full_filter))
        .unwrap();
    options.scalar_index_cost_gated = true;

    // Directly exercise `FilteredReadInternalPlan::from_streaming_allow_list` via
    // `FilteredReadExec::with_plan` and verify exact parity with expected live even rows.
    let evaluated = EvaluatedIndex {
        index_result: IndexExprResult::exact(RowAddrMask::from_allowed(
            (0u64..200).step_by(2).collect(),
        )),
        applicable_fragments: applicable,
    };
    let streaming_plan = FilteredReadInternalPlan::from_streaming_allow_list(
        dataset.fragments().as_slice(),
        &options,
        &evaluated,
    );
    assert!(streaming_plan.physical_selection.is_some());
    assert!(streaming_plan.rows.is_empty());
    assert!(!streaming_plan.filters.contains_key(&0));
    assert!(streaming_plan.filters.contains_key(&1));

    let exec = FilteredReadExec::try_new(dataset.clone(), options, Some(index_input))
        .unwrap()
        .with_plan(streaming_plan.to_external_plan(dataset.fragments().as_slice()))
        .await
        .unwrap();
    let batches: Vec<RecordBatch> = exec
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
    let got: Vec<u32> = batch
        .column_by_name("a")
        .unwrap()
        .as_primitive::<UInt32Type>()
        .values()
        .to_vec();
    let expected: Vec<u32> = (0u32..400).filter(|a| a % 2 == 0 && a % 10 != 0).collect();
    assert_eq!(got, expected);
}

/// Shared 4-fragment dense bitmap AllowList fixture used by streaming-dispatch,
/// plan-export, and fragmented physical-prefilter tests. Within each fragment,
/// rows `[0..40_000)` have `tag = 0` (1 contiguous run/fragment) and
/// `[40_000..frag_rows)` have `tag = 1`.
async fn setup_dense_allow_list_fixture(
    frag_rows: i32,
    apply_alternating_deletions: bool,
    filter: &str,
) -> (
    TempStrDir,
    Arc<Dataset>,
    FilteredReadOptions,
    ScalarIndexExec,
) {
    use arrow_schema::Field;

    let tmp_path = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tag", DataType::Int32, false),
    ]));
    let batches: Vec<std::result::Result<RecordBatch, arrow_schema::ArrowError>> = (0..4)
        .map(|f| {
            let base = f * frag_rows;
            let ids: Vec<i32> = (0..frag_rows).map(|i| base + i).collect();
            let tags: Vec<i32> = (0..frag_rows)
                .map(|i| if i < 40_000 { 0 } else { 1 })
                .collect();
            Ok(RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(Int32Array::from(tags)),
                ],
            )
            .unwrap())
        })
        .collect();
    let reader = RecordBatchIterator::new(batches.into_iter(), schema.clone());
    let mut dataset = Dataset::write(
        reader,
        tmp_path.as_str(),
        Some(WriteParams {
            max_rows_per_file: frag_rows as usize,
            max_rows_per_group: frag_rows as usize,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["tag"],
            lance_index::IndexType::Bitmap,
            Some("tag_idx".into()),
            &lance_index::scalar::ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    if apply_alternating_deletions {
        dataset.delete("tag = 0 AND id % 2 = 0").await.unwrap();
    }
    let dataset = Arc::new(dataset);

    let (options, si) = extract_filtered_read_and_scalar_index(&dataset, filter).await;
    (tmp_path, dataset, options, si)
}

async fn extract_filtered_read_and_scalar_index(
    dataset: &Arc<Dataset>,
    filter: &str,
) -> (FilteredReadOptions, ScalarIndexExec) {
    let mut scanner = dataset.scan();
    scanner.project(&["id"]).unwrap().filter(filter).unwrap();
    let scanner_plan = scanner.create_plan().await.unwrap();
    let mut extracted: Option<(FilteredReadOptions, ScalarIndexExec)> = None;
    let _ = scanner_plan.apply(|node| {
        if let Some(fr) = node.downcast_ref::<FilteredReadExec>()
            && let Some(si) = fr
                .index_input()
                .and_then(|i| i.downcast_ref::<ScalarIndexExec>())
        {
            extracted = Some((
                fr.options().clone(),
                si.with_cost_gate(si.cost_gate().cloned()),
            ));
        }
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    });
    extracted.expect("expected FilteredReadExec + ScalarIndexExec")
}

fn with_tight_working_set_cap(si: &ScalarIndexExec, cap_bytes: u64) -> ScalarIndexExec {
    let mut gate = si.cost_gate().expect("scanner attaches cost gate").clone();
    gate.working_set_cap_bytes = cap_bytes;
    si.with_cost_gate(Some(gate))
}

async fn collect_id_values(exec: &FilteredReadExec) -> Vec<i32> {
    let out_batches: Vec<RecordBatch> = exec
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let batch = concat_batches(&out_batches[0].schema(), &out_batches).unwrap();
    batch
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values()
        .to_vec()
}

/// End-to-end automatic dispatch test (NO `with_plan` injection): a dense contiguous
/// bitmap `AllowList` across 4 fragments with 50% alternating deletions has only 4
/// pre-deletion runs but ~80,000 post-deletion split runs. Under a 5 MiB working-set
/// cap, `ScalarIndexExec` admits the compact bitmap index while `FilteredReadExec`
/// automatically detects cumulative deletion splits in `realized_mask_exceeds_working_set_cap`
/// and dispatches `FilteredReadInternalPlan::from_streaming_allow_list` on its own.
#[test_log::test(tokio::test)]
async fn test_dense_allow_list_with_scattered_deletions_auto_dispatches_streaming() {
    let frag_rows = 60_000i32;
    let (_tmp_path, dataset, options, si) =
        setup_dense_allow_list_fixture(frag_rows, true, "tag = 0").await;
    let tight_si = with_tight_working_set_cap(&si, 5_000_000);

    // Execute WITHOUT `with_plan`: tests genuine automatic dispatch in `obtain_stream`.
    let exec =
        FilteredReadExec::try_new(dataset.clone(), options, Some(Arc::new(tight_si))).unwrap();
    let ids = collect_id_values(&exec).await;
    assert_eq!(ids.len(), 80_000);
    assert!(
        ids.iter()
            .all(|&id| id % 2 == 1 && (id % frag_rows) < 40_000)
    );

    // Confirm `obtain_stream` automatically cached a streaming `physical_selection` plan
    // with an empty global `rows` map.
    let cached_plan = exec
        .plan
        .get()
        .expect("obtain_stream must populate plan_cell");
    assert!(
        cached_plan.physical_selection.is_some(),
        "dense AllowList split by cumulative deletions must auto-dispatch streaming"
    );
    assert!(
        cached_plan.rows.is_empty(),
        "streaming AllowList plan must not materialize global fragment range maps"
    );
}

#[tokio::test]
async fn test_dense_allow_list_with_scattered_deletions_export_then_execute() {
    let frag_rows = 80_000i32;
    let (_tmp_path, dataset, options, si) =
        setup_dense_allow_list_fixture(frag_rows, true, "tag = 0").await;
    let tight_si = with_tight_working_set_cap(&si, 5_000_000);
    let declined_si = with_tight_working_set_cap(&si, 1);

    // Export plan BEFORE execution: must share the realized memory guard instead
    // of materializing a global BTreeMap<u32, Vec<Range<u64>>>.
    let exec =
        FilteredReadExec::try_new(dataset.clone(), options.clone(), Some(Arc::new(tight_si)))
            .unwrap();
    let exported = exec
        .get_or_create_plan(Arc::new(TaskContext::default()))
        .await
        .unwrap();

    let cached_plan = exec
        .plan
        .get()
        .expect("get_or_create_plan must populate plan_cell");
    assert!(
        cached_plan.physical_selection.is_some(),
        "exported plan must stay on bounded streaming physical_selection"
    );
    assert!(
        cached_plan.rows.is_empty(),
        "exported plan must not materialize global fragment range maps"
    );
    assert_eq!(exported.rows.iter().count(), 4);
    for (_, sel) in exported.rows.iter() {
        let RowAddrSelection::Partial(bm) = sel else {
            panic!("exported streaming AllowList must preserve explicit Partial bitmaps");
        };
        assert_eq!(bm.len(), 40_000);
    }

    // Subsequent execution on the same node uses the cached streaming plan and
    // returns exact live rows.
    let ids = collect_id_values(&exec).await;
    assert_eq!(ids.len(), 80_000);
    assert!(
        ids.iter()
            .all(|&id| id % 2 == 1 && (id % frag_rows) < 40_000)
    );

    // Re-importing the exported plan into a remote/distributed worker via
    // `with_plan` also yields exact live rows.
    let imported = FilteredReadExec::try_new(dataset.clone(), options.clone(), None)
        .unwrap()
        .with_plan(exported)
        .await
        .unwrap();
    assert_eq!(collect_id_values(&imported).await, ids);

    // Also verify declined index (`all_live_rows == true`) exports `Full`
    // fragment selections and round-trips exact live rows through `with_plan`.
    let declined_exec = FilteredReadExec::try_new(
        dataset.clone(),
        options.clone(),
        Some(Arc::new(declined_si)),
    )
    .unwrap();
    let declined_exported = declined_exec
        .get_or_create_plan(Arc::new(TaskContext::default()))
        .await
        .unwrap();
    assert!(declined_exec.plan.get().unwrap().all_live_rows);
    assert_eq!(declined_exported.rows.iter().count(), 4);
    assert!(
        declined_exported
            .rows
            .iter()
            .all(|(_, sel)| matches!(sel, RowAddrSelection::Full))
    );
    let declined_imported = FilteredReadExec::try_new(dataset, options, None)
        .unwrap()
        .with_plan(declined_exported)
        .await
        .unwrap();
    assert_eq!(collect_id_values(&declined_imported).await, ids);
}

/// A fragmented `physical_row_addr_prefilter` selecting alternating rows inside
/// contiguous bitmap matches must not bypass `realized_mask_exceeds_working_set_cap`
/// or materialize global range maps on either `execute()` or `get_or_create_plan()`.
#[test_log::test(tokio::test)]
async fn test_dense_allow_list_with_fragmented_physical_prefilter_auto_dispatches_streaming() {
    let frag_rows = 60_000i32;
    let (_tmp_path, dataset, base_options, si) =
        setup_dense_allow_list_fixture(frag_rows, false, "tag = 0").await;

    let mut prefilter = RowAddrTreeMap::new();
    for fid in 0..4u32 {
        let odd_rows: RoaringBitmap = (1..frag_rows as u32).step_by(2).collect();
        prefilter.insert_bitmap(fid, odd_rows);
    }
    let options = base_options.with_physical_row_addr_prefilter(Arc::new(prefilter));
    let tight_si_exec = with_tight_working_set_cap(&si, 5_000_000);
    let tight_si_export = with_tight_working_set_cap(&si, 5_000_000);

    // 1. Direct `execute()` auto-dispatches bounded streaming `physical_selection`.
    let exec = FilteredReadExec::try_new(
        dataset.clone(),
        options.clone(),
        Some(Arc::new(tight_si_exec)),
    )
    .unwrap();
    let ids = collect_id_values(&exec).await;
    assert_eq!(ids.len(), 80_000);
    assert!(
        ids.iter()
            .all(|&id| id % 2 == 1 && (id % frag_rows) < 40_000)
    );
    let cached_exec = exec.plan.get().expect("execute must populate plan_cell");
    assert!(
        cached_exec.physical_selection.is_some(),
        "fragmented physical prefilter must auto-dispatch bounded streaming physical_selection"
    );
    assert!(
        cached_exec.rows.is_empty(),
        "streaming physical prefilter plan must not materialize global fragment range maps"
    );

    // 2. `get_or_create_plan()` exports the exact intersected Partial bitmaps
    // without materializing global range maps and round-trips via `with_plan`.
    let export_exec = FilteredReadExec::try_new(
        dataset.clone(),
        options.clone(),
        Some(Arc::new(tight_si_export)),
    )
    .unwrap();
    let exported = export_exec
        .get_or_create_plan(Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let cached_export = export_exec
        .plan
        .get()
        .expect("get_or_create_plan must populate plan_cell");
    assert!(cached_export.physical_selection.is_some());
    assert!(cached_export.rows.is_empty());
    assert_eq!(exported.rows.iter().count(), 4);
    for (_, sel) in exported.rows.iter() {
        let RowAddrSelection::Partial(bm) = sel else {
            panic!("exported prefiltered streaming AllowList must preserve Partial bitmaps");
        };
        assert_eq!(bm.len(), 20_000);
    }
    let imported = FilteredReadExec::try_new(dataset.clone(), options, None)
        .unwrap()
        .with_plan(exported)
        .await
        .unwrap();
    assert_eq!(collect_id_values(&imported).await, ids);

    // 3. Negated `BlockList` (`tag != 1`) with the same fragmented prefilter
    // falls back to bounded `physical_selection` streaming with full_filter.
    let (_tmp2, ds2, neg_base_options, neg_si) =
        setup_dense_allow_list_fixture(frag_rows, false, "tag != 1").await;
    let mut neg_prefilter = RowAddrTreeMap::new();
    for fid in 0..4u32 {
        let odd_rows: RoaringBitmap = (1..frag_rows as u32).step_by(2).collect();
        neg_prefilter.insert_bitmap(fid, odd_rows);
    }
    let neg_options = neg_base_options.with_physical_row_addr_prefilter(Arc::new(neg_prefilter));
    let neg_tight_si = with_tight_working_set_cap(&neg_si, 5_000_000);
    let neg_exec =
        FilteredReadExec::try_new(ds2, neg_options, Some(Arc::new(neg_tight_si))).unwrap();
    let neg_ids = collect_id_values(&neg_exec).await;
    assert_eq!(neg_ids, ids);
    let neg_cached = neg_exec.plan.get().expect("plan populated on execute");
    assert!(neg_cached.physical_selection.is_some());
    assert!(neg_cached.rows.is_empty());
}

/// Opposite of `S1c`: a fragmented alternating index bitmap paired with a
/// small contiguous `physical_row_addr_prefilter` must intersect/subtract
/// directly against the bitmap without materializing a full `bitmap_to_ranges`
/// scratch vector, across both `execute()` and `get_or_create_plan()`.
#[test_log::test(tokio::test)]
async fn test_fragmented_index_with_contiguous_physical_prefilter_execute_and_export() {
    use crate::dataset::WriteParams;
    use arrow_array::{Int32Array, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema};

    // Direct parity check for zero-temp-allocation bitmap range helpers,
    // including u32::MAX and ranges extending past u32::MAX.
    let mut sample_bm = RoaringBitmap::new();
    sample_bm.insert_range(2..5);
    sample_bm.insert(10);
    sample_bm.insert(u32::MAX);
    let sample_ranges = vec![
        0..4,
        4..12,
        100..200,
        u64::from(u32::MAX)..(u64::from(u32::MAX) + 5),
    ];
    let bm_ranges = bitmap_to_ranges(&sample_bm);
    assert_eq!(
        FilteredReadStream::intersect_ranges_with_bitmap(&sample_ranges, &sample_bm),
        FilteredReadStream::intersect_ranges(&sample_ranges, &bm_ranges),
    );
    assert_eq!(
        FilteredReadStream::subtract_bitmap_from_ranges(&sample_ranges, &sample_bm),
        FilteredReadStream::subtract_ranges(&sample_ranges, &bm_ranges),
    );

    // End-to-end fragmented alternating Bitmap index (25% selectivity, tag = i % 4)
    // paired with a small contiguous physical prefilter (first 4,096 rows per frag).
    let frag_rows = 60_000i32;
    let total_rows = frag_rows * 4;
    let tmp_path = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tag", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..total_rows)),
            Arc::new(Int32Array::from_iter_values((0..total_rows).map(|i| i % 4))),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        tmp_path.as_str(),
        Some(WriteParams {
            max_rows_per_file: frag_rows as usize,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["tag"],
            lance_index::IndexType::Bitmap,
            Some("tag_bm".into()),
            &lance_index::scalar::ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let dataset = Arc::new(dataset);

    let mut prefilter = RowAddrTreeMap::new();
    for fid in 0..4u32 {
        let mut bm = RoaringBitmap::new();
        bm.insert_range(0..4_096);
        prefilter.insert_bitmap(fid, bm);
    }
    let prefilter = Arc::new(prefilter);

    // 1. AllowList (`tag = 0`): 1,024 matching rows per fragment = 4,096 total.
    let (base_options, si) = extract_filtered_read_and_scalar_index(&dataset, "tag = 0").await;
    let options = base_options.with_physical_row_addr_prefilter(prefilter.clone());
    // Cap large enough for the 4,096 intersected runs (~262 KiB) while smaller
    // than the full 60,000 raw index runs across 4 fragments (~3.84 MiB).
    let cap_bytes = 1_500_000;
    let exec = FilteredReadExec::try_new(
        dataset.clone(),
        options.clone(),
        Some(Arc::new(with_tight_working_set_cap(&si, cap_bytes))),
    )
    .unwrap();
    let ids = collect_id_values(&exec).await;
    assert_eq!(ids.len(), 4_096);
    assert!(
        ids.iter()
            .all(|&id| id % 4 == 0 && (id % frag_rows) < 4_096)
    );

    let export_exec = FilteredReadExec::try_new(
        dataset.clone(),
        options.clone(),
        Some(Arc::new(with_tight_working_set_cap(&si, cap_bytes))),
    )
    .unwrap();
    let exported = export_exec
        .get_or_create_plan(Arc::new(TaskContext::default()))
        .await
        .unwrap();
    assert_eq!(exported.rows.iter().count(), 4);
    let imported = FilteredReadExec::try_new(dataset.clone(), options, None)
        .unwrap()
        .with_plan(exported)
        .await
        .unwrap();
    assert_eq!(collect_id_values(&imported).await, ids);

    // 2. BlockList (`tag != 1`): 3,072 matching rows per fragment = 12,288 total.
    let (neg_base_options, neg_si) =
        extract_filtered_read_and_scalar_index(&dataset, "tag != 1").await;
    let neg_options = neg_base_options.with_physical_row_addr_prefilter(prefilter);
    let neg_exec = FilteredReadExec::try_new(
        dataset.clone(),
        neg_options.clone(),
        Some(Arc::new(with_tight_working_set_cap(&neg_si, cap_bytes))),
    )
    .unwrap();
    let neg_ids = collect_id_values(&neg_exec).await;
    assert_eq!(neg_ids.len(), 12_288);
    assert!(
        neg_ids
            .iter()
            .all(|&id| id % 4 != 1 && (id % frag_rows) < 4_096)
    );
    let neg_export_exec = FilteredReadExec::try_new(
        dataset.clone(),
        neg_options.clone(),
        Some(Arc::new(with_tight_working_set_cap(&neg_si, cap_bytes))),
    )
    .unwrap();
    let neg_exported = neg_export_exec
        .get_or_create_plan(Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let neg_imported = FilteredReadExec::try_new(dataset, neg_options, None)
        .unwrap()
        .with_plan(neg_exported)
        .await
        .unwrap();
    assert_eq!(collect_id_values(&neg_imported).await, neg_ids);
}

/// Nested struct field (`meta.ts`) BTree predicate declined by the cost gate
/// must preserve the scanner's original parsed `get_field(meta, 'ts')`
/// `full_filter` (never reconstructing SQL from `SargableQuery`) and return
/// exact live rows.
#[test_log::test(tokio::test)]
async fn test_nested_struct_btree_cost_gate_decline_preserves_full_filter() {
    use crate::dataset::WriteParams;
    use arrow_array::{Int32Array, RecordBatchIterator, StructArray};
    use arrow_schema::{DataType, Field, Fields, Schema};

    let tmp_path = TempStrDir::default();
    let meta_fields = Fields::from(vec![Field::new("ts", DataType::Int32, false)]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("meta", DataType::Struct(meta_fields.clone()), false),
    ]));
    let n = 40_000i32;
    let ids = Arc::new(Int32Array::from_iter_values(0..n));
    let ts_vals = Arc::new(Int32Array::from_iter_values((0..n).map(|i| (i * 7) % 1000)));
    let meta = Arc::new(StructArray::new(meta_fields, vec![ts_vals], None));
    let batch = RecordBatch::try_new(schema.clone(), vec![ids, meta]).unwrap();

    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        tmp_path.as_str(),
        Some(WriteParams {
            max_rows_per_file: 10_000,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["meta.ts"],
            lance_index::IndexType::BTree,
            Some("meta_ts_idx".into()),
            &lance_index::scalar::ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    // Broad predicate `meta.ts >= 100` (90% selectivity) exercises cost-gate
    // decline -> full_filter fallback on a nested struct field.
    let mut ref_scan = dataset.scan();
    ref_scan.project(&["id"]).unwrap();
    ref_scan.filter("meta.ts >= 100").unwrap();
    ref_scan.use_scalar_index(false);
    let ref_batches: Vec<RecordBatch> = ref_scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let ref_batch = concat_batches(&ref_batches[0].schema(), &ref_batches).unwrap();
    let expected: Vec<i32> = ref_batch
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values()
        .to_vec();

    // Force decline via tiny working_set_cap on the scanner's ScalarIndexExec
    // while leaving `FilteredReadExec`'s original `full_filter` untouched.
    let dataset = Arc::new(dataset);
    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap();
    scan.filter("meta.ts >= 100").unwrap();
    let scanner_plan = scan.create_plan().await.unwrap();
    let mut extracted: Option<(FilteredReadOptions, ScalarIndexExec)> = None;
    let _ = scanner_plan.apply(|node| {
        if let Some(fr) = node.downcast_ref::<FilteredReadExec>()
            && let Some(si) = fr
                .index_input()
                .and_then(|i| i.downcast_ref::<ScalarIndexExec>())
        {
            let mut decline_gate = si.cost_gate().expect("scanner attaches cost gate").clone();
            decline_gate.working_set_cap_bytes = 1;
            extracted = Some((fr.options().clone(), si.with_cost_gate(Some(decline_gate))));
        }
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    });
    let (options, declined_si) =
        extracted.expect("expected FilteredReadExec + ScalarIndexExec for meta.ts BTree");
    let declined_exec =
        FilteredReadExec::try_new(dataset, options, Some(Arc::new(declined_si))).unwrap();
    let got_batches: Vec<RecordBatch> = declined_exec
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert!(
        declined_exec
            .plan
            .get()
            .expect("plan populated on execute")
            .all_live_rows,
        "cost gate must decline nested meta.ts BTree and fall back to full_filter"
    );
    let got_batch = concat_batches(&got_batches[0].schema(), &got_batches).unwrap();
    let got: Vec<i32> = got_batch
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values()
        .to_vec();
    assert_eq!(got, expected);
    assert_eq!(got.len(), 36_000);
}
