// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[rstest]
#[case::uncontended(false)]
#[case::reallocated(true)]
#[tokio::test]
async fn test_staged_create_index_follows_fragment_allocation(
    #[case] racer: bool,
    #[values(IndexType::BTree, IndexType::Scalar)] index_type: IndexType,
    #[values(false, true)] stable: bool,
) {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: stable,
            ..Default::default()
        })
        .execute(vec![record_batch!(("id", Int32, [0, 1])).unwrap()])
        .await
        .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let mut tx = dataset.begin_transaction().await.unwrap();
    tx.append(vec![record_batch!(("id", Int32, [7, 8, 9])).unwrap()])
        .await
        .unwrap();
    tx.create_index(&["id"], index_type, Some("by_id".into()), &params)
        .await
        .unwrap();
    if racer {
        let mut other = dataset.begin_transaction().await.unwrap();
        other
            .append(vec![record_batch!(("id", Int32, [2])).unwrap()])
            .await
            .unwrap();
        other.commit().await.unwrap();
    }
    let committed = tx.commit().await.unwrap();
    let indices = load_all_indices(&committed).await.unwrap();
    let by_id: Vec<_> = indices
        .iter()
        .filter(|index| index.name == "by_id")
        .collect();
    assert_eq!(by_id.len(), 2);
    let committed_seg = by_id
        .iter()
        .find(|index| index.local_fragment_aliases.is_empty())
        .expect("committed segment");
    assert_eq!(
        committed_seg.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0]))
    );
    let local_seg = by_id
        .iter()
        .find(|index| !index.local_fragment_aliases.is_empty())
        .expect("local segment");
    let covered = local_seg.fragment_bitmap.as_ref().unwrap();
    let committed_id = covered.iter().next().unwrap();
    assert_eq!(covered.len(), 1);
    assert_eq!(committed_id, if racer { 2 } else { 1 });
    assert_eq!(
        local_seg.local_fragment_aliases.get(&0),
        Some(&committed_id)
    );
    assert_eq!(local_seg.results_are_row_addrs(), stable);
    assert_ne!(
        committed.manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
        0
    );
    assert_ne!(
        committed.manifest.writer_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
        0
    );
    assert_eq!(
        committed
            .count_indexed_rows("by_id", "id >= 0", None, Some(&[0, committed_id]))
            .await
            .unwrap(),
        5
    );
    assert_eq!(
        committed
            .count_indexed_rows("by_id", "id >= 7", None, Some(&[committed_id]))
            .await
            .unwrap(),
        3
    );
}

#[rstest]
#[tokio::test]
async fn test_staged_create_index_extends_existing_index_and_clears_aliases_on_maintenance(
    #[values(false, true)] stable: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: stable,
            ..Default::default()
        })
        .execute(vec![record_batch!(("id", Int32, [0, 1])).unwrap()])
        .await
        .unwrap();
    let params = ScalarIndexParams::default();
    dataset
        .create_index(&["id"], IndexType::BTree, None, &params, false)
        .await
        .unwrap();

    let mut first = dataset.begin_transaction().await.unwrap();
    first
        .append(vec![record_batch!(("id", Int32, [2, 3])).unwrap()])
        .await
        .unwrap();
    first
        .append(vec![record_batch!(("id", Int32, [4, 5])).unwrap()])
        .await
        .unwrap();
    first.extend_index("id_idx").await.unwrap();

    let mut second = dataset.begin_transaction().await.unwrap();
    second
        .append(vec![record_batch!(("id", Int32, [6, 7])).unwrap()])
        .await
        .unwrap();
    second.extend_index("id_idx").await.unwrap();
    second
        .append(vec![record_batch!(("id", Int32, [8, 9])).unwrap()])
        .await
        .unwrap();
    second.extend_index("id_idx").await.unwrap();

    first.commit().await.unwrap();
    let mut committed = second.commit().await.unwrap();
    let segments = committed.load_indices_by_name("id_idx").await.unwrap();
    assert_eq!(segments.len(), 4);
    let indexed_ids: Vec<u32> = committed.manifest.fragments[1..]
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    assert_eq!(indexed_ids, vec![1, 2, 3, 4]);
    assert_eq!(
        committed
            .count_indexed_rows("id_idx", "id >= 2", None, Some(&indexed_ids))
            .await
            .unwrap(),
        8
    );

    compact_files(
        &mut committed,
        CompactionOptions {
            target_rows_per_fragment: 100,
            excluded_fragment_ids: vec![0, 3, 4],
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let after_compact = Dataset::open(dir.as_str()).await.unwrap();
    let compacted_seg = load_all_indices(&after_compact)
        .await
        .unwrap()
        .iter()
        .find(|segment| segment.fragment_bitmap == Some(RoaringBitmap::from_iter([5])))
        .expect("compacted segment")
        .clone();
    assert!(compacted_seg.local_fragment_aliases.is_empty());
    assert_ne!(
        after_compact.manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
        0
    );
    assert_eq!(
        after_compact
            .count_indexed_rows("id_idx", "id >= 2", None, Some(&[3, 4, 5]))
            .await
            .unwrap(),
        8
    );

    committed
        .optimize_indices(&OptimizeOptions::merge(4))
        .await
        .unwrap();
    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(
        reopened.manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
        0
    );
    assert_eq!(
        reopened.manifest.writer_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
        0
    );
    let all_ids: Vec<u32> = reopened
        .manifest
        .fragments
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    assert_eq!(
        reopened
            .count_indexed_rows("id_idx", "id >= 2", None, Some(&all_ids))
            .await
            .unwrap(),
        8
    );
}

#[tokio::test]
async fn test_staged_create_index_rejects_unsupported_inputs() {
    let mut dataset = InsertBuilder::new("memory://")
        .execute(vec![
            record_batch!(("id", Int32, [0, 1]), ("text", Utf8, ["alpha", "beta"])).unwrap(),
        ])
        .await
        .unwrap();
    let params = ScalarIndexParams::default();
    dataset
        .create_index(&["id"], IndexType::BTree, None, &params, false)
        .await
        .unwrap();
    let inverted_scalar = ScalarIndexParams::new("inverted".to_string());
    let inverted_params = InvertedIndexParams::default();
    let minhash_params = ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh);
    let fm_params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
    let vector_params = VectorIndexParams::ivf_pq(1, 8, 1, MetricType::L2, 2);
    let mut tx = dataset.begin_transaction().await.unwrap();
    // Existing index already covers all committed fragments and nothing is staged yet:
    // extend_index is a no-op.
    tx.extend_index("id_idx").await.unwrap();
    assert!(tx.state.steps.is_empty());
    // Extending a non-existent index fails with Error::Index.
    let missing_index = tx.extend_index("no_such_index").await.unwrap_err();
    assert!(
        matches!(missing_index, Error::Index { .. }),
        "{missing_index}"
    );
    // Creating an index whose name already exists fails with Error::Index.
    let duplicate_name = tx
        .create_index(&["id"], IndexType::BTree, None, &params)
        .await
        .unwrap_err();
    assert!(
        matches!(duplicate_name, Error::Index { .. }),
        "{duplicate_name}"
    );

    let batch = record_batch!(("id", Int32, [2, 3]), ("text", Utf8, ["gamma", "delta"])).unwrap();
    tx.append(vec![batch]).await.unwrap();
    for error in [
        tx.create_index(&["text"], IndexType::Inverted, None, &inverted_params)
            .await
            .unwrap_err(),
        tx.create_index(&["text"], IndexType::Scalar, None, &inverted_scalar)
            .await
            .unwrap_err(),
        tx.create_index(&["id"], IndexType::MinHashLsh, None, &minhash_params)
            .await
            .unwrap_err(),
        tx.create_index(&["id"], IndexType::Fm, None, &fm_params)
            .await
            .unwrap_err(),
        tx.create_index(&["id"], IndexType::IvfPq, None, &vector_params)
            .await
            .unwrap_err(),
    ] {
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    }
    let missing_col = tx
        .create_index(&["missing"], IndexType::BTree, None, &params)
        .await
        .unwrap_err();
    assert!(matches!(missing_col, Error::Index { .. }), "{missing_col}");
    // Failed create_index / extend_index attempts leave the staged transaction intact.
    assert_eq!(tx.state.steps.len(), 1);
    assert!(!tx.state.requires_original_version);

    tx.extend_index("id_idx").await.unwrap();
    assert_eq!(tx.state.steps.len(), 2);
    // Calling extend_index again when coverage is already complete is a no-op.
    tx.extend_index("id_idx").await.unwrap();
    assert_eq!(tx.state.steps.len(), 2);

    let committed = tx.commit().await.unwrap();
    assert_eq!(ids(&committed).await, [0, 1, 2, 3]);
}

#[rstest]
#[case::bitmap(IndexType::Bitmap, BuiltinIndexType::Bitmap, "id = 7", vec![7])]
#[case::zonemap(IndexType::ZoneMap, BuiltinIndexType::ZoneMap, "id >= 7", vec![7, 8, 9, 10])]
#[case::bloomfilter(IndexType::BloomFilter, BuiltinIndexType::BloomFilter, "id = 9", vec![9])]
#[tokio::test]
async fn test_staged_create_index_scalar_plugins_rebase_and_compact(
    #[case] index_type: IndexType,
    #[case] builtin: BuiltinIndexType,
    #[case] filter: &str,
    #[case] expected: Vec<i32>,
) {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![record_batch!(("id", Int32, [0, 1])).unwrap()])
        .await
        .unwrap();
    let params = ScalarIndexParams::for_builtin(builtin);
    let mut tx = dataset.begin_transaction().await.unwrap();
    tx.append(vec![record_batch!(("id", Int32, [7, 8])).unwrap()])
        .await
        .unwrap();
    tx.append(vec![record_batch!(("id", Int32, [9, 10])).unwrap()])
        .await
        .unwrap();
    tx.create_index(&["id"], index_type, Some("by_id".into()), &params)
        .await
        .unwrap();

    // Concurrent append shifts the staged fragments from ids 1, 2 to ids 2, 3.
    let mut racer = dataset.begin_transaction().await.unwrap();
    racer
        .append(vec![record_batch!(("id", Int32, [2, 3])).unwrap()])
        .await
        .unwrap();
    racer.commit().await.unwrap();

    let mut committed = tx.commit().await.unwrap();
    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    let indices = load_all_indices(&reopened).await.unwrap();
    let by_id: Vec<_> = indices.iter().filter(|i| i.name == "by_id").collect();
    assert_eq!(by_id.len(), 2);
    let committed_seg = by_id
        .iter()
        .find(|i| i.local_fragment_aliases.is_empty())
        .expect("committed segment");
    assert_eq!(
        committed_seg.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0]))
    );
    let local_seg = by_id
        .iter()
        .find(|i| !i.local_fragment_aliases.is_empty())
        .expect("local segment");
    assert_eq!(local_seg.local_fragment_aliases.get(&0), Some(&2));
    assert_eq!(local_seg.local_fragment_aliases.get(&1), Some(&3));

    async fn query_ids(dataset: &Dataset, filter: &str, use_index: bool) -> Vec<i32> {
        let mut scan = dataset.scan();
        scan.project(&["id"])
            .unwrap()
            .filter(filter)
            .unwrap()
            .use_scalar_index(use_index);
        if use_index {
            let plan = scan.explain_plan(true).await.unwrap();
            assert!(
                plan.contains("ScalarIndexQuery") || plan.contains("MaterializeIndex"),
                "expected scalar index in plan, got:\n{plan}"
            );
        }
        let batch = scan.try_into_batch().await.unwrap();
        let mut vals: Vec<i32> = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        vals.sort_unstable();
        vals
    }

    assert_eq!(query_ids(&reopened, filter, true).await, expected);
    assert_eq!(query_ids(&reopened, filter, false).await, expected);

    compact_files(
        &mut committed,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: false,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    // Bitmap remaps inline on compaction; ZoneMap/BloomFilter retain their
    // aliased files until optimize_indices rebuilds them. Queries must stay
    // accurate in both states.
    let after_compact = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(query_ids(&after_compact, filter, true).await, expected);

    committed
        .optimize_indices(&OptimizeOptions::merge(2))
        .await
        .unwrap();
    let after = Dataset::open(dir.as_str()).await.unwrap();
    let after_indices = load_all_indices(&after).await.unwrap();
    let by_id: Vec<_> = after_indices.iter().filter(|i| i.name == "by_id").collect();
    assert!(!by_id.is_empty());
    assert!(by_id.iter().all(|s| s.local_fragment_aliases.is_empty()));
    assert_eq!(
        after.manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
        0
    );
    assert_eq!(query_ids(&after, filter, true).await, expected);
}

#[tokio::test]
async fn test_staged_create_index_ngram_rebase_and_preview() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![
            record_batch!(("text", Utf8, ["alpha", "bravo"])).unwrap(),
        ])
        .await
        .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::NGram);
    let mut tx = dataset.begin_transaction().await.unwrap();
    tx.append(vec![
        record_batch!(("text", Utf8, ["charlie", "delta force"])).unwrap(),
    ])
    .await
    .unwrap();
    tx.create_index(
        &["text"],
        IndexType::NGram,
        Some("text_idx".into()),
        &params,
    )
    .await
    .unwrap();

    // Preview the uncommitted staged index through tx.scan() and verify
    // the plan uses the scalar index rather than a full-scan fallback.
    let mut preview = tx.scan().unwrap();
    preview
        .project(&["text"])
        .unwrap()
        .filter("contains(text, 'delta')")
        .unwrap();
    let preview_plan = preview.explain_plan(true).await.unwrap();
    assert!(
        preview_plan.contains("ScalarIndexQuery") || preview_plan.contains("MaterializeIndex"),
        "expected scalar index in staged preview plan, got:\n{preview_plan}"
    );
    let preview_batch = preview.try_into_batch().await.unwrap();
    assert_eq!(preview_batch.num_rows(), 1);

    let committed = tx.commit().await.unwrap();
    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    let mut indexed = reopened.scan();
    indexed
        .project(&["text"])
        .unwrap()
        .filter("contains(text, 'delta')")
        .unwrap();
    let batch = indexed.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(committed.count_rows(None).await.unwrap(), 4);
}

#[tokio::test]
async fn test_staged_create_index_abort_leaves_orphan_files_cleanable() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![record_batch!(("id", Int32, [0, 1])).unwrap()])
        .await
        .unwrap();
    let params = ScalarIndexParams::default();
    let mut tx = dataset.begin_transaction().await.unwrap();
    tx.append(vec![record_batch!(("id", Int32, [2, 3])).unwrap()])
        .await
        .unwrap();
    tx.create_index(&["id"], IndexType::BTree, Some("by_id".into()), &params)
        .await
        .unwrap();

    let indices_dir = std::path::Path::new(dir.as_str()).join("_indices");
    let staged_entries: Vec<_> = std::fs::read_dir(&indices_dir)
        .unwrap()
        .collect::<std::io::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(staged_entries.len(), 2);

    tx.abort();

    let policy = crate::dataset::cleanup::CleanupPolicyBuilder::default()
        .before_timestamp(crate::utils::temporal::utc_now() + chrono::TimeDelta::days(1))
        .delete_unverified(true)
        .build();
    let stats = dataset.cleanup_with_policy(policy).await.unwrap();
    assert!(stats.bytes_removed > 0);
    let remaining_files = std::fs::read_dir(&indices_dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok())
        .flat_map(|entry| std::fs::read_dir(entry.path()).into_iter().flatten())
        .count();
    assert_eq!(remaining_files, 0);

    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(ids(&reopened).await, [0, 1]);
    assert!(load_all_indices(&reopened).await.unwrap().is_empty());
}

#[tokio::test]
async fn test_staged_create_index_committed_only_and_partial_coverage() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![record_batch!(("id", Int32, [0, 1])).unwrap()])
        .await
        .unwrap();
    let params = ScalarIndexParams::default();

    // Committed-only staged create_index (no staged append).
    let mut tx = dataset.begin_transaction().await.unwrap();
    tx.create_index(&["id"], IndexType::BTree, Some("by_id".into()), &params)
        .await
        .unwrap();
    let committed = tx.commit().await.unwrap();
    assert_eq!(
        committed.manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
        0
    );
    let segs = committed.load_indices_by_name("by_id").await.unwrap();
    assert_eq!(segs.len(), 1);
    assert!(segs[0].local_fragment_aliases.is_empty());
    assert_eq!(segs[0].fragment_bitmap, Some(RoaringBitmap::from_iter([0])));

    // Append committed fragment 1 without indexing it -> partial committed coverage.
    let with_uncovered = InsertBuilder::new(Arc::new(committed))
        .with_params(&append_params())
        .execute(vec![record_batch!(("id", Int32, [2, 3])).unwrap()])
        .await
        .unwrap();

    // Stage local fragment 0 and call extend_index: should build one committed
    // segment for fragment 1 (no aliases) and one local segment for local 0.
    let mut tx2 = with_uncovered.begin_transaction().await.unwrap();
    tx2.append(vec![record_batch!(("id", Int32, [4, 5])).unwrap()])
        .await
        .unwrap();
    tx2.extend_index("by_id").await.unwrap();
    // Append another local fragment and extend the same index again in the same tx.
    tx2.append(vec![record_batch!(("id", Int32, [6, 7])).unwrap()])
        .await
        .unwrap();
    tx2.extend_index("by_id").await.unwrap();
    let final_ds = tx2.commit().await.unwrap();
    let all_segs = final_ds.load_indices_by_name("by_id").await.unwrap();
    assert_eq!(all_segs.len(), 4);
    let mut covered = RoaringBitmap::new();
    for seg in &all_segs {
        covered |= seg.fragment_bitmap.as_ref().unwrap();
    }
    assert_eq!(covered, RoaringBitmap::from_iter([0, 1, 2, 3]));
    assert_eq!(
        final_ds
            .count_indexed_rows("by_id", "id >= 0", None, Some(&[0, 1, 2, 3]))
            .await
            .unwrap(),
        8
    );
}

#[tokio::test]
async fn test_staged_create_then_append_then_extend_in_same_transaction_and_committed_only_inverted_vector()
 {
    use arrow_array::types::Float32Type;
    use arrow_array::{FixedSizeListArray, StringArray};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};

    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("text", DataType::Utf8, false),
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                4,
            ),
            false,
        ),
    ]));
    let make_batch = |ids: &[i32]| {
        let texts: Vec<String> = ids.iter().map(|i| format!("doc {i}")).collect();
        let vecs = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            ids.iter().map(|&i| {
                let f = i as f32;
                Some([Some(f), Some(f + 1.0), Some(f + 2.0), Some(f + 3.0)])
            }),
            4,
        );
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef,
                Arc::new(StringArray::from(texts)) as ArrayRef,
                Arc::new(vecs) as ArrayRef,
            ],
        )
        .unwrap()
    };
    let initial_ids: Vec<i32> = (0..16).collect();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![make_batch(&initial_ids)])
        .await
        .unwrap();

    let btree_params = ScalarIndexParams::default();
    let inverted_params = InvertedIndexParams::default();
    let vector_params = VectorIndexParams::ivf_flat(1, MetricType::L2);

    // 1. In a single transaction with no local appends yet, build BTree, Inverted,
    // and Vector indexes over the committed fragment (no aliases required).
    // 2. Then append a local fragment and extend the BTree index created earlier
    // in this same transaction.
    let mut tx = dataset.begin_transaction().await.unwrap();
    tx.create_index(
        &["id"],
        IndexType::BTree,
        Some("id_idx".into()),
        &btree_params,
    )
    .await
    .unwrap();
    tx.create_index(
        &["text"],
        IndexType::Inverted,
        Some("text_idx".into()),
        &inverted_params,
    )
    .await
    .unwrap();
    tx.create_index(
        &["vec"],
        IndexType::IvfFlat,
        Some("vec_idx".into()),
        &vector_params,
    )
    .await
    .unwrap();

    tx.append(vec![make_batch(&[100, 101])]).await.unwrap();
    tx.extend_index("id_idx").await.unwrap();

    let committed = tx.commit().await.unwrap();
    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    let id_segs = reopened.load_indices_by_name("id_idx").await.unwrap();
    assert_eq!(id_segs.len(), 2);
    let text_segs = reopened.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(text_segs.len(), 1);
    assert!(text_segs[0].local_fragment_aliases.is_empty());
    let vec_segs = reopened.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(vec_segs.len(), 1);
    assert!(vec_segs[0].local_fragment_aliases.is_empty());
    assert_eq!(
        reopened
            .count_indexed_rows("id_idx", "id >= 100", None, Some(&[0, 1]))
            .await
            .unwrap(),
        2
    );
    assert_eq!(committed.count_rows(None).await.unwrap(), 18);
}

#[tokio::test]
async fn test_staged_create_index_label_list_and_rtree_two_segments() {
    use arrow_array::ListArray;
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use geo_types::line_string;
    use geoarrow_array::GeoArrowArray;
    use geoarrow_array::builder::LineStringBuilder;
    use geoarrow_schema::{Dimension, LineStringType};

    let dir = TempStrDir::default();
    let line_type = LineStringType::new(Dimension::XY, Default::default());
    let tags_field = ArrowField::new(
        "tags",
        DataType::List(Arc::new(ArrowField::new("item", DataType::Utf8, true))),
        false,
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        tags_field,
        line_type.clone().to_field("geom", true),
    ]));
    let make_batch = |tag_rows: &[&[&str]], coords: &[(f64, f64)]| {
        let mut values = Vec::new();
        let mut offsets = vec![0i32];
        for row in tag_rows {
            values.extend(row.iter().copied());
            offsets.push(values.len() as i32);
        }
        let list_arr = ListArray::new(
            Arc::new(ArrowField::new("item", DataType::Utf8, true)),
            OffsetBuffer::new(offsets.into()),
            Arc::new(arrow_array::StringArray::from(values)),
            None,
        );
        let mut line_builder = LineStringBuilder::new(line_type.clone());
        for &(x, y) in coords {
            line_builder
                .push_line_string(Some(&line_string![(x: x, y: y), (x: x + 1.0, y: y + 1.0)]))
                .unwrap();
        }
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(list_arr) as ArrayRef,
                line_builder.finish().to_array_ref(),
            ],
        )
        .unwrap()
    };

    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![make_batch(
            &[&["red", "blue"], &["green"]],
            &[(0.0, 0.0), (5.0, 5.0)],
        )])
        .await
        .unwrap();

    let mut tx = dataset.begin_transaction().await.unwrap();
    tx.append(vec![make_batch(
        &[&["yellow", "red"], &["purple"]],
        &[(10.0, 10.0), (20.0, 20.0)],
    )])
    .await
    .unwrap();
    let label_params = ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList);
    let rtree_params = ScalarIndexParams::for_builtin(BuiltinIndexType::RTree);
    tx.create_index(
        &["tags"],
        IndexType::LabelList,
        Some("tags_idx".into()),
        &label_params,
    )
    .await
    .unwrap();
    tx.create_index(
        &["geom"],
        IndexType::RTree,
        Some("geom_idx".into()),
        &rtree_params,
    )
    .await
    .unwrap();

    // Concurrent append shifts local fragment from 1 to 2.
    let mut racer = dataset.begin_transaction().await.unwrap();
    racer
        .append(vec![make_batch(&[&["orange"]], &[(50.0, 50.0)])])
        .await
        .unwrap();
    racer.commit().await.unwrap();

    tx.commit().await.unwrap();
    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(
        reopened
            .load_indices_by_name("tags_idx")
            .await
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        reopened
            .load_indices_by_name("geom_idx")
            .await
            .unwrap()
            .len(),
        2
    );

    let mut tag_scan = reopened.scan();
    tag_scan
        .project(&["tags"])
        .unwrap()
        .filter("array_has_any(tags, ['yellow'])")
        .unwrap();
    let tag_plan = tag_scan.explain_plan(true).await.unwrap();
    assert!(
        tag_plan.contains("ScalarIndexQuery") || tag_plan.contains("MaterializeIndex"),
        "expected LabelList index in plan:\n{tag_plan}"
    );
    assert_eq!(tag_scan.try_into_batch().await.unwrap().num_rows(), 1);

    let sql = "SELECT geom FROM dataset WHERE ST_Intersects(geom, ST_GeomFromText('LINESTRING (10 11, 11 10)'))";
    let explain = reopened
        .sql(&format!("EXPLAIN {sql}"))
        .build()
        .await
        .unwrap()
        .into_batch_records()
        .await
        .unwrap();
    assert!(
        format!("{explain:?}").contains("ScalarIndexQuery"),
        "expected RTree index in plan:\n{explain:?}"
    );
    let geo_batches = reopened
        .sql(sql)
        .build()
        .await
        .unwrap()
        .into_batch_records()
        .await
        .unwrap();
    let geo_rows: usize = geo_batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(geo_rows, 1);
}

#[tokio::test]
async fn test_staged_create_index_mixed_conflicts_with_concurrent_legacy_compaction() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![record_batch!(("id", Int32, [0, 1])).unwrap()])
        .await
        .unwrap();
    let dataset = InsertBuilder::new(Arc::new(dataset))
        .with_params(&append_params())
        .execute(vec![record_batch!(("id", Int32, [2, 3])).unwrap()])
        .await
        .unwrap();
    let params = ScalarIndexParams::default();

    // Build mixed index over committed {0, 1} + local {0}.
    let mut tx = dataset.begin_transaction().await.unwrap();
    tx.append(vec![record_batch!(("id", Int32, [20, 21])).unwrap()])
        .await
        .unwrap();
    tx.create_index(&["id"], IndexType::BTree, Some("by_id".into()), &params)
        .await
        .unwrap();

    // Legacy compaction commits ReserveFragments + Rewrite, which is not a
    // CompositeOperation, so conflict resolution fails closed rather than
    // publishing stale committed-fragment coverage.
    let mut compactor = Dataset::open(dir.as_str()).await.unwrap();
    compact_files(&mut compactor, merge_small_fragments(), None)
        .await
        .unwrap();

    let err = tx.commit().await.unwrap_err();
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. }),
        "{err}"
    );

    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(ids(&reopened).await, [0, 1, 2, 3]);
    assert!(load_all_indices(&reopened).await.unwrap().is_empty());
}

#[rstest]
#[case::uncontended_identity(false)]
#[case::contended_retry(true)]
#[tokio::test]
async fn test_staged_create_index_on_empty_dataset_identity_and_retry(#[case] racer: bool) {
    let dir = TempStrDir::default();
    let empty_batch = id_batch(std::iter::empty());
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![empty_batch])
        .await
        .unwrap();
    assert!(dataset.manifest.fragments.is_empty());

    let params = ScalarIndexParams::default();
    let mut tx = dataset.begin_transaction().await.unwrap();
    tx.append(vec![id_batch([7, 8])]).await.unwrap();
    tx.create_index(&["id"], IndexType::BTree, Some("by_id".into()), &params)
        .await
        .unwrap();

    if racer {
        let mut other = dataset.begin_transaction().await.unwrap();
        other.append(vec![id_batch([1, 2])]).await.unwrap();
        other.commit().await.unwrap();
    }

    let committed = tx.commit().await.unwrap();
    let reopened = Dataset::open(dir.as_str()).await.unwrap();

    let recorded = reopened
        .read_transaction_by_version(committed.version_id())
        .await
        .unwrap()
        .expect("committed transaction must be recorded");
    assert!(matches!(
        recorded.operation,
        Operation::CompositeOperation(_)
    ));

    let segments = reopened.load_indices_by_name("by_id").await.unwrap();
    assert_eq!(segments.len(), 1);
    let segment = &segments[0];
    if racer {
        assert_eq!(segment.fragment_bitmap, Some(RoaringBitmap::from_iter([1])));
        assert_eq!(segment.local_fragment_aliases.get(&0), Some(&1));
        assert_ne!(
            reopened.manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
            0
        );
        assert_eq!(
            reopened
                .count_indexed_rows("by_id", "id >= 7", None, Some(&[1]))
                .await
                .unwrap(),
            2
        );
    } else {
        assert_eq!(segment.fragment_bitmap, Some(RoaringBitmap::from_iter([0])));
        assert!(segment.local_fragment_aliases.is_empty());
        assert_eq!(
            reopened.manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
            0
        );
        assert_eq!(
            reopened
                .count_indexed_rows("by_id", "id >= 7", None, Some(&[0]))
                .await
                .unwrap(),
            2
        );
    }
}

#[tokio::test]
async fn test_staged_extend_index_all_rebaseable_scalar_plugins() {
    use arrow_array::StringArray;
    use arrow_array::builder::{ListBuilder, StringBuilder};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use geo_types::line_string;
    use geoarrow_array::GeoArrowArray;
    use geoarrow_array::builder::LineStringBuilder;
    use geoarrow_schema::{Dimension, LineStringType};

    let dir = TempStrDir::default();
    let line_type = LineStringType::new(Dimension::XY, Default::default());
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("text", DataType::Utf8, false),
        ArrowField::new(
            "tags",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Utf8, true))),
            false,
        ),
        line_type.clone().to_field("geom", true),
    ]));
    type PluginRow<'a> = (i32, &'a str, &'a [&'a str], (f64, f64));
    let make_batch = |rows: &[PluginRow<'_>]| {
        let ids: Vec<i32> = rows.iter().map(|r| r.0).collect();
        let texts: Vec<&str> = rows.iter().map(|r| r.1).collect();
        let mut tags = ListBuilder::new(StringBuilder::new());
        let mut geom_builder = LineStringBuilder::new(line_type.clone());
        for row in rows {
            for &tag in row.2 {
                tags.values().append_value(tag);
            }
            tags.append(true);
            let (x, y) = row.3;
            geom_builder
                .push_line_string(Some(&line_string![(x: x, y: y), (x: x + 1.0, y: y + 1.0)]))
                .unwrap();
        }
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)) as ArrayRef,
                Arc::new(StringArray::from(texts)) as ArrayRef,
                Arc::new(tags.finish()) as ArrayRef,
                geom_builder.finish().to_array_ref(),
            ],
        )
        .unwrap()
    };

    // Committed fragment 0.
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![make_batch(&[
            (1, "alpha_one", &["red"], (1.0, 1.0)),
            (2, "bravo_two", &["blue"], (2.0, 2.0)),
        ])])
        .await
        .unwrap();

    // Create all 7 rebaseable scalar index plugins on committed fragment 0.
    let btree_params = ScalarIndexParams::default();
    let bitmap_params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
    let zonemap_params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
    let bloom_params = ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter);
    let ngram_params = ScalarIndexParams::for_builtin(BuiltinIndexType::NGram);
    let labellist_params = ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList);
    let rtree_params = ScalarIndexParams::for_builtin(BuiltinIndexType::RTree);

    let mut tx = dataset.begin_transaction().await.unwrap();
    for (col, idx_type, name, params) in [
        ("id", IndexType::BTree, "id_btree", &btree_params),
        ("id", IndexType::Bitmap, "id_bitmap", &bitmap_params),
        ("id", IndexType::ZoneMap, "id_zonemap", &zonemap_params),
        ("id", IndexType::BloomFilter, "id_bloom", &bloom_params),
        ("text", IndexType::NGram, "text_ngram", &ngram_params),
        ("tags", IndexType::LabelList, "tags_ll", &labellist_params),
        ("geom", IndexType::RTree, "geom_rtree", &rtree_params),
    ] {
        tx.create_index(&[col], idx_type, Some(name.into()), params)
            .await
            .unwrap();
    }
    let indexed = tx.commit().await.unwrap();

    // Append uncovered committed fragment 1.
    let with_frag1 = InsertBuilder::new(Arc::new(indexed))
        .with_params(&append_params())
        .execute(vec![make_batch(&[
            (10, "charlie_ten", &["green"], (10.0, 10.0)),
            (11, "delta_eleven", &["yellow"], (11.0, 11.0)),
        ])])
        .await
        .unwrap();

    // Stage local fragment 0 and extend all 7 indexes in one transaction.
    let mut tx2 = with_frag1.begin_transaction().await.unwrap();
    tx2.append(vec![make_batch(&[
        (20, "echo_twenty", &["purple"], (20.0, 20.0)),
        (21, "foxtrot_twentyone", &["orange"], (21.0, 21.0)),
    ])])
    .await
    .unwrap();
    for name in [
        "id_btree",
        "id_bitmap",
        "id_zonemap",
        "id_bloom",
        "text_ngram",
        "tags_ll",
        "geom_rtree",
    ] {
        tx2.extend_index(name).await.unwrap();
    }

    // Concurrent racer claims fragment 2 so our local fragment 0 rebases to 3.
    let mut racer = with_frag1.begin_transaction().await.unwrap();
    racer
        .append(vec![make_batch(&[(
            99,
            "racer_row",
            &["gray"],
            (99.0, 99.0),
        )])])
        .await
        .unwrap();
    racer.commit().await.unwrap();

    tx2.commit().await.unwrap();
    let reopened = Dataset::open(dir.as_str()).await.unwrap();

    for name in [
        "id_btree",
        "id_bitmap",
        "id_zonemap",
        "id_bloom",
        "text_ngram",
        "tags_ll",
        "geom_rtree",
    ] {
        let segs = reopened.load_indices_by_name(name).await.unwrap();
        assert_eq!(segs.len(), 3, "index {name} should have 3 segments");
        let mut covered = RoaringBitmap::new();
        for seg in &segs {
            covered |= seg.fragment_bitmap.as_ref().unwrap();
        }
        assert_eq!(
            covered,
            RoaringBitmap::from_iter([0, 1, 3]),
            "index {name} coverage mismatch"
        );
        let local_seg = segs
            .iter()
            .find(|s| !s.local_fragment_aliases.is_empty())
            .unwrap_or_else(|| panic!("index {name} missing local segment"));
        assert_eq!(
            local_seg.local_fragment_aliases.get(&0),
            Some(&3),
            "index {name} alias mismatch"
        );
    }

    // Verify queries across committed + extended committed + rebased local fragments.
    for (filter, expected) in [
        ("id = 1 OR id = 10 OR id = 20", vec![1, 10, 20]),
        ("contains(text, 'twenty')", vec![20, 21]),
        (
            "array_has_any(tags, ['red', 'green', 'purple'])",
            vec![1, 10, 20],
        ),
    ] {
        let mut scan = reopened.scan();
        scan.project(&["id"]).unwrap().filter(filter).unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let mut got: Vec<i32> = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        got.sort_unstable();
        assert_eq!(got, expected, "filter `{filter}` mismatch");
    }
}

#[tokio::test]
async fn test_staged_non_rebaseable_and_vector_indexes_matrix() {
    use arrow_array::builder::{ListBuilder, StringBuilder};
    use arrow_array::types::Float32Type;
    use arrow_array::{FixedSizeListArray, StringArray};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_index::scalar::FullTextSearchQuery;
    use lance_index::scalar::inverted::DocumentGranularity;

    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("text", DataType::Utf8, false),
        ArrowField::new(
            "tags",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Utf8, true))),
            false,
        ),
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                8,
            ),
            false,
        ),
    ]));
    let make_batch = |ids: &[i32]| {
        let texts: Vec<String> = ids
            .iter()
            .map(|i| {
                if *i == 19 {
                    "zebra".into()
                } else {
                    format!("alpha{i}")
                }
            })
            .collect();
        let mut tags = ListBuilder::new(StringBuilder::new());
        for &i in ids {
            tags.values().append_value(format!("label_{i}"));
            tags.append(true);
        }
        let vecs = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            ids.iter().map(|&i| {
                let f = i as f32;
                Some([
                    Some(f),
                    Some(f + 1.0),
                    Some(f + 2.0),
                    Some(f + 3.0),
                    Some(f + 4.0),
                    Some(f + 5.0),
                    Some(f + 6.0),
                    Some(f + 7.0),
                ])
            }),
            8,
        );
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef,
                Arc::new(StringArray::from(texts)) as ArrayRef,
                Arc::new(tags.finish()) as ArrayRef,
                Arc::new(vecs) as ArrayRef,
            ],
        )
        .unwrap()
    };

    let initial: Vec<i32> = (0..16).collect();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![make_batch(&initial)])
        .await
        .unwrap();

    let fm_params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
    let minhash_params = ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh);
    let row_fts_params = InvertedIndexParams::default();
    let list_fts_params =
        InvertedIndexParams::default().document_granularity(DocumentGranularity::ListElement);
    let ivf_flat_params = VectorIndexParams::ivf_flat(1, MetricType::L2);
    let ivf_rq_params = VectorIndexParams::ivf_rq(1, 1, MetricType::L2);

    // Committed-only create_index works for Fm, MinHashLsh, Inverted
    // (including default naming like tags_list_element_idx), and vector
    // indexes.
    let mut tx = dataset.begin_transaction().await.unwrap();
    tx.create_index(&["text"], IndexType::Fm, Some("text_fm".into()), &fm_params)
        .await
        .unwrap();
    tx.create_index(
        &["text"],
        IndexType::MinHashLsh,
        Some("text_minhash".into()),
        &minhash_params,
    )
    .await
    .unwrap();
    tx.create_index(&["text"], IndexType::Inverted, None, &row_fts_params)
        .await
        .unwrap();
    tx.create_index(&["tags"], IndexType::Inverted, None, &list_fts_params)
        .await
        .unwrap();
    tx.create_index(&["vec"], IndexType::IvfFlat, None, &ivf_flat_params)
        .await
        .unwrap();
    tx.create_index(
        &["vec"],
        IndexType::IvfRq,
        Some("vec_rq".into()),
        &ivf_rq_params,
    )
    .await
    .unwrap();

    assert!(matches!(
        tx.create_index(&["id"], IndexType::FragmentReuse, None, &fm_params)
            .await
            .unwrap_err(),
        Error::InvalidInput { .. }
    ));
    assert!(matches!(
        tx.create_index(&["id"], IndexType::MemWal, None, &fm_params)
            .await
            .unwrap_err(),
        Error::NotSupported { .. }
    ));

    let committed = tx.commit().await.unwrap();

    let with_frag1 = InsertBuilder::new(Arc::new(committed))
        .with_params(&append_params())
        .execute(vec![make_batch(&[16, 17, 18, 19])])
        .await
        .unwrap();

    let mut tx2 = with_frag1.begin_transaction().await.unwrap();
    for name in [
        "text_fm",
        "text_minhash",
        "text_idx",
        "tags_list_element_idx",
    ] {
        tx2.extend_index(name)
            .await
            .unwrap_or_else(|err| panic!("committed-only extend_index({name}) failed: {err}"));
    }
    for vec_name in ["vec_idx", "vec_rq"] {
        let err = tx2.extend_index(vec_name).await.unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }),
            "expected NotSupported for {vec_name}, got {err}"
        );
        assert!(err.to_string().contains("vector index"), "{err}");
    }
    let extended = tx2.commit().await.unwrap();
    for name in [
        "text_fm",
        "text_minhash",
        "text_idx",
        "tags_list_element_idx",
    ] {
        let segs = extended.load_indices_by_name(name).await.unwrap();
        assert_eq!(segs.len(), 2, "index {name} should have 2 segments");
        let mut covered = RoaringBitmap::new();
        for seg in &segs {
            covered |= seg.fragment_bitmap.as_ref().unwrap();
        }
        assert_eq!(covered, RoaringBitmap::from_iter([0, 1]));
    }

    let mut fts_scan = extended.scan();
    fts_scan
        .full_text_search(FullTextSearchQuery::new("zebra".to_string()))
        .unwrap();
    let fts_batch = fts_scan.try_into_batch().await.unwrap();
    assert_eq!(fts_batch.num_rows(), 1);

    let mut tx3 = extended.begin_transaction().await.unwrap();
    tx3.append(vec![make_batch(&[20, 21])]).await.unwrap();
    for name in [
        "text_fm",
        "text_minhash",
        "text_idx",
        "tags_list_element_idx",
        "vec_idx",
        "vec_rq",
    ] {
        let err = tx3.extend_index(name).await.unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }),
            "expected NotSupported for local extend_index({name}), got {err}"
        );
    }
}

#[tokio::test]
async fn test_staged_extend_index_rejects_mixed_result_domain() {
    fn copy_dir(source: &std::path::Path, destination: &std::path::Path) {
        std::fs::create_dir_all(destination).unwrap();
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            let dest = destination.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_dir(&entry.path(), &dest);
            } else {
                std::fs::copy(entry.path(), dest).unwrap();
            }
        }
    }

    let dir = TempStrDir::default();
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../test_data/v14.0.0-beta.15/stable_row_id_btree.lance");
    copy_dir(&source, std::path::Path::new(dir.as_str()));

    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    let original = dataset.load_indices_by_name("value_idx").await.unwrap();
    assert!(
        original
            .iter()
            .all(|segment| !segment.results_are_row_addrs())
    );

    let mut tx = dataset.begin_transaction().await.unwrap();
    tx.append(vec![
        record_batch!(("value", Int32, [Some(20), None])).unwrap(),
    ])
    .await
    .unwrap();
    let err = tx.extend_index("value_idx").await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string()
            .contains("mixes row-ID and row-address segments"),
        "{err}"
    );

    // Failed extend_index leaves the staged append intact and existing
    // indexed queries still work after committing the append.
    let committed = tx.commit().await.unwrap();
    let mut scan = committed.scan();
    scan.filter("value >= 0").unwrap();
    assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 15);
}

#[tokio::test]
async fn test_staged_extend_index_skips_fully_covered_compacted_btree() {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![record_batch!(("i", Int32, [0, 1])).unwrap()])
        .await
        .unwrap();
    dataset = InsertBuilder::new(Arc::new(dataset))
        .with_params(&append_params())
        .execute(vec![record_batch!(("i", Int32, [2, 3])).unwrap()])
        .await
        .unwrap();
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::ReserveFragments { num_fragments: 20 },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    dataset
        .create_index(
            &["i"],
            IndexType::BTree,
            Some("by_i".into()),
            &params,
            false,
        )
        .await
        .unwrap();

    let old_fragments = dataset.fragments().as_ref().clone();
    let (transition, new_fragments) =
        crate::index::frag_reuse_reader::tests::prepare_partition(&dataset, &[0, 1], 10).await;
    let frag_reuse_index = Some(
        crate::index::frag_reuse::frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap(),
    );
    let read_version = dataset.manifest.version;
    let dataset = CommitBuilder::new(Arc::new(dataset))
        .execute(Transaction::new(
            read_version,
            Operation::Rewrite {
                groups: vec![lance_table::transaction::RewriteGroup {
                    old_fragments,
                    new_fragments,
                }],
                rewritten_indices: vec![],
                frag_reuse_index,
            },
            None,
        ))
        .await
        .unwrap();

    let compacted_frags = fragment_ids(&dataset);
    assert_eq!(compacted_frags, vec![10, 11]);
    let stored = load_all_indices(&dataset).await.unwrap();
    let btree = stored
        .iter()
        .find(|index| index.name == "by_i")
        .expect("btree segment");
    for &frag_id in &compacted_frags {
        assert!(
            !btree
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .contains(frag_id as u32)
        );
    }

    let before_version = dataset.version_id();
    let mut tx = dataset.begin_transaction().await.unwrap();
    tx.extend_index("by_i").await.unwrap();
    let committed = tx.commit().await.unwrap();
    assert_eq!(committed.version_id(), before_version);
    assert_eq!(
        load_all_indices(&committed)
            .await
            .unwrap()
            .iter()
            .filter(|index| index.name == "by_i")
            .count(),
        1
    );
}

#[tokio::test]
async fn test_staged_extend_index_rejects_unknown_fragment_coverage() {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![id_batch([0, 1])])
        .await
        .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("by_id".into()),
            &params,
            false,
        )
        .await
        .unwrap();
    dataset = InsertBuilder::new(Arc::new(dataset))
        .with_params(&append_params())
        .execute(vec![id_batch([2, 3])])
        .await
        .unwrap();

    let existing = load_all_indices(&dataset)
        .await
        .unwrap()
        .iter()
        .find(|index| index.name == "by_id")
        .unwrap()
        .clone();
    let mut unknown = existing;
    unknown.fragment_bitmap = None;
    let legacy_dataset =
        dataset.with_private_manifest(dataset.manifest.as_ref().clone(), vec![unknown]);
    assert!(
        load_all_indices(&legacy_dataset).await.unwrap()[0]
            .fragment_bitmap
            .is_none()
    );

    let mut tx = legacy_dataset.begin_transaction().await.unwrap();
    let err = tx.extend_index("by_id").await.unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
}

#[tokio::test]
async fn test_concurrent_staged_create_index_conflicts_while_extend_succeeds() {
    let dir = TempStrDir::default();
    let schema = id_batch([0]).schema();
    let empty_base = Dataset::write(
        arrow_array::RecordBatchIterator::new(std::iter::empty(), schema),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);

    let mut create_a = empty_base.begin_transaction().await.unwrap();
    create_a.append(vec![id_batch([1, 2])]).await.unwrap();
    create_a
        .create_index(&["id"], IndexType::BTree, Some("by_id".into()), &params)
        .await
        .unwrap();

    let mut create_b = empty_base.begin_transaction().await.unwrap();
    create_b.append(vec![id_batch([3, 4])]).await.unwrap();
    create_b
        .create_index(&["id"], IndexType::BTree, Some("by_id".into()), &params)
        .await
        .unwrap();

    let after_create = create_a.commit().await.unwrap();
    let err = create_b.commit().await.unwrap_err();
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. }),
        "expected RetryableCommitConflict, got {err}"
    );
    assert_eq!(ids(&after_create).await, vec![1, 2]);

    let mut extend_a = after_create.begin_transaction().await.unwrap();
    extend_a.append(vec![id_batch([5, 6])]).await.unwrap();
    extend_a.extend_index("by_id").await.unwrap();

    let mut extend_b = after_create.begin_transaction().await.unwrap();
    extend_b.append(vec![id_batch([7, 8])]).await.unwrap();
    extend_b.extend_index("by_id").await.unwrap();

    extend_a.commit().await.unwrap();
    let final_dataset = extend_b.commit().await.unwrap();
    assert_eq!(ids(&final_dataset).await, vec![1, 2, 5, 6, 7, 8]);
    let segments = final_dataset.load_indices_by_name("by_id").await.unwrap();
    assert_eq!(segments.len(), 3);
}

#[tokio::test]
async fn test_direct_composite_operation_rejects_aliased_vector_segment() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![id_batch([0, 1])])
        .await
        .unwrap();
    let before_version = dataset.version_id();
    let field_id = dataset.schema().field("id").unwrap().id;
    let vector_details = Arc::new(prost_types::Any {
        type_url: "type.googleapis.com/lance.index.pb.VectorIndexDetails".to_string(),
        value: Vec::new(),
    });
    let step = UserStep::new(
        "aliased_vector",
        vec![
            Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                id: Ref::Local(0),
                physical_rows: 1,
                row_id_meta: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                data_change: true,
            })),
            Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    uuid: Uuid::new_v4(),
                    name: "vec_idx".to_string(),
                    fields: vec![FieldRef::Committed(field_id)],
                    covering_fields: Vec::new(),
                    index_details: Some(vector_details),
                    index_version: 0,
                    covered_fragments: Some(vec![Ref::Local(0)]),
                    files: Vec::new(),
                    base: None,
                    created_at: None,
                    dataset_version: None,
                    data_change: false,
                })
                .unwrap(),
            ),
        ],
    );
    let tx = Transaction::new(
        dataset.manifest.version,
        Operation::CompositeOperation(CompositeOperation::new(vec![step])),
        None,
    );
    let err = CommitBuilder::new(Arc::new(dataset.clone()))
        .with_experimental_composite_operations(true)
        .execute(tx)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");

    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(reopened.version_id(), before_version);
}
