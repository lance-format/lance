// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::MergeInsertWriteMode;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::transaction::{DataReplacementGroup, Operation, Transaction};
use crate::index::frag_reuse::frag_reuse_entry_appending;
use crate::index::frag_reuse_reader::tests::prepare_partition;
use crate::index::scalar::open_scalar_index;
use crate::index::vector::VectorIndexParams;
use crate::session::Session;
use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::types::Float32Type;
use arrow_array::{FixedSizeListArray, StringArray};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use geo_types::{LineString, line_string};
use geoarrow_array::GeoArrowArray;
use geoarrow_array::builder::LineStringBuilder;
use geoarrow_schema::{Dimension, LineStringType};
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams, inverted::InvertedIndexParams};
use lance_linalg::distance::MetricType;
use lance_table::feature_flags::FLAG_LOCAL_FRAGMENT_ALIASES;
use lance_table::format::IndexMetadata;
use lance_table::transaction::RewriteGroup;
use lance_table::transaction::action::{
    Action, AddFragment, AddFragmentParts, AddIndexSegment, AddIndexSegmentParts,
    CompositeOperation, FieldRef, Ref, UserStep,
};
use roaring::RoaringBitmap;
use std::collections::BTreeMap;

fn append_index(name: &str) -> OptimizeOptions {
    OptimizeOptions::append().index_names(vec![name.to_string()])
}

fn id_text_vec_batch(ids: &[i32]) -> RecordBatch {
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
    let texts: Vec<String> = ids.iter().map(|i| format!("doc {i}")).collect();
    let vecs = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        ids.iter().map(|&i| {
            let f = i as f32;
            Some([Some(f), Some(f + 1.0), Some(f + 2.0), Some(f + 3.0)])
        }),
        4,
    );
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef,
            Arc::new(StringArray::from(texts)) as ArrayRef,
            Arc::new(vecs) as ArrayRef,
        ],
    )
    .unwrap()
}

/// When `require_index_plan` is `false`, the plan check is skipped rather than
/// forbidding index usage.
async fn assert_scalar_query_matches(
    dataset: &Dataset,
    cold: &Dataset,
    index_name: &str,
    predicate: &str,
    expected: &[i32],
    require_index_plan: bool,
) {
    let scan_ids_and_plan = |ds: &Dataset, use_index: bool, need_plan: bool| {
        let mut scanner = ds.scan();
        scanner.project(&["id"]).unwrap();
        scanner.filter(predicate).unwrap();
        scanner.use_index(use_index);
        async move {
            let plan = if need_plan {
                Some(scanner.explain_plan(true).await.unwrap())
            } else {
                None
            };
            let batch = scanner.try_into_batch().await.unwrap();
            let mut actual = batch["id"].as_primitive::<Int32Type>().values().to_vec();
            actual.sort_unstable();
            (actual, plan)
        }
    };

    let (indexed_ids, indexed_plan) = scan_ids_and_plan(dataset, true, require_index_plan).await;
    let (raw_ids, _) = scan_ids_and_plan(dataset, false, false).await;
    let (cold_ids, cold_plan) = scan_ids_and_plan(cold, true, require_index_plan).await;

    if require_index_plan {
        let index_marker = format!("@{index_name}(");
        let indexed_plan = indexed_plan.expect("warm plan requested");
        let cold_plan = cold_plan.expect("cold plan requested");
        assert!(
            indexed_plan.contains("ScalarIndexQuery") && indexed_plan.contains(&index_marker),
            "expected ScalarIndexQuery using '{index_name}' for `{predicate}`, got:\n{indexed_plan}"
        );
        assert!(
            cold_plan.contains("ScalarIndexQuery") && cold_plan.contains(&index_marker),
            "expected cold ScalarIndexQuery using '{index_name}' for `{predicate}`, got:\n{cold_plan}"
        );
    }

    assert_eq!(
        raw_ids, expected,
        "full scan mismatch for `{predicate}` on '{index_name}'"
    );
    assert_eq!(
        indexed_ids, expected,
        "indexed scan mismatch for `{predicate}` on '{index_name}'"
    );
    assert_eq!(
        cold_ids, expected,
        "cold reopened scan mismatch for `{predicate}` on '{index_name}'"
    );
}

#[rstest]
#[case::uncontended(false)]
#[case::reallocated(true)]
#[tokio::test]
async fn test_staged_create_index_uncontended_and_contended_rebase(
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
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![record_batch!(("id", Int32, [7, 8, 9])).unwrap()])
        .await
        .unwrap();
    tx.create_index(&["id"], index_type, Some("by_id".into()), &params)
        .await
        .unwrap();
    if racer {
        let mut other = dataset.begin_experimental_transaction().await.unwrap();
        other
            .append(vec![record_batch!(("id", Int32, [2])).unwrap()])
            .await
            .unwrap();
        other.commit().await.unwrap();
    }
    let committed = tx.commit().await.unwrap();
    let indices = load_all_indices(&committed).await.unwrap();
    let segment = indices.iter().find(|i| i.name == "by_id").unwrap();
    let committed_id = if racer { 2 } else { 1 };
    assert_eq!(
        segment.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, committed_id]))
    );
    if racer {
        assert_eq!(segment.local_fragment_aliases, BTreeMap::from([(1, 2)]));
        assert_ne!(
            committed.manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
            0
        );
        assert_ne!(
            committed.manifest.writer_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
            0
        );
    } else {
        assert!(segment.local_fragment_aliases.is_empty());
        assert_eq!(
            committed.manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
            0
        );
        assert_eq!(
            committed.manifest.writer_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
            0
        );
    }
    assert_eq!(segment.results_are_row_addrs(), stable);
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
async fn test_staged_optimize_indices_extends_and_clears_aliases_on_maintenance(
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

    let mut first = dataset.begin_experimental_transaction().await.unwrap();
    first
        .append(vec![record_batch!(("id", Int32, [2, 3])).unwrap()])
        .await
        .unwrap();
    first
        .append(vec![record_batch!(("id", Int32, [4, 5])).unwrap()])
        .await
        .unwrap();
    first
        .optimize_indices(&append_index("id_idx"))
        .await
        .unwrap();

    let mut second = dataset.begin_experimental_transaction().await.unwrap();
    second
        .append(vec![record_batch!(("id", Int32, [6, 7])).unwrap()])
        .await
        .unwrap();
    second
        .optimize_indices(&append_index("id_idx"))
        .await
        .unwrap();
    second
        .append(vec![record_batch!(("id", Int32, [8, 9])).unwrap()])
        .await
        .unwrap();
    second
        .optimize_indices(&append_index("id_idx"))
        .await
        .unwrap();

    first.commit().await.unwrap();
    let mut committed = second.commit().await.unwrap();
    assert_eq!(
        committed
            .load_indices_by_name("id_idx")
            .await
            .unwrap()
            .len(),
        4
    );
    assert_eq!(
        committed
            .count_indexed_rows("id_idx", "id >= 2", None, Some(&[1, 2, 3, 4]))
            .await
            .unwrap(),
        8
    );

    // Partial compaction leaves aliased segments intact, then merge(4) clears aliases.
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
    committed
        .optimize_indices(&lance_index::optimize::OptimizeOptions::merge(4))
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
        .map(|f| f.id as u32)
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
async fn test_staged_create_index_conflicts_concurrently_while_optimize_commutes() {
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

    let mut create_a = empty_base.begin_experimental_transaction().await.unwrap();
    create_a.append(vec![id_batch([1, 2])]).await.unwrap();
    create_a
        .create_index(&["id"], IndexType::BTree, Some("by_id".into()), &params)
        .await
        .unwrap();

    let mut create_b = empty_base.begin_experimental_transaction().await.unwrap();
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

    let mut extend_a = after_create.begin_experimental_transaction().await.unwrap();
    extend_a.append(vec![id_batch([5, 6])]).await.unwrap();
    extend_a
        .optimize_indices(&append_index("by_id"))
        .await
        .unwrap();

    let mut extend_b = after_create.begin_experimental_transaction().await.unwrap();
    extend_b.append(vec![id_batch([7, 8])]).await.unwrap();
    extend_b
        .optimize_indices(&append_index("by_id"))
        .await
        .unwrap();

    extend_a.commit().await.unwrap();
    let final_dataset = extend_b.commit().await.unwrap();
    assert_eq!(ids(&final_dataset).await, vec![1, 2, 5, 6, 7, 8]);
    assert_eq!(
        final_dataset
            .load_indices_by_name("by_id")
            .await
            .unwrap()
            .len(),
        3
    );
}

#[tokio::test]
async fn test_staged_create_then_append_then_optimize_and_committed_only_segments() {
    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("text", DataType::Utf8, false),
    ]));
    let make_batch = |ids: &[i32], texts: &[&str]| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef,
                Arc::new(StringArray::from(texts.to_vec())) as ArrayRef,
            ],
        )
        .unwrap()
    };

    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![make_batch(&[0, 1], &["alpha", "bravo"])])
        .await
        .unwrap();

    // Multi-step create_index -> append -> optimize_indices plus committed-only inverted index.
    let btree_params = ScalarIndexParams::default();
    let inv_params = InvertedIndexParams::default();
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.create_index_builder(&["text"], IndexType::Inverted, &inv_params)
        .name("fts")
        .progress(Arc::new(lance_index::progress::NoopIndexBuildProgress))
        .execute()
        .await
        .unwrap();
    tx.append(vec![make_batch(&[2, 3], &["charlie", "delta"])])
        .await
        .unwrap();
    tx.create_index(
        &["id"],
        IndexType::BTree,
        Some("by_id".into()),
        &btree_params,
    )
    .await
    .unwrap();
    tx.append(vec![make_batch(&[4, 5], &["echo", "foxtrot"])])
        .await
        .unwrap();
    tx.optimize_indices(&append_index("by_id")).await.unwrap();
    // Already-covered index is a no-op.
    tx.optimize_indices(&append_index("by_id")).await.unwrap();

    let committed = tx.commit().await.unwrap();
    assert_eq!(
        committed.load_indices_by_name("by_id").await.unwrap().len(),
        2
    );
    assert_eq!(
        committed.load_indices_by_name("fts").await.unwrap().len(),
        1
    );
    assert_eq!(
        committed
            .count_indexed_rows("by_id", "id >= 0", None, Some(&[0, 1, 2]))
            .await
            .unwrap(),
        6
    );
}

#[rstest]
#[case::btree("val", IndexType::BTree, BuiltinIndexType::BTree, "val_btree")]
#[case::bitmap("val", IndexType::Bitmap, BuiltinIndexType::Bitmap, "val_bitmap")]
#[case::zonemap("val", IndexType::ZoneMap, BuiltinIndexType::ZoneMap, "val_zonemap")]
#[case::bloomfilter(
    "val",
    IndexType::BloomFilter,
    BuiltinIndexType::BloomFilter,
    "val_bloom"
)]
#[case::ngram("text", IndexType::NGram, BuiltinIndexType::NGram, "text_ngram")]
#[case::labellist("tags", IndexType::LabelList, BuiltinIndexType::LabelList, "tags_ll")]
#[case::rtree("geom", IndexType::RTree, BuiltinIndexType::RTree, "geom_rtree")]
#[tokio::test]
async fn test_staged_index_scalar_plugins_rebase(
    #[case] col: &str,
    #[case] idx_type: IndexType,
    #[case] builtin: BuiltinIndexType,
    #[case] index_name: &str,
    #[values(false, true)] stable: bool,
) {
    let line_type = LineStringType::new(Dimension::XY, Default::default());
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("val", DataType::Int32, true),
        ArrowField::new("text", DataType::Utf8, true),
        ArrowField::new(
            "tags",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Utf8, true))),
            true,
        ),
        line_type.clone().to_field("geom", true),
    ]));
    type Row<'a> = (
        i32,
        Option<i32>,
        Option<&'a str>,
        Option<&'a [&'a str]>,
        Option<(f64, f64)>,
    );
    let make_batch = |rows: &[Row<'_>]| {
        let ids = Int32Array::from_iter_values(rows.iter().map(|r| r.0));
        let vals = Int32Array::from_iter(rows.iter().map(|r| r.1));
        let texts = StringArray::from_iter(rows.iter().map(|r| r.2));
        let mut tags = ListBuilder::new(StringBuilder::new());
        let mut geom_builder = LineStringBuilder::new(line_type.clone());
        for row in rows {
            match row.3 {
                Some(list) => {
                    for &tag in list {
                        tags.values().append_value(tag);
                    }
                    tags.append(true);
                }
                None => tags.append(false),
            }
            match row.4 {
                Some((x, y)) => {
                    let ls = line_string![(x: x, y: y), (x: x + 1.0, y: y + 1.0)];
                    geom_builder.push_line_string(Some(&ls)).unwrap();
                }
                None => geom_builder.push_line_string(None::<&LineString>).unwrap(),
            }
        }
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(ids) as ArrayRef,
                Arc::new(vals) as ArrayRef,
                Arc::new(texts) as ArrayRef,
                Arc::new(tags.finish()) as ArrayRef,
                geom_builder.finish().to_array_ref(),
            ],
        )
        .unwrap()
    };

    let session = Arc::new(Session::default());
    let dataset = InsertBuilder::new("memory://")
        .with_params(&WriteParams {
            enable_stable_row_ids: stable,
            session: Some(session.clone()),
            ..Default::default()
        })
        .execute(vec![make_batch(&[
            (
                1,
                Some(10),
                Some("alpha_one"),
                Some(&["red", "hot"]),
                Some((1.0, 1.0)),
            ),
            (
                2,
                Some(20),
                Some("bravo_two"),
                Some(&["blue"]),
                Some((2.0, 2.0)),
            ),
            (3, None, None, None, None),
            (
                4,
                Some(30),
                Some("charlie_empty"),
                Some(&[]),
                Some((3.0, 3.0)),
            ),
        ])])
        .await
        .unwrap();

    let params = ScalarIndexParams::for_builtin(builtin);
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.create_index(&[col], idx_type, Some(index_name.into()), &params)
        .await
        .unwrap();
    let indexed = tx.commit().await.unwrap();

    let mut tx2 = indexed.begin_experimental_transaction().await.unwrap();
    tx2.append(vec![make_batch(&[
        (
            20,
            Some(20),
            Some("alpha_twenty"),
            Some(&["red", "hot"]),
            Some((20.0, 20.0)),
        ),
        (21, None, None, None, None),
        (
            22,
            Some(70),
            Some("delta_empty"),
            Some(&[]),
            Some((50.0, 50.0)),
        ),
    ])])
    .await
    .unwrap();
    tx2.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    // Concurrent append claims fragment 1 (left uncovered by tx2), forcing alias 1 -> 2.
    let mut racer = indexed.begin_experimental_transaction().await.unwrap();
    racer
        .append(vec![make_batch(&[(
            99,
            Some(20),
            Some("alpha_racer"),
            Some(&["red", "hot"]),
            Some((20.0, 20.0)),
        )])])
        .await
        .unwrap();
    racer.commit().await.unwrap();

    let committed = tx2.commit().await.unwrap();
    let segs = committed.load_indices_by_name(index_name).await.unwrap();
    assert_eq!(segs.len(), 2, "expected 2 segments for {index_name}");
    assert_eq!(segs[0].fragment_bitmap, Some(RoaringBitmap::from_iter([0])));
    assert_eq!(segs[1].fragment_bitmap, Some(RoaringBitmap::from_iter([2])));
    assert_eq!(segs[1].local_fragment_aliases, BTreeMap::from([(1, 2)]));
    assert_ne!(
        committed.manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
        0
    );
    assert_ne!(
        committed.manifest.writer_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
        0
    );

    let cold = DatasetBuilder::from_uri("memory://")
        .with_session(Arc::new(Session::new(0, 0, session.store_registry())))
        .load()
        .await
        .unwrap();

    let cases: &[(&str, &[i32], bool)] = match idx_type {
        IndexType::BTree | IndexType::ZoneMap => &[
            ("val = 20", &[2, 20, 99], true),
            ("val >= 20 AND val <= 70", &[2, 4, 20, 22, 99], true),
            ("val IS NULL", &[3, 21], true),
            ("val IS NOT NULL", &[1, 2, 4, 20, 22, 99], true),
            ("val = 9999", &[], true),
        ],
        IndexType::Bitmap => &[
            ("val = 20", &[2, 20, 99], true),
            ("val IN (10, 20, 70)", &[1, 2, 20, 22, 99], true),
            ("val IS NULL", &[3, 21], true),
            ("val IS NOT NULL", &[1, 2, 4, 20, 22, 99], true),
            ("val = 9999", &[], true),
        ],
        IndexType::BloomFilter => &[
            ("val = 20", &[2, 20, 99], true),
            ("val IN (10, 20, 70)", &[1, 2, 20, 22, 99], true),
            ("val IS NULL", &[3, 21], true),
            // BloomFilter does not answer IS NOT NULL via a scalar index scan.
            ("val IS NOT NULL", &[1, 2, 4, 20, 22, 99], false),
            ("val = 9999", &[], true),
        ],
        IndexType::NGram => &[
            ("contains(text, 'alpha')", &[1, 20, 99], true),
            (
                "contains(text, 'bravo') OR contains(text, 'delta')",
                &[2, 22],
                true,
            ),
            ("contains(text, 'nomatchxyz')", &[], true),
            // NGram does not answer IS NULL / IS NOT NULL via a scalar index scan.
            ("text IS NULL", &[3, 21], false),
            ("text IS NOT NULL", &[1, 2, 4, 20, 22, 99], false),
        ],
        IndexType::LabelList => &[
            ("array_has_all(tags, ['red', 'hot'])", &[1, 20, 99], true),
            (
                "array_has_any(tags, ['blue', 'red'])",
                &[1, 2, 20, 99],
                true,
            ),
            ("array_has(tags, 'blue')", &[2], true),
            ("array_has_all(tags, ['neverexists'])", &[], true),
            // LabelList does not answer IS NULL / IS NOT NULL via a scalar index scan.
            ("tags IS NULL", &[3, 21], false),
            ("tags IS NOT NULL", &[1, 2, 4, 20, 22, 99], false),
        ],
        IndexType::RTree => &[
            (
                "ST_Intersects(geom, ST_GeomFromText('POLYGON ((0 0, 5 0, 5 5, 0 5, 0 0))'))",
                &[1, 2, 4],
                true,
            ),
            (
                "ST_Intersects(geom, ST_GeomFromText('POLYGON ((19 19, 25 19, 25 25, 19 25, 19 19))'))",
                &[20, 99],
                true,
            ),
            (
                "ST_Intersects(geom, ST_GeomFromText('POLYGON ((500 500, 510 500, 510 510, 500 510, 500 500))'))",
                &[],
                true,
            ),
            ("geom IS NULL", &[3, 21], true),
            // RTree does not answer IS NOT NULL via a scalar index scan.
            ("geom IS NOT NULL", &[1, 2, 4, 20, 22, 99], false),
        ],
        other => unreachable!("unexpected index type: {other:?}"),
    };

    for &(predicate, expected, require_index_plan) in cases {
        assert_scalar_query_matches(
            &committed,
            &cold,
            index_name,
            predicate,
            expected,
            require_index_plan,
        )
        .await;
    }
}

#[tokio::test]
async fn test_staged_index_rejections_and_capability_guards() {
    let dir = TempStrDir::default();
    let make_batch = id_text_vec_batch;

    let mut dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![make_batch(&[0, 1])])
        .await
        .unwrap();
    dataset = InsertBuilder::new(Arc::new(dataset))
        .with_params(&append_params())
        .execute(vec![make_batch(&[2, 3])])
        .await
        .unwrap();
    let scalar_params = ScalarIndexParams::default();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("by_id".into()),
            &scalar_params,
            false,
        )
        .await
        .unwrap();

    // Unsupported create_index / optimize_indices inputs and non-rebaseable types on local fragments.
    {
        let mut tx = dataset.begin_experimental_transaction().await.unwrap();
        tx.append(vec![make_batch(&[4, 5])]).await.unwrap();

        let err = tx
            .create_index(&["id"], IndexType::FragmentReuse, None, &scalar_params)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");

        let err = tx
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("by_id".into()),
                &scalar_params,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Index { .. }), "{err}");

        let err = tx
            .create_index(
                &["vec"],
                IndexType::IvfFlat,
                None,
                &VectorIndexParams::ivf_flat(1, MetricType::L2),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");

        let err = tx
            .create_index(
                &["text"],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default(),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");

        let err = tx
            .optimize_indices(&append_index("does_not_exist"))
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Index { .. }), "{err}");
    }

    // Direct CompositeOperation refuses aliased vector segments atomically.
    let field_id = dataset.schema().field("id").unwrap().id;
    let step = UserStep::new(
        "aliased_vector",
        vec![
            Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                id: Ref::Local(0),
                physical_rows: 1,
                row_id_meta: None,
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                clustering_id: None,
                metadata: Default::default(),
                data_change: true,
            })),
            Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    uuid: Uuid::new_v4(),
                    name: "vec_idx".into(),
                    fields: vec![FieldRef::Committed(field_id)],
                    covering_fields: Vec::new(),
                    index_details: Some(Arc::new(prost_types::Any {
                        type_url: "type.googleapis.com/lance.index.pb.VectorIndexDetails".into(),
                        value: Vec::new(),
                    })),
                    index_version: 0,
                    covered_fragments: Some(vec![Ref::Local(0)]),
                    files: Vec::new(),
                    base: None,
                    created_at: None,
                    dataset_version: None,
                    data_change: false,
                    minor_version: 0,
                    clustering_id: None,
                    metadata: Default::default(),
                })
                .unwrap(),
            ),
        ],
    );
    let tx_raw = Transaction::new(
        dataset.manifest.version,
        Operation::CompositeOperation(CompositeOperation::new(vec![step])),
        None,
    );
    let err = CommitBuilder::new(Arc::new(dataset.clone()))
        .with_experimental_composite_operations(true)
        .execute(tx_raw)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");

    // With fragment reuse on stable row IDs, vector create_index is rejected upfront without minting files.
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let indices_dir = std::path::Path::new(dir.as_str()).join("_indices");
    let before_entries = std::fs::read_dir(&indices_dir)
        .into_iter()
        .flatten()
        .count();
    let mut tx_fri = dataset.begin_experimental_transaction().await.unwrap();
    let err = tx_fri
        .create_index(
            &["vec"],
            IndexType::IvfFlat,
            None,
            &VectorIndexParams::ivf_flat(1, MetricType::L2),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert_eq!(
        std::fs::read_dir(&indices_dir)
            .into_iter()
            .flatten()
            .count(),
        before_entries
    );
}

#[tokio::test]
async fn test_staged_create_index_mixed_with_concurrent_compaction_and_abort_cleanup() {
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

    // Abort leaves staged index directory cleanable by orphan cleanup.
    let mut aborted = dataset.begin_experimental_transaction().await.unwrap();
    aborted
        .append(vec![record_batch!(("id", Int32, [10, 11])).unwrap()])
        .await
        .unwrap();
    aborted
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("aborted_idx".into()),
            &params,
        )
        .await
        .unwrap();
    let indices_dir = std::path::Path::new(dir.as_str()).join("_indices");
    assert_eq!(std::fs::read_dir(&indices_dir).unwrap().count(), 1);
    aborted.abort();

    let policy = crate::dataset::cleanup::CleanupPolicyBuilder::default()
        .before_timestamp(crate::utils::temporal::utc_now() + chrono::TimeDelta::days(1))
        .delete_unverified(true)
        .build();
    let stats = dataset.cleanup_with_policy(policy).await.unwrap();
    assert!(stats.bytes_removed > 0);
    let remaining_files: usize = std::fs::read_dir(&indices_dir)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .flat_map(|e| std::fs::read_dir(e.path()).into_iter().flatten())
        .count();
    assert_eq!(remaining_files, 0);

    // Concurrent legacy compaction commutes with staged append + create_index.
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![record_batch!(("id", Int32, [20, 21])).unwrap()])
        .await
        .unwrap();
    tx.create_index(&["id"], IndexType::BTree, Some("by_id".into()), &params)
        .await
        .unwrap();

    let mut compactor = Dataset::open(dir.as_str()).await.unwrap();
    compact_files(&mut compactor, merge_small_fragments(), None)
        .await
        .unwrap();

    tx.commit().await.unwrap();
    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(ids(&reopened).await, [0, 1, 2, 3, 20, 21]);
    assert_eq!(fragment_ids(&reopened), [2, 3]);
    let segs = reopened.load_indices_by_name("by_id").await.unwrap();
    assert_eq!(segs.len(), 1);
    // Dead committed fragments 0 and 1 remain recorded in fragment_bitmap per transaction spec;
    // local fragment 2 is reallocated to 3 around the compacted fragment 2.
    assert_eq!(
        segs[0].fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 1, 3]))
    );
    assert_eq!(segs[0].local_fragment_aliases, BTreeMap::from([(2, 3)]));
    assert_ne!(
        reopened.manifest.reader_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
        0
    );
    assert_ne!(
        reopened.manifest.writer_feature_flags & FLAG_LOCAL_FRAGMENT_ALIASES,
        0
    );
    let cold = DatasetBuilder::from_uri(dir.as_str())
        .with_session(Arc::new(Session::new(
            0,
            0,
            reopened.session().store_registry(),
        )))
        .load()
        .await
        .unwrap();
    assert_scalar_query_matches(&reopened, &cold, "by_id", "id >= 20", &[20, 21], true).await;
    assert_scalar_query_matches(
        &reopened,
        &cold,
        "by_id",
        "id >= 0",
        &[0, 1, 2, 3, 20, 21],
        true,
    )
    .await;
}

#[tokio::test]
async fn test_staged_create_index_progress_and_preprocessed_data() {
    use async_trait::async_trait;
    use lance_core::ROW_ADDR;
    use lance_index::progress::IndexBuildProgress;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug, Default)]
    struct CountingProgress {
        completed: AtomicUsize,
    }

    #[async_trait]
    impl IndexBuildProgress for CountingProgress {
        async fn stage_start(&self, _: &str, _: Option<u64>, _: &str) -> Result<()> {
            Ok(())
        }
        async fn stage_progress(&self, _: &str, _: u64) -> Result<()> {
            Ok(())
        }
        async fn stage_complete(&self, _: &str) -> Result<()> {
            self.completed.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![id_batch([1, 2, 3])])
        .await
        .unwrap();

    let pre = record_batch!(("value", Int32, [1, 2, 3]), (ROW_ADDR, UInt64, [0, 1, 2])).unwrap();
    let reader = arrow_array::RecordBatchIterator::new(vec![Ok(pre.clone())], pre.schema());
    let progress = Arc::new(CountingProgress::default());
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.create_index_builder(&["id"], IndexType::BTree, &params)
        .name("pre_idx")
        .progress(progress.clone())
        .preprocessed_data(Box::new(reader))
        .execute()
        .await
        .unwrap();
    assert!(progress.completed.load(Ordering::Relaxed) > 0);
    let committed = tx.commit().await.unwrap();
    assert_eq!(
        committed
            .count_indexed_rows("pre_idx", "id >= 2", None, Some(&[0]))
            .await
            .unwrap(),
        2
    );

    let optimize_progress = Arc::new(CountingProgress::default());
    let mut tx2 = committed.begin_experimental_transaction().await.unwrap();
    tx2.append(vec![id_batch([4, 5])]).await.unwrap();
    let mut opts = OptimizeOptions::append();
    opts.progress = optimize_progress.clone();
    tx2.optimize_indices(&opts).await.unwrap();
    assert!(optimize_progress.completed.load(Ordering::Relaxed) > 0);
    let committed = tx2.commit().await.unwrap();
    assert_eq!(
        committed
            .load_indices_by_name("pre_idx")
            .await
            .unwrap()
            .len(),
        2
    );
}

#[tokio::test]
async fn test_staged_create_index_preprocessed_data_rejects_staged_fragments() {
    use lance_core::ROW_ADDR;

    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![id_batch([1, 2])])
        .await
        .unwrap();

    let pre = record_batch!(("value", Int32, [1, 2, 3]), (ROW_ADDR, UInt64, [0, 1, 2])).unwrap();
    let reader = arrow_array::RecordBatchIterator::new(vec![Ok(pre.clone())], pre.schema());
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![id_batch([3])]).await.unwrap();
    let err = tx
        .create_index_builder(&["id"], IndexType::BTree, &params)
        .name("pre_idx")
        .preprocessed_data(Box::new(reader))
        .execute()
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::NotSupported { .. }),
        "expected NotSupported, got {err:?}"
    );
    let msg = err.to_string();
    assert!(msg.contains("preprocessed_data"), "unexpected error: {msg}");
    assert!(msg.contains("staged fragments"), "unexpected error: {msg}");

    // Failed step leaves prior staged writes intact and committable.
    let committed = tx.commit().await.unwrap();
    assert_eq!(committed.count_rows(None).await.unwrap(), 3);
    assert!(
        committed
            .load_indices_by_name("pre_idx")
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn test_staged_optimize_indices_skips_non_extendable_on_implicit_append() {
    let dir = TempStrDir::default();
    let make_batch = id_text_vec_batch;

    let mut dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![make_batch(&[0, 1, 2, 3])])
        .await
        .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("by_id".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts".into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::IvfFlat,
            Some("vec_idx".into()),
            &VectorIndexParams::ivf_flat(1, MetricType::L2),
            false,
        )
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![make_batch(&[4, 5])]).await.unwrap();

    // Implicit OptimizeOptions::append() skips vector and non-aliasable scalar (FTS)
    // indices over local fragments while still extending eligible scalar indices.
    tx.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    // Explicit targeting still fails loudly for non-extendable indices.
    let err = tx
        .optimize_indices(&append_index("vec_idx"))
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    let err = tx.optimize_indices(&append_index("fts")).await.unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");

    let committed = tx.commit().await.unwrap();
    assert_eq!(
        committed.load_indices_by_name("by_id").await.unwrap().len(),
        2
    );
    assert_eq!(
        committed.load_indices_by_name("fts").await.unwrap().len(),
        1
    );
    assert_eq!(
        committed
            .load_indices_by_name("vec_idx")
            .await
            .unwrap()
            .len(),
        1
    );
}

/// Four fragments `[10, 11, 12, 13]` created by two separate tagged FRI v1
/// stable partitions (`0 -> [10, 11]`, `1 -> [12, 13]`), with `by_v` retaining
/// retired provenance `{0, 1}`. `i` is the unindexed key for `RewriteColumns`;
/// `w` is an omitted column so partial-schema `RewriteColumns` applies.
async fn tagged_fri_fixture(uri: &str) -> (Dataset, Uuid) {
    let mut dataset = InsertBuilder::new(uri)
        .with_params(&WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        })
        .execute(vec![
            RecordBatch::try_from_iter([
                (
                    "i",
                    Arc::new(Int32Array::from_iter_values(0..8)) as ArrayRef,
                ),
                (
                    "v",
                    Arc::new(Int32Array::from_iter_values(0..8)) as ArrayRef,
                ),
                (
                    "w",
                    Arc::new(Int32Array::from_iter_values(0..8)) as ArrayRef,
                ),
            ])
            .unwrap(),
        ])
        .await
        .unwrap();
    dataset
        .create_index(
            &["v"],
            IndexType::BTree,
            Some("by_v".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
    let base_uuid = dataset.load_indices_by_name("by_v").await.unwrap()[0].uuid;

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
    let dataset = commit_stable_partition_group(dataset, &[0], 10).await;
    let dataset = commit_stable_partition_group(dataset, &[1], 12).await;
    assert_eq!(fragment_ids(&dataset), vec![10, 11, 12, 13]);
    (dataset, base_uuid)
}

async fn commit_stable_partition_group(
    dataset: Dataset,
    source_ids: &[u64],
    dest_base_id: u64,
) -> Dataset {
    let old_fragments = source_ids
        .iter()
        .map(|id| {
            dataset
                .fragments()
                .iter()
                .find(|f| f.id == *id)
                .unwrap()
                .clone()
        })
        .collect();
    let (transition, destinations) = prepare_partition(&dataset, source_ids, dest_base_id).await;
    let read_version = dataset.manifest.version;
    let frag_reuse_index = Some(
        frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap(),
    );
    CommitBuilder::new(Arc::new(dataset))
        .execute(Transaction::new(
            read_version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments,
                    new_fragments: destinations,
                }],
                rewritten_indices: vec![],
                frag_reuse_index,
            },
            None,
        ))
        .await
        .unwrap()
}

async fn sorted_v(dataset: &Dataset, filter: &str, use_index: bool) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.project(&["v"]).unwrap();
    scan.filter(filter).unwrap();
    scan.use_index(use_index);
    let batch = scan.try_into_batch().await.unwrap();
    let mut values = batch["v"].as_primitive::<Int32Type>().values().to_vec();
    values.sort_unstable();
    values
}

async fn stage_v_rewrite(tx: &mut StagedTransaction, base: &Dataset, frag_ids: &[u64], delta: i32) {
    let col_schema = base.schema().project(&["v"]).unwrap();
    let v_field_id = col_schema.field("v").unwrap().id;
    let mut replacements = Vec::with_capacity(frag_ids.len());
    for &frag_id in frag_ids {
        let fragment = base.get_fragment(frag_id as usize).unwrap();
        let mut scan = base.scan();
        scan.with_fragments(vec![fragment.metadata().clone()]);
        scan.project(&["v"]).unwrap();
        let existing = scan.try_into_batch().await.unwrap();
        let values: Vec<i32> = existing["v"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .map(|v| v + delta)
            .collect();
        let batch =
            RecordBatch::try_from_iter([("v", Arc::new(Int32Array::from(values)) as ArrayRef)])
                .unwrap();
        let replacement = fragment
            .write_columns(futures::stream::iter([Ok(batch)]), &col_schema)
            .await
            .unwrap();
        replacements.push(replacement);
    }
    let staged = (|| {
        let mut step = tx.state.changes.step("rewrite_v");
        for DataReplacementGroup(frag_id, file) in replacements {
            step.tombstone_field_data(frag_id, [v_field_id]);
            step.add_data_file(frag_id, file)?;
        }
        step.commit()?;
        Ok(())
    })();
    tx.finalize_step(CommitArtifacts::new(), staged)
        .await
        .unwrap();
}

#[tokio::test]
async fn test_staged_optimize_indices_after_cross_tx_rewrite_on_tagged_fri() {
    let dir = TempStrDir::default();
    let (dataset, base_uuid) = tagged_fri_fixture(dir.as_str()).await;

    // Update one row in partition 0 (`i=0` in fragment 10) and one in
    // partition 1 (`i=4` in fragment 12) so both transitions are withdrawn and
    // the sole `by_v` segment becomes a definition-only tombstone.
    let source = RecordBatch::try_from_iter([
        ("i", Arc::new(Int32Array::from(vec![0, 4])) as ArrayRef),
        ("v", Arc::new(Int32Array::from(vec![100, 104])) as ArrayRef),
    ])
    .unwrap();
    let (dataset, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["i".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute_batches(vec![source])
        .await
        .unwrap();

    let stored = load_all_indices(&dataset).await.unwrap();
    let withdrawn = stored.iter().find(|idx| idx.uuid == base_uuid).unwrap();
    assert_eq!(withdrawn.fragment_bitmap, Some(RoaringBitmap::new()));

    // Direct query open must still refuse the withdrawn segment.
    let query_err = open_scalar_index(&dataset, "v", withdrawn, &NoOpMetricsCollector)
        .await
        .unwrap_err();
    assert!(
        matches!(query_err, Error::NotSupported { .. }),
        "{query_err}"
    );
    assert!(
        query_err
            .to_string()
            .contains("FRI query coverage is unavailable"),
        "{query_err}"
    );

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    tx.commit().await.unwrap();

    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    let active = reopened.load_indices_by_name("by_v").await.unwrap();
    assert_eq!(active.len(), 1);
    assert_eq!(
        active[0].fragment_bitmap,
        Some(RoaringBitmap::from_iter([10, 11, 12, 13]))
    );
    for filter in ["v >= 100", "v >= 0"] {
        assert_eq!(
            sorted_v(&reopened, filter, true).await,
            sorted_v(&reopened, filter, false).await,
            "indexed and full scan differed for {filter}"
        );
    }
    assert_eq!(
        reopened
            .count_indexed_rows("by_v", "v >= 100", None, Some(&[10, 11, 12, 13]))
            .await
            .unwrap(),
        2
    );
}

#[rstest]
#[case::partial(false)]
#[case::full(true)]
#[tokio::test]
async fn test_staged_optimize_indices_after_same_tx_tombstone_on_tagged_fri(#[case] full: bool) {
    let dir = TempStrDir::default();
    let (dataset, base_uuid) = tagged_fri_fixture(dir.as_str()).await;

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    // Each rewrite withdraws its entire transition: fragment 10 withdraws
    // source `0` (`[10, 11]`), and fragment 12 withdraws source `1` (`[12, 13]`).
    let targets: &[u64] = if full { &[10, 12] } else { &[10] };
    stage_v_rewrite(&mut tx, &dataset, targets, 100).await;

    let view = tx.staged_dataset().unwrap();
    let view_indices = load_all_indices(&view).await.unwrap();
    let base_in_view = view_indices
        .iter()
        .find(|idx| idx.uuid == base_uuid)
        .unwrap();
    let expected_remaining = if full {
        RoaringBitmap::new()
    } else {
        RoaringBitmap::from_iter([1])
    };
    assert_eq!(
        base_in_view.fragment_bitmap,
        Some(expected_remaining.clone())
    );

    tx.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    if !full {
        // A second rewrite on fragment 10 prunes the newly staged segment from
        // 10 (leaving 11 covered); re-optimizing must rebuild only fragment 10.
        stage_v_rewrite(&mut tx, &dataset, &[10], 200).await;
        tx.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }

    tx.commit().await.unwrap();
    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    let stored = load_all_indices(&reopened).await.unwrap();
    let active = reopened.load_indices_by_name("by_v").await.unwrap();

    if full {
        assert!(
            stored.iter().all(|idx| idx.uuid != base_uuid),
            "emptied base segment should be retired once replacement serves: {stored:?}"
        );
        assert_eq!(active.len(), 1, "unexpected active by_v: {active:?}");
        assert_ne!(active[0].uuid, base_uuid);
        assert_eq!(
            active[0].fragment_bitmap,
            Some(RoaringBitmap::from_iter([10, 11, 12, 13]))
        );
        assert_eq!(
            sorted_v(&reopened, "v >= 100", true).await,
            vec![100, 102, 104, 106]
        );
        assert_eq!(
            sorted_v(&reopened, "v >= 100", true).await,
            sorted_v(&reopened, "v >= 100", false).await
        );
        assert_eq!(sorted_v(&reopened, "v < 100", true).await, vec![1, 3, 5, 7]);
        assert_eq!(
            reopened
                .count_indexed_rows("by_v", "v >= 100", None, Some(&[10, 11, 12, 13]))
                .await
                .unwrap(),
            4
        );
    } else {
        let original = stored.iter().find(|idx| idx.uuid == base_uuid).unwrap();
        assert_eq!(original.fragment_bitmap, Some(expected_remaining));
        let active_original = active.iter().find(|idx| idx.uuid == base_uuid).unwrap();
        assert_eq!(
            active_original.fragment_bitmap,
            Some(RoaringBitmap::from_iter([12, 13]))
        );
        let mut rebuilt_covered = RoaringBitmap::new();
        for segment in active.iter().filter(|idx| idx.uuid != base_uuid) {
            rebuilt_covered |= segment.fragment_bitmap.as_ref().unwrap();
        }
        assert_eq!(rebuilt_covered, RoaringBitmap::from_iter([10, 11]));
        for filter in ["v >= 200", "v >= 100 AND v < 200", "v < 100", "v >= 0"] {
            assert_eq!(
                sorted_v(&reopened, filter, true).await,
                sorted_v(&reopened, filter, false).await,
                "indexed and full scan differed for {filter}"
            );
        }
        assert_eq!(sorted_v(&reopened, "v >= 200", true).await, vec![200, 202]);
        assert_eq!(
            sorted_v(&reopened, "v < 100", true).await,
            vec![1, 3, 4, 5, 6, 7]
        );
        assert_eq!(
            reopened
                .count_indexed_rows("by_v", "v >= 200", None, Some(&[10]))
                .await
                .unwrap(),
            2
        );
        assert_eq!(
            reopened
                .count_indexed_rows("by_v", "v < 100", None, Some(&[12, 13]))
                .await
                .unwrap(),
            4
        );
    }
}

#[tokio::test]
async fn test_staged_index_build_omits_coverage_receipt() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![id_batch([0, 1])])
        .await
        .unwrap();
    let params = ScalarIndexParams::default();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![id_batch([2, 3])]).await.unwrap();
    tx.create_index(&["id"], IndexType::BTree, Some("by_id".into()), &params)
        .await
        .unwrap();
    let committed = tx.commit().await.unwrap();

    let indices_dir = std::path::Path::new(dir.as_str()).join("_indices");
    let segments = committed.load_indices_by_name("by_id").await.unwrap();
    assert_eq!(segments.len(), 1);
    assert!(
        !indices_dir
            .join(segments[0].uuid.to_string())
            .join("_staged_coverage_v1.json")
            .exists(),
        "staged create_index should not write an unusable coverage receipt"
    );

    let mut tx2 = committed.begin_experimental_transaction().await.unwrap();
    tx2.append(vec![id_batch([4, 5])]).await.unwrap();
    tx2.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let committed = tx2.commit().await.unwrap();

    let segments = committed.load_indices_by_name("by_id").await.unwrap();
    assert_eq!(segments.len(), 2);
    for segment in &segments {
        assert!(
            !indices_dir
                .join(segment.uuid.to_string())
                .join("_staged_coverage_v1.json")
                .exists(),
            "staged optimize_indices should not write an unusable coverage receipt for {}",
            segment.uuid
        );
    }
    assert_eq!(
        committed
            .count_indexed_rows("by_id", "id >= 0", None, Some(&[0, 1, 2]))
            .await
            .unwrap(),
        6
    );
}

#[rstest]
#[case::fts_missing_metadata("fts_missing_metadata")]
#[case::multi_field("multi_field")]
#[case::keyless("keyless")]
#[case::unregistered_plugin("unregistered_plugin")]
#[case::unknown_bitmap("unknown_bitmap")]
#[tokio::test]
async fn test_staged_optimize_indices_implicit_skips_ineligible_metadata(#[case] kind: &str) {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![
            record_batch!(("id", Int32, [0, 1]), ("text", Utf8, ["alpha", "bravo"])).unwrap(),
        ])
        .await
        .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("by_id".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let by_id = dataset.load_indices_by_name("by_id").await.unwrap()[0].clone();
    let id_field_id = dataset.schema().field("id").unwrap().id;
    let text_field_id = dataset.schema().field("text").unwrap().id;
    let indices_dir = std::path::Path::new(dir.as_str()).join("_indices");

    let mut removed_uuid = None;
    let target_name = match kind {
        "fts_missing_metadata" => {
            dataset
                .create_index(
                    &["text"],
                    IndexType::Inverted,
                    Some("fts".into()),
                    &InvertedIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            let fts = dataset.load_indices_by_name("fts").await.unwrap()[0].clone();
            std::fs::remove_dir_all(indices_dir.join(fts.uuid.to_string())).unwrap();
            removed_uuid = Some(fts.uuid.to_string());
            "fts"
        }
        other => {
            if other == "unknown_bitmap" {
                // Append first because staged append rejects rewriting a field covered by an
                // index with unknown fragment coverage.
                dataset = InsertBuilder::new(Arc::new(dataset))
                    .with_params(&append_params())
                    .execute(vec![
                        record_batch!(("id", Int32, [2, 3]), ("text", Utf8, ["charlie", "delta"]))
                            .unwrap(),
                    ])
                    .await
                    .unwrap();
            }
            let extra = match other {
                "multi_field" => IndexMetadata {
                    uuid: Uuid::new_v4(),
                    name: "multi_field".into(),
                    fields: vec![id_field_id, text_field_id],
                    ..by_id.clone()
                },
                "keyless" => IndexMetadata {
                    uuid: Uuid::new_v4(),
                    name: "keyless".into(),
                    fields: Vec::new(),
                    ..by_id.clone()
                },
                "unregistered_plugin" => IndexMetadata {
                    uuid: Uuid::new_v4(),
                    name: "unregistered_plugin".into(),
                    index_details: Some(Arc::new(prost_types::Any {
                        type_url: "/example.UnregisteredIndexDetails".into(),
                        value: Vec::new(),
                    })),
                    ..by_id.clone()
                },
                "unknown_bitmap" => IndexMetadata {
                    uuid: Uuid::new_v4(),
                    name: "unknown_bitmap".into(),
                    fragment_bitmap: None,
                    ..by_id.clone()
                },
                _ => unreachable!(),
            };
            let raw_tx = Transaction::new(
                dataset.manifest.version,
                Operation::CreateIndex {
                    new_indices: vec![extra],
                    removed_indices: Vec::new(),
                },
                None,
            );
            dataset
                .apply_commit(raw_tx, &Default::default(), &Default::default())
                .await
                .unwrap();
            dataset = Dataset::open(dir.as_str()).await.unwrap();
            other
        }
    };

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    if kind != "unknown_bitmap" {
        tx.append(vec![
            record_batch!(("id", Int32, [2, 3]), ("text", Utf8, ["charlie", "delta"])).unwrap(),
        ])
        .await
        .unwrap();
    }

    // Implicit append skips the ineligible index without opening FTS files and still extends by_id.
    tx.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    // Explicit targeting still fails with an informative error.
    let err = tx
        .optimize_indices(&append_index(target_name))
        .await
        .unwrap_err();
    match kind {
        "multi_field" | "keyless" => {
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains("one keyed field"), "{err}");
        }
        "unregistered_plugin" => {
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(
                err.to_string().contains("No scalar index plugin found"),
                "{err}"
            );
        }
        "unknown_bitmap" => {
            assert!(matches!(err, Error::NotSupported { .. }), "{err}");
            assert!(
                err.to_string().contains("unknown fragment coverage"),
                "{err}"
            );
        }
        "fts_missing_metadata" => {
            assert!(matches!(err, Error::IO { .. }), "{err}");
            assert!(err.to_string().contains("Not found"), "{err}");
            assert!(
                err.to_string().contains(removed_uuid.as_deref().unwrap()),
                "{err}"
            );
        }
        _ => unreachable!(),
    }

    let committed = tx.commit().await.unwrap();
    assert_eq!(
        committed.load_indices_by_name("by_id").await.unwrap().len(),
        2
    );
    assert_eq!(
        load_all_indices(&committed)
            .await
            .unwrap()
            .iter()
            .filter(|idx| idx.name == target_name)
            .count(),
        1
    );
}

#[tokio::test]
async fn test_staged_optimize_indices_implicit_propagates_unreadable_eligible_index() {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![
            record_batch!(("id", Int32, [0, 1]), ("text", Utf8, ["alpha", "bravo"])).unwrap(),
        ])
        .await
        .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("by_id".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::BTree,
            Some("broken_text".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let broken = dataset.load_indices_by_name("broken_text").await.unwrap()[0].clone();
    std::fs::remove_dir_all(
        std::path::Path::new(dir.as_str())
            .join("_indices")
            .join(broken.uuid.to_string()),
    )
    .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![
        record_batch!(("id", Int32, [2, 3]), ("text", Utf8, ["charlie", "delta"])).unwrap(),
    ])
    .await
    .unwrap();

    let err = tx
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap_err();
    assert!(matches!(err, Error::IO { .. }), "{err}");
    assert!(err.to_string().contains("Not found"), "{err}");
    assert!(err.to_string().contains(&broken.uuid.to_string()), "{err}");
}

#[tokio::test]
async fn test_staged_optimize_indices_implicit_extends_committed_only_non_aliasable() {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![
            record_batch!(("id", Int32, [0, 1]), ("text", Utf8, ["alpha", "bravo"])).unwrap(),
        ])
        .await
        .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("by_id".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts".into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    // Append outside the staged transaction so there are no local fragments to alias.
    dataset = InsertBuilder::new(Arc::new(dataset))
        .with_params(&append_params())
        .execute(vec![
            record_batch!(("id", Int32, [2, 3]), ("text", Utf8, ["charlie", "delta"])).unwrap(),
        ])
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let committed = tx.commit().await.unwrap();

    assert_eq!(
        committed.load_indices_by_name("by_id").await.unwrap().len(),
        2
    );
    assert_eq!(
        committed.load_indices_by_name("fts").await.unwrap().len(),
        2
    );
}
