use arrow_array::ArrayRef;
use arrow_array::RecordBatch;
use lance::Error;
use lance_core::ROW_ADDR;
use lance_core::ROW_ID;
use roaring::RoaringBitmap;
use std::collections::BTreeSet;
use std::ops::Bound;
use std::sync::Arc;

use arrow::array::AsArray;
use arrow::datatypes::{Int32Type, UInt32Type, UInt64Type};
use datafusion::scalar::ScalarValue;
use futures::TryStreamExt;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempStrDir;
use lance_datagen::{ArrayGeneratorExt, array};
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::bitmap::BITMAP_LOOKUP_NAME;
use lance_index::scalar::lookup_schema;
use lance_index::scalar::{
    BuiltinIndexType, SargableQuery, ScalarIndexParams, SearchOptions, SearchResult,
};
use lance_select::{RowAddrTreeMap, RowSetOps};
use rstest::rstest;

use lance::Dataset;
use lance::dataset::UpdateBuilder;
use lance::dataset::WriteParams;
use lance::dataset::optimize::{CompactionOptions, compact_files};
use lance::dataset::write::WriteMode;
use lance::dataset::{MergeInsertBuilder, MergeInsertWriteMode, WhenMatched, WhenNotMatched};
use lance::index::{CreateIndexBuilder, DatasetIndexExt};
use lance::utils::test::{DatagenExt, FragmentCount, FragmentRowCount, copy_test_data_to_tmp};

use lance::Result;
use lance::index::DatasetIndexInternalExt;
use lance::index::test_util::{LogicalScalarIndex, open_scalar_index_segments};
use lance::utils::test::internals::{open_named_scalar_index, scalar_index_fragment_bitmap};

#[rstest::rstest]
#[case::legacy_first(false)]
#[case::address_first(true)]
#[tokio::test]
async fn test_staged_btree_row_domains_reject_mixed_logical_view(#[case] reverse: bool) {
    let dir = copy_test_data_to_tmp("v14.0.0-beta.15/stable_row_id_btree.lance").unwrap();
    let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
    let legacy = dataset.load_indices_by_name("value_idx").await.unwrap();
    let legacy = legacy
        .iter()
        .find(|segment| segment.fragment_bitmap.as_ref().unwrap().contains(0))
        .unwrap();
    let legacy_index = dataset
        .open_scalar_index("value", &legacy.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(!legacy_index.results_are_row_addresses());

    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let mut current = Vec::with_capacity(2);
    for fragment_id in [0, 1] {
        current.push(
            dataset
                .create_index_builder(&["value"], IndexType::BTree, &params)
                .name("value_idx".into())
                .replace(true)
                .fragments(vec![fragment_id])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("value_idx", "value", current.clone())
        .await
        .unwrap();
    let current_index = dataset
        .open_scalar_index("value", &current[1].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(current_index.results_are_row_addresses());

    let mut segments = vec![
        (legacy.clone(), legacy_index),
        (current[1].clone(), current_index),
    ];
    if reverse {
        segments.reverse();
    }
    let error = LogicalScalarIndex::try_new(&dataset, "value_idx".into(), "value".into(), segments)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("mixes row-ID and row-address"));
}

/// A legacy row-id segment still maps a value to a row that an update moved
/// out of its fragments, keeping its stable row id. Neither search nor lookup
/// may report that row for its old value.
#[tokio::test]
async fn test_search_and_lookup_drop_rows_moved_out_of_legacy_row_id_segments() {
    let dir = copy_test_data_to_tmp("v14.0.0-beta.15/stable_row_id_btree.lance").unwrap();
    let dataset = Dataset::open(&dir.path_str()).await.unwrap();
    let dataset = UpdateBuilder::new(Arc::new(dataset))
        .update_where("value = 9")
        .unwrap()
        .set("value", "100")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;

    let logical = open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(!logical.results_are_row_addresses());
    for (value, matches) in [(9, 0), (10, 1)] {
        let result = logical
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(value))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(
            result.row_addrs().selected_rows().len(),
            Some(matches),
            "value = {value}"
        );
    }
    let keys = Arc::new(arrow_array::Int32Array::from(vec![9, 10]));
    let batches: Vec<RecordBatch> = logical
        .lookup(keys, &NoOpMetricsCollector)
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let key_indices = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_primitive::<UInt32Type>()
                .values()
                .to_vec()
        })
        .collect::<Vec<_>>();
    assert_eq!(key_indices, vec![1]);
}

#[rstest]
#[case::addresses(false, false)]
#[case::stable_ids(true, false)]
#[case::addresses_null(false, true)]
#[case::stable_ids_null(true, true)]
#[tokio::test]
async fn test_segment_ownership_after_update(
    #[case] stable_row_ids: bool,
    #[case] nullable: bool,
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
) {
    let batch = arrow_array::record_batch!(
        (
            "value",
            Int32,
            [
                Some(0),
                if nullable { None } else { Some(1) },
                Some(2),
                Some(3),
                Some(4),
                Some(5),
                Some(6),
                Some(7)
            ]
        ),
        (
            "text",
            Utf8,
            [
                "token", "token", "token", "token", "token", "token", "token", "token"
            ]
        )
    )
    .unwrap();
    let mut dataset = Dataset::write(
        arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(match index_type {
        IndexType::Bitmap => BuiltinIndexType::Bitmap,
        _ => BuiltinIndexType::BTree,
    });
    let old = dataset
        .create_index_builder(&["value"], index_type, &params)
        .name("value_idx".to_owned())
        .fragments(vec![0, 1])
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("value_idx", "value", vec![old.clone()])
        .await
        .unwrap();
    dataset = lance::dataset::UpdateBuilder::new(Arc::new(dataset))
        .update_where(if nullable {
            "value IS NULL"
        } else {
            "value = 1"
        })
        .unwrap()
        .set("value", "101")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    let moved_fragment = dataset.fragments().last().unwrap().id as u32;
    let new = dataset
        .create_index_builder(&["value"], index_type, &params)
        .name("value_idx".to_owned())
        .replace(true)
        .fragments(vec![moved_fragment])
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("value_idx", "value", vec![old, new])
        .await
        .unwrap();
    let predicates = if nullable {
        [
            "value IS NULL",
            "value = 101",
            "NOT (value IS NULL)",
            "NOT (value < 5)",
            "NOT (value < 0)",
        ]
    } else {
        [
            "value = 1",
            "value = 101",
            "NOT (value = 1)",
            "NOT (value < 5)",
            "NOT (value < 0)",
        ]
    };
    for predicate in predicates {
        let mut indexed = dataset.scan();
        indexed.filter(predicate).unwrap().with_row_id();
        let actual = indexed.try_into_batch().await.unwrap();
        indexed.use_scalar_index(false);
        let expected = indexed.try_into_batch().await.unwrap();
        let ids = |batch: &arrow_array::RecordBatch| {
            batch[lance_core::ROW_ID]
                .as_primitive::<arrow_array::types::UInt64Type>()
                .values()
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
        };
        assert_eq!(
            ids(&actual),
            ids(&expected),
            "{predicate}, stable_row_ids={stable_row_ids}"
        );
    }
    let missing =
        arrow_array::record_batch!(("value", Int32, [202]), ("text", Utf8, ["token"])).unwrap();
    dataset
        .append(
            arrow_array::RecordBatchIterator::new(vec![Ok(missing.clone())], missing.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &lance_index::scalar::inverted::tokenizer::InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let mut scan = dataset.scan();
    scan.prefilter(true)
        .filter(if nullable {
            "value IS NULL OR value = 202"
        } else {
            "value = 1 OR value = 202"
        })
        .unwrap();
    scan.full_text_search(lance_index::scalar::FullTextSearchQuery::new(
        "token".to_owned(),
    ))
    .unwrap();
    let result = scan.try_into_batch().await.unwrap();
    assert_eq!(
        result["value"]
            .as_primitive::<Int32Type>()
            .values()
            .as_ref(),
        &[202]
    );
}

#[tokio::test]
async fn test_open_named_scalar_index_uses_all_zonemap_segments() {
    let dataset = lance_datagen::gen_batch()
        .col("value", array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(16))
        .await
        .unwrap();
    let mut dataset = dataset;
    let fragments = dataset.get_fragments();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
    let mut segments = Vec::new();

    for fragment in &fragments {
        let segment =
            CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                .name("value_zonemap".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap();
        segments.push(segment);
    }

    dataset
        .commit_existing_index_segments("value_zonemap", "value", segments)
        .await
        .unwrap();

    let committed = dataset.load_indices_by_name("value_zonemap").await.unwrap();
    assert_eq!(committed.len(), fragments.len());

    let logical =
        open_named_scalar_index(&dataset, "value", "value_zonemap", &NoOpMetricsCollector)
            .await
            .unwrap();
    assert_eq!(
        logical.calculate_included_frags().await.unwrap(),
        dataset.table_state().fragment_bitmap.as_ref().clone()
    );

    let combined_bitmap = scalar_index_fragment_bitmap(&dataset, "value", "value_zonemap")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        combined_bitmap,
        dataset.table_state().fragment_bitmap.as_ref().clone()
    );
}

#[tokio::test]
async fn test_wide_local_btree_search_and_lookup() -> Result<()> {
    // Lower only the child test's descriptor limit; sibling tests share this process.
    #[cfg(unix)]
    if std::env::var_os("LANCE_TEST_WIDE_BTREE_CHILD").is_none() {
        const TEST: &str = "index::scalar_logical::tests::test_wide_local_btree_search_and_lookup";
        let output = std::process::Command::new("sh")
            .args([
                "-c",
                r#"ulimit -S -n 64 && exec "$0" --exact "$1" --nocapture"#,
            ])
            .arg(std::env::current_exe()?)
            .arg(TEST)
            .env("LANCE_TEST_WIDE_BTREE_CHILD", "1")
            .output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        return Ok(());
    }
    const SEGMENTS: usize = 96;
    let dir = TempStrDir::default();
    let keys = arrow_array::StringArray::from_iter_values((0..1024).map(|i| format!("key-{i:08}")));
    let batch = RecordBatch::try_from_iter([("key", Arc::new(keys) as ArrayRef)])?;
    let reader = arrow_array::RecordBatchIterator::new(
        std::iter::repeat_n(batch.clone(), SEGMENTS).map(Ok),
        batch.schema(),
    );
    let mut dataset = Dataset::write(
        reader,
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: batch.num_rows(),
            ..Default::default()
        }),
    )
    .await?;
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let mut segments = Vec::new();
    for fragment in dataset.get_fragments() {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["key"], IndexType::BTree, &params)
                .name("key_idx".to_owned())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await?,
        );
    }
    assert_eq!(segments.len(), SEGMENTS);
    dataset
        .commit_existing_index_segments("key_idx", "key", segments)
        .await?;

    // Each probe starts with a cold session. Every segment contains this key.
    let key = "key-00000512";
    let metrics = NoOpMetricsCollector;
    let open = || async {
        let dataset = Dataset::open(dir.as_str()).await?;
        open_named_scalar_index(&dataset, "key", "key_idx", &metrics).await
    };
    let hits = open()
        .await?
        .search(&SargableQuery::Equals(ScalarValue::from(key)), &metrics)
        .await?;
    assert_eq!(
        hits.row_addrs().selected_rows().len(),
        Some(SEGMENTS as u64)
    );
    let index = open().await?;
    let keys = Arc::new(arrow_array::StringArray::from(vec![key]));
    let rows: Vec<_> = index.lookup(keys, &metrics)?.try_collect().await?;
    assert_eq!(
        rows.iter().map(RecordBatch::num_rows).sum::<usize>(),
        SEGMENTS
    );
    Ok(())
}

#[tokio::test]
async fn test_open_named_scalar_index_uses_all_btree_segments() {
    let test_dir = TempStrDir::default();
    let dataset = lance_datagen::gen_batch()
        .col(
            "value",
            array::fill::<Int32Type>(7).with_nulls(&[true, false, true, true]),
        )
        .into_dataset(
            test_dir.as_str(),
            FragmentCount::from(4),
            FragmentRowCount::from(16),
        )
        .await
        .unwrap();
    let mut dataset = dataset;
    let fragments = dataset.get_fragments();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let mut segments = Vec::new();

    for fragment in &fragments {
        let segment = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
            .name("value_btree".to_string())
            .fragments(vec![fragment.id() as u32])
            .execute_uncommitted()
            .await
            .unwrap();
        segments.push(segment);
    }

    dataset
        .commit_existing_index_segments("value_btree", "value", segments)
        .await
        .unwrap();

    let committed = dataset.load_indices_by_name("value_btree").await.unwrap();
    assert_eq!(committed.len(), fragments.len());

    let target_fragment = fragments[1].id() as u32;
    let scope = RoaringBitmap::from_iter([target_fragment]);
    let scoped = open_scalar_index_segments(
        &dataset,
        "value",
        "value_btree",
        Some(&scope),
        None,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    assert_eq!(scoped.calculate_included_frags().await.unwrap(), scope);

    let logical = open_named_scalar_index(&dataset, "value", "value_btree", &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(logical.index_type(), IndexType::BTree);
    assert_eq!(
        logical.calculate_included_frags().await.unwrap(),
        dataset.table_state().fragment_bitmap.as_ref().clone()
    );

    let query = SargableQuery::Equals(ScalarValue::Int32(Some(99)));
    let tracked = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
    let SearchResult::Exact(tracked) = tracked else {
        panic!("BTree search should be exact");
    };
    assert!(tracked.true_rows().is_empty());
    assert!(!tracked.null_rows().is_empty());

    let untracked = logical
        .search_with_options(
            &query,
            SearchOptions::default().with_track_nulls(false),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
    assert_eq!(untracked, SearchResult::exact(RowAddrTreeMap::default()));

    let combined_bitmap = scalar_index_fragment_bitmap(&dataset, "value", "value_btree")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        combined_bitmap,
        dataset.table_state().fragment_bitmap.as_ref().clone()
    );
}

#[tokio::test]
async fn test_open_scalar_index_segments_keeps_partial_overlap() {
    let test_dir = TempStrDir::default();
    let mut dataset = lance_datagen::gen_batch()
        .col("value", array::step::<Int32Type>())
        .into_dataset(
            test_dir.as_str(),
            FragmentCount::from(4),
            FragmentRowCount::from(16),
        )
        .await
        .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let fragments = dataset.get_fragments();
    let mut segments = Vec::with_capacity(2);
    for pair in fragments.chunks(2) {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
                .name("value_btree_pairs".to_string())
                .fragments(pair.iter().map(|fragment| fragment.id() as u32).collect())
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("value_btree_pairs", "value", segments)
        .await
        .unwrap();

    let target_fragment = fragments[1].id() as u32;
    let scoped = open_scalar_index_segments(
        &dataset,
        "value",
        "value_btree_pairs",
        Some(&RoaringBitmap::from_iter([target_fragment])),
        None,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();

    assert_eq!(
        scoped.calculate_included_frags().await.unwrap(),
        RoaringBitmap::from_iter([fragments[0].id() as u32, target_fragment])
    );
}

#[tokio::test]
async fn test_btree_segment_search_is_exact_across_fragments() {
    let test_dir = TempStrDir::default();
    let dataset = lance_datagen::gen_batch()
        .col("value", array::step::<Int32Type>())
        .into_dataset(
            test_dir.as_str(),
            FragmentCount::from(4),
            FragmentRowCount::from(16),
        )
        .await
        .unwrap();
    let mut dataset = dataset;
    let fragments = dataset.get_fragments();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let mut segments = Vec::new();

    for fragment in &fragments {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
                .name("value_btree_search".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }

    dataset
        .commit_existing_index_segments("value_btree_search", "value", segments)
        .await
        .unwrap();

    let logical = open_named_scalar_index(
        &dataset,
        "value",
        "value_btree_search",
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();

    let query = SargableQuery::Range(
        Bound::Included(ScalarValue::Int32(Some(20))),
        Bound::Included(ScalarValue::Int32(Some(43))),
    );
    let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
    let row_addrs = match result {
        SearchResult::Exact(row_addrs) => row_addrs,
        other => panic!(
            "expected exact result from segmented btree, got {:?}",
            other
        ),
    };

    let searched_fragments = row_addrs
        .true_rows()
        .row_addrs()
        .unwrap()
        .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
        .collect::<Vec<_>>();
    assert_eq!(searched_fragments.len(), 24);
    assert_eq!(
        searched_fragments.into_iter().collect::<BTreeSet<_>>(),
        BTreeSet::from([1, 2])
    );
}

#[rstest]
#[case::btree(IndexType::BTree, BuiltinIndexType::BTree)]
#[case::bitmap(IndexType::Bitmap, BuiltinIndexType::Bitmap)]
#[tokio::test]
async fn test_segmented_lookup(#[case] index_type: IndexType, #[case] builtin: BuiltinIndexType) {
    let test_dir = TempStrDir::default();
    let mut dataset = lance_datagen::gen_batch()
        .col("value", array::step::<Int32Type>())
        .into_dataset(
            test_dir.as_str(),
            FragmentCount::from(4),
            FragmentRowCount::from(16),
        )
        .await
        .unwrap();
    let params = ScalarIndexParams::for_builtin(builtin);
    let mut segments = Vec::new();
    for fragment in dataset.get_fragments() {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["value"], index_type, &params)
                .name("value_idx".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("value_idx", "value", segments)
        .await
        .unwrap();
    let logical = open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
        .await
        .unwrap();

    // Keys resolve in whichever segment covers them; one absent.
    let keys = Arc::new(arrow_array::Int32Array::from(vec![20, 43, 99, 20, 0]));
    let batches: Vec<RecordBatch> = logical
        .lookup(keys, &NoOpMetricsCollector)
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut pairs = Vec::new();
    for batch in &batches {
        assert_eq!(
            batch.schema(),
            lookup_schema(logical.results_are_row_addresses())
        );
        pairs.extend(
            batch
                .column(0)
                .as_primitive::<UInt32Type>()
                .values()
                .iter()
                .copied()
                .zip(
                    batch
                        .column(1)
                        .as_primitive::<UInt64Type>()
                        .values()
                        .iter()
                        .copied(),
                ),
        );
    }
    pairs.sort_unstable();
    let addr = |value: u32| u64::from(RowAddress::new_from_parts(value / 16, value % 16));
    assert_eq!(
        pairs,
        vec![(0, addr(20)), (1, addr(43)), (3, addr(20)), (4, addr(0))]
    );

    // A segment's error surfaces before any stream is returned.
    let wrong_type = Arc::new(arrow_array::Int64Array::from(vec![20]));
    let err = logical
        .lookup(wrong_type, &NoOpMetricsCollector)
        .err()
        .unwrap();
    assert!(
        err.to_string().contains("lookup keys have type Int64"),
        "{err}"
    );
}

#[tokio::test]
async fn test_bitmap_segments_commit_and_query_as_logical_index() {
    let test_dir = TempStrDir::default();
    let dataset = lance_datagen::gen_batch()
        .col("value", array::step::<Int32Type>())
        .into_dataset(
            test_dir.as_str(),
            FragmentCount::from(4),
            FragmentRowCount::from(16),
        )
        .await
        .unwrap();
    let mut dataset = dataset;
    let fragments = dataset.get_fragments();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
    let mut staged = Vec::new();

    for fragment_group in fragments.chunks(2) {
        let fragment_ids = fragment_group
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<Vec<_>>();
        let segment = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::Bitmap, &params)
            .name("value_bitmap".to_string())
            .fragments(fragment_ids.clone())
            .execute_uncommitted()
            .await
            .unwrap();
        assert_eq!(
            segment
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            fragment_ids
        );
        let files = segment.files.as_ref().unwrap();
        assert!(files.iter().any(|file| file.path == BITMAP_LOOKUP_NAME));
        assert!(files.iter().all(|file| !file.path.starts_with("part_")));
        staged.push(segment);
    }

    let staged_uuids = staged
        .iter()
        .map(|segment| segment.uuid)
        .collect::<Vec<_>>();
    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    assert!(!staged_uuids.contains(&merged.uuid));
    assert_eq!(
        merged
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        fragments
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<Vec<_>>()
    );
    let files = merged.files.as_ref().unwrap();
    assert!(files.iter().any(|file| file.path == BITMAP_LOOKUP_NAME));
    assert!(files.iter().all(|file| !file.path.starts_with("part_")));

    dataset
        .commit_existing_index_segments("value_bitmap", "value", vec![merged])
        .await
        .unwrap();

    let committed = dataset.load_indices_by_name("value_bitmap").await.unwrap();
    assert_eq!(committed.len(), 1);
    assert_eq!(
        scalar_index_fragment_bitmap(&dataset, "value", "value_bitmap")
            .await
            .unwrap()
            .unwrap(),
        dataset.table_state().fragment_bitmap.as_ref().clone()
    );

    let logical = open_named_scalar_index(&dataset, "value", "value_bitmap", &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(logical.index_type(), IndexType::Bitmap);

    let query = SargableQuery::Equals(ScalarValue::Int32(Some(20)));
    let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
    let row_addrs = match result {
        SearchResult::Exact(row_addrs) => row_addrs,
        other => panic!(
            "expected exact result from segmented bitmap, got {:?}",
            other
        ),
    };

    let searched_fragments = row_addrs
        .true_rows()
        .row_addrs()
        .unwrap()
        .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
        .collect::<Vec<_>>();
    assert_eq!(searched_fragments, vec![1]);
}

#[tokio::test]
async fn test_zonemap_segment_search_keeps_fragment_ids() {
    let dataset = lance_datagen::gen_batch()
        .col("value", array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(16))
        .await
        .unwrap();
    let mut dataset = dataset;
    let target_fragment = dataset.get_fragments()[2].id() as u32;
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);

    let segment = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
        .name("value_zonemap_single_fragment".to_string())
        .fragments(vec![target_fragment])
        .execute_uncommitted()
        .await
        .unwrap();

    dataset
        .commit_existing_index_segments("value_zonemap_single_fragment", "value", vec![segment])
        .await
        .unwrap();

    let logical = open_named_scalar_index(
        &dataset,
        "value",
        "value_zonemap_single_fragment",
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();

    assert_eq!(
        logical
            .calculate_included_frags()
            .await
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![target_fragment]
    );

    let query = SargableQuery::Range(
        Bound::Included(ScalarValue::Int32(Some(0))),
        Bound::Included(ScalarValue::Int32(Some(10_000))),
    );
    let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
    let searched_fragments = result
        .row_addrs()
        .true_rows()
        .row_addrs()
        .unwrap()
        .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
        .collect::<Vec<_>>();
    assert!(!searched_fragments.is_empty());
    assert!(
        searched_fragments
            .iter()
            .all(|fragment_id| *fragment_id == target_fragment)
    );
}

#[tokio::test]
async fn test_merge_existing_index_segments_supports_zonemap_segments() {
    let dataset = lance_datagen::gen_batch()
        .col("value", array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(16))
        .await
        .unwrap();
    let mut dataset = dataset;
    let fragments = dataset.get_fragments();
    let zonemap_params = lance_index::scalar::zonemap::ZoneMapIndexBuilderParams::new(8);
    let params_json = serde_json::to_value(&zonemap_params).unwrap();
    let params =
        ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(&params_json);
    let mut staged = Vec::new();

    for fragment in &fragments {
        let segment =
            CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                .name("value_zonemap_merged".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap();
        staged.push(segment);
    }

    let staged_uuids = staged
        .iter()
        .map(|segment| segment.uuid)
        .collect::<Vec<_>>();
    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    assert!(!staged_uuids.contains(&merged.uuid));
    assert_eq!(
        merged
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        fragments
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<Vec<_>>()
    );
    assert!(
        merged
            .files
            .as_ref()
            .unwrap()
            .iter()
            .any(|file| file.path == "zonemap.lance")
    );

    dataset
        .commit_existing_index_segments("value_zonemap_merged", "value", vec![merged])
        .await
        .unwrap();

    let committed = dataset
        .load_indices_by_name("value_zonemap_merged")
        .await
        .unwrap();
    assert_eq!(committed.len(), 1);

    let logical = open_named_scalar_index(
        &dataset,
        "value",
        "value_zonemap_merged",
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    assert_eq!(logical.index_type(), IndexType::ZoneMap);
    assert_eq!(
        logical.statistics().unwrap()["rows_per_zone"],
        serde_json::json!(8)
    );
    assert_eq!(
        logical.calculate_included_frags().await.unwrap(),
        dataset.table_state().fragment_bitmap.as_ref().clone()
    );

    let query = SargableQuery::Range(
        Bound::Included(ScalarValue::Int32(Some(0))),
        Bound::Included(ScalarValue::Int32(Some(10_000))),
    );
    let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
    let searched_fragments = result
        .row_addrs()
        .true_rows()
        .row_addrs()
        .unwrap()
        .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
        .collect::<BTreeSet<_>>();
    assert_eq!(
        searched_fragments,
        fragments
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<BTreeSet<_>>()
    );

    let selective_query = SargableQuery::Range(
        Bound::Included(ScalarValue::Int32(Some(20))),
        Bound::Included(ScalarValue::Int32(Some(43))),
    );
    let selective_result = logical
        .search(&selective_query, &NoOpMetricsCollector)
        .await
        .unwrap();
    let selective_fragments = selective_result
        .row_addrs()
        .true_rows()
        .row_addrs()
        .unwrap()
        .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
        .collect::<BTreeSet<_>>();
    assert_eq!(
        selective_fragments,
        fragments[1..=2]
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<BTreeSet<_>>()
    );
}

#[tokio::test]
async fn test_merge_existing_zonemap_segments_drops_retired_fragments() {
    let tmpdir = TempStrDir::default();
    let dataset_uri = format!("file://{}", tmpdir.as_str());
    let reader = lance_datagen::gen_batch()
        .col("value", array::step::<Int32Type>())
        .into_reader_rows(
            lance_datagen::RowCount::from(64),
            lance_datagen::BatchCount::from(2),
        );
    let mut dataset = Dataset::write(
        reader,
        &dataset_uri,
        Some(WriteParams {
            max_rows_per_file: 64,
            mode: WriteMode::Overwrite,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
    let mut staged = Vec::new();
    for fragment in dataset.get_fragments() {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                .name("value_zonemap_retired".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("value_zonemap_retired", "value", staged)
        .await
        .unwrap();

    dataset.delete("value < 16").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 64,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let live_frags = dataset.table_state().fragment_bitmap.as_ref().clone();
    assert!(!live_frags.contains(0), "compaction should retire frag 0");

    let merged = dataset
        .merge_existing_index_segments(
            dataset
                .load_indices_by_name("value_zonemap_retired")
                .await
                .unwrap(),
        )
        .await
        .unwrap();
    let coverage = merged.fragment_bitmap.as_ref().unwrap();
    assert!(!coverage.contains(0), "must drop retired frag 0");
    assert!(coverage.contains(1), "must keep live indexed frag 1");

    let field_path = dataset.schema().field_path(merged.fields[0]).unwrap();
    let index = lance::index::scalar::open_scalar_index(
        &dataset,
        &field_path,
        &merged,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let query = SargableQuery::Range(
        Bound::Included(ScalarValue::Int32(Some(0))),
        Bound::Excluded(ScalarValue::Int32(Some(16))),
    );
    let searched_fragments = index
        .search(&query, &NoOpMetricsCollector)
        .await
        .unwrap()
        .row_addrs()
        .true_rows()
        .row_addrs()
        .unwrap()
        .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
        .collect::<BTreeSet<_>>();
    assert!(
        searched_fragments.is_empty(),
        "must filter retired-fragment zones"
    );
}

#[tokio::test]
async fn test_merge_then_commit_zonemap_segment_ignores_retired_fragment_coverage() {
    let tmpdir = TempStrDir::default();
    let dataset_uri = format!("file://{}", tmpdir.as_str());
    let reader = lance_datagen::gen_batch()
        .col("value", array::step::<Int32Type>())
        .into_reader_rows(
            lance_datagen::RowCount::from(64),
            lance_datagen::BatchCount::from(2),
        );
    let mut dataset = Dataset::write(
        reader,
        &dataset_uri,
        Some(WriteParams {
            max_rows_per_file: 64,
            mode: WriteMode::Overwrite,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
    let segment = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
        .name("value_zonemap_replace_retired".to_string())
        .execute_uncommitted()
        .await
        .unwrap();
    let original_coverage = segment.fragment_bitmap.as_ref().unwrap().clone();
    assert!(original_coverage.contains(0));
    assert!(original_coverage.contains(1));

    dataset
        .commit_existing_index_segments("value_zonemap_replace_retired", "value", vec![segment])
        .await
        .unwrap();

    dataset.delete("value < 16").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 64,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let live_frags = dataset.table_state().fragment_bitmap.as_ref().clone();
    assert!(!live_frags.contains(0), "compaction should retire frag 0");

    let merged = dataset
        .merge_existing_index_segments(
            dataset
                .load_indices_by_name("value_zonemap_replace_retired")
                .await
                .unwrap(),
        )
        .await
        .unwrap();
    let merged_coverage = merged.fragment_bitmap.as_ref().unwrap().clone();
    let merged_uuid = merged.uuid;

    dataset
        .commit_existing_index_segments("value_zonemap_replace_retired", "value", vec![merged])
        .await
        .unwrap();

    let committed = dataset
        .load_indices_by_name("value_zonemap_replace_retired")
        .await
        .unwrap();
    assert_eq!(committed.len(), 1);
    assert_eq!(committed[0].uuid, merged_uuid);

    let combined_bitmap =
        scalar_index_fragment_bitmap(&dataset, "value", "value_zonemap_replace_retired")
            .await
            .unwrap()
            .unwrap();
    assert_eq!(combined_bitmap, merged_coverage);
}

#[tokio::test]
async fn test_merge_existing_index_segments_rejects_mismatched_zonemap_params() {
    let dataset = lance_datagen::gen_batch()
        .col("value", array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(16))
        .await
        .unwrap();
    let mut dataset = dataset;
    let fragments = dataset.get_fragments();
    let mut staged = Vec::new();

    for (fragment, rows_per_zone) in fragments.iter().zip([8, 16]) {
        let zonemap_params =
            lance_index::scalar::zonemap::ZoneMapIndexBuilderParams::new(rows_per_zone);
        let params_json = serde_json::to_value(&zonemap_params).unwrap();
        let params =
            ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(&params_json);
        let segment =
            CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                .name("value_zonemap_mismatched".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap();
        staged.push(segment);
    }

    let err = dataset
        .merge_existing_index_segments(staged)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("different rows_per_zone values"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn test_commit_existing_zonemap_segments_replaces_overlapping_segments() {
    let dataset = lance_datagen::gen_batch()
        .col("value", array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(16))
        .await
        .unwrap();
    let mut dataset = dataset;
    let fragments = dataset.get_fragments();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);

    let mut first_segments = Vec::new();
    for fragment in &fragments {
        first_segments.push(
            CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                .name("value_zonemap_replace".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }

    dataset
        .commit_existing_index_segments("value_zonemap_replace", "value", first_segments)
        .await
        .unwrap();

    let mut replacement_segments = Vec::new();
    for fragment in &fragments {
        replacement_segments.push(
            CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                .name("value_zonemap_replace".to_string())
                .replace(true)
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    let replacement_uuids = replacement_segments
        .iter()
        .map(|segment| segment.uuid)
        .collect::<Vec<_>>();

    dataset
        .commit_existing_index_segments("value_zonemap_replace", "value", replacement_segments)
        .await
        .unwrap();

    let committed = dataset
        .load_indices_by_name("value_zonemap_replace")
        .await
        .unwrap();
    assert_eq!(committed.len(), fragments.len());
    assert_eq!(
        committed
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>(),
        replacement_uuids
    );
    assert_eq!(
        scalar_index_fragment_bitmap(&dataset, "value", "value_zonemap_replace")
            .await
            .unwrap()
            .unwrap(),
        dataset.table_state().fragment_bitmap.as_ref().clone()
    );
}

#[tokio::test]
async fn test_fmindex_segments_commit_and_query_as_logical_index() {
    let test_dir = TempStrDir::default();

    let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
        "text",
        arrow_schema::DataType::Utf8,
        false,
    )]));
    let write_params = lance::dataset::write::WriteParams {
        max_rows_per_file: 4,
        ..Default::default()
    };
    let batches = vec![
        arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(arrow_array::StringArray::from(vec![
                "the quick brown fox",
                "jumps over the lazy dog",
                "hello world from rust",
                "pack my box with five dozen liquor jugs",
                "how vexingly quick daft zebras jump",
                "the five boxing wizards jump quickly",
                "sphinx of black quartz judge my vow",
                "two driven jocks help fax my big quiz",
                "waltz bad nymph for quick jigs vex",
                "glib jocks quiz nymph to vex dwarf",
                "quick brown fox jumps again here",
                "lazy dog sleeps under the tree",
            ]))],
        )
        .unwrap(),
    ];
    let reader = arrow_array::RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(reader, test_dir.as_str(), Some(write_params))
        .await
        .unwrap();

    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 3);

    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
    let mut segments = Vec::new();
    for fragment in &fragments {
        let segment = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Fm, &params)
            .name("text_fmindex".to_string())
            .fragments(vec![fragment.id() as u32])
            .execute_uncommitted()
            .await
            .unwrap();

        assert_eq!(
            segment
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![fragment.id() as u32]
        );
        segments.push(segment);
    }

    dataset
        .commit_existing_index_segments("text_fmindex", "text", segments)
        .await
        .unwrap();

    let committed = dataset.load_indices_by_name("text_fmindex").await.unwrap();
    assert_eq!(committed.len(), fragments.len());

    let logical = open_named_scalar_index(&dataset, "text", "text_fmindex", &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(logical.index_type(), IndexType::Fm);

    let query = lance_index::scalar::TextQuery::StringContains("quick".to_string());
    let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
    let row_addrs = match result {
        SearchResult::Exact(row_addrs) => row_addrs,
        other => panic!(
            "expected exact result from segmented fmindex, got {:?}",
            other
        ),
    };
    let match_count = row_addrs.true_rows().row_addrs().unwrap().count();
    assert_eq!(
        match_count, 5,
        "expected exactly 5 matches for 'quick', got {match_count}"
    );

    // Verify fragment coverage via manifest metadata (not calculate_included_frags,
    // which derives from row addresses and may not encode fragment IDs for all layouts)
    assert_eq!(
        scalar_index_fragment_bitmap(&dataset, "text", "text_fmindex")
            .await
            .unwrap()
            .unwrap(),
        dataset.table_state().fragment_bitmap.as_ref().clone()
    );
}

#[tokio::test]
async fn test_fmindex_segments_merge_and_query() {
    let test_dir = TempStrDir::default();

    let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
        "text",
        arrow_schema::DataType::Utf8,
        false,
    )]));
    let write_params = lance::dataset::write::WriteParams {
        max_rows_per_file: 4,
        ..Default::default()
    };
    let batches = vec![
        arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(arrow_array::StringArray::from(vec![
                "alpha beta gamma delta",
                "beta gamma delta epsilon",
                "gamma delta epsilon zeta",
                "delta epsilon zeta eta",
                "epsilon zeta eta theta",
                "zeta eta theta iota",
                "eta theta iota kappa",
                "theta iota kappa lambda",
            ]))],
        )
        .unwrap(),
    ];
    let reader = arrow_array::RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(reader, test_dir.as_str(), Some(write_params))
        .await
        .unwrap();

    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 2);

    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
    let mut staged = Vec::new();
    for fragment in &fragments {
        let segment = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Fm, &params)
            .name("text_fmindex_merge".to_string())
            .fragments(vec![fragment.id() as u32])
            .execute_uncommitted()
            .await
            .unwrap();
        staged.push(segment);
    }
    assert_eq!(staged.len(), 2);

    let staged_uuids = staged.iter().map(|s| s.uuid).collect::<Vec<_>>();
    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();

    assert!(!staged_uuids.contains(&merged.uuid));
    assert_eq!(
        merged
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        fragments.iter().map(|f| f.id() as u32).collect::<Vec<_>>()
    );

    dataset
        .commit_existing_index_segments("text_fmindex_merge", "text", vec![merged])
        .await
        .unwrap();

    let committed = dataset
        .load_indices_by_name("text_fmindex_merge")
        .await
        .unwrap();
    assert_eq!(committed.len(), 1);

    let logical = open_named_scalar_index(
        &dataset,
        "text",
        "text_fmindex_merge",
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    assert_eq!(logical.index_type(), IndexType::Fm);

    let query = lance_index::scalar::TextQuery::StringContains("delta".to_string());
    let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
    let row_addrs = match result {
        SearchResult::Exact(row_addrs) => row_addrs,
        other => panic!("expected exact result from merged fmindex, got {:?}", other),
    };
    assert_eq!(row_addrs.true_rows().row_addrs().unwrap().count(), 4);

    let query = lance_index::scalar::TextQuery::StringContains("nonexistent".to_string());
    let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
    let row_addrs = match result {
        SearchResult::Exact(row_addrs) => row_addrs,
        other => panic!("expected exact result from merged fmindex, got {:?}", other),
    };
    assert_eq!(row_addrs.true_rows().row_addrs().unwrap().count(), 0);
}

#[tokio::test]
async fn test_fmindex_merge_after_compaction_drops_retired_fragments() {
    use lance::dataset::write::WriteParams;

    let test_dir = TempStrDir::default();

    let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
        "text",
        arrow_schema::DataType::Utf8,
        false,
    )]));
    // Create two fragments with 4 rows each so compaction can retire one
    let write_params = WriteParams {
        max_rows_per_file: 4,
        enable_stable_row_ids: true,
        ..Default::default()
    };
    let batches = vec![
        arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(arrow_array::StringArray::from(vec![
                "alpha beta gamma",
                "beta gamma delta",
                "gamma delta epsilon",
                "delta epsilon zeta",
                "epsilon zeta eta",
                "zeta eta theta",
                "eta theta iota",
                "theta iota kappa",
            ]))],
        )
        .unwrap(),
    ];
    let reader = arrow_array::RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(reader, test_dir.as_str(), Some(write_params))
        .await
        .unwrap();

    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 2);

    // Build per-fragment FM-Index segments and commit
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
    let mut staged = Vec::new();
    for fragment in &fragments {
        let segment = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Fm, &params)
            .name("text_fmindex_compact".to_string())
            .fragments(vec![fragment.id() as u32])
            .execute_uncommitted()
            .await
            .unwrap();
        staged.push(segment);
    }
    dataset
        .commit_existing_index_segments("text_fmindex_compact", "text", staged)
        .await
        .unwrap();

    // Verify initial state: 2 segments, both fragments live
    let committed = dataset
        .load_indices_by_name("text_fmindex_compact")
        .await
        .unwrap();
    assert_eq!(committed.len(), 2);

    // Delete rows from fragment 0 to trigger compaction retirement
    dataset.delete("text = 'alpha beta gamma'").await.unwrap();
    dataset.delete("text = 'beta gamma delta'").await.unwrap();
    lance::dataset::optimize::compact_files(
        &mut dataset,
        lance::dataset::optimize::CompactionOptions {
            target_rows_per_fragment: 4,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    let live_frags: RoaringBitmap = dataset
        .get_fragments()
        .iter()
        .map(|f| f.id() as u32)
        .collect();
    assert!(
        !live_frags.contains(0),
        "compaction should retire fragment 0"
    );

    // Merge: the retired fragment should be dropped from coverage
    let segments = dataset
        .load_indices_by_name("text_fmindex_compact")
        .await
        .unwrap();
    let merged = dataset
        .merge_existing_index_segments(segments)
        .await
        .unwrap();

    let coverage = merged.fragment_bitmap.as_ref().unwrap();
    assert!(
        !coverage.contains(0),
        "merged coverage must drop retired fragment 0"
    );
    assert!(
        coverage.contains(1),
        "merged coverage must keep live fragment 1"
    );

    // Commit the merged segment and verify search works
    dataset
        .commit_existing_index_segments("text_fmindex_compact", "text", vec![merged])
        .await
        .unwrap();

    let committed = dataset
        .load_indices_by_name("text_fmindex_compact")
        .await
        .unwrap();
    assert_eq!(committed.len(), 1);

    let logical = open_named_scalar_index(
        &dataset,
        "text",
        "text_fmindex_compact",
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();

    // "alpha" only existed in the deleted/retired rows
    let query = lance_index::scalar::TextQuery::StringContains("alpha".to_string());
    let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
    let row_addrs = match result {
        SearchResult::Exact(row_addrs) => row_addrs,
        other => panic!("expected exact result from merged fmindex, got {:?}", other),
    };
    assert_eq!(
        row_addrs.true_rows().row_addrs().unwrap().count(),
        0,
        "deleted rows from retired fragment should not appear in merged index"
    );

    // "theta" exists in fragment 1 rows only
    let query = lance_index::scalar::TextQuery::StringContains("theta".to_string());
    let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
    let row_addrs = match result {
        SearchResult::Exact(row_addrs) => row_addrs,
        other => panic!("expected exact result from merged fmindex, got {:?}", other),
    };
    assert!(
        row_addrs.true_rows().row_addrs().unwrap().count() > 0,
        "rows from live fragment should still be searchable"
    );
}

#[rstest::rstest]
#[case::plain(false)]
#[case::json(true)]
#[tokio::test]
async fn test_ngram_segment_merge_rebuilds_after_deferred_compaction(#[case] json: bool) {
    let test_dir = TempStrDir::default();
    let mut field = arrow_schema::Field::new("text", arrow_schema::DataType::Utf8, true);
    if json {
        field = field.with_metadata(std::collections::HashMap::from([(
            lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
            lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
        )]));
    }
    let schema = Arc::new(arrow_schema::Schema::new(vec![field]));
    let make_batch = |values: Vec<Option<&str>>| {
        let values = values
            .into_iter()
            .map(|value| {
                value.map(|value| {
                    if json {
                        serde_json::json!({"x": value}).to_string()
                    } else {
                        value.to_string()
                    }
                })
            })
            .collect::<Vec<_>>();
        arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(arrow_array::StringArray::from(values))],
        )
        .unwrap()
    };
    let reader = arrow_array::RecordBatchIterator::new(
        vec![Ok(make_batch(vec![Some("alpha needle"), None]))],
        schema.clone(),
    );
    Dataset::write(
        reader,
        test_dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let appended = arrow_array::RecordBatchIterator::new(
        vec![Ok(make_batch(vec![
            Some("beta needle"),
            Some("gamma stack"),
        ]))],
        schema.clone(),
    );
    let mut dataset = Dataset::write(
        appended,
        test_dir.as_str(),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let (index_type, params) = if json {
        (
            IndexType::Scalar,
            ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
                "path": "x", "target_index_type": "ngram",
            })),
        )
    } else {
        (
            IndexType::NGram,
            ScalarIndexParams::for_builtin(BuiltinIndexType::NGram),
        )
    };
    let mut segments = Vec::new();
    for fragment in dataset.get_fragments() {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["text"], index_type, &params)
                .name("text_ngram".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    let source_version = segments[0].dataset_version;
    dataset
        .create_index(
            &["text"],
            index_type,
            Some("compaction_guard".to_string()),
            &params,
            false,
        )
        .await
        .unwrap();

    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 10,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(metrics.fragments_removed > 0 && metrics.fragments_added > 0);
    assert!(dataset.version().version > source_version);

    if !json {
        let direct_commit_err = dataset
            .commit_existing_index_segments("text_ngram_direct", "text", segments.clone())
            .await
            .unwrap_err();
        assert!(
            direct_commit_err
                .to_string()
                .contains("must be rebuilt or merged")
        );
    }

    let old_postings: Vec<_> = segments
        .iter()
        .map(|segment| {
            format!(
                "{}/{}",
                segment.uuid,
                lance_index::scalar::ngram::POSTINGS_FILENAME,
            )
        })
        .collect();
    let store = dataset.object_store(None).await.unwrap();
    store.io_stats_incremental();
    let rebuild_version = dataset.version().version;
    let merged = dataset
        .merge_existing_index_segments(segments)
        .await
        .unwrap();
    let reads = store.io_stats_incremental();
    assert!(
        reads.requests.iter().all(|request| {
            old_postings
                .iter()
                .all(|file| !request.path.as_ref().ends_with(file))
        }),
        "rebuilding must not read the old postings"
    );
    assert_eq!(merged.dataset_version, rebuild_version);
    dataset
        .commit_existing_index_segments("text_ngram", "text", vec![merged])
        .await
        .unwrap();

    let committed = dataset.load_indices_by_name("text_ngram").await.unwrap();
    assert_eq!(committed.len(), 1);
    assert_eq!(committed[0].dataset_version, rebuild_version);
    assert_eq!(
        committed[0].fragment_bitmap.as_ref().unwrap(),
        dataset.table_state().fragment_bitmap.as_ref()
    );

    let logical = open_named_scalar_index(&dataset, "text", "text_ngram", &NoOpMetricsCollector)
        .await
        .unwrap();
    let query = lance_index::scalar::TextQuery::StringContains("needle".to_string());
    let query: Arc<dyn lance_index::scalar::AnyQuery> = if json {
        Arc::new(lance_index::scalar::json::JsonQuery::new(
            Arc::new(query),
            "x".into(),
        ))
    } else {
        Arc::new(query)
    };
    let result = logical
        .search(query.as_ref(), &NoOpMetricsCollector)
        .await
        .unwrap();
    let row_addrs = match result {
        SearchResult::AtMost(row_addrs) => row_addrs,
        other => panic!("expected AtMost result from ngram, got {other:?}"),
    };

    let predicate = if json {
        "contains(json_get_string(text, 'x'), 'needle')"
    } else {
        "contains(text, 'needle')"
    };
    let expected = dataset
        .scan()
        .use_scalar_index(false)
        .with_row_address()
        .filter(predicate)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let expected_addrs: RowAddrTreeMap = expected[ROW_ADDR]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .collect();
    assert_eq!(row_addrs.true_rows(), expected_addrs);
}

#[tokio::test]
async fn test_ngram_segment_merge_rejects_retired_coverage_without_remap() {
    let test_dir = TempStrDir::default();
    let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
        "text",
        arrow_schema::DataType::Utf8,
        true,
    )]));
    let make_batch = |values| {
        arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(arrow_array::StringArray::from(values))],
        )
        .unwrap()
    };
    let reader = arrow_array::RecordBatchIterator::new(
        vec![Ok(make_batch(vec!["alpha", "beta"]))],
        schema.clone(),
    );
    Dataset::write(
        reader,
        test_dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let appended =
        arrow_array::RecordBatchIterator::new(vec![Ok(make_batch(vec!["gamma", "delta"]))], schema);
    let mut dataset = Dataset::write(
        appended,
        test_dir.as_str(),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::NGram);
    let mut segments = Vec::new();
    for fragment in dataset.get_fragments() {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::NGram, &params)
                .name("text_ngram".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }

    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 10,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    // No committed index needs the compaction's record, so trim drops it
    // and nothing maps the retired coverage.
    lance::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset)
        .await
        .unwrap();

    let direct_err = dataset
        .commit_existing_index_segments("text_ngram", "text", segments.clone())
        .await
        .unwrap_err();
    assert!(direct_err.to_string().contains("must be rebuilt or merged"));

    let merge_err = dataset
        .merge_existing_index_segments(segments)
        .await
        .unwrap_err();
    assert!(
        merge_err
            .to_string()
            .contains("no applicable fragment-reuse mapping is available")
    );
}

#[tokio::test]
async fn test_fmindex_merge_filters_retired_fragment_addresses() {
    let test_dir = TempStrDir::default();

    let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
        "text",
        arrow_schema::DataType::Utf8,
        false,
    )]));
    let write_params = lance::dataset::write::WriteParams {
        max_rows_per_file: 4,
        enable_stable_row_ids: true,
        ..Default::default()
    };
    let batches = vec![
        arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(arrow_array::StringArray::from(vec![
                "alpha beta gamma",
                "beta gamma delta",
                "gamma delta epsilon",
                "delta epsilon zeta",
                "epsilon zeta eta",
                "zeta eta theta",
                "eta theta iota",
                "theta iota kappa",
            ]))],
        )
        .unwrap(),
    ];
    let reader = arrow_array::RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(reader, test_dir.as_str(), Some(write_params))
        .await
        .unwrap();

    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 2);

    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
    let segment = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Fm, &params)
        .name("text_fmindex_shrink".to_string())
        .fragments(fragments.iter().map(|f| f.id() as u32).collect())
        .execute_uncommitted()
        .await
        .unwrap();
    let source_uuid = segment.uuid;
    let unchanged = dataset
        .merge_existing_index_segments(vec![segment.clone()])
        .await
        .unwrap();
    assert_eq!(unchanged.uuid, source_uuid);

    // Retire fragment 0: delete its rows and compact it away.
    dataset.delete("text = 'alpha beta gamma'").await.unwrap();
    dataset.delete("text = 'beta gamma delta'").await.unwrap();
    lance::dataset::optimize::compact_files(
        &mut dataset,
        lance::dataset::optimize::CompactionOptions {
            target_rows_per_fragment: 4,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    let live_frags: RoaringBitmap = dataset
        .get_fragments()
        .iter()
        .map(|f| f.id() as u32)
        .collect();
    assert!(
        !live_frags.contains(0),
        "compaction should retire fragment 0"
    );
    assert!(live_frags.contains(1), "fragment 1 should stay live");

    // Filter the retired fragment without rebuilding its BWT.
    let merged = dataset
        .merge_existing_index_segments(vec![segment])
        .await
        .unwrap();
    assert_ne!(
        merged.uuid, source_uuid,
        "filtered partitions must be written to a new segment"
    );
    assert_eq!(
        merged
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![1]
    );
}

/// Legacy storage counts through MaterializeIndexExec. Deleting the unselected
/// segment directory must still leave the selected segment countable.
#[tokio::test]
async fn legacy_storage_count_opens_only_selected_segment() {
    let test_dir = TempStrDir::default();
    let mut dataset = lance_datagen::gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_dataset_with_params(
            test_dir.as_str(),
            FragmentCount::from(2),
            FragmentRowCount::from(4),
            Some(WriteParams {
                max_rows_per_file: 4,
                data_storage_version: Some(lance_file::version::LanceFileVersion::Legacy),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    assert_eq!(
        dataset.manifest.data_storage_format.lance_file_format(),
        lance_file::version::ConcreteFileVersion::V1
    );

    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let fragment_ids: Vec<u32> = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect();
    let mut segments = Vec::new();
    for fragment_id in &fragment_ids {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["i"], IndexType::BTree, &params)
                .name("i_idx".to_string())
                .fragments(vec![*fragment_id])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("i_idx", "i", segments)
        .await
        .unwrap();
    let committed = dataset.load_indices_by_name("i_idx").await.unwrap();
    let selected = committed[0].uuid;
    let omitted = committed[1].uuid;
    assert_eq!(
        dataset
            .count_indexed_rows("i_idx", "i >= 0", Some(&[selected]), None)
            .await
            .unwrap(),
        4
    );

    let omitted_dir = std::path::Path::new(test_dir.as_str())
        .join("_indices")
        .join(omitted.to_string());
    assert!(omitted_dir.is_dir(), "{}", omitted_dir.display());
    std::fs::remove_dir_all(&omitted_dir).unwrap();
    drop(dataset);

    let dataset = Dataset::open(test_dir.as_str()).await.unwrap();
    assert_eq!(
        dataset
            .count_indexed_rows("i_idx", "i >= 0", Some(&[selected]), None)
            .await
            .unwrap(),
        4
    );
    dataset
        .count_indexed_rows("i_idx", "i >= 0", Some(&[omitted]), None)
        .await
        .unwrap_err();
}

/// Rows matching `filter`; asserts the plan uses the scalar index iff `use_index`.
async fn count(dataset: &Dataset, filter: &str, use_index: bool) -> usize {
    let mut scan = dataset.scan();
    scan.project(&["id"])
        .unwrap()
        .use_scalar_index(use_index)
        .filter(filter)
        .unwrap();
    let plan = scan.explain_plan(true).await.unwrap();
    assert_eq!(plan.contains("ScalarIndexQuery"), use_index, "{plan}");
    scan.try_into_batch().await.unwrap().num_rows()
}

/// An update moves the row with `id = 0` to a new fragment (keeping its row id) and an
/// append-only optimize gives that fragment its own segment, so the old segment still
/// maps `id = 0` to the moved row. That stale posting must not be reported. On a
/// stable-row-id dataset, Bitmap, BTree and zone map hits are all row addresses, so none
/// of them must be restricted by the row-id mask.
#[rstest]
#[case::bitmap(IndexType::Bitmap, BuiltinIndexType::Bitmap, true)]
#[case::btree(IndexType::BTree, BuiltinIndexType::BTree, true)]
#[case::zone_map(IndexType::ZoneMap, BuiltinIndexType::ZoneMap, true)]
#[tokio::test]
async fn stale_posting_after_update_with_stable_row_ids(
    #[case] index_type: IndexType,
    #[case] builtin: BuiltinIndexType,
    #[case] row_addresses: bool,
) {
    let dir = TempStrDir::default();
    let batch =
        arrow_array::record_batch!(("id", UInt32, (0..256u32).collect::<Vec<_>>())).unwrap();
    let reader = arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let params = WriteParams {
        enable_stable_row_ids: true,
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, dir.as_str(), Some(params))
        .await
        .unwrap();
    let index_params = ScalarIndexParams::for_builtin(builtin);
    dataset
        .create_index(
            &["id"],
            index_type,
            Some("id_idx".into()),
            &index_params,
            true,
        )
        .await
        .unwrap();
    let segments = dataset.load_indices_by_name("id_idx").await.unwrap();
    assert_eq!(segments[0].results_are_row_addrs(), row_addresses);
    assert_eq!(count(&dataset, "id = 0", true).await, 1);

    let mut dataset = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 0")
        .unwrap()
        .set("id", "1000")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    assert_eq!(count(&dataset, "id = 0", true).await, 0);

    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(
        dataset.load_indices_by_name("id_idx").await.unwrap().len(),
        2
    );

    assert_eq!(count(&dataset, "id = 0", false).await, 0);
    assert_eq!(count(&dataset, "id = 1000", true).await, 1);
    assert_eq!(count(&dataset, "id = 0", true).await, 0);

    // Lookup leaves deletions to the caller, so with row-address hits the
    // stale posting comes back only as the deleted old copy of the row.
    if index_type != IndexType::ZoneMap {
        let logical = open_named_scalar_index(&dataset, "id", "id_idx", &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(logical.results_are_row_addresses());
        let keys = Arc::new(arrow_array::UInt32Array::from(vec![0, 1000]));
        let batches: Vec<RecordBatch> = logical
            .lookup(keys, &NoOpMetricsCollector)
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut matches = Vec::new();
        for batch in &batches {
            let key_indices = batch.column(0).as_primitive::<UInt32Type>();
            let rows = batch.column(1).as_primitive::<UInt64Type>();
            for (key_index, row) in key_indices.values().iter().zip(rows.values()) {
                let row = RowAddress::from(*row);
                let deleted = dataset
                    .get_fragment(row.fragment_id() as usize)
                    .unwrap()
                    .get_deletion_vector()
                    .await
                    .unwrap()
                    .is_some_and(|deletions| deletions.contains(row.row_offset()));
                matches.push((*key_index, deleted));
            }
        }
        matches.sort_unstable();
        assert_eq!(matches, vec![(0, true), (1, false)]);
    }
}

/// Sorted `id`s of the rows matching `filter`, with or without the scalar index.
async fn matching_ids(dataset: &Dataset, filter: &str, use_index: bool) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.project(&["id"])
        .unwrap()
        .use_scalar_index(use_index)
        .filter(filter)
        .unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

async fn value_idx_coverage(dataset: &Dataset, uuid: uuid::Uuid) -> RoaringBitmap {
    dataset
        .load_indices_by_name("value_idx")
        .await
        .unwrap()
        .into_iter()
        .find(|segment| segment.uuid == uuid)
        .and_then(|segment| segment.fragment_bitmap)
        .unwrap()
}

/// A `RewriteColumns` merge_insert gives ids 5 (a null) and 6 of fragment 1 new values in
/// place: the rows keep their addresses, and the commit takes fragment 1 out of segment
/// A's coverage while A's files keep the old entries. Once an optimize indexes fragment 1
/// into another segment, the union of coverage spans it again, so only restricting each
/// segment to its own coverage keeps A's old entries out of the answer.
#[rstest]
#[tokio::test]
async fn stale_entries_after_in_place_rewrite(
    #[values(
        IndexType::BTree,
        IndexType::Bitmap,
        IndexType::BloomFilter,
        IndexType::ZoneMap
    )]
    index_type: IndexType,
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] append_optimize: bool,
) {
    let first = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        (
            "value",
            Int32,
            [
                Some(0),
                None,
                Some(2),
                Some(3),
                Some(4),
                None,
                Some(6),
                Some(7)
            ]
        ),
        ("other", Utf8, ["a", "b", "c", "d", "e", "f", "g", "h"])
    )
    .unwrap();
    let mut dataset = Dataset::write(
        arrow_array::RecordBatchIterator::new(vec![Ok(first.clone())], first.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["value"],
            index_type,
            Some("value_idx".into()),
            &ScalarIndexParams::for_builtin(index_type.try_into().unwrap()),
            false,
        )
        .await
        .unwrap();
    let segment_a = dataset.load_indices_by_name("value_idx").await.unwrap()[0].uuid;
    let second = arrow_array::record_batch!(
        ("id", Int32, [8, 9, 10, 11]),
        ("value", Int32, [Some(8), None, Some(10), Some(11)]),
        ("other", Utf8, ["i", "j", "k", "l"])
    )
    .unwrap();
    dataset
        .append(
            arrow_array::RecordBatchIterator::new(vec![Ok(second.clone())], second.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(
        dataset
            .load_indices_by_name("value_idx")
            .await
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        value_idx_coverage(&dataset, segment_a).await,
        RoaringBitmap::from_iter([0, 1])
    );

    let source =
        arrow_array::record_batch!(("id", Int32, [5, 6]), ("value", Int32, [500, 600])).unwrap();
    let (dataset, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute_batches(vec![source])
        .await
        .unwrap();
    let mut dataset = dataset.as_ref().clone();
    assert_eq!(
        dataset
            .fragments()
            .iter()
            .map(|fragment| fragment.id)
            .collect::<Vec<_>>(),
        vec![0, 1, 2],
        "the rewrite patches fragment 1 in place"
    );
    assert_eq!(
        value_idx_coverage(&dataset, segment_a).await,
        RoaringBitmap::from_iter([0])
    );

    let options = if append_optimize {
        OptimizeOptions::append()
    } else {
        OptimizeOptions::default()
    };
    dataset.optimize_indices(&options).await.unwrap();
    let segments = dataset.load_indices_by_name("value_idx").await.unwrap();
    assert_eq!(segments.len(), if append_optimize { 3 } else { 2 });
    assert_eq!(
        value_idx_coverage(&dataset, segment_a).await,
        RoaringBitmap::from_iter([0]),
        "segment A is left as it was"
    );
    assert!(
        segments.iter().any(|segment| segment.uuid != segment_a
            && segment.fragment_bitmap.as_ref().unwrap().contains(1)),
        "another segment indexes fragment 1 again"
    );
    assert_eq!(
        segments[0].results_are_row_addrs(),
        stable_row_ids || matches!(index_type, IndexType::BloomFilter | IndexType::ZoneMap),
        "without stable row ids BTree and Bitmap segments are labeled row-id domain"
    );

    assert_eq!(
        matching_ids(&dataset, "value IS NULL", true).await,
        vec![1, 9]
    );
    assert_eq!(
        matching_ids(&dataset, "value = 6", true).await,
        Vec::<i32>::new()
    );
    // Zone map and bloom filter answers are rechecked, so they cannot serve a NOT.
    let serves_not = matches!(index_type, IndexType::BTree | IndexType::Bitmap);
    for filter in [
        "value IS NULL",
        "NOT (value IS NULL)",
        "value = 6",
        "NOT (value = 6)",
        "value = 600",
    ] {
        if serves_not || !filter.starts_with("NOT") {
            let mut scan = dataset.scan();
            scan.filter(filter).unwrap();
            let plan = scan.explain_plan(false).await.unwrap();
            assert!(plan.contains("@value_idx"), "{filter}: {plan}");
        }
        assert_eq!(
            matching_ids(&dataset, filter, true).await,
            matching_ids(&dataset, filter, false).await,
            "{filter}"
        );
    }

    if matches!(index_type, IndexType::BTree | IndexType::Bitmap) {
        let logical =
            open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                .await
                .unwrap();
        let keys = Arc::new(arrow_array::Int32Array::from(vec![6, 600]));
        let batches: Vec<RecordBatch> = logical
            .lookup(keys, &NoOpMetricsCollector)
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let row_column = if stable_row_ids { ROW_ADDR } else { ROW_ID };
        assert!(
            batches
                .iter()
                .all(|batch| batch.schema().field(1).name() == row_column)
        );
        let matches = batches
            .iter()
            .flat_map(|batch| {
                let key_indices = batch.column(0).as_primitive::<UInt32Type>();
                let rows = batch.column(1).as_primitive::<UInt64Type>();
                key_indices
                    .values()
                    .iter()
                    .copied()
                    .zip(rows.values().iter().copied())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_eq!(
            matches,
            vec![(1, u64::from(RowAddress::new_from_parts(1, 2)))]
        );
    }
}
