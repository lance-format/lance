// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exercise bounded LabelList maintenance through the public distributed API.

use std::sync::Arc;

use arrow_array::{
    Int32Array, RecordBatch, RecordBatchIterator,
    cast::AsArray,
    types::{Int32Type, Int64Type},
};
use datafusion::common::ScalarValue;
use lance::{
    Dataset, Error,
    dataset::{WriteParams, transaction::Operation},
    index::{
        DatasetIndexExt, DatasetIndexInternalExt,
        optimize::{
            IndexSegmentResult, OptimizeIndicesPlan, commit_optimize_indices, plan_optimize_indices,
        },
        scalar,
    },
};
use lance_core::{
    cache::LanceCache,
    utils::{address::RowAddress, tempfile::TempStrDir},
};
use lance_index::{
    IndexType,
    metrics::NoOpMetricsCollector,
    optimize::OptimizeOptions,
    scalar::{
        BuiltinIndexType, IndexStore, LabelListQuery, ScalarIndexParams, SearchResult,
        label_list::{
            BITMAP_LOOKUP_NAME, LABEL_LIST_NULLS_METADATA_KEY, LABEL_LIST_ROW_ADDR_DOMAIN_VERSION,
            LABEL_LIST_ROW_ID_DOMAIN_VERSION,
        },
        lance_format::LanceIndexStore,
    },
};
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;

fn params(rows_per_fragment: usize) -> WriteParams {
    WriteParams {
        max_rows_per_file: rows_per_fragment,
        ..Default::default()
    }
}

async fn execute_plan(dataset: &Dataset, plan: &OptimizeIndicesPlan) -> Vec<IndexSegmentResult> {
    let mut built = Vec::new();
    for task in &plan.tasks {
        built.extend(task.execute(dataset).await.unwrap());
    }
    let mut merged = Vec::new();
    for merge in &plan.merges {
        merged.extend(merge.execute(dataset, &built).await.unwrap());
    }
    merged
}

async fn segments(dataset: &Dataset, name: &str) -> Vec<IndexMetadata> {
    dataset.load_indices_by_name(name).await.unwrap()
}

fn coverage(segments: &[IndexMetadata]) -> RoaringBitmap {
    segments
        .iter()
        .filter_map(|segment| segment.fragment_bitmap.clone())
        .fold(RoaringBitmap::new(), |acc, bitmap| acc | bitmap)
}

fn task_groups(plan: &OptimizeIndicesPlan) -> Vec<(u32, Vec<u32>)> {
    plan.tasks
        .iter()
        .map(|task| (task.group, task.fragments.clone()))
        .collect()
}

#[tokio::test]
async fn test_label_list_bounded_optimize_splits_tasks() {
    let labels = arrow_array::ListArray::from_iter_primitive::<arrow_array::types::Int64Type, _, _>(
        (0..8).map(|i| Some(vec![Some(i % 2)])),
    );
    let batch = RecordBatch::try_from_iter([("labels", Arc::new(labels) as arrow_array::ArrayRef)])
        .unwrap();
    let test_dir = TempStrDir::default();
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(reader, &*test_dir, Some(params(8)))
        .await
        .unwrap();
    dataset
        .create_index(
            &["labels"],
            IndexType::LabelList,
            Some("labels_idx".to_string()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList),
            true,
        )
        .await
        .unwrap();
    for _ in 0..3 {
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        dataset.append(reader, Some(params(8))).await.unwrap();
    }

    let options = OptimizeOptions::append().max_rows_per_task(Some(8));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(
        task_groups(&plan),
        vec![(0, vec![1]), (0, vec![2]), (0, vec![3])]
    );
}

fn label_list_optimize_batch(first_id: i32, rows: usize) -> RecordBatch {
    let labels = arrow_array::ListArray::from_iter_primitive::<Int64Type, _, _>(
        (first_id..first_id + rows as i32).map(|id| match id % 8 {
            0 => Some(vec![Some(1), Some(2)]),
            1 => None,
            2 => Some(vec![]),
            3 => Some(vec![Some(1), None]),
            4 => Some(vec![None]),
            5 => Some(vec![Some(2)]),
            6 => Some(vec![Some(1), Some(1)]),
            _ => Some(vec![Some(3)]),
        }),
    );
    RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(
                first_id..first_id + rows as i32,
            )) as arrow_array::ArrayRef,
        ),
        ("labels", Arc::new(labels) as arrow_array::ArrayRef),
    ])
    .unwrap()
}

async fn label_list_optimize_ids(dataset: &Dataset, predicate: &str, use_index: bool) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap();
    scan.filter(predicate).unwrap();
    scan.use_scalar_index(use_index);
    let batch = scan.try_into_batch().await.unwrap();
    let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

#[rstest::rstest]
#[tokio::test]
async fn test_has_all_missing_key_is_segment_local(#[values(false, true)] stable_row_ids: bool) {
    let test_dir = TempStrDir::default();
    let mut dataset = write_label_list_dataset(&test_dir, 8, stable_row_ids).await;
    let batch = label_list_optimize_batch(8, 8);
    let labels = arrow_array::ListArray::from_iter_primitive::<Int64Type, _, _>([
        Some(vec![Some(1)]),
        None,
        Some(vec![]),
        Some(vec![Some(1), None]),
        Some(vec![None]),
        Some(vec![Some(1)]),
        Some(vec![Some(1), Some(1)]),
        Some(vec![Some(3)]),
    ]);
    let batch = RecordBatch::try_new(
        batch.schema(),
        vec![batch.column(0).clone(), Arc::new(labels)],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset.append(reader, Some(params(8))).await.unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let batch = label_list_optimize_batch(16, 8);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset.append(reader, Some(params(8))).await.unwrap();
    dataset.delete("id = 11").await.unwrap();
    let indexed = segments(&dataset, "labels_idx").await;
    assert_eq!(indexed.len(), 2);
    assert_eq!(coverage(&indexed), (0..2).collect::<RoaringBitmap>());

    let predicate = "array_has_all(labels, [1, 2])";
    let mut scan = dataset.scan();
    scan.filter(predicate).unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    assert_eq!(
        label_list_optimize_ids(&dataset, predicate, true).await,
        vec![0, 16]
    );
    for predicate in [
        predicate,
        "array_has_all(labels, [1, 1, 2])",
        "NOT array_has_all(labels, [1, 2])",
        "array_has_all(labels, [1, 2]) OR array_has(labels, 3)",
        "array_has_all(labels, [])",
    ] {
        assert_eq!(
            label_list_optimize_ids(&dataset, predicate, true).await,
            label_list_optimize_ids(&dataset, predicate, false).await,
            "{predicate}"
        );
    }
}

#[tokio::test]
async fn test_has_all_missing_key_preserves_cold_null_metadata_error() {
    let test_dir = TempStrDir::default();
    let dataset = write_label_list_dataset(&test_dir, 8, false).await;
    let old = segments(&dataset, "labels_idx").await;
    let mut malformed = old[0].clone();
    malformed.uuid = uuid::Uuid::new_v4();
    malformed.files = None;
    let store = LanceIndexStore::new(
        dataset.storage(None).await.unwrap(),
        dataset.indices_dir().join(malformed.uuid.to_string()),
        Arc::new(LanceCache::no_cache()),
    );
    // Use a Bitmap-shaped file with a real posting and no list NULL metadata.
    let mut posting = Vec::new();
    lance_select::RowAddrTreeMap::from_iter([0])
        .serialize_into(&mut posting)
        .unwrap();
    let columns = RecordBatch::try_from_iter([
        (
            "keys",
            Arc::new(arrow_array::Int64Array::from(vec![1])) as arrow_array::ArrayRef,
        ),
        (
            "bitmaps",
            Arc::new(arrow_array::BinaryArray::from_vec(vec![posting.as_slice()]))
                as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let mut writer = store
        .new_index_file(BITMAP_LOOKUP_NAME, columns.schema())
        .await
        .unwrap();
    writer.write_record_batch(columns).await.unwrap();
    writer.finish().await.unwrap();
    let uri: &str = &test_dir;
    Dataset::commit(
        uri,
        Operation::CreateIndex {
            new_indices: vec![malformed],
            removed_indices: old,
        },
        Some(dataset.manifest.version),
        None,
        None,
        dataset.session(),
        false,
    )
    .await
    .unwrap();
    let cold = Dataset::open(uri).await.unwrap();
    let mut scan = cold.scan();
    scan.filter("array_has_all(labels, [1, 999])").unwrap();
    let err = scan.try_into_batch().await.unwrap_err();
    assert!(
        err.to_string().contains(&format!(
            "missing required metadata key {LABEL_LIST_NULLS_METADATA_KEY}"
        )),
        "{err}"
    );
}

#[rstest::rstest]
#[tokio::test]
async fn test_label_list_split_round_trip_and_queries(#[values(false, true)] stable_row_ids: bool) {
    let test_dir = TempStrDir::default();
    let mut dataset = write_label_list_dataset(&test_dir, 8, stable_row_ids).await;
    let batch = label_list_optimize_batch(8, 24);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset.append(reader, Some(params(8))).await.unwrap();

    let options = OptimizeOptions::merge(1).max_rows_per_task(Some(8));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let plan: OptimizeIndicesPlan =
        serde_json::from_str(&serde_json::to_string(&plan).unwrap()).unwrap();
    assert_eq!(
        task_groups(&plan),
        vec![(0, vec![1]), (0, vec![2]), (0, vec![3])],
    );
    assert_eq!(plan.merges.len(), 1);
    assert_eq!(plan.merges[0].old_segments.len(), 1);
    assert!(plan.tasks.iter().all(|task| task.old_segments.is_empty()));

    let mut built = Vec::new();
    for task in &plan.tasks {
        let result = task.execute(&dataset).await.unwrap().unwrap();
        let result: IndexSegmentResult =
            serde_json::from_str(&serde_json::to_string(&result).unwrap()).unwrap();
        built.push(result);
    }
    let duplicate = vec![built[0].clone(), built[0].clone()];
    let error = plan.merges[0]
        .execute(&dataset, &duplicate)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("duplicate segment uuid"));

    let retried = plan.tasks[0].execute(&dataset).await.unwrap().unwrap();
    let error = plan.merges[0]
        .execute(&dataset, &[built[0].clone(), retried])
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("overlapping fragment coverage"));

    built.reverse();
    let merged = plan.merges[0]
        .execute(&dataset, &built)
        .await
        .unwrap()
        .unwrap();
    let merged: IndexSegmentResult =
        serde_json::from_str(&serde_json::to_string(&merged).unwrap()).unwrap();
    commit_optimize_indices(&mut dataset, vec![merged], &options)
        .await
        .unwrap();
    let actual = segments(&dataset, "labels_idx").await;
    assert_eq!(actual.len(), 1);
    assert_eq!(coverage(&actual), (0u32..4).collect::<RoaringBitmap>());
    for predicate in [
        "array_has_any(labels, [1])",
        "array_has_any(labels, [2, 3])",
        "array_has_all(labels, [1, 2])",
        "array_contains(labels, 1)",
        "array_contains(labels, 3)",
        "NOT array_has_any(labels, [1])",
        "array_has_any(labels, [])",
        "array_has_all(labels, [])",
        "array_contains(labels, NULL)",
    ] {
        assert_eq!(
            label_list_optimize_ids(&dataset, predicate, true).await,
            label_list_optimize_ids(&dataset, predicate, false).await,
            "{predicate}; stable_row_ids={stable_row_ids}",
        );
    }
    let mut scan = dataset.scan();
    scan.filter("array_has_any(labels, [1])").unwrap();
    let explain = scan.explain_plan(false).await.unwrap();
    assert!(explain.contains("ScalarIndexQuery"), "{explain}");
}

#[tokio::test]
async fn test_label_list_single_task_merges_old_segments() {
    let test_dir = TempStrDir::default();
    let mut dataset = write_label_list_dataset(&test_dir, 16, true).await;
    let batch = label_list_optimize_batch(16, 8);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset.append(reader, Some(params(8))).await.unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(segments(&dataset, "labels_idx").await.len(), 2);
    dataset
        .delete("id < 8 OR id = 17 OR id = 19")
        .await
        .unwrap();
    let batch = label_list_optimize_batch(24, 8);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset.append(reader, Some(params(8))).await.unwrap();

    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(8));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&plan), vec![(0, vec![3])]);
    assert_eq!(plan.tasks[0].old_segments.len(), 2);
    assert_eq!(plan.tasks[0].num_indices_to_merge, Some(2));
    assert_eq!(plan.merges.len(), 1);
    assert!(plan.merges[0].old_segments.is_empty());

    let store = dataset.storage(None).await.unwrap();
    store.io_stats_incremental();
    let built = plan.tasks[0].execute(&dataset).await.unwrap().unwrap();
    let stats = store.io_stats_incremental();
    let read_data_file = |fragment_id| {
        let fragment = dataset.get_fragment(fragment_id).unwrap();
        fragment.metadata().files.iter().any(|file| {
            stats
                .requests
                .iter()
                .any(|request| request.path.as_ref().ends_with(&file.path))
        })
    };
    assert!(read_data_file(3), "the task must read the new fragment");
    for fragment_id in [1, 2] {
        assert!(
            !read_data_file(fragment_id),
            "the task must reuse the index for old fragment {fragment_id}",
        );
    }

    assert_eq!(
        built.segment.fragment_bitmap,
        Some([1u32, 2, 3].into_iter().collect()),
    );
    assert_eq!(built.replaces.len(), 2);
    let built_uuid = built.segment.uuid;
    let merged = plan.merges[0]
        .execute(&dataset, &[built])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(merged.segment.uuid, built_uuid);

    let index =
        scalar::open_scalar_index(&dataset, "labels", &merged.segment, &NoOpMetricsCollector)
            .await
            .unwrap();
    let query = LabelListQuery::HasAnyLabel(vec![ScalarValue::Int64(Some(1))]);
    let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
    let SearchResult::Exact(matches) = result else {
        panic!("expected exact LabelList result");
    };
    let addresses = |rows: &[(u32, u32)]| {
        rows.iter()
            .map(|&(fragment, offset)| RowAddress::new_from_parts(fragment, offset))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        matches.true_rows().row_addrs().unwrap().collect::<Vec<_>>(),
        addresses(&[
            (1, 0),
            (1, 3),
            (1, 6),
            (2, 0),
            (2, 6),
            (3, 0),
            (3, 3),
            (3, 6)
        ]),
    );
    assert_eq!(
        matches.null_rows().row_addrs().unwrap().collect::<Vec<_>>(),
        addresses(&[(1, 1), (3, 1)]),
    );
    drop(index);
    commit_optimize_indices(&mut dataset, vec![merged], &options)
        .await
        .unwrap();
    let actual = segments(&dataset, "labels_idx").await;
    assert_eq!(actual.len(), 1);
    assert_eq!(coverage(&actual), [1u32, 2, 3].into_iter().collect());
}

#[rstest::rstest]
#[tokio::test]
async fn test_label_list_split_merge_cleans_partial_deletions(
    #[values(false, true)] stable_row_ids: bool,
) {
    let test_dir = TempStrDir::default();
    let mut dataset = write_label_list_dataset(&test_dir, 8, stable_row_ids).await;
    dataset.delete("id = 1 OR id = 3").await.unwrap();
    let batch = label_list_optimize_batch(8, 8);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset.append(reader, Some(params(8))).await.unwrap();
    assert_eq!(**dataset.fragment_bitmap(), [0u32, 1].into_iter().collect());

    let options = OptimizeOptions::merge(1).max_rows_per_task(Some(8));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&plan), vec![(0, vec![1])]);
    assert_eq!(plan.tasks[0].old_segments.len(), 1);
    assert_eq!(plan.merges.len(), 1);
    assert!(plan.merges[0].old_segments.is_empty());
    let built = plan.tasks[0].execute(&dataset).await.unwrap().unwrap();
    let merged = plan.merges[0]
        .execute(&dataset, &[built])
        .await
        .unwrap()
        .unwrap();
    let index =
        scalar::open_scalar_index(&dataset, "labels", &merged.segment, &NoOpMetricsCollector)
            .await
            .unwrap();
    let query = LabelListQuery::HasAnyLabel(vec![ScalarValue::Int64(Some(1))]);
    let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
    let SearchResult::Exact(matches) = result else {
        panic!("expected exact LabelList result");
    };
    let true_rows: Vec<_> = matches.true_rows().row_addrs().unwrap().collect();
    assert!(!true_rows.contains(&RowAddress::new_from_parts(0, 3)));
    assert!(true_rows.contains(&RowAddress::new_from_parts(0, 0)));
    assert!(true_rows.contains(&RowAddress::new_from_parts(1, 3)));
    let null_rows: Vec<_> = matches.null_rows().row_addrs().unwrap().collect();
    assert!(!null_rows.contains(&RowAddress::new_from_parts(0, 1)));
    assert!(null_rows.contains(&RowAddress::new_from_parts(1, 1)));
    drop(index);
    commit_optimize_indices(&mut dataset, vec![merged], &options)
        .await
        .unwrap();
    for predicate in [
        "array_has_any(labels, [1])",
        "NOT array_contains(labels, 1)",
    ] {
        assert_eq!(
            label_list_optimize_ids(&dataset, predicate, true).await,
            label_list_optimize_ids(&dataset, predicate, false).await,
            "{predicate}",
        );
    }
}

async fn write_label_list_dataset(uri: &str, rows: usize, stable_row_ids: bool) -> Dataset {
    let batch = label_list_optimize_batch(0, rows);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            ..params(8)
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["labels"],
            IndexType::LabelList,
            Some("labels_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList),
            true,
        )
        .await
        .unwrap();
    dataset
}

#[rstest::rstest]
#[tokio::test]
async fn test_label_list_segment_bounds(#[values(None, Some(8))] task_bound: Option<u64>) {
    let test_dir = TempStrDir::default();
    let mut dataset = write_label_list_dataset(&test_dir, 8, false).await;
    let batch = label_list_optimize_batch(8, 32);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset.append(reader, Some(params(8))).await.unwrap();
    let options = OptimizeOptions::merge(1)
        .max_rows_per_task(task_bound)
        .max_rows_per_segment(Some(16));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert!(plan.tasks.len() > 1);
    let task_limit = task_bound.unwrap_or(16);
    assert!(
        plan.tasks
            .iter()
            .all(|task| task.fragments.len() as u64 * 8 <= task_limit)
    );
    let results = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    let actual = segments(&dataset, "labels_idx").await;
    assert_eq!(coverage(&actual), (0u32..5).collect());
    assert!(
        actual
            .iter()
            .all(|segment| segment.fragment_bitmap.as_ref().unwrap().len() * 8 <= 16)
    );
    assert_eq!(
        label_list_optimize_ids(&dataset, "array_contains(labels, 1)", true).await,
        label_list_optimize_ids(&dataset, "array_contains(labels, 1)", false).await,
    );
}

#[tokio::test]
async fn test_label_list_merge_only_and_covered_noop() {
    let test_dir = TempStrDir::default();
    let mut dataset = write_label_list_dataset(&test_dir, 8, false).await;
    let batch = label_list_optimize_batch(8, 8);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset.append(reader, Some(params(8))).await.unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(segments(&dataset, "labels_idx").await.len(), 2);
    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(8));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert!(plan.tasks.is_empty());
    assert_eq!(plan.merges.len(), 1);
    assert_eq!(plan.merges[0].old_segments.len(), 2);
    let results = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    assert_eq!(segments(&dataset, "labels_idx").await.len(), 1);
    for options in [OptimizeOptions::append(), OptimizeOptions::merge(1)] {
        let options = options.max_rows_per_task(Some(8));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert!(plan.tasks.is_empty());
        assert!(plan.merges.is_empty());
    }
    assert_eq!(
        label_list_optimize_ids(&dataset, "array_contains(labels, 1)", true).await,
        label_list_optimize_ids(&dataset, "array_contains(labels, 1)", false).await,
    );
}

#[rstest::rstest]
#[tokio::test]
async fn test_label_list_incompatible_domain_stays_unsplit(
    #[values(false, true)] stable_row_ids: bool,
) {
    let test_dir = TempStrDir::default();
    let mut dataset = write_label_list_dataset(&test_dir, 8, stable_row_ids).await;
    let old_segments = segments(&dataset, "labels_idx").await;
    let mut opposite_domain = old_segments[0].clone();
    // Both identifier domains coincide within the initial fragment, so the
    // same data is a valid fixture for the opposite domain declaration.
    opposite_domain.index_version = if stable_row_ids {
        LABEL_LIST_ROW_ID_DOMAIN_VERSION as i32
    } else {
        LABEL_LIST_ROW_ADDR_DOMAIN_VERSION as i32
    };
    let uri: &str = &test_dir;
    Dataset::commit(
        uri,
        Operation::CreateIndex {
            new_indices: vec![opposite_domain],
            removed_indices: old_segments,
        },
        Some(dataset.manifest.version),
        None,
        None,
        dataset.session(),
        false,
    )
    .await
    .unwrap();
    dataset = Dataset::open(&test_dir).await.unwrap();
    let batch = label_list_optimize_batch(8, 16);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset.append(reader, Some(params(8))).await.unwrap();
    let options = OptimizeOptions::merge(1).max_rows_per_task(Some(8));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&plan), vec![(0, vec![1, 2])]);
    let results = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    assert_eq!(
        label_list_optimize_ids(&dataset, "array_contains(labels, 1)", true).await,
        label_list_optimize_ids(&dataset, "array_contains(labels, 1)", false).await,
    );
}

#[tokio::test]
async fn test_label_list_legacy_sibling_keeps_current_reference_unsplit() {
    let test_dir = TempStrDir::default();
    let mut dataset = write_label_list_dataset(&test_dir, 8, false).await;
    let batch = label_list_optimize_batch(8, 8);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset.append(reader, Some(params(8))).await.unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let old_segments = segments(&dataset, "labels_idx").await;
    assert_eq!(old_segments.len(), 2);
    let mut legacy_siblings = old_segments.clone();
    // A synthetic v0 declaration shares the current non-stable-ID domain.
    // The latest sibling remains current, so checking only it is insufficient.
    legacy_siblings[0].index_version = 0;
    let uri: &str = &test_dir;
    Dataset::commit(
        uri,
        Operation::CreateIndex {
            new_indices: legacy_siblings,
            removed_indices: old_segments,
        },
        Some(dataset.manifest.version),
        None,
        None,
        dataset.session(),
        false,
    )
    .await
    .unwrap();
    dataset = Dataset::open(uri).await.unwrap();
    let batch = label_list_optimize_batch(16, 16);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset.append(reader, Some(params(8))).await.unwrap();
    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(8));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(
        plan.tasks[0].reference.index_version,
        LABEL_LIST_ROW_ID_DOMAIN_VERSION as i32,
    );
    assert_eq!(task_groups(&plan), vec![(0, vec![2, 3])]);
    let results = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    assert_eq!(
        coverage(&segments(&dataset, "labels_idx").await),
        (0u32..4).collect()
    );
    assert_eq!(
        label_list_optimize_ids(&dataset, "array_has_all(labels, [1, 2])", true).await,
        label_list_optimize_ids(&dataset, "array_has_all(labels, [1, 2])", false).await,
    );
}

#[tokio::test]
async fn test_label_list_partial_group_can_be_completed_later() {
    let test_dir = TempStrDir::default();
    let mut dataset = write_label_list_dataset(&test_dir, 8, true).await;
    let batch = label_list_optimize_batch(8, 24);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset.append(reader, Some(params(8))).await.unwrap();
    let options = OptimizeOptions::merge(1).max_rows_per_task(Some(8));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), 3);
    let mut built = Vec::new();
    for task in &plan.tasks[..2] {
        built.push(task.execute(&dataset).await.unwrap().unwrap());
    }
    let merged = plan.merges[0]
        .execute(&dataset, &built)
        .await
        .unwrap()
        .unwrap();
    commit_optimize_indices(&mut dataset, vec![merged], &options)
        .await
        .unwrap();
    assert_eq!(
        coverage(&segments(&dataset, "labels_idx").await),
        (0u32..3).collect(),
    );
    assert_eq!(
        dataset
            .unindexed_fragments("labels_idx")
            .await
            .unwrap()
            .into_iter()
            .map(|fragment| fragment.id)
            .collect::<Vec<_>>(),
        vec![3],
    );

    let remaining = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&remaining), vec![(0, vec![3])]);
    let results = execute_plan(&dataset, &remaining).await;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    assert_eq!(
        coverage(&segments(&dataset, "labels_idx").await),
        (0u32..4).collect(),
    );
    assert_eq!(
        label_list_optimize_ids(&dataset, "array_has_all(labels, [1, 2])", true).await,
        label_list_optimize_ids(&dataset, "array_has_all(labels, [1, 2])", false).await,
    );
}

#[rstest::rstest]
#[tokio::test]
async fn assigned_label_list_append_merge_and_nulls(#[values(false, true)] stable: bool) {
    let make_batch = |ids: Vec<i32>, rows: Vec<Option<Vec<Option<&str>>>>| {
        let mut builder =
            arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
        for entry in rows {
            match entry {
                Some(items) => {
                    for item in items {
                        builder.values().append_option(item);
                    }
                    builder.append(true);
                }
                None => builder.append(false),
            }
        }
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Int32, false),
            arrow_schema::Field::new(
                "labels",
                arrow_schema::DataType::List(Arc::new(arrow_schema::Field::new(
                    "item",
                    arrow_schema::DataType::Utf8,
                    true,
                ))),
                true,
            ),
        ]));
        RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(ids)), Arc::new(builder.finish())],
        )
        .unwrap()
    };

    let initial = make_batch(
        vec![0, 1, 2, 3],
        vec![
            Some(vec![Some("a"), Some("b")]),
            Some(vec![Some("b"), None]),
            Some(vec![]),
            None,
        ],
    );
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], initial.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: stable,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let idx_params = ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList);
    let mut staged = Vec::new();
    let fragments = ds.fragment_bitmap().as_ref().clone();
    for fragment in fragments.iter() {
        staged.push(
            ds.create_index_builder(&["labels"], IndexType::LabelList, &idx_params)
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    ds.commit_existing_index_segments("labels_idx", "labels", staged)
        .await
        .unwrap();

    // Append unindexed tail containing NULL list, duplicate, and NULL element.
    let tail = make_batch(
        vec![4, 5],
        vec![Some(vec![Some("a"), Some("a"), None]), None],
    );
    ds.append(
        RecordBatchIterator::new(vec![Ok(tail.clone())], tail.schema()),
        None,
    )
    .await
    .unwrap();
    ds.delete("id = 1").await.unwrap();

    let planner =
        lance_datafusion::planner::Planner::new(Arc::new(arrow_schema::Schema::from(ds.schema())));
    let expr_not = planner
        .optimize_expr(planner.parse_filter("NOT array_has(labels, 'a')").unwrap())
        .unwrap();
    let expected_version = if stable {
        LABEL_LIST_ROW_ADDR_DOMAIN_VERSION as i32
    } else {
        LABEL_LIST_ROW_ID_DOMAIN_VERSION as i32
    };

    // Before optimizing: tail fragment is unindexed -> conservative unknown.
    let old_segments = segments(&ds, "labels_idx").await;
    assert_eq!(old_segments.len(), 2);
    let old_uuids = old_segments.iter().map(|s| s.uuid).collect::<Vec<_>>();
    let (unknown, cov) = lance::dataset::retrieval::evaluate_assigned_scalar_filter(
        &Arc::new(ds.clone()),
        "labels_idx",
        &expr_not,
        ds.fragment_bitmap().as_ref(),
        &old_uuids,
        &[],
    )
    .await
    .unwrap();
    assert!(!unknown.is_exact());
    assert!(cov.is_empty());
    assert_eq!(unknown.lower, lance_select::RowAddrMask::allow_nothing());

    // Test both optimize(append) and optimize(merge).
    for merge in [false, true] {
        let options = if merge {
            OptimizeOptions::merge(usize::MAX)
        } else {
            OptimizeOptions::append()
        };
        ds.optimize_indices(&options).await.unwrap();
        let segs = segments(&ds, "labels_idx").await;
        assert_eq!(segs.len(), if merge { 1 } else { 3 });
        assert!(segs.iter().all(|s| s.index_version == expected_version));
        let assigned = segs.iter().map(|s| s.uuid).collect::<Vec<_>>();
        let ds_arc = Arc::new(ds.clone());
        let (bounds, covered) = lance::dataset::retrieval::evaluate_assigned_scalar_filter(
            &ds_arc,
            "labels_idx",
            &expr_not,
            ds.fragment_bitmap().as_ref(),
            &assigned,
            &[],
        )
        .await
        .unwrap();
        assert!(bounds.is_exact());
        assert_eq!(bounds.domain, lance_select::MaskDomain::RowAddress);
        assert_eq!(&covered, ds.fragment_bitmap().as_ref());

        // Independent oracle scan with scalar index disabled.
        let mut scan = ds.scan();
        scan.filter("NOT array_has(labels, 'a')")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .with_row_address()
            .use_scalar_index(false);
        let oracle = scan.try_into_batch().await.unwrap();
        assert_eq!(oracle["id"].as_primitive::<Int32Type>().values(), &[2]);
        let mut expected_addrs = oracle[lance_core::ROW_ADDR]
            .as_primitive::<arrow_array::types::UInt64Type>()
            .values()
            .to_vec();
        expected_addrs.sort_unstable();

        let mut all = ds.scan();
        all.project(&["id"])
            .unwrap()
            .with_row_address()
            .use_scalar_index(false);
        let all_batch = all.try_into_batch().await.unwrap();
        for mask in [&bounds.lower, &bounds.upper] {
            let mut actual = all_batch[lance_core::ROW_ADDR]
                .as_primitive::<arrow_array::types::UInt64Type>()
                .values()
                .iter()
                .copied()
                .filter(|a| mask.selected(*a))
                .collect::<Vec<_>>();
            actual.sort_unstable();
            assert_eq!(actual, expected_addrs);
        }

        // Verify TwoMask round-trip.
        let batch = bounds
            .serialize(
                &covered,
                lance_select::result::IndexExprResultWireFormat::TwoMask,
            )
            .unwrap();
        let (decoded, decoded_cov) = lance_select::IndexExprResult::deserialize(&batch).unwrap();
        assert_eq!(decoded.lower, bounds.lower);
        assert_eq!(decoded.upper, bounds.upper);
        assert_eq!(decoded_cov, covered);
    }
}

#[tokio::test]
async fn test_label_list_mixed_v0_v1_segments_fallback_for_is_null_both_orders() {
    for v0_first in [true, false] {
        let test_dir = TempStrDir::default();
        let mut dataset = write_label_list_dataset(&test_dir, 8, false).await;
        let batch = label_list_optimize_batch(8, 8);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        dataset.append(reader, Some(params(8))).await.unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        let old_segments = segments(&dataset, "labels_idx").await;
        assert_eq!(old_segments.len(), 2);
        let mut mixed = old_segments.clone();
        if v0_first {
            mixed[0].index_version = 0;
            mixed[1].index_version = LABEL_LIST_ROW_ID_DOMAIN_VERSION as i32;
        } else {
            mixed[0].index_version = LABEL_LIST_ROW_ID_DOMAIN_VERSION as i32;
            mixed[1].index_version = 0;
        }

        let uri: &str = &test_dir;
        Dataset::commit(
            uri,
            Operation::CreateIndex {
                new_indices: mixed,
                removed_indices: old_segments,
            },
            Some(dataset.manifest.version),
            None,
            None,
            dataset.session(),
            false,
        )
        .await
        .unwrap();
        dataset = Dataset::open(uri).await.unwrap();

        // Both orders ([v0, v1] and [v1, v0]) must suppress IS NULL / IS NOT NULL
        // pushdown across the logical index group and match flat scan identically.
        for filter in ["labels IS NULL", "labels IS NOT NULL"] {
            let mut plan_scan = dataset.scan();
            plan_scan.filter(filter).unwrap();
            let plan = plan_scan.explain_plan(false).await.unwrap();
            assert!(
                !plan.contains("ScalarIndexQuery"),
                "mixed v0+v1 (v0_first={v0_first}) must not push down `{filter}`:\n{plan}"
            );
            assert_eq!(
                label_list_optimize_ids(&dataset, filter, true).await,
                label_list_optimize_ids(&dataset, filter, false).await,
                "mixed v0+v1 (v0_first={v0_first}) mismatch for `{filter}`"
            );
        }

        // Non-IS-NULL label lookups still use the index.
        let mut plan_scan = dataset.scan();
        plan_scan.filter("array_has_any(labels, [1])").unwrap();
        let plan = plan_scan.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ScalarIndexQuery"),
            "mixed v0+v1 (v0_first={v0_first}) should still push down array_has_any:\n{plan}"
        );
        assert_eq!(
            label_list_optimize_ids(&dataset, "array_has_any(labels, [1])", true).await,
            label_list_optimize_ids(&dataset, "array_has_any(labels, [1])", false).await,
        );
    }
}

#[tokio::test]
async fn test_label_list_mixed_v0_v2_domain_mismatch_rejected() {
    let test_dir = TempStrDir::default();
    let mut dataset = write_label_list_dataset(&test_dir, 8, true).await;
    let batch = label_list_optimize_batch(8, 8);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset
        .append(
            reader,
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 8,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let old_segments = segments(&dataset, "labels_idx").await;
    assert_eq!(old_segments.len(), 2);
    assert!(
        old_segments
            .iter()
            .all(|seg| seg.index_version == LABEL_LIST_ROW_ADDR_DOMAIN_VERSION as i32)
    );
    let mut mismatched = old_segments.clone();
    mismatched[0].index_version = 0;

    let uri: &str = &test_dir;
    let err = Dataset::commit(
        uri,
        Operation::CreateIndex {
            new_indices: mismatched,
            removed_indices: old_segments,
        },
        Some(dataset.manifest.version),
        None,
        None,
        dataset.session(),
        false,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. } | Error::Internal { .. }),
        "expected domain mismatch rejection for mixed v0+v2 segments, got: {err}"
    );
}
