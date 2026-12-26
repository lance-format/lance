// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type};
use arrow_array::{FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::Schema;
use lance_arrow::FixedSizeListArrayExt;
use lance_index::optimize::OptimizeOptions;
use rstest::rstest;

use crate::Dataset;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::index::DatasetIndexExt;
use crate::utils::test::copy_test_data_to_tmp;

async fn legacy_rq_vector_for_id(dataset: &Dataset, id: i32) -> Float32Array {
    let batch = dataset
        .scan()
        .project(&["id", "vec"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = batch["id"].as_primitive::<Int32Type>();
    let position = ids
        .values()
        .iter()
        .position(|value| *value == id)
        .unwrap_or_else(|| panic!("row id {id} is missing"));
    batch["vec"]
        .as_fixed_size_list()
        .value(position)
        .as_any()
        .downcast_ref::<Float32Array>()
        .unwrap()
        .clone()
}

async fn legacy_rq_nearest(
    dataset: &Dataset,
    query: &Float32Array,
    k: usize,
    filter: Option<&str>,
) -> (Vec<i32>, Vec<f32>) {
    let mut scanner = dataset.scan();
    scanner
        .nearest("vec", query, k)
        .unwrap()
        .nprobes(2)
        .use_index(true)
        .project(&["id", "_distance"])
        .unwrap();
    if let Some(expr) = filter {
        scanner.filter(expr).unwrap().prefilter(true);
    }
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(plan.contains("ANNIvfPartition"), "{plan}");
    let result = scanner.try_into_batch().await.unwrap();
    let ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
    let dists = result["_distance"]
        .as_primitive::<Float32Type>()
        .values()
        .to_vec();
    (ids, dists)
}

async fn append_legacy_rq_rows(
    dataset: &mut Dataset,
    start_id: i32,
    count: usize,
    dim: usize,
) -> Float32Array {
    let mut ids = Vec::with_capacity(count);
    let mut values = Vec::with_capacity(count * dim);
    for row in 0..count {
        let id = start_id + row as i32;
        ids.push(id);
        let mut raw = Vec::with_capacity(dim);
        let mut norm_sq = 0.0f32;
        for c in 0..dim {
            let v = (((id as usize * 17 + c * 31 + 3) % 97) as f32) - 48.0;
            norm_sq += v * v;
            raw.push(v);
        }
        let inv_norm = norm_sq.sqrt().recip();
        values.extend(raw.into_iter().map(|v| v * inv_norm));
    }
    let first_vec = Float32Array::from(values[..dim].to_vec());
    let schema = Arc::new(Schema::from(dataset.schema()));
    let vec_array =
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), dim as i32).unwrap();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(ids)), Arc::new(vec_array)],
    )
    .unwrap();
    dataset
        .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
        .await
        .unwrap();
    first_vec
}

#[rstest]
#[case::fast_v7_rq8(
    "v7.0.0/ivf_rq8_fast.lance",
    &[0, 6, 23, 43, 75],
    &[0.0, 0.601829, 0.908342, 0.976884, 1.006835],
    &[40, 7, 56, 60, 42],
    &[0.004715, 0.537572, 1.059322, 1.208359, 1.248434],
    &[43, 75, 74, 61, 42],
)]
#[case::matrix_v038_rq4(
    "v0.38.0/ivf_rq4_matrix.lance",
    &[0, 35, 50, 77, 74],
    &[-0.000964, 0.649084, 0.652502, 0.673760, 0.690877],
    &[40, 43, 66, 77, 48],
    &[-0.001468, 0.301584, 0.656178, 0.692456, 0.758872],
    &[50, 77, 74, 65, 61],
)]
#[tokio::test]
async fn test_legacy_ivf_rq_search_and_stats(
    #[case] fixture: &str,
    #[case] expected_q0_ids: &[i32],
    #[case] expected_q0_dists: &[f32],
    #[case] expected_q40_ids: &[i32],
    #[case] expected_q40_dists: &[f32],
    #[case] expected_filtered_ids: &[i32],
) {
    let test_dir = copy_test_data_to_tmp(fixture).unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();

    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("vec_idx").await.unwrap()).unwrap();
    assert_eq!(stats["index_type"].as_str(), Some("IVF_RQ"));
    assert_eq!(stats["num_indexed_rows"].as_u64(), Some(80));

    let q0 = legacy_rq_vector_for_id(&dataset, 0).await;
    let (ids0, dists0) = legacy_rq_nearest(&dataset, &q0, 5, None).await;
    assert_eq!(ids0, expected_q0_ids);
    for (got, want) in dists0.iter().zip(expected_q0_dists.iter()) {
        assert!((got - want).abs() < 1e-3, "q0 dist {got} != {want}");
    }

    let q40 = legacy_rq_vector_for_id(&dataset, 40).await;
    let (ids40, dists40) = legacy_rq_nearest(&dataset, &q40, 5, None).await;
    assert_eq!(ids40, expected_q40_ids);
    for (got, want) in dists40.iter().zip(expected_q40_dists.iter()) {
        assert!((got - want).abs() < 1e-3, "q40 dist {got} != {want}");
    }

    let (filtered_ids, _) = legacy_rq_nearest(&dataset, &q0, 5, Some("id >= 40")).await;
    assert_eq!(filtered_ids, expected_filtered_ids);
}

#[rstest]
#[case::fast_v7_rq8("v7.0.0/ivf_rq8_fast.lance", 16)]
#[case::matrix_v038_rq4("v0.38.0/ivf_rq4_matrix.lance", 8)]
#[tokio::test]
async fn test_legacy_ivf_rq_optimize_append_merge_and_retrain(
    #[case] fixture: &str,
    #[case] dim: usize,
) {
    let test_dir = copy_test_data_to_tmp(fixture).unwrap();
    let mut dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let q0 = legacy_rq_vector_for_id(&dataset, 0).await;

    // 1. Append + delta-only optimize (`num_indices_to_merge = 0`).
    let q80 = append_legacy_rq_rows(&mut dataset, 80, 20, dim).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(
        dataset.load_indices_by_name("vec_idx").await.unwrap().len(),
        2
    );
    assert!(
        legacy_rq_nearest(&dataset, &q0, 5, None)
            .await
            .0
            .contains(&0)
    );
    assert!(
        legacy_rq_nearest(&dataset, &q80, 5, None)
            .await
            .0
            .contains(&80)
    );

    // 2. Append + merge optimize combining legacy segments and new rows.
    let q100 = append_legacy_rq_rows(&mut dataset, 100, 20, dim).await;
    dataset
        .optimize_indices(&OptimizeOptions::merge(2))
        .await
        .unwrap();
    assert_eq!(
        dataset.load_indices_by_name("vec_idx").await.unwrap().len(),
        1
    );
    assert!(
        legacy_rq_nearest(&dataset, &q0, 5, None)
            .await
            .0
            .contains(&0)
    );
    assert!(
        legacy_rq_nearest(&dataset, &q80, 5, None)
            .await
            .0
            .contains(&80)
    );
    assert!(
        legacy_rq_nearest(&dataset, &q100, 5, None)
            .await
            .0
            .contains(&100)
    );

    // 3. Retrain rebuilds the index.
    dataset
        .optimize_indices(&OptimizeOptions::retrain())
        .await
        .unwrap();
    assert_eq!(
        dataset.load_indices_by_name("vec_idx").await.unwrap().len(),
        1
    );
    assert!(
        legacy_rq_nearest(&dataset, &q0, 5, None)
            .await
            .0
            .contains(&0)
    );
    assert!(
        legacy_rq_nearest(&dataset, &q100, 5, None)
            .await
            .0
            .contains(&100)
    );
}

#[rstest]
#[case::fast_v7_rq8("v7.0.0/ivf_rq8_fast.lance")]
#[case::matrix_v038_rq4("v0.38.0/ivf_rq4_matrix.lance")]
#[tokio::test]
async fn test_legacy_ivf_rq_compact_remap(
    #[case] fixture: &str,
    #[values(false, true)] defer_index_remap: bool,
) {
    let test_dir = copy_test_data_to_tmp(fixture).unwrap();
    let mut dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let old_uuid = dataset.load_indices_by_name("vec_idx").await.unwrap()[0].uuid;
    let q40 = legacy_rq_vector_for_id(&dataset, 40).await;

    dataset.delete("id < 10").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap,
            materialize_deletions: true,
            materialize_deletions_threshold: 0.0,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    let new_uuid = dataset.load_indices_by_name("vec_idx").await.unwrap()[0].uuid;
    if defer_index_remap {
        assert_eq!(new_uuid, old_uuid);
    } else {
        assert_ne!(new_uuid, old_uuid);
    }

    let (ids, _) = legacy_rq_nearest(&dataset, &q40, 5, None).await;
    assert!(ids.contains(&40), "{ids:?}");
    assert!(ids.iter().all(|&id| id >= 10), "{ids:?}");
}

#[rstest]
#[case::fast_v7_rq8("v7.0.0/ivf_rq8_fast.lance", 16)]
#[case::matrix_v038_rq4("v0.38.0/ivf_rq4_matrix.lance", 8)]
#[tokio::test]
async fn test_legacy_ivf_rq_distributed_segment_merge(#[case] fixture: &str, #[case] dim: usize) {
    let test_dir = copy_test_data_to_tmp(fixture).unwrap();
    let mut dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let q0 = legacy_rq_vector_for_id(&dataset, 0).await;
    append_legacy_rq_rows(&mut dataset, 80, 20, dim).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let (ids, distances) = legacy_rq_nearest(&dataset, &q0, 100, None).await;
    let before: BTreeMap<_, _> = ids.into_iter().zip(distances).collect();
    assert_eq!(before.len(), 100);

    let plan = dataset
        .plan_index_segment_merge("vec_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let result = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap();
    assert_eq!(
        dataset.load_indices_by_name("vec_idx").await.unwrap().len(),
        1
    );
    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("vec_idx").await.unwrap()).unwrap();
    assert_eq!(stats["num_indexed_rows"].as_u64(), Some(100));

    // The merge copies the codes, so every row keeps its distance.
    let (ids, distances) = legacy_rq_nearest(&dataset, &q0, 100, None).await;
    assert_eq!(ids.len(), 100);
    for (id, distance) in ids.iter().zip(distances) {
        let expected = before[id];
        assert!(
            (distance - expected).abs() < 1e-3,
            "id {id}: {distance} != {expected}"
        );
    }
}
