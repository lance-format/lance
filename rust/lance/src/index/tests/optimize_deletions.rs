// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type};
use arrow_array::{Int32Array, ListArray, RecordBatch, RecordBatchIterator, record_batch};
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::inverted::SCORE_COL;
use lance_index::scalar::{
    BuiltinIndexType, FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams,
};
use rstest::rstest;

use crate::Dataset;
use crate::dataset::{UpdateBuilder, WriteParams};
use crate::index::append::select_segments_to_merge;
use crate::index::{DatasetIndexExt, DatasetIndexInternalExt};

const INDEX: &str = "test_idx";

fn scalar_batch(ids: Range<i32>) -> RecordBatch {
    let key = |id| (id % 4 != 0).then_some(id);
    let labels = ListArray::from_iter_primitive::<Int32Type, _, _>(
        ids.clone().map(|id| key(id).map(|value| [Some(value)])),
    );
    RecordBatch::try_from_iter_with_nullable([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(ids.clone())) as _,
            false,
        ),
        (
            "value",
            Arc::new(Int32Array::from_iter(ids.map(key))) as _,
            true,
        ),
        ("labels", Arc::new(labels) as _, true),
    ])
    .unwrap()
}

fn reader(batch: RecordBatch) -> impl arrow_array::RecordBatchReader {
    let schema = batch.schema();
    RecordBatchIterator::new([Ok(batch)], schema)
}

async fn write_srid(batch: RecordBatch) -> Dataset {
    Dataset::write(
        reader(batch),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn ids(dataset: &Dataset, predicate: &str, use_index: bool) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.use_scalar_index(use_index)
        .filter(predicate)
        .unwrap()
        .project(&["id"])
        .unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

#[rstest]
#[case::btree(
    IndexType::BTree,
    BuiltinIndexType::BTree,
    "value",
    "value = 1",
    "NOT (value = 3)",
    false
)]
#[case::bitmap(
    IndexType::Bitmap,
    BuiltinIndexType::Bitmap,
    "value",
    "value = 1",
    "NOT (value = 3)",
    false
)]
#[case::label_list(
    IndexType::LabelList,
    BuiltinIndexType::LabelList,
    "labels",
    "array_has_any(labels, [1])",
    "NOT array_has_any(labels, [3])",
    false
)]
#[case::bounded_btree(
    IndexType::BTree,
    BuiltinIndexType::BTree,
    "value",
    "value = 1",
    "NOT (value = 3)",
    true
)]
#[tokio::test]
async fn optimize_preserves_address_segment_after_deletes(
    #[case] index_type: IndexType,
    #[case] builtin: BuiltinIndexType,
    #[case] column: &str,
    #[case] deleted_key: &str,
    #[case] negation: &str,
    #[case] bounded: bool,
) {
    let mut dataset = write_srid(scalar_batch(0..16)).await;
    dataset
        .create_index(
            &[column],
            index_type,
            Some(INDEX.into()),
            &ScalarIndexParams::for_builtin(builtin),
            false,
        )
        .await
        .unwrap();
    let base = dataset.load_indices_by_name(INDEX).await.unwrap().remove(0);
    assert!(base.results_are_row_addrs());
    dataset
        .append(reader(scalar_batch(16..20)), None)
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(dataset.load_indices_by_name(INDEX).await.unwrap().len(), 2);
    // Delete both a non-null and a null key while keeping the base fragment live.
    dataset.delete("id IN (1, 4)").await.unwrap();

    if index_type == IndexType::LabelList {
        let segments = dataset.load_indices_by_name(INDEX).await.unwrap();
        let mut legacy_base = base.clone();
        legacy_base.index_version = 1;
        let tail = segments
            .iter()
            .find(|segment| segment.uuid != base.uuid)
            .unwrap();
        // Legacy LabelList v1 remains eligible for deletion-driven cleanup.
        let selected =
            select_segments_to_merge(&dataset, &[&legacy_base, tail], &OptimizeOptions::default())
                .await
                .unwrap();
        assert_eq!(selected.len(), 2);
    }

    if !bounded {
        let version = dataset.version_id();
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(dataset.version_id(), version);
    }

    let options = if bounded {
        // The selected base fills its own bin. It has a deletion file but
        // needs no standalone rewrite, even with new fragments to index.
        OptimizeOptions::merge(2).max_rows_per_segment(Some(14))
    } else {
        OptimizeOptions::default()
    };

    for (value, start) in [(101, 20), (102, 24)] {
        dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id = 2")
            .unwrap()
            .set("value", &value.to_string())
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        dataset
            .append(reader(scalar_batch(start..start + 4)), None)
            .await
            .unwrap();
        dataset.optimize_indices(&options).await.unwrap();

        let segments = dataset.load_indices_by_name(INDEX).await.unwrap();
        assert!(segments.iter().any(|segment| segment.uuid == base.uuid));
        if !bounded {
            assert_eq!(segments.len(), 2);
        }
        assert!(dataset.unindexed_fragments(INDEX).await.unwrap().is_empty());
        assert!(ids(&dataset, deleted_key, true).await.is_empty());
        assert_eq!(
            ids(&dataset, &format!("value = {value}"), true).await,
            vec![2]
        );
        for predicate in [negation, &format!("{column} IS NULL")] {
            assert_eq!(
                ids(&dataset, predicate, true).await,
                ids(&dataset, predicate, false).await,
                "{predicate}",
            );
        }
        if column == "labels" {
            assert_eq!(
                ids(&dataset, "array_has_any(labels, [2])", true).await,
                vec![2]
            );
        } else {
            assert!(ids(&dataset, "value = 2", true).await.is_empty());
        }
    }

    // An explicit merge can still reclaim the retained segment.
    let num_segments = dataset.load_indices_by_name(INDEX).await.unwrap().len();
    dataset
        .optimize_indices(&OptimizeOptions::merge(num_segments))
        .await
        .unwrap();
    let segments = dataset.load_indices_by_name(INDEX).await.unwrap();
    assert_eq!(segments.len(), 1);
    assert_ne!(segments[0].uuid, base.uuid);
}

async fn scored_ids(dataset: &Dataset) -> Vec<(i32, f32)> {
    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap();
    scan.full_text_search(FullTextSearchQuery::new("needle".into()))
        .unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<Int32Type>().values();
    let scores = batch[SCORE_COL].as_primitive::<Float32Type>().values();
    ids.iter().copied().zip(scores.iter().copied()).collect()
}

#[tokio::test]
async fn optimize_rewrites_address_fts_segment_to_refresh_bm25_after_delete() {
    let params = InvertedIndexParams::default();
    let mut dataset = write_srid(
        record_batch!(
            ("id", Int32, [0, 1, 2]),
            (
                "body",
                Utf8,
                ["needle needle long deleted document", "needle", "other"]
            )
        )
        .unwrap(),
    )
    .await;
    dataset
        .create_index(
            &["body"],
            IndexType::Inverted,
            Some(INDEX.into()),
            &params,
            false,
        )
        .await
        .unwrap();
    let base = dataset.load_indices_by_name(INDEX).await.unwrap().remove(0);
    assert!(base.results_are_row_addrs());
    dataset
        .append(
            reader(
                record_batch!(
                    ("id", Int32, [3, 4]),
                    ("body", Utf8, ["needle needle second", "unrelated"])
                )
                .unwrap(),
            ),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(dataset.load_indices_by_name(INDEX).await.unwrap().len(), 2);
    dataset.delete("id = 0").await.unwrap();
    dataset
        .append(
            reader(record_batch!(("id", Int32, [5]), ("body", Utf8, ["later"])).unwrap()),
            None,
        )
        .await
        .unwrap();

    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let actual = scored_ids(&dataset).await;
    let segments = dataset.load_indices_by_name(INDEX).await.unwrap();
    assert_eq!(segments.len(), 1);
    assert_ne!(segments[0].uuid, base.uuid);
    dataset
        .create_index(
            &["body"],
            IndexType::Inverted,
            Some(INDEX.into()),
            &params,
            true,
        )
        .await
        .unwrap();
    let expected = scored_ids(&dataset).await;
    let mut matching_ids: Vec<_> = actual.iter().map(|(id, _)| *id).collect();
    matching_ids.sort_unstable();
    assert_eq!(matching_ids, [1, 3]);
    assert_eq!(actual.len(), expected.len());
    for ((actual_id, actual_score), (expected_id, expected_score)) in actual.iter().zip(&expected) {
        assert_eq!(actual_id, expected_id);
        assert!(
            (actual_score - expected_score).abs() <= 1e-6,
            "{actual:?} vs {expected:?}"
        );
    }
}
