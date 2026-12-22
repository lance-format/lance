// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::CommitBuilder;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::transaction::{Operation, Transaction};
use lance_table::transaction::action::{Action, AddIndexSegment, CompositeOperation, UserStep};

async fn write_scalar_fixture(uri: &str, stable_row_ids: bool) -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("category", DataType::Utf8, true),
    ]));
    // Two fragments of 5 rows each (10 rows total, including a NULL).
    let ids: Vec<i32> = (0..10).collect();
    let categories: Vec<Option<&str>> = (0..10)
        .map(|i| match i {
            9 => None,
            i if i % 3 == 0 => Some("alpha_item"),
            i if i % 3 == 1 => Some("beta_item"),
            _ => Some("gamma_item"),
        })
        .collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(StringArray::from(categories)),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: 5,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn assert_filtered_scan_uses_scalar_index(
    dataset: &Dataset,
    filter: &str,
    expected_ids: &[i32],
) {
    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap().filter(filter).unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ScalarIndexQuery"),
        "expected ScalarIndexQuery in plan for '{filter}', got:\n{plan}"
    );
    let batch = scan.try_into_batch().await.unwrap();
    let mut actual_ids: Vec<i32> = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    actual_ids.sort_unstable();
    assert_eq!(actual_ids, expected_ids);
}

#[tokio::test]
async fn test_build_uncommitted_segments_from_immutable_dataset_and_publish() {
    let dir = TempStrDir::default();
    // Immutable binding proves compile-time read-only segment construction.
    let dataset = write_scalar_fixture(dir.as_str(), false).await;
    let initial_version = dataset.version_id();

    let btree_params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let bitmap_params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);

    let btree_segment = dataset
        .index_segment_builder(&["id"], IndexType::BTree, &btree_params)
        .execute()
        .await
        .unwrap();

    assert!(!btree_segment.files().is_empty());
    assert!(btree_segment.created_at().is_some());

    // No dataset mutation or manifest commit occurred during segment builds.
    assert_eq!(dataset.version_id(), initial_version);
    assert!(dataset.load_indices().await.unwrap().is_empty());

    // 1. Publish btree_segment via commit_existing_index_segments.
    let mut publisher = dataset.clone();
    publisher
        .commit_existing_index_segments("id_btree_idx", "id", vec![btree_segment.clone()])
        .await
        .unwrap();

    // 2. Build bitmap_segment on an immutable `&Dataset` borrow at the new version
    //    and publish via IndexSegment::to_add_index_segment_unchecked + CompositeOperation.
    let bitmap_segment = publisher
        .index_segment_builder(&["category"], IndexType::Bitmap, &bitmap_params)
        .execute()
        .await
        .unwrap();
    assert!(!bitmap_segment.files().is_empty());
    assert!(bitmap_segment.created_at().is_some());

    let add_action = Action::AddIndexSegment(
        bitmap_segment
            .to_add_index_segment_unchecked("cat_bitmap_idx")
            .unwrap(),
    );
    let tx = Transaction::new(
        publisher.version_id(),
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "publish_bitmap_segment",
            vec![add_action],
        )])),
        None,
    );
    let published = CommitBuilder::new(Arc::new(publisher))
        .with_experimental_composite_operations(true)
        .execute(tx)
        .await
        .unwrap();

    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(reopened.version_id(), published.version_id());
    let indices = reopened.load_indices().await.unwrap();
    assert_eq!(indices.len(), 2);
    assert!(
        indices
            .iter()
            .any(|idx| idx.name == "id_btree_idx" && idx.uuid == btree_segment.uuid())
    );
    assert!(
        indices
            .iter()
            .any(|idx| idx.name == "cat_bitmap_idx" && idx.uuid == bitmap_segment.uuid())
    );

    assert_filtered_scan_uses_scalar_index(&reopened, "id = 4", &[4]).await;
    assert_filtered_scan_uses_scalar_index(&reopened, "category = 'alpha_item'", &[0, 3, 6]).await;
    assert_filtered_scan_uses_scalar_index(&reopened, "category IS NULL", &[9]).await;
}

#[tokio::test]
async fn test_index_segment_builder_skips_manifest_collision_and_frag_reuse_for_scalar() {
    let dir = TempStrDir::default();
    let mut dataset = write_scalar_fixture(dir.as_str(), false).await;

    // Create an existing index on `id` and compact with deferred remap to materialize
    // a fragment reuse index.
    let btree_params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".into()),
            &btree_params,
            false,
        )
        .await
        .unwrap();
    dataset.delete("id = 0").await.unwrap();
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

    let indices = load_all_indices(&dataset).await.unwrap();
    let fri_uuid: &'static str = Box::leak(
        indices
            .iter()
            .find(|idx| idx.name == lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
            .expect("compaction should create frag_reuse_index")
            .uuid
            .to_string()
            .into_boxed_str(),
    );

    // Fail if the scalar segment builder tries to read the fragment reuse index directory.
    let faults = Arc::new(FailingProxyStore::new());
    faults.fail_when(
        "get",
        fri_uuid,
        "scalar build must not open frag_reuse_index",
    );
    faults.fail_when(
        "get_opts",
        fri_uuid,
        "scalar build must not open frag_reuse_index",
    );
    faults.fail_when(
        "get_range",
        fri_uuid,
        "scalar build must not open frag_reuse_index",
    );
    let fallible = dataset
        .clone()
        .with_object_store_wrappers([faults as Arc<dyn lance_io::storage::BackendWrapper>]);

    // Building an uncommitted scalar segment on `id` succeeds without checking logical
    // name collisions against `id_idx` and without opening `frag_reuse_index`.
    let segment = fallible
        .index_segment_builder(&["id"], IndexType::BTree, &btree_params)
        .execute()
        .await
        .unwrap();
    assert_eq!(
        segment.fragment_bitmap(),
        fallible.table_state.fragment_bitmap.as_ref()
    );
}

#[tokio::test]
async fn test_index_segment_builder_concurrent_append_then_publish_and_roundtrip() {
    let dir = TempStrDir::default();
    let dataset = write_scalar_fixture(dir.as_str(), false).await;
    let btree_params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);

    // Build uncommitted segment on immutable dataset at v1.
    let segment = dataset
        .index_segment_builder(&["id"], IndexType::BTree, &btree_params)
        .execute()
        .await
        .unwrap();
    let initial_bitmap = segment.fragment_bitmap().clone();

    // Concurrent append lands v2 before the segment is published.
    let mut writer = Dataset::open(dir.as_str()).await.unwrap();
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("category", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(Int32Array::from(vec![100, 101])),
            Arc::new(StringArray::from(vec![Some("delta_1"), Some("delta_2")])),
        ],
    )
    .unwrap();
    let schema = batch.schema();
    writer
        .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
        .await
        .unwrap();

    // Publish the v1 segment onto v2 via commit_existing_index_segments.
    writer
        .commit_existing_index_segments("id_btree_idx", "id", vec![segment.clone()])
        .await
        .unwrap();

    let committed = writer.load_indices_by_name("id_btree_idx").await.unwrap();
    assert_eq!(committed.len(), 1);
    assert_eq!(committed[0].uuid, segment.uuid());
    assert_eq!(committed[0].fragment_bitmap.as_ref(), Some(&initial_bitmap));

    // Verify AddIndexSegment::from_metadata_unchecked preserves fields and covering_fields cleanly.
    let action = AddIndexSegment::from_metadata_unchecked(&committed[0]).unwrap();
    assert_eq!(action.parts().uuid, committed[0].uuid);
    assert_eq!(action.parts().name, "id_btree_idx");
    assert_eq!(action.parts().files, committed[0].files.clone().unwrap());

    assert_filtered_scan_uses_scalar_index(&writer, "id = 101", &[101]).await;
}
