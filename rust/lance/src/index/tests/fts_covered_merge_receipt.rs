// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::transaction::DataOverlayGroup;
use crate::dataset::write::CommitBuilder;
use crate::index::create::CreateIndexBuilder;
use crate::index::optimize::{OptimizeIndexMerge, commit_optimize_indices};
use crate::index::provenance::{STAGED_COVERAGE_FILE, with_local_optimize_coverage};
use arrow_array::UInt64Array;
use lance_core::{ROW_ADDR, utils::address::RowAddress};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::inverted::METADATA_FILE;

async fn write_covered_dataset(
    uri: &str,
    batches: Vec<RecordBatch>,
    enable_stable_row_ids: bool,
) -> Dataset {
    let schema = batches[0].schema();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn append_batch(dataset: &mut Dataset, batch: RecordBatch) {
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);
    dataset
        .append(
            reader,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
}

async fn fts_search_ids(dataset: &Dataset, term: &str) -> Vec<i32> {
    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new(term.to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

async fn fts_search_id_labels(dataset: &Dataset, term: &str) -> Vec<(i32, String)> {
    let result = dataset
        .scan()
        .project(&["id", "label"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new(term.to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = result["id"].as_primitive::<Int32Type>();
    let labels = result["label"].as_string::<i32>();
    let mut rows: Vec<(i32, String)> = (0..result.num_rows())
        .map(|i| (ids.value(i), labels.value(i).to_owned()))
        .collect();
    rows.sort_unstable();
    rows
}

async fn receipt_exists(dataset: &Dataset, segment: &IndexMetadata) -> bool {
    let receipt = dataset
        .indice_files_dir(segment)
        .unwrap()
        .join(segment.uuid.to_string())
        .join(STAGED_COVERAGE_FILE);
    dataset
        .storage_for_index(segment)
        .await
        .unwrap()
        .exists(&receipt)
        .await
        .unwrap()
}

async fn overlay_text_row(
    dataset: &Dataset,
    fragment_id: u64,
    row_offset: u32,
    text: &str,
) -> Dataset {
    let text_field = dataset.schema().field("text").unwrap().id;
    let fragment = dataset.get_fragment(fragment_id as usize).unwrap();
    let mut writer = fragment
        .write_overlay(&dataset.schema().project_by_ids(&[text_field], true))
        .await
        .unwrap();
    let overlay = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new(ROW_ADDR, DataType::UInt64, true),
            Field::new("text", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(UInt64Array::from(vec![u64::from(
                RowAddress::new_from_parts(fragment_id as u32, row_offset),
            )])),
            Arc::new(StringArray::from(vec![text])),
        ],
    )
    .unwrap();
    writer.write_batch(&overlay).await.unwrap();
    let group: DataOverlayGroup = writer.finish().await.unwrap().unwrap();
    CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new_from_version(
            dataset.version_id(),
            Operation::DataOverlay {
                groups: vec![group],
            },
        ))
        .await
        .unwrap()
}

#[tokio::test]
async fn test_optimize_index_merge_multi_segment_covered_fts_rescan_emits_receipt_and_respects_local_scope()
 {
    let dir = TempStrDir::default();
    let batch0 = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        (
            "text",
            Utf8,
            ["alpha one", "beta two", "gamma three", "alpha four"]
        ),
        ("label", Utf8, ["l0", "l1", "l2", "l3"])
    )
    .unwrap();
    let mut dataset = write_covered_dataset(dir.as_str(), vec![batch0], true).await;
    let params = InvertedIndexParams::default().with_covering_columns(vec!["label".into()]);
    CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("text_cov_idx".into())
        .await
        .unwrap();

    let batch1 = arrow_array::record_batch!(
        ("id", Int32, [4, 5]),
        ("text", Utf8, ["omega five", "delta six"]),
        ("label", Utf8, ["l4", "l5"])
    )
    .unwrap();
    append_batch(&mut dataset, batch1).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let old_segments = load_all_indices_by_name(&dataset, "text_cov_idx")
        .await
        .unwrap();
    assert_eq!(old_segments.len(), 2);

    // Deleting a row on an SRID table invalidates the covered-FTS population
    // digest, forcing merge_existing_index_segments_inner into
    // fts_covering::rebuild_segment.
    dataset.delete("id = 1").await.unwrap();
    let old_refs: Vec<_> = old_segments.iter().collect();
    let stale = crate::index::fts_covering::segments_to_rescan(&dataset, &old_refs)
        .await
        .unwrap();
    assert!(
        !stale.is_empty(),
        "deletion must mark at least one covered-FTS segment stale"
    );

    // Construct OptimizeIndexMerge directly with the two committed stale
    // segments so execution enters merge_existing_index_segments_with_built
    // rather than passing through a lone OptimizeIndexTask output.
    let merge = OptimizeIndexMerge {
        plan_id: Uuid::new_v4(),
        read_version: dataset.version_id(),
        group: 0,
        old_segments: old_segments.clone(),
        replaces: Vec::new(),
    };
    let old_uuids: HashSet<Uuid> = old_segments.iter().map(|s| s.uuid).collect();

    let merged = merge.execute(&dataset, &[]).await.unwrap().unwrap();
    assert!(
        !old_uuids.contains(&merged.segment.uuid),
        "covered-FTS rescan merge must produce a fresh segment UUID"
    );
    assert_eq!(
        merged.segment.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 1]))
    );
    assert!(
        receipt_exists(&dataset, &merged.segment).await,
        "distributed multi-segment covered-FTS rescan merge must emit _staged_coverage_v1.json"
    );
    assert!(
        merged
            .segment
            .files
            .as_ref()
            .unwrap()
            .iter()
            .all(|file| file.path != STAGED_COVERAGE_FILE),
        "receipt must not appear in segment.files"
    );

    // Running the same merge inside with_local_optimize_coverage must skip
    // persisting _staged_coverage_v1.json on disk.
    let local_merged = with_local_optimize_coverage(merge.execute(&dataset, &[]))
        .await
        .unwrap()
        .unwrap();
    assert!(!old_uuids.contains(&local_merged.segment.uuid));
    assert_ne!(local_merged.segment.uuid, merged.segment.uuid);
    assert!(
        !receipt_exists(&dataset, &local_merged.segment).await,
        "in_local_optimize_scope() must not persist _staged_coverage_v1.json"
    );

    // Prewarm the uncommitted distributed merge output before commit and verify
    // zero post-commit FTS reads on the shared cache.
    let new_uuid = merged.segment.uuid;
    let new_prefix = format!("_indices/{new_uuid}/");
    dataset.table_state.storage.io_stats_incremental();
    let staged_index = crate::index::scalar::open_scalar_index(
        &dataset,
        "text",
        &merged.segment,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    staged_index.prewarm().await.unwrap();
    let prewarm_reads = dataset.table_state.storage.io_stats_incremental();
    assert!(
        prewarm_reads
            .requests
            .iter()
            .any(|req| req.path.as_ref().contains(&new_prefix)),
        "prewarm should read rebuilt covered-FTS segment {new_uuid}"
    );

    commit_optimize_indices(&mut dataset, vec![merged], &OptimizeOptions::default())
        .await
        .unwrap();

    dataset.table_state.storage.io_stats_incremental();
    assert_eq!(fts_search_ids(&dataset, "omega").await, vec![4]);
    assert_eq!(fts_search_ids(&dataset, "beta").await, Vec::<i32>::new());
    assert_eq!(fts_search_ids(&dataset, "alpha").await, vec![0, 3]);
    let post_reads = dataset.table_state.storage.io_stats_incremental();
    assert!(
        post_reads
            .requests
            .iter()
            .all(|req| !req.path.as_ref().contains(&new_prefix)),
        "expected zero post-commit FTS reads for prewarmed covered-FTS segment {new_uuid}, got: {:?}",
        post_reads.requests
    );
    assert_eq!(
        fts_search_id_labels(&dataset, "alpha").await,
        vec![(0, "l0".into()), (3, "l3".into())]
    );
    assert_eq!(
        fts_search_id_labels(&dataset, "omega").await,
        vec![(4, "l4".into())]
    );

    // Control: public Dataset::optimize_indices() inside local optimize scope
    // keeps zero disk receipt overhead after another deletion.
    dataset.delete("id = 2").await.unwrap();
    let before_uuids: HashSet<Uuid> = load_all_indices_by_name(&dataset, "text_cov_idx")
        .await
        .unwrap()
        .into_iter()
        .map(|s| s.uuid)
        .collect();
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let local_segments: Vec<_> = load_all_indices_by_name(&dataset, "text_cov_idx")
        .await
        .unwrap()
        .into_iter()
        .filter(|s| !before_uuids.contains(&s.uuid))
        .collect();
    assert_eq!(local_segments.len(), 1);
    assert!(
        !receipt_exists(&dataset, &local_segments[0]).await,
        "public optimize_indices() must keep zero disk receipt overhead"
    );
}

#[tokio::test]
async fn test_merge_existing_index_segments_covered_fts_rescan_with_missing_source_receipt_and_tamper()
 {
    let dir = TempStrDir::default();
    let batch0 = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        (
            "text",
            Utf8,
            ["alpha one", "beta two", "gamma three", "alpha four"]
        ),
        ("label", Utf8, ["l0", "l1", "l2", "l3"])
    )
    .unwrap();
    let mut dataset = write_covered_dataset(dir.as_str(), vec![batch0], true).await;
    let batch1 = arrow_array::record_batch!(
        ("id", Int32, [4, 5]),
        ("text", Utf8, ["omega five", "delta six"]),
        ("label", Utf8, ["l4", "l5"])
    )
    .unwrap();
    append_batch(&mut dataset, batch1).await;

    let params = InvertedIndexParams::default().with_covering_columns(vec!["label".into()]);
    let seg0 = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("text_cov_idx".into())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let seg1 = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("text_cov_idx".into())
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();

    // Remove the receipt on unregistered staged seg0 so is_registered and
    // sources_have_build_proof are both false. Because rebuild_segment scans
    // live rows at dataset.manifest.version, the merged output still earns a
    // verified build receipt.
    let seg0_receipt = dataset
        .indice_files_dir(&seg0)
        .unwrap()
        .join(seg0.uuid.to_string())
        .join(STAGED_COVERAGE_FILE);
    dataset
        .storage_for_index(&seg0)
        .await
        .unwrap()
        .delete(&seg0_receipt)
        .await
        .unwrap();
    assert!(!receipt_exists(&dataset, &seg0).await);

    dataset.delete("id = 1").await.unwrap();
    assert!(
        crate::index::fts_covering::needs_rescan(&dataset, &seg0)
            .await
            .unwrap()
    );

    let merged = dataset
        .merge_existing_index_segments(vec![seg0.clone(), seg1.clone()])
        .await
        .unwrap();
    assert_ne!(merged.uuid, seg0.uuid);
    assert_ne!(merged.uuid, seg1.uuid);
    assert!(
        receipt_exists(&dataset, &merged).await,
        "row-rebuilt covered-FTS merge must emit _staged_coverage_v1.json even when an unregistered source lacked a receipt"
    );
    assert!(
        merged
            .files
            .as_ref()
            .unwrap()
            .iter()
            .all(|file| file.path != STAGED_COVERAGE_FILE)
    );

    // Tampering with METADATA_FILE on a receipted merged covered-FTS segment
    // must be rejected on commit.
    let tampered = dataset
        .merge_existing_index_segments(vec![seg0, seg1])
        .await
        .unwrap();
    assert!(receipt_exists(&dataset, &tampered).await);
    let store = dataset.storage_for_index(&tampered).await.unwrap();
    let meta_path = dataset
        .indice_files_dir(&tampered)
        .unwrap()
        .join(tampered.uuid.to_string())
        .join(METADATA_FILE);
    store.put(&meta_path, b"tampered").await.unwrap();
    let tamper_err = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![tampered],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(tamper_err, Error::InvalidInput { .. })
            && tamper_err
                .to_string()
                .contains("changed since the recorded build"),
        "expected InvalidInput file-change error, got: {tamper_err}"
    );

    // Widening fragment_bitmap to claim a later unindexed fragment must fail
    // closed instead of being restored.
    let batch2 = arrow_array::record_batch!(
        ("id", Int32, [6, 7]),
        ("text", Utf8, ["sigma seven", "tau eight"]),
        ("label", Utf8, ["l6", "l7"])
    )
    .unwrap();
    append_batch(&mut dataset, batch2).await;
    let mut widened = merged.clone();
    widened.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1, 2]));
    let widen_err = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![widened],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(widen_err, Error::InvalidInput { .. })
            && widen_err.to_string().contains("unverified coverage"),
        "widening merged covered-FTS fragment_bitmap must be rejected, got: {widen_err}"
    );

    // Committing the untouched merged segment succeeds cleanly.
    let committed = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![merged],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap();
    assert_eq!(
        fts_search_id_labels(&committed, "alpha").await,
        vec![(0, "l0".into()), (3, "l3".into())]
    );
    assert_eq!(fts_search_ids(&committed, "beta").await, Vec::<i32>::new());
}

#[tokio::test]
async fn test_merge_existing_index_segments_covered_fts_overlay_rescan_emits_receipt() {
    let dir = TempStrDir::default();
    let batch0 = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        (
            "text",
            Utf8,
            ["alpha one", "beta two", "gamma three", "alpha four"]
        ),
        ("label", Utf8, ["l0", "l1", "l2", "l3"])
    )
    .unwrap();
    let mut dataset = write_covered_dataset(dir.as_str(), vec![batch0], false).await;
    let params = InvertedIndexParams::default().with_covering_columns(vec!["label".into()]);
    CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("text_cov_idx".into())
        .await
        .unwrap();

    let batch1 = arrow_array::record_batch!(
        ("id", Int32, [4, 5]),
        ("text", Utf8, ["omega five", "delta six"]),
        ("label", Utf8, ["l4", "l5"])
    )
    .unwrap();
    append_batch(&mut dataset, batch1).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let old_segments = load_all_indices_by_name(&dataset, "text_cov_idx")
        .await
        .unwrap();
    assert_eq!(old_segments.len(), 2);

    // Overlay fragment 0 row 0 so RefreshScope is non-empty and forces
    // merge_existing_index_segments_inner into fts_covering::rebuild_segment.
    let dataset = overlay_text_row(&dataset, 0, 0, "overlaid one").await;
    let merged = dataset
        .merge_existing_index_segments(old_segments.clone())
        .await
        .unwrap();
    assert!(old_segments.iter().all(|s| s.uuid != merged.uuid));
    assert!(
        receipt_exists(&dataset, &merged).await,
        "overlay-triggered covered-FTS rescan merge must emit _staged_coverage_v1.json"
    );

    let new_uuid = merged.uuid;
    let new_prefix = format!("_indices/{new_uuid}/");
    dataset.table_state.storage.io_stats_incremental();
    let staged_index =
        crate::index::scalar::open_scalar_index(&dataset, "text", &merged, &NoOpMetricsCollector)
            .await
            .unwrap();
    staged_index.prewarm().await.unwrap();
    let prewarm_reads = dataset.table_state.storage.io_stats_incremental();
    assert!(
        prewarm_reads
            .requests
            .iter()
            .any(|req| req.path.as_ref().contains(&new_prefix)),
        "prewarm should read rebuilt covered-FTS segment {new_uuid}"
    );

    let committed = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![merged],
                removed_indices: old_segments,
            },
            None,
        ))
        .await
        .unwrap();

    committed.table_state.storage.io_stats_incremental();
    assert_eq!(fts_search_ids(&committed, "overlaid").await, vec![0]);
    assert_eq!(fts_search_ids(&committed, "alpha").await, vec![3]);
    let post_reads = committed.table_state.storage.io_stats_incremental();
    assert!(
        post_reads
            .requests
            .iter()
            .all(|req| !req.path.as_ref().contains(&new_prefix)),
        "expected zero post-commit FTS reads after prewarm for {new_uuid}, got: {:?}",
        post_reads.requests
    );
    assert_eq!(
        fts_search_id_labels(&committed, "overlaid").await,
        vec![(0, "l0".into())]
    );
}

#[tokio::test]
async fn test_merge_existing_index_segments_covered_fts_rejects_colliding_nested_covering_field_id()
{
    let dir = TempStrDir::default();
    let nested_label_field = Arc::new(Field::new("label", DataType::Utf8, false));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("label", DataType::Utf8, false),
        Field::new(
            "metadata",
            DataType::Struct(vec![nested_label_field.clone()].into()),
            false,
        ),
    ]));
    let make_batch = |ids: Vec<i32>, texts: Vec<&str>, top: Vec<&str>, nested: Vec<&str>| {
        let metadata = arrow_array::StructArray::from(vec![(
            nested_label_field.clone(),
            Arc::new(StringArray::from(nested)) as Arc<dyn arrow_array::Array>,
        )]);
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(texts)),
                Arc::new(StringArray::from(top)),
                Arc::new(metadata),
            ],
        )
        .unwrap()
    };

    let batch0 = make_batch(
        vec![0, 1],
        vec!["alpha one", "beta two"],
        vec!["top0", "top1"],
        vec!["nested0", "nested1"],
    );
    let batch1 = make_batch(
        vec![2, 3],
        vec!["gamma three", "delta four"],
        vec!["top2", "top3"],
        vec!["nested2", "nested3"],
    );
    let mut dataset = write_covered_dataset(dir.as_str(), vec![batch0], true).await;
    append_batch(&mut dataset, batch1).await;

    let text_id = dataset.schema().field("text").unwrap().id;
    let top_label_id = dataset.schema().field("label").unwrap().id;
    let nested_label_id = dataset
        .schema()
        .field("metadata")
        .unwrap()
        .child("label")
        .unwrap()
        .id;
    assert_ne!(top_label_id, nested_label_id);

    let params = InvertedIndexParams::default().with_covering_columns(vec!["label".into()]);
    let mut seg0 = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("text_cov_idx".into())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let mut seg1 = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("text_cov_idx".into())
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();

    // Mutate both staged segments to declare the nested `metadata.label` field
    // ID (whose leaf name collides with top-level `label`) and force rescan.
    for seg in [&mut seg0, &mut seg1] {
        seg.fields = vec![text_id, nested_label_id];
        seg.covering_fields = vec![nested_label_id];
        seg.metadata.remove("lance.fts.covering_population");
    }
    assert!(
        crate::index::fts_covering::needs_rescan(&dataset, &seg0)
            .await
            .unwrap()
    );

    let err = dataset
        .merge_existing_index_segments(vec![seg0, seg1])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. })
            && err.to_string().contains("no top-level covering field"),
        "expected top-level covering field rejection, got: {err}"
    );
}

#[tokio::test]
async fn test_merge_existing_index_segments_covered_fts_rescan_clears_local_fragment_aliases() {
    let dir = TempStrDir::default();
    let batch0 = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        (
            "text",
            Utf8,
            ["alpha one", "beta two", "gamma three", "alpha four"]
        ),
        ("label", Utf8, ["l0", "l1", "l2", "l3"])
    )
    .unwrap();
    let mut dataset = write_covered_dataset(dir.as_str(), vec![batch0], true).await;
    let params = InvertedIndexParams::default().with_covering_columns(vec!["label".into()]);
    CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("text_cov_idx".into())
        .await
        .unwrap();

    let batch1 = arrow_array::record_batch!(
        ("id", Int32, [4, 5]),
        ("text", Utf8, ["omega five", "delta six"]),
        ("label", Utf8, ["l4", "l5"])
    )
    .unwrap();
    append_batch(&mut dataset, batch1).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let old_segments = load_all_indices_by_name(&dataset, "text_cov_idx")
        .await
        .unwrap();
    assert_eq!(old_segments.len(), 2);

    dataset.delete("id = 1").await.unwrap();
    let mut aliased_inputs = old_segments.clone();
    aliased_inputs[0].local_fragment_aliases.insert(0, 0);
    assert!(!aliased_inputs[0].local_fragment_aliases.is_empty());

    let merged = dataset
        .merge_existing_index_segments(aliased_inputs)
        .await
        .unwrap();
    assert!(
        merged.local_fragment_aliases.is_empty(),
        "rebuilt covered-FTS segment must clear inherited local_fragment_aliases"
    );
    assert_eq!(
        merged.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 1]))
    );
    assert!(
        receipt_exists(&dataset, &merged).await,
        "rebuilt covered-FTS segment with cleared aliases must emit _staged_coverage_v1.json"
    );

    let committed = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![merged],
                removed_indices: old_segments,
            },
            None,
        ))
        .await
        .unwrap();
    assert_eq!(
        fts_search_id_labels(&committed, "alpha").await,
        vec![(0, "l0".into()), (3, "l3".into())]
    );
    assert_eq!(fts_search_ids(&committed, "beta").await, Vec::<i32>::new());
}
