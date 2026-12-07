// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{
    FixedSizeListArray, Float32Array, Int64Array, RecordBatch, RecordBatchIterator, StringArray,
    cast::AsArray,
    types::{Float32Type, Int64Type},
};
use arrow_schema::{DataType, Field, Schema};
use lance::Dataset;
use lance::dataset::scanner::ExprFilter;
use lance::dataset::{WriteMode, WriteParams};
use lance::index::DatasetIndexExt;
use lance::index::vector::VectorIndexParams;
use lance_index::IndexType;
use lance_index::scalar::{FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams};
use lance_linalg::distance::MetricType;
use lance_table::format::BasePath;

async fn build_retrieval_dataset(root: &std::path::Path) -> Dataset {
    let root_uri = format!("file://{}", root.join("root").display());
    let manuals_uri = format!("file://{}", root.join("base_manuals").display());
    let tickets_uri = format!("file://{}", root.join("base_tickets").display());
    let faqs_uri = format!("file://{}", root.join("base_faqs").display());

    let schema = Arc::new(Schema::new(vec![
        Field::new("document_id", DataType::Int64, false),
        Field::new("collection", DataType::Utf8, false),
        Field::new("quality", DataType::Float32, false),
        Field::new("text", DataType::Utf8, false),
        Field::new(
            "embedding",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            false,
        ),
    ]));

    let empty = RecordBatchIterator::new(Vec::<Result<RecordBatch, _>>::new(), schema.clone());
    let mut ds = Dataset::write(
        empty,
        &root_uri,
        Some(WriteParams {
            initial_bases: Some(vec![
                BasePath::new(1, manuals_uri, Some("manuals".into()), true),
                BasePath::new(2, tickets_uri, Some("tickets".into()), true),
                BasePath::new(3, faqs_uri, Some("faqs".into()), true),
            ]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let field_id = ds.schema().field("collection").unwrap().id;
    ds.enable_identity_clustering(
        field_id,
        BTreeMap::from([
            ("manuals".into(), 1),
            ("tickets".into(), 2),
            ("faqs".into(), 3),
        ]),
        false,
    )
    .await
    .unwrap();

    // Three collections with distinct vectors:
    // - manuals (ids 1, 2): close to [1, 0, 0, 0]
    // - tickets (ids 3, 4): close to [0, 1, 0, 0]
    // - faqs    (ids 5, 6): closest to [1, 0, 0, 0] (id 5 = exact [1,0,0,0]) to test postfilter vs prefilter!
    let vectors = Float32Array::from(vec![
        0.9, 0.1, 0.0, 0.0, // doc 1 (manuals, quality 0.9)
        0.8, 0.2, 0.0, 0.0, // doc 2 (manuals, quality 0.5)
        0.0, 1.0, 0.0, 0.0, // doc 3 (tickets, quality 0.95)
        0.1, 0.9, 0.0, 0.0, // doc 4 (tickets, quality 0.4)
        1.0, 0.0, 0.0, 0.0, // doc 5 (faqs, quality 0.99) — exact match to query [1,0,0,0]!
        0.95, 0.05, 0.0, 0.0, // doc 6 (faqs, quality 0.99)
    ]);
    let embedding = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        4,
        Arc::new(vectors),
        None,
    )
    .unwrap();

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6])),
            Arc::new(StringArray::from(vec![
                "manuals", "manuals", "tickets", "tickets", "faqs", "faqs",
            ])),
            Arc::new(Float32Array::from(vec![0.9, 0.5, 0.95, 0.4, 0.99, 0.99])),
            Arc::new(StringArray::from(vec![
                "invoice management processing policy",
                "invoice lookup processing procedures and guidelines",
                "invoice lookup ticket pending",
                "ticket resolution",
                "invoice invoice",
                "returns and cancellations",
            ])),
            Arc::new(embedding),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    ds.append(
        reader,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds
}

fn collect_doc_ids(batch: &RecordBatch) -> Vec<i64> {
    let mut ids: Vec<i64> = batch
        .column_by_name("document_id")
        .unwrap()
        .as_primitive::<Int64Type>()
        .values()
        .iter()
        .copied()
        .collect();
    ids.sort_unstable();
    ids
}

#[tokio::test]
async fn identity_clustering_prunes_scans_candidates_and_vector_prefilter_only() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ds = build_retrieval_dataset(tmp.path()).await;
    assert_eq!(ds.fragments().len(), 3);

    // Build a ZoneMap on `quality` to test combined pruning (Provider + ZoneMap).
    ds.create_index(
        &["quality"],
        IndexType::Scalar,
        Some("quality_zonemap".into()),
        &ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::ZoneMap),
        false,
    )
    .await
    .unwrap();

    // 1. Candidate fragment IDs combine identity clustering + ZoneMap, and short-circuit on unknown key.
    let candidates = ds
        .candidate_fragment_ids(ExprFilter::Sql(
            "collection IN ('manuals', 'tickets') AND quality >= 0.8".into(),
        ))
        .await
        .unwrap();
    assert_eq!(candidates.len(), 2);

    let empty_candidates = ds
        .candidate_fragment_ids(ExprFilter::Sql("collection = 'nonexistent'".into()))
        .await
        .unwrap();
    assert!(empty_candidates.is_empty());

    let neq_candidates = ds
        .candidate_fragment_ids(ExprFilter::Sql("collection != 'faqs'".into()))
        .await
        .unwrap();
    assert_eq!(neq_candidates.len(), 2);

    // 2. Ordinary filtered scans match identically with pruning on vs off.
    for filter in [
        "collection IN ('manuals', 'tickets') AND quality >= 0.8",
        "collection = 'manuals'",
        "collection != 'faqs' AND quality >= 0.8",
        "collection BETWEEN 'faqs' AND 'manuals'",
        "collection = 'missing'",
    ] {
        let mut pruned_scan = ds.scan();
        pruned_scan
            .project(&["document_id"])
            .unwrap()
            .filter(filter)
            .unwrap()
            .use_clustering_pruning(true);
        let pruned_batch = pruned_scan.try_into_batch().await.unwrap();

        let mut baseline_scan = ds.scan();
        baseline_scan
            .project(&["document_id"])
            .unwrap()
            .filter(filter)
            .unwrap()
            .use_clustering_pruning(false);
        let baseline_batch = baseline_scan.try_into_batch().await.unwrap();

        assert_eq!(
            collect_doc_ids(&pruned_batch),
            collect_doc_ids(&baseline_batch),
            "mismatch for filter: {filter}"
        );
    }

    // 3. Vector search with prefilter = true prunes `faqs` and returns [1, 3].
    let query = Float32Array::from(vec![1.0_f32, 0.0, 0.0, 0.0]);
    let mut prefilter_pruned = ds.scan();
    prefilter_pruned
        .project(&["document_id"])
        .unwrap()
        .nearest("embedding", &query, 2)
        .unwrap()
        .filter("collection IN ('manuals', 'tickets') AND quality >= 0.8")
        .unwrap()
        .prefilter(true)
        .use_clustering_pruning(true);
    let prefilter_pruned_ids = collect_doc_ids(&prefilter_pruned.try_into_batch().await.unwrap());

    let mut prefilter_baseline = ds.scan();
    prefilter_baseline
        .project(&["document_id"])
        .unwrap()
        .nearest("embedding", &query, 2)
        .unwrap()
        .filter("collection IN ('manuals', 'tickets') AND quality >= 0.8")
        .unwrap()
        .prefilter(true)
        .use_clustering_pruning(false);
    let prefilter_baseline_ids =
        collect_doc_ids(&prefilter_baseline.try_into_batch().await.unwrap());

    assert_eq!(prefilter_pruned_ids, vec![1, 3]);
    assert_eq!(prefilter_pruned_ids, prefilter_baseline_ids);

    // Verify explain_plan shows fewer fragments in the prefilter pruned plan.
    let explained_pruned = prefilter_pruned.explain_plan(true).await.unwrap();
    let explained_baseline = prefilter_baseline.explain_plan(true).await.unwrap();
    assert_ne!(explained_pruned, explained_baseline);

    // 4. Vector search with prefilter = false (postfilter): top-2 nearest to [1,0,0,0]
    // are docs 5 & 6 (both in `faqs`), so postfiltering for `collection = 'manuals'`
    // MUST yield 0 rows (NOT prematurely prune `faqs` before top-2 ranking!).
    let mut postfilter_pruned = ds.scan();
    postfilter_pruned
        .project(&["document_id"])
        .unwrap()
        .nearest("embedding", &query, 2)
        .unwrap()
        .filter("collection = 'manuals'")
        .unwrap()
        .prefilter(false)
        .use_clustering_pruning(true);
    let postfilter_ids = collect_doc_ids(&postfilter_pruned.try_into_batch().await.unwrap());
    assert!(
        postfilter_ids.is_empty(),
        "postfilter must rank before filtering, got {postfilter_ids:?}"
    );
}

#[tokio::test]
async fn identity_clustering_preserves_selected_vector_segment_scope() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ds = build_retrieval_dataset(tmp.path()).await;
    let segment = ds
        .create_index(
            &["embedding"],
            IndexType::IvfFlat,
            None,
            &VectorIndexParams::ivf_flat(1, MetricType::L2),
            false,
        )
        .await
        .unwrap();

    let schema = Arc::new(Schema::from(ds.schema()));
    let embedding = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        [Some([Some(1.0), Some(0.0), Some(0.0), Some(0.0)])],
        4,
    );
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![7])),
            Arc::new(StringArray::from(vec!["manuals"])),
            Arc::new(Float32Array::from(vec![0.9])),
            Arc::new(StringArray::from(vec!["new manual"])),
            Arc::new(embedding),
        ],
    )
    .unwrap();
    ds.append(RecordBatchIterator::new([Ok(batch)], schema), None)
        .await
        .unwrap();

    let query = Float32Array::from(vec![1.0, 0.0, 0.0, 0.0]);
    let mut scan = ds.scan();
    scan.project(&["document_id"])
        .unwrap()
        .nearest("embedding", &query, 1)
        .unwrap()
        .filter("collection = 'manuals'")
        .unwrap()
        .prefilter(true)
        .with_row_id();
    scan.with_index_segments(vec![segment.uuid]).unwrap();

    let baseline = scan
        .use_clustering_pruning(false)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(collect_doc_ids(&baseline), vec![1]);
    let pruned = scan
        .use_clustering_pruning(true)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(pruned, baseline);

    // An explicit fragment scope still adds the closer unindexed row through flat KNN.
    scan.with_fragments(ds.fragments().as_ref().clone());
    let mixed = scan.try_into_batch().await.unwrap();
    assert_eq!(collect_doc_ids(&mixed), vec![7]);
}

#[tokio::test]
async fn identity_clustering_prunes_fts_prefilter_without_changing_scores() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ds = build_retrieval_dataset(tmp.path()).await;
    ds.create_index(
        &["text"],
        IndexType::Inverted,
        None,
        &InvertedIndexParams::default(),
        false,
    )
    .await
    .unwrap();

    let query = FullTextSearchQuery::new("invoice".into())
        .with_column("text".into())
        .unwrap();
    let mut prefilter = ds.scan();
    prefilter
        .full_text_search(query.clone())
        .unwrap()
        .filter("collection = 'manuals'")
        .unwrap()
        .project(&["document_id", "_score"])
        .unwrap()
        .prefilter(true);
    let mut baseline = prefilter.clone();
    baseline.use_clustering_pruning(false);
    let plan = prefilter.explain_plan(true).await.unwrap();
    let baseline_plan = baseline.explain_plan(true).await.unwrap();
    assert!(plan.contains("num_fragments=1"), "{plan}");
    assert!(baseline_plan.contains("num_fragments=3"), "{baseline_plan}");
    let result = prefilter.try_into_batch().await.unwrap();
    assert_eq!(collect_doc_ids(&result), vec![1, 2]);
    assert_eq!(result, baseline.try_into_batch().await.unwrap());

    let mut postfilter = ds.scan();
    postfilter
        .full_text_search(query.limit(Some(1)))
        .unwrap()
        .filter("collection = 'manuals'")
        .unwrap()
        .project(&["document_id", "_score"])
        .unwrap()
        .prefilter(false);
    let mut baseline = postfilter.clone();
    baseline.use_clustering_pruning(false);
    let result = postfilter.try_into_batch().await.unwrap();
    assert_eq!(result, baseline.try_into_batch().await.unwrap());
    assert_eq!(result.num_rows(), 0, "top-ranked document is from faqs");
}
