// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::datatypes::FieldId;

use super::support::*;
use super::*;
use crate::index::optimize::{commit_optimize_indices, plan_optimize_indices};

#[rstest]
#[case::explicit(false, None)]
#[case::explicit_overlay(true, None)]
#[case::optimize_overlay(true, Some(OptimizeOptions::merge(2)))]
#[case::distributed_overlay(true, Some(OptimizeOptions::merge(2).max_rows_per_task(Some(2))))]
#[tokio::test]
async fn test_merge_list_element_segments(
    #[case] overlay: bool,
    #[case] options: Option<OptimizeOptions>,
) {
    let distributed = options
        .as_ref()
        .is_some_and(|o| o.max_rows_per_task.is_some());
    let item = DataType::Struct(
        vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
        ]
        .into(),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("items", DataType::new_list(item, true), true),
    ]));
    let rows = br#"{"id":0,"items":[{"a":1,"b":2},null]}
                   {"id":3,"items":[{"a":0,"b":2}]}
                   {"id":2,"items":[]}
                   {"id":1,"items":null}
                   {"id":4,"items":[{"a":1,"b":2},{"a":1,"b":2}]}
                   {"id":5,"items":[null]}
                   {"id":6,"items":[{"a":1,"b":null}]}
                   {"id":7,"items":[{"a":1,"b":3}]}"#;
    let reader = arrow::json::ReaderBuilder::new(schema)
        .build(&rows[..])
        .unwrap();
    let mut dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: if distributed { 2 } else { 4 },
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = |keys| {
        ScalarIndexParams::new("listelement".into()).with_params(&serde_json::json!({"keys": keys}))
    };
    let keys = params(["a", "b"]);
    let mut segments = Vec::new();
    for fragment in dataset.get_fragments().into_iter().take(2) {
        segments.push(
            dataset
                .create_index_builder(&["items"], IndexType::Scalar, &keys)
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    assert_eq!(segments.len(), 2);
    let reversed = dataset
        .create_index_builder(&["items"], IndexType::Scalar, &params(["b", "a"]))
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    if options.is_some() {
        dataset
            .commit_existing_index_segments("items_idx", "items", segments.clone())
            .await
            .unwrap();
    }
    if overlay {
        // Swap the lists for ids 0 and 3 after staging the index.
        let items = dataset.schema().project(&["items"]).unwrap();
        let replacements = dataset
            .take(&[1, 0], items.clone())
            .await
            .unwrap()
            .try_with_column(
                Field::new(lance_core::ROW_ADDR, DataType::UInt64, false),
                Arc::new(arrow_array::UInt64Array::from(vec![0, 1])),
            )
            .unwrap();
        let mut writer = dataset
            .get_fragment(0)
            .unwrap()
            .write_overlay(&items)
            .await
            .unwrap();
        writer.write_batch(&replacements).await.unwrap();
        let group = writer.finish().await.unwrap().unwrap();
        let version = dataset.version_id();
        dataset = Dataset::commit(
            crate::dataset::WriteDestination::Dataset(Arc::new(dataset)),
            crate::dataset::transaction::Operation::DataOverlay {
                groups: vec![group],
            },
            Some(version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap();
    }
    let version = dataset.version_id();
    let merged = if let Some(options) = &options {
        if distributed {
            let plan = plan_optimize_indices(&dataset, options).await.unwrap();
            assert_eq!(plan.tasks.len(), 2);
            assert_eq!(plan.merges.len(), 1);
            assert_eq!(plan.merges[0].old_segments.len(), 2);
            let mut built = Vec::with_capacity(plan.tasks.len());
            for task in &plan.tasks {
                built.push(task.execute(&dataset).await.unwrap().unwrap());
            }
            let result = plan.merges[0]
                .execute(&dataset, &built)
                .await
                .unwrap()
                .unwrap();
            commit_optimize_indices(&mut dataset, vec![result], options)
                .await
                .unwrap();
        } else {
            dataset.optimize_indices(options).await.unwrap();
        }
        let mut merged = dataset.load_indices_by_name("items_idx").await.unwrap();
        assert_eq!(merged.len(), 1);
        merged.remove(0)
    } else {
        dataset
            .merge_existing_index_segments(segments.clone())
            .await
            .unwrap()
    };
    assert_eq!(merged.dataset_version, version);
    assert_eq!(merged.fields, segments[0].fields);
    assert_eq!(merged.index_details, segments[0].index_details);
    assert_eq!(
        merged.fragment_bitmap.as_ref(),
        Some(dataset.fragment_bitmap().as_ref())
    );
    let err = dataset
        .merge_existing_index_segments(vec![segments.remove(0), reversed])
        .await
        .unwrap_err();
    assert!(err.to_string().contains("must share their keys"), "{err}");

    if options.is_none() {
        dataset
            .commit_existing_index_segments("items_idx", "items", vec![merged])
            .await
            .unwrap();
    }
    for single_build in [false, true] {
        if single_build {
            dataset
                .create_index(
                    &["items"],
                    IndexType::Scalar,
                    Some("items_idx".into()),
                    &keys,
                    true,
                )
                .await
                .unwrap();
        }
        for (filter, expected) in [
            (
                "any_element(items, 'a = 1 AND b = 2')",
                if overlay { vec![3, 4] } else { vec![0, 4] },
            ),
            (
                "NOT any_element(items, 'a = 1 AND b = 2')",
                if overlay {
                    vec![0, 2, 7]
                } else {
                    vec![2, 3, 7]
                },
            ),
        ] {
            for indexed in [false, true] {
                let mut scan = dataset.scan();
                scan.project(&["id"])
                    .unwrap()
                    .filter(filter)
                    .unwrap()
                    .use_scalar_index(indexed);
                if indexed {
                    let plan = scan.explain_plan(true).await.unwrap();
                    assert!(plan.contains("ListElement("), "{plan}");
                }
                let batch = scan.try_into_batch().await.unwrap();
                let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
                ids.sort_unstable();
                assert_eq!(ids, expected);
            }
        }
    }
}

/// Premise guard, not a regression test: confirms that a broken merged
/// shape (the carried field appended once per merged segment) is actually
/// rejected by `validate_covering_fields` under either covering layout, and
/// that the fixed shape (both fields carried through once) is accepted.
/// The other broken shape, `fields` truncated to the keyed field while
/// `covering_fields` is inherited unchanged, validates as a keys-only
/// declaration that only the independent contract can store, so committing
/// it would fence older readers out of the table.
/// These shapes are hand-built here, so this exercises no `merge_segments`
/// code and would keep passing even if every impl regressed to the broken
/// shape. The real regression coverage is
/// `test_merge_existing_index_segments_preserves_covering_bitmap`,
/// `_btree`, `_vector`, and `_rtree` below, which merge real segments
/// through the actual `merge_segments` implementations.
#[test]
fn test_merged_covered_metadata_is_committable() {
    let source = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "covered".to_string(),
        fields: vec![FieldId::from(7), FieldId::from(11)],
        covering_fields: vec![FieldId::from(11)],
        dataset_version: 1,
        fragment_bitmap: Some(RoaringBitmap::from_iter([0u32])),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };

    let merged = IndexMetadata {
        uuid: Uuid::new_v4(),
        fields: vec![FieldId::from(7), FieldId::from(11), FieldId::from(11)],
        covering_fields: vec![FieldId::from(11), FieldId::from(11)],
        ..source.clone()
    };
    assert!(
        merged.validate_covering_fields().is_err(),
        "this is the broken shape; if it validates, the premise has changed"
    );

    let field_id = *source.fields.first().unwrap();
    let truncated = IndexMetadata {
        uuid: Uuid::new_v4(),
        fields: vec![field_id],
        ..source.clone()
    };
    assert_eq!(truncated.keyed_fields(), source.keyed_fields());
    assert!(
        truncated.requires_independent_contract(),
        "a truncated merge needs the independent layout; if not, the premise has changed"
    );

    // What the fix must produce instead.
    let fixed = IndexMetadata {
        uuid: Uuid::new_v4(),
        ..source
    };
    fixed
        .validate_covering_fields()
        .expect("merged covered metadata must be committable");
    assert_eq!(fixed.fields, vec![FieldId::from(7), FieldId::from(11)]);
    assert_eq!(fixed.covering_fields, vec![FieldId::from(11)]);
}

/// Two shapes of the same bug, one per `merge_segments` family:
///
///   - **struct update** (bitmap, inverted, zonemap, label_list,
///     bloomfilter, fmindex): `fields` was truncated to `vec![field_id]`
///     while `..segments[0].clone()` re-supplied `covering_fields`,
///     producing an *uncommittable* merged segment.
///   - **explicit** (btree, ngram): `fields: vec![field_id],
///     covering_fields: vec![]` was built outright, *silently dropping* the
///     declaration instead.
#[rstest]
#[case::struct_update(BuiltinIndexType::Bitmap, IndexType::Bitmap)]
#[case::explicit(BuiltinIndexType::BTree, IndexType::BTree)]
#[tokio::test]
async fn test_merge_existing_index_segments_preserves_covering_scalar(
    #[case] builtin: BuiltinIndexType,
    #[case] index_type: IndexType,
) {
    let test_dir = TempStrDir::default();
    let mut dataset = write_two_int_column_dataset(&test_dir, 20).await;
    let id_field_id = dataset.schema().field("id").unwrap().id;
    let carried_field_id = dataset.schema().field("carried").unwrap().id;
    let fragment_ids = all_fragment_ids(&dataset);

    let params = ScalarIndexParams::for_builtin(builtin);
    assert_merge_preserves_covering(
        &mut dataset,
        "id",
        index_type,
        &params,
        fragment_ids,
        id_field_id,
        carried_field_id,
    )
    .await;
}

/// Segments that disagree on which columns they carry cannot be folded
/// into one coherent output declaration: there is no single
/// `covering_fields` that would describe the merged segment truthfully.
#[tokio::test]
async fn test_merge_existing_index_segments_rejects_mismatched_covering_fields() {
    let test_dir = TempStrDir::default();
    let mut dataset = write_two_int_column_dataset(&test_dir, 20).await;
    let id_field_id = dataset.schema().field("id").unwrap().id;
    let carried_field_id = dataset.schema().field("carried").unwrap().id;

    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
    let mut mismatched_segments = Vec::new();
    for (i, fragment) in dataset.get_fragments().into_iter().enumerate() {
        let segment = dataset
            .create_index_builder(&["id"], IndexType::Bitmap, &params)
            .name("mismatched_bitmap".to_string())
            .fragments(vec![fragment.id() as u32])
            .execute_uncommitted()
            .await
            .unwrap();
        // First segment declares `carried` covered; the second declares
        // nothing covered -- a genuine disagreement, not just a
        // reordering.
        if i == 0 {
            mismatched_segments.push(make_covered(segment, id_field_id, carried_field_id));
        } else {
            mismatched_segments.push(segment);
        }
    }

    let err = dataset
        .merge_existing_index_segments(mismatched_segments)
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("requires segments with identical fields"),
        "unexpected error: {err}"
    );
}

/// Vector shape: `crate::index::vector::ivf::merge_segments` already
/// preserves both `fields` and `covering_fields` via struct update, but
/// `merge_existing_index_segments`'s own tail used to unconditionally
/// overwrite `fields` to `vec![field_id]` afterwards, reproducing the
/// struct-update bug for every index type it dispatches to.
#[tokio::test]
async fn test_merge_existing_index_segments_preserves_covering_vector() {
    const DIMENSION: i32 = 4;
    let test_dir = TempStrDir::default();
    let mut dataset = write_fragmented_vector_dataset(&test_dir, DIMENSION).await;
    let vector_field_id = dataset.schema().field("vector").unwrap().id;
    let id_field_id = dataset.schema().field("id").unwrap().id;

    let batch = dataset
        .scan()
        .project(&["vector"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let vectors = batch
        .column_by_name("vector")
        .expect("vector column should exist")
        .as_fixed_size_list();
    let values = vectors.values().as_primitive::<Float32Type>();
    let centroids = train_kmeans::<Float32Type>(
        values,
        KMeansParams::new(None, 10, 1, DistanceType::L2),
        DIMENSION as usize,
        2,
        2,
    )
    .unwrap()
    .centroids
    .as_primitive::<Float32Type>()
    .clone();
    let centroids =
        Arc::new(FixedSizeListArray::try_new_from_values(centroids, DIMENSION).unwrap());
    let params = VectorIndexParams::with_ivf_flat_params(
        DistanceType::L2,
        IvfBuildParams::try_with_centroids(2, centroids).unwrap(),
    );

    let fragment_ids = all_fragment_ids(&dataset).into_iter().take(2).collect();

    assert_merge_preserves_covering(
        &mut dataset,
        "vector",
        IndexType::Vector,
        &params,
        fragment_ids,
        vector_field_id,
        id_field_id,
    )
    .await;
}

/// Struct-update shape, sweep-found in `rtree.rs`: same bug as the
/// bitmap/inverted/zonemap/label_list/bloomfilter/fmindex family, not
/// called out in the original brief but reachable from the same
/// `all_rtree` dispatch branch this function tests.
#[cfg(feature = "geo")]
#[tokio::test]
async fn test_merge_existing_index_segments_preserves_covering_rtree() {
    const ROWS_PER_FRAGMENT: i32 = 20;
    const FRAGMENTS: i32 = 2;

    let (schema, batches) = crate::utils::test::geo::batches(ROWS_PER_FRAGMENT, FRAGMENTS);
    let test_dir = TempStrDir::default();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(
        reader,
        &test_dir,
        Some(WriteParams {
            max_rows_per_file: ROWS_PER_FRAGMENT as usize,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let id_field_id = dataset.schema().field("id").unwrap().id;
    let geometry_field_id = dataset.schema().field("geometry").unwrap().id;
    let fragment_ids = all_fragment_ids(&dataset);

    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::RTree);
    assert_merge_preserves_covering(
        &mut dataset,
        "geometry",
        IndexType::RTree,
        &params,
        fragment_ids,
        geometry_field_id,
        id_field_id,
    )
    .await;
}

/// RTree segments staged before a deferred compaction: merged coverage moves
/// to the compacted fragment only if the segments cover the whole group.
#[cfg(feature = "geo")]
#[rstest]
#[case::whole_group(true)]
#[case::part_of_the_group(false)]
#[tokio::test]
async fn test_rtree_merge_coverage_across_a_deferred_compaction(#[case] whole_group: bool) {
    const ROWS_PER_FRAGMENT: i32 = 10;
    const FRAGMENTS: i32 = 3;

    let test_dir = TempStrDir::default();
    let (mut dataset, params) = crate::utils::test::geo::dataset_with_committed_rtree_index(
        test_dir.as_str(),
        ROWS_PER_FRAGMENT,
        FRAGMENTS,
    )
    .await;
    let mut covered = all_fragment_ids(&dataset);
    if !whole_group {
        covered.pop();
    }
    let staged =
        crate::utils::test::geo::stage_rtree_segments(&mut dataset, &params, covered).await;
    compact_into_one_fragment(&mut dataset, ROWS_PER_FRAGMENT, FRAGMENTS).await;
    let surviving = all_fragment_ids(&dataset);

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    let coverage = merged
        .fragment_bitmap
        .as_ref()
        .expect("a merged segment records what it covers");

    if !whole_group {
        assert!(
            coverage.is_empty(),
            "a straddling merge claimed {coverage:?}; the rewritten fragment holds \
             unindexed rows, which would then be dropped from results instead of scanned"
        );
        return;
    }
    assert_eq!(
        coverage.iter().collect::<Vec<_>>(),
        surviving,
        "coverage must name the fragment the rewrite produced"
    );
    // The claim is only correct if the index holds every row of the fragment.
    assert_eq!(
        merged_rtree_item_count(&dataset, &merged).await,
        (ROWS_PER_FRAGMENT * FRAGMENTS) as u64,
        "the merged index must hold every row of the fragment it claims"
    );
}

/// The coordinator plans disjoint tasks, workers execute them against the
/// pinned snapshot, and committing publishes every merged segment at once.
/// A second round consumes the packed outputs of the first, so merges must
/// compose (the layout restoration is what makes that possible).
#[tokio::test]
async fn test_plan_and_commit_index_segment_merge() {
    const DIMENSION: i32 = 4;
    let test_dir = TempStrDir::default();
    let mut dataset = write_fragmented_vector_dataset(&test_dir, DIMENSION).await;

    let batch = dataset
        .scan()
        .project(&["vector"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let vectors = batch
        .column_by_name("vector")
        .expect("vector column should exist")
        .as_fixed_size_list();
    let values = vectors.values().as_primitive::<Float32Type>();
    let centroids = train_kmeans::<Float32Type>(
        values,
        KMeansParams::new(None, 10, 1, DistanceType::L2),
        DIMENSION as usize,
        2,
        2,
    )
    .unwrap()
    .centroids
    .as_primitive::<Float32Type>()
    .clone();
    let centroids =
        Arc::new(FixedSizeListArray::try_new_from_values(centroids, DIMENSION).unwrap());
    let params = VectorIndexParams::with_ivf_flat_params(
        DistanceType::L2,
        IvfBuildParams::try_with_centroids(2, centroids).unwrap(),
    );

    let fragments = all_fragment_ids(&dataset);
    assert_eq!(fragments.len(), 5);
    let mut segments = Vec::with_capacity(fragments.len());
    for fragment_id in fragments {
        segments.push(
            dataset
                .create_index_builder(&["vector"], IndexType::Vector, &params)
                .fragments(vec![fragment_id])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("vector_idx", "vector", segments)
        .await
        .unwrap();

    assert!(
        dataset
            .plan_index_segment_merge("vector_idx", 1, None)
            .await
            .is_err()
    );

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    // 5 segments at 2 per task would leave a singleton, so the tail folds
    // into the previous task as [2, 3] rather than producing an unusable task.
    assert_eq!(plan.tasks.len(), 2);
    assert_eq!(
        plan.tasks
            .iter()
            .map(|task| task.sources.len())
            .collect::<Vec<_>>(),
        vec![2, 3]
    );
    assert_eq!(plan.read_version, dataset.version_id());
    let mut results = Vec::with_capacity(plan.tasks.len());
    for task in &plan.tasks {
        results.push(
            dataset
                .execute_index_merge_task(&plan, task.task_id)
                .await
                .unwrap(),
        );
    }
    // A genuine segment built over the same rows and model but different
    // vector payloads must not be publishable as this task's output. The
    // payload digest is what rejects it.
    let foreign_dir = TempStrDir::default();
    let mut foreign =
        write_fragmented_vector_dataset_with_offset(foreign_dir.as_str(), DIMENSION, 10_000.0)
            .await;
    let mut foreign_segments = Vec::new();
    for source in &plan.tasks[0].sources {
        for fragment_id in &source.fragment_ids {
            foreign_segments.push(
                foreign
                    .create_index_builder(&["vector"], IndexType::Vector, &params)
                    .fragments(vec![*fragment_id])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
    }
    let foreign_merged = foreign
        .merge_existing_index_segments(foreign_segments)
        .await
        .unwrap();
    let primary_store = dataset.storage(None).await.unwrap();
    let dest_dir = dataset
        .indices_dir()
        .join(results[0].output.uuid.to_string());
    let foreign_segment_dir = foreign.indices_dir().join(foreign_merged.uuid.to_string());
    for file in foreign_merged.files.as_ref().unwrap() {
        primary_store
            .copy(
                &foreign_segment_dir.clone().join(file.path.as_str()),
                &dest_dir.clone().join(file.path.as_str()),
            )
            .await
            .unwrap();
    }
    let err = dataset
        .commit_index_merge_results(&plan, results.clone())
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string().contains("does not hold the payload"),
        "{err}"
    );

    // Restore a genuine output so the rest of the flow can publish.
    results[0] = dataset
        .execute_index_merge_task(&plan, plan.tasks[0].task_id)
        .await
        .unwrap();

    let worker_outputs = results
        .iter()
        .map(|result| result.output.uuid)
        .collect::<Vec<_>>();
    dataset
        .commit_index_merge_results(&plan, results)
        .await
        .unwrap();

    // Publication mints its own identity: the committed segments are copies
    // whose UUIDs no worker ever saw, so worker-controlled paths cannot be
    // swapped between admission and publication.
    let after_first_round = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(after_first_round.len(), 2);
    for segment in &after_first_round {
        assert!(
            !worker_outputs.contains(&segment.uuid),
            "published segment {} must not reuse a worker-chosen output id",
            segment.uuid
        );
    }

    // A second round folds the two packed outputs into one root segment.
    let second_round = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(second_round.tasks.len(), 1);
    let result = dataset
        .execute_index_merge_task(&second_round, 0)
        .await
        .unwrap();
    dataset
        .commit_index_merge_results(&second_round, vec![result])
        .await
        .unwrap();

    let remaining = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(
        remaining.len(),
        1,
        "the index should reduce to a single segment"
    );
    assert!(
        dataset
            .plan_index_segment_merge("vector_idx", 2, None)
            .await
            .unwrap()
            .tasks
            .is_empty()
    );
}
