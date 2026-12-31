// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Distributed vector index segment merge contracts and admission boundary.

use super::*;
use crate::index::frag_reuse::{OpenPurpose, SegmentRemappingPlan};
use crate::index::merge::{resolve_merge_sources, resolve_vector_source_dirs};
use lance_core::storage::Path;

mod row_address;

async fn write_vector_segment_metadata(
    dataset: &mut Dataset,
    index_name: &str,
    field_id: i32,
    uuid: Uuid,
    fragment_bitmap: impl IntoIterator<Item = u32>,
    _payload: &[u8],
) -> IndexMetadata {
    use crate::index::vector::VectorIndexParams;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_linalg::distance::MetricType;

    // Current commits read the segment to check family and metric, so a
    // fake byte string is no longer accepted. Build a genuine IVF_FLAT
    // shard over the claimed fragments and keep its real files, then
    // override only the metadata fields these planning tests exercise.
    let coverage: roaring::RoaringBitmap = fragment_bitmap.into_iter().collect();
    let live = dataset.fragment_bitmap();
    let mut build_fragments = coverage
        .iter()
        .filter(|fragment_id| live.contains(*fragment_id))
        .collect::<Vec<_>>();
    if build_fragments.is_empty() {
        // Empty or dormant coverage: the plan never executes this shard, so
        // any live fragment gives it readable files.
        build_fragments.push(0);
    }
    let dimension = match dataset.schema().field("vector").unwrap().data_type() {
        DataType::FixedSizeList(_, dimension) => dimension,
        other => panic!("unexpected vector type {other:?}"),
    };
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0f32; dimension as usize]),
            dimension,
        )
        .unwrap(),
    );
    let params = VectorIndexParams::with_ivf_flat_params(
        MetricType::L2,
        IvfBuildParams::try_with_centroids(1, centroids).unwrap(),
    );
    // A unique builder name avoids the duplicate-index-name guard; the
    // metadata is renamed to the logical index below. The builder's UUID
    // is kept because its on-disk files live under it.
    let mut segment = dataset
        .create_index_builder(&["vector"], IndexType::Vector, &params)
        .name(format!("{index_name}__stub_{uuid}"))
        .fragments(build_fragments)
        .execute_uncommitted()
        .await
        .unwrap();
    segment.name = index_name.to_string();
    segment.fields = vec![field_id];
    segment.fragment_bitmap = Some(coverage);
    segment
}

/// Segment ids of each planned task, in plan order.
fn planned_uuids(plan: &IndexMergePlan) -> Vec<Vec<Uuid>> {
    plan.tasks
        .iter()
        .map(|task| task.sources.iter().map(|source| source.uuid).collect())
        .collect()
}

fn segment_from_metadata(metadata: &IndexMetadata) -> IndexSegment {
    metadata
        .clone()
        .into_index_segment()
        .expect("test segment metadata should convert to an index segment")
}

#[tokio::test]
async fn test_plan_index_segment_merge_groups_segments() {
    use lance_datagen::{BatchCount, RowCount, array};

    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();

    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<arrow_array::types::Float32Type>(8.into()),
        )
        .into_reader_rows(RowCount::from(50), BatchCount::from(5));

    let mut dataset = Dataset::write(
        reader,
        test_uri,
        Some(WriteParams {
            max_rows_per_file: 10,
            max_rows_per_group: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let field_id = dataset.schema().field("vector").unwrap().id;
    let mut segments = Vec::new();
    for fragment_id in 0..5_u32 {
        segments.push(
            write_vector_segment_metadata(
                &mut dataset,
                "vector_idx",
                field_id,
                Uuid::new_v4(),
                [fragment_id],
                format!("seg{}", fragment_id).as_bytes(),
            )
            .await,
        );
    }
    // Two commits so the last two segments are unambiguously the newest.
    dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            segments[..3]
                .iter()
                .map(segment_from_metadata)
                .collect::<Vec<_>>(),
        )
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            segments[3..]
                .iter()
                .map(segment_from_metadata)
                .collect::<Vec<_>>(),
        )
        .await
        .unwrap();

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(
        planned_uuids(&plan)
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>(),
        vec![2, 3],
        "a leftover group of one segment should fold into the previous task"
    );
    assert_eq!(plan.read_version, dataset.manifest.version);
    assert_eq!(
        plan.source_frontier.iter().copied().collect::<HashSet<_>>(),
        segments
            .iter()
            .map(|segment| segment.uuid)
            .collect::<HashSet<_>>(),
        "the frontier should name every segment of the logical index"
    );
    assert_eq!(
        planned_uuids(&plan)
            .into_iter()
            .flatten()
            .collect::<HashSet<_>>(),
        segments
            .iter()
            .map(|segment| segment.uuid)
            .collect::<HashSet<_>>(),
        "a full plan should cover every segment exactly once"
    );
    assert_eq!(
        plan.expected_coverage,
        (0..5_u32).collect::<Vec<_>>(),
        "the plan should pin the coverage it was built against"
    );

    let newest_two = dataset
        .plan_index_segment_merge("vector_idx", 2, Some(2))
        .await
        .unwrap();
    assert_eq!(newest_two.tasks.len(), 1);
    assert_eq!(
        planned_uuids(&newest_two)[0]
            .iter()
            .copied()
            .collect::<HashSet<_>>(),
        segments[3..]
            .iter()
            .map(|segment| segment.uuid)
            .collect::<HashSet<_>>(),
        "max_segments_to_merge should take the newest segments"
    );

    assert!(
        dataset
            .plan_index_segment_merge("vector_idx", 2, Some(1))
            .await
            .unwrap()
            .tasks
            .is_empty(),
        "fewer than two qualifying segments should produce an empty plan"
    );
    assert!(
        dataset
            .plan_index_segment_merge("vector_idx", 2, Some(0))
            .await
            .unwrap()
            .tasks
            .is_empty(),
        "a zero bound should plan nothing, mirroring OptimizeOptions::append"
    );

    let wider_plan = dataset
        .plan_index_segment_merge("vector_idx", 3, None)
        .await
        .unwrap();
    assert_eq!(
        planned_uuids(&wider_plan)
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>(),
        vec![3, 2],
        "a trailing group of two should not fold"
    );

    let err = dataset
        .plan_index_segment_merge("vector_idx", 1, None)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "segments_per_task below 2 should be invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains("segments_per_task >= 2"),
        "unexpected error: {err}"
    );

    let err = dataset
        .plan_index_segment_merge("missing_idx", 2, None)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::IndexNotFound { .. }),
        "unknown index name should be not found, got {err:?}"
    );
    assert!(
        err.to_string().contains("missing_idx"),
        "unexpected error: {err}"
    );
}

/// The distributed contract admits results through vector specific checks,
/// so planning must reject any other index family instead of producing
/// tasks whose outputs those checks never see.
#[tokio::test]
async fn test_plan_index_segment_merge_rejects_non_vector_index() {
    use lance_datagen::{BatchCount, RowCount, array};
    use lance_index::scalar::ScalarIndexParams;

    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();
    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .into_reader_rows(RowCount::from(50), BatchCount::from(2));
    let mut dataset = Dataset::write(reader, test_uri, None).await.unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let error = dataset
        .plan_index_segment_merge("id_idx", 2, None)
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("supports vector indexes"),
        "unexpected error: {error}"
    );
}

/// A leftover singleton must not collapse the plan's parallelism. For k>=3 the
/// planner borrows one segment back from the previous task, keeping both tasks
/// within the bound. Only k=2 has nothing to borrow and must emit a task of three.
#[tokio::test]
async fn test_plan_index_segment_merge_preserves_parallelism_on_leftover() {
    use lance_datagen::{BatchCount, RowCount, array};

    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();

    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<arrow_array::types::Float32Type>(8.into()),
        )
        .into_reader_rows(RowCount::from(50), BatchCount::from(5));

    let mut dataset = Dataset::write(
        reader,
        test_uri,
        Some(WriteParams {
            max_rows_per_file: 10,
            max_rows_per_group: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let field_id = dataset.schema().field("vector").unwrap().id;
    let mut segments = Vec::new();
    for fragment_id in 0..5_u32 {
        segments.push(
            write_vector_segment_metadata(
                &mut dataset,
                "vector_idx",
                field_id,
                Uuid::new_v4(),
                [fragment_id],
                format!("seg{}", fragment_id).as_bytes(),
            )
            .await,
        );
    }
    dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            segments
                .iter()
                .map(segment_from_metadata)
                .collect::<Vec<_>>(),
        )
        .await
        .unwrap();

    // N=5, k=4 chunks to [4, 1]. Borrowing one back yields [3, 2]: two mergeable
    // tasks, neither above the bound. Folding would have produced a single [5].
    let plan_k4 = dataset
        .plan_index_segment_merge("vector_idx", 4, None)
        .await
        .unwrap();
    assert_eq!(
        planned_uuids(&plan_k4)
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>(),
        vec![3, 2],
        "a leftover singleton must borrow from the previous task, not collapse it"
    );

    // N=5, k=3 chunks to [3, 2] with no leftover, so nothing is redistributed.
    let plan_k3 = dataset
        .plan_index_segment_merge("vector_idx", 3, None)
        .await
        .unwrap();
    assert_eq!(
        planned_uuids(&plan_k3)
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>(),
        vec![3, 2]
    );

    // k=2 is the one case with nothing to borrow: [2, 2, 1] must fold to [2, 3].
    let plan_k2 = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(
        planned_uuids(&plan_k2)
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>(),
        vec![2, 3],
        "k=2 leaves no room to borrow, so a three-input task is expected"
    );

    // Whatever the shape, every segment must appear exactly once.
    for plan in [&plan_k4, &plan_k3, &plan_k2] {
        let uuids = planned_uuids(plan)
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        assert_eq!(
            uuids.iter().copied().collect::<HashSet<_>>(),
            segments
                .iter()
                .map(|segment| segment.uuid)
                .collect::<HashSet<_>>(),
        );
        assert_eq!(uuids.len(), segments.len());
    }
}

/// A legacy manifest can hold a segment without fragment coverage, and
/// planning must reject it up front, or workers would finish a round the
/// commit must then refuse.
#[tokio::test]
async fn test_plan_index_segment_merge_rejects_legacy_manifest_without_coverage() {
    use crate::dataset::write_manifest_file;
    use lance_table::format::ManifestBuildConfig;

    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();
    let mut dataset = write_merge_test_dataset(test_uri, 2, false).await;
    let field_id = dataset.schema().field("vector").unwrap().id;
    let old = write_vector_segment_metadata(
        &mut dataset,
        "vector_idx",
        field_id,
        Uuid::new_v4(),
        [0_u32],
        b"old",
    )
    .await;
    let new = write_vector_segment_metadata(
        &mut dataset,
        "vector_idx",
        field_id,
        Uuid::new_v4(),
        [1_u32],
        b"new",
    )
    .await;
    dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![segment_from_metadata(&old), segment_from_metadata(&new)],
        )
        .await
        .unwrap();

    // Strip the oldest segment's coverage and publish the manifest
    // directly at the next version with no transaction file, as a very
    // old Lance writer left it. Commits cannot produce this state because
    // `migrate_indices` recalculates any missing bitmap.
    let mut indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
    indices
        .iter_mut()
        .find(|segment| segment.uuid == old.uuid)
        .unwrap()
        .fragment_bitmap = None;
    let mut manifest = (*dataset.manifest).clone();
    manifest.version += 1;
    write_manifest_file(
        dataset.storage(None).await.unwrap().as_ref(),
        dataset.commit_handler().as_ref(),
        &dataset.table_state.base,
        &mut manifest,
        Some(indices),
        &ManifestBuildConfig::default(),
        dataset.manifest_location().naming_scheme,
        None,
        false,
    )
    .await
    .unwrap();
    dataset.checkout_latest().await.unwrap();
    let ordered = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(
        ordered.last().unwrap().uuid,
        new.uuid,
        "the intact segment must be the newest, or Some(1) would select the stripped one and this test pins nothing"
    );

    // The bound selects only the intact newest segment, yet planning must
    // still fail: the guard runs over the whole set before the bound. If
    // the guard were missing or ran after the bound, this call would
    // return an empty plan instead of an error.
    let err = dataset
        .plan_index_segment_merge("vector_idx", 2, Some(1))
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("has no fragment coverage"),
        "unexpected error: {err}"
    );
}

/// The planner skips segments with no effective coverage. The companion
/// rejection of a `None` bitmap cannot be built through a commit, because
/// `migrate_indices` backfills missing bitmaps. It needs a raw manifest
/// write and lives in
/// `test_plan_index_segment_merge_rejects_legacy_manifest_without_coverage`.
#[tokio::test]
async fn test_plan_index_segment_merge_coverage_edge_cases() {
    use crate::dataset::transaction::{Operation, Transaction};
    use lance_datagen::{BatchCount, RowCount, array};

    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();

    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<arrow_array::types::Float32Type>(8.into()),
        )
        .into_reader_rows(RowCount::from(30), BatchCount::from(3));

    let mut dataset = Dataset::write(
        reader,
        test_uri,
        Some(WriteParams {
            max_rows_per_file: 10,
            max_rows_per_group: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let field_id = dataset.schema().field("vector").unwrap().id;
    let seg0 = write_vector_segment_metadata(
        &mut dataset,
        "vector_idx",
        field_id,
        Uuid::new_v4(),
        [0_u32],
        b"seg0",
    )
    .await;
    let seg1 = write_vector_segment_metadata(
        &mut dataset,
        "vector_idx",
        field_id,
        Uuid::new_v4(),
        [1_u32],
        b"seg1",
    )
    .await;
    let deferred = write_vector_segment_metadata(
        &mut dataset,
        "vector_idx",
        field_id,
        Uuid::new_v4(),
        [],
        b"deferred",
    )
    .await;
    // Dormant: a non-empty bitmap naming only a fragment the dataset no longer
    // has. Filtering on the raw bitmap would plan this segment and resurrect
    // stale vectors, only `effective_fragment_bitmap` sees it covers nothing.
    let dormant = write_vector_segment_metadata(
        &mut dataset,
        "vector_idx",
        field_id,
        Uuid::new_v4(),
        [9_999_u32],
        b"dormant",
    )
    .await;
    assert!(
        dormant
            .fragment_bitmap
            .as_ref()
            .is_some_and(|bitmap| !bitmap.is_empty()),
        "the dormant segment must have a non-empty RAW bitmap, or it would be \
             indistinguishable from the deferred case and prove nothing"
    );

    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![seg0.clone(), seg1.clone(), deferred, dormant.clone()],
            removed_indices: vec![],
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    assert_eq!(
        planned_uuids(&plan)[0]
            .iter()
            .copied()
            .collect::<HashSet<_>>(),
        HashSet::from([seg0.uuid, seg1.uuid]),
        "segments with no effective coverage should be skipped"
    );
    assert!(
        !planned_uuids(&plan)
            .into_iter()
            .flatten()
            .any(|uuid| uuid == dormant.uuid),
        "a segment whose coverage names only removed fragments must never be planned"
    );
    assert!(
        plan.source_frontier.contains(&dormant.uuid),
        "the frontier records every segment, dormant ones included, so a caller can \
             tell a stale plan from a fresh one"
    );

    // Looping over a plan that has nothing to do is the natural caller
    // mistake, so asking for a task it does not have must say exactly that.
    let empty_plan = dataset
        .plan_index_segment_merge("vector_idx", 2, Some(1))
        .await
        .unwrap();
    assert!(empty_plan.tasks.is_empty());
    let err = dataset
        .execute_index_merge_task(&empty_plan, 0)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("has no task 0 (it has 0 tasks)"),
        "unexpected error: {err}"
    );
}

/// A dataset with `fragments` single-row-group fragments, an `id` column and
/// an 8-dimensional `vector` column.
async fn write_merge_test_dataset(uri: &str, fragments: u64, stable_row_ids: bool) -> Dataset {
    use lance_datagen::{BatchCount, RowCount, array};

    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<arrow_array::types::Float32Type>(8.into()),
        )
        .into_reader_rows(RowCount::from(10 * fragments), BatchCount::from(1));

    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: 10,
            max_rows_per_group: 10,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

/// Which parts of a fabricated merge output exist on the store.
#[derive(Clone, Copy)]
enum StubShape {
    /// Index file with the vector header plus a parseable auxiliary file.
    Complete,
    /// Index file without the vector header, auxiliary file present.
    HeaderlessIndex,
    /// Index file with a forged header and no auxiliary file.
    ForgedHeaderOnly,
    /// Auxiliary file only, no index file at all.
    AuxOnly,
}

/// Write a fabricated merge output and return its reported file list.
///
/// Every shape is rejected by the commit: it opens each winner through the
/// production vector index reader, which no metadata fabrication survives.
/// Tests whose commit must succeed use [`DatasetIndexExt::execute_index_merge_task`].
async fn write_stub_output_shape(
    dataset: &Dataset,
    output_uuid: Uuid,
    shape: StubShape,
) -> Vec<IndexMergeFile> {
    use lance_file::version::ConcreteFileVersion;
    use lance_file::writer::FileWriterOptions;
    use lance_index::vector::DISTANCE_TYPE_KEY;
    use lance_index::vector::ivf::storage::IVF_METADATA_KEY;
    use prost::Message;

    let dir = dataset.indices_dir().join(output_uuid.to_string());
    let arrow_schema = Schema::new(vec![Field::new("stub", DataType::Int32, false)]);
    let batch = RecordBatch::try_new(
        Arc::new(arrow_schema.clone()),
        vec![Arc::new(Int32Array::from(vec![1]))],
    )
    .unwrap();
    let lance_schema = lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap();

    let mut files = Vec::new();
    if !matches!(shape, StubShape::AuxOnly) {
        let index_path = dir.clone().join(INDEX_FILE_NAME);
        let writer = dataset
            .storage(None)
            .await
            .unwrap()
            .create(&index_path)
            .await
            .unwrap();
        let mut file_writer = lance_file::versions::create_writer(
            ConcreteFileVersion::V2_1,
            writer,
            lance_schema.clone(),
            FileWriterOptions::default(),
        )
        .unwrap();
        file_writer.write_batch(&batch).await.unwrap();
        if !matches!(shape, StubShape::HeaderlessIndex) {
            file_writer.add_schema_metadata(
                lance_index::INDEX_METADATA_SCHEMA_KEY,
                serde_json::to_string(&lance_index::IndexMetadata {
                    index_type: "IVF_FLAT".to_owned(),
                    distance_type: "l2".to_owned(),
                })
                .unwrap(),
            );
        }
        file_writer.finish().await.unwrap();
        files.push(IndexMergeFile {
            path: INDEX_FILE_NAME.to_string(),
            size_bytes: dataset
                .storage(None)
                .await
                .unwrap()
                .size(&index_path)
                .await
                .unwrap(),
            file_metadata_size_bytes: None,
        });
    }

    if !matches!(shape, StubShape::ForgedHeaderOnly) {
        let aux_path = dir.join(lance_index::INDEX_AUXILIARY_FILE_NAME);
        let writer = dataset
            .storage(None)
            .await
            .unwrap()
            .create(&aux_path)
            .await
            .unwrap();
        let mut aux_writer = lance_file::versions::create_writer(
            ConcreteFileVersion::V2_1,
            writer,
            lance_schema,
            FileWriterOptions::default(),
        )
        .unwrap();
        aux_writer.write_batch(&batch).await.unwrap();
        aux_writer.add_schema_metadata(DISTANCE_TYPE_KEY, "l2");
        let ivf_pos = aux_writer
            .add_global_buffer(
                lance_index::pb::Ivf {
                    lengths: vec![1],
                    ..Default::default()
                }
                .encode_to_vec()
                .into(),
            )
            .await
            .unwrap();
        aux_writer.add_schema_metadata(IVF_METADATA_KEY, ivf_pos.to_string());
        aux_writer.finish().await.unwrap();
        files.push(IndexMergeFile {
            path: lance_index::INDEX_AUXILIARY_FILE_NAME.to_string(),
            size_bytes: dataset
                .storage(None)
                .await
                .unwrap()
                .size(&aux_path)
                .await
                .unwrap(),
            file_metadata_size_bytes: None,
        });
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    files
}

/// The richest fabrication shape, for tests rejected before file checks.
async fn write_stub_output_file(dataset: &Dataset, output_uuid: Uuid) -> Vec<IndexMergeFile> {
    write_stub_output_shape(dataset, output_uuid, StubShape::Complete).await
}

/// Report shape for stubs the commit rejects before file verification.
fn unwritten_stub_files() -> Vec<IndexMergeFile> {
    vec![IndexMergeFile {
        path: INDEX_FILE_NAME.to_string(),
        size_bytes: 0,
        file_metadata_size_bytes: None,
    }]
}

/// A worker report for `task_id` that never ran a merge, for tests the
/// commit rejects before or during file verification.
fn stub_merge_result(
    plan: &IndexMergePlan,
    task_id: u32,
    output_uuid: Uuid,
    output_files: Vec<IndexMergeFile>,
    attempt_id: Uuid,
) -> IndexMergeResult {
    let task = plan.task(task_id).unwrap();
    IndexMergeResult {
        contract_version: INDEX_MERGE_CONTRACT_VERSION,
        plan_id: plan.plan_id,
        task_id,
        attempt_id,
        read_version: plan.read_version,
        fingerprint: plan.fingerprint.clone(),
        sources: task.sources.clone(),
        output: IndexMergeOutput {
            uuid: output_uuid,
            dataset_version: task
                .sources
                .iter()
                .map(|source| source.dataset_version)
                .min()
                .unwrap_or(plan.read_version),
            index_version: plan.fingerprint.index_version,
            index_type_url: plan.fingerprint.index_type_url.clone(),
            index_details: vector_index_details_default().value,
            fragment_ids: task.coverage(),
            files: output_files,
        },
    }
}

/// How a concurrent writer invalidates entries a planned merge would
/// republish. Both shapes prune index coverage for the mutated fragment.
#[derive(Debug, Clone, Copy)]
enum ConcurrentMutation {
    /// `Operation::Update` naming the indexed field in `fields_modified`.
    IndexedFieldUpdate,
    /// `Operation::Merge` rewriting the indexed field's backing file in place.
    InPlaceMerge,
}

/// Apply `mutation` to fragment 0, invalidating the indexed column there.
async fn apply_concurrent_mutation(
    dataset: &mut Dataset,
    mutation: ConcurrentMutation,
    field_id: i32,
) {
    use crate::dataset::transaction::{Operation, Transaction};

    let fragments = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.metadata().clone())
        .collect::<Vec<_>>();
    let operation = match mutation {
        ConcurrentMutation::IndexedFieldUpdate => Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![fragments[0].clone()],
            new_fragments: vec![],
            fields_modified: vec![field_id as u32],
            compacted_sstables: vec![],
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: None,
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
            mem_wal_dir_id: None,
        },
        ConcurrentMutation::InPlaceMerge => {
            let mut rewritten = fragments.clone();
            for file in &mut rewritten[0].files {
                // A rewritten backing file is exactly what
                // `prune_merge_rewritten_fields_from_indices` looks for.
                file.path = format!("rewritten-{}", file.path);
            }
            Operation::Merge {
                fragments: rewritten,
                schema: dataset.schema().clone(),
                preserves_nullability: true,
            }
        }
    };
    let transaction = Transaction::new(dataset.manifest.version, operation, None);
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();
}

/// A merge planned at version V must not be publishable after a concurrent
/// writer invalidates a source: `CreateIndex` does not prune coverage, so the
/// stale segment would suppress the flat fallback and silently serve
/// pre-mutation vectors. The `stale_handle` variant only fails because the
/// commit refreshes to the live manifest before its compare-and-swap.
#[rstest]
#[case::update_drops_source(
        ConcurrentMutation::IndexedFieldUpdate,
        vec![0_u32],
        "is no longer part of the index"
    )]
#[case::update_prunes_source_coverage(
        ConcurrentMutation::IndexedFieldUpdate,
        vec![0_u32, 1_u32],
        "now covers"
    )]
#[case::in_place_merge_prunes_source_coverage(
        ConcurrentMutation::InPlaceMerge,
        vec![0_u32, 1_u32],
        "now covers"
    )]
#[tokio::test]
async fn test_commit_index_merge_results_rejects_concurrent_indexed_field_mutation(
    #[case] mutation: ConcurrentMutation,
    #[case] first_source_coverage: Vec<u32>,
    #[case] expected_message: &str,
    #[values(false, true)] stale_handle: bool,
) {
    let test_dir = tempfile::tempdir().unwrap();
    let mut dataset = write_merge_test_dataset(test_dir.path().to_str().unwrap(), 3, false).await;
    let field_id = dataset.schema().field("vector").unwrap().id;

    let first = write_vector_segment_metadata(
        &mut dataset,
        "vector_idx",
        field_id,
        Uuid::new_v4(),
        first_source_coverage.clone(),
        b"first",
    )
    .await;
    let second = write_vector_segment_metadata(
        &mut dataset,
        "vector_idx",
        field_id,
        Uuid::new_v4(),
        [2_u32],
        b"second",
    )
    .await;
    dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![
                segment_from_metadata(&first),
                segment_from_metadata(&second),
            ],
        )
        .await
        .unwrap();

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let result = stub_merge_result(
        &plan,
        0,
        Uuid::new_v4(),
        unwritten_stub_files(),
        Uuid::new_v4(),
    );

    if stale_handle {
        let mut writer = dataset.clone();
        apply_concurrent_mutation(&mut writer, mutation, field_id).await;
    } else {
        apply_concurrent_mutation(&mut dataset, mutation, field_id).await;
    }

    let err = dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "a stale source frontier should be invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains(expected_message),
        "unexpected error: {err}"
    );
    assert!(
        err.to_string().contains("Re-plan the merge"),
        "the error must tell the caller to re-plan, got: {err}"
    );

    // The index must be left exactly as the mutation left it. A merged
    // segment slipping in here is the bug this test exists for.
    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert!(
        after
            .iter()
            .all(|segment| segment.uuid == first.uuid || segment.uuid == second.uuid),
        "the rejected merge must not have published a segment"
    );
}

/// The same round replayed twice, plus one worker that never reported.
///
/// Duplicate attempts reconcile to the lowest attempt id, so any replay
/// publishes the same segment, losing files stay for manifest-aware
/// cleanup, and reported tasks commit without waiting for the missing one.
#[tokio::test]
async fn test_commit_index_merge_results_reconciles_attempts_and_commits_partial_round() {
    let test_dir = tempfile::tempdir().unwrap();
    let (mut dataset, segments) =
        write_committed_segment_fixture(test_dir.path().to_str().unwrap(), 4).await;

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 2);

    // Two real attempts of task 0, reported out of order. Task 1's worker
    // died. The lowest attempt id wins, so compute which attempt that is.
    let first = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    let second = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    let (winner, loser) = if first.attempt_id < second.attempt_id {
        (first, second)
    } else {
        (second, first)
    };
    let winning_output = winner.output.uuid;
    let losing_output = loser.output.uuid;
    let results = vec![loser, winner];

    dataset
        .commit_index_merge_results(&plan, results)
        .await
        .unwrap();

    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let after_uuids = after
        .iter()
        .map(|segment| segment.uuid)
        .collect::<HashSet<_>>();
    // Publication mints a coordinator-owned identity, so neither worker
    // attempt id appears in the manifest. Deterministic winner selection is
    // covered by the reconcile_attempts unit test; here we prove exactly
    // one of the two attempts was published.
    assert!(
        !after_uuids.contains(&winning_output) && !after_uuids.contains(&losing_output),
        "published segments must use coordinator-owned identities"
    );
    assert_eq!(
        after_uuids.len(),
        3,
        "task 0's two sources are replaced by one segment and task 1's two sources \
             stay untouched, so a partial round leaves three segments"
    );
    for segment in &segments[2..] {
        assert!(
            after_uuids.contains(&segment.uuid),
            "the tasks that did not report must keep their sources"
        );
    }

    // Loser ids are worker input with no ownership proof, so the commit
    // must not delete by id. The unreferenced directory is left for
    // `cleanup_old_versions` to reclaim.
    assert!(
        dataset
            .storage(None)
            .await
            .unwrap()
            .exists(
                &dataset
                    .indices_dir()
                    .join(losing_output.to_string())
                    .join(INDEX_FILE_NAME)
            )
            .await
            .unwrap(),
        "the commit must not delete the losing attempt's files"
    );
    assert!(
        dataset
            .storage(None)
            .await
            .unwrap()
            .exists(
                &dataset
                    .indices_dir()
                    .join(winning_output.to_string())
                    .join(INDEX_FILE_NAME)
            )
            .await
            .unwrap(),
        "the published segment's files must survive"
    );

    // The dead worker reports late against the same plan and commits as a
    // second batch. The replay of the first batch's CreateIndex is not a
    // conflict because the exact-source property waives the same-name rule
    // and the finish step re-proves the batch's sources instead.
    let late = dataset.execute_index_merge_task(&plan, 1).await.unwrap();
    let late_output = late.output.uuid;
    dataset
        .commit_index_merge_results(&plan, vec![late])
        .await
        .unwrap();
    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let after_uuids = after
        .iter()
        .map(|segment| segment.uuid)
        .collect::<HashSet<_>>();
    assert_eq!(
        after_uuids.len(),
        2,
        "both batches of one round must end up published"
    );
    assert!(
        !after_uuids.contains(&winning_output) && !after_uuids.contains(&late_output),
        "published segments must use coordinator-owned identities"
    );
}

/// One committed single-fragment segment per fragment, the shape the
/// identity and verification regressions below start from.
async fn write_committed_segment_fixture(
    uri: &str,
    fragments: u32,
) -> (Dataset, Vec<IndexMetadata>) {
    write_committed_segment_fixture_rows(uri, fragments, false).await
}

/// The committed segment fixture with a caller-chosen row id mode, since
/// commit validation must accept genuine merges in both modes.
async fn write_committed_segment_fixture_rows(
    uri: &str,
    fragments: u32,
    stable_row_ids: bool,
) -> (Dataset, Vec<IndexMetadata>) {
    use crate::index::vector::VectorIndexParams;
    use lance_index::vector::ivf::IvfBuildParams;

    let mut dataset = write_merge_test_dataset(uri, fragments as u64, stable_row_ids).await;
    // One shared zero centroid keeps independently built shards merge
    // compatible without kmeans nondeterminism.
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0f32; 8]), 8).unwrap(),
    );
    let ivf_params = IvfBuildParams::try_with_centroids(1, centroids).unwrap();
    let params =
        VectorIndexParams::with_ivf_flat_params(lance_linalg::distance::MetricType::L2, ivf_params);
    let mut segments = Vec::new();
    for fragment_id in 0..fragments {
        let mut builder = dataset.create_index_builder(&["vector"], IndexType::Vector, &params);
        builder = builder
            .name("vector_idx".to_string())
            .fragments(vec![fragment_id]);
        segments.push(builder.execute_uncommitted().await.unwrap());
    }
    dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            segments
                .iter()
                .map(segment_from_metadata)
                .collect::<Vec<_>>(),
        )
        .await
        .unwrap();
    (dataset, segments)
}

/// A same-name index commit touching none of the planned sources must not
/// fail the round. Delta segments land continuously while workers merge, and
/// the compare-and-swap proves them compatible: the exact-source property
/// waives the resolver's same-index-name rule that would brick the round.
/// The transaction must still declare the plan's version, the content
/// snapshot MemWAL catch-up derives from.
#[tokio::test]
async fn test_commit_index_merge_results_survives_unrelated_same_name_commit() {
    let test_dir = tempfile::tempdir().unwrap();
    let (mut dataset, segments) =
        write_committed_segment_fixture(test_dir.path().to_str().unwrap(), 4).await;
    let field_id = dataset.schema().field("vector").unwrap().id;

    // Plan only the newest two segments, leaving the oldest two available
    // for a concurrent writer.
    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, Some(2))
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let planned = plan
        .task(0)
        .unwrap()
        .sources
        .iter()
        .map(|source| source.uuid)
        .collect::<HashSet<_>>();
    assert!(!planned.contains(&segments[0].uuid));
    assert!(!planned.contains(&segments[1].uuid));

    // While workers run, another writer folds the two unplanned segments
    // into one, a same-name CreateIndex that touches no planned source.
    let combined = write_vector_segment_metadata(
        &mut dataset,
        "vector_idx",
        field_id,
        Uuid::new_v4(),
        [0_u32, 1_u32],
        b"combined",
    )
    .await;
    dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![segment_from_metadata(&combined)],
        )
        .await
        .unwrap();

    let result = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    let output = result.output.uuid;
    dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap();

    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let after_uuids = after
        .iter()
        .map(|segment| segment.uuid)
        .collect::<HashSet<_>>();
    assert_eq!(after_uuids.len(), 2);
    assert!(
        after_uuids.contains(&combined.uuid),
        "the concurrent delta must survive the round"
    );
    assert!(
        !after_uuids.contains(&output),
        "the merged round must publish a coordinator-owned identity"
    );
    let coverage = after
        .iter()
        .filter_map(|segment| segment.fragment_bitmap.as_ref())
        .fold(RoaringBitmap::new(), |coverage, bitmap| coverage | bitmap);
    assert_eq!(
        coverage.iter().collect::<Vec<_>>(),
        vec![0, 1, 2, 3],
        "index coverage must stay complete"
    );

    let committed = dataset.read_transaction().await.unwrap().unwrap();
    assert_eq!(
        committed.read_version, plan.read_version,
        "the commit must declare the plan's content snapshot, which MemWAL \
             catch-up derives generations from"
    );
}

/// A decodable but generic Lance table must not replace readable sources.
///
/// A missing vector index header fails the production open at query time,
/// and a header alone is a forgeable string, so the commit must also parse
/// the segment the way the merge reads a shard. Both fabrications are
/// rejected before publication.
#[rstest]
#[case::headerless(
    StubShape::HeaderlessIndex,
    "does not open as its declared vector index"
)]
#[case::forged_header_without_index_content(
    StubShape::ForgedHeaderOnly,
    "does not open as its declared vector index"
)]
#[case::forged_header_and_auxiliary(
    StubShape::Complete,
    "does not open as its declared vector index"
)]
#[case::auxiliary_only(StubShape::AuxOnly, "reports no index")]
#[tokio::test]
async fn test_commit_index_merge_results_rejects_generic_lance_file(
    #[case] shape: StubShape,
    #[case] expected_message: &str,
) {
    let test_dir = tempfile::tempdir().unwrap();
    let (mut dataset, segments) =
        write_committed_segment_fixture(test_dir.path().to_str().unwrap(), 3).await;

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 3, None)
        .await
        .unwrap();
    let output = Uuid::new_v4();
    let files = write_stub_output_shape(&dataset, output, shape).await;
    let result = stub_merge_result(&plan, 0, output, files, Uuid::new_v4());

    let err = dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "a fabricated output must be invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains(expected_message),
        "unexpected error: {err}"
    );
    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(
        after.len(),
        segments.len(),
        "a rejected round must not publish a segment"
    );
}

/// An output id that reuses a planned or committed segment id is rejected.
///
/// Manifest construction drops any existing entry whose id a new segment
/// reuses, so an aliased id would silently remove another segment's coverage.
#[tokio::test]
async fn test_commit_index_merge_results_rejects_aliased_output_id() {
    let test_dir = tempfile::tempdir().unwrap();
    let (mut dataset, segments) =
        write_committed_segment_fixture(test_dir.path().to_str().unwrap(), 4).await;
    let field_id = dataset.schema().field("vector").unwrap().id;

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 2);

    let untouched = plan.task(1).unwrap().sources[0].uuid;
    let aliased = stub_merge_result(&plan, 0, untouched, unwritten_stub_files(), Uuid::new_v4());
    let err = dataset
        .commit_index_merge_results(&plan, vec![aliased])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "an output aliasing a planned source must be invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains("already a source segment"),
        "unexpected error: {err}"
    );

    let other = write_vector_segment_metadata(
        &mut dataset,
        "other_idx",
        field_id,
        Uuid::new_v4(),
        [0_u32],
        b"other",
    )
    .await;
    dataset
        .commit_existing_index_segments("other_idx", "vector", vec![segment_from_metadata(&other)])
        .await
        .unwrap();
    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    let foreign = stub_merge_result(&plan, 0, other.uuid, unwritten_stub_files(), Uuid::new_v4());
    let err = dataset
        .commit_index_merge_results(&plan, vec![foreign])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "an output aliasing another index's segment must be invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains("already a committed segment"),
        "unexpected error: {err}"
    );

    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let after_uuids = after
        .iter()
        .map(|segment| segment.uuid)
        .collect::<HashSet<_>>();
    assert_eq!(
        after_uuids,
        segments
            .iter()
            .map(|segment| segment.uuid)
            .collect::<HashSet<_>>(),
        "a rejected alias must leave every segment exactly as committed"
    );
}

/// Two attempts of one task naming the same output id cannot be reconciled.
///
/// Cleanup deletes orphaned attempts by id, so accepting the pair would
/// publish a segment and then delete its files.
#[tokio::test]
async fn test_commit_index_merge_results_rejects_conflicting_attempt_outputs() {
    let test_dir = tempfile::tempdir().unwrap();
    let (mut dataset, segments) =
        write_committed_segment_fixture(test_dir.path().to_str().unwrap(), 4).await;

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    let shared_output = Uuid::new_v4();
    let shared_files = write_stub_output_file(&dataset, shared_output).await;
    let results = vec![
        stub_merge_result(
            &plan,
            0,
            shared_output,
            shared_files.clone(),
            Uuid::from_bytes([2; 16]),
        ),
        stub_merge_result(
            &plan,
            0,
            shared_output,
            shared_files,
            Uuid::from_bytes([1; 16]),
        ),
    ];

    let err = dataset
        .commit_index_merge_results(&plan, results)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "conflicting attempt outputs must be invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains("more than once across attempts"),
        "unexpected error: {err}"
    );

    assert!(
        dataset
            .storage(None)
            .await
            .unwrap()
            .exists(
                &dataset
                    .indices_dir()
                    .join(shared_output.to_string())
                    .join(INDEX_FILE_NAME)
            )
            .await
            .unwrap(),
        "a rejected round must not delete any reported files"
    );
    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(
        after.len(),
        segments.len(),
        "a rejected round must not publish a segment"
    );
}

/// A report whose files the store cannot vouch for is rejected.
///
/// A missing file, a disagreeing size, or bytes that do not decode as a
/// Lance file all mean the output is not the segment the report claims.
/// The undecodable case uses the exact 10 byte magic-suffixed fabrication
/// a tail probe would have accepted.
#[rstest]
#[case::missing_file(None, 100, "the report does not describe")]
#[case::size_mismatch(Some(b"mergedLANC".to_vec()), 99, "the report does not describe")]
#[case::undecodable_content(Some(b"mergedLANC".to_vec()), 10, "not a readable Lance index")]
#[tokio::test]
async fn test_commit_index_merge_results_rejects_unverifiable_output(
    #[case] content: Option<Vec<u8>>,
    #[case] reported_size: u64,
    #[case] expected_message: &str,
) {
    let test_dir = tempfile::tempdir().unwrap();
    let (mut dataset, segments) =
        write_committed_segment_fixture(test_dir.path().to_str().unwrap(), 3).await;

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 3, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let output = Uuid::new_v4();
    if let Some(content) = &content {
        dataset
            .storage(None)
            .await
            .unwrap()
            .put(
                &dataset
                    .indices_dir()
                    .join(output.to_string())
                    .join(INDEX_FILE_NAME),
                content,
            )
            .await
            .unwrap();
    }
    let reported = vec![IndexMergeFile {
        path: INDEX_FILE_NAME.to_string(),
        size_bytes: reported_size,
        file_metadata_size_bytes: None,
    }];
    let result = stub_merge_result(&plan, 0, output, reported, Uuid::new_v4());

    let err = dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "an unverifiable output must be invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains(expected_message),
        "unexpected error: {err}"
    );
    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(
        after.len(),
        segments.len(),
        "a rejected round must not publish a segment"
    );
}

/// A mutation landing after the commit's validation but before the manifest
/// write must still fail. The resolver treats a rebased in-place `Merge` as
/// compatible with `CreateIndex`, so only the exact-source re-check in its
/// finish step catches this window, simulated by mutating between building
/// the transaction and committing it.
#[rstest]
#[case::indexed_field_update(ConcurrentMutation::IndexedFieldUpdate)]
#[case::in_place_merge(ConcurrentMutation::InPlaceMerge)]
#[tokio::test]
async fn test_commit_index_merge_results_rejects_mutation_in_commit_window(
    #[case] mutation: ConcurrentMutation,
) {
    use crate::dataset::transaction::{Operation, TransactionBuilder};

    let test_dir = tempfile::tempdir().unwrap();
    let (mut dataset, _segments) =
        write_committed_segment_fixture(test_dir.path().to_str().unwrap(), 3).await;
    let field_id = dataset.schema().field("vector").unwrap().id;

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 3, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let result = stub_merge_result(
        &plan,
        0,
        Uuid::new_v4(),
        unwritten_stub_files(),
        Uuid::new_v4(),
    );

    // The tail of `commit_index_merge_results` after its validation: the
    // sources it saw, the output it built, and the exact-source property.
    let planned = plan
        .task(0)
        .unwrap()
        .sources
        .iter()
        .map(|source| source.uuid)
        .collect::<HashSet<_>>();
    let replaced = dataset
        .load_indices_by_name("vector_idx")
        .await
        .unwrap()
        .into_iter()
        .filter(|segment| planned.contains(&segment.uuid))
        .collect::<Vec<_>>();
    let new_indices = vec![
        result.output_metadata(
            "vector_idx",
            result.output.uuid,
            result
                .output
                .files
                .iter()
                .map(lance_table::format::IndexFile::from)
                .collect(),
        ),
    ];
    let transaction = TransactionBuilder::new(
        plan.read_version,
        Operation::CreateIndex {
            new_indices,
            removed_indices: replaced,
        },
    )
    .transaction_properties(Some(Arc::new(HashMap::from([(
        lance_table::transaction::EXACT_SOURCE_CAS_PROPERTY.to_owned(),
        "true".to_owned(),
    )]))))
    .build();

    let mut writer = dataset.clone();
    apply_concurrent_mutation(&mut writer, mutation, field_id).await;

    let err = dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "a mutation inside the commit window must be invalid input, got {err:?}"
    );
    assert!(
        err.to_string()
            .contains("changed while the commit was in flight"),
        "unexpected error: {err}"
    );
    assert!(
        err.to_string().contains("Re-plan the merge"),
        "the error must tell the caller to re-plan, got: {err}"
    );

    dataset.checkout_latest().await.unwrap();
    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert!(
        after
            .iter()
            .all(|segment| segment.uuid != result.output.uuid),
        "the rejected merge must not have published a segment"
    );
}

/// Validation must prove the bytes on the store, not session caches.
///
/// A uuid opened earlier in the session leaves index state and file
/// metadata in caches, so a worker resubmitting that uuid with swapped
/// files could otherwise validate against remembered state.
#[tokio::test]
async fn test_commit_index_merge_results_revalidates_swapped_output_bytes() {
    let test_dir = tempfile::tempdir().unwrap();
    let (mut dataset, _segments) =
        write_committed_segment_fixture(test_dir.path().to_str().unwrap(), 3).await;

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 3, None)
        .await
        .unwrap();
    let result = dataset.execute_index_merge_task(&plan, 0).await.unwrap();

    // Warm the session caches with a successful open of the real output.
    let output_meta = result.output_metadata(
        "vector_idx",
        result.output.uuid,
        result
            .output
            .files
            .iter()
            .map(lance_table::format::IndexFile::from)
            .collect(),
    );
    dataset
        .open_vector_index_from_metadata_with_plan(
            "vector",
            &output_meta,
            Some(&SegmentRemappingPlan::Identity),
            OpenPurpose::Maintenance,
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();

    // Swap the output files for decodable but headerless fabrications and
    // resubmit the same uuid with the swapped sizes reported.
    let swapped_files =
        write_stub_output_shape(&dataset, result.output.uuid, StubShape::HeaderlessIndex).await;
    let mut resubmitted = result;
    resubmitted.attempt_id = Uuid::new_v4();
    resubmitted.output.files = swapped_files;

    let err = dataset
        .commit_index_merge_results(&plan, vec![resubmitted])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "swapped output bytes must be invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains("payload provenance")
            || err
                .to_string()
                .contains("does not open as its declared vector index"),
        "unexpected error: {err}"
    );
}

/// A genuine output re-labeled to another task must not publish.
///
/// The report's task binding is untrusted, so the commit binds the durable
/// row ids and row counts to the claimed task. With equal task sizes the
/// foreign row ids are caught, with unequal sizes the row count is.
#[rstest]
#[case::same_size_foreign_rows(4, "does not hold the payload of its claimed sources")]
#[case::wrong_row_count(5, "does not hold the rows of its claimed sources")]
#[tokio::test]
async fn test_commit_index_merge_results_rejects_cross_task_output_substitution(
    #[case] fragments: u32,
    #[case] expected_message: &str,
) {
    let test_dir = tempfile::tempdir().unwrap();
    let (mut dataset, segments) =
        write_committed_segment_fixture(test_dir.path().to_str().unwrap(), fragments).await;

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 2);
    let last_task = plan.tasks.last().unwrap().task_id;
    let genuine = dataset
        .execute_index_merge_task(&plan, last_task)
        .await
        .unwrap();

    let task0 = plan.task(0).unwrap();
    let mut forged = genuine;
    forged.task_id = 0;
    forged.sources = task0.sources.clone();
    forged.output.fragment_ids = task0.coverage();

    let err = dataset
        .commit_index_merge_results(&plan, vec![forged])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "a re-labeled output must be invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains(expected_message),
        "unexpected error: {err}"
    );
    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(
        after.len(),
        segments.len(),
        "a rejected substitution must not publish or remove segments"
    );
}

/// A genuine merge on a stable row id dataset must commit.
///
/// Stable row ids are logical identifiers, so deriving fragments from
/// their high bits would reject every genuine output. The commit compares
/// row identity digests instead, which holds in both row id modes.
#[tokio::test]
async fn test_commit_index_merge_results_accepts_stable_row_ids() {
    let test_dir = tempfile::tempdir().unwrap();
    let (mut dataset, segments) =
        write_committed_segment_fixture_rows(test_dir.path().to_str().unwrap(), 4, true).await;
    assert!(dataset.manifest.uses_stable_row_ids());

    // Indexing left the deleted row in the source files. The worker filters it
    // out, so the expected digest must apply the same filter or a valid merge
    // after any deletion would be rejected.
    dataset.delete("id = 3").await.unwrap();

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 2);
    let mut results = Vec::new();
    for task in &plan.tasks {
        results.push(
            dataset
                .execute_index_merge_task(&plan, task.task_id)
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_index_merge_results(&plan, results)
        .await
        .unwrap();

    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(after.len(), 2, "two tasks publish two merged segments");
    let coverage = after
        .iter()
        .filter_map(|segment| segment.fragment_bitmap.as_ref())
        .fold(RoaringBitmap::new(), |coverage, bitmap| coverage | bitmap);
    assert_eq!(
        coverage.iter().collect::<Vec<_>>(),
        (0..segments.len() as u32).collect::<Vec<_>>(),
        "the merged segments must keep the sources' full coverage"
    );

    let query = Float32Array::from(vec![0.0f32; 8]);
    let batch = dataset
        .scan()
        .nearest("vector", &query, 5)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 5, "the merged index must answer queries");
}

/// A genuine merge after a compaction with deferred index remap must commit.
///
/// The frag reuse index remaps segment coverage to post compaction
/// fragment ids at load time while the auxiliary files keep the addresses
/// written before compaction, so decoding fragments out of the stored row
/// ids would reject every genuine output. The row identity digest is
/// remap agnostic because output and sources store the same addresses.
#[tokio::test]
async fn test_commit_index_merge_results_accepts_deferred_frag_reuse() {
    use lance_index::vector::ivf::IvfBuildParams;

    let test_dir = tempfile::tempdir().unwrap();
    let mut dataset = write_merge_test_dataset(test_dir.path().to_str().unwrap(), 4, false).await;
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0f32; 8]), 8).unwrap(),
    );
    let ivf_params = IvfBuildParams::try_with_centroids(1, centroids).unwrap();
    let params =
        VectorIndexParams::with_ivf_flat_params(lance_linalg::distance::MetricType::L2, ivf_params);
    let mut segments = Vec::new();
    for fragment_ids in [vec![0_u32, 1], vec![2, 3]] {
        let mut builder = dataset.create_index_builder(&["vector"], IndexType::Vector, &params);
        builder = builder
            .name("vector_idx".to_string())
            .fragments(fragment_ids);
        segments.push(builder.execute_uncommitted().await.unwrap());
    }
    dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            segments
                .iter()
                .map(segment_from_metadata)
                .collect::<Vec<_>>(),
        )
        .await
        .unwrap();

    // Compaction groups match the segments' coverage, so each remapped
    // bitmap stays a clean single fragment instead of a straddle heal.
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 20,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let remapped = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(remapped.len(), 2);
    for segment in &remapped {
        let bitmap = segment.fragment_bitmap.as_ref().unwrap();
        assert_eq!(bitmap.len(), 1, "each rewrite group maps to one fragment");
        assert!(
            bitmap.min().unwrap() >= 4,
            "coverage must name post compaction fragments, got {bitmap:?}"
        );
    }

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let result = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap();

    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(after.len(), 1, "one task publishes one merged segment");
    let coverage = after[0].fragment_bitmap.as_ref().unwrap();
    assert_eq!(
        coverage.len(),
        2,
        "the merged segment must keep both remapped fragments, got {coverage:?}"
    );

    let query = Float32Array::from(vec![0.0f32; 8]);
    let batch = dataset
        .scan()
        .nearest("vector", &query, 5)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 5, "the merged index must answer queries");
}

/// An output whose durable files carry a different metric than its sources
/// must not publish, even with empty reported details.
///
/// The scanner routes a metric-less ANN query on the committed segment's
/// own metric without re-opening it, so a worker that merges the genuine
/// rows but flips the distance string in the output files would silently
/// misroute queries. The commit fences the output's durable metric to its
/// sources, so this cannot land. Modeled by committing a genuine cosine
/// segment over the same rows as the L2 sources it claims.
#[tokio::test]
async fn test_commit_index_merge_results_rejects_output_metric_mismatch() {
    use lance_index::vector::ivf::IvfBuildParams;

    let test_dir = tempfile::tempdir().unwrap();
    let (mut dataset, segments) =
        write_committed_segment_fixture(test_dir.path().to_str().unwrap(), 3).await;

    // A genuine cosine segment over the same three fragments: same rows,
    // same row ids, but a metric the L2 sources do not carry.
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0f32; 8]), 8).unwrap(),
    );
    let ivf_params = IvfBuildParams::try_with_centroids(1, centroids).unwrap();
    let cosine_params = VectorIndexParams::with_ivf_flat_params(
        lance_linalg::distance::MetricType::Cosine,
        ivf_params,
    );
    // A distinct name avoids the uniqueness check, only its files are used.
    let cosine_segment = dataset
        .create_index_builder(&["vector"], IndexType::Vector, &cosine_params)
        .name("vector_idx_cosine".to_string())
        .fragments(vec![0, 1, 2])
        .execute_uncommitted()
        .await
        .unwrap();

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 3, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let genuine = dataset.execute_index_merge_task(&plan, 0).await.unwrap();

    // Point the report at the cosine segment's genuine files while keeping
    // the L2 task's sources and coverage.
    let mut forged = genuine;
    forged.output.uuid = cosine_segment.uuid;
    forged.output.files = cosine_segment
        .files
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(segment_merge::IndexMergeFile::from)
        .collect();

    let err = dataset
        .commit_index_merge_results(&plan, vec![forged])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "an output metric mismatch must be invalid input, got {err:?}"
    );
    assert!(
        err.to_string()
            .contains("carries an index model its sources do not"),
        "unexpected error: {err}"
    );
    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(
        after.len(),
        segments.len(),
        "a rejected report must not publish or remove segments"
    );
}

/// A report whose populated details disagree with the durable files must
/// not publish.
///
/// The report's details are persisted into the manifest and the scanner
/// trusts them for the metric without opening the index, so a report
/// relabeling genuine L2 bytes as cosine would silently misroute queries.
#[tokio::test]
async fn test_commit_index_merge_results_rejects_forged_index_details() {
    use lance_index::pb::vector_index_details::{Compression, FlatCompression};
    use prost::Message;

    let test_dir = tempfile::tempdir().unwrap();
    let (mut dataset, segments) =
        write_committed_segment_fixture(test_dir.path().to_str().unwrap(), 3).await;

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 3, None)
        .await
        .unwrap();
    let genuine = dataset.execute_index_merge_task(&plan, 0).await.unwrap();

    let mut forged = genuine;
    forged.output.index_details = lance_index::pb::VectorIndexDetails {
        metric_type: lance_index::pb::VectorMetricType::Cosine.into(),
        compression: Some(Compression::Flat(FlatCompression {})),
        ..Default::default()
    }
    .encode_to_vec();

    let err = dataset
        .commit_index_merge_results(&plan, vec![forged])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "forged details must be invalid input, got {err:?}"
    );
    assert!(
        err.to_string()
            .contains("declares an index model its durable files do not carry"),
        "unexpected error: {err}"
    );
    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(
        after.len(),
        segments.len(),
        "a rejected report must not publish or remove segments"
    );
}

/// An output id landing inside the commit window must also be re-proven
/// fresh at publication. Two exact-source commits for different index
/// names sharing one new id would otherwise both land, and the later
/// manifest silently drops the earlier index's segment.
#[tokio::test]
async fn test_exact_source_commit_rejects_output_id_taken_in_window() {
    use crate::dataset::transaction::{Operation, TransactionBuilder};

    let test_dir = tempfile::tempdir().unwrap();
    let (mut dataset, _segments) =
        write_committed_segment_fixture(test_dir.path().to_str().unwrap(), 3).await;
    let field_id = dataset.schema().field("vector").unwrap().id;

    let other = write_vector_segment_metadata(
        &mut dataset,
        "other_idx",
        field_id,
        Uuid::new_v4(),
        [0_u32],
        b"other",
    )
    .await;
    dataset
        .commit_existing_index_segments("other_idx", "vector", vec![segment_from_metadata(&other)])
        .await
        .unwrap();

    // First round publishes `shared` under vector_idx.
    let plan = dataset
        .plan_index_segment_merge("vector_idx", 3, None)
        .await
        .unwrap();
    let result = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap();
    // Coordinator-owned publication identity, not the worker's report id.
    let shared = dataset.load_indices_by_name("vector_idx").await.unwrap()[0].uuid;

    // A second exact-source commit for other_idx reuses `shared` as its
    // output id. Its pre-commit identity check never saw the first commit,
    // so only the finish-step re-proof can reject it.
    let removed = dataset
        .load_indices_by_name("other_idx")
        .await
        .unwrap()
        .into_iter()
        .filter(|segment| segment.uuid == other.uuid)
        .collect::<Vec<_>>();
    let mut forged = removed[0].clone();
    forged.uuid = shared;
    let transaction = TransactionBuilder::new(
        dataset.manifest.version - 1,
        Operation::CreateIndex {
            new_indices: vec![forged],
            removed_indices: removed,
        },
    )
    .transaction_properties(Some(Arc::new(HashMap::from([(
        lance_table::transaction::EXACT_SOURCE_CAS_PROPERTY.to_owned(),
        "true".to_owned(),
    )]))))
    .build();
    let err = dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "a taken output id must be invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains("is already a committed segment"),
        "unexpected error: {err}"
    );

    dataset.checkout_latest().await.unwrap();
    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert!(
        after.iter().any(|segment| segment.uuid == shared),
        "the first index's published segment must survive"
    );
}

/// Imported shallow-clone segments live under the base dataset's index
/// directory, so a plan or merge resolving every UUID under the current
/// dataset would be non-executable for exactly those segments.
#[tokio::test]
async fn test_index_merge_sources_are_base_aware() {
    let test_dir = tempfile::tempdir().unwrap();
    let base_uri = test_dir.path().join("base");
    let base_uri = base_uri.to_str().unwrap();
    let mut source = write_merge_test_dataset(base_uri, 2, false).await;
    let field_id = source.schema().field("vector").unwrap().id;

    let imported = write_vector_segment_metadata(
        &mut source,
        "vector_idx",
        field_id,
        Uuid::new_v4(),
        [0_u32],
        b"imported",
    )
    .await;
    source
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![segment_from_metadata(&imported)],
        )
        .await
        .unwrap();

    let clone_uri = test_dir.path().join("clone");
    let clone_uri = clone_uri.to_str().unwrap();
    let version = source.version().version;
    let mut cloned = source
        .shallow_clone(clone_uri, version, None)
        .await
        .unwrap();
    let cloned_imported = cloned
        .load_indices_by_name("vector_idx")
        .await
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    assert!(
        cloned_imported.base_id.is_some(),
        "a shallow clone must import the segment by reference, or this test proves nothing"
    );

    // A second segment built locally in the clone, so the plan mixes bases.
    let local = write_vector_segment_metadata(
        &mut cloned,
        "vector_idx",
        field_id,
        Uuid::new_v4(),
        [1_u32],
        b"local",
    )
    .await;
    cloned
        .commit_existing_index_segments("vector_idx", "vector", vec![segment_from_metadata(&local)])
        .await
        .unwrap();

    let plan = cloned
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let sources = &plan.tasks[0].sources;
    assert_eq!(sources.len(), 2);
    let imported_source = sources
        .iter()
        .find(|source| source.uuid == cloned_imported.uuid)
        .expect("the imported segment must be planned");
    let local_source = sources
        .iter()
        .find(|source| source.uuid == local.uuid)
        .expect("the locally built segment must be planned");
    assert_eq!(imported_source.base_id, cloned_imported.base_id);
    assert_eq!(local_source.base_id, None);
    // Object store paths are rooted differently from filesystem paths, so
    // compare the dataset directory each one resolves under.
    assert!(
        imported_source.path.contains("/base/_indices/"),
        "the imported segment must resolve under the base dataset, got {}",
        imported_source.path
    );
    assert!(
        local_source.path.contains("/clone/_indices/"),
        "the locally built segment must resolve under the clone, got {}",
        local_source.path
    );

    // The merge itself must read each shard from the directory the plan
    // recorded, not from the clone's index directory for both.
    let dirs = resolve_vector_source_dirs(&cloned, &[cloned_imported.clone(), local.clone()])
        .await
        .unwrap();
    assert_eq!(
        dirs.iter().map(Path::to_string).collect::<Vec<_>>(),
        vec![imported_source.path.clone(), local_source.path.clone()]
    );

    // And a worker validates those locations before writing anything.
    resolve_merge_sources(&cloned, &plan, &plan.tasks[0])
        .await
        .expect("base-aware sources must validate on the worker");
}

/// A mixed-base round must survive execute and commit end to end. The
/// commit reads every source's row ids through its base-aware directory,
/// and imported segments the round does not touch must survive it, which
/// drives the untouched overlap checks against live imported segments.
#[tokio::test]
async fn test_index_merge_mixed_base_sources_execute_and_commit() {
    use crate::index::vector::VectorIndexParams;
    use lance_datagen::{BatchCount, RowCount, array};
    use lance_index::vector::ivf::IvfBuildParams;

    let test_dir = tempfile::tempdir().unwrap();
    let base_uri = test_dir.path().join("base");
    let base_uri = base_uri.to_str().unwrap();
    let (mut source, base_segments) = write_committed_segment_fixture(base_uri, 3).await;

    let clone_uri = test_dir.path().join("clone");
    let clone_uri = clone_uri.to_str().unwrap();
    let version = source.version().version;
    source
        .shallow_clone(clone_uri, version, None)
        .await
        .unwrap();

    // A fourth fragment appended to the clone, indexed by a real segment
    // built locally, so the plan mixes imported and local sources.
    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<arrow_array::types::Float32Type>(8.into()),
        )
        .into_reader_rows(RowCount::from(10), BatchCount::from(1));
    let mut cloned = Dataset::write(
        reader,
        clone_uri,
        Some(WriteParams {
            max_rows_per_file: 10,
            max_rows_per_group: 10,
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // The same single zero centroid the fixture uses, so the locally
    // built shard stays merge compatible with the imported ones.
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0f32; 8]), 8).unwrap(),
    );
    let ivf_params = IvfBuildParams::try_with_centroids(1, centroids).unwrap();
    let params =
        VectorIndexParams::with_ivf_flat_params(lance_linalg::distance::MetricType::L2, ivf_params);
    // Building under `vector_idx` would be rejected because the clone
    // already imported that name. Only the built files are used, and the
    // commit below publishes them under the logical `vector_idx` name.
    let local = cloned
        .create_index_builder(&["vector"], IndexType::Vector, &params)
        .name("vector_idx_local".to_string())
        .fragments(vec![3])
        .execute_uncommitted()
        .await
        .unwrap();
    cloned
        .commit_existing_index_segments("vector_idx", "vector", vec![segment_from_metadata(&local)])
        .await
        .unwrap();

    // Bound the plan to the newest two segments so two imported segments
    // stay outside the round and must survive the commit untouched.
    let plan = cloned
        .plan_index_segment_merge("vector_idx", 2, Some(2))
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let sources = &plan.tasks[0].sources;
    assert_eq!(sources.len(), 2);
    let imported_source = sources
        .iter()
        .find(|source| source.uuid == base_segments[2].uuid)
        .expect("the newest base segment must be planned");
    assert!(
        imported_source.base_id.is_some(),
        "the newest base segment must be planned as an imported source"
    );
    let local_source = sources
        .iter()
        .find(|source| source.uuid == local.uuid)
        .expect("the locally built segment must be planned");
    assert_eq!(
        local_source.base_id, None,
        "the locally built segment must be planned as a local source"
    );

    let result = cloned.execute_index_merge_task(&plan, 0).await.unwrap();

    // The commit must read the imported source at the base-aware path the
    // plan recorded, so corrupting the auxiliary file there has to fail
    // the round. A commit that skipped imported sources would pass here.
    // The original bytes come back after, so the same plan and result
    // can then commit for real.
    let base_aux = Path::parse(&imported_source.path)
        .unwrap()
        .join(lance_index::INDEX_AUXILIARY_FILE_NAME);
    let genuine_bytes = cloned
        .storage(None)
        .await
        .unwrap()
        .read_one_all(&base_aux)
        .await
        .unwrap();
    cloned
        .storage(None)
        .await
        .unwrap()
        .put(&base_aux, b"garbage")
        .await
        .unwrap();
    let err = cloned
        .commit_index_merge_results(&plan, vec![result.clone()])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "an unreadable base-resident source must be invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains("has unreadable row ids")
            || err
                .to_string()
                .contains("has unreadable payload provenance"),
        "unexpected error: {err}"
    );
    cloned
        .storage(None)
        .await
        .unwrap()
        .put(&base_aux, genuine_bytes.as_ref())
        .await
        .unwrap();

    cloned
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap();

    let after = cloned.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(
        after.len(),
        3,
        "the merged segment replaces only its sources"
    );
    for untouched in &base_segments[..2] {
        assert!(
            after
                .iter()
                .any(|segment| segment.uuid == untouched.uuid && segment.base_id.is_some()),
            "imported segment {} outside the round must survive as imported",
            untouched.uuid
        );
    }
    // Publication copies the winning output to a coordinator-minted uuid,
    // so the committed segment is the one that is neither untouched source.
    let merged = after
        .iter()
        .find(|segment| {
            base_segments[..2]
                .iter()
                .all(|untouched| untouched.uuid != segment.uuid)
        })
        .expect("the merge output must be committed");
    assert_eq!(
        merged.base_id, None,
        "the merge output is local to the clone"
    );
    assert_eq!(
        merged
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![2, 3],
        "the merged segment must keep exactly its sources' coverage"
    );

    let query = Float32Array::from(vec![0.0f32; 8]);
    let batch = cloned
        .scan()
        .nearest("vector", &query, 5)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 5, "the merged index must answer queries");
}

/// A merge after tagged fragment reuse must not filter stored addresses against
/// the remapped live coverage: the merge copies raw pre-remap addresses, so that
/// filter drops every translated row. Until execution and admission remap before
/// filtering, such sources are rejected instead of publishing a lossy index.
#[tokio::test]
async fn test_merge_after_tagged_partition_is_rejected() {
    use crate::dataset::transaction::{RewriteGroup, Transaction};
    use crate::index::frag_reuse::frag_reuse_entry_appending;
    use crate::index::frag_reuse_reader::tests::prepare_partition;

    let dir = tempfile::tempdir().unwrap();
    let (mut dataset, _) =
        write_committed_segment_fixture_rows(dir.path().to_str().unwrap(), 4, false).await;
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::ReserveFragments { num_fragments: 2 },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    let dest_base_id = dataset.manifest.max_fragment_id().unwrap() - 1;
    let old_fragments = vec![dataset.fragments()[0].clone()];
    let (transition, new_fragments) = prepare_partition(&dataset, &[0], dest_base_id).await;
    let frag_reuse_index = Some(
        frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap(),
    );
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index,
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 2);
    let error = dataset
        .execute_index_merge_task(&plan, plan.tasks[0].task_id)
        .await
        .expect_err("tagged fragment-reuse sources must be rejected, not silently filtered");
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    assert!(
        error.to_string().contains("tagged fragment-reuse"),
        "unexpected error: {error}"
    );
}

/// A data overlay newer than a source cannot be refreshed under the distributed
/// byte fence. Publishing would stamp the oldest source version, and
/// `fast_search` would mask a row a newer source already indexed. Reject instead.
#[tokio::test]
async fn test_merge_after_stale_overlay_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let (mut dataset, _) =
        write_committed_segment_fixture_rows(dir.path().to_str().unwrap(), 4, false).await;

    // Replace a vector in the newest fragment after every source was indexed.
    let columns = dataset.schema().project(&["vector"]).unwrap();
    let replacements = dataset
        .take(&[0], columns.clone())
        .await
        .unwrap()
        .try_with_column(
            Field::new(lance_core::ROW_ADDR, DataType::UInt64, false),
            Arc::new(arrow_array::UInt64Array::from(vec![u64::from(
                lance_core::utils::address::RowAddress::new_from_parts(3, 0),
            )])),
        )
        .unwrap();
    let mut writer = dataset
        .get_fragment(3)
        .unwrap()
        .write_overlay(&columns)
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

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    let task = plan
        .tasks
        .iter()
        .find(|task| {
            task.sources
                .iter()
                .any(|source| source.fragment_ids.contains(&3))
        })
        .expect("some task must cover the overlaid fragment");
    let error = dataset
        .execute_index_merge_task(&plan, task.task_id)
        .await
        .expect_err("a merge that cannot refresh the stale overlay must be rejected");
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    assert!(
        error.to_string().contains("data overlay newer"),
        "unexpected error: {error}"
    );
}

#[tokio::test]
async fn test_commit_index_merge_results_rejects_forged_unit_norm_stats() {
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::vector::ivf::storage::IVF_VECTOR_NORM_STATS_KEY;
    use lance_index::{INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME};

    let test_dir = tempfile::tempdir().unwrap();
    let uri = test_dir.path().to_str().unwrap();
    let dim = 8usize;
    let rows_per_frag = 64usize;

    let make_batch = |scale: f32, id_offset: i32| {
        let mut vals = Vec::with_capacity(rows_per_frag * dim);
        for r in 0..rows_per_frag {
            let angle = (r as f32 + 1.0) * 0.05;
            let mut v = vec![0.0f32; dim];
            v[0] = angle.cos() * scale;
            v[1] = angle.sin() * scale;
            vals.extend_from_slice(&v);
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32).unwrap();
        let ids = Int32Array::from_iter_values(id_offset..(id_offset + rows_per_frag as i32));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                false,
            ),
        ]));
        RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(fsl)]).unwrap()
    };

    // Fragment 0: unit-norm vectors (norm = 1.0); Fragment 1: non-unit vectors (norm = 3.0).
    let b0 = make_batch(1.0, 0);
    let b1 = make_batch(3.0, rows_per_frag as i32);
    let schema = b0.schema();
    let reader = RecordBatchIterator::new(vec![Ok(b0), Ok(b1)], schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: rows_per_frag,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Shared unit-norm centroid.
    let mut centroid_vals = vec![0.0f32; dim];
    centroid_vals[0] = 1.0;
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(centroid_vals), dim as i32)
            .unwrap(),
    );
    let ivf_params = IvfBuildParams::try_with_centroids(1, centroids).unwrap();
    let dot_params = VectorIndexParams::with_ivf_flat_params(
        lance_linalg::distance::MetricType::Dot,
        ivf_params,
    );

    let seg0 = dataset
        .create_index_builder(&["vector"], IndexType::Vector, &dot_params)
        .name("vector_idx".to_string())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let seg1 = dataset
        .create_index_builder(&["vector"], IndexType::Vector, &dot_params)
        .name("vector_idx".to_string())
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("vector_idx", "vector", vec![seg0, seg1])
        .await
        .unwrap();

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let forged = dataset.execute_index_merge_task(&plan, 0).await.unwrap();

    // Tamper ONLY the `lance:ivf:vector_norm_stats` JSON value in-place (equal length)
    // on BOTH `index.idx` and `auxiliary.idx` to claim a false unit-norm Dot certificate
    // while keeping every row, payload, centroid, quantizer, and file size identical.
    let storage = dataset.storage(None).await.unwrap();
    let sched = lance_io::scheduler::ScanScheduler::new(
        storage.clone(),
        lance_io::scheduler::SchedulerConfig::max_bandwidth(&storage),
    );
    let fake_cert = format!(
        r#"{{"version":1,"min_norm":1.0,"max_norm":1.0,"count":{},"mean_norm":1.0,"m2_norm":0.0,"cv_norm":0.0,"mean_centroid_sim":0.95}}"#,
        rows_per_frag * 2
    );
    for fname in [INDEX_FILE_NAME, INDEX_AUXILIARY_FILE_NAME] {
        let path = dataset
            .indices_dir()
            .join(forged.output.uuid.to_string())
            .join(fname);
        let fh = sched
            .open_file(&path, &lance_io::utils::CachedFileSize::unknown())
            .await
            .unwrap();
        let meta = lance_file::reader::FileReader::read_all_metadata(&fh)
            .await
            .unwrap();
        let old_json = meta
            .file_schema
            .metadata
            .get(IVF_VECTOR_NORM_STATS_KEY)
            .expect("genuine Dot merge output must carry norm stats")
            .clone();
        assert!(fake_cert.len() <= old_json.len());
        let padded = format!(
            "{fake_cert}{}",
            " ".repeat(old_json.len() - fake_cert.len())
        );
        let mut bytes = storage
            .open(&path)
            .await
            .unwrap()
            .get_all()
            .await
            .unwrap()
            .to_vec();
        let needle = old_json.as_bytes();
        let repl = padded.as_bytes();
        let mut replaced = 0usize;
        let mut i = 0usize;
        while i + needle.len() <= bytes.len() {
            if &bytes[i..i + needle.len()] == needle {
                bytes[i..i + needle.len()].copy_from_slice(repl);
                replaced += 1;
                i += needle.len();
            } else {
                i += 1;
            }
        }
        assert!(replaced > 0);
        storage.put(&path, &bytes).await.unwrap();
    }

    let err = dataset
        .commit_index_merge_results(&plan, vec![forged])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "forged norm stats certificate must be rejected as invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains(IVF_VECTOR_NORM_STATS_KEY),
        "unexpected error: {err}"
    );
    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(after.len(), 2, "rejected merge must preserve both sources");
}

#[tokio::test]
async fn test_commit_index_merge_results_mixed_empty_and_unit_norm_dot_shards() {
    use crate::index::loading::DatasetIndexInternalExt;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::vector::ivf::IvfBuildParams;

    let test_dir = tempfile::tempdir().unwrap();
    let uri = test_dir.path().to_str().unwrap();
    let dim = 8usize;
    let rows_per_frag = 64usize;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            true,
        ),
    ]));

    // Fragment 0: all-null vectors (produces a 0-vector shard).
    let null_values = Arc::new(Float32Array::from(vec![0.0f32; rows_per_frag * dim]));
    let nulls = arrow_buffer::NullBuffer::new_null(rows_per_frag);
    let null_fsl = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        dim as i32,
        null_values,
        Some(nulls),
    )
    .unwrap();
    let b0 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..rows_per_frag as i32)),
            Arc::new(null_fsl),
        ],
    )
    .unwrap();

    // Fragment 1: unit-norm vectors (norm = 1.0) clustered near centroid (1, 0, ...)
    // so mean_centroid_sim > 0 and unit-norm Dot certification succeeds.
    let mut vals = Vec::with_capacity(rows_per_frag * dim);
    for r in 0..rows_per_frag {
        let angle = (r as f32 + 1.0) * 0.01;
        let mut v = vec![0.0f32; dim];
        v[0] = angle.cos();
        v[1] = angle.sin();
        vals.extend_from_slice(&v);
    }
    let unit_fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32).unwrap();
    let b1 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(
                rows_per_frag as i32..(2 * rows_per_frag) as i32,
            )),
            Arc::new(unit_fsl),
        ],
    )
    .unwrap();

    let reader = RecordBatchIterator::new(vec![Ok(b0), Ok(b1)], schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: rows_per_frag,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut centroid_vals = vec![0.0f32; dim];
    centroid_vals[0] = 1.0;
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(centroid_vals), dim as i32)
            .unwrap(),
    );
    let ivf_params = IvfBuildParams::try_with_centroids(1, centroids).unwrap();
    let dot_params = VectorIndexParams::with_ivf_flat_params(
        lance_linalg::distance::MetricType::Dot,
        ivf_params,
    );

    let seg0 = dataset
        .create_index_builder(&["vector"], IndexType::Vector, &dot_params)
        .name("vector_idx".to_string())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let seg1 = dataset
        .create_index_builder(&["vector"], IndexType::Vector, &dot_params)
        .name("vector_idx".to_string())
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    let seg1_uuid = seg1.uuid;
    dataset
        .commit_existing_index_segments("vector_idx", "vector", vec![seg0, seg1])
        .await
        .unwrap();

    let seg1_idx = dataset
        .open_vector_index("vector", &seg1_uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        seg1_idx.is_certified_unit_norm_dot(),
        "non-empty unit-norm Dot shard must be certified before merge"
    );

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let merged = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    dataset
        .commit_index_merge_results(&plan, vec![merged])
        .await
        .unwrap();

    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(after.len(), 1);
    let vidx = dataset
        .open_vector_index("vector", &after[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        vidx.is_certified_unit_norm_dot(),
        "merging an all-null empty shard with a certified unit-norm Dot shard must preserve certification"
    );
    assert_eq!(
        vidx.vector_norm_stats().and_then(|s| s.count),
        Some(rows_per_frag as u64)
    );
}

#[tokio::test]
async fn test_commit_index_merge_results_rejects_boundary_centroid_sim_promotion() {
    use lance_index::{
        INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME,
        vector::ivf::{
            IvfBuildParams,
            storage::{IVF_VECTOR_NORM_STATS_KEY, VectorNormStats},
        },
    };

    let test_dir = tempfile::tempdir().unwrap();
    let uri = test_dir.path().to_str().unwrap();
    let dim = 8usize;
    let rows_per_frag = 64usize;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            false,
        ),
    ]));

    // Unit-norm vectors strictly orthogonal to centroid (1, 0, ...) so true
    // `mean_centroid_sim == 0.0` (uncertified). Using (0.0, 0.5, sqrt(0.75), ...)
    // gives full-precision decimal floats in the serialized metadata JSON so an
    // equal-length in-place patch can perturb `mean_centroid_sim` to `1e-13`
    // while keeping every numeric field within `1e-12` of the genuine output.
    let make_batch = |frag_idx: usize| {
        let mut vals = Vec::with_capacity(rows_per_frag * dim);
        let y = 0.5f32;
        let z = 0.75f32.sqrt();
        for _ in 0..rows_per_frag {
            let mut v = vec![0.0f32; dim];
            v[1] = y;
            v[2] = z;
            vals.extend_from_slice(&v);
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32).unwrap();
        let start = (frag_idx * rows_per_frag) as i32;
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(
                    start..start + rows_per_frag as i32,
                )),
                Arc::new(fsl),
            ],
        )
        .unwrap()
    };

    let reader = RecordBatchIterator::new(vec![Ok(make_batch(0)), Ok(make_batch(1))], schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: rows_per_frag,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut centroid_vals = vec![0.0f32; dim];
    centroid_vals[0] = 1.0;
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(centroid_vals), dim as i32)
            .unwrap(),
    );
    let ivf_params = IvfBuildParams::try_with_centroids(1, centroids).unwrap();
    let dot_params = VectorIndexParams::with_ivf_flat_params(
        lance_linalg::distance::MetricType::Dot,
        ivf_params,
    );

    let seg0 = dataset
        .create_index_builder(&["vector"], IndexType::Vector, &dot_params)
        .name("vector_idx".to_string())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let seg1 = dataset
        .create_index_builder(&["vector"], IndexType::Vector, &dot_params)
        .name("vector_idx".to_string())
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("vector_idx", "vector", vec![seg0, seg1])
        .await
        .unwrap();

    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let forged = dataset.execute_index_merge_task(&plan, 0).await.unwrap();

    // Tamper `mean_centroid_sim` from `0.0` to `1e-13` (within `1e-12` numeric
    // tolerance, but crossing the strict `> 0.0` certification predicate) in both
    // `index.idx` and `auxiliary.idx`.
    let storage = dataset.storage(None).await.unwrap();
    let sched = lance_io::scheduler::ScanScheduler::new(
        storage.clone(),
        lance_io::scheduler::SchedulerConfig::max_bandwidth(&storage),
    );
    for fname in [INDEX_FILE_NAME, INDEX_AUXILIARY_FILE_NAME] {
        let path = dataset
            .indices_dir()
            .join(forged.output.uuid.to_string())
            .join(fname);
        let fh = sched
            .open_file(&path, &lance_io::utils::CachedFileSize::unknown())
            .await
            .unwrap();
        let meta = lance_file::reader::FileReader::read_all_metadata(&fh)
            .await
            .unwrap();
        let old_json = meta
            .file_schema
            .metadata
            .get(IVF_VECTOR_NORM_STATS_KEY)
            .expect("Dot merge output must carry norm stats")
            .clone();
        let old_stats: VectorNormStats = serde_json::from_str(&old_json).unwrap();
        assert_eq!(old_stats.mean_centroid_sim, Some(0.0));
        assert!(!old_stats.has_valid_unit_norm_dot_centroid_sim());

        let mut patched = old_stats.clone();
        patched.mean_norm = old_stats.mean_norm.map(|m| (m * 1e13).round() / 1e13);
        patched.mean_centroid_sim = Some(1e-13);
        assert!(patched.has_valid_unit_norm_dot_centroid_sim());
        assert!((patched.mean_norm.unwrap() - old_stats.mean_norm.unwrap()).abs() <= 1e-12);
        let fake_json = patched.to_metadata_json().unwrap();
        assert!(
            fake_json.len() <= old_json.len(),
            "fake_json ({}) must fit in old_json ({})",
            fake_json.len(),
            old_json.len()
        );
        let padded = format!(
            "{fake_json}{}",
            " ".repeat(old_json.len() - fake_json.len())
        );

        let mut bytes = storage
            .open(&path)
            .await
            .unwrap()
            .get_all()
            .await
            .unwrap()
            .to_vec();
        let needle = old_json.as_bytes();
        let repl = padded.as_bytes();
        let mut replaced = 0usize;
        let mut i = 0usize;
        while i + needle.len() <= bytes.len() {
            if &bytes[i..i + needle.len()] == needle {
                bytes[i..i + needle.len()].copy_from_slice(repl);
                replaced += 1;
                i += needle.len();
            } else {
                i += 1;
            }
        }
        assert!(replaced > 0);
        storage.put(&path, &bytes).await.unwrap();
    }

    let err = dataset
        .commit_index_merge_results(&plan, vec![forged])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "boundary centroid_sim promotion (0.0 -> 1e-13) must be rejected as invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains(IVF_VECTOR_NORM_STATS_KEY),
        "unexpected error: {err}"
    );
    let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(after.len(), 2, "rejected merge must preserve both sources");
}
