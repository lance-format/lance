// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::WriteParams;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::transaction::{UpdateMode, UpdatedFragmentOffsets};
use crate::index::segment::test_minor_version;
use crate::index::tests::support::ConcurrentWriter;
use crate::index::{CreateIndexBuilder, vector::VectorIndexParams};
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{
    Array, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator,
    UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use chrono::DateTime;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::utils::tempfile::TempStrDir;
use lance_core::{ROW_ID, utils::address::RowAddress};
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::bq::{RQBuildParams, RQRotationType};
use lance_index::vector::pq::{PQBuildParams, ProductQuantizer};
use lance_index::vector::quantizer::Quantization;
use lance_index::{IndexType, vector::ivf::IvfBuildParams};
use lance_linalg::distance::MetricType;
use lance_testing::datagen::generate_random_array;
use rstest::rstest;

const DIM: usize = 16;
const BASE: usize = 1024;
const SMALL: usize = 256;
const NAME: &str = "vector_idx";

fn batch(start: usize, rows: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                DIM as i32,
            ),
            false,
        ),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from_iter_values(
                (start..start + rows).map(|id| id as i32),
            )),
            Arc::new(
                FixedSizeListArray::try_new_from_values(
                    generate_random_array(rows * DIM),
                    DIM as i32,
                )
                .unwrap(),
            ),
        ],
    )
    .unwrap()
}

async fn append(dataset: &mut Dataset, start: usize, rows: usize) {
    let batch = batch(start, rows);
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
}

async fn fixture(uri: &str, stable: bool) -> Dataset {
    let params = VectorIndexParams::with_ivf_pq_params(
        MetricType::Cosine,
        IvfBuildParams::new(2),
        PQBuildParams {
            num_bits: 4,
            num_sub_vectors: 2,
            ..Default::default()
        },
    );
    fixture_with(uri, stable, &params).await
}

/// Three segments, one per fragment, each trained on its own fragment.
async fn fixture_with(uri: &str, stable: bool, params: &VectorIndexParams) -> Dataset {
    let first = batch(0, BASE);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(first.clone())], first.schema()),
        uri,
        Some(WriteParams {
            enable_stable_row_ids: stable,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.start_tracking_index_minor_versions().await.unwrap();
    append(&mut dataset, BASE, SMALL).await;
    append(&mut dataset, BASE + SMALL, SMALL).await;
    let mut segments = Vec::new();
    for fragment in 0..3 {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, params)
                .name(NAME.to_string())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments(NAME, "vector", segments)
        .await
        .unwrap();
    dataset = Dataset::open(uri).await.unwrap();
    let logical = dataset
        .open_logical_vector_index("vector", NAME)
        .await
        .unwrap();
    assert_eq!(
        vector_segment_compatibility(&logical.as_ivf().unwrap(), "fixture").unwrap(),
        VectorSegmentCompatibility::QueryCompatibleModelsDiffer
    );
    dataset
}

async fn segments(dataset: &Dataset) -> Vec<IndexMetadata> {
    dataset.load_indices_by_name(NAME).await.unwrap()
}

async fn model(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> (arrow::array::ArrayData, arrow::array::ArrayData) {
    let index = dataset
        .open_vector_index("vector", &segment.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let pq: ProductQuantizer = index.quantizer().try_into().unwrap();
    (
        index.ivf_model().centroids_array().unwrap().to_data(),
        pq.codebook.to_data(),
    )
}

fn files(uri: &str, uuid: Uuid) -> BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(format!("{uri}/_indices/{uuid}"))
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            (
                entry.file_name().to_string_lossy().into_owned(),
                std::fs::read(entry.path()).unwrap(),
            )
        })
        .collect()
}

/// Fast search excludes unindexed fallback. Full probing/refinement must return
/// every live indexed ID once, and the top ten must match brute force.
async fn assert_query(dataset: &Dataset, expected: usize) {
    let query = Float32Array::from(vec![0.2; DIM]);
    let mut scan = dataset.scan();
    scan.nearest("vector", &query, expected + 10)
        .unwrap()
        .distance_metric(MetricType::Cosine)
        .nprobes(2)
        .refine(1)
        .fast_search();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ANN"), "{plan}");
    let result = scan.try_into_batch().await.unwrap();
    assert_eq!(result.num_rows(), expected);
    let ids = result
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .iter()
        .copied()
        .collect::<HashSet<_>>();
    assert_eq!(ids.len(), expected);
    let mut exact = dataset.scan();
    exact
        .nearest("vector", &query, 10)
        .unwrap()
        .distance_metric(MetricType::Cosine)
        .use_index(false);
    let exact = exact.try_into_batch().await.unwrap();
    assert_eq!(
        result.column_by_name("id").unwrap().slice(0, 10).to_data(),
        exact.column_by_name("id").unwrap().to_data()
    );
}

async fn execute(dataset: &Dataset, plan: &OptimizeIndicesPlan) -> Vec<IndexSegmentResult> {
    // Drivers can send both stages across a serialization boundary.
    let plan: OptimizeIndicesPlan =
        serde_json::from_str(&serde_json::to_string(plan).unwrap()).unwrap();
    let mut built = Vec::new();
    for task in &plan.tasks {
        built.extend(task.execute(dataset).await.unwrap());
    }
    let mut results = Vec::new();
    for merge in &plan.merges {
        results.extend(merge.execute(dataset, &built).await.unwrap());
    }
    results
}

#[rstest]
#[case(false)]
#[case(true)]
#[tokio::test]
async fn bounded_consolidation_preserves_base_and_model(#[case] stable: bool) {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, stable).await;
    let old = segments(&dataset).await;
    let base_files = files(&dir, old[0].uuid);
    let target = model(&dataset, &old[2]).await;
    assert_ne!(model(&dataset, &old[1]).await, target);
    let options =
        OptimizeOptions::consolidate(2 * SMALL as u64).max_rows_per_task(Some(SMALL as u64));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), 2);
    assert_eq!(
        plan.tasks
            .iter()
            .flat_map(|task| &task.fragments)
            .copied()
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert!(
        plan.tasks
            .iter()
            .all(|task| !task.retrain && task.reference.uuid == old[2].uuid)
    );
    dataset.optimize_indices(&options).await.unwrap();
    let new = segments(&dataset).await;
    assert_eq!(new.len(), 2);
    assert_eq!(new[0], old[0]);
    assert_eq!(files(&dir, old[0].uuid), base_files);
    assert_eq!(model(&dataset, &new[1]).await, target);
    assert_query(&dataset, BASE + 2 * SMALL).await;
    append(&mut dataset, BASE + 2 * SMALL, 64).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::merge(2))
        .await
        .unwrap();
    let merged = segments(&dataset).await;
    assert_eq!(merged.len(), 2);
    assert_eq!(merged[0], old[0]);
    assert_eq!(model(&dataset, &merged[1]).await, target);
    assert_eq!(files(&dir, old[0].uuid), base_files);
    assert_query(&dataset, BASE + 2 * SMALL + 64).await;
}

#[rstest]
#[case::unchanged(false)]
#[case::rewritten(true)]
#[tokio::test]
async fn serialized_consolidation_of_v1_compacted_fragment(#[case] rewrite: bool) {
    let dir = TempStrDir::default();
    let first = batch(0, BASE);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(first.clone())], first.schema()),
        dir.as_str(),
        Some(WriteParams {
            enable_v2_manifest_paths: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some(NAME.into()),
            &VectorIndexParams::ivf_flat(2, MetricType::L2),
            false,
        )
        .await
        .unwrap();
    append(&mut dataset, BASE, SMALL).await;
    append(&mut dataset, BASE + SMALL, SMALL).await;
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 2 * SMALL,
            excluded_fragment_ids: vec![0],
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let compacted = dataset.fragment_bitmap().max().unwrap();
    let compacted_version = dataset.version_id();
    let expected = RoaringBitmap::from_iter([0, compacted]);
    assert!(compacted > 2);
    assert_eq!(dataset.fragment_bitmap().as_ref(), &expected);
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let options = OptimizeOptions::consolidate((BASE + 2 * SMALL) as u64);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert!(plan.tasks.is_empty());
    assert_eq!(plan.merges.len(), 1);
    append(&mut dataset, BASE + 2 * SMALL, 16).await;
    let checked_out = DatasetBuilder::from_uri(dir.as_str())
        .with_version(plan.read_version)
        .load()
        .await
        .unwrap();
    assert!(checked_out.manifest_location().e_tag.is_none());
    let worker = Dataset::open(dir.as_str()).await.unwrap();
    let results = execute(&worker, &plan).await;
    assert_eq!(results.len(), 1);
    assert!(results[0].segment.dataset_version < compacted_version);
    assert_eq!(results[0].segment.fragment_bitmap.as_ref(), Some(&expected));
    let payload = serde_json::to_vec(&results).unwrap();

    if rewrite {
        let mut fragment = dataset.get_fragment(compacted as usize).unwrap();
        let vectors = batch(BASE, 1);
        let schema = Arc::new(Schema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, false),
            vectors.schema().field(1).clone(),
        ]));
        let update = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(vec![u64::from(
                    RowAddress::new_from_parts(compacted, 0),
                )])),
                vectors.column(1).clone(),
            ],
        )
        .unwrap();
        let changed = fragment
            .update_columns_with_offsets(
                RecordBatchIterator::new(vec![Ok(update)], schema),
                ROW_ID,
                ROW_ID,
            )
            .await
            .unwrap();
        Dataset::commit(
            dir.as_str(),
            Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![changed.fragment],
                new_fragments: vec![],
                fields_modified: changed.fields_modified,
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: Some(UpdatedFragmentOffsets(HashMap::from([(
                    compacted as u64,
                    changed.matched_offsets,
                )]))),
            },
            Some(dataset.version_id()),
            None,
            None,
            Default::default(),
            true,
        )
        .await
        .unwrap();
    }

    let mut driver = Dataset::open(dir.as_str()).await.unwrap();
    let version = driver.version_id();
    let results = serde_json::from_slice(&payload).unwrap();
    let committed = commit_optimize_indices(&mut driver, results, &options).await;
    if rewrite {
        let error = committed.unwrap_err();
        assert!(
            error.to_string().contains("replan before committing"),
            "{error}"
        );
        assert_eq!(
            Dataset::open(dir.as_str()).await.unwrap().version_id(),
            version
        );
        return;
    }
    committed.unwrap();
    let driver = Dataset::open(dir.as_str()).await.unwrap();
    let merged = segments(&driver).await;
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].fragment_bitmap.as_ref(), Some(&expected));
    let mut scan = driver.scan();
    let query = Float32Array::from(vec![0.2; DIM]);
    scan.nearest("vector", &query, BASE + 2 * SMALL + 16)
        .unwrap()
        .nprobes(2)
        .fast_search();
    let indexed = scan.try_into_batch().await.unwrap();
    let mut ids = indexed["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    assert_eq!(ids, (0..(BASE + 2 * SMALL) as i32).collect::<Vec<_>>());
}

#[tokio::test]
async fn budget_and_backlog_are_respected() {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, false).await;
    let old = segments(&dataset).await;
    let version = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::consolidate(2 * SMALL as u64 - 1))
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, version);
    append(&mut dataset, BASE + 2 * SMALL, 4096).await;
    let options = OptimizeOptions::consolidate(2 * SMALL as u64);
    dataset.optimize_indices(&options).await.unwrap();
    assert_eq!(segments(&dataset).await[0], old[0]);
    assert_eq!(
        dataset
            .unindexed_fragments(NAME)
            .await
            .unwrap()
            .iter()
            .map(|fragment| fragment.id)
            .collect::<Vec<_>>(),
        vec![3]
    );
    let bounded_dir = TempStrDir::default();
    let error = plan_optimize_indices(
        &fixture(&bounded_dir, false).await,
        &options.clone().max_rows_per_task(Some(1)),
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("exceeds max_rows_per_task"));
    for invalid in [
        OptimizeOptions::consolidate(0),
        options.clone().num_indices_to_merge(Some(2)),
        options.clone().max_rows_per_segment(Some(512)),
        options.with_partition_rebalancing(),
    ] {
        assert!(plan_optimize_indices(&dataset, &invalid).await.is_err());
    }
}

#[rstest]
#[case::local(OptimizeOptions::consolidate(576), false)]
#[case::shallow_clone(OptimizeOptions::consolidate(576), true)]
#[case::split_merge(OptimizeOptions::merge(2).max_rows_per_task(Some(256)), true)]
#[tokio::test]
async fn shared_model_merge_needs_no_build_tasks(
    #[case] options: OptimizeOptions,
    #[case] shallow: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, false).await;
    dataset
        .optimize_indices(&OptimizeOptions::consolidate(512))
        .await
        .unwrap();
    let clone_dir = TempStrDir::default();
    if shallow {
        dataset = dataset
            .shallow_clone(clone_dir.as_str(), dataset.version_id(), None)
            .await
            .unwrap();
    }
    append(&mut dataset, BASE + 2 * SMALL, 64).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert!(plan.tasks.is_empty());
    assert_eq!(plan.merges.len(), 1);
    assert_eq!(plan.merges[0].old_segments.len(), 2);
    let old = &plan.merges[0].old_segments;
    assert_eq!(old[0].base_id.is_some(), shallow);
    assert_eq!(old[1].base_id, None);
    let before = files(&dir, old[0].uuid);
    dataset.optimize_indices(&options).await.unwrap();
    assert_eq!(files(&dir, old[0].uuid), before);
    let committed = segments(&dataset).await;
    assert_eq!(committed.len(), 2);
    assert_eq!(committed[1].base_id, None);
    assert!(old.iter().all(|s| s.uuid != committed[1].uuid));
    assert_query(&dataset, BASE + 2 * SMALL + 64).await;
}

#[tokio::test]
async fn incomplete_or_duplicate_results_cannot_replace_sources() {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, false).await;
    let options = OptimizeOptions::consolidate(512).max_rows_per_task(Some(256));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let first = plan.tasks[0].execute(&dataset).await.unwrap().unwrap();
    let partial = plan.merges[0]
        .execute(&dataset, &[first])
        .await
        .unwrap()
        .unwrap();
    let before = segments(&dataset).await;
    let error = commit_optimize_indices(&mut dataset, vec![partial], &options)
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("every surviving source fragment")
    );
    assert_eq!(segments(&dataset).await, before);
    let results = execute(&dataset, &plan).await;
    let error = commit_optimize_indices(
        &mut dataset,
        vec![results[0].clone(), results[0].clone()],
        &options,
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("replace a source twice"));
    assert_eq!(segments(&dataset).await, before);
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    assert_query(&dataset, BASE + 2 * SMALL).await;
}

#[rstest]
#[case(false)]
#[case(true)]
#[tokio::test]
async fn concurrent_delete_and_append_reuses_staged_output(#[case] stable: bool) {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, stable).await;
    let old = segments(&dataset).await;
    let base_files = files(&dir, old[0].uuid);
    let options = OptimizeOptions::consolidate(512).max_rows_per_task(Some(256));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let results = execute(&dataset, &plan).await;
    let uuid = results[0].segment.uuid;
    let staged_files = files(&dir, uuid);
    let mut concurrent = dataset.clone();
    concurrent
        .delete(&format!("id >= {}", BASE + SMALL))
        .await
        .unwrap();
    concurrent
        .delete(&format!("id >= {BASE} AND id < {}", BASE + 16))
        .await
        .unwrap();
    append(&mut concurrent, BASE + 2 * SMALL, 64).await;
    concurrent
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    // Compare persisted metadata: manifest serialization rounds creation times
    // to milliseconds, whereas the writer retains the original timestamp.
    concurrent = Dataset::open(dir.as_str()).await.unwrap();
    let appended = segments(&concurrent).await.last().unwrap().clone();
    let append_files = files(&dir, appended.uuid);
    assert!(
        commit_optimize_indices(&mut dataset, results.clone(), &options)
            .await
            .is_err()
    );
    dataset = Dataset::open(dir.as_str()).await.unwrap();
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    let committed = segments(&dataset).await;
    assert!(committed.iter().any(|segment| segment.uuid == uuid
        && segment.fragment_bitmap == Some(RoaringBitmap::from_iter([1]))));
    assert!(committed.contains(&appended));
    assert!(committed.contains(&old[0]));
    assert_eq!(files(&dir, uuid), staged_files);
    assert_eq!(files(&dir, old[0].uuid), base_files);
    assert_eq!(files(&dir, appended.uuid), append_files);
    assert_query(&dataset, BASE + SMALL - 16 + 64).await;
    append(&mut dataset, BASE + 2 * SMALL + 64, 32).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::merge(2))
        .await
        .unwrap();
    assert_query(&dataset, BASE + SMALL - 16 + 96).await;
}

#[tokio::test]
async fn commit_with_mixed_precision() {
    const ROWS: usize = 64;
    // Share manifest bytes across independent sessions and avoid the
    // platform-dependent ETags of local file commits.
    const URI: &str = "shared-memory://consolidation-timestamp-precision/";
    let first = batch(0, ROWS);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(first.clone())], first.schema()),
        URI,
        None,
    )
    .await
    .unwrap();
    append(&mut dataset, ROWS, ROWS).await;

    let params = VectorIndexParams::ivf_flat(1, MetricType::L2);
    let created_at = DateTime::from_timestamp(1_700_000_000, 123_456_789).unwrap();
    let mut sources = Vec::new();
    for fragment in 0..2 {
        let mut segment =
            CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                .name(NAME.to_string())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap();
        segment.created_at = Some(created_at);
        sources.push(segment);
    }
    // Commit the supplied timestamp so the cache retains a known sub-millisecond value.
    let transaction = TransactionBuilder::new(
        dataset.version_id(),
        Operation::CreateIndex {
            new_indices: sources,
            removed_indices: vec![],
        },
    )
    .build();
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();

    let options = OptimizeOptions::consolidate(2 * ROWS as u64);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let results = execute(&dataset, &plan).await;
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].replaces.len(), 2);
    let output = results[0].segment.uuid;

    let mut concurrent = Dataset::open(URI).await.unwrap();
    append(&mut concurrent, 2 * ROWS, ROWS).await;
    dataset.checkout_latest().await.unwrap();
    let planned = dataset.checkout_version(plan.read_version).await.unwrap();
    let cached_segments = segments(&planned).await;
    let persisted_segments = segments(&dataset).await;
    assert_eq!(cached_segments.len(), 2);
    assert_eq!(persisted_segments.len(), 2);
    let persisted_created_at = DateTime::from_timestamp_millis(created_at.timestamp_millis());
    for cached in &cached_segments {
        let persisted = persisted_segments
            .iter()
            .find(|segment| segment.uuid == cached.uuid)
            .expect("append preserves the source segment");
        assert_eq!(cached.created_at, Some(created_at));
        assert_eq!(persisted.created_at, persisted_created_at);
        let mut expected = cached.clone();
        expected.created_at = persisted_created_at;
        assert_eq!(&expected, persisted);
    }

    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), concurrent.version_id() + 1);
    let committed = segments(&dataset).await;
    assert_eq!(committed.len(), 1);
    assert_eq!(committed[0].uuid, output);
    assert_eq!(
        committed[0].fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 1]))
    );

    let query = first["vector"].as_fixed_size_list().value(0);
    let mut scan = dataset.scan();
    scan.nearest("vector", query.as_ref(), 1)
        .unwrap()
        .fast_search();
    let result = scan.try_into_batch().await.unwrap();
    assert_eq!(result["id"].as_primitive::<Int32Type>().values(), &[0]);
}

#[tokio::test]
async fn concurrent_source_replacement_requires_replanning() {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, false).await;
    let options = OptimizeOptions::consolidate(512);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let results = execute(&dataset, &plan).await;
    dataset.optimize_indices(&options).await.unwrap();
    let committed = segments(&dataset).await;
    let error = commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("was replaced; replan"));
    assert_eq!(segments(&dataset).await, committed);
    assert_query(&dataset, BASE + 2 * SMALL).await;
}

#[tokio::test]
async fn budget_counts_retired_index_entries() {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, false).await;
    append(&mut dataset, BASE + 2 * SMALL, 64).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::merge(2))
        .await
        .unwrap();
    // The tail still physically contains 320 entries, although deleting its
    // first fragment leaves only 64 live rows. The preceding segment has 256.
    dataset
        .delete(&format!(
            "id >= {} AND id < {}",
            BASE + SMALL,
            BASE + 2 * SMALL
        ))
        .await
        .unwrap();
    let before = segments(&dataset).await;
    let version = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::consolidate(320))
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, version);
    assert_eq!(segments(&dataset).await, before);
    dataset
        .optimize_indices(&OptimizeOptions::consolidate(576))
        .await
        .unwrap();
    assert_eq!(segments(&dataset).await.len(), 2);
    assert_query(&dataset, BASE + SMALL + 64).await;
}

#[tokio::test]
async fn fully_deleted_output_needs_no_commit() {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, false).await;
    let options = OptimizeOptions::consolidate(512);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let results = execute(&dataset, &plan).await;
    dataset.delete(&format!("id >= {BASE}")).await.unwrap();
    append(&mut dataset, BASE + 2 * SMALL, 64).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let before = segments(&dataset).await;
    let version = dataset.manifest.version;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, version);
    assert_eq!(segments(&dataset).await, before);
    assert_query(&dataset, BASE + 64).await;
}

#[rstest]
#[case(false, false)]
#[case(true, false)]
#[case(false, true)]
#[case(true, true)]
#[tokio::test]
async fn restored_source_rows_require_replanning(
    #[case] stable: bool,
    #[case] delete_different_rows: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, stable).await;
    let before_delete = dataset.manifest.version;
    dataset
        .delete(&format!("id >= {BASE} AND id < {}", BASE + SMALL / 2))
        .await
        .unwrap();
    let options = OptimizeOptions::consolidate(512);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert!(!plan.tasks.is_empty());
    let results = execute(&dataset, &plan).await;
    let mut restored = dataset.checkout_version(before_delete).await.unwrap();
    restored.restore().await.unwrap();
    dataset = Dataset::open(dir.as_str()).await.unwrap();
    let expected = if delete_different_rows {
        // The deletion count is unchanged, but the omitted rows are live again.
        dataset
            .delete(&format!(
                "id >= {} AND id < {}",
                BASE + SMALL / 2,
                BASE + SMALL
            ))
            .await
            .unwrap();
        BASE + 2 * SMALL - SMALL / 2
    } else {
        BASE + 2 * SMALL
    };
    assert_query(&dataset, expected).await;
    let version = dataset.manifest.version;
    let before = segments(&dataset).await;
    let error = commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("has restored rows; replan"));
    dataset = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(dataset.manifest.version, version);
    assert_eq!(segments(&dataset).await, before);
    assert_eq!(dataset.count_rows(None).await.unwrap(), expected);
    assert_query(&dataset, expected).await;
    dataset.optimize_indices(&options).await.unwrap();
    assert_eq!(segments(&dataset).await.len(), 2);
    assert_query(&dataset, expected).await;
}

#[rstest]
#[case(false)]
#[case(true)]
#[tokio::test]
async fn additional_deletions_reuse_staged_output(#[case] stable: bool) {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, stable).await;
    dataset.delete(&format!("id = {BASE}")).await.unwrap();
    let options = OptimizeOptions::consolidate(512);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let results = execute(&dataset, &plan).await;
    let uuid = results[0].segment.uuid;
    let staged_files = files(&dir, uuid);
    dataset.delete(&format!("id = {}", BASE + 1)).await.unwrap();
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    assert!(
        segments(&dataset)
            .await
            .iter()
            .any(|segment| segment.uuid == uuid)
    );
    assert_eq!(files(&dir, uuid), staged_files);
    assert_query(&dataset, BASE + 2 * SMALL - 2).await;
}

async fn indexed_rows(dataset: &Dataset, segment: &IndexMetadata) -> u64 {
    dataset
        .open_vector_index("vector", &segment.uuid, &NoOpMetricsCollector)
        .await
        .unwrap()
        .num_rows()
}

fn select(segments: &[&IndexMetadata]) -> OptimizeOptions {
    OptimizeOptions::consolidate_selected(
        NAME,
        segments.iter().map(|segment| segment.uuid).collect(),
    )
}

#[rstest]
#[case(false)]
#[case(true)]
#[tokio::test]
async fn selected_segments_with_different_models_are_retrained(#[case] stable: bool) {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, stable).await;
    let old = segments(&dataset).await;
    let newest_files = files(&dir, old[2].uuid);
    dataset
        .delete(&format!("id < {} OR id = {BASE}", BASE / 2))
        .await
        .unwrap();
    let live = (BASE / 2 + SMALL - 1) as u64;
    // The old segments still hold entries for the deleted rows.
    assert_eq!(
        indexed_rows(&dataset, &old[0]).await + indexed_rows(&dataset, &old[1]).await,
        (BASE + SMALL) as u64
    );

    let mut models = Vec::new();
    for segment in &old {
        models.push(model(&dataset, segment).await);
    }
    assert_ne!(models[0], models[1]);
    let options = select(&[&old[0], &old[1]]);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.merges.len(), 1);
    assert_eq!(plan.merges[0].replaces, vec![old[0].uuid, old[1].uuid]);
    let trained = plan.tasks[0].reference.uuid;
    assert!(plan.tasks.iter().all(|task| task.reference.uuid == trained));
    assert!(old.iter().all(|segment| segment.uuid != trained));
    dataset.optimize_indices(&options).await.unwrap();

    let new = segments(&dataset).await;
    assert_eq!(new.len(), 2);
    assert_eq!(new[0], old[2]);
    assert_eq!(files(&dir, old[2].uuid), newest_files);
    assert_eq!(indexed_rows(&dataset, &new[1]).await, live);
    let retrained = model(&dataset, &new[1]).await;
    assert!(models.iter().all(|source| *source != retrained));
    // Sized from the selected rows, not copied from a source's two partitions.
    let index = dataset
        .open_vector_index("vector", &new[1].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(index.ivf_model().num_partitions(), 1);
    assert_query(&dataset, live as usize + SMALL).await;
}

#[tokio::test]
async fn a_retrained_rq_selection_keeps_the_shared_rotation() {
    let dir = TempStrDir::default();
    let shared = RabitQuantizer::new_with_rotation::<arrow_array::types::Float32Type>(
        RQBuildParams::default().num_bits,
        DIM as i32,
        RQRotationType::default(),
    )
    .metadata(None);
    let params = VectorIndexParams::with_ivf_rq_params(
        MetricType::Cosine,
        IvfBuildParams::new(2),
        RQBuildParams {
            rotation: Some(shared.clone()),
            ..Default::default()
        },
    );
    let mut dataset = fixture_with(&dir, false, &params).await;
    let rotation = async |dataset: &Dataset, segment: &IndexMetadata| {
        let index = dataset
            .open_vector_index("vector", &segment.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let quantizer: RabitQuantizer = index.quantizer().try_into().unwrap();
        let metadata = quantizer.metadata_ref();
        (
            metadata.fast_rotation_signs.clone(),
            metadata.rotate_mat.as_ref().map(|matrix| matrix.to_data()),
            index.ivf_model().centroids_array().unwrap().to_data(),
        )
    };
    let expected = (
        shared.fast_rotation_signs.clone(),
        shared.rotate_mat.as_ref().map(|matrix| matrix.to_data()),
    );
    let old = segments(&dataset).await;
    let source = rotation(&dataset, &old[1]).await;
    assert_eq!((source.0.clone(), source.1.clone()), expected);

    dataset
        .optimize_indices(&select(&[&old[1], &old[2]]))
        .await
        .unwrap();
    let new = segments(&dataset).await;
    assert_eq!(new.len(), 2);
    let output = rotation(&dataset, &new[1]).await;
    // Retrained centroids, under the rotation every segment shares.
    assert_ne!(output.2, source.2);
    assert_eq!((output.0, output.1), expected);
    assert_query(&dataset, BASE + 2 * SMALL).await;
}

#[rstest]
#[case::local(false)]
#[case::shallow_clone(true)]
#[tokio::test]
async fn a_shared_model_selection_keeps_its_model(#[case] shallow: bool) {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, false).await;
    // An append is encoded under the newest model, so it shares old[2]'s.
    append(&mut dataset, BASE + 2 * SMALL, SMALL).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let clone_dir = TempStrDir::default();
    if shallow {
        dataset = dataset
            .shallow_clone(clone_dir.as_str(), dataset.version_id(), None)
            .await
            .unwrap();
    }
    let old = segments(&dataset).await;
    let appended = &old[3];
    assert_eq!(appended.base_id.is_some(), shallow);
    let shared = model(&dataset, &old[2]).await;
    assert_eq!(model(&dataset, appended).await, shared);

    let options = select(&[&old[2], appended]);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    // P4 M1 posting-preserving fast path for explicit shared-model selections
    // with zero deletions and combined max partition <= 400,000.
    assert!(plan.tasks.is_empty());
    assert_eq!(plan.merges.len(), 1);
    assert_eq!(
        plan.merges[0].old_segments,
        vec![old[2].clone(), appended.clone()]
    );
    dataset.optimize_indices(&options).await.unwrap();
    let new = segments(&dataset).await;
    assert_eq!(new.len(), 3);
    assert_eq!(new[..2], old[..2]);
    assert_eq!(new[2].base_id, None);
    assert_eq!(model(&dataset, &new[2]).await, shared);
    assert_query(&dataset, BASE + 3 * SMALL).await;
}

#[tokio::test]
async fn p4_refine_skew_capped_centroids_subsplits_within_k_max_and_p_max() {
    use arrow_array::{FixedSizeListArray, Float32Array};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_index::vector::kmeans::compute_partitions_arrow_array;
    use lance_linalg::distance::DistanceType;

    let dim = 4;
    // Initial 2 centroids: centroid 0 near (-10, 0, 0, 0), centroid 1 near (10, 0, 0, 0).
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![-10.0f32, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0]),
        dim as i32,
    )
    .unwrap();
    // 240 well-separated vectors around centroid 1 (> p_max=120) + 10 vectors around centroid 0.
    let mut vals = Vec::with_capacity(250 * dim);
    for i in 0..10 {
        vals.extend_from_slice(&[-10.0 + i as f32 * 0.01, 0.0, 0.0, 0.0]);
    }
    for i in 0..80 {
        vals.extend_from_slice(&[8.0 + i as f32 * 0.005, -5.0, 0.0, 0.0]);
    }
    for i in 0..80 {
        vals.extend_from_slice(&[10.0 + i as f32 * 0.005, 5.0, 0.0, 0.0]);
    }
    for i in 0..80 {
        vals.extend_from_slice(&[12.0 + i as f32 * 0.005, 0.0, 6.0, 0.0]);
    }
    let vectors =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32).unwrap();

    let refined =
        super::refine_skew_capped_centroids(&centroids, &vectors, DistanceType::L2, 120, 80, 4, 4)
            .await
            .expect("selective sub-split must succeed within k_max=4");
    assert!(refined.len() > 2 && refined.len() <= 4);

    let (assignments, _) =
        compute_partitions_arrow_array(&refined, &vectors, DistanceType::L2).unwrap();
    let mut counts = vec![0usize; refined.len()];
    for p in assignments.iter().flatten() {
        counts[*p as usize] += 1;
    }
    let max_count = counts.into_iter().max().unwrap_or(0);
    assert!(max_count <= 120, "max_count={max_count} exceeded p_max=120");
}

#[tokio::test]
async fn p4_refine_skew_capped_centroids_rejects_k_max_overflow_and_zero_variance() {
    use arrow_array::{FixedSizeListArray, Float32Array};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_linalg::distance::DistanceType;

    let dim = 4;
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![0.0f32, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0]),
        dim as i32,
    )
    .unwrap();

    // 1. K_max overflow: 300 distinct vectors with p_max=100, target_split=80 needs k_need=4,
    //    which exceeds k_max=2 (fail-closed).
    let mut distinct = Vec::with_capacity(300 * dim);
    for i in 0..300 {
        distinct.extend_from_slice(&[10.0 + i as f32 * 0.01, (i % 7) as f32, 0.0, 0.0]);
    }
    let distinct_arr =
        FixedSizeListArray::try_new_from_values(Float32Array::from(distinct), dim as i32).unwrap();
    let err = super::refine_skew_capped_centroids(
        &centroids,
        &distinct_arr,
        DistanceType::L2,
        100,
        80,
        2,
        4,
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("exceeds K_max"),
        "expected K_max fail-closed error, got: {err}"
    );

    // 2. Zero-variance duplicate vectors: 150 bit-identical vectors (> p_max=100) must fail closed.
    let mut dup = Vec::with_capacity(150 * dim);
    for _ in 0..150 {
        dup.extend_from_slice(&[10.0f32, 1.0, 2.0, 3.0]);
    }
    let dup_arr =
        FixedSizeListArray::try_new_from_values(Float32Array::from(dup), dim as i32).unwrap();
    let err =
        super::refine_skew_capped_centroids(&centroids, &dup_arr, DistanceType::L2, 100, 80, 4, 4)
            .await
            .unwrap_err();
    assert!(
        err.to_string().contains("zero-variance"),
        "expected zero-variance fail-closed error, got: {err}"
    );
}

#[tokio::test]
async fn p4_refine_skew_capped_centroids_cosine_float32_and_float16() {
    use arrow_array::{FixedSizeListArray, Float16Array, Float32Array};
    use half::f16;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_index::vector::kmeans::compute_partitions_arrow_array;
    use lance_linalg::distance::DistanceType;
    use lance_linalg::kernels::normalize_fsl;

    let dim = 4;
    // Two initial centroids in opposite hemispheres; 240 vectors spread across 3 angular clusters
    // in the +x hemisphere (so all land in partition 1 under Cosine before sub-splitting).
    let raw_centroids = vec![-1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let mut raw_vecs = Vec::with_capacity(250 * dim);
    for i in 0..10 {
        raw_vecs.extend_from_slice(&[-2.0, 0.05 * i as f32, 0.0, 0.0]);
    }
    for i in 0..80 {
        raw_vecs.extend_from_slice(&[2.0, 1.5 + 0.01 * i as f32, 0.1, 0.0]);
    }
    for i in 0..80 {
        raw_vecs.extend_from_slice(&[2.0, -1.5 - 0.01 * i as f32, 0.1, 0.0]);
    }
    for i in 0..80 {
        raw_vecs.extend_from_slice(&[2.0, 0.0, 2.0 + 0.01 * i as f32, 0.1]);
    }

    // Float32 Cosine
    let c32 = FixedSizeListArray::try_new_from_values(
        Float32Array::from(raw_centroids.clone()),
        dim as i32,
    )
    .unwrap();
    let v32 =
        FixedSizeListArray::try_new_from_values(Float32Array::from(raw_vecs.clone()), dim as i32)
            .unwrap();
    let ref32 =
        super::refine_skew_capped_centroids(&c32, &v32, DistanceType::Cosine, 120, 80, 6, 4)
            .await
            .expect("Cosine Float32 sub-split must succeed without panicking");
    assert!(ref32.len() > 2 && ref32.len() <= 6);
    let norm_v32 = normalize_fsl(&v32).unwrap();
    let (assign32, _) =
        compute_partitions_arrow_array(&ref32, &norm_v32, DistanceType::L2).unwrap();
    let mut counts32 = vec![0usize; ref32.len()];
    for p in assign32.iter().flatten() {
        counts32[*p as usize] += 1;
    }
    assert!(counts32.into_iter().max().unwrap_or(0) <= 120);

    // Float16 Cosine
    let c16 = FixedSizeListArray::try_new_from_values(
        Float16Array::from_iter_values(raw_centroids.iter().map(|&x| f16::from_f32(x))),
        dim as i32,
    )
    .unwrap();
    let v16 = FixedSizeListArray::try_new_from_values(
        Float16Array::from_iter_values(raw_vecs.iter().map(|&x| f16::from_f32(x))),
        dim as i32,
    )
    .unwrap();
    let ref16 =
        super::refine_skew_capped_centroids(&c16, &v16, DistanceType::Cosine, 120, 80, 6, 4)
            .await
            .expect("Cosine Float16 sub-split must succeed without panicking");
    assert!(ref16.len() > 2 && ref16.len() <= 6);
    let norm_v16 = normalize_fsl(&v16).unwrap();
    let (assign16, _) =
        compute_partitions_arrow_array(&ref16, &norm_v16, DistanceType::L2).unwrap();
    let mut counts16 = vec![0usize; ref16.len()];
    for p in assign16.iter().flatten() {
        counts16[*p as usize] += 1;
    }
    assert!(counts16.into_iter().max().unwrap_or(0) <= 120);

    // 4. Cosine with unnormalized stored centroids must match the IVF writer's
    //    exact assignment path (normalized input vectors vs stored centroids).
    //    With centroids (1,0) and (0,0.1), normalized (0.6,0.8) has L2^2=0.80
    //    to (1,0) vs 0.85 to (0,0.1), so all 120 vectors land in partition 0
    //    and MUST trigger a split even though normalized centroids would have
    //    split them 80/40.
    let unnorm_centroids =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0f32, 0.0, 0.0, 0.1]), 2)
            .unwrap();
    let mut skew_vals = Vec::with_capacity(120 * 2);
    for _ in 0..80 {
        skew_vals.extend_from_slice(&[1.0f32, 0.0]);
    }
    for _ in 0..40 {
        skew_vals.extend_from_slice(&[0.6f32, 0.8]);
    }
    let skew_vecs =
        FixedSizeListArray::try_new_from_values(Float32Array::from(skew_vals), 2).unwrap();
    let split_unnorm = refine_skew_capped_centroids(
        &unnorm_centroids,
        &skew_vecs,
        DistanceType::Cosine,
        100,
        60,
        6,
        4,
    )
    .await
    .expect("unnormalized stored cosine centroids must detect writer skew and split");
    assert!(
        split_unnorm.len() > 2,
        "expected unnormalized cosine centroids to trigger sub-split, got K={}",
        split_unnorm.len()
    );
    let norm_skew = normalize_fsl(&skew_vecs).unwrap();
    let (assign_unnorm, _) =
        compute_partitions_arrow_array(&split_unnorm, &norm_skew, DistanceType::L2).unwrap();
    let mut counts_unnorm = vec![0usize; split_unnorm.len()];
    for p in assign_unnorm.iter().flatten() {
        counts_unnorm[*p as usize] += 1;
    }
    assert!(counts_unnorm.into_iter().max().unwrap_or(0) <= 100);
}

#[tokio::test]
async fn p4_streaming_bounded_sample_and_ivf_rq_storage_backed_partition_counts() {
    use arrow_array::{FixedSizeListArray, Float32Array};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_index::vector::kmeans::compute_partitions_arrow_array;
    use lance_linalg::distance::DistanceType;

    // 1. Multi-batch streaming with tight `max_sample_vectors = 64` across 10 batches.
    let dim = 4;
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![-10.0f32, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0]),
        dim as i32,
    )
    .unwrap();
    let mut vals = Vec::with_capacity(300 * dim);
    for i in 0..100 {
        vals.extend_from_slice(&[8.0 + 0.002 * i as f32, -5.0, 0.0, 0.0]);
    }
    for i in 0..100 {
        vals.extend_from_slice(&[10.0 + 0.002 * i as f32, 5.0, 0.0, 0.0]);
    }
    for i in 0..100 {
        vals.extend_from_slice(&[12.0 + 0.002 * i as f32, 0.0, 6.0, 0.0]);
    }
    let all_vecs =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32).unwrap();
    let refined = super::refine_skew_capped_centroids_streaming(
        &centroids,
        DistanceType::L2,
        120,
        100,
        6,
        4,
        64,
        || {
            let all = all_vecs.clone();
            async move {
                let mut chunks = Vec::new();
                for start in (0..all.len()).step_by(30) {
                    chunks.push(Ok(all.slice(start, (all.len() - start).min(30))));
                }
                Ok(Box::pin(futures::stream::iter(chunks))
                    as futures::stream::BoxStream<
                        'static,
                        Result<FixedSizeListArray>,
                    >)
            }
        },
    )
    .await
    .expect("streaming bounded-sample sub-split must succeed");
    assert!(refined.len() > 2 && refined.len() <= 6);
    let (assign, _) =
        compute_partitions_arrow_array(&refined, &all_vecs, DistanceType::L2).unwrap();
    let mut counts = vec![0usize; refined.len()];
    for p in assign.iter().flatten() {
        counts[*p as usize] += 1;
    }
    assert!(counts.into_iter().max().unwrap_or(0) <= 120);

    // 2. Real IVF_RQ segments: `ivf_model().lengths` can be empty/zero while
    //    `ivf_partition_entry_counts()` reads real storage-backed partition postings!
    let dir = TempStrDir::default();
    let rq_params = VectorIndexParams::with_ivf_rq_params(
        MetricType::Cosine,
        IvfBuildParams::new(2),
        RQBuildParams::with_rotation_type(1, RQRotationType::Matrix),
    );
    let dataset = fixture_with(dir.as_str(), false, &rq_params).await;
    let segs = segments(&dataset).await;
    let mut pairs = Vec::new();
    for seg in &segs[..2] {
        let desc = probe_vector_segment_descriptor(
            &dataset,
            "vector",
            seg,
            Some(&SegmentRemappingPlan::Identity),
            OpenPurpose::Maintenance,
        )
        .await
        .unwrap();
        pairs.push((seg.clone(), desc));
    }
    let max_rows = super::combined_max_partition_rows(&pairs)
        .unwrap()
        .expect("IVF_RQ must expose storage-backed partition entry counts");
    assert!(
        max_rows > 0,
        "IVF_RQ combined_max_partition_rows must be strictly positive (got {max_rows})"
    );
}

#[tokio::test]
async fn a_selection_packs_its_output_and_splits_a_segment() {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, false).await;
    let old = segments(&dataset).await;
    dataset
        .optimize_indices(&select(&[&old[1], &old[2]]))
        .await
        .unwrap();
    let merged = segments(&dataset).await[1].clone();
    assert_eq!(indexed_rows(&dataset, &merged).await, 2 * SMALL as u64);
    let merged_model = model(&dataset, &merged).await;

    // One segment shares its own model, so splitting it keeps that model.
    let options = select(&[&merged]).max_rows_per_segment(Some(SMALL as u64));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.merges.len(), 2);
    dataset.optimize_indices(&options).await.unwrap();
    let new = segments(&dataset).await;
    assert_eq!(new.len(), 3);
    assert_eq!(new[0], old[0]);
    for output in &new[1..] {
        assert_eq!(indexed_rows(&dataset, output).await, SMALL as u64);
        assert_eq!(model(&dataset, output).await, merged_model);
    }
    assert_query(&dataset, BASE + 2 * SMALL).await;
}

#[tokio::test]
async fn deleted_rows_do_not_count_toward_the_segment_limit() {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, false).await;
    let old = segments(&dataset).await;
    let half = SMALL / 2;
    dataset
        .delete(&format!(
            "(id >= {BASE} AND id < {}) OR (id >= {} AND id < {})",
            BASE + half,
            BASE + SMALL,
            BASE + SMALL + half
        ))
        .await
        .unwrap();
    // Two fragments of SMALL physical rows hold SMALL live rows: one output.
    let options = select(&[&old[1], &old[2]]).max_rows_per_segment(Some(SMALL as u64));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.merges.len(), 1);
    dataset.optimize_indices(&options).await.unwrap();
    let new = segments(&dataset).await;
    assert_eq!(new.len(), 2);
    assert_eq!(indexed_rows(&dataset, &new[1]).await, SMALL as u64);
    assert_query(&dataset, BASE + SMALL).await;
}

#[tokio::test]
async fn a_fragment_larger_than_the_limits_is_an_output_of_its_own() {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, false).await;
    let old = segments(&dataset).await;
    let limit = Some(SMALL as u64 / 2);
    let options = select(&[&old[1], &old[2]])
        .max_rows_per_task(limit)
        .max_rows_per_segment(limit);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.merges.len(), 2);
    dataset.optimize_indices(&options).await.unwrap();
    let new = segments(&dataset).await;
    assert_eq!(new.len(), 3);
    for output in &new[1..] {
        assert_eq!(indexed_rows(&dataset, output).await, SMALL as u64);
    }
    assert_query(&dataset, BASE + 2 * SMALL).await;
}

#[tokio::test]
async fn a_selected_segment_already_removed_is_skipped() {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, false).await;
    let old = segments(&dataset).await;
    // Deleting all of a segment's rows removes the segment.
    dataset
        .delete(&format!("id >= {BASE} AND id < {}", BASE + SMALL))
        .await
        .unwrap();
    let plan = plan_optimize_indices(&dataset, &select(&[&old[1], &old[2]]))
        .await
        .unwrap();
    assert_eq!(plan.merges.len(), 1);
    assert_eq!(plan.merges[0].replaces, vec![old[2].uuid]);

    let plan = plan_optimize_indices(&dataset, &select(&[&old[1]]))
        .await
        .unwrap();
    assert!(plan.tasks.is_empty() && plan.merges.is_empty());
}

#[tokio::test]
async fn a_selection_commits_over_concurrent_deletes_and_appends() {
    let dir = TempStrDir::default();
    let dataset = fixture(&dir, false).await;
    let old = segments(&dataset).await;
    let options = select(&[&old[0], &old[1]]);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let results = execute(&dataset, &plan).await;
    let output = results[0].segment.uuid;

    let mut concurrent = dataset.clone();
    concurrent.delete("id < 16").await.unwrap();
    append(&mut concurrent, BASE + 2 * SMALL, 64).await;
    concurrent
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let mut dataset = Dataset::open(dir.as_str()).await.unwrap();
    let appended = segments(&dataset).await.last().unwrap().clone();
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();

    let committed = segments(&dataset).await;
    assert_eq!(committed.len(), 3);
    assert!(committed.contains(&old[2]) && committed.contains(&appended));
    assert!(committed.iter().any(|segment| segment.uuid == output
        && segment.fragment_bitmap == Some(RoaringBitmap::from_iter([0, 1]))));
    assert_query(&dataset, BASE + 2 * SMALL - 16 + 64).await;
}

#[tokio::test]
async fn invalid_selections_are_rejected() {
    let dir = TempStrDir::default();
    let dataset = fixture(&dir, false).await;
    let old = segments(&dataset).await;
    let mut unnamed = select(&[&old[0]]);
    unnamed.index_names = None;
    let mut budgeted = select(&[&old[0]]);
    budgeted.max_rows_to_consolidate = Some(4 * BASE as u64);
    for invalid in [
        unnamed,
        select(&[&old[0], &old[0]]),
        select(&[]),
        select(&[&old[0]]).index_names(vec![NAME.to_string(), "other".to_string()]),
        budgeted,
        select(&[&old[0]]).num_indices_to_merge(Some(1)),
        select(&[&old[0]]).max_rows_per_segment(Some(0)),
        OptimizeOptions::consolidate(BASE as u64).max_rows_per_segment(Some(SMALL as u64)),
    ] {
        let error = plan_optimize_indices(&dataset, &invalid).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    }
}

/// Each segment's recorded generation and whether statistics call it behind,
/// with the index's count of behind segments.
async fn format_statistics(dataset: &Dataset, current: u32) -> (Vec<(u32, bool)>, u64) {
    let statistics: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics(NAME).await.unwrap()).unwrap();
    let segments = statistics["segment_formats"]
        .as_array()
        .unwrap()
        .iter()
        .map(|format| {
            assert_eq!(format["current_minor_version"], current);
            (
                format["minor_version"].as_u64().unwrap() as u32,
                format["behind"].as_bool().unwrap(),
            )
        })
        .collect();
    (
        segments,
        statistics["num_segments_behind"].as_u64().unwrap(),
    )
}

#[rstest]
#[case(false)]
#[case(true)]
#[tokio::test]
async fn behind_segments_are_upgraded_within_the_budget(#[case] stable: bool) {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, stable).await;
    let old = segments(&dataset).await;
    let version = dataset.manifest.version;

    // Every segment is current, so there is nothing to do.
    assert_eq!(
        format_statistics(&dataset, 0).await,
        (vec![(0, false); 3], 0)
    );
    dataset
        .optimize_indices(&OptimizeOptions::upgrade(u64::MAX))
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, version);

    test_minor_version::set(1);
    assert_eq!(
        format_statistics(&dataset, 1).await,
        (vec![(0, true); 3], 3)
    );

    // A segment over the budget waits; a smaller, newer one goes ahead.
    let plan = plan_optimize_indices(&dataset, &OptimizeOptions::upgrade(SMALL as u64))
        .await
        .unwrap();
    assert_eq!(
        plan.merges
            .iter()
            .map(|merge| merge.replaces.clone())
            .collect::<Vec<_>>(),
        vec![vec![old[1].uuid]]
    );

    // The oldest segment uses the whole budget; the rest wait for a later pass.
    let options = OptimizeOptions::upgrade(BASE as u64);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(
        plan.merges
            .iter()
            .map(|merge| merge.replaces.clone())
            .collect::<Vec<_>>(),
        vec![vec![old[0].uuid]]
    );
    // Encoded against the model the segment already has.
    assert_eq!(
        plan.tasks
            .iter()
            .map(|task| task.reference.uuid)
            .collect::<Vec<_>>(),
        vec![old[0].uuid]
    );
    let model_before = model(&dataset, &old[0]).await;
    dataset.optimize_indices(&options).await.unwrap();
    let new = segments(&dataset).await;
    assert_eq!(new.len(), 3);
    assert!(old[1..].iter().all(|segment| new.contains(segment)));
    let upgraded = new
        .iter()
        .find(|segment| segment.fragment_bitmap == old[0].fragment_bitmap)
        .unwrap();
    assert_ne!(upgraded.uuid, old[0].uuid);
    assert_eq!(upgraded.minor_version, 1);
    assert_eq!(model(&dataset, upgraded).await, model_before);
    let (mut formats, behind) = format_statistics(&dataset, 1).await;
    formats.sort_unstable();
    assert_eq!(
        (formats, behind),
        (vec![(0, true), (0, true), (1, false)], 2)
    );
    // Writers that would drop minor versions can no longer commit.
    assert_ne!(
        dataset.manifest.writer_feature_flags
            & lance_table::feature_flags::FLAG_INDEX_MINOR_VERSIONS,
        0
    );
    assert_query(&dataset, BASE + 2 * SMALL).await;

    // Both small segments fit the next pass.
    dataset
        .optimize_indices(&OptimizeOptions::upgrade(2 * SMALL as u64))
        .await
        .unwrap();
    assert_eq!(
        format_statistics(&dataset, 1).await,
        (vec![(1, false); 3], 0)
    );
    assert_query(&dataset, BASE + 2 * SMALL).await;

    // Converged: a further pass commits nothing.
    let version = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::upgrade(u64::MAX))
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, version);
}

#[tokio::test]
async fn a_segment_records_the_generation_of_what_it_holds() {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, false).await;
    test_minor_version::set(1);
    let generations = async |dataset: &Dataset| {
        segments(dataset)
            .await
            .iter()
            .map(|segment| segment.minor_version)
            .collect::<Vec<_>>()
    };

    // Built from new rows by the current writer.
    append(&mut dataset, BASE + 2 * SMALL, SMALL).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(generations(&dataset).await, [0, 0, 0, 1]);

    // A direct merge copies an older segment's contents with the newer one's.
    let plan = plan_optimize_indices(&dataset, &OptimizeOptions::consolidate(2 * SMALL as u64))
        .await
        .unwrap();
    assert!(plan.tasks.is_empty());
    dataset
        .optimize_indices(&OptimizeOptions::consolidate(2 * SMALL as u64))
        .await
        .unwrap();
    assert_eq!(generations(&dataset).await, [0, 0, 0]);

    // Rebuilt from source rows.
    dataset
        .optimize_indices(&OptimizeOptions::retrain())
        .await
        .unwrap();
    assert_eq!(generations(&dataset).await, [1]);
    assert_query(&dataset, BASE + 3 * SMALL).await;
}

/// A rebuild can change the segment's details or version, and the generation
/// it records is the one of what it wrote, not of what it replaced.
#[tokio::test]
async fn a_rebuilt_segment_records_the_generation_of_its_own_output() {
    let dir = TempStrDir::default();
    let dataset = fixture(&dir, false).await;
    let template = segments(&dataset).await.remove(0);
    let output_version = template.index_version + 1;
    test_minor_version::set_for_version(output_version, 2);
    let results = |copied_minor_version| crate::index::append::IndexMergeResults {
        new_uuid: Uuid::new_v4(),
        removed_indices: Vec::new(),
        new_fragment_bitmap: RoaringBitmap::new(),
        new_dataset_version: dataset.manifest.version,
        new_index_version: output_version,
        new_index_details: template.index_details.as_deref().unwrap().clone(),
        files: Vec::new(),
        copied_minor_version,
    };
    assert_eq!(crate::index::current_minor_version(&template), Some(0));
    assert_eq!(results(None).into_metadata(&template).minor_version, 2);
    assert_eq!(results(Some(1)).into_metadata(&template).minor_version, 1);
}

#[tokio::test]
async fn an_upgrade_gives_an_oversized_fragment_its_own_task() {
    let dir = TempStrDir::default();
    let mut dataset = fixture(&dir, false).await;
    let old = segments(&dataset).await;
    test_minor_version::set(1);
    // The base segment's one fragment is larger than a task may read.
    let options = OptimizeOptions::upgrade(u64::MAX).max_rows_per_task(Some(SMALL as u64));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(
        plan.tasks
            .iter()
            .map(|task| (task.reference.uuid, task.fragments.clone()))
            .collect::<Vec<_>>(),
        vec![
            (old[0].uuid, vec![0]),
            (old[1].uuid, vec![1]),
            (old[2].uuid, vec![2])
        ]
    );
    dataset.optimize_indices(&options).await.unwrap();
    assert_eq!(format_statistics(&dataset, 1).await.1, 0);
    assert_query(&dataset, BASE + 2 * SMALL).await;
}

#[tokio::test]
async fn invalid_upgrades_are_rejected() {
    let dir = TempStrDir::default();
    let dataset = fixture(&dir, false).await;
    let selected = segments(&dataset).await[0].uuid;
    let mut with_selection = OptimizeOptions::consolidate_selected(NAME, vec![selected]);
    with_selection.max_rows_to_upgrade = Some(1);
    let mut with_budget = OptimizeOptions::upgrade(1);
    with_budget.max_rows_to_consolidate = Some(1);
    for options in [
        OptimizeOptions::upgrade(0),
        OptimizeOptions::upgrade(1).max_rows_per_segment(Some(1)),
        OptimizeOptions::upgrade(1).num_indices_to_merge(Some(1)),
        OptimizeOptions::upgrade(1).with_partition_rebalancing(),
        with_selection,
        with_budget,
    ] {
        let error = plan_optimize_indices(&dataset, &options).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    }
}

const SCALAR: &str = "scalar_idx";

fn scalar_batch(start: usize, rows: usize) -> RecordBatch {
    let ids = (start..start + rows).map(|id| id as i32);
    let labels = arrow_array::ListArray::from_iter_primitive::<Int32Type, _, _>(
        ids.clone()
            .map(|id| Some(vec![Some(id % 7), Some(id % 11)])),
    );
    let json = Field::new("json", DataType::Utf8, true).with_metadata(HashMap::from([(
        lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
        lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
    )]));
    let items = arrow_array::StructArray::from(vec![(
        Arc::new(Field::new("a", DataType::Int32, true)),
        Arc::new(Int32Array::from_iter_values(ids.clone().map(|id| id % 7))) as Arc<dyn Array>,
    )]);
    let items = arrow_array::ListArray::new(
        Arc::new(Field::new("item", items.data_type().clone(), true)),
        arrow_buffer::OffsetBuffer::from_lengths(vec![1; rows]),
        Arc::new(items),
        None,
    );
    let mut columns: Vec<(Field, Arc<dyn Array>)> = vec![
        (
            Field::new("id", DataType::Int32, true),
            Arc::new(Int32Array::from_iter_values(ids.clone())),
        ),
        (
            Field::new("items", items.data_type().clone(), true),
            Arc::new(items),
        ),
        (
            Field::new("text", DataType::Utf8, true),
            Arc::new(arrow_array::StringArray::from_iter_values(
                ids.clone()
                    .map(|id| format!("document number{id} group{}", id % 5)),
            )),
        ),
        (
            Field::new("labels", labels.data_type().clone(), true),
            Arc::new(labels),
        ),
        (
            json,
            Arc::new(arrow_array::StringArray::from_iter_values(
                ids.map(|id| format!(r#"{{"p": "group{}"}}"#, id % 5)),
            )),
        ),
    ];
    #[cfg(feature = "geo")]
    columns.push((
        crate::utils::test::geo::line_string_type().to_field("geometry", true),
        crate::utils::test::geo::line_strings(start as i32, rows as i32),
    ));
    let (fields, arrays): (Vec<_>, Vec<_>) = columns.into_iter().unzip();
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
}

/// How each scalar index type registered by this build is created in these
/// tests: its column, the type to ask for, and its parameters. `None` for a
/// type no test here builds, with the reason beside it.
fn scalar_case(
    plugin: &str,
) -> Option<(&'static str, IndexType, Box<dyn lance_index::IndexParams>)> {
    use lance_index::scalar::{BuiltinIndexType, InvertedIndexParams, ScalarIndexParams};
    let default = || Box::new(ScalarIndexParams::default()) as Box<dyn lance_index::IndexParams>;
    Some(match plugin.to_ascii_lowercase().as_str() {
        "btree" => ("id", IndexType::BTree, default()),
        "bitmap" => ("id", IndexType::Bitmap, default()),
        "zonemap" => ("id", IndexType::ZoneMap, default()),
        "bloomfilter" => ("id", IndexType::BloomFilter, default()),
        "ngram" => ("text", IndexType::NGram, default()),
        "labellist" => ("labels", IndexType::LabelList, default()),
        "fm" => ("text", IndexType::Fm, default()),
        "inverted" => (
            "text",
            IndexType::Inverted,
            Box::new(InvertedIndexParams::default()),
        ),
        "minhashlsh" => (
            "text",
            IndexType::MinHashLsh,
            Box::new(
                ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh)
                    .with_params(&serde_json::json!({"num_hashes": 32, "num_bands": 8})),
            ),
        ),
        "json" => (
            "json",
            IndexType::Scalar,
            Box::new(
                ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
                    "target_index_type": "btree",
                    "target_data_type": "Utf8",
                    "path": "p",
                })),
            ),
        ),
        "listelement" => (
            "items",
            IndexType::Scalar,
            Box::new(
                ScalarIndexParams::new("listelement".to_string())
                    .with_params(&serde_json::json!({"keys": ["a"]})),
            ),
        ),
        #[cfg(feature = "geo")]
        "rtree" => (
            "geometry",
            IndexType::RTree,
            Box::new(ScalarIndexParams::for_builtin(BuiltinIndexType::RTree)),
        ),
        #[cfg(not(feature = "geo"))]
        "rtree" => return None,
        "legacynobatchtest" => return None,
        other => panic!("index type '{other}' has no upgrade case: add one to scalar_case"),
    })
}

/// A segment's statistics are its plugin's: the format report sits beside
/// them, for a segment whose statistics are of any shape.
#[tokio::test]
async fn the_format_report_leaves_segment_statistics_alone() {
    let dir = TempStrDir::default();
    let mut dataset = scalar_fixture(&dir, false).await;
    let (column, index_type, params) = scalar_case("bitmap").unwrap();
    dataset
        .create_index(
            &[column],
            index_type,
            Some(SCALAR.to_string()),
            params.as_ref(),
            false,
        )
        .await
        .unwrap();
    let segment = dataset
        .load_indices_by_name(SCALAR)
        .await
        .unwrap()
        .remove(0);
    for payload in [
        serde_json::json!({"format": {"codec": "plugin-v2"}}),
        serde_json::json!(["rows", 8]),
    ] {
        let mut statistics = dataset
            .index_segment_statistics(SCALAR, &[segment.uuid])
            .await
            .unwrap();
        statistics[0].statistics = payload.clone();
        let aggregated: serde_json::Value = serde_json::from_str(
            &dataset
                .index_statistics_from_segments(SCALAR, statistics)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(aggregated["segments"][0], payload);
        assert_eq!(
            aggregated["segment_formats"][0],
            serde_json::json!({
                "uuid": segment.uuid.to_string(),
                "minor_version": 0,
                "current_minor_version": 0,
                "behind": false,
                "results_are_row_addrs": segment.results_are_row_addrs(),
            })
        );
    }
}

/// A new index type fails here until `scalar_case` says how it is upgraded.
#[tokio::test]
async fn every_registered_index_type_has_an_upgrade_case() {
    use crate::index::scalar::segment_merge::RowMergeKind;

    let mut dataset = scalar_fixture("memory://", false).await;
    for plugin in crate::index::scalar::SCALAR_INDEX_PLUGIN_REGISTRY.plugin_names() {
        let Some((column, index_type, params)) = scalar_case(plugin) else {
            continue;
        };
        let segment = CreateIndexBuilder::new(&mut dataset, &[column], index_type, params.as_ref())
            .name(plugin.to_string())
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        // Upgrade may split work only if the resulting segments can be merged.
        let can_execute = RowMergeKind::for_segment(&segment).is_some()
            || matches!(
                index_type,
                IndexType::Inverted | IndexType::ZoneMap | IndexType::BloomFilter
            );
        assert_eq!(
            segment_has_merge_primitive(&segment),
            can_execute,
            "{plugin}"
        );
    }
}

/// Two fragments of `SMALL / 2` rows.
async fn scalar_fixture(uri: &str, stable: bool) -> Dataset {
    let first = scalar_batch(0, SMALL);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(first.clone())], first.schema()),
        uri,
        Some(WriteParams {
            enable_stable_row_ids: stable,
            max_rows_per_file: SMALL / 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.start_tracking_index_minor_versions().await.unwrap();
    dataset
}

async fn scalar_statistics(dataset: &Dataset) -> serde_json::Value {
    serde_json::from_str(&dataset.index_statistics(SCALAR).await.unwrap()).unwrap()
}

/// An ordinary optimize records what it wrote: a merge copies the old
/// segment's contents, an NGram merge after a deferred remap rebuilds them.
#[rstest]
#[case::merged("id", IndexType::BTree, false, 0)]
#[case::rebuilt("text", IndexType::NGram, true, 1)]
#[tokio::test]
async fn an_optimize_records_whether_it_copied_or_rebuilt(
    #[case] column: &str,
    #[case] index_type: IndexType,
    #[case] compact: bool,
    #[case] generation: u32,
) {
    let dir = TempStrDir::default();
    let mut dataset = scalar_fixture(&dir, false).await;
    dataset
        .create_index(
            &[column],
            index_type,
            Some(SCALAR.to_string()),
            &lance_index::scalar::ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    if compact {
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
    }
    test_minor_version::set(1);
    let batch = scalar_batch(SMALL, SMALL);
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let segments = dataset.load_indices_by_name(SCALAR).await.unwrap();
    assert_eq!(
        segments
            .iter()
            .map(|segment| segment.minor_version)
            .collect::<Vec<_>>(),
        [generation]
    );
}

/// A segment merge records what it wrote: a copy of its sources keeps their
/// generation, a merge that builds from rows records the output's own.
#[rstest]
#[case::ngram_copied(IndexType::NGram, None, false, 0)]
#[case::ngram_rebuilt_after_compaction(IndexType::NGram, None, true, 1)]
#[case::fm_copied(IndexType::Fm, Some(serde_json::json!({"num_segments": 2})), false, 0)]
#[tokio::test]
async fn a_segment_merge_records_whether_it_copied_or_rebuilt(
    #[case] index_type: IndexType,
    #[case] params: Option<serde_json::Value>,
    #[case] compact: bool,
    #[case] generation: u32,
) {
    use lance_index::scalar::ScalarIndexParams;
    let dir = TempStrDir::default();
    let mut dataset = scalar_fixture(&dir, false).await;
    let mut index_params = ScalarIndexParams::default();
    if let Some(params) = &params {
        index_params = index_params.with_params(params);
    }
    dataset
        .create_index(
            &["text"],
            index_type,
            Some(SCALAR.to_string()),
            &index_params,
            false,
        )
        .await
        .unwrap();
    if compact {
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
    }
    test_minor_version::set(1);
    let sources = dataset.load_indices_by_name(SCALAR).await.unwrap();
    let merged = dataset
        .merge_existing_index_segments(sources)
        .await
        .unwrap();
    assert_eq!(merged.minor_version, generation);
}

/// A remap gives a segment a new UUID and keeps its layout, so it records
/// the generation again; an entry carried over as-is reads as unrecorded.
/// A segment staged by another writer keeps the minor version it was built
/// with when committed.
#[tokio::test]
async fn a_staged_segment_keeps_its_minor_version() {
    let dir = TempStrDir::default();
    let mut dataset = scalar_fixture(&dir, false).await;
    let params = lance_index::scalar::ScalarIndexParams::default();
    let mut staged = dataset
        .create_index_builder(&["id"], IndexType::BTree, &params)
        .name(SCALAR.to_string())
        .execute_uncommitted()
        .await
        .unwrap();
    staged.minor_version = 7;
    dataset
        .commit_existing_index_segments(SCALAR, "id", vec![staged])
        .await
        .unwrap();
    let committed = dataset.load_indices_by_name(SCALAR).await.unwrap();
    assert_eq!(committed[0].minor_version, 7);
}

/// A table records minor versions only once it opts in, and stays opted in.
#[tokio::test]
async fn minor_versions_are_recorded_only_after_opting_in() {
    use lance_table::feature_flags::{FLAG_INDEX_MINOR_VERSIONS, INDEX_MINOR_VERSIONS_KEY};
    let first = scalar_batch(0, SMALL);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(first.clone())], first.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    test_minor_version::set(1);
    let params = lance_index::scalar::ScalarIndexParams::default();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some(SCALAR.to_string()),
            &params,
            false,
        )
        .await
        .unwrap();
    let untracked = dataset.load_indices_by_name(SCALAR).await.unwrap();
    assert_eq!(untracked[0].minor_version, 0);
    assert_eq!(
        dataset.manifest.writer_feature_flags & FLAG_INDEX_MINOR_VERSIONS,
        0
    );
    // Nothing is behind on a table that does not track minor versions.
    assert_eq!(scalar_statistics(&dataset).await["num_segments_behind"], 0);
    let plan = plan_optimize_indices(&dataset, &OptimizeOptions::upgrade(SMALL as u64))
        .await
        .unwrap();
    assert!(plan.tasks.is_empty() && plan.merges.is_empty());

    dataset.start_tracking_index_minor_versions().await.unwrap();
    assert_eq!(scalar_statistics(&dataset).await["num_segments_behind"], 1);
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some(SCALAR.to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
    let tracked = dataset.load_indices_by_name(SCALAR).await.unwrap();
    assert_eq!(tracked[0].minor_version, 1);

    // Removing the config key does not stop tracking.
    dataset
        .update_config([(INDEX_MINOR_VERSIONS_KEY, None)])
        .await
        .unwrap();
    assert_ne!(
        dataset.manifest.writer_feature_flags & FLAG_INDEX_MINOR_VERSIONS,
        0
    );
    let kept = dataset.load_indices_by_name(SCALAR).await.unwrap();
    assert_eq!(kept[0].minor_version, 1);
}

#[rstest]
#[tokio::test]
async fn a_remapped_segment_keeps_its_generation(#[values(false, true)] deferred: bool) {
    let dir = TempStrDir::default();
    let mut dataset = scalar_fixture(&dir, false).await;
    test_minor_version::set(1);
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some(SCALAR.to_string()),
            &lance_index::scalar::ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let before = dataset.load_indices_by_name(SCALAR).await.unwrap();
    assert_eq!(before[0].minor_version, 1);

    crate::dataset::optimize::compact_files(
        &mut dataset,
        crate::dataset::optimize::CompactionOptions {
            defer_index_remap: deferred,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    if deferred {
        crate::dataset::optimize::remapping::remap_column_index(
            &mut dataset,
            &["id"],
            Some(SCALAR.to_string()),
        )
        .await
        .unwrap();
    }
    let after = dataset.load_indices_by_name(SCALAR).await.unwrap();
    assert_ne!(after[0].uuid, before[0].uuid);
    assert_eq!(after[0].minor_version, 1);
}

/// The generation `plugin` declares for a segment it builds, and that
/// segment's files with each one's columns and metadata keys.
async fn layout(plugin: &str) -> (u32, String) {
    use crate::dataset::index::LanceIndexStoreExt;
    use lance_index::scalar::{IndexStore, lance_format::LanceIndexStore};
    let dir = TempStrDir::default();
    let mut dataset = scalar_fixture(&dir, false).await;
    let (column, index_type, params) = scalar_case(plugin).unwrap();
    dataset
        .create_index(
            &[column],
            index_type,
            Some(SCALAR.to_string()),
            params.as_ref(),
            false,
        )
        .await
        .unwrap();
    let segment = dataset
        .load_indices_by_name(SCALAR)
        .await
        .unwrap()
        .remove(0);
    let store = LanceIndexStore::from_dataset_for_existing(&dataset, &segment)
        .await
        .unwrap();
    let mut files = Vec::new();
    for file in segment.files.as_ref().unwrap() {
        // Partition numbers vary from build to build.
        let mut entry = file.path.replace(|c: char| c.is_ascii_digit(), "N");
        if let Ok(reader) = store.open_index_file(&file.path).await {
            let schema = reader.schema();
            let columns = schema
                .fields
                .iter()
                .map(|field| format!("{}:{}", field.name, field.data_type()))
                .collect::<Vec<_>>();
            let mut keys = schema.metadata.keys().cloned().collect::<Vec<_>>();
            keys.sort_unstable();
            entry = format!("{entry}({})[{}]", columns.join(","), keys.join(","));
        }
        files.push(entry);
    }
    files.sort_unstable();
    (
        crate::index::segment::written_minor_version(&segment),
        files.join(" "),
    )
}

/// The layout each index type writes, by the generation it declares. A change
/// to what an index writes fails here: raise the type's
/// `current_minor_version` and record the new layout beside the new number.
/// Encodings inside a column are not seen here.
#[rstest]
#[case(
    "btree",
    0,
    "page_data.lance(values:Int32,ids:UInt64)[] page_lookup.lance(min:Int32,max:Int32,null_count:UInt32,page_idx:UInt32)[batch_size,range_partitioned]"
)]
#[case(
    "bitmap",
    0,
    "bitmap_page_lookup.lance(keys:Int32,bitmaps:Binary)[lance:index_stats]"
)]
#[case(
    "zonemap",
    0,
    "zonemap.lance(min:Int32,max:Int32,null_count:UInt32,nan_count:UInt32,negative_nan_count:UInt32,fragment_id:UInt64,zone_start:UInt64,zone_length:UInt64)[null_bitmap,rows_per_zone]"
)]
#[case(
    "bloomfilter",
    0,
    "bloomfilter.lance(fragment_id:UInt64,zone_start:UInt64,zone_length:UInt64,has_null:Boolean,bloom_filter_data:Binary)[bloomfilter_item,bloomfilter_probability,null_bitmap]"
)]
#[case(
    "ngram",
    0,
    "ngram_postings.lance(tokens:UInt32,posting_list:Binary)[]"
)]
#[case(
    "labellist",
    1,
    "bitmap_page_lookup.lance(keys:Int32,bitmaps:Binary)[lance:index_stats,lance:label_list_nulls,lance:label_list_nulls_exact]"
)]
#[case(
    "inverted",
    0,
    "metadata.lance(deleted_fragments:Binary)[format_version,params,partitions,posting_block_size,posting_tail_codec,token_set_format] part_N_docs.lance(_rowid:UInt64,_num_tokens:UInt32)[total_tokens] part_N_invert.lance(_posting:List(LargeBinary),_max_score:Float32,_length:UInt32,_impacts:List(LargeBinary))[format_version,posting_block_size,posting_tail_codec] part_N_tokens.lance(_token_fst_bytes:LargeBinary,_token_next_id:UInt32,_token_total_length:UInt64)[]"
)]
#[case(
    "fm",
    0,
    "part_N_fm.lance(node_id:UInt32,block_id:UInt32,words:LargeBinary,prefix_rank:UInt64,bit_len:UInt64)[alphabet_size,bwt_len,c_table,doc_start_positions,huffman_codes,num_bwt_nodes,num_sa_blocks,partition_fingerprint,row_ids,sa_sample_rate,sa_samples_len,total_wavelet_rows,tree_topology]"
)]
#[case(
    "minhashlsh",
    0,
    "bands.lance(band_key:UInt64,doc_id:UInt32)[minhash_lsh_details,minhash_lsh_index_version,minhash_lsh_num_docs,minhash_lsh_page_rows,minhash_lsh_page_table_buffer] signatures.lance(_rowaddr:UInt64,signature:FixedSizeList(32 x UInt16))[minhash_lsh_details,minhash_lsh_index_version]"
)]
#[case(
    "json",
    0,
    "page_data.lance(values:Utf8,ids:UInt64)[] page_lookup.lance(min:Utf8,max:Utf8,null_count:UInt32,page_idx:UInt32)[batch_size,range_partitioned]"
)]
#[tokio::test]
async fn an_index_layout_changes_only_with_its_generation(
    #[case] plugin: &str,
    #[case] generation: u32,
    #[case] expected: &str,
) {
    assert_eq!(layout(plugin).await, (generation, expected.to_string()));
}

#[rstest]
#[case::btree("btree", "id >= 100 AND id < 300")]
#[case::bitmap("bitmap", "id = 100")]
#[case::zonemap("zonemap", "id >= 100 AND id < 300")]
#[case::bloomfilter("bloomfilter", "id = 100")]
#[case::ngram("ngram", "contains(text, 'number10')")]
#[case::label_list("labellist", "array_has_any(labels, [3])")]
#[case::inverted("inverted", "")]
#[case::fm("fm", "contains(text, 'number10')")]
// These compare a scan the index does not serve.
#[case::minhash_lsh("minhashlsh", "id = 100")]
#[case::json("json", "id = 100")]
#[case::list_element("listelement", "id = 100")]
#[case::rtree("rtree", "id = 100")]
// A BTree segment from before details were recorded.
#[case::btree_without_details("btree-without-details", "id >= 100 AND id < 300")]
#[tokio::test]
async fn behind_scalar_segments_are_rebuilt(
    #[case] plugin: &str,
    #[case] filter: &str,
    #[values(false, true)] stable: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = scalar_fixture(&dir, stable).await;
    let without_details = plugin == "btree-without-details";
    if without_details && stable {
        // Such segments predate stable row ids.
        return;
    }
    let Some((column, index_type, params)) =
        scalar_case(if without_details { "btree" } else { plugin })
    else {
        return;
    };
    dataset
        .create_index(
            &[column],
            index_type,
            Some(SCALAR.to_string()),
            params.as_ref(),
            false,
        )
        .await
        .unwrap();
    let matches = async |dataset: &Dataset| {
        let mut scan = dataset.scan();
        if filter.is_empty() {
            scan.full_text_search(lance_index::scalar::FullTextSearchQuery::new(
                "group3".to_string(),
            ))
            .unwrap();
        } else {
            scan.filter(filter).unwrap();
        }
        scan.project(&["id"]).unwrap();
        let mut ids = scan
            .try_into_batch()
            .await
            .unwrap()
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int32Type>()
            .values()
            .to_vec();
        ids.sort_unstable();
        ids
    };

    if without_details {
        let mut indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        indices[0].index_details = None;
        crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, indices).await;
    }
    let base_minor = dataset.load_indices_by_name(SCALAR).await.unwrap()[0].minor_version;
    let next_minor = base_minor + 1;
    test_minor_version::set(next_minor);
    // A segment the current writer adds beside the old one.
    let batch = scalar_batch(SMALL, SMALL);
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let before = scalar_statistics(&dataset).await;
    assert_eq!(before["num_segments_behind"], 1);
    let old = dataset.load_indices_by_name(SCALAR).await.unwrap();
    assert_eq!(
        old.iter()
            .map(|segment| segment.minor_version)
            .collect::<Vec<_>>(),
        [base_minor, next_minor]
    );
    let expected = matches(&dataset).await;
    assert!(!expected.is_empty());

    // Only the old segment is rebuilt, over the fragments it covers.
    let options = OptimizeOptions::upgrade(SMALL as u64).index_names(vec![SCALAR.to_string()]);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), 1);
    assert_eq!(plan.tasks[0].fragments, [0, 1]);
    assert_eq!(plan.merges[0].replaces, [old[0].uuid]);
    dataset.optimize_indices(&options).await.unwrap();
    let new = dataset.load_indices_by_name(SCALAR).await.unwrap();
    let after = scalar_statistics(&dataset).await;
    assert_eq!(after["num_segments_behind"], 0);
    assert_eq!(new.len(), old.len());
    assert!(new.contains(&old[1]));
    assert!(
        new.iter()
            .all(|segment| segment.minor_version == next_minor)
    );
    assert_eq!(after["num_indexed_rows"], before["num_indexed_rows"]);
    assert_eq!(after["num_unindexed_rows"], 0);
    assert_eq!(matches(&dataset).await, expected);
}

#[rstest]
#[case::btree("btree")]
#[case::list_element("listelement")]
#[tokio::test]
async fn a_scalar_upgrade_splits_mergeable_segments(#[case] plugin: &str) {
    let dir = TempStrDir::default();
    let mut dataset = scalar_fixture(&dir, false).await;
    let (column, index_type, params) = scalar_case(plugin).unwrap();
    dataset
        .create_index(
            &[column],
            index_type,
            Some(SCALAR.to_string()),
            params.as_ref(),
            false,
        )
        .await
        .unwrap();
    test_minor_version::set(1);
    // Each task may read one of the segment's two fragments.
    let options = OptimizeOptions::upgrade(u64::MAX).max_rows_per_task(Some(SMALL as u64 / 2));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(
        plan.tasks
            .iter()
            .map(|task| task.fragments.clone())
            .collect::<Vec<_>>(),
        vec![vec![0], vec![1]]
    );
    dataset.optimize_indices(&options).await.unwrap();
    let statistics = scalar_statistics(&dataset).await;
    assert_eq!(statistics["num_segments"], 1);
    assert_eq!(statistics["num_segments_behind"], 0);
    assert_eq!(statistics["num_unindexed_rows"], 0);
    assert_eq!(
        dataset
            .count_rows(Some("id = 100".to_string()))
            .await
            .unwrap(),
        1
    );
}

/// A clone's segment in its source table is rebuilt into the clone.
#[tokio::test]
async fn a_segment_of_the_source_table_is_upgraded() {
    let dir = TempStrDir::default();
    let mut source = scalar_fixture(&format!("{}/source", dir.as_str()), false).await;
    source
        .create_index(
            &["id"],
            IndexType::BTree,
            Some(SCALAR.to_string()),
            &lance_index::scalar::ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let mut dataset = source
        .shallow_clone(
            &format!("{}/clone", dir.as_str()),
            source.version_id(),
            None,
        )
        .await
        .unwrap();
    let old = dataset.load_indices_by_name(SCALAR).await.unwrap();
    assert!(old[0].base_id.is_some());
    test_minor_version::set(1);
    dataset
        .optimize_indices(&OptimizeOptions::upgrade(u64::MAX))
        .await
        .unwrap();
    let new = dataset.load_indices_by_name(SCALAR).await.unwrap();
    assert_eq!(new.len(), 1);
    assert_eq!((new[0].base_id, new[0].minor_version), (None, 1));
    assert_eq!(
        dataset
            .count_rows(Some("id >= 100 AND id < 200".to_string()))
            .await
            .unwrap(),
        100
    );
}

/// A segment in the v1 file format has no model to keep: it is retrained.
#[tokio::test]
async fn a_legacy_vector_segment_is_upgraded() {
    use crate::index::vector::ivf::v2::tests::build_legacy_v1_segment;
    let dataset = lance_datagen::gen_batch()
        .col(
            "vector",
            lance_datagen::array::rand_vec::<arrow_array::types::Float32Type>(
                lance_datagen::Dimension::from(8),
            ),
        )
        .into_dataset(
            "memory://",
            FragmentCount::from(2),
            FragmentRowCount::from(128),
        )
        .await
        .unwrap();
    let segment = build_legacy_v1_segment(&dataset, MetricType::L2, vec![0, 1]).await;
    let mut dataset = dataset;
    dataset
        .commit_existing_index_segments("shared", "vector", vec![segment])
        .await
        .unwrap();
    dataset.start_tracking_index_minor_versions().await.unwrap();
    test_minor_version::set(1);
    dataset
        .optimize_indices(&OptimizeOptions::upgrade(u64::MAX))
        .await
        .unwrap();
    let new = dataset.load_indices_by_name("shared").await.unwrap();
    assert_eq!(new.len(), 1);
    assert_eq!(new[0].minor_version, 1);
    assert_eq!(
        new[0].fragment_bitmap.as_ref().unwrap(),
        dataset.fragment_bitmap().as_ref()
    );
    let query = Float32Array::from(vec![0.5; 8]);
    let hits = dataset
        .scan()
        .nearest("vector", &query, 10)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(hits.num_rows(), 10);
}

#[rstest]
#[case("btree")]
#[case("json")]
#[tokio::test]
async fn segments_at_an_older_index_version_are_not_upgraded(#[case] plugin: &str) {
    let dir = TempStrDir::default();
    let mut dataset = scalar_fixture(&dir, true).await;
    let (column, index_type, params) = scalar_case(plugin).unwrap();
    let mut segments = Vec::new();
    for fragment in 0..2 {
        let segment = CreateIndexBuilder::new(&mut dataset, &[column], index_type, params.as_ref())
            .name(SCALAR.to_string())
            .fragments(vec![fragment])
            .execute_uncommitted()
            .await
            .unwrap();
        // Written before the type moved to row addresses.
        segments.push(crate::utils::test::as_legacy_row_id_segment(segment));
    }
    dataset
        .commit_existing_index_segments(SCALAR, column, segments)
        .await
        .unwrap();
    let old = dataset.load_indices_by_name(SCALAR).await.unwrap();
    assert!(old.iter().all(|segment| !segment.results_are_row_addrs()));
    test_minor_version::set(1);

    // Rebuilding them would raise their index version, which an upgrade
    // never does.
    let options = OptimizeOptions::upgrade(SMALL as u64);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert!(plan.tasks.is_empty() && plan.merges.is_empty(), "{plan:?}");
    assert_eq!(scalar_statistics(&dataset).await["num_segments_behind"], 0);
    dataset.optimize_indices(&options).await.unwrap();
    let new = dataset.load_indices_by_name(SCALAR).await.unwrap();
    assert_eq!(
        new.iter().map(|segment| segment.uuid).collect::<Vec<_>>(),
        old.iter().map(|segment| segment.uuid).collect::<Vec<_>>()
    );
}

/// A consolidation that loses its first commit attempts to concurrent
/// writers reads each table version at most once to check its outputs.
#[tokio::test]
async fn a_consolidation_on_a_busy_table_reads_history_once() {
    use crate::index::provenance::WALKED_VERSIONS;

    const ATTEMPTS_LOST: usize = 2;
    const COMMITS_PER_ATTEMPT: usize = 10;
    let dir = TempStrDir::default();
    let dataset = fixture(&dir, false).await;
    let options = OptimizeOptions::consolidate(512).max_rows_per_task(Some(256));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let results = execute(&dataset, &plan).await;
    let built = results
        .iter()
        .map(|result| result.segment.dataset_version)
        .collect::<Vec<_>>();
    let mut concurrent = Dataset::open(dir.as_str()).await.unwrap();
    for i in 0..COMMITS_PER_ATTEMPT {
        concurrent
            .update_config([("before_commit", i.to_string().as_str())])
            .await
            .unwrap();
    }
    let handler = Arc::new(ConcurrentWriter::new(
        concurrent,
        ATTEMPTS_LOST,
        COMMITS_PER_ATTEMPT,
    ));
    let mut dataset = DatasetBuilder::from_uri(dir.as_str())
        .with_commit_handler(handler)
        .with_version(dataset.manifest.version)
        .load()
        .await
        .unwrap();

    let walked = WALKED_VERSIONS
        .scope(
            std::cell::Cell::new(0),
            Box::pin(async {
                commit_optimize_indices(&mut dataset, results, &options)
                    .await
                    .unwrap();
                WALKED_VERSIONS.with(std::cell::Cell::get)
            }),
        )
        .await;
    // Every version but the consolidation's own, once per output.
    let before_commit = dataset.manifest.version - 1;
    let once = built
        .iter()
        .map(|&version| (before_commit - version) as usize)
        .sum::<usize>();
    assert_eq!(walked, once);
    assert_query(&dataset, BASE + 2 * SMALL).await;
}

#[tokio::test]
async fn multivector_bounded_flattening_and_posting_skew_verification() {
    use arrow_array::ListArray;
    use arrow_array::types::Float32Type;
    use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
    use arrow_schema::{DataType, Field};
    use lance_linalg::distance::DistanceType;

    // 4 parent rows (dim=2), where row 1 is NULL with hidden garbage child vectors
    // [99.0, 99.0] and [98.0, 98.0], and live rows carry 2 + 0 + 3 + 3 = 8 subvectors
    // clustered in two distinct regions so posting skew (8 > p_max=4) must split!
    let values = Float32Array::from(vec![
        // row 0 (valid, 2 subvectors near [1, 0])
        1.0, 0.0, 1.1, 0.05, //
        // row 1 (NULL parent, 2 garbage subvectors that MUST be dropped!)
        99.0, 99.0, 98.0, 98.0, //
        // row 2 (valid, 3 subvectors near [1, 0])
        0.9, -0.05, 1.05, 0.02, 0.95, 0.01, //
        // row 3 (valid, 3 subvectors near [-1, 0])
        -1.0, 0.0, -1.1, -0.05, -0.9, 0.02,
    ]);
    let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
    let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 2, 4, 7, 10]));
    let nulls = NullBuffer::from(vec![true, false, true, true]);
    let item_field = Arc::new(Field::new(
        "item",
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
        true,
    ));
    let list = ListArray::new(item_field, offsets, Arc::new(fsl), Some(nulls));

    // Bounded chunking: max_chunk_vectors = 3 must emit chunks each <= 3 vectors,
    // totaling 8 valid postings (zero garbage vectors from null row 1).
    let chunks = super::flatten_vector_column_bounded(&list, "vector", 3).unwrap();
    assert!(
        chunks.len() >= 3,
        "expected bounded chunks, got {}",
        chunks.len()
    );
    assert!(chunks.iter().all(|c| c.len() <= 3));
    let total_postings: usize = chunks.iter().map(|c| c.len()).sum();
    assert_eq!(total_postings, 8);
    for c in &chunks {
        let vals = c.values().as_primitive::<Float32Type>();
        assert!(
            vals.values().iter().all(|v| v.abs() < 50.0),
            "garbage child values from null parent row leaked into flattened postings"
        );
    }

    // Even though table rows = 4 <= p_max (5), total postings = 8 > p_max (5):
    // streaming skew refinement over flattened multivector postings must split!
    let initial =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0f32, 0.0]), 2).unwrap();
    let refined = super::refine_skew_capped_centroids_streaming(
        &initial,
        DistanceType::L2,
        5, // p_max: table rows (4) <= 5, postings (8) > 5!
        4,
        4,
        4,
        64,
        || {
            let chunks = chunks.clone();
            async move {
                Ok(Box::pin(futures::stream::iter(chunks.into_iter().map(Ok)))
                    as futures::stream::BoxStream<
                        'static,
                        Result<FixedSizeListArray>,
                    >)
            }
        },
    )
    .await
    .unwrap();
    assert!(
        refined.len() >= 2,
        "multivector posting skew must trigger selective sub-split even when table_rows <= p_max"
    );
}

#[tokio::test]
async fn p4_refine_skew_capped_centroids_supports_int8_vectors() {
    use arrow_array::{FixedSizeListArray, Float32Array, Int8Array};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_index::vector::kmeans::compute_partitions_arrow_array;
    use lance_linalg::distance::DistanceType;

    let dim = 4;
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![-80.0f32, 0.0, 0.0, 0.0, 80.0, 0.0, 0.0, 0.0]),
        dim as i32,
    )
    .unwrap();
    let mut vals: Vec<i8> = Vec::with_capacity(250 * dim);
    for i in 0..10 {
        vals.extend_from_slice(&[-80 + (i % 5) as i8, 0, 0, 0]);
    }
    for i in 0..80 {
        vals.extend_from_slice(&[60 + (i % 5) as i8, -50, 0, 0]);
    }
    for i in 0..80 {
        vals.extend_from_slice(&[70 + (i % 5) as i8, 50, 0, 0]);
    }
    for i in 0..80 {
        vals.extend_from_slice(&[80 + (i % 5) as i8, 0, 60, 0]);
    }
    let int8_vecs =
        FixedSizeListArray::try_new_from_values(Int8Array::from(vals), dim as i32).unwrap();

    // L2 Int8 sub-split must widen sampled Int8 vectors to Float32 before KMeans.
    let refined_l2 = super::refine_skew_capped_centroids(
        &centroids,
        &int8_vecs,
        DistanceType::L2,
        120,
        80,
        4,
        4,
    )
    .await
    .expect("Int8 L2 skew sub-split must succeed");
    assert!(refined_l2.len() > 2 && refined_l2.len() <= 4);
    let (assign_l2, _) =
        compute_partitions_arrow_array(&refined_l2, &int8_vecs, DistanceType::L2).unwrap();
    let mut counts_l2 = vec![0usize; refined_l2.len()];
    for p in assign_l2.iter().flatten() {
        counts_l2[*p as usize] += 1;
    }
    assert!(counts_l2.into_iter().max().unwrap_or(0) <= 120);

    // Cosine Int8 sub-split must also widen before normalization and KMeans.
    let cosine_centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![-1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        dim as i32,
    )
    .unwrap();
    let refined_cos = super::refine_skew_capped_centroids(
        &cosine_centroids,
        &int8_vecs,
        DistanceType::Cosine,
        120,
        80,
        4,
        4,
    )
    .await
    .expect("Int8 Cosine skew sub-split must succeed");
    assert!(refined_cos.len() > 2 && refined_cos.len() <= 4);
}

#[test]
fn p4_validate_output_partition_bounds_enforces_partition_and_row_ceilings() {
    let flat_p_max = super::MAX_CONSOLIDATED_PARTITION_ROWS;
    let k_ceiling = super::MAX_CONSOLIDATED_PARTITIONS_CEILING;

    let at_ceiling = vec![flat_p_max as u32; 8];
    assert!(super::validate_output_partition_bounds(&at_ceiling, k_ceiling, flat_p_max).is_ok());

    let over_rows = vec![10, (flat_p_max + 1) as u32];
    let row_err =
        super::validate_output_partition_bounds(&over_rows, k_ceiling, flat_p_max).unwrap_err();
    assert!(
        row_err.to_string().contains("exceeds P_max"),
        "unexpected error: {row_err}"
    );

    let over_partitions = vec![1u32; k_ceiling + 1];
    let part_err = super::validate_output_partition_bounds(&over_partitions, k_ceiling, flat_p_max)
        .unwrap_err();
    assert!(
        part_err.to_string().contains("exceeds K_max"),
        "unexpected error: {part_err}"
    );

    // Pre-existing shared models with K_ref > 8,000 preserve K_ref unchanged
    // (`consolidated_partition_cap(8192) == 8192`) while still rejecting growth.
    let k_ref_over = 8_192usize;
    let k_max_over = super::consolidated_partition_cap(k_ref_over);
    assert_eq!(k_max_over, k_ref_over);
    let unchanged_over = vec![1u32; k_ref_over];
    assert!(
        super::validate_output_partition_bounds(&unchanged_over, k_max_over, flat_p_max).is_ok()
    );
    let grown_over = vec![1u32; k_ref_over + 1];
    let grown_err =
        super::validate_output_partition_bounds(&grown_over, k_max_over, flat_p_max).unwrap_err();
    assert!(
        grown_err.to_string().contains("exceeds K_max=8192"),
        "unexpected error: {grown_err}"
    );

    // HNSW sub-indices allow their supported default density (`2 * (1 << 20)`).
    let (hnsw_p_max, _) =
        super::consolidation_skew_limits(lance_index::vector::v3::subindex::SubIndexType::Hnsw);
    assert_eq!(hnsw_p_max, super::HNSW_MAX_CONSOLIDATED_PARTITION_ROWS);
    let hnsw_default_density = vec![IndexType::IvfHnswPq.target_partition_size() as u32];
    assert!(
        super::validate_output_partition_bounds(&hnsw_default_density, k_ceiling, hnsw_p_max)
            .is_ok()
    );
    let hnsw_over = vec![(hnsw_p_max + 1) as u32];
    let hnsw_err =
        super::validate_output_partition_bounds(&hnsw_over, k_ceiling, hnsw_p_max).unwrap_err();
    assert!(
        hnsw_err.to_string().contains("exceeds P_max"),
        "unexpected error: {hnsw_err}"
    );
}

#[tokio::test]
async fn p5_skew_split_ordered_clusters_beyond_kmeans_truncation_converges() {
    // Three well-separated clusters arranged strictly in stream order (1,000
    // rows each = 3,000 total > `k * 512 = 1,536` KMeans training truncation).
    // Without shuffling the sample before KMeans, the third cluster is unseen
    // during training and the split stalls or exhausts `K_max`.
    let dim = 4usize;
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![0.0f32, 0.0, 0.0, 0.0]),
        dim as i32,
    )
    .unwrap();
    let mut vals = Vec::with_capacity(3_000 * dim);
    for cluster in 0..3usize {
        let base = (cluster as f32) * 1_000.0;
        for i in 0..1_000usize {
            let jitter = (i % 17) as f32 * 0.01;
            vals.extend_from_slice(&[base + jitter, jitter, -jitter, 0.0]);
        }
    }
    let vecs =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32).unwrap();

    let refined = super::refine_skew_capped_centroids(
        &centroids,
        &vecs,
        DistanceType::L2,
        1_200,
        1_000,
        4,
        2,
    )
    .await
    .expect("shuffled sample must split ordered clusters beyond k * 512");
    assert_eq!(refined.len(), 3);
    let (assign, _) = compute_partitions_arrow_array(&refined, &vecs, DistanceType::L2).unwrap();
    let mut counts = vec![0usize; refined.len()];
    for p in assign.iter().flatten() {
        counts[*p as usize] += 1;
    }
    assert!(
        counts.iter().all(|&c| c <= 1_200),
        "unexpected partition counts: {counts:?}"
    );
}

#[rstest]
#[case::l2(MetricType::L2, lance_index::vector::sq::builder::SqInputSpace::Raw)]
#[case::cosine(
    MetricType::Cosine,
    lance_index::vector::sq::builder::SqInputSpace::L2Normalized
)]
#[tokio::test]
async fn p6_skew_split_params_preserves_sq_model_and_input_space(
    #[case] metric: MetricType,
    #[case] expected_space: lance_index::vector::sq::builder::SqInputSpace,
) {
    use lance_index::vector::sq::ScalarQuantizer;
    use lance_index::vector::sq::builder::SQBuildParams;

    let tmp = TempStrDir::default();
    let uri = tmp.as_str();
    let b = batch(0, SMALL);
    let reader = RecordBatchIterator::new(vec![Ok(b.clone())], b.schema());
    let mut dataset = Dataset::write(reader, uri, None).await.unwrap();

    let params = VectorIndexParams::with_ivf_sq_params(
        metric,
        IvfBuildParams::new(2),
        SQBuildParams::default(),
    );
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some(NAME.to_string()),
            &params,
            false,
        )
        .await
        .unwrap();

    let segments = dataset.load_indices_by_name(NAME).await.unwrap();
    let newest = &segments[0];
    let index = dataset
        .open_vector_index_for_maintenance("vector", &newest.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let expected_sq: ScalarQuantizer = index.quantizer().try_into().unwrap();
    let expected_meta = expected_sq.metadata(None);
    let split_centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(generate_random_array(4 * DIM), DIM as i32)
            .unwrap(),
    );

    let rebuilt = super::skew_split_params(newest, index.as_ref(), split_centroids).unwrap();
    let sq_stage = rebuilt
        .stages
        .iter()
        .find_map(|stage| match stage {
            StageParams::SQ(sq) => Some(sq),
            _ => None,
        })
        .expect("SQ stage must be present");
    let model = sq_stage
        .model
        .as_ref()
        .expect("skew_split_params must preserve trained SQ model");
    assert_eq!(model.input_space(), expected_space);
    assert_eq!(model.metadata().dim, expected_meta.dim);
    assert_eq!(model.metadata().num_bits, expected_meta.num_bits);
    assert_eq!(model.metadata().bounds, expected_meta.bounds);
}

#[tokio::test]
async fn p7_selection_upgrade_preserves_original_model_reference() {
    let tmp = TempStrDir::default();
    let uri = tmp.as_str();
    let b = batch(0, SMALL);
    let reader = RecordBatchIterator::new(vec![Ok(b.clone())], b.schema());
    let mut dataset = Dataset::write(reader, uri, None).await.unwrap();
    // Minor-version tracking must be enabled before creating the index so
    // `OptimizeOptions::upgrade` sees the segment as behind.
    dataset.start_tracking_index_minor_versions().await.unwrap();

    // Use `K = K_max + 1` precomputed centroids so accidental skew-cap or
    // output-bounds enforcement during `Selection::Upgrade` fails closed in
    // either `plan_optimize_indices` or `validate_commit`.
    let k_over = super::MAX_CONSOLIDATED_PARTITIONS_CEILING + 1;
    let mut centroid_vals = Vec::with_capacity(k_over * DIM);
    for i in 0..k_over {
        centroid_vals.push(i as f32);
        centroid_vals.extend(std::iter::repeat_n(0.0f32, DIM - 1));
    }
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(centroid_vals), DIM as i32)
            .unwrap(),
    );
    let ivf = IvfBuildParams::try_with_centroids(k_over, centroids).unwrap();
    let params = VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf);
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some(NAME.to_string()),
            &params,
            false,
        )
        .await
        .unwrap();

    // Mark the segment with an older minor version so `OptimizeOptions::upgrade`
    // selects it via `Selection::Upgrade`.
    test_minor_version::set(1);
    let segments = dataset.load_indices_by_name(NAME).await.unwrap();
    assert_eq!(segments.len(), 1);
    let original = segments[0].clone();
    let centroids_before = dataset
        .open_vector_index("vector", &original.uuid, &NoOpMetricsCollector)
        .await
        .unwrap()
        .ivf_model()
        .centroids_array()
        .unwrap()
        .to_data();

    let options = OptimizeOptions::upgrade(SMALL as u64);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), 1);
    assert_eq!(
        plan.tasks[0].reference.uuid, original.uuid,
        "Selection::Upgrade must preserve the original segment model untouched"
    );

    dataset.optimize_indices(&options).await.unwrap();
    let upgraded = dataset.load_indices_by_name(NAME).await.unwrap();
    assert_eq!(upgraded.len(), 1);
    let centroids_after = dataset
        .open_vector_index("vector", &upgraded[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap()
        .ivf_model()
        .centroids_array()
        .unwrap()
        .to_data();
    assert_eq!(centroids_after, centroids_before);
}

#[tokio::test]
async fn p8_skew_split_ignores_null_component_and_non_finite_vectors() {
    let dim = 4usize;
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![1.0f32, 0.0, 0.0, 0.0]),
        dim as i32,
    )
    .unwrap();

    // 4 finite vectors + 4 vectors containing a null inner component (whose
    // backing buffer slots still hold finite floats) + 2 NaN/Inf vectors.
    // The IVF writer's `KeepFiniteVectors` drops the 6 invalid rows, leaving
    // only 4 live postings (`<= p_max = 4`), so an explicit single-partition
    // `k_max = 1` split must NOT falsely reject.
    let mut elems: Vec<Option<f32>> = Vec::with_capacity(10 * dim);
    for i in 0..4usize {
        elems.extend_from_slice(&[Some(1.0 + i as f32 * 0.1), Some(0.0), Some(0.0), Some(0.0)]);
    }
    for i in 0..4usize {
        elems.extend_from_slice(&[Some(1.0 + i as f32 * 0.1), None, Some(0.0), Some(0.0)]);
    }
    elems.extend_from_slice(&[Some(f32::NAN), Some(0.0), Some(0.0), Some(0.0)]);
    elems.extend_from_slice(&[Some(f32::INFINITY), Some(0.0), Some(0.0), Some(0.0)]);
    let vecs = FixedSizeListArray::try_new(
        Arc::clone(&item_field),
        dim as i32,
        Arc::new(Float32Array::from(elems)),
        None,
    )
    .unwrap();

    let refined_l2 =
        super::refine_skew_capped_centroids(&centroids, &vecs, DistanceType::L2, 4, 4, 1, 2)
            .await
            .expect("null-component and non-finite vectors must not inflate L2 partition counts");
    assert_eq!(refined_l2.len(), 1);

    // Cosine matches `NormalizeTransformer` -> `KeepFiniteVectors` (`ivf.rs:180-188`):
    // zero-norm rows normalize to NaN and are dropped, while a vector with a
    // null component is zero-filled during normalization and kept as a live
    // posting. Verify 4 finite + 4 zero-norm rows stay within `p_max = 4`, and
    // adding 4 null-component Cosine vectors produces 8 live postings (> `p_max = 4`).
    let mut cos_elems: Vec<Option<f32>> = Vec::with_capacity(8 * dim);
    for i in 0..4usize {
        cos_elems.extend_from_slice(&[Some(1.0), Some(i as f32 * 0.1), Some(0.0), Some(0.0)]);
    }
    for _ in 0..4usize {
        cos_elems.extend_from_slice(&[Some(0.0), Some(0.0), Some(0.0), Some(0.0)]);
    }
    let cos_vecs = FixedSizeListArray::try_new(
        Arc::clone(&item_field),
        dim as i32,
        Arc::new(Float32Array::from(cos_elems)),
        None,
    )
    .unwrap();
    let refined_cos = super::refine_skew_capped_centroids(
        &centroids,
        &cos_vecs,
        DistanceType::Cosine,
        4,
        4,
        1,
        2,
    )
    .await
    .expect("zero-norm vectors must not inflate Cosine partition counts");
    assert_eq!(refined_cos.len(), 1);

    let mut cos_with_null_elems: Vec<Option<f32>> = Vec::with_capacity(8 * dim);
    for i in 0..4usize {
        cos_with_null_elems.extend_from_slice(&[
            Some(1.0),
            Some(i as f32 * 0.1),
            Some(0.0),
            Some(0.0),
        ]);
    }
    for i in 0..4usize {
        cos_with_null_elems.extend_from_slice(&[
            Some(1.0),
            None,
            Some(0.1 + i as f32 * 0.1),
            Some(0.0),
        ]);
    }
    let cos_with_nulls = FixedSizeListArray::try_new(
        Arc::clone(&item_field),
        dim as i32,
        Arc::new(Float32Array::from(cos_with_null_elems)),
        None,
    )
    .unwrap();
    let err = super::refine_skew_capped_centroids(
        &centroids,
        &cos_with_nulls,
        DistanceType::Cosine,
        4,
        4,
        1,
        2,
    )
    .await
    .expect_err("Cosine null-component vectors are zero-filled by NormalizeTransformer and counted as live postings");
    assert!(
        err.to_string().contains("exceeds K_max=1"),
        "unexpected error: {err}"
    );

    // When finite vectors genuinely exceed `p_max`, Pass 2 must filter the same
    // rows consistently and converge to 2 clusters.
    let mut split_elems: Vec<Option<f32>> = Vec::with_capacity(30 * dim);
    for i in 0..10usize {
        split_elems.extend_from_slice(&[Some(i as f32 * 0.01), Some(0.0), Some(0.0), Some(0.0)]);
    }
    for _ in 0..10usize {
        split_elems.extend_from_slice(&[Some(50.0), None, Some(0.0), Some(0.0)]);
    }
    for i in 0..10usize {
        split_elems.extend_from_slice(&[
            Some(100.0 + i as f32 * 0.01),
            Some(0.0),
            Some(0.0),
            Some(0.0),
        ]);
    }
    let split_vecs = FixedSizeListArray::try_new(
        item_field,
        dim as i32,
        Arc::new(Float32Array::from(split_elems)),
        None,
    )
    .unwrap();
    let refined_split = super::refine_skew_capped_centroids(
        &centroids,
        &split_vecs,
        DistanceType::L2,
        12,
        10,
        4,
        2,
    )
    .await
    .expect("mixed finite + null-component split must converge cleanly");
    assert_eq!(refined_split.len(), 2);
}

#[test]
fn p9_constrained_sample_cap_and_chunk_budget_fail_closed() {
    let limit_256m = 256 * 1024 * 1024u64;
    let budget =
        crate::index::vector::builder::constrained_split_sample_bytes_for_limit(Some(limit_256m))
            .expect("256 MiB cgroup must activate constrained split sample budget");
    let batch_budget =
        crate::index::vector::builder::constrained_vector_batch_bytes_for_limit(Some(limit_256m))
            .expect("256 MiB cgroup must activate constrained vector batch budget");
    let dim = 8_192usize;
    let row_bytes = dim * size_of::<f32>();

    // Two-way split fits within 16 MiB budget across two simultaneous sample
    // buffers plus the `UInt32` row-order vector (using `RecordBatchExt::take`
    // without Arrow's `4 * n * dim` child-index buffer).
    let cap = super::skew_split_sample_cap(
        500_000,
        2,
        dim,
        &DataType::Float32,
        super::MAX_SPLIT_SAMPLE_VECTORS,
        Some(budget),
    )
    .expect("two-way split must fit constrained budget");
    assert!(
        (2..4_096).contains(&cap),
        "expected constrained cap, got {cap}"
    );
    assert!(
        cap * (row_bytes * 2 + size_of::<u32>()) <= budget,
        "two simultaneous sample buffers + row indices ({} bytes) must fit constrained budget ({budget} bytes)",
        cap * (row_bytes * 2 + size_of::<u32>())
    );

    // At exactly 2 GiB (where constrained scanning `< 2 GiB` is inactive),
    // finite worker memory still bounds wide high-dim samples so a 27M-row
    // hot partition (`k_need = 90`) of 8192-D Float32 vectors cannot allocate
    // 23,040 samples (~1.5+ GiB).
    let limit_2g = 2 * 1024 * 1024 * 1024u64;
    let budget_2g = super::split_sample_budget_bytes_for_limit(Some(limit_2g))
        .expect("2 GiB finite worker must enforce a sample budget");
    assert_eq!(budget_2g, 128 * 1024 * 1024);
    let cap_2g = super::skew_split_sample_cap(
        27_000_000,
        90,
        dim,
        &DataType::Float32,
        super::MAX_SPLIT_SAMPLE_VECTORS,
        Some(budget_2g),
    )
    .expect("27M-row 8192-D partition must stay within 2 GiB sample budget");
    assert!(
        cap_2g < 4_096,
        "2 GiB worker must cap 8192-D samples below unconstrained k_need*256=23040, got {cap_2g}"
    );
    assert!(
        cap_2g * (row_bytes * 2 + size_of::<u32>()) <= budget_2g,
        "2 GiB sample peak ({} bytes) must fit budget ({budget_2g} bytes)",
        cap_2g * (row_bytes * 2 + size_of::<u32>())
    );

    // Verify `take_fsl_rows` (RecordBatchExt::take gather) preserves exact row
    // order and values for shuffled FixedSizeList samples.
    let values = arrow_array::Float32Array::from(vec![
        1.0, 2.0, 3.0, 4.0, // row 0
        5.0, 6.0, 7.0, 8.0, // row 1
        9.0, 10.0, 11.0, 12.0, // row 2
    ]);
    let fsl = arrow_array::FixedSizeListArray::try_new(
        Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
        4,
        Arc::new(values),
        None,
    )
    .unwrap();
    let gathered = super::take_fsl_rows(&fsl, &arrow_array::UInt32Array::from(vec![2, 0])).unwrap();
    assert_eq!(gathered.len(), 2);
    let gathered_vals = gathered
        .values()
        .as_any()
        .downcast_ref::<arrow_array::Float32Array>()
        .unwrap();
    assert_eq!(
        gathered_vals.values(),
        &[9.0, 10.0, 11.0, 12.0, 1.0, 2.0, 3.0, 4.0]
    );

    // Minimum training sample exceeding budget (`k_need = 300`, 300 * 32 KiB * 2 = 18.75 MiB > 16 MiB)
    // must fail closed instead of overriding the sample budget.
    let err = super::skew_split_sample_cap(
        90_000_000,
        300,
        dim,
        &DataType::Float32,
        super::MAX_SPLIT_SAMPLE_VECTORS,
        Some(budget),
    )
    .expect_err("minimum training sample exceeding budget must fail closed");
    assert!(
        err.to_string()
            .contains("exceeds constrained sample budget"),
        "unexpected error: {err}"
    );

    // Multivector chunking under 256 MiB must bound input + Cosine output copies
    // within `constrained_vector_batch_bytes`.
    let chunk_vecs =
        super::skew_verification_chunk_vectors(dim, &DataType::Float32, Some(batch_budget));
    assert!(
        chunk_vecs * row_bytes * 2 <= batch_budget,
        "verification chunk + normalized copy ({} bytes) must fit batch budget ({batch_budget} bytes)",
        chunk_vecs * row_bytes * 2
    );

    // Multivector overlays can expand live postings above stored posting counts:
    // a 100k-row selection with 300k stored postings must still force verification
    // when overlays affect the selection.
    assert!(!super::output_requires_skew_check(
        100_000,
        true,
        false,
        Some(300_000),
        super::MAX_CONSOLIDATED_PARTITION_ROWS,
    ));
    assert!(super::output_requires_skew_check(
        100_000,
        true,
        true,
        Some(300_000),
        super::MAX_CONSOLIDATED_PARTITION_ROWS,
    ));
    assert!(super::output_requires_skew_check(
        100_000,
        true,
        false,
        Some(400_001),
        super::MAX_CONSOLIDATED_PARTITION_ROWS,
    ));
    assert!(super::output_requires_skew_check(
        100_000,
        true,
        false,
        None,
        super::MAX_CONSOLIDATED_PARTITION_ROWS,
    ));

    // Execution-worker merge memory bounds:
    // 1) Non-streamable (`HNSW`) merges must fail closed on a 2 GiB execution
    //    worker before decoding when a single partition's decoded peak exceeds
    //    the worker's safe budget, even if planned on a larger driver.
    let ivf_flat_2048_bytes = 2048 * size_of::<f32>() + size_of::<u64>() + 1;
    let err = crate::index::vector::builder::pipeline::non_streamed_merge_concurrency(
        150_000,
        ivf_flat_2048_bytes,
        0,
        Some(2 * 1024 * 1024 * 1024),
        4,
    )
    .expect_err("2.46 GiB non-streamable merge partition must fail closed on 2 GiB worker");
    assert!(
        err.to_string().contains("execution worker safe budget"),
        "unexpected error: {err}"
    );
    assert_eq!(
        crate::index::vector::builder::pipeline::non_streamed_merge_concurrency(
            10_000,
            ivf_flat_2048_bytes,
            0,
            Some(2 * 1024 * 1024 * 1024),
            8,
        )
        .unwrap(),
        2
    );

    // 2b) HNSW graph load + 3x vector copy overhead: both a 400k-row HNSW-PQ
    //     partition and a 3,600-row 2048-D Float32 HNSW partition (`m = 12`,
    //     3x vector copies alone = 84.4 MiB > 64 MiB safe budget on a 256 MiB
    //     worker) must fail closed at both planner and worker gates.
    let hnsw_m12_overhead =
        crate::index::vector::builder::pipeline::hnsw_merge_per_row_overhead_bytes(12);
    let err = crate::index::vector::builder::pipeline::non_streamed_merge_concurrency(
        400_000,
        16,
        hnsw_m12_overhead,
        Some(limit_256m),
        4,
    )
    .expect_err("400k-row HNSW-PQ partition must fail closed on 256 MiB worker");
    assert!(
        err.to_string().contains("execution worker safe budget"),
        "unexpected error: {err}"
    );
    assert!(!super::m1_direct_merge_fits_memory(
        400_000,
        16,
        hnsw_m12_overhead as u64,
        Some(limit_256m),
        4,
    ));
    let err = crate::index::vector::builder::pipeline::non_streamed_merge_concurrency(
        3_600,
        ivf_flat_2048_bytes,
        hnsw_m12_overhead,
        Some(limit_256m),
        4,
    )
    .expect_err("3,600-row 2048-D Float32 HNSW partition (3x copies = 84.4 MiB) must fail closed on 256 MiB worker");
    assert!(
        err.to_string().contains("execution worker safe budget"),
        "unexpected error: {err}"
    );
    assert!(!super::m1_direct_merge_fits_memory(
        3_600,
        ivf_flat_2048_bytes as u64,
        hnsw_m12_overhead as u64,
        Some(limit_256m),
        4,
    ));

    // 3) Planner M1 direct merge peak memory gate for non-streamable indices.
    assert!(!super::m1_direct_merge_fits_memory(
        150_000,
        ivf_flat_2048_bytes as u64,
        0,
        None,
        8
    ));
    assert!(!super::m1_direct_merge_fits_memory(
        150_000,
        ivf_flat_2048_bytes as u64,
        0,
        Some(2 * 1024 * 1024 * 1024),
        4
    ));
    let rq_1536_1bit_bytes = (1536 / 8 + 16 + size_of::<u64>()) as u64;
    assert!(super::m1_direct_merge_fits_memory(
        400_000,
        rq_1536_1bit_bytes,
        0,
        None,
        8
    ));
    assert!(!super::m1_direct_merge_fits_memory(
        400_000,
        rq_1536_1bit_bytes,
        0,
        Some(limit_256m),
        4
    ));

    // 4) Planner M1 admission matches execution-worker dynamic throttling:
    //    eight 100k-row 128-D Float32 IVF_HNSW_FLAT (m=20) partitions on an
    //    8-CPU / 4 GiB cgroup fit when the worker throttles concurrency to 4
    //    within its 1 GiB safe budget (~877 MiB <= 1 GiB), while a single
    //    600k-row partition (~1.28 GiB) that cannot fit alone is still rejected
    //    at both planner and worker.
    let hnsw_flat_128_bytes = (128 * size_of::<f32>() + size_of::<u64>() + 1) as u64;
    let hnsw_m20_overhead =
        crate::index::vector::builder::pipeline::hnsw_merge_per_row_overhead_bytes(20);
    let limit_4g = 4 * 1024 * 1024 * 1024u64;
    assert_eq!(
        crate::index::vector::builder::pipeline::non_streamed_merge_concurrency(
            100_000,
            hnsw_flat_128_bytes as usize,
            hnsw_m20_overhead,
            Some(limit_4g),
            8,
        )
        .unwrap(),
        4
    );
    assert!(super::m1_direct_merge_fits_memory(
        100_000,
        hnsw_flat_128_bytes,
        hnsw_m20_overhead as u64,
        Some(limit_4g),
        8,
    ));
    let err = crate::index::vector::builder::pipeline::non_streamed_merge_concurrency(
        600_000,
        hnsw_flat_128_bytes as usize,
        hnsw_m20_overhead,
        Some(limit_4g),
        8,
    )
    .expect_err("single 600k-row 128-D Float32 HNSW partition exceeds 1 GiB safe budget");
    assert!(
        err.to_string().contains("execution worker safe budget"),
        "unexpected error: {err}"
    );
    assert!(!super::m1_direct_merge_fits_memory(
        600_000,
        hnsw_flat_128_bytes,
        hnsw_m20_overhead as u64,
        Some(limit_4g),
        8,
    ));
}

#[tokio::test]
async fn p9_descriptor_storage_row_bytes_matches_schema_for_flat_bin_and_flat() {
    use arrow_array::UInt8Array;
    use lance_index::vector::shared::partition_writer::estimate_schema_row_bytes;

    // 1) Binary IVF_FLAT (`FlatBin`): `dim = 128` stores 128 UInt8 bytes per
    //    row (NOT `128 / 8 = 16`). Verify the probed descriptor width matches
    //    the auxiliary storage schema estimator directly.
    let bin_dim = 128usize;
    let bin_dir = TempStrDir::default();
    let bin_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                bin_dim as i32,
            ),
            true,
        ),
    ]));
    let n = 64usize;
    let ids = Arc::new(UInt64Array::from_iter_values(0..n as u64));
    let vals = UInt8Array::from_iter_values((0..n * bin_dim).map(|i| (i % 251) as u8));
    let vecs = Arc::new(FixedSizeListArray::try_new_from_values(vals, bin_dim as i32).unwrap());
    let bin_batch = RecordBatch::try_new(bin_schema.clone(), vec![ids, vecs]).unwrap();
    let mut bin_ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(bin_batch)], bin_schema),
        bin_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let bin_params = VectorIndexParams::ivf_flat(2, MetricType::Hamming);
    bin_ds
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("vec_bin_idx".to_string()),
            &bin_params,
            false,
        )
        .await
        .unwrap();
    let bin_seg = bin_ds.load_indices().await.unwrap()[0].clone();
    let bin_desc = crate::index::vector::ivf::descriptor::probe_vector_segment_descriptor(
        &bin_ds,
        "vec",
        &bin_seg,
        Some(&crate::index::frag_reuse::SegmentRemappingPlan::Identity),
        crate::index::frag_reuse::OpenPurpose::Maintenance,
    )
    .await
    .unwrap();
    let bin_index = bin_ds
        .open_vector_index_for_maintenance("vec", &bin_seg.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let bin_ivf = bin_index
        .as_any()
        .downcast_ref::<crate::index::vector::ivf::v2::IVFIndex<
            lance_index::vector::flat::index::FlatIndex,
            lance_index::vector::flat::index::FlatBinQuantizer,
        >>()
        .expect("expected FlatBin IVFIndex");
    let expected_bin_row_bytes = estimate_schema_row_bytes(&bin_ivf.storage().schema());
    assert_eq!(bin_desc.storage_row_bytes, expected_bin_row_bytes);
    assert!(
        bin_desc.storage_row_bytes >= bin_dim + size_of::<u64>(),
        "FlatBin dim={bin_dim} must account for full UInt8 payload bytes, got {}",
        bin_desc.storage_row_bytes
    );

    // 2) Float32 IVF_FLAT (`Flat`): build a genuine Float32 IVF_FLAT index
    //    (not IVF_PQ) and verify descriptor width matches the storage schema.
    let flat_dir = TempStrDir::default();
    let flat_batch = batch(0, BASE);
    let mut flat_ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(flat_batch.clone())], flat_batch.schema()),
        flat_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let flat_params = VectorIndexParams::ivf_flat(2, MetricType::Cosine);
    flat_ds
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_flat_idx".to_string()),
            &flat_params,
            false,
        )
        .await
        .unwrap();
    let flat_seg = flat_ds.load_indices().await.unwrap()[0].clone();
    let flat_desc = crate::index::vector::ivf::descriptor::probe_vector_segment_descriptor(
        &flat_ds,
        "vector",
        &flat_seg,
        Some(&crate::index::frag_reuse::SegmentRemappingPlan::Identity),
        crate::index::frag_reuse::OpenPurpose::Maintenance,
    )
    .await
    .unwrap();
    let flat_index = flat_ds
        .open_vector_index_for_maintenance("vector", &flat_seg.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let flat_ivf = flat_index
        .as_any()
        .downcast_ref::<crate::index::vector::ivf::v2::IVFIndex<
            lance_index::vector::flat::index::FlatIndex,
            lance_index::vector::flat::index::FlatQuantizer,
        >>()
        .expect("expected Flat Float32 IVFIndex");
    let expected_flat_row_bytes = estimate_schema_row_bytes(&flat_ivf.storage().schema());
    assert_eq!(flat_desc.storage_row_bytes, expected_flat_row_bytes);
    assert!(
        flat_desc.storage_row_bytes >= DIM * size_of::<f32>() + size_of::<u64>(),
        "Flat Float32 dim={DIM} must account for full Float32 payload bytes, got {}",
        flat_desc.storage_row_bytes
    );
}

#[tokio::test]
async fn p9_streamed_pq_merge_round_trip_preserves_transposed_and_row_major_layouts() {
    use lance_index::vector::quantizer::QuantizerMetadata;

    async fn collect_unrefined(ds: &Dataset, query: &Float32Array) -> BTreeMap<i32, u32> {
        let mut scan = ds.scan();
        scan.nearest("vector", query, BASE + SMALL + 10)
            .unwrap()
            .distance_metric(MetricType::Cosine)
            .nprobes(2)
            .fast_search();
        let res = scan.try_into_batch().await.unwrap();
        let ids = res
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let dists = res
            .column_by_name("_distance")
            .unwrap()
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        let mut map = BTreeMap::new();
        for i in 0..res.num_rows() {
            map.insert(ids.value(i), dists.value(i).to_bits());
        }
        map
    }

    // Use multi-byte PQ codes (`num_bits = 8, num_sub_vectors = 4` -> 4 bytes
    // per code on `DIM = 16`) so transposing `(N, 4)` vs `(4, N)` genuinely
    // permutes bytes. Cover homogeneous transposed `(true, true)`, homogeneous
    // row-major `(false, false)`, and mixed `(true, false)` source layouts.
    for (seg1_transposed, seg2_transposed) in [(true, true), (false, false), (true, false)] {
        let dir = TempStrDir::default();
        let first = batch(0, BASE);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(first.clone())], first.schema()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        dataset.start_tracking_index_minor_versions().await.unwrap();

        let mut params1 = VectorIndexParams::with_ivf_pq_params(
            MetricType::Cosine,
            IvfBuildParams::new(2),
            PQBuildParams {
                num_bits: 8,
                num_sub_vectors: 4,
                ..Default::default()
            },
        );
        params1.skip_transpose(!seg1_transposed);
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some(NAME.to_string()),
                &params1,
                false,
            )
            .await
            .unwrap();

        let seg1_meta = segments(&dataset).await[0].clone();
        let seg1_index = dataset
            .open_vector_index("vector", &seg1_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let centroids = seg1_index.ivf_model().centroids_array().unwrap().clone();
        let pq: ProductQuantizer = seg1_index.quantizer().try_into().unwrap();

        // Append a second fragment and build a second shared-model PQ segment
        // with the target transposed/row-major layout:
        // - `OptimizeOptions::append()` uses `BuildOptions::new` (`transpose_codes: true`).
        // - Distributed fragment indexing with precomputed centroids+codebook
        //   (`vector.rs` `IndexFileVersion::V3`) writes row-major (`transpose_codes: false`).
        append(&mut dataset, BASE, SMALL).await;
        if seg2_transposed {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        } else {
            let mut params2 = VectorIndexParams::with_ivf_pq_params(
                MetricType::Cosine,
                IvfBuildParams::try_with_centroids(2, Arc::new(centroids)).unwrap(),
                PQBuildParams::with_codebook(4, 8, Arc::clone(pq.codebook.values())),
            );
            params2.skip_transpose(true);
            let seg2_meta =
                CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params2)
                    .name(NAME.to_string())
                    .replace(true)
                    .fragments(vec![1])
                    .execute_uncommitted()
                    .await
                    .unwrap();
            let transaction = TransactionBuilder::new(
                dataset.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![seg2_meta],
                    removed_indices: vec![],
                },
            )
            .build();
            dataset
                .apply_commit(transaction, &Default::default(), &Default::default())
                .await
                .unwrap();
        }

        dataset = Dataset::open(dir.as_str()).await.unwrap();
        let before_segs = segments(&dataset).await;
        assert_eq!(
            before_segs.len(),
            2,
            "transposed=({seg1_transposed},{seg2_transposed})"
        );
        for seg in &before_segs {
            let expected_transposed = if seg.uuid == seg1_meta.uuid {
                seg1_transposed
            } else {
                seg2_transposed
            };
            let idx = dataset
                .open_vector_index("vector", &seg.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            let pq_ivf = idx
                .as_any()
                .downcast_ref::<crate::index::vector::ivf::v2::IVFIndex<
                    lance_index::vector::flat::index::FlatIndex,
                    ProductQuantizer,
                >>()
                .expect("expected IVF_PQ segment");
            assert_eq!(
                pq_ivf.storage().metadata().is_transposed(),
                expected_transposed,
                "source PQ layout mismatch for seg={} in ({seg1_transposed},{seg2_transposed})",
                seg.uuid
            );
        }

        // Capture unrefined PQ approximate distances before streamed merge:
        // scrambling multi-byte PQ codes on any layout would corrupt these.
        let query = Float32Array::from(vec![0.2; DIM]);
        let before_dists = collect_unrefined(&dataset, &query).await;
        assert_eq!(before_dists.len(), BASE + SMALL);

        let options = OptimizeOptions::consolidate((BASE + SMALL) as u64);
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert!(plan.tasks.is_empty(), "expected M1 direct merge plan");
        assert_eq!(plan.merges.len(), 1);

        let (results, streamed_partitions) = Box::pin(
            crate::index::vector::builder::pipeline::with_forced_streamed_flat_merge(execute(
                &dataset, &plan,
            )),
        )
        .await;
        assert!(
            streamed_partitions >= 2,
            "expected streamed PQ merge to execute on all partitions (got {streamed_partitions}) \
             for ({seg1_transposed},{seg2_transposed})"
        );
        commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap();
        dataset = Dataset::open(dir.as_str()).await.unwrap();

        let after_segs = segments(&dataset).await;
        assert_eq!(
            after_segs.len(),
            1,
            "transposed=({seg1_transposed},{seg2_transposed})"
        );
        assert_query(&dataset, BASE + SMALL).await;
        let after_dists = collect_unrefined(&dataset, &query).await;
        assert_eq!(
            after_dists, before_dists,
            "streamed PQ merge must preserve exact unrefined PQ distances for ({seg1_transposed},{seg2_transposed})"
        );
    }
}

#[tokio::test]
async fn p9_hnsw_default_density_consolidates_within_skew_limits() {
    let rows = IndexType::IvfHnswPq.target_partition_size();
    let k_ref = lance_index::vector::ivf::builder::recommended_num_partitions(rows, rows);
    assert_eq!(k_ref, 1);

    let (hnsw_p_max, hnsw_target) =
        super::consolidation_skew_limits(lance_index::vector::v3::subindex::SubIndexType::Hnsw);
    let vectors = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..rows).map(|i| i as f32 / rows as f32)),
        1,
    )
    .unwrap();
    let centroids =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0f32]), 1).unwrap();
    let refined = super::refine_skew_capped_centroids(
        &centroids,
        &vectors,
        DistanceType::L2,
        hnsw_p_max,
        hnsw_target,
        super::consolidated_partition_cap(k_ref),
        super::MAX_SPLIT_DEPTH,
    )
    .await
    .expect("default HNSW density (1,048,576 rows at K_ref=1) must consolidate cleanly");
    assert_eq!(refined.len(), 1);

    // Ample-memory worker with K=1 HNSW-PQ (effective concurrency bounded to 1)
    // admits direct M1 merge at default HNSW density.
    let hnsw_overhead =
        crate::index::vector::builder::pipeline::hnsw_merge_per_row_overhead_bytes(20) as u64;
    assert!(super::m1_direct_merge_fits_memory(
        rows,
        32,
        hnsw_overhead,
        Some(16 * 1024 * 1024 * 1024),
        1,
    ));
}

#[tokio::test]
async fn p10_shared_model_over_8000_centroids_consolidates_without_split() {
    let tmp = TempStrDir::default();
    let uri = tmp.as_str();
    let b1 = batch(0, SMALL);
    let reader = RecordBatchIterator::new(vec![Ok(b1.clone())], b1.schema());
    let mut dataset = Dataset::write(reader, uri, None).await.unwrap();

    let k_over = 8_192usize;
    let mut centroid_vals = Vec::with_capacity(k_over * DIM);
    for i in 0..k_over {
        centroid_vals.push(i as f32);
        centroid_vals.extend(std::iter::repeat_n(0.0f32, DIM - 1));
    }
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(centroid_vals), DIM as i32)
            .unwrap(),
    );
    let ivf = IvfBuildParams::try_with_centroids(k_over, centroids).unwrap();
    let params = VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf);
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some(NAME.to_string()),
            &params,
            false,
        )
        .await
        .unwrap();

    // Append a second disjoint fragment and build a second shared-model segment.
    let b2 = batch(SMALL, SMALL);
    let reader2 = RecordBatchIterator::new(vec![Ok(b2.clone())], b2.schema());
    dataset.append(reader2, None).await.unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let before_segs = dataset.load_indices_by_name(NAME).await.unwrap();
    assert_eq!(before_segs.len(), 2);
    let selected_ids: Vec<Uuid> = before_segs.iter().map(|s| s.uuid).collect();

    // Explicit consolidation of both 8,192-centroid segments with small
    // combined partitions must take M1 direct merge and commit cleanly.
    let options = OptimizeOptions::consolidate_selected(NAME, selected_ids);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.merges.len(), 1, "expected M1 direct merge for K=8192");
    assert!(plan.tasks.is_empty());

    dataset.optimize_indices(&options).await.unwrap();
    let after_segs = dataset.load_indices_by_name(NAME).await.unwrap();
    assert_eq!(after_segs.len(), 1);
    let after_k = dataset
        .open_vector_index("vector", &after_segs[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap()
        .ivf_model()
        .centroids_array()
        .unwrap()
        .len();
    assert_eq!(after_k, k_over);
}

#[tokio::test]
async fn p11_target_split_clamps_to_k_max_headroom_when_hard_bounds_fit() {
    // Mirrors K_ref=1, K_max=2, P_max=400k, target_split=300k with two 350k
    // clusters at -1 and +1: ceil(700 / 300) = 3 exceeds K_max=2, yet two
    // children of 350 each satisfy both K_max=2 and P_max=400.
    let centroids =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0f32]), 1).unwrap();
    let mut vals = Vec::with_capacity(700);
    vals.extend(std::iter::repeat_n(-1.0f32, 350));
    vals.extend(std::iter::repeat_n(1.0f32, 350));
    let vecs = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), 1).unwrap();

    let refined = super::refine_skew_capped_centroids(
        &centroids,
        &vecs,
        DistanceType::L2,
        400,
        300,
        super::consolidated_partition_cap(1),
        super::MAX_SPLIT_DEPTH,
    )
    .await
    .expect("two 350-row clusters fit K_max=2 and P_max=400 when target_split clamps to headroom");
    assert_eq!(refined.len(), 2);

    let (assign, _) = compute_partitions_arrow_array(&refined, &vecs, DistanceType::L2).unwrap();
    let mut counts = vec![0usize; refined.len()];
    for p in assign.iter().flatten() {
        counts[*p as usize] += 1;
    }
    assert_eq!(counts, vec![350, 350]);

    // Unsplittable within K_max=2 and P_max=400 (500 at -1, 200 at +1) must
    // still fail closed once K_cur reaches K_max.
    let mut skewed_vals = Vec::with_capacity(700);
    skewed_vals.extend(std::iter::repeat_n(-1.0f32, 500));
    skewed_vals.extend(std::iter::repeat_n(1.0f32, 200));
    let skewed_vecs =
        FixedSizeListArray::try_new_from_values(Float32Array::from(skewed_vals), 1).unwrap();
    let err = super::refine_skew_capped_centroids(
        &centroids,
        &skewed_vecs,
        DistanceType::L2,
        400,
        300,
        super::consolidated_partition_cap(1),
        super::MAX_SPLIT_DEPTH,
    )
    .await
    .expect_err("500+200 distribution cannot satisfy P_max=400 within K_max=2");
    assert!(
        err.to_string().contains("exceeds K_max=2"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn p12_soft_target_reserves_headroom_for_other_oversized_partitions() {
    // K_ref=2, K_max=4, P_max=400, target_split=300:
    // Partition A (centroid -10): 700 rows -> k_min=2, soft target=3.
    // Partition B (centroid +10): 650 rows -> k_min=2, soft target=3.
    // Granting A 3 children would exhaust K_max=4 and starve B, whereas
    // reserving B's minimum +1 headroom caps A at 2 children and produces
    // [325, 325, 350, 350] within both P_max=400 and K_max=4.
    let centroids =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![-10.0f32, 10.0f32]), 1)
            .unwrap();
    let mut vals = Vec::with_capacity(1350);
    vals.extend(std::iter::repeat_n(-12.0f32, 175));
    vals.extend(std::iter::repeat_n(-11.0f32, 175));
    vals.extend(std::iter::repeat_n(-8.0f32, 350));
    vals.extend(std::iter::repeat_n(9.0f32, 325));
    vals.extend(std::iter::repeat_n(11.0f32, 325));
    let vecs = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), 1).unwrap();

    let refined = super::refine_skew_capped_centroids(
        &centroids,
        &vecs,
        DistanceType::L2,
        400,
        300,
        super::consolidated_partition_cap(2),
        super::MAX_SPLIT_DEPTH,
    )
    .await
    .expect("reserving minimum headroom for partition B must satisfy P_max=400 and K_max=4");
    assert_eq!(refined.len(), 4);

    let (assign, _) = compute_partitions_arrow_array(&refined, &vecs, DistanceType::L2).unwrap();
    let mut counts = vec![0usize; refined.len()];
    for p in assign.iter().flatten() {
        counts[*p as usize] += 1;
    }
    counts.sort_unstable();
    assert_eq!(counts, vec![325, 325, 350, 350]);
}

#[tokio::test]
async fn p13_global_reassignment_succeeds_when_per_partition_minimums_exceed_k_max() {
    // K_ref=2, K_max=4, P_max=400, target_split=300:
    // Initial centroids [-10, +10] yield counts [850, 450].
    // Summing per-partition minimums upfront would require 2 + 2 + 1 = 5 > K_max=4,
    // yet preserving partition 1's headroom caps pass 1 to a binary split of
    // partition 0 into [-11.5, -1], whose global Voronoi reassignment moves the
    // 100 rows at +1 to -1 ([600, 350, 350]); pass 2 then splits the remaining
    // 600-row partition into [-14, -9], yielding [300, 300, 350, 350] within
    // both P_max=400 and K_max=4.
    let centroids =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![-10.0f32, 10.0f32]), 1)
            .unwrap();
    let mut vals = Vec::with_capacity(1300);
    vals.extend(std::iter::repeat_n(-14.0f32, 300));
    vals.extend(std::iter::repeat_n(-9.0f32, 300));
    vals.extend(std::iter::repeat_n(-1.0f32, 250));
    vals.extend(std::iter::repeat_n(1.0f32, 100));
    vals.extend(std::iter::repeat_n(10.0f32, 350));
    let vecs = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), 1).unwrap();

    let refined = super::refine_skew_capped_centroids(
        &centroids,
        &vecs,
        DistanceType::L2,
        400,
        300,
        super::consolidated_partition_cap(2),
        super::MAX_SPLIT_DEPTH,
    )
    .await
    .expect("splitting partition 0 into 3 must resolve partition 1 via global reassignment");
    assert_eq!(refined.len(), 4);

    let (assign, _) = compute_partitions_arrow_array(&refined, &vecs, DistanceType::L2).unwrap();
    let mut counts = vec![0usize; refined.len()];
    for p in assign.iter().flatten() {
        counts[*p as usize] += 1;
    }
    counts.sort_unstable();
    assert_eq!(counts, vec![300, 300, 350, 350]);
}

#[tokio::test]
async fn p14_global_reassignment_moves_boundary_rows_out_of_split_partition() {
    // K_ref=2, K_max=4, P_max=400, target_split=300:
    // Initial centroids [-1, +1] yield counts [1225, 175].
    // Local ceil(1225 / 400) = 4 exceeds headroom = 3, yet attempting 3
    // children on partition 0 produces centroids [-12, -7, -1.3667, +1] and
    // global Voronoi reassignment moves the 175 rows at -0.1 to +1, yielding
    // [350, 350, 350, 350] within both P_max=400 and K_max=4.
    let centroids =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![-1.0f32, 1.0f32]), 1)
            .unwrap();
    let mut vals = Vec::with_capacity(1400);
    vals.extend(std::iter::repeat_n(-12.0f32, 350));
    vals.extend(std::iter::repeat_n(-7.0f32, 350));
    vals.extend(std::iter::repeat_n(-2.0f32, 350));
    vals.extend(std::iter::repeat_n(-0.1f32, 175));
    vals.extend(std::iter::repeat_n(1.0f32, 175));
    let vecs = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), 1).unwrap();

    let refined = super::refine_skew_capped_centroids(
        &centroids,
        &vecs,
        DistanceType::L2,
        400,
        300,
        super::consolidated_partition_cap(2),
        super::MAX_SPLIT_DEPTH,
    )
    .await
    .expect("splitting partition 0 into headroom=3 must offload boundary rows to centroid +1");
    assert_eq!(refined.len(), 4);

    let (assign, _) = compute_partitions_arrow_array(&refined, &vecs, DistanceType::L2).unwrap();
    let mut counts = vec![0usize; refined.len()];
    for p in assign.iter().flatten() {
        counts[*p as usize] += 1;
    }
    counts.sort_unstable();
    assert_eq!(counts, vec![350, 350, 350, 350]);
}

#[tokio::test]
async fn p15_reservation_preserving_binary_split_avoids_starving_other_oversized_partition() {
    // K_ref=2, K_max=4, P_max=400, target_split=300:
    // Initial centroids [-1, +1] yield counts [850, 550].
    // Granting partition 0 ceil(850 / 400) = 3 children immediately would
    // exhaust K_max=4 and leave partition 1 oversized ([350, 350, 150, 550]).
    // Preserving partition 1's reserved headroom caps the first split at 2
    // children, offloading the 150 rows at -0.1 to +1 ([350, 350, 700]), and
    // pass 2 splits partition 1 into [350, 350, 350, 350] within both limits.
    let centroids =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![-1.0f32, 1.0f32]), 1)
            .unwrap();
    let mut vals = Vec::with_capacity(1400);
    vals.extend(std::iter::repeat_n(-12.0f32, 350));
    vals.extend(std::iter::repeat_n(-5.0f32, 350));
    vals.extend(std::iter::repeat_n(-0.1f32, 150));
    vals.extend(std::iter::repeat_n(1.0f32, 200));
    vals.extend(std::iter::repeat_n(10.0f32, 350));
    let vecs = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), 1).unwrap();

    let refined = super::refine_skew_capped_centroids(
        &centroids,
        &vecs,
        DistanceType::L2,
        400,
        300,
        super::consolidated_partition_cap(2),
        super::MAX_SPLIT_DEPTH,
    )
    .await
    .expect("preserving headroom for partition 1 must converge to [350, 350, 350, 350]");
    assert_eq!(refined.len(), 4);

    let (assign, _) = compute_partitions_arrow_array(&refined, &vecs, DistanceType::L2).unwrap();
    let mut counts = vec![0usize; refined.len()];
    for p in assign.iter().flatten() {
        counts[*p as usize] += 1;
    }
    counts.sort_unstable();
    assert_eq!(counts, vec![350, 350, 350, 350]);
}

#[tokio::test]
async fn p16_legacy_and_mixed_9bit_rq_consolidation_in_memory_and_streamed() {
    use crate::dataset::index::dataset_format_version;
    use crate::index::vector::ivf::v2::IVFIndex;
    use futures::TryStreamExt;
    use lance_arrow::RecordBatchExt;
    use lance_core::cache::LanceCache;
    use lance_encoding::decoder::FilterExpression;
    use lance_file::reader::{FileReader, FileReaderOptions};
    use lance_file::versions as file_versions;
    use lance_file::writer::FileWriterOptions;
    use lance_index::INDEX_AUXILIARY_FILE_NAME;
    use lance_index::vector::bq::transform::ERROR_FACTORS_COLUMN;
    use lance_index::vector::flat::index::FlatIndex;
    use lance_io::ReadBatchParams;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::utils::CachedFileSize;

    async fn strip_error_factors_from_segment(dataset: &Dataset, seg: &IndexMetadata) {
        let store = dataset.storage_for_index(seg).await.unwrap();
        let aux_path = dataset
            .indice_files_dir(seg)
            .unwrap()
            .join(seg.uuid.to_string())
            .join(INDEX_AUXILIARY_FILE_NAME);
        let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let orig_reader = FileReader::try_open(
            sched
                .open_file(&aux_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let orig_schema: Arc<Schema> = Arc::new(orig_reader.schema().as_ref().into());
        assert!(
            orig_schema.column_with_name(ERROR_FACTORS_COLUMN).is_some(),
            "expected modern 9-bit RQ segment {} to carry {ERROR_FACTORS_COLUMN}",
            seg.uuid
        );
        let orig_batches: Vec<RecordBatch> = orig_reader
            .read_stream(
                ReadBatchParams::RangeFull,
                1024,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let orig_batch = arrow::compute::concat_batches(&orig_schema, orig_batches.iter()).unwrap();
        let stripped_batch = orig_batch.drop_column(ERROR_FACTORS_COLUMN).unwrap();
        let num_gbufs = orig_reader.metadata().file_buffers.len();
        let mut gbufs = Vec::with_capacity(num_gbufs.saturating_sub(1));
        for i in 1..num_gbufs {
            gbufs.push(orig_reader.read_global_buffer(i as u32).await.unwrap());
        }
        let orig_metadata = orig_reader.schema().metadata.clone();
        drop(orig_reader);

        let mut aux_writer = file_versions::create_writer(
            dataset_format_version(dataset),
            store.create(&aux_path).await.unwrap(),
            lance_core::datatypes::Schema::try_from(stripped_batch.schema().as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        for buf in gbufs {
            aux_writer.add_global_buffer(buf).await.unwrap();
        }
        for (k, v) in orig_metadata {
            aux_writer.add_schema_metadata(k, v);
        }
        aux_writer.write_batch(&stripped_batch).await.unwrap();
        aux_writer.finish().await.unwrap();
    }

    for (strip_both, force_streamed) in [(true, false), (true, true), (false, false), (false, true)]
    {
        let dir = TempStrDir::default();
        let first = batch(0, BASE);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(first.clone())], first.schema()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();

        let params = VectorIndexParams::with_ivf_rq_params(
            MetricType::Cosine,
            IvfBuildParams::new(2),
            RQBuildParams::new(9),
        );
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some(NAME.to_string()),
                &params,
                false,
            )
            .await
            .unwrap();

        // Append a second fragment sharing the exact same IVF + 9-bit RQ model
        // so explicit-selection consolidation selects M1 direct merge.
        append(&mut dataset, BASE, SMALL).await;
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
        let target_uuids: Vec<uuid::Uuid> = {
            let mut segs: Vec<&IndexMetadata> =
                indices.iter().filter(|idx| idx.name == NAME).collect();
            segs.sort_by_key(|idx| idx.uuid);
            assert_eq!(segs.len(), 2);
            if strip_both {
                vec![segs[0].uuid, segs[1].uuid]
            } else {
                vec![segs[0].uuid]
            }
        };
        for seg in indices
            .iter_mut()
            .filter(|idx| target_uuids.contains(&idx.uuid))
        {
            strip_error_factors_from_segment(&dataset, seg).await;
            seg.files = None;
        }
        crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, indices).await;
        dataset = Dataset::open(dir.as_str()).await.unwrap();

        let before_segs = segments(&dataset).await;
        assert_eq!(before_segs.len(), 2);
        let options = OptimizeOptions::consolidate_selected(
            NAME,
            vec![before_segs[0].uuid, before_segs[1].uuid],
        );
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert!(
            plan.tasks.is_empty(),
            "expected M1 direct merge for strip_both={strip_both}, force_streamed={force_streamed}"
        );
        assert_eq!(plan.merges.len(), 1);

        let results = if force_streamed {
            let (results, streamed_partitions) = Box::pin(
                crate::index::vector::builder::pipeline::with_forced_streamed_flat_merge(execute(
                    &dataset, &plan,
                )),
            )
            .await;
            assert!(
                streamed_partitions >= 2,
                "expected streamed 9-bit RQ merge to execute on all partitions \
                 (got {streamed_partitions}) for strip_both={strip_both}"
            );
            results
        } else {
            execute(&dataset, &plan).await
        };

        commit_optimize_indices(&mut dataset, results, &options)
            .await
            .unwrap();
        dataset = Dataset::open(dir.as_str()).await.unwrap();

        let after_segs = segments(&dataset).await;
        assert_eq!(
            after_segs.len(),
            1,
            "strip_both={strip_both}, force_streamed={force_streamed}"
        );
        let reopened = dataset
            .open_vector_index("vector", &after_segs[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let rq_ivf = reopened
            .as_any()
            .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
            .expect("expected consolidated IVF_RQ segment");
        assert!(
            rq_ivf
                .storage()
                .schema()
                .column_with_name(ERROR_FACTORS_COLUMN)
                .is_none(),
            "consolidated legacy/mixed 9-bit RQ segment must omit {ERROR_FACTORS_COLUMN} \
             (strip_both={strip_both}, force_streamed={force_streamed})"
        );
        assert_query(&dataset, BASE + SMALL).await;
    }
}
