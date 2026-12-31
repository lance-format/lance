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
    let options = select(&[&old[0], &old[1]]);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.merges.len(), 1);
    assert_eq!(plan.merges[0].replaces, vec![old[0].uuid, old[1].uuid]);
    // One model trained for the selection, outside the manifest.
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
    assert!(!plan.tasks.is_empty());
    assert!(
        plan.tasks
            .iter()
            .all(|task| task.reference.uuid == appended.uuid)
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
