use itertools::Itertools;
use lance::Dataset;
use lance::Error;
use lance::dataset::transaction::Operation;
use lance::dataset::transaction::TransactionBuilder;
use lance::index::DatasetIndexExt;
use lance::index::DatasetIndexInternalExt;
use lance::index::optimize::*;
use lance::index::test_util::optimize::*;
use lance::index::test_util::{DatasetIndexInternals, SessionIndexInternals};
use lance::index::test_util::{fragment_reuse_affects_segments, pack_next_fit};
use lance::index::vector::VectorIndexParams;
use lance::utils::test::internals::DatasetInternals;
use lance::utils::test::internals::load_all_indices;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::Arc;
use uuid::Uuid;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, UInt32Type, UInt64Type};
use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use datafusion::scalar::ScalarValue;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::IndexType;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_index::vector::{
    bq::RQBuildParams, hnsw::builder::HnswBuildParams, ivf::IvfBuildParams, pq::PQBuildParams,
};
use lance_linalg::distance::MetricType;
use lance_table::format::pb::fragment_reuse_index_details::InlineContent;
use object_store::ObjectStoreExt;
use prost::Message;

use lance::dataset::builder::DatasetBuilder;
use lance::dataset::index::{DatasetIndexRemapperOptions, frag_reuse::cleanup_frag_reuse_index};
use lance::dataset::optimize::{
    CompactionOptions, CompactionTask, TaskData, commit_compaction, compact_files,
};
use lance::dataset::transaction::Transaction;
use lance::dataset::write::CommitBuilder;
use lance::dataset::{
    ColumnAlteration, InsertBuilder, NewColumnTransform, UpdateBuilder, WriteMode, WriteParams,
};
use lance::index::CreateIndexBuilder;
use lance::index::frag_reuse_reader::test_util::{
    fixture_with_index, install, persist_fixture, prepare,
};
use lance::index::test_util::STAGED_COVERAGE_FILE;
use lance::session::Session;
use lance::utils::test::internals::SEED_REUSE_REPORTS;

#[rstest::rstest]
#[case::worker_merge(8)]
#[case::coordinator_merge(4)]
#[tokio::test]
async fn test_fmindex_split_optimize(
    #[case] task_rows: u64,
    #[values(false, true)] stable_row_ids: bool,
) {
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        (
            "text",
            Utf8,
            [
                Some("alpha needle"),
                Some("deleted needle"),
                Some(""),
                None,
                Some("beta needle"),
                Some("other"),
                None,
                None
            ]
        )
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let index_params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm)
        .with_params(&serde_json::json!({"num_segments": 2}));
    dataset
        .create_index(
            &["text"],
            IndexType::Fm,
            Some("text_idx".into()),
            &index_params,
            false,
        )
        .await
        .unwrap();
    assert_eq!(segments(&dataset, "text_idx").await.len(), 2);
    dataset.delete("id = 1").await.unwrap();
    // Two more fragments, including one containing only nulls.
    let appended = arrow_array::record_batch!(
        ("id", Int32, [8, 9, 10, 11, 12, 13, 14, 15]),
        (
            "text",
            Utf8,
            [
                Some("gamma needle"),
                Some(""),
                None,
                Some("delta needle"),
                None,
                None,
                None,
                None
            ]
        )
    )
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            Some(params(4)),
        )
        .await
        .unwrap();
    let mut options = OptimizeOptions::default();
    options.num_indices_to_merge = Some(2);
    options.max_rows_per_task = Some(task_rows);
    options.max_rows_per_segment = Some(16);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let worker_merges = task_rows == 8;
    assert_eq!(plan.tasks.len(), if worker_merges { 1 } else { 2 });
    assert_eq!(plan.merges.len(), 1);
    assert_eq!(
        plan.tasks[0].old_segments.len(),
        if worker_merges { 2 } else { 0 }
    );
    assert_eq!(
        plan.merges[0].old_segments.len(),
        if worker_merges { 0 } else { 2 }
    );
    let indexed = coverage(&segments(&dataset, "text_idx").await);
    let files = dataset
        .get_fragments()
        .iter()
        .flat_map(|fragment| {
            let was_indexed = indexed.contains(fragment.id() as u32);
            fragment
                .metadata()
                .files
                .iter()
                .map(move |file| (was_indexed, file.path.clone()))
        })
        .collect::<Vec<_>>();
    dataset.table_state().object_store.io_stats_incremental();
    let results = execute_plan(&dataset, &plan).await;
    let io = dataset.table_state().object_store.io_stats_incremental();
    let was_read = |file: &str| {
        io.requests
            .iter()
            .any(|req| req.path.as_ref().ends_with(file))
    };
    assert!(
        files
            .iter()
            .any(|(was_indexed, file)| !was_indexed && was_read(file))
    );
    assert!(
        files
            .iter()
            .all(|(was_indexed, file)| !was_indexed || !was_read(file))
    );
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    let committed = segments(&dataset, "text_idx").await;
    assert_eq!(committed.len(), 1);
    assert_eq!(coverage(&committed), RoaringBitmap::from_iter(0..4));
    let mut indexed = dataset.scan();
    indexed.filter("contains(text, 'needle')").unwrap();
    assert!(
        indexed
            .explain_plan(false)
            .await
            .unwrap()
            .contains("ScalarIndexQuery")
    );
    for predicate in ["contains(text, 'needle')", "contains(text, '')"] {
        let mut indexed = dataset.scan();
        indexed.filter(predicate).unwrap();
        let mut scan = dataset.scan();
        scan.filter(predicate).unwrap().use_scalar_index(false);
        assert_eq!(
            indexed.try_into_batch().await.unwrap(),
            scan.try_into_batch().await.unwrap(),
            "{predicate}"
        );
    }
    assert!(
        plan_optimize_indices(&dataset, &options)
            .await
            .unwrap()
            .tasks
            .is_empty()
    );
}

const VECTOR_INDEX: &str = "vector_idx";
const BLOOM_INDEX: &str = "value_idx";

/// A dataset of `rows` rows in fragments of `rows_per_fragment`.
async fn write_dataset(uri: &str, rows: usize, rows_per_fragment: usize) -> Dataset {
    let batch = batch(0, rows);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    Dataset::write(reader, uri, Some(params(rows_per_fragment)))
        .await
        .unwrap()
}

/// Append `rows` rows in fragments of `rows_per_fragment`.
async fn append(dataset: &mut Dataset, rows: usize, rows_per_fragment: usize) {
    let first_id = dataset.count_rows(None).await.unwrap() as i32;
    let batch = batch(first_id, rows);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    dataset
        .append(reader, Some(params(rows_per_fragment)))
        .await
        .unwrap();
}

async fn create_vector_index(dataset: &mut Dataset) {
    let params = VectorIndexParams::with_ivf_pq_params(
        MetricType::L2,
        IvfBuildParams::new(2),
        PQBuildParams {
            num_sub_vectors: 2,
            ..Default::default()
        },
    );
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some(VECTOR_INDEX.to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
}

async fn create_btree_index(dataset: &mut Dataset) {
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some(SCALAR_INDEX.to_string()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            true,
        )
        .await
        .unwrap();
}

fn bloom_params(number_of_items: u64) -> ScalarIndexParams {
    ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter)
        .with_params(&serde_json::json!({"number_of_items": number_of_items, "probability": 0.01}))
}

async fn create_bloom_index(dataset: &mut Dataset) {
    dataset
        .create_index(
            &["value"],
            IndexType::BloomFilter,
            Some(BLOOM_INDEX.to_string()),
            &bloom_params(64),
            true,
        )
        .await
        .unwrap();
}

/// Two committed bloom filter segments, over fragments 0, 1 and 2, 3, then
/// `added` rows in unindexed fragments of 25 rows, and the row with id 1
/// deleted.
async fn bloom_dataset(uri: &str, added: usize) -> Dataset {
    let mut dataset = write_dataset(uri, 100, 50).await;
    create_bloom_index(&mut dataset).await;
    append(&mut dataset, 100, 50).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(segments(&dataset, BLOOM_INDEX).await.len(), 2);
    if added > 0 {
        append(&mut dataset, added, 25).await;
    }
    dataset.delete("id = 1").await.unwrap();
    dataset
}

fn data_files(dataset: &Dataset, fragment_ids: std::ops::Range<u64>) -> Vec<String> {
    dataset
        .fragments()
        .iter()
        .filter(|fragment| fragment_ids.contains(&fragment.id))
        .flat_map(|fragment| fragment.files.iter().map(|file| file.path.clone()))
        .collect()
}

/// The paths the store read since the last call.
fn read_paths(dataset: &Dataset) -> Vec<String> {
    dataset
        .table_state()
        .object_store
        .io_stats_incremental()
        .requests
        .iter()
        .map(|request| request.path.to_string())
        .collect()
}

fn read_any(paths: &[String], files: &[String]) -> bool {
    paths
        .iter()
        .any(|path| files.iter().any(|file| path.ends_with(file.as_str())))
}

async fn ids_where(dataset: &Dataset, filter: &str) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.filter(filter).unwrap();
    scan.project(&["id"]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

/// The bloom filter index answers for `ids`, whose `value` is the id or
/// null, as the data does.
async fn assert_bloom_answers(dataset: &Dataset, ids: &[i32]) {
    let mut scan = dataset.scan();
    scan.filter("value IS NULL").unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("@value_idx(BloomFilter)"), "{plan}");
    let nulls = ids
        .iter()
        .copied()
        .filter(|id| value_is_null(*id))
        .collect::<Vec<_>>();
    assert_eq!(ids_where(dataset, "value IS NULL").await, nulls);
    for id in ids
        .iter()
        .copied()
        .filter(|id| !value_is_null(*id))
        .step_by(16)
    {
        assert_eq!(ids_where(dataset, &format!("value = {id}")).await, vec![id]);
    }
}

/// Execute every task, then every merge, as a driver would.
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

fn task_groups(plan: &OptimizeIndicesPlan) -> Vec<(u32, Vec<u32>)> {
    plan.tasks
        .iter()
        .map(|task| (task.group, task.fragments.clone()))
        .collect()
}

async fn indexed_rows(dataset: &Dataset, segments: &[IndexMetadata]) -> u64 {
    let mut rows = 0;
    for segment in segments {
        let index = dataset
            .open_vector_index("vector", &segment.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        rows += index.num_rows();
    }
    rows
}

/// The value survives serialization: decoding it and encoding it again
/// yields the same JSON.
fn assert_round_trip<T: Serialize + for<'de> Deserialize<'de>>(value: &T) {
    let json = serde_json::to_string(value).unwrap();
    let decoded: T = serde_json::from_str(&json).unwrap();
    assert_eq!(serde_json::to_string(&decoded).unwrap(), json);
}

#[test]
fn test_pack_next_fit() {
    // Over the limit: a bin of its own. Otherwise the last bin while it
    // has room; "d" does not go back to "a", keeping bins contiguous.
    let bins = pack_next_fit(
        vec![("a", 300), ("b", 5000), ("c", 400), ("d", 200), ("e", 900)],
        Some(1000),
    );
    assert_eq!(bins, vec![vec!["a"], vec!["b"], vec!["c", "d"], vec!["e"]]);
    assert_eq!(
        pack_next_fit(vec![("a", 1), ("b", 2)], None),
        vec![vec!["a", "b"]]
    );
    assert!(pack_next_fit::<&str>(vec![], None).is_empty());
}

#[tokio::test]
async fn test_vector_append_then_merge() {
    let test_dir = TempStrDir::default();
    let mut dataset = write_dataset(&test_dir, 1000, 500).await;
    create_vector_index(&mut dataset).await;
    let original = segments(&dataset, VECTOR_INDEX).await[0].uuid;
    append(&mut dataset, 1000, 250).await; // fragments 2..=5

    // A task's output is never split, so the segment bound bounds tasks too.
    let options = OptimizeOptions::append().max_rows_per_segment(Some(500));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&plan), vec![(0, vec![2, 3]), (1, vec![4, 5])]);

    let options = options.max_rows_per_task(Some(250));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(
        task_groups(&plan),
        vec![(0, vec![2]), (0, vec![3]), (1, vec![4]), (1, vec![5])]
    );
    assert!(
        plan.tasks
            .iter()
            .all(|task| task.reference.uuid == original && task.old_segments.is_empty())
    );
    assert_round_trip(&plan);

    // The workers see a newer version than the plan was made from.
    append(&mut dataset, 250, 250).await; // fragment 6
    let before_commit = dataset.manifest.version;
    let mut built = Vec::new();
    for task in &plan.tasks {
        let result = task.execute(&dataset).await.unwrap().unwrap();
        assert_round_trip(&result);
        assert_eq!(
            (result.plan_id, result.read_version),
            (plan.plan_id, plan.read_version)
        );
        built.push(result);
    }
    // A merge takes only the results of its own plan.
    let mut foreign = built[0].clone();
    foreign.plan_id = Uuid::new_v4();
    assert!(plan.merges[0].execute(&dataset, &[foreign]).await.is_err());
    let mut merged = Vec::new();
    for merge in &plan.merges {
        merged.push(merge.execute(&dataset, &built).await.unwrap().unwrap());
    }
    assert_eq!(
        merged
            .iter()
            .map(|result| result.segment.fragment_bitmap.clone().unwrap())
            .collect::<Vec<_>>(),
        vec![
            RoaringBitmap::from_iter([2u32, 3]),
            RoaringBitmap::from_iter([4u32, 5])
        ]
    );

    commit_optimize_indices(&mut dataset, merged, &options)
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, before_commit + 1);
    let segments = segments(&dataset, VECTOR_INDEX).await;
    assert_eq!(segments.len(), 3);
    assert_eq!(coverage(&segments), RoaringBitmap::from_iter(0u32..=5));
    assert_eq!(indexed_rows(&dataset, &segments).await, 2000);

    // Only the fragment appended after the plan is left to index.
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&plan), vec![(0, vec![6])]);
}

#[tokio::test]
async fn test_vector_folds_old_segments_in_merge() {
    let test_dir = TempStrDir::default();
    let mut dataset = write_dataset(&test_dir, 1000, 500).await;
    create_vector_index(&mut dataset).await;
    append(&mut dataset, 250, 250).await; // fragment 2
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let old_uuids: HashSet<Uuid> = segments(&dataset, VECTOR_INDEX)
        .await
        .iter()
        .map(|segment| segment.uuid)
        .collect();
    assert_eq!(old_uuids.len(), 2);
    // Retire fragment 1 entirely: the first segment's stored coverage now
    // names a fragment that no longer exists.
    dataset.delete("id >= 500 AND id < 1000").await.unwrap();
    append(&mut dataset, 500, 250).await; // fragments 3, 4

    // With one task for the new fragments, that task folds the old
    // segments in itself and its merge only passes the result through.
    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(500));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&plan), vec![(0, vec![3, 4])]);
    assert_eq!(plan.tasks[0].old_segments.len(), 2);
    assert!(plan.merges[0].old_segments.is_empty());

    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(250));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), 2);
    assert!(plan.tasks.iter().all(|task| task.old_segments.is_empty()));
    assert_eq!(plan.merges.len(), 1);
    assert_eq!(plan.merges[0].old_segments.len(), 2);

    let merged = execute_plan(&dataset, &plan).await;
    let saved = serde_json::to_vec(&merged).unwrap();
    let merged: Vec<IndexSegmentResult> = serde_json::from_slice(&saved).unwrap();
    let mut dataset = Dataset::open(&test_dir).await.unwrap();
    commit_optimize_indices(&mut dataset, merged, &options)
        .await
        .unwrap();
    let dataset = Dataset::open(&test_dir).await.unwrap();
    let segments = load_all_indices(&dataset).await.unwrap();
    assert_eq!(segments.len(), 1);
    assert!(!old_uuids.contains(&segments[0].uuid));
    assert_eq!(
        segments[0].fragment_bitmap.as_ref(),
        Some(&RoaringBitmap::from_iter([0, 2, 3, 4]))
    );
    // The rows of the retired fragment were filtered out of the merge.
    assert_eq!(indexed_rows(&dataset, &segments).await, 1250);
}

#[rstest::rstest]
#[tokio::test]
async fn test_vector_retrain(#[values(false, true)] hnsw_rq: bool) {
    let test_dir = TempStrDir::default();
    let mut dataset = write_dataset(&test_dir, 1000, 500).await;
    if hnsw_rq {
        let (ivf, hnsw) = (IvfBuildParams::new(2), HnswBuildParams::default());
        let rq = RQBuildParams::default();
        let params = VectorIndexParams::with_ivf_hnsw_rq_params(MetricType::L2, ivf, hnsw, rq);
        let name = Some(VECTOR_INDEX.to_string());
        dataset
            .create_index(&["vector"], IndexType::Vector, name, &params, true)
            .await
            .unwrap();
    } else {
        create_vector_index(&mut dataset).await;
    }
    let original = segments(&dataset, VECTOR_INDEX).await[0].uuid;
    append(&mut dataset, 500, 250).await; // fragments 2, 3

    let options = OptimizeOptions::retrain()
        .max_rows_per_task(Some(500))
        .max_rows_per_segment(Some(500));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(
        task_groups(&plan),
        vec![(0, vec![0]), (1, vec![1]), (2, vec![2, 3])]
    );
    let model = &plan.tasks[0].reference;
    assert_ne!(model.uuid, original);
    assert_eq!(model.fragment_bitmap, Some(RoaringBitmap::new()));
    // The model segment carries the trained model only: no rows, no graphs.
    let opened = dataset.open_vector_index_from_metadata("vector", model, &NoOpMetricsCollector);
    assert_eq!(opened.await.unwrap().num_rows(), 0);
    assert!(
        plan.tasks
            .iter()
            .all(|task| task.reference == *model && task.old_segments.is_empty())
    );

    let merged = execute_plan(&dataset, &plan).await;
    // Committing only fragment 0's result still replaces the old segment;
    // fragments 1..=3 go back to unindexed and a later append indexes them
    // against the new model.
    commit_optimize_indices(&mut dataset, vec![merged[0].clone()], &options)
        .await
        .unwrap();
    let rebuilt = segments(&dataset, VECTOR_INDEX).await;
    assert_eq!(rebuilt.len(), 1);
    assert_ne!(rebuilt[0].uuid, original);
    assert_eq!(coverage(&rebuilt), RoaringBitmap::from_iter([0u32]));

    // The rest is appended against the rebuilt segment.
    let options = OptimizeOptions::append()
        .max_rows_per_task(Some(500))
        .max_rows_per_segment(Some(500));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&plan), vec![(0, vec![1]), (1, vec![2, 3])]);
    assert!(
        plan.tasks
            .iter()
            .all(|task| task.reference.uuid == rebuilt[0].uuid)
    );
}

#[tokio::test]
async fn test_partial_results_keep_the_unmerged_vector_segment() {
    let test_dir = TempStrDir::default();
    let mut dataset = write_dataset(&test_dir, 1000, 500).await;
    create_vector_index(&mut dataset).await;
    create_btree_index(&mut dataset).await;
    let original = segments(&dataset, VECTOR_INDEX).await[0].uuid;
    append(&mut dataset, 500, 250).await; // fragments 2, 3

    // Each index's merge folds its old segment with two task results. The
    // vector tasks fail; the BTree ones succeed and get committed.
    let options = OptimizeOptions::merge(1).max_rows_per_task(Some(250));
    let mut plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    plan.tasks
        .retain(|task| task.reference.name != VECTOR_INDEX);
    let merged = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, merged, &options)
        .await
        .unwrap();
    let scalar = segments(&dataset, SCALAR_INDEX).await;
    assert_eq!(coverage(&scalar), RoaringBitmap::from_iter(0u32..=3));
    let vector = segments(&dataset, VECTOR_INDEX).await;
    assert_eq!(
        vector
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>(),
        vec![original]
    );
}

#[tokio::test]
async fn test_split_merge_drops_segments_with_no_live_fragments() {
    let test_dir = TempStrDir::default();
    let mut dataset = write_dataset(&test_dir, 1000, 500).await;
    create_btree_index(&mut dataset).await;
    for _ in 0..2 {
        append(&mut dataset, 500, 500).await; // fragments 2, then 3
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    assert_eq!(segments(&dataset, SCALAR_INDEX).await.len(), 3);
    // The first segment's fragments are gone.
    dataset.delete("id < 1000").await.unwrap();

    // Nothing new to index: one merge folds the two live segments and
    // replaces the dead one.
    let options = OptimizeOptions::merge(3).max_rows_per_segment(Some(1000));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert!(plan.tasks.is_empty());
    assert_eq!(plan.merges.len(), 1);
    assert_eq!(plan.merges[0].old_segments.len(), 2);
    let merged = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, merged, &options)
        .await
        .unwrap();
    let segments = segments(&dataset, SCALAR_INDEX).await;
    assert_eq!(segments.len(), 1);
    assert_eq!(coverage(&segments), RoaringBitmap::from_iter([2u32, 3]));
}

#[rstest::rstest]
#[case::unbounded(2, 50, None, None, 1, 1)]
#[case::one_build(2, 50, Some(100), None, 1, 1)]
#[case::parallel_builds(2, 50, Some(25), None, 2, 1)]
#[case::bounded_segments(2, 50, Some(25), Some(200), 2, 2)]
#[case::merge_only(2, 0, Some(25), None, 0, 1)]
#[case::append_only(0, 50, Some(25), None, 2, 3)]
#[tokio::test]
async fn test_bloom_filter_segments_merge_without_rescanning(
    #[case] num_indices_to_merge: usize,
    #[case] added: usize,
    #[case] task_limit: Option<u64>,
    #[case] segment_limit: Option<u64>,
    #[case] task_count: usize,
    #[case] segment_count: usize,
) {
    let test_dir = TempStrDir::default();
    let mut dataset = bloom_dataset(&test_dir, added).await;
    let indexed_files = data_files(&dataset, 0..4);
    let added_files = data_files(&dataset, 4..u64::MAX);

    let options = OptimizeOptions::merge(num_indices_to_merge)
        .max_rows_per_task(task_limit)
        .max_rows_per_segment(segment_limit);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), task_count);
    let folded_by_tasks: usize = plan.tasks.iter().map(|task| task.old_segments.len()).sum();
    let folded_by_merges: usize = plan
        .merges
        .iter()
        .map(|merge| merge.old_segments.len())
        .sum();
    // An append folds nothing; otherwise a lone task folds the old
    // segments in itself, and a merge does when there are more tasks.
    let expected_folds = match (num_indices_to_merge, task_count) {
        (0, _) => (0, 0),
        (_, 1) => (2, 0),
        _ => (0, 2),
    };
    assert_eq!((folded_by_tasks, folded_by_merges), expected_folds);

    read_paths(&dataset);
    let merged = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, merged, &options)
        .await
        .unwrap();
    let paths = read_paths(&dataset);
    assert!(!read_any(&paths, &indexed_files), "{paths:?}");
    assert_eq!(read_any(&paths, &added_files), added > 0, "{paths:?}");

    let segments = segments(&dataset, BLOOM_INDEX).await;
    assert_eq!(segments.len(), segment_count);
    assert_eq!(
        coverage(&segments),
        *dataset.table_state().fragment_bitmap.as_ref()
    );
    let live = (0..200 + added as i32)
        .filter(|id| *id != 1)
        .collect::<Vec<_>>();
    assert_bloom_answers(&dataset, &live).await;
}

/// Commit one bloom filter segment per group of fragments, each built with
/// its own `number_of_items`.
async fn commit_bloom_segments(dataset: &mut Dataset, groups: &[(Vec<u32>, u64)]) {
    let mut staged = Vec::with_capacity(groups.len());
    for (fragments, number_of_items) in groups {
        staged.push(
            CreateIndexBuilder::new(
                dataset,
                &["value"],
                IndexType::BloomFilter,
                &bloom_params(*number_of_items),
            )
            .name(BLOOM_INDEX.to_string())
            .fragments(fragments.clone())
            .execute_uncommitted()
            .await
            .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments(BLOOM_INDEX, "value", staged)
        .await
        .unwrap();
}

#[tokio::test]
async fn test_bloom_filter_segments_with_different_params_are_rebuilt() {
    let test_dir = TempStrDir::default();
    let mut dataset = write_dataset(&test_dir, 200, 50).await; // fragments 0..=3
    commit_bloom_segments(&mut dataset, &[(vec![0, 1], 64), (vec![2, 3], 32)]).await;
    let indexed_files = data_files(&dataset, 0..4);
    append(&mut dataset, 50, 25).await; // fragments 4, 5

    // The split merge would refuse the mix, so the index stays one task,
    // which rebuilds both segments from the column.
    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(25));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&plan), vec![(0, vec![4, 5])]);
    assert_eq!(plan.tasks[0].old_segments.len(), 2);
    read_paths(&dataset);
    let merged = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, merged, &options)
        .await
        .unwrap();
    assert!(read_any(&read_paths(&dataset), &indexed_files));
    let segments = segments(&dataset, BLOOM_INDEX).await;
    assert_eq!(segments.len(), 1);
    assert_eq!(
        coverage(&segments),
        *dataset.table_state().fragment_bitmap.as_ref()
    );
    assert_bloom_answers(&dataset, &(0..250).collect::<Vec<_>>()).await;
}

/// Rewrite the `value` of row `id`, in its 50-row fragment, to `id * 100`
/// in place, as a `RewriteColumns` update does.
async fn rewrite_value(dataset: Dataset, uri: &str, id: i32) -> Dataset {
    let (fragment_id, offset) = (id as u64 / 50, id as u64 % 50);
    rewrite_values(dataset, uri, fragment_id, &[offset], &[Some(id * 100)]).await
}

#[rstest::rstest]
#[case::unchanged(false, None, None, false)]
#[case::changed_after_merge(false, Some(1), None, false)]
#[case::built_after_change(true, None, None, false)]
#[case::standalone_append(false, None, Some(false), false)]
#[case::detached_append(false, None, Some(true), false)]
#[case::standalone_stale_append(false, Some(1), Some(false), false)]
#[case::standalone_stale_build(false, Some(0), Some(false), false)]
#[case::detached_stale_build(false, Some(0), Some(true), false)]
#[case::standalone_restore(true, None, Some(false), true)]
#[case::detached_restore(true, None, Some(true), true)]
#[case::public_restore(true, None, None, true)]
#[tokio::test]
async fn test_mixed_version_zonemap_verifies_null_positions(
    #[case] change_before_build: bool,
    #[case] changed_after_merge: Option<u64>,
    #[case] standalone: Option<bool>,
    #[case] restore_after_merge: bool,
) {
    let dir = TempStrDir::default();
    let rows = if restore_after_merge { 100 } else { 50 };
    let mut dataset = write_dataset(dir.as_str(), rows, 50).await;
    let build_version = dataset.version_id();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
        .with_params(&serde_json::json!({"rows_per_zone": 50, "store_null_bitmap": true}));
    let first = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    if !restore_after_merge {
        append(&mut dataset, 50, 50).await;
    }
    // Values at offsets 2 and 3 are NULL and 53. Swap their positions
    // without changing the zone span, extrema, or null count.
    if change_before_build {
        dataset = rewrite_values(dataset, dir.as_str(), 1, &[2, 3], &[Some(53), None]).await;
    }
    let second = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    let merged = dataset
        .merge_existing_index_segments(vec![first, second])
        .await
        .unwrap();
    if restore_after_merge {
        assert_eq!(merged.dataset_version, build_version);
        dataset
            .checkout_version(build_version)
            .await
            .unwrap()
            .restore()
            .await
            .unwrap();
    }
    if let Some(fragment) = changed_after_merge {
        let values = if fragment == 0 {
            [None, Some(2)]
        } else {
            [Some(53), None]
        };
        rewrite_values(dataset, dir.as_str(), fragment, &[2, 3], &values).await;
    }

    let mut fresh = Dataset::open(dir.as_str()).await.unwrap();
    if let Some(detached) = standalone {
        assert_eq!(
            merged.fragment_bitmap,
            Some(RoaringBitmap::from_iter([0, 1]))
        );
        fresh
            .update_config([("staged_coverage_test", "true")])
            .await
            .unwrap();
        let uuid = merged.uuid;
        let transaction = TransactionBuilder::new(
            fresh.version_id(),
            Operation::CreateIndex {
                new_indices: vec![merged],
                removed_indices: vec![],
            },
        )
        .build();
        let committed = lance_table_runtime::CommitBuilder::new(fresh.table_view().to_table())
            .with_detached(detached)
            .execute(transaction)
            .await;
        if changed_after_merge.is_some() || restore_after_merge {
            let error = committed.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("unverified coverage"), "{error}");
        } else {
            let indices = committed.unwrap().load_index_metadata().await.unwrap();
            let segment = indices.iter().find(|segment| segment.uuid == uuid).unwrap();
            assert_eq!(
                segment.fragment_bitmap,
                Some(RoaringBitmap::from_iter([0, 1]))
            );
        }
        return;
    }
    fresh
        .commit_existing_index_segments(SCALAR_INDEX, "value", vec![merged])
        .await
        .unwrap();
    let expected = if changed_after_merge.is_some() || restore_after_merge {
        RoaringBitmap::from_iter([0])
    } else {
        RoaringBitmap::from_iter([0, 1])
    };
    assert_eq!(coverage(&segments(&fresh, SCALAR_INDEX).await), expected);
    let mut flat = fresh.scan();
    flat.filter("value IS NULL").unwrap();
    flat.use_scalar_index(false);
    flat.project(&["id"]).unwrap();
    let flat = flat.try_into_batch().await.unwrap();
    let mut flat_ids = flat["id"].as_primitive::<Int32Type>().values().to_vec();
    flat_ids.sort_unstable();
    let indexed_ids = ids_where(&fresh, "value IS NULL").await;
    assert_eq!(indexed_ids, flat_ids);
    if restore_after_merge {
        assert!(indexed_ids.contains(&52));
        assert!(!indexed_ids.contains(&53));
    }
}

#[rstest::rstest]
#[tokio::test]
async fn test_mixed_version_zonemap_cannot_publish_on_its_oldest_input(
    #[values(false, true)] with_index_hook: bool,
    #[values(false, true)] restore_latest: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = write_dataset(dir.as_str(), 100, 50).await;
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
        .with_params(&serde_json::json!({"rows_per_zone": 50, "store_null_bitmap": true}));
    let first = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let base = dataset.clone();
    let mut later = rewrite_values(dataset, dir.as_str(), 1, &[2, 3], &[Some(53), None]).await;
    let second = CreateIndexBuilder::new(&mut later, &["value"], IndexType::ZoneMap, &params)
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    let merged = later
        .merge_existing_index_segments(vec![first.clone(), second])
        .await
        .unwrap();
    assert_eq!(merged.dataset_version, base.version_id());
    assert_eq!(
        merged.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 1]))
    );
    if restore_latest {
        base.clone().restore().await.unwrap();
    }
    let publish = |index| {
        let transaction = TransactionBuilder::new(
            base.version_id(),
            Operation::CreateIndex {
                new_indices: vec![index],
                removed_indices: vec![],
            },
        )
        .build();
        let base = base.clone();
        async move {
            if with_index_hook {
                lance::dataset::write::CommitBuilder::new(Arc::new(base))
                    .with_detached(true)
                    .execute(transaction)
                    .await
                    .map(|_| ())
            } else {
                lance_table_runtime::CommitBuilder::new(base.table_view().to_table())
                    .with_detached(true)
                    .execute(transaction)
                    .await
                    .map(|_| ())
            }
        }
    };
    let error = publish(merged).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(
        error
            .to_string()
            .contains("unverified coverage of fragment 1"),
        "{error}"
    );
    publish(first).await.unwrap();
}

#[rstest::rstest]
#[case::recorded(true)]
#[case::legacy(false)]
#[tokio::test]
async fn test_srid_fri_rejects_zonemap_from_detached_rewrite(#[case] with_receipt: bool) {
    let dir = TempStrDir::default();
    let rows = batch(0, 200);
    let reader = RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema());
    let mut base = Dataset::write(
        reader,
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..params(50)
        }),
    )
    .await
    .unwrap();
    compact_files(
        &mut base,
        CompactionOptions {
            target_rows_per_fragment: 100,
            excluded_fragment_ids: vec![0, 1],
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    cleanup_frag_reuse_index(&mut base).await.unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
        .with_params(&serde_json::json!({"rows_per_zone": 50, "store_null_bitmap": true}));
    base.create_index(
        &["value"],
        IndexType::ZoneMap,
        Some(SCALAR_INDEX.into()),
        &params,
        false,
    )
    .await
    .unwrap();
    let current = base.load_indices_by_name(SCALAR_INDEX).await.unwrap();
    let first = CreateIndexBuilder::new(&mut base, &["value"], IndexType::ZoneMap, &params)
        .name(SCALAR_INDEX.into())
        .replace(true)
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let rewrite = rewrite_values_operation(&base, 1, &[2, 3], &[Some(53), None]).await;
    let mut other = CommitBuilder::new(Arc::new(base.clone()))
        .with_detached(true)
        .execute(Transaction::new(base.version_id(), rewrite, None))
        .await
        .unwrap();
    let second = CreateIndexBuilder::new(&mut other, &["value"], IndexType::ZoneMap, &params)
        .name(SCALAR_INDEX.into())
        .replace(true)
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    let stale = other
        .merge_existing_index_segments(vec![first.clone(), second.clone()])
        .await
        .unwrap();
    assert_eq!(stale.dataset_version, base.version_id());
    let sources = RoaringBitmap::from_iter([0, 1]);
    assert_eq!(stale.fragment_bitmap.as_ref(), Some(&sources));
    if !with_receipt {
        let receipt = base
            .indices_dir()
            .join(stale.uuid.to_string())
            .join(STAGED_COVERAGE_FILE);
        base.table_state()
            .object_store
            .inner
            .delete(&receipt)
            .await
            .unwrap();
    }

    let publish = |index, detached| {
        CommitBuilder::new(Arc::new(base.clone()))
            .with_detached(detached)
            .execute(Transaction::new(
                base.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![index],
                    removed_indices: current.clone(),
                },
                None,
            ))
    };
    let expected: Vec<_> = (3..200).step_by(7).collect();
    let valid = publish(first, true).await.unwrap();
    assert_srid_zonemap_null_ids(&valid, &expected).await;
    for detached in [false, true] {
        let result = publish(stale.clone(), detached).await;
        if let Ok(published) = &result {
            assert_srid_zonemap_null_ids(published, &expected).await;
        }
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let latest = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(latest.version_id(), base.version_id());
        assert_eq!(
            latest.load_indices_by_name(SCALAR_INDEX).await.unwrap()[0].uuid,
            current[0].uuid
        );
    }
    let error = publish(second, true).await.unwrap_err();
    assert!(
        error.to_string().contains("different detached snapshot"),
        "{error}"
    );
    base.merge_existing_index_segments(vec![stale.clone()])
        .await
        .unwrap_err();

    let excluded_fragment_ids = base
        .fragments()
        .iter()
        .filter(|fragment| fragment.id > 1)
        .map(|fragment| fragment.id as u32)
        .collect();
    compact_files(
        &mut base,
        CompactionOptions {
            target_rows_per_fragment: 100,
            excluded_fragment_ids,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(sources.is_disjoint(base.fragment_bitmap().as_ref()));
    let reuse = base
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap();
    let mut projected = sources.clone();
    reuse.remap_fragment_bitmap(&mut projected).unwrap();
    assert_eq!(projected.len(), 1);
    assert!(projected.is_subset(base.fragment_bitmap().as_ref()));
    base.merge_existing_index_segments(vec![stale])
        .await
        .unwrap_err();
    let registered = base.load_indices_by_name(SCALAR_INDEX).await.unwrap();
    assert_eq!(registered[0].uuid, current[0].uuid);
    assert!(projected.is_subset(registered[0].fragment_bitmap.as_ref().unwrap()));
    let valid = base
        .merge_existing_index_segments(registered.clone())
        .await
        .unwrap();
    assert!(projected.is_subset(valid.fragment_bitmap.as_ref().unwrap()));
    let merged_uuid = valid.uuid;
    let published = CommitBuilder::new(Arc::new(base.clone()))
        .execute(Transaction::new(
            base.version_id(),
            Operation::CreateIndex {
                new_indices: vec![valid],
                removed_indices: registered,
            },
            None,
        ))
        .await
        .unwrap();
    let segment = published.load_indices_by_name(SCALAR_INDEX).await.unwrap();
    assert_eq!(segment[0].uuid, merged_uuid);
    assert_srid_zonemap_null_ids(&published, &expected).await;
}

#[rstest::rstest]
#[case::attached(false)]
#[case::detached(true)]
#[tokio::test]
async fn test_srid_fri_raw_publication_checks_rewritten_sources(
    #[case] detached: bool,
    #[values(IndexType::ZoneMap, IndexType::BTree)] index_type: IndexType,
) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let rows = batch(0, 100);
    let reader = RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema());
    let mut base = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..params(50)
        }),
    )
    .await
    .unwrap();
    let params = srid_test_index_params(index_type);
    let stale = CreateIndexBuilder::new(&mut base, &["value"], index_type, &params)
        .name(SCALAR_INDEX.into())
        .execute_uncommitted()
        .await
        .unwrap();
    // Keep the zone statistics and null count while moving one null.
    let mut base = rewrite_values(base, uri, 1, &[2, 3], &[Some(53), None]).await;
    let fresh = CreateIndexBuilder::new(&mut base, &["value"], index_type, &params)
        .name(SCALAR_INDEX.into())
        .execute_uncommitted()
        .await
        .unwrap();
    let sources = RoaringBitmap::from_iter([0, 1]);
    assert_eq!(stale.fragment_bitmap.as_ref(), Some(&sources));
    assert_eq!(fresh.fragment_bitmap.as_ref(), Some(&sources));
    compact_files(
        &mut base,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let reuse = base
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap();
    assert!(sources.is_disjoint(base.fragment_bitmap().as_ref()));
    let mut projected = sources;
    reuse.remap_fragment_bitmap(&mut projected).unwrap();
    assert_eq!(&projected, base.fragment_bitmap().as_ref());

    let publish = |index| {
        CommitBuilder::new(Arc::new(base.clone()))
            .with_detached(detached)
            .execute(Transaction::new(
                base.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![index],
                    removed_indices: vec![],
                },
                None,
            ))
    };
    let expected: Vec<_> = (3..100)
        .step_by(7)
        .map(|id| if id == 52 { 53 } else { id })
        .collect();
    let result = publish(stale).await;
    if let Ok(published) = &result {
        assert_srid_index_ids(published, index_type, "value IS NULL", &expected).await;
    }
    let error = result.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("retired source coverage"),
        "{error}"
    );
    let latest = Dataset::open(uri).await.unwrap();
    assert_eq!(latest.version_id(), base.version_id());
    assert!(
        latest
            .load_indices_by_name(SCALAR_INDEX)
            .await
            .unwrap()
            .is_empty()
    );

    let valid = publish(fresh).await.unwrap();
    assert_srid_index_ids(&valid, index_type, "value IS NULL", &expected).await;
}

#[rstest::rstest]
#[case::separate_destination(101)]
#[case::shared_destination(52)]
#[tokio::test]
async fn test_srid_fri_merge_keeps_only_each_sources_rows(
    #[case] rewritten_id: i32,
    #[values(IndexType::ZoneMap, IndexType::BTree)] index_type: IndexType,
) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let rows = batch(0, 150);
    let reader = RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema());
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..params(50)
        }),
    )
    .await
    .unwrap();
    let params = srid_test_index_params(index_type);
    dataset
        .create_index(
            &["value"],
            index_type,
            Some(SCALAR_INDEX.into()),
            &params,
            false,
        )
        .await
        .unwrap();
    assert!(value_is_null(rewritten_id));
    let rewritten_fragment = (rewritten_id / 50) as u32;
    let mut dataset = rewrite_value(dataset, uri, rewritten_id).await;
    let mut originals = dataset.load_indices_by_name(SCALAR_INDEX).await.unwrap();
    assert_eq!(originals.len(), 1);
    assert!(
        !originals[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .contains(rewritten_fragment)
    );
    let fresh = CreateIndexBuilder::new(&mut dataset, &["value"], index_type, &params)
        .name(SCALAR_INDEX.into())
        .replace(true)
        .fragments(vec![rewritten_fragment])
        .execute_uncommitted()
        .await
        .unwrap();

    // The default planner splits at registered index coverage boundaries.
    // An explicit distributed rewrite can combine these scalar sources.
    let options = CompactionOptions {
        target_rows_per_fragment: 100,
        defer_index_remap: true,
        ..Default::default()
    };
    let task = CompactionTask {
        task: TaskData::rewrite_fragments(dataset.fragments()[..2].to_vec()),
        read_version: dataset.version_id(),
        options: options.clone(),
    };
    let rewrite = task.execute(&dataset).await.unwrap();
    assert_eq!(rewrite.new_fragments.len(), 1);
    commit_compaction(
        &mut dataset,
        vec![rewrite],
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .unwrap();
    assert!(!dataset.fragment_bitmap().contains(0));
    assert!(!dataset.fragment_bitmap().contains(1));
    let registered = dataset.load_indices_by_name(SCALAR_INDEX).await.unwrap();
    if rewritten_fragment == 2 {
        // Exercise the public projection when the old source fully covers
        // the compacted group. In the split case the individual listing
        // does not retain that projection, so use the saved source bitmap.
        originals.clone_from(&registered);
    }
    originals.push(fresh);
    let merged = dataset
        .merge_existing_index_segments(originals)
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap.as_ref(),
        Some(dataset.fragment_bitmap().as_ref())
    );
    let merged_uuid = merged.uuid;
    let published = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![merged],
                removed_indices: registered,
            },
            None,
        ))
        .await
        .unwrap();
    assert_eq!(
        published
            .load_index_by_name(SCALAR_INDEX)
            .await
            .unwrap()
            .unwrap()
            .uuid,
        merged_uuid
    );
    let nulls: Vec<_> = (0..150)
        .filter(|&id| value_is_null(id) && id != rewritten_id)
        .collect();
    let non_nulls: Vec<_> = (0..150)
        .filter(|&id| !value_is_null(id) || id == rewritten_id)
        .collect();
    assert_srid_index_ids(&published, index_type, "value IS NULL", &nulls).await;
    assert_srid_index_ids(&published, index_type, "value IS NOT NULL", &non_nulls).await;
}

#[rstest::rstest]
#[case::index_dropped(true, false)]
#[case::compacted_again(false, false)]
#[case::physical_listing_then_index_dropped(true, true)]
#[tokio::test]
async fn test_srid_fri_merge_saved_projection(
    #[case] drop_index: bool,
    #[case] save_before_compaction: bool,
    #[values(IndexType::BTree, IndexType::ZoneMap)] index_type: IndexType,
) {
    let dir = TempStrDir::default();
    let rows = batch(0, 200);
    let reader = RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema());
    let mut dataset = Dataset::write(
        reader,
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..params(50)
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["value"],
            index_type,
            Some(SCALAR_INDEX.into()),
            &srid_test_index_params(index_type),
            false,
        )
        .await
        .unwrap();

    let physical = if save_before_compaction {
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("sibling".into()),
                &srid_test_index_params(IndexType::BTree),
                false,
            )
            .await
            .unwrap();
        Some(segments(&dataset, SCALAR_INDEX).await)
    } else {
        None
    };
    let options = CompactionOptions {
        target_rows_per_fragment: 100,
        defer_index_remap: true,
        excluded_fragment_ids: [2, 3].into_iter().collect(),
        ..Default::default()
    };
    compact_files(&mut dataset, options.clone(), None)
        .await
        .unwrap();
    let saved = match physical {
        Some(physical) => physical,
        None => segments(&dataset, SCALAR_INDEX).await,
    };
    assert_eq!(saved.len(), 1);
    let expected = if save_before_compaction {
        RoaringBitmap::from_iter([0, 1, 2, 3])
    } else {
        RoaringBitmap::from_iter([2, 3, 4])
    };
    assert_eq!(saved[0].fragment_bitmap.as_ref(), Some(&expected));
    let removed_indices = if drop_index {
        dataset.drop_index(SCALAR_INDEX).await.unwrap();
        assert!(
            dataset
                .load_indices_by_name(SCALAR_INDEX)
                .await
                .unwrap()
                .is_empty()
        );
        Vec::new()
    } else {
        compact_files(
            &mut dataset,
            CompactionOptions {
                excluded_fragment_ids: [4].into_iter().collect(),
                ..options
            },
            None,
        )
        .await
        .unwrap();
        let current = dataset.load_indices_by_name(SCALAR_INDEX).await.unwrap();
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].uuid, saved[0].uuid);
        assert_eq!(
            current[0].fragment_bitmap.as_ref(),
            Some(&RoaringBitmap::from_iter([4, 5]))
        );
        current
    };
    let merged = dataset.merge_existing_index_segments(saved).await.unwrap();
    assert_eq!(
        merged.fragment_bitmap.as_ref(),
        Some(dataset.fragment_bitmap().as_ref())
    );
    let published = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![merged],
                removed_indices,
            },
            None,
        ))
        .await
        .unwrap();
    let nulls: Vec<_> = (0..200).filter(|&id| value_is_null(id)).collect();
    let non_nulls: Vec<_> = (0..200).filter(|&id| !value_is_null(id)).collect();
    assert_srid_index_ids(&published, index_type, "value IS NULL", &nulls).await;
    assert_srid_index_ids(&published, index_type, "value IS NOT NULL", &non_nulls).await;
}

async fn assert_srid_zonemap_null_ids(dataset: &Dataset, expected: &[i32]) {
    assert_srid_index_ids(dataset, IndexType::ZoneMap, "value IS NULL", expected).await;
}

#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
async fn test_srid_fri_merge_after_local_zonemap_optimize(#[case] index_type: IndexType) {
    let dir = TempStrDir::default();
    let mut dataset = write_srid_dataset(dir.as_str(), 100).await;
    let params = match index_type {
        IndexType::ZoneMap => ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::json!({"rows_per_zone": 80, "store_null_bitmap": true})),
        IndexType::BloomFilter => ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter)
            .with_params(&serde_json::json!({"number_of_items": 80, "probability": 0.01})),
        other => unreachable!("unexpected index type {other:?}"),
    };
    dataset
        .create_index(
            &["value"],
            index_type,
            Some(SCALAR_INDEX.into()),
            &params,
            false,
        )
        .await
        .unwrap();
    let original = segments(&dataset, SCALAR_INDEX).await.remove(0);
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let compacted = dataset.fragment_bitmap().as_ref().clone();
    assert_eq!(compacted.len(), 1);
    assert!(compacted.is_disjoint(original.fragment_bitmap.as_ref().unwrap()));
    append(&mut dataset, 50, 50).await;
    dataset
        .optimize_indices(&OptimizeOptions::merge(1))
        .await
        .unwrap();
    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    assert!(
        dataset
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .is_some()
    );
    let optimized = segments(&dataset, SCALAR_INDEX).await;
    assert_eq!(optimized.len(), 1);
    assert_ne!(optimized[0].uuid, original.uuid);
    assert_eq!(optimized[0].dataset_version, original.dataset_version);
    let stored = dataset
        .table_view()
        .to_table()
        .load_index_metadata()
        .await
        .unwrap();
    let stored = stored
        .iter()
        .find(|segment| segment.uuid == optimized[0].uuid)
        .unwrap();
    assert_eq!(
        stored.fragment_bitmap.as_ref(),
        Some(dataset.fragment_bitmap().as_ref())
    );

    let merged = dataset
        .merge_existing_index_segments(optimized.clone())
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap.as_ref(),
        Some(dataset.fragment_bitmap().as_ref())
    );
    let published = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![merged],
                removed_indices: optimized,
            },
            None,
        ))
        .await
        .unwrap();
    let nulls: Vec<_> = (0..150).filter(|&id| value_is_null(id)).collect();
    assert_srid_index_ids(&published, index_type, "value IS NULL", &nulls).await;
    for v in 0..150 {
        let expected: &[i32] = if value_is_null(v) { &[] } else { &[v] };
        assert_srid_index_ids(&published, index_type, &format!("value = {v}"), expected).await;
    }
}

#[rstest::rstest]
#[case::zonemap_after_compact(IndexType::ZoneMap, true, false, true)]
#[case::btree_after_compact(IndexType::BTree, true, false, true)]
#[case::btree_same_snapshot(IndexType::BTree, false, false, true)]
#[case::btree_after_restore_and_compact(IndexType::BTree, true, true, true)]
#[case::btree_without_receipt_after_restore(IndexType::BTree, true, true, false)]
#[tokio::test]
async fn test_srid_fri_raw_publication_checks_merge_build_snapshot(
    #[case] index_type: IndexType,
    #[case] rewrite: bool,
    #[case] restore: bool,
    #[case] with_receipt: bool,
) {
    let dir = TempStrDir::default();
    let mut base = write_srid_dataset(dir.as_str(), 100).await;
    base.create_index(
        &["id"],
        IndexType::BTree,
        Some("sibling".into()),
        &srid_test_index_params(IndexType::BTree),
        false,
    )
    .await
    .unwrap();
    let first = staged_value_index(&mut base, index_type, vec![0]).await;
    let mut current = if rewrite {
        rewrite_values(base.clone(), dir.as_str(), 1, &[3], &[Some(555)]).await
    } else {
        base.clone()
    };
    let second = staged_value_index(&mut current, index_type, vec![1]).await;
    let merged = current
        .merge_existing_index_segments(vec![first, second])
        .await
        .unwrap();
    assert_eq!(merged.dataset_version, base.version_id());
    let physical = RoaringBitmap::from_iter([0, 1]);
    assert_eq!(merged.fragment_bitmap.as_ref(), Some(&physical));
    if !with_receipt {
        remove_staged_coverage_receipt(&current, &merged).await;
    }
    if restore {
        base.restore().await.unwrap();
        current = base;
    }
    compact_files(
        &mut current,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let live = current.fragment_bitmap().as_ref();
    assert_eq!(live.len(), 1);
    assert!(live.is_disjoint(&physical));
    let reuse = current
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap();
    let mut projected = physical.clone();
    reuse.remap_fragment_bitmap(&mut projected).unwrap();
    assert_eq!(&projected, live);
    let index_uuid = merged.uuid;
    let result = CommitBuilder::new(Arc::new(current.clone()))
        .execute(Transaction::new(
            current.version_id(),
            Operation::CreateIndex {
                new_indices: vec![merged.clone()],
                removed_indices: vec![],
            },
            None,
        ))
        .await;
    if restore {
        if let Ok(published) = &result {
            assert_srid_index_ids(published, index_type, "value = 53", &[53]).await;
            assert_srid_index_ids(published, index_type, "value = 555", &[]).await;
        }
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        let diagnostic = if with_receipt {
            "unverified fragments"
        } else {
            "no verified build snapshot"
        };
        assert!(error.to_string().contains(diagnostic), "{error}");
        let latest = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(latest.version_id(), current.version_id());
        assert!(segments(&latest, SCALAR_INDEX).await.is_empty());
        assert_eq!(ids_where(&current, "value = 53").await, vec![53]);
        assert!(ids_where(&current, "value = 555").await.is_empty());
        return;
    }
    let published = result.unwrap();
    let stored = published
        .table_view()
        .to_table()
        .load_index_metadata()
        .await
        .unwrap();
    let stored = stored
        .iter()
        .find(|segment| segment.uuid == index_uuid)
        .unwrap();
    assert_eq!(stored.fragment_bitmap.as_ref(), Some(&physical));
    assert_eq!(coverage(&segments(&published, SCALAR_INDEX).await), *live);
    let remerged = current
        .merge_existing_index_segments(vec![merged])
        .await
        .unwrap();
    assert_eq!(remerged.fragment_bitmap.as_ref(), Some(live));
    let nulls: Vec<_> = (0..100).filter(|&id| value_is_null(id)).collect();
    assert_srid_index_ids(&published, index_type, "value IS NULL", &nulls).await;
    if index_type == IndexType::BTree {
        let (original, updated): (&[i32], &[i32]) =
            if rewrite { (&[], &[53]) } else { (&[53], &[]) };
        assert_srid_index_ids(&published, index_type, "value = 53", original).await;
        assert_srid_index_ids(&published, index_type, "value = 555", updated).await;
    }
}

#[tokio::test]
async fn test_srid_btree_merge_keeps_coverage_for_caller_uuid_without_fri() {
    let dir = TempStrDir::default();
    let mut dataset = write_srid_dataset(dir.as_str(), 100).await;
    let index_type = IndexType::BTree;
    let uuid = Uuid::new_v4();
    let source = CreateIndexBuilder::new(
        &mut dataset,
        &["value"],
        index_type,
        &srid_test_index_params(index_type),
    )
    .name(SCALAR_INDEX.into())
    .index_uuid(uuid)
    .execute_uncommitted()
    .await
    .unwrap();
    assert_eq!(source.uuid, uuid);
    let live = dataset.fragment_bitmap().as_ref();
    assert_eq!(source.fragment_bitmap.as_ref(), Some(live));
    let merged = dataset
        .merge_existing_index_segments(vec![source])
        .await
        .unwrap();
    assert_eq!(merged.fragment_bitmap.as_ref(), Some(live));
    let receipt = dataset
        .indice_files_dir(&merged)
        .unwrap()
        .join(merged.uuid.to_string())
        .join(STAGED_COVERAGE_FILE);
    assert!(
        !dataset
            .object_store_for_index(&merged)
            .await
            .unwrap()
            .exists(&receipt)
            .await
            .unwrap()
    );
    let published = CommitBuilder::new(Arc::new(dataset.clone()))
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
    assert_eq!(coverage(&segments(&published, SCALAR_INDEX).await), *live);
    let nulls: Vec<_> = (0..100).filter(|&id| value_is_null(id)).collect();
    let non_nulls: Vec<_> = (0..100).filter(|&id| !value_is_null(id)).collect();
    assert_srid_index_ids(&published, index_type, "value IS NULL", &nulls).await;
    assert_srid_index_ids(&published, index_type, "value IS NOT NULL", &non_nulls).await;
    for v in 0..100 {
        let expected: &[i32] = if value_is_null(v) { &[] } else { &[v] };
        assert_srid_index_ids(&published, index_type, &format!("value = {v}"), expected).await;
    }
}

#[derive(Clone, Copy, Debug)]
enum DetachedBTreeOrigin {
    PreprocessedMixed,
    ExplicitUuidMixed,
    RecordedMixed,
    SameDetached,
}

#[rstest::rstest]
#[case::preprocessed_mixed_merge(DetachedBTreeOrigin::PreprocessedMixed)]
#[case::explicit_uuid_mixed_merge(DetachedBTreeOrigin::ExplicitUuidMixed)]
#[case::recorded_mixed_merge(DetachedBTreeOrigin::RecordedMixed)]
#[case::same_detached_snapshot_merge(DetachedBTreeOrigin::SameDetached)]
#[tokio::test]
async fn test_srid_detached_btree_cannot_overwrite_attached_before_fri(
    #[case] origin: DetachedBTreeOrigin,
) {
    use futures::TryStreamExt;
    use lance::dataset::scanner::ColumnOrdering;

    async fn build_preprocessed_on_detached(
        detached: &mut Dataset,
        btree_params: &ScalarIndexParams,
    ) -> IndexMetadata {
        let fragment_meta = detached.get_fragment(1).unwrap().metadata().clone();
        let mut scan = detached.scan();
        scan.with_fragments(vec![fragment_meta])
            .order_by(Some(vec![ColumnOrdering::asc_nulls_first(
                "value".to_string(),
            )]))
            .unwrap()
            .with_row_address()
            .project_with_transform(&[("value", "value")])
            .unwrap();
        let sorted_batches: Vec<RecordBatch> = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let schema = sorted_batches[0].schema();
        let reader = RecordBatchIterator::new(sorted_batches.into_iter().map(Ok), schema);
        CreateIndexBuilder::new(detached, &["value"], IndexType::BTree, btree_params)
            .name(SCALAR_INDEX.into())
            .fragments(vec![1])
            .preprocessed_data(Box::new(reader))
            .execute_uncommitted()
            .await
            .unwrap()
    }

    async fn scan_ids(dataset: &Dataset, filter: &str, use_index: bool) -> Vec<i32> {
        let mut scan = dataset.scan();
        scan.filter(filter)
            .unwrap()
            .project(&["id"])
            .unwrap()
            .use_scalar_index(use_index);
        let batch = scan.try_into_batch().await.unwrap();
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        ids
    }

    async fn assert_full_scan_parity(dataset: &Dataset) {
        let nulls: Vec<_> = (0..200).filter(|&id| value_is_null(id)).collect();
        let non_nulls: Vec<_> = (0..200).filter(|&id| !value_is_null(id)).collect();
        for (filter, expected) in [
            ("value IS NULL", nulls.as_slice()),
            ("value IS NOT NULL", non_nulls.as_slice()),
            ("value = 53", &[53][..]),
            ("value = 555", &[][..]),
        ] {
            let flat = scan_ids(dataset, filter, false).await;
            let indexed = scan_ids(dataset, filter, true).await;
            assert_eq!(flat, expected, "flat scan mismatch for {filter}");
            assert_eq!(
                indexed, flat,
                "indexed vs flat scan mismatch for {filter}: indexed={indexed:?}, flat={flat:?}"
            );
        }
        for v in 0..200 {
            let filter = format!("value = {v}");
            let expected: &[i32] = if value_is_null(v) { &[] } else { &[v] };
            let flat = scan_ids(dataset, &filter, false).await;
            let indexed = scan_ids(dataset, &filter, true).await;
            assert_eq!(flat, expected, "flat scan mismatch for {filter}");
            assert_eq!(
                indexed, flat,
                "indexed vs flat scan mismatch for {filter}: indexed={indexed:?}, flat={flat:?}"
            );
        }
    }

    let dir = TempStrDir::default();
    let mut attached = write_srid_dataset(dir.as_str(), 200).await;
    let btree_params = srid_test_index_params(IndexType::BTree);
    attached
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("sibling".into()),
            &btree_params,
            false,
        )
        .await
        .unwrap();

    let first = staged_value_index(&mut attached, IndexType::BTree, vec![0]).await;

    let base_for_detached = if matches!(origin, DetachedBTreeOrigin::ExplicitUuidMixed) {
        // Drop fragment 0 on the detached lineage so a full-table explicit-UUID
        // BTree on the detached snapshot is disjoint from `first`'s fragment 0.
        CommitBuilder::new(Arc::new(attached.clone()))
            .with_detached(true)
            .execute(Transaction::new(
                attached.version_id(),
                Operation::Delete {
                    updated_fragments: vec![],
                    deleted_fragment_ids: vec![0],
                    predicate: "id < 50".to_string(),
                },
                None,
            ))
            .await
            .unwrap()
    } else {
        attached.clone()
    };
    let rewrite = rewrite_values_operation(&base_for_detached, 1, &[3], &[Some(555)]).await;
    let mut detached = CommitBuilder::new(Arc::new(base_for_detached.clone()))
        .with_detached(true)
        .execute(Transaction::new(
            base_for_detached.version_id(),
            rewrite,
            None,
        ))
        .await
        .unwrap();

    let merged = match origin {
        DetachedBTreeOrigin::PreprocessedMixed => {
            let second = build_preprocessed_on_detached(&mut detached, &btree_params).await;
            detached
                .merge_existing_index_segments(vec![first, second])
                .await
                .unwrap()
        }
        DetachedBTreeOrigin::ExplicitUuidMixed => {
            let second =
                CreateIndexBuilder::new(&mut detached, &["value"], IndexType::BTree, &btree_params)
                    .name(SCALAR_INDEX.into())
                    .index_uuid(Uuid::new_v4())
                    .execute_uncommitted()
                    .await
                    .unwrap();
            assert_eq!(
                second.fragment_bitmap,
                Some(RoaringBitmap::from_iter([1, 2, 3]))
            );
            detached
                .merge_existing_index_segments(vec![first, second])
                .await
                .unwrap()
        }
        DetachedBTreeOrigin::RecordedMixed => {
            let second = staged_value_index(&mut detached, IndexType::BTree, vec![1]).await;
            detached
                .merge_existing_index_segments(vec![first, second])
                .await
                .unwrap()
        }
        DetachedBTreeOrigin::SameDetached => {
            let second = build_preprocessed_on_detached(&mut detached, &btree_params).await;
            detached
                .merge_existing_index_segments(vec![second])
                .await
                .unwrap()
        }
    };

    let raw_result = CommitBuilder::new(Arc::new(attached.clone()))
        .execute(Transaction::new(
            attached.version_id(),
            Operation::CreateIndex {
                new_indices: vec![merged.clone()],
                removed_indices: vec![],
            },
            None,
        ))
        .await;

    let mut after_publish = match raw_result {
        Ok(published) => {
            assert_full_scan_parity(&published).await;
            assert!(
                !coverage(&segments(&published, SCALAR_INDEX).await).contains(1),
                "detached fragment 1 must never become attached coverage"
            );
            published
        }
        Err(error) => {
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            let latest = Dataset::open(dir.as_str()).await.unwrap();
            assert_eq!(latest.version_id(), attached.version_id());
            assert!(segments(&latest, SCALAR_INDEX).await.is_empty());
            assert_full_scan_parity(&latest).await;

            let mut convenience = latest.clone();
            match convenience
                .commit_existing_index_segments(SCALAR_INDEX, "value", vec![merged.clone()])
                .await
            {
                Ok(()) => {
                    assert_full_scan_parity(&convenience).await;
                    assert!(
                        !coverage(&segments(&convenience, SCALAR_INDEX).await).contains(1),
                        "convenience commit must not retain detached fragment 1"
                    );
                    convenience
                }
                Err(conv_err) => {
                    assert!(matches!(conv_err, Error::InvalidInput { .. }), "{conv_err}");
                    let reopened = Dataset::open(dir.as_str()).await.unwrap();
                    assert_eq!(reopened.version_id(), attached.version_id());
                    assert!(segments(&reopened, SCALAR_INDEX).await.is_empty());
                    reopened
                }
            }
        }
    };

    let fresh = CreateIndexBuilder::new(
        &mut after_publish,
        &["value"],
        IndexType::BTree,
        &btree_params,
    )
    .name(SCALAR_INDEX.into())
    .replace(true)
    .fragments(vec![2, 3])
    .execute_uncommitted()
    .await
    .unwrap();

    compact_files(
        &mut after_publish,
        CompactionOptions {
            target_rows_per_fragment: 100,
            excluded_fragment_ids: [0, 1].into_iter().collect(),
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let live = after_publish.fragment_bitmap().as_ref().clone();
    let kept_live = RoaringBitmap::from_iter([0, 1]);
    let compacted = &live - &kept_live;
    assert_eq!(compacted.len(), 1);
    assert!(kept_live.is_subset(&live));

    let existing = segments(&after_publish, SCALAR_INDEX).await;
    let v0_inputs = if existing.is_empty() {
        match after_publish
            .merge_existing_index_segments(vec![merged, fresh.clone()])
            .await
        {
            Ok(remerged) => {
                assert!(!remerged.fragment_bitmap.as_ref().unwrap().contains(1));
                (vec![remerged], vec![])
            }
            Err(err) => {
                assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
                let valid = after_publish
                    .merge_existing_index_segments(vec![fresh])
                    .await
                    .unwrap();
                (vec![valid], vec![])
            }
        }
    } else {
        let mut inputs = existing.clone();
        inputs.push(fresh);
        let remerged = after_publish
            .merge_existing_index_segments(inputs)
            .await
            .unwrap();
        assert!(!remerged.fragment_bitmap.as_ref().unwrap().contains(1));
        assert_eq!(remerged.fragment_bitmap.as_ref(), Some(&compacted));
        (vec![remerged], existing)
    };

    let v0_published = CommitBuilder::new(Arc::new(after_publish.clone()))
        .execute(Transaction::new(
            after_publish.version_id(),
            Operation::CreateIndex {
                new_indices: v0_inputs.0,
                removed_indices: v0_inputs.1,
            },
            None,
        ))
        .await
        .unwrap();
    assert!(!coverage(&segments(&v0_published, SCALAR_INDEX).await).contains(1));
    assert_eq!(
        coverage(&segments(&v0_published, SCALAR_INDEX).await),
        compacted
    );
    assert_srid_index_ids(&v0_published, IndexType::BTree, "value = 53", &[53]).await;
    assert_srid_index_ids(&v0_published, IndexType::BTree, "value = 555", &[]).await;
    assert_full_scan_parity(&v0_published).await;
}

/// A merge stamps its oldest input's version but can hold values written
/// after it. Merged again on that version, it must not be certified as
/// built there: a restore to that version would then serve the newer values.
#[rstest::rstest]
#[case::without_record(true)]
#[case::with_record(false)]
#[tokio::test]
async fn test_remerge_on_oldest_input_version_is_not_certified(#[case] delete_record: bool) {
    let dir = TempStrDir::default();
    let mut dataset = write_dataset(dir.as_str(), 100, 50).await;
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let first = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let base = dataset.clone();
    let mut later = rewrite_values(dataset, dir.as_str(), 1, &[3], &[Some(555)]).await;
    let new = CreateIndexBuilder::new(&mut later, &["value"], IndexType::BTree, &params)
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    let merged = later
        .merge_existing_index_segments(vec![first, new])
        .await
        .unwrap();
    assert_eq!(merged.dataset_version, base.version_id());
    if delete_record {
        // Older writers did not record the merge's build snapshot.
        let proof = later
            .indice_files_dir(&merged)
            .unwrap()
            .join(merged.uuid.to_string())
            .join(lance::index::test_util::STAGED_COVERAGE_FILE);
        later
            .object_store_for_index(&merged)
            .await
            .unwrap()
            .delete(&proof)
            .await
            .unwrap();
    }

    let remerged = base
        .merge_existing_index_segments(vec![merged])
        .await
        .unwrap();
    let mut restored = base.clone();
    restored.restore().await.unwrap();
    match restored
        .commit_existing_index_segments(SCALAR_INDEX, "value", vec![remerged])
        .await
    {
        Err(error) => assert!(error.to_string().contains("unverified coverage"), "{error}"),
        Ok(()) => {
            assert_eq!(ids_where(&restored, "value = 53").await, vec![53]);
            assert!(ids_where(&restored, "value = 555").await.is_empty());
        }
    }
}

#[rstest::rstest]
#[case::public_commit(false)]
#[case::raw_rebase_after_cleanup(true)]
#[tokio::test]
async fn test_historical_btree_coverage_needs_its_build_snapshot(
    #[case] raw_rebase_after_cleanup: bool,
) {
    use lance::dataset::cleanup::CleanupPolicyBuilder;
    use lance::dataset::write::CommitBuilder;

    let dir = TempStrDir::default();
    let mut dataset = write_dataset(dir.as_str(), 100, 50).await;
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let first = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let old = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    let base = dataset.clone();
    let mut later = rewrite_values(dataset, dir.as_str(), 1, &[3], &[Some(555)]).await;

    // This transaction starts after the write, so rebase never checks it.
    let error = lance::dataset::write::CommitBuilder::new(Arc::new(later.clone()))
        .execute(
            TransactionBuilder::new(
                later.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![old],
                    removed_indices: vec![],
                },
            )
            .build(),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("unverified coverage"), "{error}");

    let new = CreateIndexBuilder::new(&mut later, &["value"], IndexType::BTree, &params)
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    let merged = later
        .merge_existing_index_segments(vec![first, new])
        .await
        .unwrap();
    assert_eq!(merged.dataset_version, base.version_id());
    assert_eq!(
        merged.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 1]))
    );
    // Older writers did not record the merge's build snapshot.
    let proof = later
        .indice_files_dir(&merged)
        .unwrap()
        .join(merged.uuid.to_string())
        .join(lance::index::test_util::STAGED_COVERAGE_FILE);
    later
        .object_store_for_index(&merged)
        .await
        .unwrap()
        .delete(&proof)
        .await
        .unwrap();

    let mut restored = base;
    restored.restore().await.unwrap();
    if raw_rebase_after_cleanup {
        let build_version = merged.dataset_version;
        restored
            .tags()
            .create("build", build_version)
            .await
            .unwrap();
        let restore_version = restored.version_id();
        let latest = CommitBuilder::new(dir.as_str())
            .execute(
                TransactionBuilder::new(
                    restore_version,
                    Operation::ReserveFragments { num_fragments: 1 },
                )
                .build(),
            )
            .await
            .unwrap();
        let rewrite_version = later.version_id();
        let removed = latest
            .cleanup(
                CleanupPolicyBuilder::default()
                    .versions(vec![rewrite_version, restore_version])
                    .unwrap()
                    .build(),
            )
            .execute()
            .await
            .unwrap();
        assert_eq!(removed.old_versions, 2);
        let fresh = Dataset::open(dir.as_str()).await.unwrap();
        assert!(fresh.checkout_version(build_version).await.is_ok());
        assert!(fresh.checkout_version(rewrite_version).await.is_err());
        assert!(fresh.checkout_version(restore_version).await.is_err());
        assert_eq!(ids_where(&fresh, "value = 53").await, vec![53]);
        let result = CommitBuilder::new(Arc::new(fresh))
            .execute(
                TransactionBuilder::new(
                    build_version,
                    Operation::CreateIndex {
                        new_indices: vec![merged],
                        removed_indices: vec![],
                    },
                )
                .build(),
            )
            .await;
        match result {
            Err(error) => {
                assert!(matches!(error, Error::InvalidInput { .. }));
                assert!(error.to_string().contains("unverified coverage"), "{error}");
            }
            Ok(indexed) => {
                assert_eq!(ids_where(&indexed, "value = 53").await, vec![53]);
                assert!(ids_where(&indexed, "value = 555").await.is_empty());
            }
        }
        return;
    }
    restored
        .commit_existing_index_segments(SCALAR_INDEX, "value", vec![merged])
        .await
        .unwrap();
    assert_eq!(
        coverage(&segments(&restored, SCALAR_INDEX).await),
        RoaringBitmap::from_iter([0])
    );
    assert_eq!(ids_where(&restored, "value = 53").await, vec![53]);
    assert!(ids_where(&restored, "value = 555").await.is_empty());
}

#[rstest::rstest]
#[case::receipt_present(false)]
#[case::receipt_missing(true)]
#[tokio::test]
async fn test_v0_staged_btree_does_not_claim_restored_values(#[case] remove_receipt: bool) {
    let dir = TempStrDir::default();
    let mut dataset = write_dataset(dir.as_str(), 100, 50).await;
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("sibling".into()),
            &params,
            false,
        )
        .await
        .unwrap();
    let first = CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let mut restored = dataset.clone();
    let mut later = rewrite_values(dataset, dir.as_str(), 1, &[3], &[Some(555)]).await;
    let second = CreateIndexBuilder::new(&mut later, &["value"], IndexType::BTree, &params)
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    let merged = later
        .merge_existing_index_segments(vec![first, second])
        .await
        .unwrap();
    let uuid = merged.uuid;
    assert_eq!(merged.dataset_version, restored.version_id());
    if remove_receipt {
        let receipt = later
            .indice_files_dir(&merged)
            .unwrap()
            .join(uuid.to_string())
            .join(lance::index::test_util::STAGED_COVERAGE_FILE);
        later
            .object_store_for_index(&merged)
            .await
            .unwrap()
            .delete(&receipt)
            .await
            .unwrap();
    }

    restored.restore().await.unwrap();
    compact_files(
        &mut restored,
        CompactionOptions {
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let reuse = restored
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap();
    let mut destinations = RoaringBitmap::from_iter([0, 1]);
    reuse.remap_fragment_bitmap(&mut destinations).unwrap();
    assert_eq!(destinations.len(), 1);
    assert_eq!(&destinations, restored.fragment_bitmap().as_ref());

    restored
        .commit_existing_index_segments(SCALAR_INDEX, "value", vec![merged])
        .await
        .unwrap();
    assert!(
        segments(&restored, SCALAR_INDEX)
            .await
            .iter()
            .filter(|segment| segment.uuid == uuid)
            .all(|segment| segment
                .fragment_bitmap
                .as_ref()
                .is_none_or(|bitmap| bitmap.is_disjoint(&destinations)))
    );
    for (filter, expected) in [("value = 53", &[53][..]), ("value = 555", &[][..])] {
        let mut scan = restored.scan();
        scan.use_scalar_index(false)
            .filter(filter)
            .unwrap()
            .project(&["id"])
            .unwrap();
        let flat = scan.try_into_batch().await.unwrap();
        assert_eq!(
            flat["id"].as_primitive::<Int32Type>().values().as_ref(),
            expected
        );
        assert_eq!(ids_where(&restored, filter).await, expected);
    }
}

#[tokio::test]
async fn test_v0_staged_publication_checks_coverage_again_after_concurrent_trim() {
    use lance::dataset::index::frag_reuse::cleanup_frag_reuse_index;
    use lance::index::IntoIndexSegment;

    let dir = TempStrDir::default();
    let mut current = write_dataset(dir.as_str(), 100, 50).await;
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    current
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("sibling".into()),
            &params,
            false,
        )
        .await
        .unwrap();
    let staged = CreateIndexBuilder::new(&mut current, &["value"], IndexType::BTree, &params)
        .execute_uncommitted()
        .await
        .unwrap();
    compact_files(
        &mut current,
        CompactionOptions {
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    let mut stale = current.clone();
    let (transaction, requires_unchanged_snapshot) =
        lance::index::test_util::decide_segment_commit(
            &stale,
            SCALAR_INDEX,
            "value",
            vec![staged.clone().into_index_segment().unwrap()],
        )
        .await
        .unwrap();
    let Operation::CreateIndex { new_indices, .. } = transaction.operation else {
        panic!("expected a staged index commit");
    };
    assert!(requires_unchanged_snapshot);
    assert_eq!(new_indices[0].fragment_bitmap, staged.fragment_bitmap);

    current.drop_index("sibling").await.unwrap();
    cleanup_frag_reuse_index(&mut current).await.unwrap();
    let trimmed = current
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap();
    assert!(trimmed.details.versions.is_empty());
    stale
        .commit_existing_index_segments(SCALAR_INDEX, "value", vec![staged])
        .await
        .unwrap();
    assert!(stale.version_id() > current.version_id());
    assert!(coverage(&segments(&stale, SCALAR_INDEX).await).is_empty());
    assert_eq!(ids_where(&stale, "value = 53").await, vec![53]);
}

async fn overlay_value(dataset: &Dataset) -> Dataset {
    use lance::dataset::transaction::Transaction;
    use lance::dataset::write::CommitBuilder;
    use lance_core::{ROW_ADDR, utils::address::RowAddress};

    let value_field = dataset.schema().field("value").unwrap().id;
    let fragment = dataset.get_fragment(1).unwrap();
    let mut writer = fragment
        .write_overlay(&dataset.schema().project_by_ids(&[value_field], true))
        .await
        .unwrap();
    let overlay = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new(ROW_ADDR, DataType::UInt64, true),
            Field::new("value", DataType::Int32, true),
        ])),
        vec![
            Arc::new(UInt64Array::from(vec![u64::from(
                RowAddress::new_from_parts(1, 3),
            )])),
            Arc::new(Int32Array::from(vec![999])),
        ],
    )
    .unwrap();
    writer.write_batch(&overlay).await.unwrap();
    let group = writer.finish().await.unwrap().unwrap();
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

#[rstest::rstest]
#[case::merge_keeps_pre_overlay_entries(false)]
#[case::build_indexes_overlay_values(true)]
#[tokio::test]
async fn test_v0_staged_btree_coverage_after_overlay_is_folded(#[case] build_after_overlay: bool) {
    let dir = TempStrDir::default();
    let mut dataset = write_dataset(dir.as_str(), 100, 50).await;
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    for (column, name) in [("id", "sibling"), ("value", SCALAR_INDEX)] {
        dataset
            .create_index(
                &[column],
                IndexType::BTree,
                Some(name.into()),
                &params,
                false,
            )
            .await
            .unwrap();
    }
    let mut current = overlay_value(&dataset).await;
    let staged = if build_after_overlay {
        CreateIndexBuilder::new(&mut current, &["value"], IndexType::BTree, &params)
            .execute_uncommitted()
            .await
            .unwrap()
    } else {
        let registered = segments(&current, SCALAR_INDEX).await;
        assert_eq!(coverage(&registered), RoaringBitmap::from_iter([0, 1]));
        current
            .merge_existing_index_segments(registered)
            .await
            .unwrap()
    };
    assert_eq!(
        staged.dataset_version == current.version_id(),
        build_after_overlay
    );
    assert_eq!(
        staged.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 1]))
    );

    compact_files(
        &mut current,
        CompactionOptions {
            defer_index_remap: true,
            max_overlays_per_fragment: Some(0),
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(
        current
            .fragments()
            .iter()
            .all(|fragment| fragment.overlays.is_empty())
    );
    let mut destination = RoaringBitmap::from_iter([0, 1]);
    current
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap()
        .remap_fragment_bitmap(&mut destination)
        .unwrap();
    assert_eq!(destination.len(), 1);
    assert_eq!(&destination, current.fragment_bitmap().as_ref());
    current.drop_index(SCALAR_INDEX).await.unwrap();
    current
        .commit_existing_index_segments(SCALAR_INDEX, "value", vec![staged])
        .await
        .unwrap();

    for (filter, expected) in [("value = 53", &[][..]), ("value = 999", &[53][..])] {
        let mut scan = current.scan();
        scan.use_scalar_index(false)
            .filter(filter)
            .unwrap()
            .project(&["id"])
            .unwrap();
        let flat = scan.try_into_batch().await.unwrap();
        assert_eq!(
            flat["id"].as_primitive::<Int32Type>().values().as_ref(),
            expected
        );
        assert_eq!(ids_where(&current, filter).await, expected, "{filter}");
    }
    let expected = if build_after_overlay {
        destination
    } else {
        RoaringBitmap::new()
    };
    assert_eq!(coverage(&segments(&current, SCALAR_INDEX).await), expected);
}

#[rstest::rstest]
#[case::removes_overlay(false)]
#[case::restores_older_overlay(true)]
#[tokio::test]
async fn test_rebased_btree_withdraws_overlay_changed_by_cleaned_restore(
    #[case] restore_older_overlay: bool,
) {
    use lance::dataset::cleanup::{CleanupPolicyBuilder, cleanup_old_versions};
    use lance::dataset::transaction::Transaction;
    use lance::dataset::write::CommitBuilder;

    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let base = write_dataset(uri, 100, 50).await;
    let overlaid = overlay_value(&base).await;
    let (mut build, mut restored, build_value, restored_value) = if restore_older_overlay {
        let mut build = base;
        build.restore().await.unwrap();
        (build, overlaid, 53, 999)
    } else {
        (overlaid, base, 999, 53)
    };
    let build_filter = format!("value = {build_value}");
    let restored_filter = format!("value = {restored_value}");
    assert_eq!(ids_where(&build, &build_filter).await, vec![53]);
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let mut staged = Vec::new();
    for field in ["value", "id"] {
        staged.push(
            CreateIndexBuilder::new(&mut build, &[field], IndexType::BTree, &params)
                .name(format!("{field}_restore_idx"))
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }

    restored
        .tags()
        .create("restore_target", restored.version_id())
        .await
        .unwrap();
    build
        .tags()
        .create("build", build.version_id())
        .await
        .unwrap();
    restored.restore().await.unwrap();
    let restore_version = restored.version_id();
    let latest = CommitBuilder::new(uri)
        .execute(Transaction::new_from_version(
            restore_version,
            Operation::ReserveFragments { num_fragments: 1 },
        ))
        .await
        .unwrap();
    cleanup_old_versions(
        &latest,
        CleanupPolicyBuilder::default()
            .before_timestamp(chrono::Utc::now() + chrono::Duration::days(1))
            .error_if_tagged_old_versions(false)
            .build(),
    )
    .await
    .unwrap();
    let latest = Dataset::open(uri).await.unwrap();
    assert!(latest.checkout_version(restore_version).await.is_err());
    assert!(latest.checkout_version(build.version_id()).await.is_ok());
    assert_eq!(ids_where(&latest, &restored_filter).await, vec![53]);

    let indexed = CommitBuilder::new(Arc::new(latest))
        .execute(Transaction::new_from_version(
            build.version_id(),
            Operation::CreateIndex {
                new_indices: staged,
                removed_indices: vec![],
            },
        ))
        .await
        .unwrap();
    assert_eq!(ids_where(&indexed, &restored_filter).await, vec![53]);
    assert!(ids_where(&indexed, &build_filter).await.is_empty());
    assert_eq!(
        coverage(&segments(&indexed, "value_restore_idx").await),
        RoaringBitmap::from_iter([0])
    );
    assert_eq!(
        coverage(&segments(&indexed, "id_restore_idx").await),
        RoaringBitmap::from_iter([0, 1])
    );
}

#[rstest::rstest]
#[case::restores_older_overlay(true)]
#[case::commits_newer_overlay(false)]
#[tokio::test]
async fn test_btree_publication_from_latest_checks_overlay_watermark(
    #[case] restore_older_overlay: bool,
    #[values(false, true)] has_concurrent_append: bool,
) {
    use lance::dataset::transaction::Transaction;
    use lance::dataset::write::CommitBuilder;

    let dir = TempStrDir::default();
    let mut build = write_dataset(dir.as_str(), 100, 50).await;
    let older_overlay = if restore_older_overlay {
        let overlaid = overlay_value(&build).await;
        build.restore().await.unwrap();
        Some(overlaid)
    } else {
        None
    };
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let staged = CreateIndexBuilder::new(&mut build, &["value"], IndexType::BTree, &params)
        .name(SCALAR_INDEX.into())
        .execute_uncommitted()
        .await
        .unwrap();
    let latest = if let Some(mut overlaid) = older_overlay {
        overlaid.restore().await.unwrap();
        overlaid
    } else {
        overlay_value(&build).await
    };
    let read_version = latest.version_id();
    assert_eq!(ids_where(&latest, "value = 999").await, vec![53]);
    if has_concurrent_append {
        append(&mut latest.clone(), 50, 50).await;
    }

    // The transaction already read the overlay. An unrelated append
    // must not turn invalid coverage into a retryable conflict.
    let result = CommitBuilder::new(Arc::new(latest))
        .execute(Transaction::new_from_version(
            read_version,
            Operation::CreateIndex {
                new_indices: vec![staged],
                removed_indices: vec![],
            },
        ))
        .await;
    if restore_older_overlay {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("unverified coverage"), "{error}");
    } else {
        let indexed = result.unwrap();
        assert_eq!(ids_where(&indexed, "value = 999").await, vec![53]);
        assert!(ids_where(&indexed, "value = 53").await.is_empty());
        assert_eq!(
            coverage(&segments(&indexed, SCALAR_INDEX).await),
            RoaringBitmap::from_iter([0, 1])
        );
    }
}

/// A column rewrite takes the rewritten fragment out of the segment that
/// covered it. The merge leaves that fragment's old zones and null rows
/// out and indexes the fragment anew. A bounded optimize keeps the index
/// in one task for that, since a split would keep them: in the task that
/// folds the segment in alone, or in the segment left alone in its bin.
#[rstest::rstest]
#[case::unbounded(52, OptimizeOptions::merge(2))]
#[case::segment_in_the_build_bin(
    52,
    OptimizeOptions::merge(2)
        .max_rows_per_task(Some(25))
        .max_rows_per_segment(Some(100))
)]
#[case::segment_alone_in_its_bin(150, OptimizeOptions::merge(2).max_rows_per_segment(Some(50)))]
#[tokio::test]
async fn test_bloom_filter_merge_after_a_column_rewrite(
    #[case] rewritten: i32,
    #[case] options: OptimizeOptions,
) {
    let test_dir = TempStrDir::default();
    let dataset = bloom_dataset(&test_dir, 0).await;
    assert!(value_is_null(rewritten));
    let mut dataset = rewrite_value(dataset, test_dir.as_str(), rewritten).await;
    let fragment_id = rewritten as u64 / 50;
    assert!(!coverage(&segments(&dataset, BLOOM_INDEX).await).contains(fragment_id as u32));
    let other_files = [
        data_files(&dataset, 0..fragment_id),
        data_files(&dataset, fragment_id + 1..4),
    ]
    .concat();

    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&plan), vec![(0, vec![fragment_id as u32])]);
    assert_eq!(plan.tasks[0].old_segments.len(), 2);
    read_paths(&dataset);
    dataset.optimize_indices(&options).await.unwrap();
    let paths = read_paths(&dataset);
    assert!(
        read_any(&paths, &data_files(&dataset, fragment_id..fragment_id + 1)),
        "{paths:?}"
    );
    assert!(!read_any(&paths, &other_files), "{paths:?}");
    let segments = segments(&dataset, BLOOM_INDEX).await;
    assert_eq!(segments.len(), 1);
    assert_eq!(
        coverage(&segments),
        *dataset.table_state().fragment_bitmap.as_ref()
    );
    // One zone per fragment, so no old zone of the rewritten fragment is left.
    let index = dataset
        .open_scalar_index("value", &segments[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(index.statistics().unwrap()["num_blocks"], 4);
    assert_eq!(
        ids_where(&dataset, &format!("value = {}", rewritten * 100)).await,
        vec![rewritten]
    );
    let unchanged = (0..200)
        .filter(|id| *id != 1 && *id != rewritten)
        .collect::<Vec<_>>();
    assert_bloom_answers(&dataset, &unchanged).await;
}

/// A compaction that defers the index remap may move a rewritten
/// fragment's rows, and the fragment reuse index then translates its old
/// zones and null rows onto the new fragment. They keep a bounded optimize
/// in one task all the same.
#[tokio::test]
async fn test_bloom_filter_merge_after_a_column_rewrite_and_a_deferred_compaction() {
    let test_dir = TempStrDir::default();
    let dataset = bloom_dataset(&test_dir, 0).await;
    let mut dataset = rewrite_value(dataset, test_dir.as_str(), 150).await;
    // The deletions make fragment 3 the only one to compact.
    dataset.delete("id >= 190").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 50,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        *dataset.table_state().fragment_bitmap.as_ref(),
        RoaringBitmap::from_iter([0, 1, 2, 4])
    );
    let frag_reuse_index = dataset
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap();
    assert!(!fragment_reuse_affects_segments(
        &frag_reuse_index,
        segments(&dataset, BLOOM_INDEX).await.iter()
    ));

    let options = OptimizeOptions::merge(2).max_rows_per_segment(Some(90));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&plan), vec![(0, vec![4])]);
    assert_eq!(plan.tasks[0].old_segments.len(), 2);
    dataset.optimize_indices(&options).await.unwrap();
    assert_eq!(ids_where(&dataset, "value = 15000").await, vec![150]);
    let unchanged = (0..190)
        .filter(|id| *id != 1 && *id != 150)
        .collect::<Vec<_>>();
    assert_bloom_answers(&dataset, &unchanged).await;
}

/// A column rewrite leaves zones outside the segment's coverage. Once
/// that fragment is deleted, its zones no longer answer queries and do
/// not keep a bounded optimize in one task.
#[tokio::test]
async fn test_bloom_filter_segments_split_with_zones_of_a_deleted_fragment() {
    let test_dir = TempStrDir::default();
    let dataset = bloom_dataset(&test_dir, 0).await;
    let mut dataset = rewrite_value(dataset, test_dir.as_str(), 150).await;
    dataset.delete("id >= 150").await.unwrap(); // fragment 3
    let updated = segments(&dataset, BLOOM_INDEX).await.pop().unwrap();
    assert_eq!(
        updated.fragment_bitmap,
        Some(RoaringBitmap::from_iter([2u32]))
    );
    // One zone per fragment, the deleted fragment 3 included.
    let index = dataset
        .open_scalar_index("value", &updated.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(index.statistics().unwrap()["num_blocks"], 2);

    append(&mut dataset, 50, 25).await; // fragments 4 and 5
    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(25));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&plan), vec![(0, vec![4]), (0, vec![5])]);
    assert_eq!(plan.merges[0].old_segments.len(), 2);
}

/// Only a rebuild catches up a pending compaction remap, so the segments it
/// affects are rebuilt, in one task even when the optimize is bounded.
#[tokio::test]
async fn test_bloom_filter_segments_rebuild_under_a_pending_remap() {
    let test_dir = TempStrDir::default();
    let mut dataset = write_dataset(&test_dir, 100, 50).await;
    create_bloom_index(&mut dataset).await;
    append(&mut dataset, 100, 50).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let frag_reuse_index = dataset
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap();
    let old = segments(&dataset, BLOOM_INDEX).await;
    assert_eq!(old.len(), 2);
    assert!(fragment_reuse_affects_segments(
        &frag_reuse_index,
        old.iter()
    ));
    let compacted_files = data_files(&dataset, 0..u64::MAX);

    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(25));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), 1);
    assert_eq!(plan.tasks[0].old_segments.len(), 2);
    read_paths(&dataset);
    let merged = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, merged, &options)
        .await
        .unwrap();
    assert!(read_any(&read_paths(&dataset), &compacted_files));
    let segments = segments(&dataset, BLOOM_INDEX).await;
    assert_eq!(segments.len(), 1);
    assert!(!fragment_reuse_affects_segments(
        &frag_reuse_index,
        segments.iter()
    ));
    assert_eq!(
        coverage(&segments),
        *dataset.table_state().fragment_bitmap.as_ref()
    );
    assert_bloom_answers(&dataset, &(0..200).collect::<Vec<_>>()).await;
}

#[tokio::test]
async fn test_split_bloom_filter_merges_shallow_clone_segments() {
    let test_dir = TempStrDir::default();
    let mut source = bloom_dataset(&format!("{}/source", test_dir.as_str()), 50).await;
    let version = source.manifest.version;
    let mut dataset = source
        .shallow_clone(&format!("{}/clone", test_dir.as_str()), version, None)
        .await
        .unwrap();
    let old = segments(&dataset, BLOOM_INDEX).await;
    assert!(
        old.iter().all(|segment| segment.base_id.is_some()),
        "{old:?}"
    );

    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(25));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&plan), vec![(0, vec![4]), (0, vec![5])]);
    assert_eq!(plan.merges[0].old_segments, old);
    let merged = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, merged, &options)
        .await
        .unwrap();
    let segments = segments(&dataset, BLOOM_INDEX).await;
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].base_id, None);
    assert_eq!(
        coverage(&segments),
        *dataset.table_state().fragment_bitmap.as_ref()
    );
    let live = (0..250).filter(|id| *id != 1).collect::<Vec<_>>();
    assert_bloom_answers(&dataset, &live).await;
}

#[tokio::test]
async fn test_bloom_filter_merge_after_a_stable_row_id_update() {
    let test_dir = TempStrDir::default();
    let batch = batch(0, 100);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &test_dir,
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..params(50)
        }),
    )
    .await
    .unwrap();
    create_bloom_index(&mut dataset).await;
    append(&mut dataset, 100, 50).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let older = segments(&dataset, BLOOM_INDEX).await[0].uuid;
    let indexed_files = data_files(&dataset, 0..4);
    // The old copy of row 5 is deleted from fragment 0; the new one lands
    // in an unindexed fragment.
    let mut dataset = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 5")
        .unwrap()
        .set("value", "1000")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();

    // Each old segment fills its own bin, so the older one is left as it
    // is: a rewrite could not drop the deleted copy from its zones.
    // Executing the bounded plan commits only the new fragment, and the
    // index still answers for every row with the deletion filtered out.
    let bounded = OptimizeOptions::merge(2).max_rows_per_segment(Some(100));
    let plan = plan_optimize_indices(&dataset, &bounded).await.unwrap();
    assert_eq!(plan.tasks.len(), 1);
    assert!(
        plan.merges
            .iter()
            .all(|merge| merge.old_segments.iter().all(|old| old.uuid != older)),
        "{plan:?}"
    );
    let merged = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, merged, &bounded)
        .await
        .unwrap();
    let merged_segments = segments(&dataset, BLOOM_INDEX).await;
    assert_eq!(merged_segments.len(), 3);
    assert!(merged_segments.iter().any(|segment| segment.uuid == older));
    assert_eq!(
        coverage(&merged_segments),
        *dataset.table_state().fragment_bitmap.as_ref()
    );
    assert_eq!(ids_where(&dataset, "value = 1000").await, vec![5]);
    assert!(ids_where(&dataset, "value = 5").await.is_empty());
    let unchanged = (0..200).filter(|id| *id != 5).collect::<Vec<_>>();
    assert_bloom_answers(&dataset, &unchanged).await;

    // With no unindexed fragment left, an unset merge count is append only,
    // so name all three segments: the merge absorbs the older segment too,
    // which covers the deletion, without reading its data.
    read_paths(&dataset);
    dataset
        .optimize_indices(&OptimizeOptions::merge(3))
        .await
        .unwrap();
    let paths = read_paths(&dataset);
    assert!(!read_any(&paths, &indexed_files), "{paths:?}");
    let segments = segments(&dataset, BLOOM_INDEX).await;
    assert_eq!(segments.len(), 1);
    assert_eq!(
        coverage(&segments),
        *dataset.table_state().fragment_bitmap.as_ref()
    );
    assert_eq!(ids_where(&dataset, "value = 1000").await, vec![5]);
    assert_bloom_answers(&dataset, &unchanged).await;
}

#[rstest::rstest]
#[case::seeded_single_build(4, None, 1)]
#[case::seeded_multiple_builds(12, Some(16), 2)]
#[tokio::test]
async fn test_split_zonemap_merges_without_rescanning(
    #[case] appended_rows: usize,
    #[case] segment_limit: Option<u64>,
    #[case] expected_segments: usize,
) {
    let dir = TempStrDir::default();
    let mut dataset = write_dataset(dir.as_str(), 8, 4).await;
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
        .with_params(&serde_json::json!({"rows_per_zone": 2, "use_seeds": true}));
    let mut staged = Vec::new();
    for fragment in dataset.get_fragments() {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::ZoneMap, &params)
                .name(SCALAR_INDEX.to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments(SCALAR_INDEX, "id", staged)
        .await
        .unwrap();
    let indexed_files = data_files(&dataset, 0..2);
    append(&mut dataset, appended_rows, 4).await;
    let options = OptimizeOptions::merge(2)
        .max_rows_per_task(Some(4))
        .max_rows_per_segment(segment_limit);
    read_paths(&dataset);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), appended_rows / 4);
    assert_eq!(plan.merges.len(), expected_segments);
    if segment_limit.is_some() {
        // The first group folds two old segments and two Build results.
        // The last Build fills a separate output segment.
        assert_eq!(plan.merges[0].old_segments.len(), 2);
        assert!(plan.merges[1].old_segments.is_empty());
        assert_eq!(
            plan.tasks
                .iter()
                .filter(|task| task.group == plan.merges[0].group)
                .count(),
            2
        );
        assert!(plan.tasks.iter().all(|task| task.old_segments.is_empty()));
    } else {
        assert_eq!(plan.tasks[0].old_segments.len(), 2);
        assert!(plan.merges[0].old_segments.is_empty());
    }
    let results = SEED_REUSE_REPORTS
        .scope(std::sync::Mutex::new(Vec::new()), async {
            let results = execute_plan(&dataset, &plan).await;
            SEED_REUSE_REPORTS.with(|reports| {
                let reports = reports.lock().unwrap();
                assert_eq!(reports.len(), plan.tasks.len());
                for (report, fragment_id) in reports.iter().zip(2u64..) {
                    assert_eq!(report.reused_fragments, [fragment_id]);
                    assert_eq!(report.scanned_rows, 0);
                }
            });
            results
        })
        .await;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    let paths = read_paths(&dataset);
    assert!(!read_any(&paths, &indexed_files), "{paths:?}");

    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    let merged = segments(&dataset, SCALAR_INDEX).await;
    assert_eq!(merged.len(), expected_segments);
    assert_eq!(coverage(&merged), *dataset.table_state().fragment_bitmap);
    assert!(merged.iter().all(|segment| segment.index_version == 1));
    if let Some(limit) = segment_limit {
        assert!(
            merged
                .iter()
                .all(|segment| segment.fragment_bitmap.as_ref().unwrap().len() * 4 <= limit)
        );
    }
    assert_scalar_query_matches_scan(&dataset, "id >= 3").await;
}

async fn assert_scalar_query_matches_scan(dataset: &Dataset, predicate: &str) {
    let mut results = Vec::new();
    for use_index in [true, false] {
        let mut scan = dataset.scan();
        scan.project(&["id"])
            .unwrap()
            .filter(predicate)
            .unwrap()
            .use_scalar_index(use_index);
        if use_index {
            assert!(
                scan.explain_plan(false)
                    .await
                    .unwrap()
                    .contains("ScalarIndexQuery")
            );
        }
        let batch = scan.try_into_batch().await.unwrap();
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        results.push(ids);
    }
    assert_eq!(results[0], results[1], "{predicate}");
}

const VALUE_ZONES: &str = "value_zones";

/// Fragments 0 and 1 have separate segments. Fragment 2 predates seed
/// collection, while fragment 3 was appended with the index in place.
async fn zonemap_refresh_dataset(uri: &str, stable_ids: bool) -> Dataset {
    let first = batch(0, 12);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(first.clone())], first.schema()),
        uri,
        Some(WriteParams {
            enable_stable_row_ids: stable_ids,
            ..params(4)
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
        .with_params(&serde_json::json!({"rows_per_zone": 4, "use_seeds": true}));
    let mut staged = Vec::new();
    for id in [0, 1] {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                .name(VALUE_ZONES.to_string())
                .fragments(vec![id])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments(VALUE_ZONES, "value", staged)
        .await
        .unwrap();
    append(&mut dataset, 4, 4).await;
    dataset
}

#[rstest::rstest]
#[case::unsplit(false, None)]
#[case::split_stable_ids(true, Some(4))]
#[tokio::test]
async fn test_zonemap_refresh_excludes_concurrent_append(
    #[case] stable_ids: bool,
    #[case] task_rows: Option<u64>,
) {
    let dir = TempStrDir::default();
    let mut dataset = zonemap_refresh_dataset(dir.as_str(), stable_ids).await;
    let options = OptimizeOptions::merge(2).max_rows_per_task(task_rows);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let results = execute_plan(&dataset, &plan).await;
    let mut writer = dataset.clone();
    append(&mut writer, 4, 4).await;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();

    let mut latest = Dataset::open(dir.as_str()).await.unwrap();
    let committed = segments(&latest, VALUE_ZONES).await;
    assert_eq!(committed.len(), 1);
    assert_eq!(coverage(&committed), RoaringBitmap::from_iter(0..4));
    assert_eq!(
        latest
            .statistics()
            .column_value_range("value")
            .await
            .unwrap(),
        None
    );
    assert_eq!(ids_where(&latest, "value = 19").await, [19]);
    assert_scalar_query_matches_scan(&latest, "value IS NULL").await;

    let retry = OptimizeOptions::append().max_rows_per_task(Some(4));
    let plan = plan_optimize_indices(&latest, &retry).await.unwrap();
    assert_eq!(task_groups(&plan), [(0, vec![4])]);
    latest.optimize_indices(&retry).await.unwrap();
    let refreshed = segments(&latest, VALUE_ZONES).await;
    assert_eq!(refreshed.len(), 2);
    assert_eq!(coverage(&refreshed), RoaringBitmap::from_iter(0..5));
    assert!(refreshed.iter().any(|s| s.uuid == committed[0].uuid));
    assert!(
        refreshed
            .iter()
            .any(|s| { s.fragment_bitmap.as_ref() == Some(&RoaringBitmap::from_iter([4])) })
    );
    assert_eq!(
        latest
            .statistics()
            .column_value_range("value")
            .await
            .unwrap(),
        Some((ScalarValue::Int32(Some(0)), ScalarValue::Int32(Some(19))))
    );
    assert_scalar_query_matches_scan(&latest, "value >= 12").await;
}

#[tokio::test]
async fn test_zonemap_refresh_after_concurrent_delete() {
    let dir = TempStrDir::default();
    let mut dataset = zonemap_refresh_dataset(dir.as_str(), true).await;
    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(4));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let results = execute_plan(&dataset, &plan).await;
    let mut writer = dataset.clone();
    // Retire a whole fragment, a null in the scanned fragment and the
    // maximum in the seeded one. Physical bounds can remain conservative.
    writer
        .delete("id BETWEEN 4 AND 7 OR id IN (10, 15)")
        .await
        .unwrap();
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();

    let latest = Dataset::open(dir.as_str()).await.unwrap();
    let live = RoaringBitmap::from_iter([0, 2, 3]);
    assert_eq!(*latest.table_state().fragment_bitmap, live);
    assert_eq!(
        coverage(&segments(&latest, VALUE_ZONES).await) & &live,
        live
    );
    assert_eq!(ids_where(&latest, "value IS NULL").await, [3]);
    assert_eq!(ids_where(&latest, "value >= 14").await, [14]);
    let range = latest
        .statistics()
        .column_value_range("value")
        .await
        .unwrap();
    assert!(
        matches!(
            range,
            Some((ScalarValue::Int32(Some(min)), ScalarValue::Int32(Some(max))))
                if min <= 0 && max >= 14
        ),
        "{range:?}"
    );
    for predicate in ["value IS NULL", "value >= 4"] {
        assert_scalar_query_matches_scan(&latest, predicate).await;
    }
}

#[rstest::rstest]
#[case::previously_indexed(0, 3)]
#[case::newly_scanned(2, 2)]
#[tokio::test]
async fn test_zonemap_refresh_with_concurrent_column_rewrite(
    #[case] fragment: u64,
    #[case] offset: u64,
) {
    let dir = TempStrDir::default();
    let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
    // Both indices must publish coverage for the rewritten fragment in the
    // same transaction, even though only one column changes.
    CreateIndexBuilder::new(
        &mut dataset,
        &["id"],
        IndexType::ZoneMap,
        &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
    )
    .name(SCALAR_INDEX.to_string())
    .fragments(vec![0])
    .await
    .unwrap();
    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(4));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let results = execute_plan(&dataset, &plan).await;
    assert_eq!(
        results
            .iter()
            .map(|r| r.segment.name.as_str())
            .sorted()
            .collect_vec(),
        [SCALAR_INDEX, VALUE_ZONES]
    );

    // Replace a null with a value outside every old zone's range.
    // Publish from the updated handle, keeping the plan's read version.
    let mut dataset =
        rewrite_values(dataset, dir.as_str(), fragment, &[offset], &[Some(1000)]).await;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();

    let mut latest = Dataset::open(dir.as_str()).await.unwrap();
    let all = RoaringBitmap::from_iter(0..4);
    let mut expected = all.clone();
    expected.remove(fragment as u32);
    assert_eq!(coverage(&segments(&latest, VALUE_ZONES).await), expected);
    assert_eq!(coverage(&segments(&latest, SCALAR_INDEX).await), all);
    assert_eq!(
        latest
            .statistics()
            .column_value_range("value")
            .await
            .unwrap(),
        None
    );
    let id = (4 * fragment + offset) as i32;
    assert_eq!(ids_where(&latest, "value = 1000").await, [id]);
    assert_scalar_query_matches_scan(&latest, &format!("id = {id}")).await;
    assert_scalar_query_matches_scan(&latest, "value IS NULL").await;

    latest.optimize_indices(&options).await.unwrap();
    let latest = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(coverage(&segments(&latest, VALUE_ZONES).await), all);
    assert_eq!(
        latest
            .statistics()
            .column_value_range("value")
            .await
            .unwrap(),
        Some((ScalarValue::Int32(Some(0)), ScalarValue::Int32(Some(1000))))
    );
    assert_scalar_query_matches_scan(&latest, "value = 1000").await;
    assert_scalar_query_matches_scan(&latest, "value IS NULL").await;
}

#[rstest::rstest]
#[case::append_after_drop(0, false)]
#[case::merge_after_drop(2, false)]
#[case::append_after_recreate(0, true)]
#[case::merge_after_recreate(2, true)]
#[tokio::test]
async fn test_zonemap_refresh_conflicts_with_index_drop(
    #[case] merge_count: usize,
    #[case] recreate: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
    let options = OptimizeOptions::merge(merge_count);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let results = execute_plan(&dataset, &plan).await;
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].replaces.len(), merge_count);

    let mut writer = dataset.clone();
    writer.drop_index(VALUE_ZONES).await.unwrap();
    if recreate {
        // Same name, different field and zone boundaries.
        writer
            .create_index(
                &["id"],
                IndexType::ZoneMap,
                Some(VALUE_ZONES.into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
                    .with_params(&serde_json::json!({"rows_per_zone": 2})),
                false,
            )
            .await
            .unwrap();
    }
    // Compare persisted metadata on both sides: the manifest stores
    // creation timestamps at millisecond precision.
    let before = Dataset::open(dir.as_str()).await.unwrap();
    let expected = segments(&before, VALUE_ZONES).await;
    assert_eq!(expected.len(), usize::from(recreate));
    // A restarted driver may already see the new index. The results
    // still belong to the version from which the workers built them.
    if recreate {
        dataset = before;
    }
    let error = commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("concurrent transaction CreateIndex"),
        "{error}"
    );

    let latest = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(latest.version_id(), writer.version_id());
    assert_eq!(segments(&latest, VALUE_ZONES).await, expected);
    assert_eq!(
        latest
            .statistics()
            .column_value_range("value")
            .await
            .unwrap(),
        None
    );
    if recreate {
        assert_scalar_query_matches_scan(&latest, "id = 10").await;
    }
}

#[rstest::rstest]
#[case::rename(true)]
#[case::drop(false)]
#[tokio::test]
async fn test_zonemap_refresh_follows_field_identity(#[case] rename: bool) {
    let dir = TempStrDir::default();
    let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
    let field_id = dataset.schema().field("value").unwrap().id;
    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(4));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let results = execute_plan(&dataset, &plan).await;
    let mut writer = dataset.clone();
    if rename {
        writer
            .alter_columns(&[ColumnAlteration::new("value".into()).rename("renamed".into())])
            .await
            .unwrap();
    } else {
        writer.drop_columns(&["value"]).await.unwrap();
    }
    // The old name now denotes a field whose range is disjoint from the old one.
    writer
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("value".into(), "id + 100".into())]),
            Some(vec!["id".into()]),
            None,
        )
        .await
        .unwrap();
    assert_ne!(writer.schema().field("value").unwrap().id, field_id);

    let committed = commit_optimize_indices(&mut dataset, results, &options).await;
    let latest = Dataset::open(dir.as_str()).await.unwrap();
    let indices = segments(&latest, VALUE_ZONES).await;
    if rename {
        committed.unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].keyed_field(), Some(field_id));
        assert_eq!(coverage(&indices), RoaringBitmap::from_iter(0..4));
        assert_scalar_query_matches_scan(&latest, "renamed IS NULL").await;
    } else {
        let error = committed.unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert!(
            error.to_string().contains("concurrent transaction Project"),
            "{error}"
        );
        assert_eq!(latest.version_id(), writer.version_id());
        assert!(indices.is_empty());
    }
    assert_eq!(
        latest
            .statistics()
            .column_value_range("value")
            .await
            .unwrap(),
        None
    );
    assert_eq!(ids_where(&latest, "value = 110").await, [10]);
}

#[tokio::test]
async fn test_zonemap_refresh_replans_after_fragment_rewrite() {
    let dir = TempStrDir::default();
    let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
    let options = OptimizeOptions::append().max_rows_per_task(Some(4));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let results = execute_plan(&dataset, &plan).await;
    let mut writer = dataset.clone();
    compact_files(
        &mut writer,
        CompactionOptions {
            target_rows_per_fragment: 8,
            defer_index_remap: false,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(writer.get_fragment(2).is_none());
    assert!(writer.get_fragment(3).is_none());
    let error = commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error}"
    );
    assert!(
        error.to_string().contains("concurrent transaction Rewrite"),
        "{error}"
    );

    let mut latest = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(latest.version_id(), writer.version_id());
    latest.optimize_indices(&options).await.unwrap();
    let indexed = coverage(&segments(&latest, VALUE_ZONES).await);
    assert_eq!(indexed, *latest.table_state().fragment_bitmap);
    assert_scalar_query_matches_scan(&latest, "value IS NULL").await;
    assert_scalar_query_matches_scan(&latest, "value >= 8").await;
}

#[tokio::test]
async fn test_zonemap_refresh_retries_only_unpublished_fragments() {
    let dir = TempStrDir::default();
    let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
    let options = OptimizeOptions::append().max_rows_per_segment(Some(4));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(task_groups(&plan), [(0, vec![2]), (1, vec![3])]);

    // Lose a worker result, then retry the plan and stop before publication.
    let abandoned = plan.tasks[0].execute(&dataset).await.unwrap().unwrap();
    let results = SEED_REUSE_REPORTS
        .scope(std::sync::Mutex::new(Vec::new()), async {
            let results = execute_plan(&dataset, &plan).await;
            SEED_REUSE_REPORTS.with(|reports| {
                let reports = reports.lock().unwrap();
                assert_eq!(reports.len(), 2);
                assert_eq!(reports[0].scanned_fragments, [2]);
                assert_eq!(reports[1].reused_fragments, [3]);
                assert_eq!(reports[1].scanned_rows, 0);
            });
            results
        })
        .await;
    assert_eq!(results.len(), 2);
    let before = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(before.version_id(), plan.read_version);
    assert_eq!(
        coverage(&segments(&before, VALUE_ZONES).await),
        RoaringBitmap::from_iter([0, 1])
    );

    // Only the first group reaches the driver. Recover from a lost commit
    // response by planning against the published manifest.
    commit_optimize_indices(&mut dataset, vec![results[0].clone()], &options)
        .await
        .unwrap();
    let mut latest = Dataset::open(dir.as_str()).await.unwrap();
    let committed = segments(&latest, VALUE_ZONES).await;
    assert_eq!(coverage(&committed), RoaringBitmap::from_iter(0..3));
    assert!(committed.iter().all(|s| s.uuid != abandoned.segment.uuid));
    assert_eq!(
        latest
            .statistics()
            .column_value_range("value")
            .await
            .unwrap(),
        None
    );
    assert_scalar_query_matches_scan(&latest, "value >= 8").await;
    let retry = plan_optimize_indices(&latest, &options).await.unwrap();
    assert_eq!(task_groups(&retry), [(0, vec![3])]);
    let remaining = execute_plan(&latest, &retry).await;

    let mixed = vec![results[0].clone(), remaining[0].clone()];
    let error = commit_optimize_indices(&mut latest, mixed, &options)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("different dataset versions"),
        "{error}"
    );
    assert_eq!(
        Dataset::open(dir.as_str()).await.unwrap().version_id(),
        retry.read_version
    );

    commit_optimize_indices(&mut latest, remaining, &options)
        .await
        .unwrap();
    let latest = Dataset::open(dir.as_str()).await.unwrap();
    let committed = segments(&latest, VALUE_ZONES).await;
    assert_eq!(committed.len(), 4);
    assert_eq!(coverage(&committed), RoaringBitmap::from_iter(0..4));
    assert!(
        committed
            .iter()
            .all(|s| s.fragment_bitmap.as_ref().unwrap().len() == 1)
    );
    let zones = latest
        .statistics()
        .zone_statistics(VALUE_ZONES)
        .await
        .unwrap();
    // Each segment owns one four-row zone. Check its bounds and nulls
    // together so swapped statistics cannot pass as matching totals.
    let fragment = zones["fragment_id"].as_primitive::<UInt64Type>();
    let start = zones["zone_start"].as_primitive::<UInt64Type>();
    let length = zones["zone_length"].as_primitive::<UInt64Type>();
    let nulls = zones["null_count"].as_primitive::<UInt32Type>();
    let min = zones["min"].as_primitive::<Int32Type>();
    let max = zones["max"].as_primitive::<Int32Type>();
    let stats = itertools::izip!(0..zones.num_rows(), min, max)
        .map(|(i, min, max)| {
            assert_eq!((start.value(i), length.value(i)), (0, 4));
            (fragment.value(i), min, max, nulls.value(i))
        })
        .sorted_unstable()
        .collect_vec();
    assert_eq!(
        stats,
        [
            (0, Some(0), Some(2), 1),
            (1, Some(4), Some(7), 0),
            (2, Some(8), Some(11), 1),
            (3, Some(12), Some(15), 0),
        ]
    );
    assert_scalar_query_matches_scan(&latest, "value IS NULL").await;
    let done = plan_optimize_indices(&latest, &options).await.unwrap();
    assert!(done.tasks.is_empty() && done.merges.is_empty());
}

#[rstest::rstest]
#[case::below(4, false)]
#[case::at(3, true)]
#[case::above(2, true)]
#[tokio::test]
async fn test_zonemap_maintenance_after_append(#[case] threshold: usize, #[case] expected: bool) {
    let dir = TempStrDir::default();
    let mut original = zonemap_refresh_dataset(dir.as_str(), false).await;
    original
        .update_config([
            ("lance.auto_cleanup.interval", "1"),
            ("lance.auto_cleanup.older_than", "0ms"),
        ])
        .await
        .unwrap();
    let policy = ZoneMapMaintenance::new(threshold, 8, 64).unwrap();
    let session = Arc::new(Session::default().with_zone_map_maintenance(policy));
    let mut dataset = DatasetBuilder::from_uri(dir.as_str())
        .with_session(session)
        .load()
        .await
        .unwrap();
    let data = batch(16, 4);
    SEED_REUSE_REPORTS
        .scope(std::sync::Mutex::new(Vec::new()), async {
            dataset
                .append(
                    RecordBatchIterator::new([Ok(data.clone())], data.schema()),
                    Some(WriteParams {
                        skip_auto_cleanup: true,
                        ..params(4)
                    }),
                )
                .await
                .unwrap();
            SEED_REUSE_REPORTS.with(|reports| {
                let reports = reports.lock().unwrap();
                assert_eq!(reports.len(), usize::from(expected));
                if expected {
                    assert_eq!(reports[0].scanned_fragments, [2]);
                    assert_eq!(reports[0].reused_fragments, [3, 4]);
                }
            });
        })
        .await;
    // Appending still returns the data commit, even if a later index
    // commit has already landed.
    assert_eq!(dataset.version_id(), original.version_id() + 1);
    read_paths(&dataset);
    assert_eq!(
        dataset
            .statistics()
            .column_value_range("value")
            .await
            .unwrap(),
        None
    );
    let reads = read_paths(&dataset);
    assert!(!read_any(&reads, &data_files(&dataset, 0..5)), "{reads:?}");
    let mut latest = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(
        latest.version_id(),
        dataset.version_id() + u64::from(expected)
    );
    // The implicit index commit must not clean up versions the caller
    // asked to retain, including the snapshot just returned by append.
    let versions = latest.versions().await.unwrap();
    for retained in [original.version_id(), dataset.version_id()] {
        assert!(versions.iter().any(|v| v.version == retained), "{retained}");
    }
    let covered = coverage(&segments(&latest, VALUE_ZONES).await);
    assert_eq!(
        covered,
        RoaringBitmap::from_iter(0..if expected { 5 } else { 2 })
    );
    assert_scalar_query_matches_scan(&latest, "value >= 14").await;
    if !expected {
        assert!(policy.run(&mut latest).await.unwrap());
        assert_eq!(
            coverage(&segments(&latest, VALUE_ZONES).await),
            RoaringBitmap::from_iter(0..5)
        );
    }
}

#[rstest::rstest]
#[case::below(4, 64, 3, 4)]
#[case::at(3, 64, 1, 5)]
#[case::above(2, 64, 2, 5)]
#[case::only_merge_fits(3, 16, 1, 4)]
#[tokio::test]
async fn test_zonemap_maintenance_merge_threshold(
    #[case] threshold: usize,
    #[case] max_rows: u64,
    #[case] count: usize,
    #[case] covered: u32,
) {
    let dir = TempStrDir::default();
    let mut dataset = zonemap_refresh_dataset(dir.as_str(), true).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    // Three segments, but just one pending fragment. Only the merge
    // threshold can trigger maintenance on this append.
    let session = Arc::new(
        Session::default()
            .with_zone_map_maintenance(ZoneMapMaintenance::new(8, threshold, max_rows).unwrap()),
    );
    let opts = WriteParams {
        mode: WriteMode::Append,
        session: Some(session),
        ..params(4)
    };
    let appended = InsertBuilder::new(Arc::new(dataset))
        .with_params(&opts)
        .execute(vec![batch(16, 4)])
        .await
        .unwrap();
    let latest = Dataset::open(dir.as_str()).await.unwrap();
    let is_due = threshold <= 3;
    assert_eq!(
        latest.version_id(),
        appended.version_id() + u64::from(is_due)
    );
    let committed = segments(&latest, VALUE_ZONES).await;
    assert_eq!(committed.len(), count);
    assert_eq!(coverage(&committed), RoaringBitmap::from_iter(0..covered));
    assert_scalar_query_matches_scan(&latest, "value IS NULL").await;
}

#[tokio::test]
async fn test_zonemap_maintenance_limits_work_across_columns() {
    let dir = TempStrDir::default();
    let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
    CreateIndexBuilder::new(
        &mut dataset,
        &["id"],
        IndexType::ZoneMap,
        &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
    )
    .name(SCALAR_INDEX.to_string())
    .fragments(vec![0])
    .await
    .unwrap();
    let version = dataset.version_id();
    let small = ZoneMapMaintenance::new(8, 4, 3).unwrap();
    assert!(!small.run(&mut dataset).await.unwrap());
    assert_eq!(dataset.version_id(), version);
    let pass = ZoneMapMaintenance::new(8, 4, 16).unwrap();
    assert!(pass.run(&mut dataset).await.unwrap());
    // The larger backlog gets three fragments first. The fourth input
    // is fragment 2 again, this time for the value column.
    assert_eq!(
        coverage(&segments(&dataset, SCALAR_INDEX).await),
        RoaringBitmap::from_iter(0..4)
    );
    assert_eq!(
        coverage(&segments(&dataset, VALUE_ZONES).await),
        RoaringBitmap::from_iter(0..3)
    );
    assert_eq!(dataset.version_id(), version + 1);
    assert!(pass.run(&mut dataset).await.unwrap());
    for name in [SCALAR_INDEX, VALUE_ZONES] {
        let committed = segments(&dataset, name).await;
        assert_eq!(coverage(&committed), RoaringBitmap::from_iter(0..4));
        assert_eq!(
            committed
                .iter()
                .map(|s| s.fragment_bitmap.as_ref().unwrap().len())
                .sum::<u64>(),
            4
        );
    }
    assert_scalar_query_matches_scan(&dataset, "id >= 10").await;
    assert_scalar_query_matches_scan(&dataset, "value IS NULL").await;
}

#[tokio::test]
async fn test_zonemap_maintenance_replans_after_compaction() {
    let dir = TempStrDir::default();
    let mut stale = zonemap_refresh_dataset(dir.as_str(), false).await;
    let mut writer = stale.clone();
    compact_files(
        &mut writer,
        CompactionOptions {
            target_rows_per_fragment: 8,
            defer_index_remap: false,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(writer.get_fragment(2).is_none());
    let policy = ZoneMapMaintenance::new(8, 8, 8).unwrap();
    assert!(policy.run(&mut stale).await.unwrap());
    assert_eq!(stale.version_id(), writer.version_id() + 1);
    assert_eq!(
        coverage(&segments(&stale, VALUE_ZONES).await),
        *writer.fragment_bitmap().as_ref()
    );
    assert_scalar_query_matches_scan(&stale, "value IS NULL").await;
}

#[rstest::rstest]
#[case::dropped(false)]
#[case::recreated(true)]
#[tokio::test]
async fn test_zonemap_maintenance_does_not_retry_a_replaced_index(#[case] recreate: bool) {
    let dir = TempStrDir::default();
    let mut stale = zonemap_refresh_dataset(dir.as_str(), false).await;
    let mut writer = stale.clone();
    writer.drop_index(VALUE_ZONES).await.unwrap();
    if recreate {
        CreateIndexBuilder::new(
            &mut writer,
            &["value"],
            IndexType::ZoneMap,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        )
        .name(VALUE_ZONES.to_string())
        .fragments(vec![0])
        .await
        .unwrap();
    }
    let err = ZoneMapMaintenance::default()
        .run(&mut stale)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. })
            && err
                .to_string()
                .contains("concurrent transaction CreateIndex"),
        "{err}"
    );
    let mut latest = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(latest.version_id(), writer.version_id());
    if !recreate {
        assert!(
            !ZoneMapMaintenance::default()
                .run(&mut latest)
                .await
                .unwrap()
        );
    }
    assert_eq!(
        segments(&latest, VALUE_ZONES).await.len(),
        usize::from(recreate)
    );
}

#[rstest::rstest]
#[case::fragments(0, 2, 1, "min_fragments=0")]
#[case::segments(1, 1, 1, "merge_segments=1")]
#[case::rows(1, 2, 0, "max_rows=0")]
fn test_zonemap_maintenance_invalid_limits(
    #[case] fragments: usize,
    #[case] segments: usize,
    #[case] rows: u64,
    #[case] message: &str,
) {
    let err = ZoneMapMaintenance::new(fragments, segments, rows).unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains(message),
        "{err}"
    );
}

#[tokio::test]
async fn test_zonemap_maintenance_skips_busy_session_and_unrelated_indices() {
    let dir = TempStrDir::default();
    let mut original = zonemap_refresh_dataset(dir.as_str(), false).await;
    original
        .create_index(
            &["id"],
            IndexType::Bitmap,
            Some(SCALAR_INDEX.into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
            false,
        )
        .await
        .unwrap();
    // A ZoneMap carrying extra fields is readable, but cannot be
    // refreshed by the current writer. It must not block other columns.
    let mut covered = CreateIndexBuilder::new(
        &mut original,
        &["id"],
        IndexType::ZoneMap,
        &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
    )
    .name("covered".to_string())
    .execute_uncommitted()
    .await
    .unwrap();
    let field = original.schema().field("value").unwrap().id;
    covered.fields.push(field);
    covered.covering_fields = vec![field];
    original
        .commit_existing_index_segments("covered", "id", vec![covered])
        .await
        .unwrap();
    let session = Arc::new(
        Session::default().with_zone_map_maintenance(ZoneMapMaintenance::new(1, 8, 64).unwrap()),
    );
    let mut dataset = DatasetBuilder::from_uri(dir.as_str())
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    let before = segments(&dataset, SCALAR_INDEX).await;
    let before_covered = segments(&dataset, "covered").await;
    let version = dataset.version_id();
    // Keep a pass active while the second writer commits its data.
    let guard = session
        .zone_map_maintenance()
        .as_ref()
        .unwrap()
        .try_lock()
        .unwrap();
    append(&mut dataset, 4, 4).await;
    drop(guard);
    dataset.checkout_latest().await.unwrap();
    assert_eq!(dataset.version_id(), version + 1);
    assert_eq!(
        coverage(&segments(&dataset, VALUE_ZONES).await),
        RoaringBitmap::from_iter(0..2)
    );
    append(&mut dataset, 4, 4).await;
    dataset.checkout_latest().await.unwrap();
    assert_eq!(dataset.version_id(), version + 3);
    assert_eq!(
        coverage(&segments(&dataset, VALUE_ZONES).await),
        RoaringBitmap::from_iter(0..6)
    );
    assert_eq!(segments(&dataset, "covered").await, before_covered);
    assert_eq!(segments(&dataset, SCALAR_INDEX).await, before);
}

#[rstest::rstest]
#[case::one_pending(false, 63)]
#[case::retired_segment(true, 62)]
#[tokio::test]
async fn test_zonemap_maintenance_bounds_tiny_fragments(
    #[case] retire: bool,
    #[case] appended: usize,
) {
    let mut dataset = zonemap_refresh_dataset("memory://", false).await;
    if retire {
        // Deletion keeps one empty definition. Build a second segment
        // on fragment 2, leaving fragment 3 and 62 new ones pending.
        dataset.delete("id < 8").await.unwrap();
        let one = ZoneMapMaintenance::new(8, 8, 4).unwrap();
        assert!(one.run(&mut dataset).await.unwrap());
    }
    assert_eq!(segments(&dataset, VALUE_ZONES).await.len(), 2);
    append(&mut dataset, appended, 1).await;
    let policy = ZoneMapMaintenance::default();
    assert!(policy.run(&mut dataset).await.unwrap());
    let first = segments(&dataset, VALUE_ZONES).await;
    // Either 65 pending fragments or 63 plus two merge inputs.
    // The first pass cannot also merge both old segments.
    assert_eq!(first.len(), 3);
    let live = dataset.fragment_bitmap().as_ref();
    let remaining = live - &coverage(&first);
    assert_eq!(remaining.len(), u64::from(!retire));
    if !retire {
        assert!(policy.run(&mut dataset).await.unwrap());
        assert_eq!(
            coverage(&segments(&dataset, VALUE_ZONES).await),
            RoaringBitmap::from_iter(0..67)
        );
    }
    assert_scalar_query_matches_scan(&dataset, "value IS NULL").await;
}

#[tokio::test]
async fn test_zonemap_maintenance_defers_a_merge_outside_the_budget() {
    let dir = TempStrDir::default();
    let mut dataset = zonemap_refresh_dataset(dir.as_str(), false).await;
    // The pending fragments exhaust the first pass. Retain both old
    // segments until the entire merge fits.
    let tight = ZoneMapMaintenance::new(1, 3, 8).unwrap();
    assert!(tight.run(&mut dataset).await.unwrap());
    assert_eq!(segments(&dataset, VALUE_ZONES).await.len(), 3);
    let version = dataset.version_id();
    assert!(!tight.run(&mut dataset).await.unwrap());
    assert_eq!(dataset.version_id(), version);
    let full = ZoneMapMaintenance::new(1, 3, 16).unwrap();
    assert!(full.run(&mut dataset).await.unwrap());
    assert_eq!(segments(&dataset, VALUE_ZONES).await.len(), 1);
    assert!(!full.run(&mut dataset).await.unwrap());
    assert_eq!(dataset.version_id(), version + 1);
    assert_scalar_query_matches_scan(&dataset, "value IS NULL").await;
}

#[tokio::test]
async fn test_zonemap_maintenance_does_not_create_an_index_from_seeds() {
    let input = batch(0, 0);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(input.clone())], input.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let policy = ZoneMapMaintenance::default();
    assert!(!policy.run(&mut dataset).await.unwrap());
    dataset
        .update_config([("lance.zone_write_seeds.enabled", "true")])
        .await
        .unwrap();
    append(&mut dataset, 8, 4).await;
    let version = dataset.version_id();
    assert_eq!(
        dataset
            .statistics()
            .column_value_range("value")
            .await
            .unwrap(),
        None
    );
    assert!(!policy.run(&mut dataset).await.unwrap());
    assert_eq!(dataset.version_id(), version);
    assert!(dataset.load_indices().await.unwrap().is_empty());
}

#[tokio::test]
async fn test_zonemap_maintenance_failure_preserves_append() {
    let dir = TempStrDir::default();
    let original = zonemap_refresh_dataset(dir.as_str(), false).await;
    // Make the reference segment unavailable for the duration of the append.
    let old = segments(&original, VALUE_ZONES).await;
    let path = std::path::Path::new(dir.as_str())
        .join("_indices")
        .join(old.last().unwrap().uuid.to_string())
        .join("zonemap.lance");
    let saved = path.with_extension("saved");
    std::fs::rename(&path, &saved).unwrap();
    let policy = ZoneMapMaintenance::new(1, 8, 64).unwrap();
    let session = Arc::new(Session::default().with_zone_map_maintenance(policy));
    let mut dataset = DatasetBuilder::from_uri(dir.as_str())
        .with_session(session)
        .load()
        .await
        .unwrap();
    append(&mut dataset, 4, 4).await;
    dataset.checkout_latest().await.unwrap();
    assert_eq!(dataset.version_id(), original.version_id() + 1);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 20);
    assert_eq!(
        coverage(&segments(&dataset, VALUE_ZONES).await),
        RoaringBitmap::from_iter(0..2)
    );
    std::fs::rename(&saved, &path).unwrap();
    assert!(policy.run(&mut dataset).await.unwrap());
    assert_eq!(
        coverage(&segments(&dataset, VALUE_ZONES).await),
        RoaringBitmap::from_iter(0..5)
    );
    assert_scalar_query_matches_scan(&dataset, "value >= 16").await;
}

/// A column rewrite drops a fragment from index coverage but leaves its old
/// zones in the index file. Once reindexed, the fragment must get statistics
/// only from its new segment, even when both segments merge.
#[tokio::test]
async fn test_split_zonemap_drops_zones_withdrawn_from_a_source() {
    let dir = TempStrDir::default();
    let mut dataset = write_dataset(dir.as_str(), 100, 50).await;
    let index_name = "value_idx";
    dataset
        .create_index(
            &["value"],
            IndexType::ZoneMap,
            Some(index_name.to_string()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            false,
        )
        .await
        .unwrap();

    // Row 52 was null and is now 5200 in the same fragment and offset.
    dataset = rewrite_value(dataset, dir.as_str(), 52).await;
    assert_eq!(
        coverage(&segments(&dataset, index_name).await),
        RoaringBitmap::from_iter([0])
    );
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(segments(&dataset, index_name).await.len(), 2);
    let indexed_files = data_files(&dataset, 0..2);
    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(4));
    read_paths(&dataset);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert!(plan.tasks.is_empty());
    assert_eq!(plan.merges.len(), 1);
    assert_eq!(plan.merges[0].old_segments.len(), 2);
    let results = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    let paths = read_paths(&dataset);
    assert!(!read_any(&paths, &indexed_files), "{paths:?}");

    let merged = segments(&dataset, index_name).await;
    assert_eq!(merged.len(), 1);
    assert_eq!(coverage(&merged), *dataset.table_state().fragment_bitmap);
    assert_scalar_query_matches_scan(&dataset, "value IS NULL").await;
}

#[rstest::rstest]
#[case::physical_ids_single_build(false, 4)]
#[case::stable_ids_multiple_builds(true, 1)]
#[tokio::test]
async fn test_split_zonemap_updates_deletions_and_nulls(
    #[case] stable_ids: bool,
    #[case] task_limit: u64,
) {
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        (
            "value",
            Int32,
            [Some(0), None, None, None, Some(4), Some(5), None, Some(7)]
        )
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: stable_ids,
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
        .with_params(&serde_json::json!({"rows_per_zone": 2, "use_seeds": false}));
    let mut staged = Vec::new();
    for fragment in dataset.get_fragments() {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                .name(SCALAR_INDEX.to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments(SCALAR_INDEX, "value", staged)
        .await
        .unwrap();
    dataset.delete("id = 0 OR id = 2 OR id = 3").await.unwrap();
    dataset = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 4")
        .unwrap()
        .set("value", "NULL")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    dataset = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 1")
        .unwrap()
        .set("value", "100")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    let options = OptimizeOptions::merge(4).max_rows_per_task(Some(task_limit));
    if stable_ids {
        // Updating id 4 leaves one live row in fragment 2. The following
        // two-row fragment cannot share its output segment under this bound.
        assert!(
            dataset
                .get_fragment(2)
                .unwrap()
                .metadata()
                .deletion_file
                .is_some()
        );
        let old = segments(&dataset, SCALAR_INDEX).await;
        let isolated_uuid = old
            .iter()
            .find(|segment| segment.fragment_bitmap.as_ref().unwrap().contains(2))
            .unwrap()
            .uuid;
        let bounded = options.clone().max_rows_per_segment(Some(2));
        let plan = plan_optimize_indices(&dataset, &bounded).await.unwrap();
        assert!(!plan.tasks.is_empty());
        let mut sources = plan
            .tasks
            .iter()
            .flat_map(|task| &task.old_segments)
            .chain(plan.merges.iter().flat_map(|merge| &merge.old_segments));
        assert!(sources.all(|source| source.uuid != isolated_uuid));
        assert!(
            plan.merges
                .iter()
                .all(|merge| !merge.replaces.contains(&isolated_uuid))
        );
    }
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), if task_limit == 1 { 2 } else { 1 });
    assert_eq!(plan.merges.len(), 1);
    if task_limit == 1 {
        assert!(plan.tasks.iter().all(|task| task.old_segments.is_empty()));
        assert!(plan.merges[0].old_segments.len() >= 2);
    } else {
        assert!(plan.tasks[0].old_segments.len() >= 2);
        assert!(plan.merges[0].old_segments.is_empty());
    }
    let results = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    assert_eq!(
        coverage(&segments(&dataset, SCALAR_INDEX).await),
        *dataset.table_state().fragment_bitmap
    );
    for predicate in [
        "value IS NULL",
        "value IS NOT NULL",
        "value = 4",
        "value = 100",
    ] {
        assert_scalar_query_matches_scan(&dataset, predicate).await;
    }
}

#[tokio::test]
async fn test_split_zonemap_absorbs_shallow_clone_segment() {
    let source_dir = TempStrDir::default();
    let clone_dir = TempStrDir::default();
    let mut source = write_dataset(source_dir.as_str(), 8, 4).await;
    source
        .create_index(
            &["id"],
            IndexType::ZoneMap,
            Some(SCALAR_INDEX.to_string()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            false,
        )
        .await
        .unwrap();
    let mut dataset = source
        .shallow_clone(clone_dir.as_str(), source.version_id(), None)
        .await
        .unwrap();
    let old = segments(&dataset, SCALAR_INDEX).await;
    assert_eq!(old.len(), 1);
    assert!(old[0].base_id.is_some());

    append(&mut dataset, 4, 4).await;
    let options = OptimizeOptions::merge(1).max_rows_per_task(Some(4));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), 1);
    assert_eq!(plan.tasks[0].fragments, vec![2]);
    assert_eq!(plan.tasks[0].old_segments, old);
    let results = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    let committed = segments(&dataset, SCALAR_INDEX).await;
    assert_eq!(committed.len(), 1);
    assert_eq!(committed[0].base_id, None);
    assert_ne!(committed[0].uuid, old[0].uuid);
    assert_eq!(coverage(&committed), *dataset.table_state().fragment_bitmap);
    assert_scalar_query_matches_scan(&dataset, "id >= 2 AND id < 10").await;
}

#[rstest::rstest]
#[case::split(Some(4), 2)]
#[case::unsplit_single_source(None, 1)]
#[tokio::test]
async fn test_zonemap_preserves_shared_remap_policy(
    #[case] task_limit: Option<u64>,
    #[case] source_count: usize,
) {
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        (
            "value",
            Float64,
            [
                Some(0.0),
                Some(f64::NAN),
                None,
                Some(3.0),
                Some(4.0),
                Some(5.0),
                None,
                Some(7.0)
            ]
        )
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
        .with_params(&serde_json::json!({"rows_per_zone": 4, "use_seeds": false}));
    let mut staged = Vec::new();
    let groups = if source_count == 1 {
        vec![vec![0, 1]]
    } else {
        vec![vec![0], vec![1]]
    };
    for fragments in groups {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                .name(SCALAR_INDEX.to_string())
                .fragments(fragments)
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments(SCALAR_INDEX, "value", staged)
        .await
        .unwrap();
    dataset.delete("id = 0").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 4,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let old = segments(&dataset, SCALAR_INDEX).await;
    let frag_reuse_index = dataset
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap();
    assert!(fragment_reuse_affects_segments(
        &frag_reuse_index,
        old.iter()
    ));

    let options = OptimizeOptions::merge(2).max_rows_per_task(task_limit);
    let appended =
        arrow_array::record_batch!(("id", Int32, [8, 9]), ("value", Float64, [Some(8.0), None]))
            .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), 1);
    if task_limit.is_some() {
        assert!(plan.tasks[0].old_segments.is_empty());
        assert_eq!(
            plan.tasks[0].fragments,
            vec![dataset.fragments().last().unwrap().id as u32]
        );
        assert!(
            plan.merges
                .iter()
                .all(|merge| merge.old_segments.is_empty() && merge.replaces.is_empty())
        );
    } else {
        assert_eq!(plan.tasks[0].old_segments.len(), source_count);
    }
    let results = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    let merged = segments(&dataset, SCALAR_INDEX).await;
    if task_limit.is_some() {
        assert_eq!(merged.len(), source_count + 1);
        assert!(
            old.iter()
                .all(|source| merged.iter().any(|segment| segment.uuid == source.uuid))
        );
    } else {
        assert_eq!(merged.len(), 1);
        assert!(old.iter().all(|source| merged[0].uuid != source.uuid));
    }
    assert!(merged.iter().all(|segment| segment.index_version == 1));
    assert_eq!(coverage(&merged), *dataset.table_state().fragment_bitmap);
    for predicate in ["value IS NULL", "value >= 3.0"] {
        assert_scalar_query_matches_scan(&dataset, predicate).await;
    }
}

#[tokio::test]
async fn test_zonemap_preserves_shared_tagged_policy() {
    let mut dataset = fixture_with_index(IndexType::ZoneMap).await;
    dataset.delete("i = 3").await.unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    install(
        &mut dataset,
        InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec(),
        destinations,
        false,
    )
    .await;
    let stored = load_all_indices(&dataset).await.unwrap().as_ref().clone();
    persist_fixture(&mut dataset, stored).await;
    let batch = arrow_array::record_batch!(("i", Int32, [8, 9])).unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    let options = OptimizeOptions::merge(2)
        .max_rows_per_task(Some(4))
        .max_rows_per_segment(Some(4));
    let read_version = dataset.version_id();
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert!(plan.tasks.is_empty() && plan.merges.is_empty());
    dataset.optimize_indices(&options).await.unwrap();
    assert_eq!(dataset.version_id(), read_version);
    let mut named = options.clone();
    named.index_names = Some(vec!["i_idx".into()]);
    let error = plan_optimize_indices(&dataset, &named).await.unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(
        error.to_string().contains("tagged fragment reuse history"),
        "{error}"
    );

    // The tagged history retains the old segment after its last live
    // rows disappear. The query listing hides it, but it still defines
    // the index for the next refresh.
    dataset.delete("i < 8").await.unwrap();
    assert!(segments(&dataset, "i_idx").await.is_empty());
    assert!(
        ZoneMapMaintenance::default()
            .run(&mut dataset)
            .await
            .unwrap()
    );
    assert_eq!(
        coverage(&segments(&dataset, "i_idx").await),
        *dataset.table_state().fragment_bitmap
    );
    assert_eq!(
        dataset.statistics().column_value_range("i").await.unwrap(),
        Some((ScalarValue::Int32(Some(8)), ScalarValue::Int32(Some(9))))
    );
}

#[tokio::test]
async fn test_zonemap_rebuilds_incompatible_null_policies_in_one_task() {
    let mut dataset = write_dataset("memory://", 8, 4).await;
    for (fragment, store_null_bitmap) in [(0, false), (1, true)] {
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(
            &serde_json::json!({"rows_per_zone": 2, "store_null_bitmap": store_null_bitmap}),
        );
        let segment = CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::ZoneMap, &params)
            .name(SCALAR_INDEX.into())
            .replace(true)
            .fragments(vec![fragment])
            .execute_uncommitted()
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments(SCALAR_INDEX, "id", vec![segment])
            .await
            .unwrap();
    }
    append(&mut dataset, 4, 4).await;
    let options = OptimizeOptions::merge(2)
        .max_rows_per_task(Some(4))
        .max_rows_per_segment(Some(4));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), 1);
    assert_eq!(plan.tasks[0].old_segments.len(), 2);
    assert_eq!(plan.tasks[0].fragments, vec![2]);
    let results = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();

    let rebuilt = segments(&dataset, SCALAR_INDEX).await;
    assert_eq!(rebuilt.len(), 1);
    assert_eq!(coverage(&rebuilt), *dataset.table_state().fragment_bitmap);
    assert_eq!(
        lance::index::test_util::stored_merge_parameters(&dataset, &rebuilt[0])
            .await
            .unwrap(),
        (2, false),
    );
    assert_scalar_query_matches_scan(&dataset, "id >= 2 AND id < 10").await;
}

#[rstest::rstest]
#[case::btree("btree")]
#[case::bitmap("bitmap")]
#[case::ngram("ngram")]
#[tokio::test]
#[serial_test::serial(LANCE_DF_SPILL_POOL)]
async fn test_json_distributed_optimize(
    #[case] target: &str,
    #[values(2, 4)] task_rows: u64,
    #[values(false, true)] stable_row_ids: bool,
) {
    let values = if target == "ngram" {
        vec![
            Some(r#"{"x":"hit"}"#),
            Some(r#"{"x":null}"#),
            Some(r#"{"x":"hit"}"#),
            Some(r#"{"x":"miss"}"#),
            Some("{}"),
            None,
            Some(r#"{"x":"miss"}"#),
            Some(r#"{"x":"hit"}"#),
        ]
    } else {
        vec![
            Some(r#"{"x":1}"#),
            Some(r#"{"x":null}"#),
            Some(r#"{"x":1}"#),
            Some(r#"{"x":3}"#),
            Some("{}"),
            None,
            Some(r#"{"x":2}"#),
            Some(r#"{"x":1}"#),
        ]
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("doc", DataType::Utf8, true).with_metadata(std::collections::HashMap::from([(
            lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
            lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
        )])),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5, 6, 7])),
            Arc::new(arrow_array::StringArray::from(values)),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
        "target_index_type": target, "path": "x",
    }));
    let mut old = Vec::new();
    for fragment in 0..2 {
        old.push(
            dataset
                .create_index_builder(&["doc"], IndexType::Scalar, &params)
                .name("doc_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    // Mix a legacy wrapper with a recorded type and a newly built segment.
    // The target files and their key types are the same.
    let first = &mut old[0];
    let mut details = lance_index::pb::JsonIndexDetails::decode(
        first.index_details.as_ref().unwrap().value.as_slice(),
    )
    .unwrap();
    details.target_data_type = lance_index::pb::JsonTargetDataType::Unspecified as i32;
    first.index_details = Some(Arc::new(prost_types::Any::from_msg(&details).unwrap()));
    dataset
        .commit_existing_index_segments("doc_idx", "doc", old)
        .await
        .unwrap();
    dataset.delete("id = 0").await.unwrap();
    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(task_rows));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), (4 / task_rows) as usize);
    assert_eq!(plan.merges.len(), 1);
    if task_rows == 4 {
        assert_eq!(plan.tasks[0].old_segments.len(), 2);
    } else {
        assert_eq!(plan.merges[0].old_segments.len(), 2);
    }
    let indexed_files = dataset.fragments()[..2]
        .iter()
        .flat_map(|fragment| fragment.files.iter().map(|file| &file.path))
        .collect::<Vec<_>>();
    dataset.table_state().object_store.io_stats_incremental();
    let results = execute_plan(&dataset, &plan).await;
    let reads = dataset.table_state().object_store.io_stats_incremental();
    assert!(
        reads.requests.iter().all(|request| {
            !indexed_files
                .iter()
                .any(|file| request.path.as_ref().ends_with(file.as_str()))
        }),
        "merge must not rescan the already-indexed JSON files"
    );
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    let merged = segments(&dataset, "doc_idx").await;
    assert_eq!(merged.len(), 1);
    assert_eq!(coverage(&merged), *dataset.table_state().fragment_bitmap);
    let predicate = if target == "ngram" {
        "contains(json_get_string(doc, 'x'), 'hit')"
    } else {
        "json_get_int(doc, 'x') = 1"
    };
    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap().filter(predicate).unwrap();
    assert!(
        scan.explain_plan(false)
            .await
            .unwrap()
            .contains("ScalarIndex")
    );
    let indexed = scan.try_into_batch().await.unwrap();
    let baseline = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .use_scalar_index(false)
        .filter(predicate)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(indexed, baseline);
    assert_eq!(indexed.num_rows(), 2);
}
