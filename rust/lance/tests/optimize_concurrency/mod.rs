// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exercise local optimization concurrency through the public dataset API.

use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use lance::dataset::WriteParams;
use lance::dataset::optimize::{CompactionOptions, compact_files};
use lance::dataset::scanner::ColumnOrdering;
use lance::index::{DatasetIndexExt, DatasetIndexInternalExt};
use lance::{Dataset, Error};
use lance_core::utils::tempfile::TempStrDir;
use lance_core::utils::tokio::{limit_compute_concurrency, spawn_cpu};
use lance_datagen::{BatchCount, RowCount, array, gen_batch};
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::progress::IndexBuildProgress;
use lance_index::scalar::inverted::InvertedIndexParams;
use lance_index::scalar::{BuiltinIndexType, FullTextSearchQuery, ScalarIndexParams};
use rstest::rstest;

#[derive(Debug, Default)]
struct CheckOptimizeConcurrency {
    stages: AtomicUsize,
}

#[lance_derive::async_trait]
impl IndexBuildProgress for CheckOptimizeConcurrency {
    async fn stage_start(&self, _: &str, _: Option<u64>, _: &str) -> lance_core::Result<()> {
        assert_eq!(limit_compute_concurrency(usize::MAX), 1);
        // Check the worker path as well as the top-level optimization future.
        assert_eq!(
            spawn_cpu(|| Ok::<_, Error>(limit_compute_concurrency(usize::MAX))).await?,
            1
        );
        self.stages.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    async fn stage_progress(&self, _: &str, _: u64) -> lance_core::Result<()> {
        assert_eq!(limit_compute_concurrency(usize::MAX), 1);
        Ok(())
    }

    async fn stage_complete(&self, _: &str) -> lance_core::Result<()> {
        assert_eq!(limit_compute_concurrency(usize::MAX), 1);
        Ok(())
    }
}

async fn dataset(path: &str, num_fragments: u32) -> Dataset {
    let data = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("text", array::fill_utf8("hello world".into()))
        .into_reader_rows(RowCount::from(4), BatchCount::from(num_fragments));
    Dataset::write(
        data,
        path,
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn dataset_with_unindexed_text(path: &str) -> Dataset {
    let mut dataset = dataset(path, 2).await;
    assert_eq!(dataset.get_fragments().len(), 2);
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let appended = gen_batch()
        .col("id", array::step_custom::<Int32Type>(8, 1))
        .col(
            "text",
            array::cycle_utf8_literals(&["hello again", "hello world"]),
        )
        .into_reader_rows(RowCount::from(4), BatchCount::from(1));
    dataset.append(appended, None).await.unwrap();
    dataset
}

#[tokio::test]
async fn test_optimize_num_threads_reaches_index_build_stages() {
    let test_dir = TempStrDir::default();
    let mut dataset = dataset_with_unindexed_text(&test_dir).await;
    let progress = Arc::new(CheckOptimizeConcurrency::default());
    dataset
        .optimize_indices(
            &OptimizeOptions::merge(1)
                .with_num_threads(1)
                .progress(progress.clone()),
        )
        .await
        .unwrap();
    assert!(progress.stages.load(Ordering::Relaxed) > 0);
    assert!(
        dataset
            .unindexed_fragments("text_idx")
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(dataset.count_rows(None).await.unwrap(), 12);
    let matches = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("hello".into()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(matches.num_rows(), 12);
    dataset.validate().await.unwrap();
    assert_eq!(limit_compute_concurrency(usize::MAX), usize::MAX);
}

#[tokio::test]
async fn test_fts_pipeline_merge_workers_respect_optimize_num_threads() {
    // The pipeline settings and logger are process-wide.
    const CHILD: &str = "LANCE_TEST_FTS_PIPELINE_OPTIMIZE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                std::thread::current().name().unwrap(),
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("LANCE_FTS_FORMAT_VERSION", "3")
            .env("LANCE_FTS_PIPELINED_MERGE", "1")
            .env("LANCE_FTS_PIPELINE_MERGE_WORKERS", "2")
            .env("LANCE_FTS_NUM_SHARDS", "1")
            .env("LANCE_FTS_PARTITION_SIZE", "64")
            .output()
            .unwrap();
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "child test failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    // Each admitted merger emits one completion record from inside its own task,
    // even if another merger received the only run.
    static MERGE_WORKER_LIMITS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    env_logger::Builder::new()
        .parse_filters(
            "lance_index::scalar::inverted::builder::pipeline=info/FTS_PIPELINE_WORKER_COMPLETE",
        )
        .format(|_, _| {
            MERGE_WORKER_LIMITS
                .lock()
                .unwrap()
                .push(limit_compute_concurrency(usize::MAX));
            Ok(())
        })
        .init();

    let mut search_results = Vec::new();
    for (options, expected_limits) in [
        (OptimizeOptions::append().with_num_threads(1), &[1][..]),
        (OptimizeOptions::append(), &[usize::MAX; 2][..]),
    ] {
        let test_dir = TempStrDir::default();
        let mut dataset = dataset_with_unindexed_text(&test_dir).await;
        MERGE_WORKER_LIMITS.lock().unwrap().clear();
        dataset.optimize_indices(&options).await.unwrap();
        assert_eq!(
            *MERGE_WORKER_LIMITS.lock().unwrap(),
            expected_limits,
            "merge worker scopes with num_threads={:?}",
            options.num_threads
        );
        assert!(
            dataset
                .unindexed_fragments("text_idx")
                .await
                .unwrap()
                .is_empty()
        );

        let matches = dataset
            .scan()
            .full_text_search(FullTextSearchQuery::new("world".into()))
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::asc_nulls_last("id".into())]))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let ids = matches["id"].as_primitive::<Int32Type>().values();
        assert_eq!(ids, &[0, 1, 2, 3, 4, 5, 6, 7, 9, 11]);
        search_results.push(matches);
    }
    assert_eq!(search_results[0], search_results[1]);
}

#[tokio::test]
async fn test_optimize_num_threads_rejects_zero_before_work() {
    let test_dir = TempStrDir::default();
    let mut dataset = dataset(&test_dir, 1).await;
    let version = dataset.version().version;
    let error = dataset
        .optimize_indices(&OptimizeOptions::default().with_num_threads(0))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("num_threads must be greater than 0")
    );
    assert_eq!(dataset.version().version, version);
}

#[rstest]
#[case::eager(false)]
#[case::deferred(true)]
#[tokio::test]
async fn test_stale_btree_optimize_after_compaction(#[case] defer_index_remap: bool) {
    let mut dataset = Dataset::write(
        gen_batch()
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(4), BatchCount::from(3)),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
    dataset.delete("id % 3 = 0").await.unwrap();
    dataset
        .append(
            gen_batch()
                .col("id", array::step_custom::<Int32Type>(12, 1))
                .into_reader_rows(RowCount::from(2), BatchCount::from(1)),
            None,
        )
        .await
        .unwrap();
    let mut stale = dataset.clone();

    compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap,
            target_rows_per_fragment: 8,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let compacted_version = dataset.version_id();
    let compacted_indices = dataset.load_indices().await.unwrap();

    let error = stale
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error}"
    );
    assert!(error.to_string().contains("commit conflict"), "{error}");
    assert!(error.to_string().contains("Please retry"), "{error}");
    assert!(!error.to_string().contains("Rebuild"), "{error}");
    stale.checkout_latest().await.unwrap();
    assert_eq!(stale.version_id(), compacted_version);
    assert_eq!(stale.load_indices().await.unwrap(), compacted_indices);

    stale
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(stale.count_rows(None).await.unwrap(), 10);
    for predicate in ["id = 0", "id = 1", "id >= 12"] {
        let indexed = stale
            .scan()
            .filter(predicate)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let scanned = stale
            .scan()
            .filter(predicate)
            .unwrap()
            .use_scalar_index(false)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(indexed, scanned, "{predicate}");
    }
}
