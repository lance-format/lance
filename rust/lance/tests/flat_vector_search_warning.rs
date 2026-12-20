// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A nearest query that brute-forces a lot of vector data because the column has no
//! vector index must warn; small or opted-out searches must not (#804).
//!
//! This lives in its own integration binary because it installs a process-global logger.

use std::sync::{Arc, Mutex, OnceLock};

use arrow_array::Float32Array;
use arrow_array::types::Float32Type;
use lance::dataset::Dataset;
use lance::dataset::scanner::Scanner;
use lance_datagen::{BatchCount, Dimension, RowCount, array};

const WARNING: &str = "falling back to brute-force search";

static LOGS: OnceLock<Arc<Mutex<Vec<String>>>> = OnceLock::new();

struct Capture;
impl log::Log for Capture {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, record: &log::Record) {
        if record.level() == log::Level::Warn {
            LOGS.get()
                .unwrap()
                .lock()
                .unwrap()
                .push(record.args().to_string());
        }
    }
    fn flush(&self) {}
}

fn take_warnings() -> Vec<String> {
    std::mem::take(&mut *LOGS.get().unwrap().lock().unwrap())
        .into_iter()
        .filter(|m| m.contains(WARNING))
        .collect()
}

/// Plans a nearest query on `column` and returns the brute-force warnings it logged.
async fn plan_knn(
    dataset: &Dataset,
    column: &str,
    dim: usize,
    configure: impl FnOnce(&mut Scanner),
) -> Vec<String> {
    let query = Float32Array::from(vec![0.0f32; dim]);
    let mut scanner = dataset.scan();
    scanner.nearest(column, &query, 10).unwrap();
    configure(&mut scanner);
    // The warning is decided while planning, so the search itself never runs.
    scanner.create_plan().await.unwrap();
    take_warnings()
}

#[tokio::test]
async fn flat_search_warns_only_on_large_unindexed_searches() {
    LOGS.set(Arc::new(Mutex::new(Vec::new()))).unwrap();
    log::set_boxed_logger(Box::new(Capture)).unwrap();
    log::set_max_level(log::LevelFilter::Warn);

    // 512 bytes per row in "vec" and 16 bytes per row in "small_vec".
    let reader = lance_datagen::gen_batch()
        .col("vec", array::rand_vec::<Float32Type>(Dimension::from(128)))
        .col(
            "small_vec",
            array::rand_vec::<Float32Type>(Dimension::from(4)),
        )
        .into_reader_rows(RowCount::from(1_000), BatchCount::from(1));
    let dataset = Dataset::write(reader, "memory://", None).await.unwrap();

    let warnings = plan_knn(&dataset, "vec", 128, |_| {}).await;
    assert!(
        warnings.is_empty(),
        "a small table should not warn, got {warnings:?}"
    );

    // The check reads only manifest row counts, so claiming a large fragment simulates
    // a large table: 4M rows of 512-byte vectors is ~1.9 GiB, above the 1 GiB threshold.
    let mut large_fragment = dataset.manifest().fragments[0].clone();
    large_fragment.physical_rows = Some(4_000_000);
    let large = vec![large_fragment];

    let warnings = plan_knn(&dataset, "vec", 128, |s| {
        s.with_fragments(large.clone());
    })
    .await;
    assert_eq!(warnings.len(), 1, "expected one warning, got {warnings:?}");
    assert!(
        warnings[0].contains("'vec'") && warnings[0].contains("4000000 rows"),
        "warning should name the column and row count, got {warnings:?}"
    );

    let warnings = plan_knn(&dataset, "vec", 128, |s| {
        s.with_fragments(large.clone()).use_index(false);
    })
    .await;
    assert!(
        warnings.is_empty(),
        "use_index(false) should not warn, got {warnings:?}"
    );

    // Fast search returns nothing for unindexed data instead of brute-forcing it.
    let warnings = plan_knn(&dataset, "vec", 128, |s| {
        s.with_fragments(large.clone()).fast_search();
    })
    .await;
    assert!(
        warnings.is_empty(),
        "fast_search should not warn, got {warnings:?}"
    );

    // Same row count, but 4M rows of 16-byte vectors is only ~61 MiB.
    let warnings = plan_knn(&dataset, "small_vec", 4, |s| {
        s.with_fragments(large.clone());
    })
    .await;
    assert!(
        warnings.is_empty(),
        "a search over little vector data should not warn, got {warnings:?}"
    );
}
