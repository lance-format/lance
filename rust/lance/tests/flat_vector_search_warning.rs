// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Warnings for large unindexed searches, both without a vector index (#804)
//! and with a partially covered scalar index (#4884).
//!
//! This lives in its own integration binary because it installs a process-global logger.

use std::sync::{Mutex, Once};

use arrow_array::Float32Array;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type};
use lance::dataset::Dataset;
use lance::dataset::scanner::Scanner;
use lance::index::DatasetIndexExt;
use lance_datagen::{BatchCount, Dimension, RowCount, array};
use lance_index::{IndexType, scalar::ScalarIndexParams};

const WARNING: &str = "falling back to brute-force search";

static LOGS: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Capture;
impl log::Log for Capture {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, record: &log::Record) {
        if record.level() == log::Level::Warn {
            LOGS.lock().unwrap().push(record.args().to_string());
        }
    }
    fn flush(&self) {}
}

fn capture_warnings() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        log::set_logger(&Capture).unwrap();
        log::set_max_level(log::LevelFilter::Warn);
    });
}

fn take_warnings(message: &str) -> Vec<String> {
    // The scalar and vector cases can run concurrently.
    LOGS.lock()
        .unwrap()
        .extract_if(.., |m| m.contains(message))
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
    take_warnings(WARNING)
}

#[tokio::test]
async fn flat_search_warns_only_on_large_unindexed_searches() {
    capture_warnings();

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

#[tokio::test]
async fn scalar_search_warns_only_for_a_large_unindexed_tail() -> lance::Result<()> {
    capture_warnings();
    let rows = |start, count| {
        lance_datagen::gen_batch()
            .col("id", array::step_custom::<Int32Type>(start, 1))
            .into_reader_rows(RowCount::from(count), BatchCount::from(1))
    };
    let mut dataset = Dataset::write(rows(0, 64), "memory://", None).await?;
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await?;
    dataset.append(rows(64, 1_000_000), None).await?;
    let scan = |dataset: &Dataset| {
        let mut scan = dataset.scan();
        scan.filter("id = 1000000").unwrap();
        scan
    };
    let warnings = || take_warnings("outside scalar index coverage");

    // Neither scan has to read the unindexed tail.
    scan(&dataset).fast_search().create_plan().await?;
    scan(&dataset)
        .with_fragments(vec![dataset.manifest().fragments[0].clone()])
        .create_plan()
        .await?;
    assert!(warnings().is_empty());

    let result = scan(&dataset).try_into_batch().await?;
    assert_eq!(
        result["id"].as_primitive::<Int32Type>().values(),
        &[1_000_000]
    );
    let logged = warnings();
    assert_eq!(logged.len(), 1, "{logged:?}");
    assert!(logged[0].contains("1000000 rows"), "{logged:?}");

    // A deletion drops the live tail below the threshold without rewriting the file.
    dataset.delete("id = 64").await?;
    // The delete plans its own lookup. Check the next scan in isolation.
    let _ = warnings();
    scan(&dataset).create_plan().await?;
    assert!(warnings().is_empty());
    Ok(())
}
