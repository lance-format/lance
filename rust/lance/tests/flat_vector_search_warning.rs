// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Warnings for IVF partition sizing (#6201), large unindexed searches (#804,
//! #4884) and lost vector index coverage after deferred compaction (#9527).
//!
//! This lives in its own integration binary because it installs a process-global logger.

use std::sync::{Arc, Mutex, Once};

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type};
use arrow_array::{FixedSizeListArray, Float32Array};
use lance::dataset::optimize::{CompactionOptions, compact_files};
use lance::dataset::scanner::Scanner;
use lance::dataset::{Dataset, WriteParams};
use lance::index::{DatasetIndexExt, vector::VectorIndexParams};
use lance_arrow::FixedSizeListArrayExt;
use lance_datagen::{BatchCount, Dimension, RowCount, array};
use lance_index::{IndexType, scalar::ScalarIndexParams, vector::ivf::IvfBuildParams};
use lance_linalg::distance::DistanceType;
use rstest::rstest;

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

#[tokio::test]
async fn warn_when_automatic_ivf_partition_count_is_capped() -> lance::Result<()> {
    capture_warnings();
    let rows = lance_datagen::gen_batch()
        .col("id", array::step::<Int32Type>())
        .col(
            "vec",
            array::cycle_vec(array::step::<Float32Type>(), 2.into()),
        )
        .into_reader_rows(RowCount::from(4097), BatchCount::from(1));
    let mut dataset = Dataset::write(
        rows,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2048,
            ..Default::default()
        }),
    )
    .await?;
    let params = VectorIndexParams::with_ivf_flat_params(
        DistanceType::L2,
        IvfBuildParams {
            max_iters: 1,
            ..IvfBuildParams::with_target_partition_size(1)
        },
    );
    let index = dataset
        .create_index(&["vec"], IndexType::Vector, None, &params, false)
        .await?;
    let logged = take_warnings("IVF partition count");
    assert_eq!(logged.len(), 1, "{logged:?}");
    assert!(logged[0].contains("4097") && logged[0].contains("4096"));
    assert!(logged[0].contains("target_partition_size=1"));
    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics(&index.name).await?).unwrap();
    assert_eq!(stats["indices"][0]["num_partitions"], 4096);

    let query = Float32Array::from(vec![0., 1.]);
    let result = dataset
        .scan()
        .nearest("vec", &query, 1)?
        .try_into_batch()
        .await?;
    assert_eq!(result["id"].as_primitive::<Int32Type>().values(), &[0]);
    Ok(())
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

#[rstest]
#[case::restored("merged_on_build_snapshot", true)]
#[case::dropped("merged_after_compaction", false)]
#[tokio::test]
async fn warn_only_when_vector_publication_loses_compacted_sources(
    #[case] name: &str,
    #[case] merge_on_build_snapshot: bool,
) -> lance::Result<()> {
    capture_warnings();
    let rows = lance_datagen::gen_batch()
        .col("id", array::step::<Int32Type>())
        .col(
            "vec",
            array::cycle_vec(array::step_custom::<Float32Type>(-128., 1.), 4.into()),
        )
        .into_reader_rows(RowCount::from(96), BatchCount::from(1));
    let mut dataset = Dataset::write(
        rows,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 32,
            ..Default::default()
        }),
    )
    .await?;
    // All staged segments must use the same IVF model to merge.
    let centroids = FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.; 4]), 4)?;
    let params = VectorIndexParams::with_ivf_flat_params(
        DistanceType::L2,
        IvfBuildParams::try_with_centroids(1, Arc::new(centroids))?,
    );
    let mut staged = Vec::new();
    for fragment in dataset.get_fragments() {
        staged.push(
            dataset
                .create_index_builder(&["vec"], IndexType::Vector, &params)
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await?,
        );
    }
    let build_snapshot = dataset.clone();
    // A deleted fragment also retires, but the index has no rows to recover there.
    dataset.delete("id >= 64").await?;
    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 64,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await?;
    assert_eq!(metrics.fragments_removed, 2);

    // The same physical fragment IDs survive both merges. Only the build
    // snapshot supplies proof to restore the two compacted sources at commit.
    let snapshot = if merge_on_build_snapshot {
        &build_snapshot
    } else {
        &dataset
    };
    let merged = snapshot.merge_existing_index_segments(staged).await?;
    assert_eq!(merged.fragment_bitmap.as_ref().unwrap().len(), 3);
    dataset
        .commit_existing_index_segments(name, "vec", vec![merged])
        .await?;
    let warnings = take_warnings(&format!("vector index '{name}'"));
    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics(name).await?).unwrap();
    if merge_on_build_snapshot {
        assert_eq!(stats["num_indexed_rows"], 64);
        assert!(warnings.is_empty(), "{warnings:?}");
    } else {
        assert_eq!(stats["num_unindexed_rows"], 64);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("2 source fragments"), "{warnings:?}");
        assert!(warnings[0].contains("Rebuild"), "{warnings:?}");
    }

    // The closest rows span both source fragments. The ordinary query must
    // still match an exact scan when it has to fall back.
    let query = Float32Array::from(vec![0.5f32; 4]);
    let mut flat = dataset.scan();
    flat.nearest("vec", &query, 8)?.use_index(false);
    let expected = flat.try_into_batch().await?;
    let actual = dataset
        .scan()
        .nearest("vec", &query, 8)?
        .try_into_batch()
        .await?;
    assert_eq!(actual.num_rows(), 8);
    assert_eq!(&actual["id"], &expected["id"]);
    Ok(())
}
