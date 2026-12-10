// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Integration tests for IVF_RQ/IVF_PQ partition page colocation and exact
//! single-GET range decoding across Lance v2.1/v2.2/v2.3 files, deferred
//! writes, and legacy multi-partition fallback.

use std::sync::Arc;

use arrow_array::{
    FixedSizeListArray, Float32Array, Int64Array, RecordBatch, RecordBatchIterator, UInt8Array,
    UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lance::Dataset;
use lance::index::DatasetIndexExt;
use lance::index::vector::VectorIndexParams;
use lance::session::Session;
use lance_core::cache::LanceCache;
use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_file::version::ConcreteFileVersion;
use lance_file::writer::FileWriterOptions;
use lance_index::IndexType;
use lance_index::vector::ApproxMode;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_io::ReadBatchParams;
use lance_io::object_store::{ObjectStore, ObjectStoreRegistry};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::utils::CachedFileSize;
use lance_linalg::distance::MetricType;
use serial_test::serial;
use tempfile::tempdir;

/// Verify v2.1, v2.2, and v2.3 colocated files written via `prepare_for_flush()`
/// decode identically under normal reader and single-GET, with strictly 1 read
/// IOP per colocated partition and clean fallback on legacy un-colocated pages.
/// Also verifies both `write_batch` (depth 0) and `write_batch_deferred`
/// (depth > 0) with empty partitions interleaved.
#[tokio::test]
#[serial]
async fn test_v21_v22_v23_colocated_single_get_deferred_and_legacy_fallback() {
    let dir = tempdir().unwrap();
    let store = Arc::new(ObjectStore::local());
    let arrow_schema = Arc::new(Schema::new(vec![
        Field::new("_rowid", DataType::UInt64, false),
        Field::new(
            "_codes",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, false)), 64),
            false,
        ),
        Field::new("factor", DataType::Float32, false),
    ]));
    let lance_schema: lance_core::datatypes::Schema = arrow_schema.as_ref().try_into().unwrap();

    let make_batch = |p: usize, rows: usize| -> RecordBatch {
        let base = (p * 128) as u64;
        let ids = UInt64Array::from_iter_values(base..base + rows as u64);
        let code_vals =
            UInt8Array::from_iter_values((0..rows * 64).map(|i| ((p * 17 + i) & 0xff) as u8));
        let codes = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::UInt8, false)),
            64,
            Arc::new(code_vals),
            None,
        )
        .unwrap();
        let factors = Float32Array::from_iter_values((0..rows).map(|i| (p * 128 + i) as f32 * 0.5));
        RecordBatch::try_new(
            arrow_schema.clone(),
            vec![Arc::new(ids), Arc::new(codes), Arc::new(factors)],
        )
        .unwrap()
    };

    for version in [
        ConcreteFileVersion::V2_1,
        ConcreteFileVersion::V2_2,
        ConcreteFileVersion::V2_3,
    ] {
        for (colocate, pipeline_depth) in [(true, 0usize), (true, 2usize), (false, 0usize)] {
            let fname = format!("test_{}_{}_d{}.lance", version, colocate, pipeline_depth);
            let fpath = object_store::path::Path::from(dir.path().join(&fname).to_str().unwrap());
            let mut writer = lance_file::versions::create_writer(
                version,
                store.create(&fpath).await.unwrap(),
                lance_schema.clone(),
                FileWriterOptions::default(),
            )
            .unwrap();
            // Interleave an empty batch between non-empty partitions to mirror
            // `merge_partitions` skipping empty IVF partitions.
            for p in 0..4usize {
                if p == 2 {
                    let empty = make_batch(p, 0);
                    if pipeline_depth == 0 {
                        writer.write_batch(&empty).await.unwrap();
                    } else {
                        writer
                            .write_batch_deferred(&empty, pipeline_depth)
                            .await
                            .unwrap();
                    }
                }
                let batch = make_batch(p, 128);
                if colocate {
                    writer.prepare_for_flush();
                }
                if pipeline_depth == 0 {
                    writer.write_batch(&batch).await.unwrap();
                } else {
                    writer
                        .write_batch_deferred(&batch, pipeline_depth)
                        .await
                        .unwrap();
                }
            }
            if pipeline_depth > 0 {
                writer.write_pending().await.unwrap();
            }
            let write_result = writer.finish_with_metadata_size().await.unwrap();
            assert!(write_result.metadata_size_bytes().get() > 0);
            assert_eq!(write_result.summary().num_rows, 512);

            let file_size = store.size(&fpath).await.unwrap();
            let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
            let reader = FileReader::try_open(
                sched
                    .open_file(&fpath, &CachedFileSize::new(file_size))
                    .await
                    .unwrap(),
                None,
                Arc::<DecoderPlugins>::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();

            // Verify exact per-partition page boundaries when colocated.
            if colocate {
                for col_meta in &reader.metadata().column_metadatas {
                    let page_lens: Vec<u64> = col_meta.pages.iter().map(|p| p.length).collect();
                    assert_eq!(
                        page_lens,
                        vec![128, 128, 128, 128],
                        "version={version} depth={pipeline_depth} must have 4 exact 128-row pages"
                    );
                }
            }

            for p in 0..4usize {
                let start = p * 128;
                let end = start + 128;

                // SAFETY: Serialized via #[serial].
                unsafe {
                    std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "0");
                }
                let base_batches: Vec<RecordBatch> = reader
                    .read_stream(
                        ReadBatchParams::Range(start..end),
                        128,
                        1,
                        FilterExpression::no_filter(),
                    )
                    .await
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();

                let _ = store.io_stats_incremental();
                // SAFETY: Serialized via #[serial].
                unsafe {
                    std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "1");
                }
                let sg_batches: Vec<RecordBatch> = reader
                    .read_stream(
                        ReadBatchParams::Range(start..end),
                        128,
                        1,
                        FilterExpression::no_filter(),
                    )
                    .await
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                let stats = store.io_stats_incremental();

                assert_eq!(base_batches.len(), 1);
                assert_eq!(sg_batches.len(), 1);
                assert_eq!(
                    base_batches[0], sg_batches[0],
                    "parity mismatch version={version} colocate={colocate} depth={pipeline_depth} part={p}"
                );
                if colocate {
                    assert_eq!(
                        stats.read_iops, 1,
                        "expected strictly 1 read IOP for colocated partition {p} on version={version} depth={pipeline_depth}, got {}",
                        stats.read_iops
                    );
                }
            }
        }
    }

    // SAFETY: Serialized via #[serial].
    unsafe {
        std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
    }
}

/// Verify end-to-end `IVF_RQ` and `IVF_PQ` builds default to colocated
/// partition pages below `MAX_COLOCATED_AUX_PAGES` and produce bit-exact search
/// results with `LANCE_FILE_SINGLE_GET_RANGE=0` vs `1`.
#[tokio::test]
#[serial]
async fn test_ivf_rq_and_ivf_pq_default_colocation_and_exact_search_parity() {
    // SAFETY: Serialized via #[serial].
    unsafe {
        std::env::remove_var("LANCE_IVF_COLOCATE_PARTITION_PAGES");
        std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
    }

    let dim = 64usize;
    let n = 1024usize;
    let mut flat = Vec::with_capacity(n * dim);
    for i in 0..n {
        for d in 0..dim {
            flat.push((((i * 31 + d * 17) % 101) as f32 - 50.0) / 50.0);
        }
    }
    let query_vec: Vec<f32> = (0..dim).map(|d| ((d * 13) % 29) as f32 / 29.0).collect();
    let query = Float32Array::from(query_vec);

    for (label, params) in [
        (
            "ivf_rq",
            VectorIndexParams::ivf_rq(8, 5, MetricType::Cosine),
        ),
        (
            "ivf_pq",
            VectorIndexParams::with_ivf_pq_params(
                MetricType::Cosine,
                IvfBuildParams::new(8),
                PQBuildParams::new(8, 8),
            ),
        ),
    ] {
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            dim as i32,
            Arc::new(Float32Array::from(flat.clone())),
            None,
        )
        .unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, false)),
                    dim as i32,
                ),
                false,
            ),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(0..n as i64)),
                Arc::new(fsl),
            ],
        )
        .unwrap();
        let mut ds = Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None)
            .await
            .unwrap();
        ds.create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        // Inspect actual written auxiliary.idx page count and file_metadata_size_bytes hint.
        let indices = ds.load_indices().await.unwrap();
        let seg = &indices[0];
        let aux_file = seg
            .files
            .as_ref()
            .unwrap()
            .iter()
            .find(|f| f.path == "auxiliary.idx")
            .unwrap();
        assert!(
            aux_file.file_metadata_size_bytes.is_some(),
            "{label}: auxiliary.idx manifest entry must preserve file_metadata_size_bytes hint"
        );
        let store = ds.object_store(None).await.unwrap();
        let aux_path = ds
            .indices_dir()
            .join(seg.uuid.to_string())
            .join("auxiliary.idx");
        let aux_size = store.size(&aux_path).await.unwrap();
        let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let aux_reader = FileReader::try_open(
            sched
                .open_file(&aux_path, &CachedFileSize::new(aux_size))
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        for col in &aux_reader.metadata().column_metadatas {
            assert!(
                col.pages.len() >= 2 && col.pages.len() <= 8,
                "{label}: expected colocated per-partition pages (<=8), got {}",
                col.pages.len()
            );
        }

        // Compare normal reader (0) vs single-GET reader (1) for bit-exact parity.
        let run = |sg: bool| {
            let query = query.clone();
            async move {
                // SAFETY: Serialized via #[serial].
                unsafe {
                    std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", if sg { "1" } else { "0" });
                }
                let session =
                    Arc::new(Session::new(0, 0, Arc::new(ObjectStoreRegistry::default())));
                let opened = lance::dataset::builder::DatasetBuilder::from_uri(uri)
                    .with_session(session)
                    .load()
                    .await
                    .unwrap();
                let mut scan = opened.scan();
                scan.project(&["id"]).unwrap();
                scan.nearest("vector", &query, 10).unwrap();
                scan.nprobes(8).approx_mode(ApproxMode::Normal);
                let batches: Vec<RecordBatch> = scan
                    .try_into_stream()
                    .await
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                let mut out = Vec::new();
                for b in batches {
                    let ids = b
                        .column_by_name("id")
                        .unwrap()
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    let dists = b
                        .column_by_name("_distance")
                        .unwrap()
                        .as_any()
                        .downcast_ref::<Float32Array>()
                        .unwrap();
                    for i in 0..b.num_rows() {
                        out.push((ids.value(i), dists.value(i).to_bits()));
                    }
                }
                out
            }
        };

        let normal = run(false).await;
        let single_get = run(true).await;
        assert_eq!(normal.len(), 10);
        assert_eq!(
            normal, single_get,
            "{label}: single-GET search parity mismatch"
        );
    }

    // SAFETY: Serialized via #[serial].
    unsafe {
        std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
    }
}

/// Verify that a failure in `write_batch_deferred` is propagated instead of
/// silently dropped when `write_pending()` / `finish()` is called.
#[tokio::test]
async fn test_write_batch_deferred_propagates_errors() {
    let dir = tempdir().unwrap();
    let (store, _) = ObjectStore::from_uri(dir.path().to_str().unwrap())
        .await
        .unwrap();
    let arrow_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::UInt64, false)]));
    let lance_schema = lance_core::datatypes::Schema::try_from(arrow_schema.as_ref()).unwrap();
    let fpath =
        object_store::path::Path::from(dir.path().join("deferred_err.lance").to_str().unwrap());

    let mut writer = lance_file::versions::create_writer(
        ConcreteFileVersion::V2_2,
        store.create(&fpath).await.unwrap(),
        lance_schema,
        FileWriterOptions::default(),
    )
    .unwrap();

    let good = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![Arc::new(UInt64Array::from_iter_values(0..16))],
    )
    .unwrap();
    writer.prepare_for_flush();
    writer.write_batch_deferred(&good, 2).await.unwrap();

    // Feed a mismatched schema batch through `write_batch_deferred` so encoding fails.
    let bad_schema = Arc::new(Schema::new(vec![Field::new(
        "wrong_col",
        DataType::Int64,
        false,
    )]));
    let bad = RecordBatch::try_new(
        bad_schema,
        vec![Arc::new(Int64Array::from_iter_values(0..16))],
    )
    .unwrap();
    let err = match writer.write_batch_deferred(&bad, 2).await {
        Err(e) => Some(e),
        Ok(()) => writer.write_pending().await.err(),
    };
    assert!(
        err.is_some(),
        "mismatched schema in write_batch_deferred must surface an error"
    );
}
