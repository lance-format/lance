// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Integration tests for IVF_RQ/IVF_PQ/IVF_SQ/IVF_FLAT partition page
//! colocation and exact single-GET range decoding across Lance v2.1/v2.2/v2.3
//! files, deferred writes, and legacy multi-partition fallback.

use std::sync::Arc;

use arrow_array::types::{ArrowPrimitiveType, Float16Type};
use arrow_array::{
    Array, FixedSizeListArray, Float16Array, Float32Array, Int64Array, RecordBatch,
    RecordBatchIterator, UInt8Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lance::Dataset;
use lance::dataset::WriteParams;
use lance::index::DatasetIndexExt;
use lance::index::vector::VectorIndexParams;
use lance::session::Session;
use lance_core::cache::LanceCache;
use lance_encoding::decoder::{DecoderPlugins, FilterExpression, PageEncoding};
use lance_encoding::format::metadata::CompressionScheme;
use lance_encoding::format::metadata::compressive_encoding::Compression;
use lance_encoding::format::pb23;
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_file::writer::FileWriterOptions;
use lance_index::IndexType;
use lance_index::vector::ApproxMode;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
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

/// Verify end-to-end `IVF_SQ` (Cosine), `IVF_FLAT` (Float32 Cosine, Float16 L2,
/// Lance v2.3 compressed float with verified BSS+LZ4 pages), and Binary `IVF_FLAT`
/// (UInt8 / Hamming) default to colocated `auxiliary.idx` pages, preserve
/// `file_metadata_size_bytes`, read every non-empty partition in strictly 1 post-open
/// read IOP covering the exact expected byte span, and produce bit-exact search
/// parity with `LANCE_FILE_SINGLE_GET_RANGE=0`.
#[tokio::test]
#[serial]
async fn test_ivf_sq_and_ivf_flat_default_colocation_single_get_and_parity() {
    // SAFETY: Serialized via #[serial].
    unsafe {
        std::env::remove_var("LANCE_IVF_COLOCATE_PARTITION_PAGES");
        std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
    }

    enum VectorSpec {
        F32Cosine {
            dim: usize,
            file_version: LanceFileVersion,
            widened_f16: bool,
        },
        F16L2 {
            dim: usize,
        },
        BinaryHamming {
            byte_dim: usize,
        },
    }

    let cases: Vec<(&str, VectorSpec, VectorIndexParams, MetricType)> = vec![
        (
            "ivf_sq_f32_cosine",
            VectorSpec::F32Cosine {
                dim: 64,
                file_version: LanceFileVersion::V2_2,
                widened_f16: false,
            },
            VectorIndexParams::with_ivf_sq_params(
                MetricType::Cosine,
                IvfBuildParams::new(8),
                SQBuildParams::default(),
            ),
            MetricType::Cosine,
        ),
        (
            "ivf_flat_f32_cosine",
            VectorSpec::F32Cosine {
                dim: 64,
                file_version: LanceFileVersion::V2_2,
                widened_f16: false,
            },
            VectorIndexParams::ivf_flat(8, MetricType::Cosine),
            MetricType::Cosine,
        ),
        (
            "ivf_flat_f16_l2",
            VectorSpec::F16L2 { dim: 64 },
            VectorIndexParams::ivf_flat(8, MetricType::L2),
            MetricType::L2,
        ),
        (
            "ivf_flat_v23_compressed_f32",
            VectorSpec::F32Cosine {
                dim: 1024,
                file_version: LanceFileVersion::V2_3,
                widened_f16: true,
            },
            {
                let dim = 1024usize;
                let mut cvals = vec![0.0f32; 4 * dim];
                for (p, &center) in [-4.0f32, -1.0, 1.0, 4.0].iter().enumerate() {
                    cvals[p * dim] = center;
                }
                let centroids = Arc::new(
                    FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::Float32, false)),
                        dim as i32,
                        Arc::new(Float32Array::from(cvals)),
                        None,
                    )
                    .unwrap(),
                );
                VectorIndexParams::with_ivf_flat_params(
                    MetricType::L2,
                    IvfBuildParams::try_with_centroids(4, centroids).unwrap(),
                )
            },
            MetricType::L2,
        ),
        (
            "ivf_flat_binary_hamming",
            VectorSpec::BinaryHamming { byte_dim: 32 },
            VectorIndexParams::ivf_flat(8, MetricType::Hamming),
            MetricType::Hamming,
        ),
    ];

    for (label, spec, params, metric) in cases {
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let n = 512usize;
        let max_parts = if matches!(
            spec,
            VectorSpec::F32Cosine {
                file_version: LanceFileVersion::V2_3,
                ..
            }
        ) {
            4usize
        } else {
            8usize
        };

        let (schema, batch, query_arr, file_version, expect_v23_bss_lz4): (
            Arc<Schema>,
            RecordBatch,
            Arc<dyn arrow_array::Array>,
            Option<LanceFileVersion>,
            bool,
        ) = match spec {
            VectorSpec::F32Cosine {
                dim,
                file_version,
                widened_f16,
            } => {
                let mut flat = Vec::with_capacity(n * dim);
                let mut state = 0x9e37_79b9_7f4a_7c15_u64;
                for i in 0..n {
                    for d in 0..dim {
                        if widened_f16 {
                            if d == 0 {
                                flat.push([-4.0f32, -1.0, 1.0, 4.0][i % 4]);
                            } else {
                                state = state
                                    .wrapping_mul(6_364_136_223_846_793_005)
                                    .wrapping_add(1_442_695_040_888_963_407);
                                let unit = (state >> 40) as f32 / (1 << 24) as f32 - 0.5;
                                flat.push(
                                    <Float16Type as ArrowPrimitiveType>::Native::from_f32(
                                        unit * 0.2,
                                    )
                                    .to_f32(),
                                );
                            }
                        } else {
                            flat.push((((i * 31 + d * 17) % 101) as f32 - 50.0) / 50.0);
                        }
                    }
                }
                let fsl = FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, false)),
                    dim as i32,
                    Arc::new(Float32Array::from(flat)),
                    None,
                )
                .unwrap();
                let schema = Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("vector", fsl.data_type().clone(), false),
                ]));
                let batch = RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int64Array::from_iter_values(0..n as i64)),
                        Arc::new(fsl),
                    ],
                )
                .unwrap();
                let q: Vec<f32> = (0..dim).map(|d| ((d * 13) % 29) as f32 / 29.0).collect();
                (
                    schema,
                    batch,
                    Arc::new(Float32Array::from(q)),
                    Some(file_version),
                    file_version == LanceFileVersion::V2_3 && widened_f16,
                )
            }
            VectorSpec::F16L2 { dim } => {
                let mut flat = Vec::with_capacity(n * dim);
                for i in 0..n {
                    for d in 0..dim {
                        let v = (((i * 31 + d * 17) % 101) as f32 - 50.0) / 50.0;
                        flat.push(<Float16Type as ArrowPrimitiveType>::Native::from_f32(v));
                    }
                }
                let fsl = FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float16, false)),
                    dim as i32,
                    Arc::new(Float16Array::from(flat)),
                    None,
                )
                .unwrap();
                let schema = Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("vector", fsl.data_type().clone(), false),
                ]));
                let batch = RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int64Array::from_iter_values(0..n as i64)),
                        Arc::new(fsl),
                    ],
                )
                .unwrap();
                let q: Vec<_> = (0..dim)
                    .map(|d| {
                        <Float16Type as ArrowPrimitiveType>::Native::from_f32(
                            ((d * 13) % 29) as f32 / 29.0,
                        )
                    })
                    .collect();
                (
                    schema,
                    batch,
                    Arc::new(Float16Array::from(q)),
                    Some(LanceFileVersion::V2_2),
                    false,
                )
            }
            VectorSpec::BinaryHamming { byte_dim } => {
                let mut flat = Vec::with_capacity(n * byte_dim);
                for i in 0..n {
                    for d in 0..byte_dim {
                        flat.push(((i * 37 + d * 19) % 251) as u8);
                    }
                }
                let fsl = FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::UInt8, false)),
                    byte_dim as i32,
                    Arc::new(UInt8Array::from(flat)),
                    None,
                )
                .unwrap();
                let schema = Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("vector", fsl.data_type().clone(), false),
                ]));
                let batch = RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int64Array::from_iter_values(0..n as i64)),
                        Arc::new(fsl),
                    ],
                )
                .unwrap();
                let q: Vec<u8> = (0..byte_dim).map(|d| ((d * 23 + 7) % 251) as u8).collect();
                (
                    schema,
                    batch,
                    Arc::new(UInt8Array::from(q)),
                    Some(LanceFileVersion::V2_2),
                    false,
                )
            }
        };

        let write_params = WriteParams {
            data_storage_version: file_version,
            ..Default::default()
        };
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(write_params),
        )
        .await
        .unwrap();
        ds.create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        // 1. Inspect manifest metadata & on-disk auxiliary.idx page layout.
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

        let rowid_pages: Vec<u64> = aux_reader.metadata().column_metadatas[0]
            .pages
            .iter()
            .map(|p| p.length)
            .collect();
        assert!(
            rowid_pages.len() >= 2 && rowid_pages.len() <= max_parts,
            "{label}: expected colocated per-partition _rowid pages (2..={max_parts}), got {rowid_pages:?}"
        );

        if expect_v23_bss_lz4 {
            assert_eq!(
                rowid_pages,
                vec![128, 128, 128, 128],
                "{label}: deterministic centroids must yield 4 balanced 128-row partitions"
            );
            let mut compressed_pages = 0usize;
            for page in aux_reader.metadata().column_infos[1].page_infos.iter() {
                if let PageEncoding::Planar(layout) = &page.encoding {
                    let mut enc = match layout.values.as_ref().unwrap().codec.as_ref() {
                        Some(pb23::value_plane::Codec::Chunked(v)) => {
                            v.compression.as_ref().unwrap()
                        }
                        Some(pb23::value_plane::Codec::Zipped(v)) => {
                            v.compression.as_ref().unwrap()
                        }
                        _ => continue,
                    };
                    while let Some(Compression::FixedSizeList(list)) = &enc.compression {
                        enc = list.values.as_deref().unwrap();
                    }
                    let is_v23_compressed = match &enc.compression {
                        Some(Compression::General(g)) => {
                            matches!(
                                g.values.as_deref().and_then(|v| v.compression.as_ref()),
                                Some(Compression::ByteStreamSplit(_))
                            ) && g.compression.as_ref().unwrap().scheme()
                                == CompressionScheme::CompressionAlgorithmLz4
                        }
                        Some(Compression::ShiftedBitpacking(s)) => {
                            s.compressed_bits_per_value < s.uncompressed_bits_per_value
                        }
                        _ => false,
                    };
                    if is_v23_compressed {
                        compressed_pages += 1;
                    }
                }
            }
            assert_eq!(
                compressed_pages,
                aux_reader.metadata().column_infos[1].page_infos.len(),
                "{label}: every v2.3 IVF_FLAT auxiliary.idx vector page must use v2.3 compression (BSS+LZ4 or ShiftedBitpacking), got {:?}",
                aux_reader.metadata().column_infos[1]
                    .page_infos
                    .iter()
                    .map(|p| &p.encoding)
                    .collect::<Vec<_>>()
            );
        }

        // 2. Verify strictly 1 post-open read IOP & exact physical byte span per partition.
        let mut row_start = 0u64;
        for &part_rows in &rowid_pages {
            let row_end = row_start + part_rows;
            let mut min_off = u64::MAX;
            let mut max_end = 0u64;
            for cm in &aux_reader.metadata().column_metadatas {
                let mut r = 0u64;
                for p in &cm.pages {
                    let pe = r + p.length;
                    if r >= row_start && pe <= row_end {
                        for (&off, &sz) in p.buffer_offsets.iter().zip(p.buffer_sizes.iter()) {
                            if sz > 0 {
                                min_off = min_off.min(off);
                                max_end = max_end.max(off + sz);
                            }
                        }
                    }
                    r = pe;
                }
            }
            let expected_span_bytes = max_end - min_off;
            let _ = store.io_stats_incremental();
            // SAFETY: Serialized via #[serial].
            unsafe {
                std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "1");
            }
            let sg_part: Vec<RecordBatch> = aux_reader
                .read_stream(
                    ReadBatchParams::Range(row_start as usize..row_end as usize),
                    part_rows as u32,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let stats = store.io_stats_incremental();
            assert_eq!(
                stats.read_iops, 1,
                "{label}: expected strictly 1 read IOP for partition {row_start}..{row_end}, got {}",
                stats.read_iops
            );
            assert_eq!(
                stats.read_bytes, expected_span_bytes,
                "{label}: expected exact single-GET span bytes for partition {row_start}..{row_end}"
            );
            let got_rows: usize = sg_part.iter().map(|b| b.num_rows()).sum();
            assert_eq!(got_rows as u64, part_rows);
            row_start = row_end;
        }

        // 3. Compare full Dataset::scan search under single-GET=0 vs single-GET=1 for bit-exact parity.
        let run = |sg: bool| {
            let query_arr = query_arr.clone();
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
                let nn = scan.nearest("vector", query_arr.as_ref(), 10).unwrap();
                nn.distance_metric(metric);
                nn.nprobes(max_parts).approx_mode(ApproxMode::Normal);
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
        assert_eq!(normal.len(), 10, "{label}: expected 10 nearest results");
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
