// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::tests::{dataset, model, open};
use super::*;
use arrow_array::{Float32Array, ListArray, RecordBatchIterator};
use arrow_buffer::OffsetBuffer;
use lance_index::vector::flat::index::{FlatIndex, FlatQuantizer};
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::pq::ProductQuantizer;
use lance_index::vector::sq::{
    ScalarQuantizer,
    builder::{SQBuildParams, SqInputSpace, SqModel},
    storage::ScalarQuantizationMetadata,
};
use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
use std::sync::atomic::{AtomicBool, Ordering};
use uuid::Uuid;

#[test]
fn test_bounded_pq_sample_size_for_limit_widening_budget() {
    let limit_384m = Some(384 * 1024 * 1024);
    let default_pq_rows = 256 * 256;

    // Int8 x 1536 accounts for 1 B Int8 + 4 B widened Float32 = 5 B/dim:
    // floor(96 MiB / (1536 * 5)) = 13,107 rows.
    assert_eq!(
        bounded_pq_sample_size_for_limit(default_pq_rows, 1536, &DataType::Int8, limit_384m),
        13_107
    );
    // Float16 x 1536 accounts for 2 B Float16 + 4 B widened Float32 = 6 B/dim:
    // floor(96 MiB / (1536 * 6)) = 10,922 rows.
    assert_eq!(
        bounded_pq_sample_size_for_limit(default_pq_rows, 1536, &DataType::Float16, limit_384m),
        10_922
    );
    // Float32 x 256 keeps all 65,536 requested rows inside 384 MiB (64 MiB <= 96 MiB).
    assert_eq!(
        bounded_pq_sample_size_for_limit(default_pq_rows, 256, &DataType::Float32, limit_384m),
        default_pq_rows
    );
    // Uncapped / large hosts preserve the full sample size.
    assert_eq!(
        bounded_pq_sample_size_for_limit(
            default_pq_rows,
            1536,
            &DataType::Int8,
            Some(64 * 1024 * 1024 * 1024),
        ),
        default_pq_rows
    );
    assert_eq!(
        bounded_pq_sample_size_for_limit(default_pq_rows, 1536, &DataType::Int8, None),
        default_pq_rows
    );
}

#[tokio::test]
async fn test_train_quantizer_int8_1536_with_precomputed_centroids() -> Result<()> {
    use arrow_array::{Int8Array, RecordBatchIterator};
    use lance_index::vector::flat::index::FlatIndex;
    use lance_index::vector::pq::{PQBuildParams, ProductQuantizer};

    let dim = 1536i32;
    let rows = 512usize;
    let item_field = Arc::new(Field::new("item", DataType::Int8, false));
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "vec",
        DataType::FixedSizeList(item_field.clone(), dim),
        false,
    )]));
    let values: Vec<i8> = (0..rows * dim as usize)
        .map(|i| ((i % 127) as i8).wrapping_sub(63))
        .collect();
    let fsl =
        FixedSizeListArray::try_new(item_field, dim, Arc::new(Int8Array::from(values)), None)?;
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)])?;
    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://train_quantizer_int8_1536",
        None,
    )
    .await?;

    // Pre-supplied Float32 IVF centroids (2 partitions x 1536d) as required for Int8 L2.
    let centroids = FixedSizeListArray::try_new_from_values(
        arrow_array::Float32Array::from(vec![0.0f32; 2 * dim as usize]),
        dim,
    )?;
    let ivf = IvfModel::new(centroids, None);
    let pq_params = PQBuildParams {
        num_sub_vectors: 16,
        num_bits: 4,
        max_iters: 2,
        sample_rate: 16,
        ..Default::default()
    };
    let options = BuildOptions::<FlatIndex, ProductQuantizer>::new(
        ds,
        "vec".to_string(),
        Path::from("idx"),
        DistanceType::L2,
        None,
        None,
        Some(pq_params),
        (),
        None,
        false,
    );
    let pq = train_quantizer(&options, &ivf).await?;
    assert_eq!(pq.dimension, dim as usize);
    assert_eq!(pq.num_sub_vectors, 16);
    assert_eq!(pq.num_bits, 4);
    Ok(())
}

#[rstest::rstest]
#[case::normalized(SqInputSpace::L2Normalized, true)]
#[case::raw(SqInputSpace::Raw, false)]
#[tokio::test]
async fn test_supplied_sq_model_uses_index_input_space(
    #[case] input_space: SqInputSpace,
    #[case] compatible: bool,
) -> Result<()> {
    let metadata = ScalarQuantizationMetadata {
        dim: 1,
        num_bits: 8,
        bounds: 0.25..1.0,
    };
    let params = SQBuildParams {
        sample_rate: usize::MAX,
        model: Some(SqModel::try_new(metadata.clone(), input_space)?),
        ..Default::default()
    };
    let options = BuildOptions::<FlatIndex, ScalarQuantizer>::new(
        dataset().await,
        "vec".into(),
        Path::from("idx"),
        DistanceType::Cosine,
        None,
        None,
        Some(params),
        (),
        None,
        false,
    );
    let result = train_quantizer(&options, &model()).await;
    if compatible {
        assert_eq!(result?.metadata(None), metadata);
    } else {
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("cannot encode vectors")
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_compute_residual_owned_reuses_sampler_buffer_in_place() -> Result<()> {
    use arrow_array::{Float32Array, RecordBatchIterator};

    let dim = 4i32;
    let rows = 32usize;
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "vec",
        DataType::FixedSizeList(item_field.clone(), dim),
        false,
    )]));
    let values: Vec<f32> = (0..rows * dim as usize).map(|i| (i as f32) + 1.0).collect();
    let fsl =
        FixedSizeListArray::try_new(item_field, dim, Arc::new(Float32Array::from(values)), None)?;
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)])?;
    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://compute_residual_owned_inplace",
        None,
    )
    .await?;

    // Real sampler output uses Arrow's MutableBuffer allocation.
    let sample = utils::maybe_sample_training_data(&ds, "vec", 16, None).await?;
    assert_eq!(sample.len(), 16);
    let original_vals: Vec<f32> = sample
        .values()
        .as_primitive::<Float32Type>()
        .values()
        .to_vec();
    let in_ptr = sample.values().to_data().buffers()[0].as_ptr();

    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![1.0f32, 2.0, 3.0, 4.0]),
        dim,
    )?;
    let residual = compute_residual_owned(&centroids, sample, DistanceType::L2)?;
    let out_ptr = residual.values().to_data().buffers()[0].as_ptr();
    assert_eq!(
        out_ptr, in_ptr,
        "uniquely owned sampler buffer must be mutated in place via Buffer::into_mutable"
    );
    let res_vals = residual.values().as_primitive::<Float32Type>().values();
    for (idx, (&orig, &res)) in original_vals.iter().zip(res_vals.iter()).enumerate() {
        let expected = orig - [1.0f32, 2.0, 3.0, 4.0][idx % 4];
        assert!((res - expected).abs() < 1e-6);
    }

    // Shared buffer must fall back cleanly without mutating the other clone.
    let shared = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![10.0f32, 20.0, 30.0, 40.0]),
        dim,
    )?;
    let keep_ref = shared.clone();
    let shared_res = compute_residual_owned(&centroids, shared, DistanceType::L2)?;
    assert_eq!(
        keep_ref.values().as_primitive::<Float32Type>().values(),
        &[10.0, 20.0, 30.0, 40.0]
    );
    assert_eq!(
        shared_res.values().as_primitive::<Float32Type>().values(),
        &[9.0, 18.0, 27.0, 36.0]
    );

    // Int8 vectors widened once to Float32 and mutated in place without a 3rd copy.
    let int8_vecs = FixedSizeListArray::try_new_from_values(
        arrow_array::Int8Array::from(vec![10i8, 20, 30, 40]),
        dim,
    )?;
    let int8_res = compute_residual_owned(&centroids, int8_vecs, DistanceType::L2)?;
    assert_eq!(int8_res.value_type(), DataType::Float32);
    assert_eq!(
        int8_res.values().as_primitive::<Float32Type>().values(),
        &[9.0, 18.0, 27.0, 36.0]
    );
    Ok(())
}

#[tokio::test]
async fn test_retry_after_shuffle_stage_complete_error_reuses_same_spill_scope() -> Result<()> {
    use crate::session::Session;
    use lance_index::progress::IndexBuildProgress;
    use lance_io::spill::{LocalSpillStore, SpillStore};

    #[derive(Debug)]
    struct FailOnceShuffleComplete {
        failed: AtomicBool,
    }

    #[lance_derive::async_trait]
    impl IndexBuildProgress for FailOnceShuffleComplete {
        async fn stage_start(&self, _: &str, _: Option<u64>, _: &str) -> Result<()> {
            Ok(())
        }
        async fn stage_progress(&self, _: &str, _: u64) -> Result<()> {
            Ok(())
        }
        async fn stage_complete(&self, stage: &str) -> Result<()> {
            if stage == "shuffle" && !self.failed.swap(true, Ordering::SeqCst) {
                return Err(Error::invalid_input(
                    "injected shuffle stage_complete failure",
                ));
            }
            Ok(())
        }
    }

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let spill_local = Arc::new(LocalSpillStore::new()?);
    let spill_metrics = spill_local.metrics().clone();
    let spill_store: Arc<dyn SpillStore> = spill_local;
    let session = Arc::new(Session::default().with_spill_store(spill_store.clone()));
    let dim = 8usize;
    let rows = 128usize;
    let vals: Vec<f32> = (0..rows * dim).map(|i| (i as f32) * 0.01).collect();
    let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32)?;
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "vec",
        fsl.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)])?;
    let ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        Some(crate::dataset::WriteParams {
            session: Some(session),
            ..Default::default()
        }),
    )
    .await?;

    let id = Uuid::new_v4();
    let progress = Arc::new(FailOnceShuffleComplete {
        failed: AtomicBool::new(false),
    });
    let op_scope = OperationSpillScope::new(&spill_store, 64 * 1024 * 1024)?;
    let scope_metrics_before = op_scope.metrics().unwrap().clone();
    let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
        ds.clone(),
        "vec".to_string(),
        ds.indices_dir().join(id.to_string()),
        DistanceType::L2,
        create_owned_ivf_shuffler(2, dataset_format_version(&ds), None)?,
        Some(IvfBuildParams::new(2)),
        Some(()),
        (),
        None,
    )?;
    builder.with_progress(progress);
    builder.shuffler = None;
    builder.spill_scope = Some(op_scope);

    // Attempt 1 fails in `stage_complete("shuffle")`, retaining `VectorInput::Shuffled`.
    let err = in_memory_shuffle::FORCE_DISK_SHUFFLE
        .scope(true, builder.build())
        .await
        .err()
        .unwrap();
    assert!(
        err.to_string()
            .contains("injected shuffle stage_complete failure")
    );
    let retained_scope = builder
        .spill_scope
        .as_ref()
        .expect("spill_scope must survive retry");
    assert!(
        Arc::ptr_eq(retained_scope.metrics().unwrap(), &scope_metrics_before),
        "retry must retain the exact same OperationSpillScope & DiskQuota"
    );
    assert!(
        retained_scope.charged_bytes() > 0,
        "retained shuffle reader bytes must stay charged across retry boundary"
    );
    assert!(matches!(
        builder.shuffle_data_input.lock().unwrap().as_ref(),
        Some(VectorInput::Shuffled { .. })
    ));

    // Attempt 2 completes using the retained reader + exact same scope and releases all bytes.
    let summary = in_memory_shuffle::FORCE_DISK_SHUFFLE
        .scope(true, builder.build())
        .await?;
    assert_eq!(summary.num_vectors_shuffled, rows);
    let after_scope = builder.spill_scope.as_ref().unwrap();
    assert!(Arc::ptr_eq(
        after_scope.metrics().unwrap(),
        &scope_metrics_before
    ));
    drop(builder);
    assert_eq!(scope_metrics_before.snapshot().charged_bytes, 0);
    assert_eq!(spill_metrics.snapshot().charged_bytes, 0);
    Ok(())
}

#[tokio::test]
async fn test_authoritative_opaque_stream_keeps_parent_recording_and_bounds_shuffle() -> Result<()>
{
    use crate::session::Session;
    use lance_io::spill::{LocalSpillStore, SpillStore};

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let parent_local = Arc::new(LocalSpillStore::new()?);
    let parent_metrics = parent_local.metrics().clone();
    let parent_store: Arc<dyn SpillStore> = parent_local;
    let session = Arc::new(Session::default().with_spill_store(parent_store.clone()));
    let dim = 8usize;
    let rows = 200usize;
    let vals: Vec<f32> = (0..rows * dim).map(|i| (i % 17) as f32).collect();
    let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32)?;
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "vec",
        fsl.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)])?;
    let ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], schema),
        dir.as_str(),
        Some(crate::dataset::WriteParams {
            session: Some(session),
            ..Default::default()
        }),
    )
    .await?;

    // Build an authoritative opaque stream with custom vector values distinct from dataset.
    let opaque_vals: Vec<f32> = (0..rows * dim).map(|i| 100.0 + (i % 23) as f32).collect();
    let opaque_fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(opaque_vals), dim as i32)?;
    let opaque_schema = Arc::new(arrow_schema::Schema::new(vec![
        Field::new(ROW_ID, DataType::UInt64, false),
        Field::new("vec", opaque_fsl.data_type().clone(), false),
    ]));
    let opaque_batch = RecordBatch::try_new(
        opaque_schema.clone(),
        vec![
            Arc::new(UInt64Array::from_iter_values(0..rows as u64)),
            Arc::new(opaque_fsl),
        ],
    )?;
    let opaque_stream = lance_io::stream::RecordBatchStreamAdapter::new(
        opaque_schema,
        stream::iter([Ok(opaque_batch)]),
    );

    let id = Uuid::new_v4();
    // Tight child cap forces windowed/singleton shuffle while parent RecordingInput stays uncapped.
    let tight_cap = 2048u64;
    let op_scope = OperationSpillScope::new(&parent_store, tight_cap)?;
    let scope_metrics = op_scope.metrics().unwrap().clone();
    let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
        ds.clone(),
        "vec".to_string(),
        ds.indices_dir().join(id.to_string()),
        DistanceType::L2,
        create_owned_ivf_shuffler(4, dataset_format_version(&ds), None)?,
        Some(IvfBuildParams::new(4)),
        Some(()),
        (),
        None,
    )?;
    builder.shuffler = None;
    builder.spill_scope = Some(op_scope);
    builder.shuffle_data_input(Some(opaque_stream));

    let summary = builder.build().await?;
    assert_eq!(summary.num_vectors_shuffled, rows);
    assert!(
        scope_metrics.snapshot().peak_charged_bytes <= tight_cap,
        "op_scope peak {} exceeded cap {tight_cap}",
        scope_metrics.snapshot().peak_charged_bytes
    );
    assert_eq!(scope_metrics.snapshot().charged_bytes, 0);
    assert!(
        parent_metrics.snapshot().charged_bytes > tight_cap,
        "authoritative opaque stream RecordingInput must remain on parent store above tight op_scope cap"
    );
    drop(builder);
    assert_eq!(parent_metrics.snapshot().charged_bytes, 0);
    let opened = open::<FlatIndex>(&ds, id).await;
    assert_eq!(opened.num_rows(), rows as u64);
    Ok(())
}

#[tokio::test]
async fn test_singleton_ivf_hnsw_pq_preserves_graph_and_zero_shuffle_spill() -> Result<()> {
    use crate::session::Session;
    use lance_index::vector::pq::PQBuildParams;
    use lance_io::spill::{LocalSpillStore, SpillStore};

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let parent_store: Arc<dyn SpillStore> = Arc::new(LocalSpillStore::new()?);
    let session = Arc::new(Session::default().with_spill_store(parent_store.clone()));
    let dim = 16usize;
    let rows = 1600usize;
    let k_multi = 16usize;
    // Skew partition 0 (1450 rows near 0.0) vs partitions 1..15 (10 rows each
    // near 10.0..150.0) with PQ(16, 8) (16 B/row codes) so uniform planning
    // starts Window 0 with `[0..2)` (`2 * 3500 <= cap / 2 = 7500`) while
    // runtime Window 0 holds 1460 rows (~23.4 KiB raw PQ codes alone > 15 KiB
    // cap) and genuinely triggers `TwoFileShuffler` `DiskCapExceeded` halving
    // to singleton.
    let vals: Vec<f32> = (0..rows)
        .flat_map(|r| {
            let cluster = if r < 1450 {
                0usize
            } else {
                1 + ((r - 1450) / 10).min(k_multi - 2)
            };
            let base = cluster as f32 * 10.0;
            (0..dim).map(move |d| base + (((r * 19 + d * 7) % 97) as f32) * 0.01)
        })
        .collect();
    let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32)?;
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "vec",
        fsl.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)])?;
    let ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        Some(crate::dataset::WriteParams {
            session: Some(session),
            ..Default::default()
        }),
    )
    .await?;

    let multi_centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(
            (0..k_multi)
                .flat_map(|c| std::iter::repeat_n(c as f32 * 10.0, dim))
                .collect::<Vec<_>>(),
        ),
        dim as i32,
    )?;

    // Case A: K = 1 singleton IVF_HNSW_PQ -> 0 B shuffle spill, non-empty HNSW graph.
    // Case B: K = 16 with cap = 15 KiB so `plan_partition_windows` starts with a
    // multi-partition window (`w_end = 2` under `op_cap / 2 = 7.5 KiB`), runtime
    // `TwoFileShuffler` hits `DiskCapExceeded` (`quota_failures > 0`), and
    // adaptive halving falls back to zero-shuffle singleton `[0..1)` while
    // preserving non-empty HNSW graphs.
    for (label, num_partitions, cap) in [
        ("k1_singleton", 1usize, 64 * 1024 * 1024u64),
        ("halved_singleton", k_multi, 15_000u64),
    ] {
        let id = Uuid::new_v4();
        let op_scope = OperationSpillScope::new(&parent_store, cap)?;
        let scope_metrics = op_scope.metrics().unwrap().clone();
        let ivf_params = if num_partitions == 1 {
            IvfBuildParams::new(1)
        } else {
            IvfBuildParams::try_with_centroids(num_partitions, Arc::new(multi_centroids.clone()))?
        };
        let mut builder = IvfIndexBuilder::<HNSW, ProductQuantizer>::new(
            ds.clone(),
            "vec".to_string(),
            ds.indices_dir().join(id.to_string()),
            DistanceType::L2,
            create_owned_ivf_shuffler(num_partitions, dataset_format_version(&ds), None)?,
            Some(ivf_params),
            Some(PQBuildParams::new(16, 8)),
            HnswBuildParams::default(),
            None,
        )?;
        builder.shuffler = None;
        builder.spill_scope = Some(op_scope);
        in_memory_shuffle::FORCE_DISK_SHUFFLE
            .scope(true, builder.build())
            .await?;
        drop(builder);

        let snap = scope_metrics.snapshot();
        if num_partitions == 1 {
            assert_eq!(
                snap.accepted_bytes, 0,
                "{label}: K=1 singleton must not spill to TwoFileShuffler"
            );
        } else {
            assert!(
                snap.quota_failures > 0,
                "{label}: expected runtime DiskCapExceeded to drive adaptive halving to singleton"
            );
            assert!(
                snap.peak_charged_bytes <= cap,
                "{label}: peak {} exceeded cap {cap}",
                snap.peak_charged_bytes
            );
        }
        assert_eq!(snap.charged_bytes, 0);

        let hnsw_idx = crate::index::vector::v2::IVFIndex::<HNSW, ProductQuantizer>::try_new(
            ds.table_state.storage.clone(),
            ds.indices_dir(),
            id,
            None,
            ds.table_state.metadata_cache.as_ref(),
            ds.index_cache.for_index(&id, None),
            HashMap::new(),
            Default::default(),
        )
        .await?;
        assert_eq!(
            hnsw_idx.num_rows(),
            rows as u64,
            "{label}: indexed row count"
        );
        let total_graph_rows: usize = (0..hnsw_idx.ivf_model().num_partitions())
            .map(|p| hnsw_idx.ivf_model().partition_size(p))
            .sum();
        assert!(
            total_graph_rows > 0,
            "{label}: HNSW index_ivf graph rows must be non-empty (got 0)"
        );
        // Graph-backed KNN query across every non-empty partition succeeds.
        let query_obj = lance_index::vector::Query {
            column: "vec".to_string(),
            key: Arc::new(Float32Array::from(vec![0.5f32; dim])),
            k: 5,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: num_partitions,
            maximum_nprobes: Some(num_partitions),
            search_effort: 0.5,
            ef: Some(32),
            refine_factor: None,
            metric_type: Some(DistanceType::L2),
            use_index: true,
            query_parallelism: 0,
            dist_q_c: 0.0,
            approx_mode: Default::default(),
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
        };
        let mut returned_rows = 0usize;
        for p in 0..hnsw_idx.ivf_model().num_partitions() {
            if hnsw_idx.ivf_model().partition_size(p) > 0 {
                let res = hnsw_idx
                    .search_in_partition(
                        p,
                        &query_obj,
                        Arc::new(lance_index::prefilter::NoFilter),
                        &lance_index::metrics::NoOpMetricsCollector,
                    )
                    .await?;
                assert!(
                    res.num_rows() > 0,
                    "{label}: non-empty HNSW partition {p} must return KNN hits"
                );
                returned_rows += res.num_rows();
            }
        }
        assert!(
            returned_rows >= 5,
            "{label}: graph-backed KNN must return at least 5 rows across partitions"
        );
    }
    Ok(())
}

#[test]
fn test_constrained_split_sample_bytes_at_1_5_gib_and_2_gib() {
    const MIB: usize = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;
    assert_eq!(
        super::super::constrained_split_sample_bytes_for_limit(Some(2 * GIB)),
        Some(128 * MIB)
    );
    assert_eq!(
        super::super::constrained_split_sample_bytes_for_limit(Some(3 * GIB / 2)),
        Some(96 * MIB)
    );
    assert_eq!(
        super::super::constrained_split_sample_bytes_for_limit(Some(64 * GIB)),
        Some(4 * 1024 * MIB)
    );
    assert_eq!(
        super::super::constrained_split_sample_bytes_for_limit(None),
        None
    );
}

#[tokio::test]
async fn test_overlay_refresh_stable_row_id_direct_split_sampling() -> Result<()> {
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::index::DatasetIndexExt;
    use crate::index::loading::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use lance_index::IndexType;

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let dim = 8usize;
    let schema = Arc::new(arrow_schema::Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            false,
        ),
    ]));
    let make_batch = |start: i32, count: usize, base: f32| {
        let ids = arrow_array::Int32Array::from_iter_values(start..start + count as i32);
        let mut vals = Vec::with_capacity(count * dim);
        for r in 0..count {
            for c in 0..dim {
                vals.push(base + (r as f32) * 0.1 + (c as f32) * 0.01);
            }
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32).unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(fsl)]).unwrap()
    };

    // Enable stable row IDs, write 2 fragments, delete rows & compact so
    // stable row IDs diverge from physical row addresses!
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(make_batch(0, 40, 0.0))], schema.clone()),
        dir.as_str(),
        Some(crate::dataset::WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await?;
    ds.append(
        RecordBatchIterator::new([Ok(make_batch(40, 40, 100.0))], schema.clone()),
        None,
    )
    .await?;
    ds.delete("id < 20").await?;
    compact_files(&mut ds, CompactionOptions::default(), None).await?;

    // Create IVF_FLAT with tiny target_partition_size = 8 (split_threshold = 32)
    // on 60 surviving rows (stable row IDs 20..80, physical addresses 0..60!).
    let mut ivf_params = IvfBuildParams::new(2);
    ivf_params.target_partition_size = Some(8);
    let params = VectorIndexParams::with_ivf_flat_params(DistanceType::L2, ivf_params);
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &params,
        true,
    )
    .await?;

    // Directly exercise the post-`needs_overlay_refresh` contract where
    // `existing_sources` was cleared (`sources = &[]`) on a compacted
    // stable-row-ID dataset (`address_domain = false`, logical row IDs !=
    // physical addresses).
    let mut big_batch_rows = Vec::new();
    for k in 0..4 {
        big_batch_rows.push(Ok(make_batch(100 + k * 20, 20, 200.0 + k as f32 * 25.0)));
    }
    ds.append(
        RecordBatchIterator::new(big_batch_rows, schema.clone()),
        None,
    )
    .await?;

    let pre_meta = ds.load_indices_by_name("vec_idx").await?;
    let pre_opened = ds
        .open_vector_index(
            "vec",
            &pre_meta[0].uuid,
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await?;
    let refresh_src = RawVectorSource::dataset(
        Arc::new(ds.clone()),
        "vec".to_string(),
        None,
        false,
        false,
        None,
    );
    let (refreshed_ivf, refreshed_update) = ivf_update::update_ivf(
        &ds,
        "vec",
        DistanceType::L2,
        pre_opened.ivf_model(),
        &[],
        &refresh_src,
        8,
        lance_linalg::distance::l2::F32L2Kernel::Standard,
        false,
        None,
    )
    .await?;
    assert!(
        matches!(refreshed_update, IvfUpdate::Split { .. }),
        "overlay-refresh empty-sources update_ivf must trigger Split under logical row IDs"
    );
    assert!(
        refreshed_ivf.num_partitions() > pre_opened.ivf_model().num_partitions(),
        "overlay-refresh empty-sources split must train new centroids under logical row IDs"
    );

    // Optimize with rebalancing triggers split sampling over the stable-row-ID dataset.
    ds.optimize_indices(&OptimizeOptions::default()).await?;

    let idx_meta = ds.load_indices_by_name("vec_idx").await?;
    assert_eq!(idx_meta.len(), 1);
    let opened = ds
        .open_vector_index(
            "vec",
            &idx_meta[0].uuid,
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await?;
    assert!(
        opened.ivf_model().num_partitions() > 2,
        "oversized partitions should split cleanly under stable row IDs"
    );
    assert_eq!(opened.num_rows(), 140u64);
    // Verify exact KNN search matches brute-force top-5 `id`s (recall@5 == 1.0).
    let query_vals = vec![250.0f32; dim];
    let query = Float32Array::from(query_vals.clone());
    let all = ds.scan().try_into_batch().await?;
    let all_ids = all
        .column_by_name("id")
        .unwrap()
        .as_primitive::<arrow_array::types::Int32Type>();
    let all_vecs = all.column_by_name("vec").unwrap().as_fixed_size_list();
    let mut brute: Vec<(f32, i32)> = (0..all.num_rows())
        .map(|r| {
            let row_arr = all_vecs.value(r);
            let vals = row_arr.as_primitive::<Float32Type>();
            let dist: f32 = vals
                .values()
                .iter()
                .zip(&query_vals)
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            (dist, all_ids.value(r))
        })
        .collect();
    brute.sort_by(|a, b| a.0.total_cmp(&b.0));
    let expected_top5: std::collections::HashSet<i32> =
        brute.into_iter().take(5).map(|(_, id)| id).collect();

    let res = ds
        .scan()
        .nearest("vec", &query, 5)?
        .nprobes(opened.ivf_model().num_partitions())
        .try_into_batch()
        .await?;
    assert_eq!(res.num_rows(), 5);
    let got_top5: std::collections::HashSet<i32> = res
        .column_by_name("id")
        .unwrap()
        .as_primitive::<arrow_array::types::Int32Type>()
        .values()
        .iter()
        .copied()
        .collect();
    assert_eq!(
        got_top5, expected_top5,
        "stable-row-ID KNN must match exact brute-force top-5 (recall@5 == 1.0)"
    );
    Ok(())
}

#[tokio::test]
async fn test_m2_delta_neighbors_loss_parity_and_window0_halving() -> Result<()> {
    use crate::session::Session;
    use lance_io::spill::{LocalSpillStore, SpillStore};

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let parent_local = Arc::new(LocalSpillStore::new()?);
    let parent_metrics = parent_local.metrics().clone();
    let parent_store: Arc<dyn SpillStore> = parent_local;
    let session = Arc::new(Session::default().with_spill_store(parent_store.clone()));
    let dim = 4usize;
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "vec",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
        ),
        false,
    )]));
    let make_cluster = |count: usize, center: f32| {
        let mut vals = Vec::with_capacity(count * dim);
        for r in 0..count {
            for c in 0..dim {
                vals.push(center + (r as f32) * 0.05 + (c as f32) * 0.01);
            }
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32).unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap()
    };

    let mut ds = Dataset::write(
        RecordBatchIterator::new(
            [
                Ok(make_cluster(24, 0.0)),
                Ok(make_cluster(24, 10.0)),
                Ok(make_cluster(24, 50.0)),
            ],
            schema.clone(),
        ),
        dir.as_str(),
        Some(crate::dataset::WriteParams {
            session: Some(session),
            ..Default::default()
        }),
    )
    .await?;

    // Build initial 3-partition index with target_partition_size = 12 (split_threshold = 48).
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![
            0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 10.0, 50.0, 50.0, 50.0, 50.0,
        ]),
        dim as i32,
    )?;
    let mut ivf_params = IvfBuildParams::try_with_centroids(3, Arc::new(centroids))?;
    ivf_params.target_partition_size = Some(12);
    let initial_id = Uuid::new_v4();
    let mut init_builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
        ds.clone(),
        "vec".to_string(),
        ds.indices_dir().join(initial_id.to_string()),
        DistanceType::L2,
        create_owned_ivf_shuffler(3, dataset_format_version(&ds), None)?,
        Some(ivf_params),
        Some(()),
        (),
        None,
    )?;
    init_builder.build().await?;
    drop(init_builder);
    let initial_idx = open::<FlatIndex>(&ds, initial_id).await;

    let initial_frags: RoaringBitmap = ds.get_fragments().iter().map(|f| f.id() as u32).collect();

    // Append 80 rows around 0.0..8.0 so partition 0 splits and neighbor
    // partition 1 (center 10.0) exercises M2 delta-only neighbor reassignment!
    ds.append(
        RecordBatchIterator::new([Ok(make_cluster(80, 2.0))], schema.clone()),
        None,
    )
    .await?;
    let new_frag_id = ds.get_fragments().last().unwrap().id() as u32;
    let source = ExistingIndex::from_dataset(
        initial_idx,
        ds.clone(),
        initial_frags,
        RoaringBitmap::new(),
        true,
    );

    // Explicitly confirm M2 `delta_neighbors` is non-empty for this dataset-backed source.
    let check_src = RawVectorSource::dataset(
        Arc::new(ds.clone()),
        "vec".to_string(),
        Some(vec![new_frag_id]),
        true,
        false,
        None,
    );
    let (_, check_update) = ivf_update::update_ivf(
        &ds,
        "vec",
        DistanceType::L2,
        source.index.ivf_model(),
        std::slice::from_ref(&source),
        &check_src,
        12,
        lance_linalg::distance::l2::F32L2Kernel::Standard,
        true,
        None,
    )
    .await?;
    assert!(
        check_update
            .delta_neighbors()
            .is_some_and(|dn| !dn.is_empty()),
        "M2 delta_neighbors must be active on dataset-backed split neighbor"
    );
    drop(check_src);
    assert_eq!(parent_metrics.snapshot().charged_bytes, 0);

    // Run with generous cap (single window) vs 3 KiB cap (starts multi-partition
    // Window 0, hits runtime DiskCapExceeded, and halves cleanly!).
    let run_opt = |cap: u64| {
        let ds = ds.clone();
        let source = source.clone();
        let parent_store = parent_store.clone();
        async move {
            let id = Uuid::new_v4();
            let op_scope = OperationSpillScope::new(&parent_store, cap)?;
            let scope_metrics = op_scope.metrics().unwrap().clone();
            let raw_src = RawVectorSource::dataset(
                Arc::new(ds.clone()),
                "vec".to_string(),
                Some(vec![new_frag_id]),
                true,
                false,
                Some(op_scope.clone()),
            );
            let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
                ds.clone(),
                "vec".to_string(),
                ds.indices_dir().join(id.to_string()),
                DistanceType::L2,
                create_owned_ivf_shuffler(3, dataset_format_version(&ds), None)?,
                None,
                Some(()),
                (),
                None,
            )?;
            builder
                .with_ivf(source.index.ivf_model().clone())
                .with_existing_index_sources(vec![source])
                .with_target_partition_size(Some(12));
            builder.shuffler = None;
            builder.optimize_options = Some(OptimizeOptions::default());
            builder.spill_scope = Some(op_scope);
            *builder.shuffle_data_input.lock().unwrap() = Some(VectorInput::Replayable(raw_src));
            in_memory_shuffle::FORCE_DISK_SHUFFLE
                .scope(true, builder.build())
                .await?;
            let idx = open::<FlatIndex>(&ds, id).await;
            Ok::<_, Error>((idx, scope_metrics.snapshot()))
        }
    };

    let (idx_large, _large_snap) = run_opt(64 * 1024 * 1024).await?;
    let (idx_halved, halved_snap) = run_opt(3 * 1024).await?;
    assert!(
        halved_snap.quota_failures > 0,
        "halved M2 run must hit runtime DiskCapExceeded and adaptively halve Window 0"
    );
    assert!(halved_snap.peak_charged_bytes <= 3 * 1024);
    assert!(idx_large.ivf_model().num_partitions() > 3);
    assert_eq!(
        idx_large.ivf_model().num_partitions(),
        idx_halved.ivf_model().num_partitions()
    );
    assert_eq!(idx_large.num_rows(), 152u64);
    assert_eq!(idx_halved.num_rows(), 152u64);
    let loss_large = idx_large.ivf_model().loss().unwrap_or(0.0);
    let loss_halved = idx_halved.ivf_model().loss().unwrap_or(0.0);
    assert!(
        (loss_large - loss_halved).abs() <= 1e-3 * loss_large.abs().max(1.0),
        "M2 + Window-0 halving loss mismatch: large={loss_large} vs halved={loss_halved}"
    );

    // Verify exact KNN top-5 row-ID parity between single-window and halved M2 runs.
    let query_obj = lance_index::vector::Query {
        column: "vec".to_string(),
        key: Arc::new(Float32Array::from(vec![8.5f32; dim])),
        k: 5,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: idx_large.ivf_model().num_partitions(),
        maximum_nprobes: Some(idx_large.ivf_model().num_partitions()),
        search_effort: 1.0,
        ef: None,
        refine_factor: None,
        metric_type: Some(DistanceType::L2),
        use_index: true,
        query_parallelism: 0,
        dist_q_c: 0.0,
        approx_mode: Default::default(),
        segment_ef: Default::default(),
        rq_graph_scoring: Default::default(),
    };
    let collect_top5 = |idx: Arc<crate::index::vector::v2::IVFIndex<FlatIndex, FlatQuantizer>>| {
        let query_obj = query_obj.clone();
        async move {
            let mut scored = Vec::new();
            for p in 0..idx.ivf_model().num_partitions() {
                if idx.ivf_model().partition_size(p) > 0 {
                    let b = idx
                        .search_in_partition(
                            p,
                            &query_obj,
                            Arc::new(lance_index::prefilter::NoFilter),
                            &lance_index::metrics::NoOpMetricsCollector,
                        )
                        .await?;
                    let ids = b
                        .column_by_name(ROW_ID)
                        .unwrap()
                        .as_primitive::<UInt64Type>();
                    let dists = b
                        .column_by_name(lance_index::vector::DIST_COL)
                        .unwrap()
                        .as_primitive::<Float32Type>();
                    for i in 0..b.num_rows() {
                        scored.push((dists.value(i), ids.value(i)));
                    }
                }
            }
            scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            Ok::<Vec<u64>, Error>(scored.into_iter().take(5).map(|(_, id)| id).collect())
        }
    };
    let top5_large = collect_top5(idx_large).await?;
    let top5_halved = collect_top5(idx_halved).await?;
    assert_eq!(
        top5_large, top5_halved,
        "M2 single-window vs halved KNN top-5 row IDs must match exactly"
    );
    assert_eq!(parent_metrics.snapshot().charged_bytes, 0);
    Ok(())
}

#[tokio::test]
async fn test_multivector_join_assignment_from_dataset_zero_sort_spill() -> Result<()> {
    use crate::index::DatasetIndexExt;
    use crate::index::loading::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use lance_index::IndexType;

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let dim = 4i32;
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));
    let vec_field = Arc::new(Field::new(
        "item",
        DataType::FixedSizeList(item_field.clone(), dim),
        false,
    ));
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "mv",
        DataType::List(vec_field.clone()),
        false,
    )]));

    // 20 rows, each with 2 sub-vectors -> 40 sub-vectors across 4 partitions
    // (target_partition_size = 40 -> join_threshold = 10 -> triggers multivector join!).
    let num_rows = 20usize;
    let mut flat = Vec::with_capacity(num_rows * 2 * dim as usize);
    let mut offsets = vec![0i32];
    for r in 0..num_rows {
        let base = if r < 15 { 0.0f32 } else { 20.0f32 };
        for sub in 0..2 {
            for c in 0..dim as usize {
                flat.push(base + (r as f32) * 0.1 + (sub as f32) * 0.5 + (c as f32) * 0.01);
            }
        }
        offsets.push(((r + 1) * 2) as i32);
    }
    let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(flat), dim)?;
    let list = ListArray::try_new(
        vec_field,
        OffsetBuffer::new(offsets.into()),
        Arc::new(fsl),
        None,
    )?;
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(list)])?;
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        None,
    )
    .await?;

    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![
            0.0, 0.0, 0.0, 0.0, 20.0, 20.0, 20.0, 20.0, 40.0, 40.0, 40.0, 40.0, 60.0, 60.0, 60.0,
            60.0,
        ]),
        dim,
    )?;
    let mut ivf_params = IvfBuildParams::try_with_centroids(4, Arc::new(centroids))?;
    ivf_params.target_partition_size = Some(40);
    let params = VectorIndexParams::with_ivf_flat_params(DistanceType::Cosine, ivf_params);
    ds.create_index(
        &["mv"],
        IndexType::Vector,
        Some("mv_idx".to_string()),
        &params,
        true,
    )
    .await?;

    // Optimize triggers JoinAssignment::assign_from_dataset on the multivector dataset.
    ds.optimize_indices(&OptimizeOptions::default()).await?;
    let metas = ds.load_indices_by_name("mv_idx").await?;
    assert_eq!(metas.len(), 1);
    let opened = ds
        .open_vector_index(
            "mv",
            &metas[0].uuid,
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await?;
    assert!(
        opened.ivf_model().num_partitions() < 4,
        "undersized multivector partitions should join cleanly"
    );
    assert_eq!(opened.num_rows(), 40u64);
    Ok(())
}

#[tokio::test]
async fn test_multivector_split_sampling_respects_aggregate_budget() -> Result<()> {
    // Multivector splits must never be grouped simultaneously (1 live reservoir at a time),
    // and `sample_vectors_batch_from_dataset` must also enforce the aggregate vector cap
    // even if invoked directly with multiple splits.
    assert_eq!(
        ivf_update::plan_split_sample_groups(&[10, 10, 10], true, Some(100)),
        vec![0..1, 1..2, 2..3]
    );
    assert_eq!(
        ivf_update::plan_split_sample_groups(&[10, 10, 10], false, Some(25)),
        vec![0..2, 2..3]
    );
    // Unconstrained RAM still bounds large steady-state split fan-out into
    // RAM-safe groups (e.g. 4,096 splits * 16,384 rows -> 256 groups of 16)
    // while keeping typical 32-split workloads in a single coalesced scan.
    assert_eq!(
        ivf_update::plan_split_sample_groups(&vec![4_096; 32], false, None),
        vec![0..32]
    );
    let large_groups = ivf_update::plan_split_sample_groups(&vec![16_384; 4_096], false, None);
    assert_eq!(large_groups.len(), 256);
    assert!(large_groups.iter().all(|g| g.len() == 16));

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let dim = 4i32;
    let sub_per_row = 16usize;
    let num_rows = 30usize;
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));
    let vec_field = Arc::new(Field::new(
        "item",
        DataType::FixedSizeList(item_field, dim),
        false,
    ));
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "mv",
        DataType::List(vec_field.clone()),
        false,
    )]));
    let mut flat = Vec::with_capacity(num_rows * sub_per_row * dim as usize);
    let mut offsets = vec![0i32];
    for r in 0..num_rows {
        for s in 0..sub_per_row {
            for c in 0..dim as usize {
                flat.push((r as f32) * 0.5 + (s as f32) * 0.05 + (c as f32) * 0.01);
            }
        }
        offsets.push(((r + 1) * sub_per_row) as i32);
    }
    let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(flat), dim)?;
    let list = ListArray::try_new(
        vec_field,
        OffsetBuffer::new(offsets.into()),
        Arc::new(fsl),
        None,
    )?;
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(list)])?;
    let ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        None,
    )
    .await?;

    let mut split_samples = vec![RoaringTreemap::new(); 3];
    for r in 0..num_rows as u64 {
        split_samples[(r / 10) as usize].insert(r);
    }
    let cap = 48usize;
    let res = ivf_update::sample_vectors_batch_from_dataset(
        &ds,
        "mv",
        &split_samples,
        None,
        Some(cap),
        true,
    )
    .await?;
    let total_vecs: usize = res
        .iter()
        .map(|opt| opt.as_ref().map_or(0, |a| a.len()))
        .sum();
    assert!(
        total_vecs <= cap && total_vecs > 0,
        "aggregate multivector reservoir vectors {total_vecs} must be in 1..={cap}"
    );
    // Also verify exact `[new..., old...]` ordering when `new_split_samples` is provided.
    let mut new_only = vec![RoaringTreemap::new(); 3];
    for s in 0..3u64 {
        // Mark the highest-numbered rows in each split as `new` (stored after `old` in dataset).
        for r in (s * 10 + 7)..(s * 10 + 10) {
            new_only[s as usize].insert(r);
        }
    }
    let ordered = ivf_update::sample_vectors_batch_from_dataset(
        &ds,
        "mv",
        &split_samples,
        Some(&new_only),
        None,
        true,
    )
    .await?;
    for (s, arr_opt) in ordered.iter().enumerate() {
        let arr = arr_opt.as_ref().expect("split sample should exist");
        let vals = arr
            .values()
            .as_primitive::<arrow_array::types::Float32Type>();
        // Each row `r` has `sub_per_row` (16) vectors of `dim` (4) floats whose first
        // element is `(r as f32) * 0.5`. The first `3 * sub_per_row` vectors must come
        // from `new` rows (`s*10+7..s*10+10`), followed by `old` rows (`s*10..s*10+7`).
        let first_val = vals.value(0);
        let old_start_val = vals.value(3 * sub_per_row * dim as usize);
        assert_eq!(first_val, (s * 10 + 7) as f32 * 0.5);
        assert_eq!(old_start_val, (s * 10) as f32 * 0.5);
    }
    Ok(())
}

#[tokio::test]
async fn test_multivector_logical_id_join_streaming_zero_sort_spill() -> Result<()> {
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::index::DatasetIndexExt;
    use crate::index::loading::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use lance_index::IndexType;

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let dim = 4i32;
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));
    let vec_field = Arc::new(Field::new(
        "item",
        DataType::FixedSizeList(item_field, dim),
        false,
    ));
    let schema = Arc::new(arrow_schema::Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("mv", DataType::List(vec_field.clone()), false),
    ]));

    let make_mv_batch = |start: i32, count: usize, base: f32| {
        let ids = arrow_array::Int32Array::from_iter_values(start..start + count as i32);
        let mut flat = Vec::with_capacity(count * 3 * dim as usize);
        let mut offsets = vec![0i32];
        for r in 0..count {
            for sub in 0..3 {
                for c in 0..dim as usize {
                    flat.push(base + (r as f32) * 0.1 + (sub as f32) * 0.25 + (c as f32) * 0.01);
                }
            }
            offsets.push(((r + 1) * 3) as i32);
        }
        let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(flat), dim).unwrap();
        let list = ListArray::try_new(
            vec_field.clone(),
            OffsetBuffer::new(offsets.into()),
            Arc::new(fsl),
            None,
        )
        .unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(list)]).unwrap()
    };

    // Enable stable row IDs, delete early rows, and compact so logical row IDs
    // diverge from physical row addresses (`address_domain == false`).
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(make_mv_batch(0, 20, 0.0))], schema.clone()),
        dir.as_str(),
        Some(crate::dataset::WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await?;
    ds.append(
        RecordBatchIterator::new([Ok(make_mv_batch(20, 10, 20.0))], schema.clone()),
        None,
    )
    .await?;
    ds.delete("id < 10").await?;
    compact_files(&mut ds, CompactionOptions::default(), None).await?;

    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![
            0.0, 0.0, 0.0, 0.0, 20.0, 20.0, 20.0, 20.0, 40.0, 40.0, 40.0, 40.0, 60.0, 60.0, 60.0,
            60.0,
        ]),
        dim,
    )?;
    let mut ivf_params = IvfBuildParams::try_with_centroids(4, Arc::new(centroids))?;
    ivf_params.target_partition_size = Some(60);
    let params = VectorIndexParams::with_ivf_flat_params(DistanceType::Cosine, ivf_params);
    ds.create_index(
        &["mv"],
        IndexType::Vector,
        Some("mv_idx".to_string()),
        &params,
        true,
    )
    .await?;

    ds.optimize_indices(&OptimizeOptions::default()).await?;
    let metas = ds.load_indices_by_name("mv_idx").await?;
    assert_eq!(metas.len(), 1);
    let opened = ds
        .open_vector_index(
            "mv",
            &metas[0].uuid,
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await?;
    assert!(
        opened.ivf_model().num_partitions() < 4,
        "undersized stable-row-ID multivector partitions should join via streaming"
    );
    // 20 surviving rows * 3 sub-vectors each = 60 sub-vectors.
    assert_eq!(opened.num_rows(), 60u64);
    Ok(())
}

#[test]
fn test_delta_neighbor_grouping_bounds_lookup_entries() {
    const GIB: u64 = 1024 * 1024 * 1024;
    assert_eq!(
        max_delta_source_map_entries_for_limit(Some(3 * GIB / 2)),
        786_432
    );
    assert_eq!(
        max_delta_source_map_entries_for_limit(Some(2 * GIB)),
        1_048_576
    );
    assert_eq!(
        max_delta_source_map_entries_for_limit(Some(64 * GIB)),
        2_097_152
    );

    let make_map = |start: u64, len: u64| -> RoaringTreemap { (start..start + len).collect() };
    // Small partitions pack together; an oversized partition (> max_entries)
    // is isolated as a singleton group (scanned via zero-alloc `DeltaSourceLookup::Single`).
    let rows = vec![
        (0usize, make_map(0, 60)),
        (1usize, make_map(100, 30)),
        (2usize, make_map(200, 150)),
        (3usize, make_map(400, 40)),
    ];
    assert_eq!(
        plan_delta_neighbor_groups(&rows, 100),
        vec![0..2, 2..3, 3..4]
    );
    let passes = plan_existing_scan_passes(true, &rows, 100);
    assert_eq!(passes.len(), 3);
    assert!(matches!(
        passes[0],
        ExistingScanPass::DeltaGroup {
            group: Range { start: 0, end: 2 },
            include_split: true
        }
    ));
    assert!(matches!(
        passes[1],
        ExistingScanPass::DeltaGroup {
            group: Range { start: 2, end: 3 },
            include_split: false
        }
    ));

    // When the first delta neighbor itself exceeds max_entries, split rows run
    // in their own pass so the oversized neighbor uses `DeltaSourceLookup::Single(q)`.
    let oversized_first = vec![(0usize, make_map(0, 150)), (1usize, make_map(200, 40))];
    let passes = plan_existing_scan_passes(true, &oversized_first, 100);
    assert_eq!(passes.len(), 3);
    assert!(matches!(passes[0], ExistingScanPass::SplitOnly));
    assert!(matches!(
        passes[1],
        ExistingScanPass::DeltaGroup {
            group: Range { start: 0, end: 1 },
            include_split: false
        }
    ));
}

#[tokio::test]
async fn test_budgeted_merge_permit_retained_until_drop_and_hnsw_row_bytes() {
    let sem = Arc::new(tokio::sync::Semaphore::new(10));
    let permit = sem.clone().acquire_many_owned(7).await.unwrap();
    let budgeted = Budgeted {
        value: 42usize,
        permit: None,
        entry_permit: Some(permit),
        output_lease: None,
    };
    assert_eq!(sem.available_permits(), 3);
    drop(budgeted);
    assert_eq!(sem.available_permits(), 10);

    let schema = arrow_schema::Schema::new(vec![
        ROW_ID_FIELD.as_ref().clone(),
        Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 1024),
            false,
        ),
    ]);
    let flat_row_bytes = estimate_per_row_merge_weight(&schema, QuantizationType::Flat, false);
    let hnsw_flat_row_bytes = estimate_per_row_merge_weight(&schema, QuantizationType::Flat, true);
    let pq_row_bytes = estimate_per_row_merge_weight(&schema, QuantizationType::Product, false);
    let hnsw_pq_row_bytes = estimate_per_row_merge_weight(&schema, QuantizationType::Product, true);
    assert!(
        flat_row_bytes >= 4096 + 8,
        "1024d f32 flat row bytes should be >= 4104, got {flat_row_bytes}"
    );
    assert_eq!(
        hnsw_flat_row_bytes, flat_row_bytes,
        "HNSW input admission matches decoded storage row bytes"
    );
    assert_eq!(
        pq_row_bytes,
        flat_row_bytes * 2,
        "FlatIndex PQ merge row weight must double base storage row bytes"
    );
    assert_eq!(
        hnsw_pq_row_bytes, flat_row_bytes,
        "HNSW PQ input admission matches decoded storage row bytes"
    );

    // Regression: a default-size K=1 1,048,576-row 128-byte PQ HNSW_PQ
    // append must admit within BOTH the 1.5 GiB (384 MiB) and 2.0 GiB
    // (512 MiB) default brokers instead of failing before graph build.
    let pq128_schema = arrow_schema::Schema::new(vec![
        ROW_ID_FIELD.as_ref().clone(),
        Field::new(
            PQ_CODE_COLUMN,
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, true)), 128),
            false,
        ),
    ]);
    let pq128_hnsw_weight =
        estimate_per_row_merge_weight(&pq128_schema, QuantizationType::Product, true);
    let pq128_1m_admit = lance_index::vector::v3::shuffler::conservative_partition_admission_bytes(
        1_048_576,
        pq128_hnsw_weight,
    )
    .unwrap();
    assert!(
        pq128_1m_admit <= 384 * 1024 * 1024,
        "1M PQ(128) HNSW_PQ admission ({pq128_1m_admit}) must fit 384 MiB (1.5 GiB) broker"
    );
    for pool_limit in [384 * 1024 * 1024, 512 * 1024 * 1024] {
        let pool: Arc<dyn MemoryPool> =
            lance_index::vector::v3::shuffler::memory::NoGrowMemoryPool::new(pool_limit);
        let broker = MemoryPoolBroker::new(pool, "test-hnsw-pq128-1m");
        let lease = broker.try_acquire(pq128_1m_admit).unwrap();
        assert_eq!(lease.total_bytes(), pq128_1m_admit);
        drop(lease);
    }

    // Regression: deferred preassigned routing must reuse upstream
    // `KeepFiniteVectors` via `partition_scorer` so integer child nulls are
    // dropped just like upstream.
    let uint8_vals = arrow_array::UInt8Array::from(vec![
        Some(1),
        Some(2),
        Some(3),
        None, // child null in row 1
    ]);
    let uint8_fsl = FixedSizeListArray::try_new_from_values(uint8_vals, 2).unwrap();
    let uint8_centroids =
        FixedSizeListArray::try_new_from_values(arrow_array::UInt8Array::from(vec![1u8, 2u8]), 2)
            .unwrap();
    let uint8_schema = Arc::new(arrow_schema::Schema::new(vec![
        ROW_ID_FIELD.as_ref().clone(),
        Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, true)), 2),
            true,
        ),
    ]));
    let uint8_batch = RecordBatch::try_new(
        uint8_schema,
        vec![
            Arc::new(UInt64Array::from(vec![10u64, 20u64])),
            Arc::new(uint8_fsl),
        ],
    )
    .unwrap();
    let scorer = IvfTransformer::new_partition_transformer_with_l2(
        uint8_centroids.clone(),
        DistanceType::Hamming,
        "vec",
        F32L2Kernel::Standard,
    );
    let filtered = attach_known_partition_and_loss(
        &uint8_batch,
        "vec",
        &scorer,
        &DeltaSourceLookup::Single(0),
        &uint8_centroids,
        DistanceType::Hamming,
        false,
    )
    .unwrap();
    assert_eq!(filtered.num_rows(), 1);
    assert_eq!(
        filtered
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<UInt64Type>()
            .value(0),
        10
    );
}

#[tokio::test]
async fn test_hnsw_windowed_singleton_enforces_shared_memory_pool() -> Result<()> {
    use datafusion::execution::memory_pool::MemoryPool;
    use lance_index::vector::pq::PQBuildParams;
    use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
    use lance_index::vector::v3::shuffler::memory::NoGrowMemoryPool;
    use lance_io::spill::LocalSpillStore;

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let parent_store: Arc<dyn lance_io::spill::SpillStore> =
        Arc::new(LocalSpillStore::with_cap(64 * 1024 * 1024)?);

    let dim = 32usize;
    let rows = 512usize;
    let mut vals = Vec::with_capacity(rows * dim);
    for r in 0..rows {
        for d in 0..dim {
            vals.push(((r * 17 + d * 7) % 113) as f32 * 0.01);
        }
    }
    let fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32).unwrap();
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "vec",
        fsl.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        dir.as_str(),
        None,
    )
    .await?;

    // Both K=1 singleton and quota-halved singleton HNSW paths must honor
    // `options.memory_pool`: fail closed with ResourcesExhausted when the
    // pool cannot hold the partition + graph, and track leases cleanly when
    // sufficient budget is provided.
    for (label, num_partitions, spill_cap) in [
        ("k1_singleton", 1usize, 64 * 1024 * 1024u64),
        ("halved_singleton", 4usize, 3 * 1024u64),
    ] {
        let tight_limit = 1024usize;
        let tight_pool = NoGrowMemoryPool::new(tight_limit);
        let tight_pool_dyn: Arc<dyn MemoryPool> = tight_pool.clone();
        let op_scope = OperationSpillScope::new(&parent_store, spill_cap)?;
        let id = Uuid::new_v4();
        let mut builder = IvfIndexBuilder::<HNSW, ProductQuantizer>::new(
            ds.clone(),
            "vec".to_string(),
            ds.indices_dir().join(id.to_string()),
            DistanceType::L2,
            create_owned_ivf_shuffler(num_partitions, dataset_format_version(&ds), None)?,
            Some(IvfBuildParams::new(num_partitions)),
            Some(PQBuildParams::new(4, 8)),
            HnswBuildParams::default(),
            None,
        )?;
        builder.shuffler = None;
        builder.spill_scope = Some(op_scope);
        builder.with_memory_pool(Arc::clone(&tight_pool_dyn));
        let Err(err) = builder.build().await else {
            panic!("{label}: tight pool must reject oversized HNSW singleton");
        };
        let err_msg = err.to_string();
        assert!(
            err_msg.contains("Resources exhausted")
                || err_msg.contains("ResourcesExhausted")
                || err_msg.contains("Failed to allocate additional"),
            "{label}: expected memory pool exhaustion error, got: {err_msg}"
        );
        assert!(
            tight_pool.peak_reserved() <= tight_limit,
            "{label}: peak {} exceeded tight limit {tight_limit}",
            tight_pool.peak_reserved()
        );
        drop(builder);
        assert_eq!(
            tight_pool.reserved(),
            0,
            "{label}: tight pool must release all leases after error"
        );

        let ok_limit = 4 * 1024 * 1024usize;
        let ok_pool = NoGrowMemoryPool::new(ok_limit);
        let ok_pool_dyn: Arc<dyn MemoryPool> = ok_pool.clone();
        let ok_scope = OperationSpillScope::new(&parent_store, spill_cap)?;
        let ok_id = Uuid::new_v4();
        let mut ok_builder = IvfIndexBuilder::<HNSW, ProductQuantizer>::new(
            ds.clone(),
            "vec".to_string(),
            ds.indices_dir().join(ok_id.to_string()),
            DistanceType::L2,
            create_owned_ivf_shuffler(num_partitions, dataset_format_version(&ds), None)?,
            Some(IvfBuildParams::new(num_partitions)),
            Some(PQBuildParams::new(4, 8)),
            HnswBuildParams::default(),
            None,
        )?;
        ok_builder.shuffler = None;
        ok_builder.spill_scope = Some(ok_scope);
        ok_builder.with_memory_pool(Arc::clone(&ok_pool_dyn));
        ok_builder.build().await?;
        assert!(
            ok_pool.peak_reserved() > 0,
            "{label}: HNSW windowed singleton must acquire leases from shared memory_pool"
        );
        assert!(
            ok_pool.peak_reserved() <= ok_limit,
            "{label}: peak {} exceeded ok limit {ok_limit}",
            ok_pool.peak_reserved()
        );
        drop(ok_builder);
        assert_eq!(
            ok_pool.reserved(),
            0,
            "{label}: ok pool must release all leases after build"
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_hnsw_k1_singleton_sparse_nullable_vectors_does_not_overreserve() -> Result<()> {
    use arrow_buffer::NullBuffer;
    use datafusion::execution::memory_pool::MemoryPool;
    use lance_index::vector::flat::index::FlatQuantizer;
    use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
    use lance_index::vector::v3::shuffler::memory::NoGrowMemoryPool;
    use lance_io::spill::LocalSpillStore;

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let parent_store: Arc<dyn lance_io::spill::SpillStore> =
        Arc::new(LocalSpillStore::with_cap(64 * 1024 * 1024)?);

    // 16,384 nullable 128d Float32 rows with only 64 valid vectors:
    // unfiltered fragment count * per-row weight (> 8 MiB) far exceeds the
    // 2 MiB pool, while the 64 surviving vectors + HNSW graph fit easily.
    let dim = 128usize;
    let total_rows = 16_384usize;
    let valid_rows = 64usize;
    let mut vals = vec![0.0f32; total_rows * dim];
    let mut valid_flags = vec![false; total_rows];
    for r in 0..valid_rows {
        valid_flags[r] = true;
        for d in 0..dim {
            vals[r * dim + d] = ((r * 13 + d * 7) % 97) as f32 * 0.01;
        }
    }
    let fsl = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", arrow_schema::DataType::Float32, true)),
        dim as i32,
        Arc::new(Float32Array::from(vals)),
        Some(NullBuffer::from(valid_flags)),
    )
    .unwrap();
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "vec",
        fsl.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        dir.as_str(),
        None,
    )
    .await?;

    let pool_limit = 2 * 1024 * 1024usize;
    let pool = NoGrowMemoryPool::new(pool_limit);
    let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
    let op_scope = OperationSpillScope::new(&parent_store, 64 * 1024 * 1024)?;
    let id = Uuid::new_v4();
    let mut builder = IvfIndexBuilder::<HNSW, FlatQuantizer>::new(
        ds.clone(),
        "vec".to_string(),
        ds.indices_dir().join(id.to_string()),
        DistanceType::L2,
        create_owned_ivf_shuffler(1, dataset_format_version(&ds), None)?,
        Some(IvfBuildParams::new(1)),
        Some(()),
        HnswBuildParams::default(),
        None,
    )?;
    builder.shuffler = None;
    builder.spill_scope = Some(op_scope);
    builder.with_memory_pool(Arc::clone(&pool_dyn));
    builder.build().await?;

    assert!(
        pool.peak_reserved() > 0,
        "sparse nullable K=1 HNSW singleton must still account leases for surviving rows"
    );
    assert!(
        pool.peak_reserved() <= pool_limit,
        "peak {} exceeded pool limit {pool_limit}",
        pool.peak_reserved()
    );
    drop(builder);
    assert_eq!(pool.reserved(), 0, "pool must release all leases");
    Ok(())
}

#[tokio::test]
async fn test_transposed_pq_merge_nontransposed_uses_zero_spill_under_tiny_cap() -> Result<()> {
    use crate::index::DatasetIndexExt;
    use crate::index::vector::VectorIndexParams;
    use datafusion::execution::memory_pool::MemoryPool;
    use lance_index::IndexType;
    use lance_index::vector::pq::PQBuildParams;
    use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
    use lance_index::vector::v3::shuffler::memory::NoGrowMemoryPool;
    use lance_io::spill::LocalSpillStore;

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let dim = 32usize;
    let rows = 4096usize;
    let mut vals = Vec::with_capacity(rows * dim);
    for r in 0..rows {
        for d in 0..dim {
            vals.push(((r * 19 + d * 11) % 101) as f32 * 0.01);
        }
    }
    let fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32).unwrap();
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "vec",
        fsl.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        dir.as_str(),
        None,
    )
    .await?;

    let params = VectorIndexParams::with_ivf_pq_params(
        DistanceType::L2,
        IvfBuildParams::new(1),
        PQBuildParams::new(4, 8),
    );
    ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await?;

    let metas = ds.load_indices_by_name("vec_idx").await?;
    let initial_idx = Arc::new(
        IVFIndex::<FlatIndex, ProductQuantizer>::try_new(
            ds.table_state.storage.clone(),
            ds.indices_dir(),
            metas[0].uuid,
            None,
            ds.table_state.metadata_cache.as_ref(),
            ds.index_cache.for_index(&metas[0].uuid, None),
            HashMap::new(),
            Default::default(),
        )
        .await?,
    );
    assert!(
        initial_idx.storage().metadata().is_transposed(),
        "test fixture must start from a transposed PQ source"
    );

    let parent_store: Arc<dyn lance_io::spill::SpillStore> =
        Arc::new(LocalSpillStore::with_cap(64 * 1024 * 1024)?);
    let tiny_scope = OperationSpillScope::new(&parent_store, 1)?;
    // Tight memory pool forces `weight_bytes > limits.decoded_budget_bytes`
    // so the merge enters `make_merge_flat_stream_writer` with a transposed
    // PQ source and `transpose_codes = false`, while the 1-byte op cap would
    // immediately fail `SpillPqPartitionUntransposer` if it were invoked.
    let pool: Arc<dyn MemoryPool> = NoGrowMemoryPool::new(128 * 1024);
    let out_id = Uuid::new_v4();
    let mut builder = IvfIndexBuilder::<FlatIndex, ProductQuantizer>::new_incremental(
        ds.clone(),
        "vec".to_string(),
        ds.indices_dir().join(out_id.to_string()),
        DistanceType::L2,
        create_owned_ivf_shuffler(1, dataset_format_version(&ds), None)?,
        (),
        None,
        OptimizeOptions::merge(1),
    )?;
    builder
        .with_ivf(initial_idx.ivf_model().clone())
        .with_quantizer(
            initial_idx
                .quantizer()
                .try_into()
                .expect("expected ProductQuantizer"),
        )
        .with_fragment_filter(Vec::new())
        .with_existing_indices(vec![initial_idx], true)
        .with_transpose(false)
        .with_memory_pool(pool);
    builder.spill_scope = Some(tiny_scope);
    builder.build().await?;
    Ok(())
}

#[tokio::test]
async fn test_explicit_shuffle_data_ignores_retained_operation_spill_scope() -> Result<()> {
    use lance_index::vector::flat::index::FlatQuantizer;
    use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
    use lance_io::spill::LocalSpillStore;

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let dim = 32usize;
    let rows = 256usize;
    let mut vals = Vec::with_capacity(rows * dim);
    for r in 0..rows {
        for d in 0..dim {
            vals.push(((r * 17 + d * 5) % 97) as f32 * 0.01);
        }
    }
    let fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32).unwrap();
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "vec",
        fsl.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        dir.as_str(),
        None,
    )
    .await?;

    let parent_store: Arc<dyn lance_io::spill::SpillStore> =
        Arc::new(LocalSpillStore::with_cap(64 * 1024 * 1024)?);
    let tiny_retained_scope = OperationSpillScope::new(&parent_store, 1)?;
    let out_id = Uuid::new_v4();
    let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
        ds.clone(),
        "vec".to_string(),
        ds.indices_dir().join(out_id.to_string()),
        DistanceType::L2,
        create_owned_ivf_shuffler(2, dataset_format_version(&ds), None)?,
        Some(IvfBuildParams::new(2)),
        Some(()),
        (),
        None,
    )?;
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![0.0f32; 2 * dim]),
        dim as i32,
    )
    .unwrap();
    builder
        .with_ivf(IvfModel::new(centroids, None))
        .with_quantizer(FlatQuantizer::new(dim, DistanceType::L2));
    // Simulate a tiny OperationSpillScope retained on the builder after a
    // prior failed/cancelled run: explicit `shuffle_data(Some(...))` uses a
    // non-windowed shuffler and must NOT inherit that cap.
    builder.spill_scope = Some(tiny_retained_scope);
    let data = ds.scan().with_row_id().try_into_stream().await?;
    builder.shuffle_data(Some(data)).await?;
    Ok(())
}

#[tokio::test]
async fn test_custom_not_supported_spill_store_compatibility_for_fresh_and_optimize() -> Result<()>
{
    use std::sync::atomic::{AtomicUsize, Ordering};

    use lance_io::spill::{LocalSpillStore, Spill, SpillMetrics, SpillResources, SpillStore};
    use lance_io::traits::Writer;

    struct MinimalCustomSpillStore {
        inner: LocalSpillStore,
        new_spill_calls: Arc<AtomicUsize>,
    }

    #[lance_derive::async_trait]
    impl SpillStore for MinimalCustomSpillStore {
        async fn new_spill(&self) -> Result<(Box<dyn Writer>, Box<dyn Spill>)> {
            self.new_spill_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.new_spill().await
        }
    }

    struct FailingCustomSpillStore;

    #[lance_derive::async_trait]
    impl SpillStore for FailingCustomSpillStore {
        async fn new_spill(&self) -> Result<(Box<dyn Writer>, Box<dyn Spill>)> {
            Err(Error::internal("should not spill when scope fails"))
        }

        fn scope_with_resources(
            &self,
            _cap_bytes: Option<u64>,
            _resources: Arc<dyn SpillResources>,
        ) -> Result<(Arc<dyn SpillStore>, Arc<SpillMetrics>)> {
            Err(Error::io("simulated operational scope error"))
        }
    }

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let new_spill_calls = Arc::new(AtomicUsize::new(0));
    let custom_store: Arc<dyn SpillStore> = Arc::new(MinimalCustomSpillStore {
        inner: LocalSpillStore::new()?,
        new_spill_calls: Arc::clone(&new_spill_calls),
    });
    let session =
        Arc::new(crate::session::Session::default().with_spill_store(Arc::clone(&custom_store)));

    let dim = 4usize;
    let rows = 32usize;
    let vals: Vec<f32> = (0..rows * dim).map(|i| (i % 17) as f32 * 0.25).collect();
    let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32)?;
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "vec",
        fsl.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)])?;
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema.clone()),
        dir.as_str(),
        Some(crate::dataset::WriteParams {
            session: Some(Arc::clone(&session)),
            ..Default::default()
        }),
    )
    .await?;

    // Non-optimize fresh build (`optimize_options: None`) must succeed on a
    // custom `SpillStore` that only implements `new_spill`.
    let mut fresh_builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
        ds.clone(),
        "vec".to_string(),
        ds.indices_dir().join(Uuid::new_v4().to_string()),
        DistanceType::L2,
        create_owned_ivf_shuffler(2, dataset_format_version(&ds), None)?,
        Some(IvfBuildParams::new(2)),
        Some(()),
        (),
        None,
    )?;
    fresh_builder.shuffler = None;
    let summary = fresh_builder.build().await?;
    assert_eq!(summary.num_vectors_shuffled, rows);
    assert!(
        fresh_builder.spill_scope.is_none(),
        "fresh build on custom NotSupported store must proceed without fabricating a local scope"
    );

    // Optimize build (`optimize_options: Some(...)`) and end-to-end
    // `Dataset::optimize_indices()` must also preserve compatibility with
    // custom `SpillStore` backends returning `Error::NotSupported`.
    let mut opt_builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
        ds.clone(),
        "vec".to_string(),
        ds.indices_dir().join(Uuid::new_v4().to_string()),
        DistanceType::L2,
        create_owned_ivf_shuffler(2, dataset_format_version(&ds), None)?,
        Some(IvfBuildParams::new(2)),
        Some(()),
        (),
        None,
    )?;
    opt_builder.shuffler = None;
    opt_builder.optimize_options = Some(OptimizeOptions::default());
    let opt_summary = opt_builder.build().await?;
    assert_eq!(opt_summary.num_vectors_shuffled, rows);
    assert!(
        opt_builder.spill_scope.is_none(),
        "optimize build on custom NotSupported store must use caller store without fabricating a local scope"
    );

    use crate::index::DatasetIndexExt;
    use crate::index::vector::VectorIndexParams;
    use lance_index::IndexType;
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        None,
        &VectorIndexParams::ivf_flat(2, DistanceType::L2),
        false,
    )
    .await?;
    let vals2: Vec<f32> = (0..rows * dim)
        .map(|i| ((i + 3) % 19) as f32 * 0.25)
        .collect();
    let fsl2 = FixedSizeListArray::try_new_from_values(Float32Array::from(vals2), dim as i32)?;
    let batch2 = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl2)])?;
    ds.append(RecordBatchIterator::new([Ok(batch2)], schema.clone()), None)
        .await?;
    let calls_before_opt = new_spill_calls.load(Ordering::Relaxed);
    in_memory_shuffle::FORCE_DISK_SHUFFLE
        .scope(true, ds.optimize_indices(&OptimizeOptions::merge(1)))
        .await?;
    assert!(
        new_spill_calls.load(Ordering::Relaxed) > calls_before_opt,
        "Dataset::optimize_indices() must route spills through the caller's custom SpillStore"
    );

    // Operational `scope_with_resources` errors must still propagate.
    let fail_dir = lance_core::utils::tempfile::TempStrDir::default();
    let fail_session = Arc::new(
        crate::session::Session::default().with_spill_store(Arc::new(FailingCustomSpillStore)),
    );
    let fail_vals: Vec<f32> = (0..rows * dim).map(|i| (i % 13) as f32 * 0.25).collect();
    let fail_fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(fail_vals), dim as i32)?;
    let fail_batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fail_fsl)])?;
    let fail_ds = Dataset::write(
        RecordBatchIterator::new([Ok(fail_batch)], schema),
        fail_dir.as_str(),
        Some(crate::dataset::WriteParams {
            session: Some(fail_session),
            ..Default::default()
        }),
    )
    .await?;
    let mut fail_builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
        fail_ds.clone(),
        "vec".to_string(),
        fail_ds.indices_dir().join(Uuid::new_v4().to_string()),
        DistanceType::L2,
        create_owned_ivf_shuffler(2, dataset_format_version(&fail_ds), None)?,
        Some(IvfBuildParams::new(2)),
        Some(()),
        (),
        None,
    )?;
    fail_builder.shuffler = None;
    fail_builder.optimize_options = Some(OptimizeOptions::default());
    let err = fail_builder
        .build()
        .await
        .err()
        .expect("operational scope_with_resources errors must propagate");
    assert!(
        err.to_string()
            .contains("simulated operational scope error"),
        "expected operational scope error, got: {err:?}"
    );
    Ok(())
}

#[tokio::test]
async fn test_new_incremental_honors_caller_shuffler_without_raw_spill() -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use lance_index::vector::v3::shuffler::{ShuffleReader, Shuffler};
    use lance_io::spill::{LocalSpillStore, SpillStore};
    use lance_io::stream::RecordBatchStream;

    struct CountingShuffler {
        inner: Box<dyn Shuffler>,
        calls: Arc<AtomicUsize>,
    }

    #[lance_derive::async_trait]
    impl Shuffler for CountingShuffler {
        async fn shuffle(
            &self,
            data: Box<dyn RecordBatchStream + Unpin + 'static>,
        ) -> Result<Box<dyn ShuffleReader>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.shuffle(data).await
        }
    }

    // 128 rows x 256 f32 dims = 128 KiB raw vectors, 4x larger than the
    // session's 32 KiB parent SpillStore cap. If `new_incremental` bypassed
    // the caller's shuffler into the windowed path, `RecordingInput` would
    // spill the raw stream to the parent store and fail with DiskCapExceeded.
    let parent_local = Arc::new(LocalSpillStore::with_cap(32 * 1024)?);
    let parent_metrics = parent_local.metrics();
    let parent_store: Arc<dyn SpillStore> = parent_local;
    let session = Arc::new(crate::session::Session::default().with_spill_store(parent_store));

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let dim = 256usize;
    let rows = 128usize;
    let vals: Vec<f32> = (0..rows * dim).map(|i| (i % 29) as f32 * 0.125).collect();
    let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32)?;
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "vec",
        fsl.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)])?;
    let ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        Some(crate::dataset::WriteParams {
            session: Some(session),
            ..Default::default()
        }),
    )
    .await?;

    let stream = ds
        .scan()
        .project(&["vec"])?
        .with_row_id()
        .try_into_stream()
        .await?;
    let shuffle_calls = Arc::new(AtomicUsize::new(0));
    let shuffler = Box::new(CountingShuffler {
        inner: create_owned_ivf_shuffler(2, dataset_format_version(&ds), None)?,
        calls: Arc::clone(&shuffle_calls),
    });
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![0.0f32; 2 * dim]),
        dim as i32,
    )?;
    let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_incremental(
        ds.clone(),
        "vec".to_string(),
        ds.indices_dir().join(Uuid::new_v4().to_string()),
        DistanceType::L2,
        shuffler,
        (),
        None,
        OptimizeOptions::merge(1),
    )?;
    builder
        .with_ivf(IvfModel::new(centroids, None))
        .with_quantizer(FlatQuantizer::new(dim, DistanceType::L2))
        .shuffle_data_input(Some(stream));

    let summary = builder.build().await?;
    assert_eq!(summary.num_vectors_shuffled, rows);
    assert_eq!(
        shuffle_calls.load(Ordering::Relaxed),
        1,
        "new_incremental must invoke the caller-supplied Shuffler when !update.merges_all()"
    );
    assert_eq!(
        parent_metrics.snapshot().accepted_bytes,
        0,
        "caller-supplied Shuffler path must not record the raw stream into the parent SpillStore"
    );
    Ok(())
}

#[tokio::test]
async fn test_run_cpu_with_split_budget_retains_permit_on_cancellation() -> Result<()> {
    let budget = SplitShuffleBudget::acquire_for_limit(Some(256 * 1024 * 1024))
        .await?
        .expect("256 MiB limit should acquire constrained split shuffle budget");
    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
    let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(0);
    let (finished_tx, finished_rx) = tokio::sync::oneshot::channel::<()>();

    let handle = tokio::spawn(async move {
        run_cpu_with_split_budget(false, Some(budget), move || {
            let _ = started_tx.send(());
            let _ = release_rx.recv();
            let _ = finished_tx.send(());
            Ok::<_, Error>(())
        })
        .await
    });

    started_rx
        .await
        .expect("spawn_cpu worker must start before cancellation");
    handle.abort();
    let _ = handle.await;

    assert!(
        CONSTRAINED_SPLIT_SHUFFLE.try_acquire().is_err(),
        "split shuffle admission permit must remain held while cancelled spawn_cpu worker runs"
    );

    release_tx
        .send(())
        .expect("blocked spawn_cpu worker should accept release signal");
    finished_rx
        .await
        .expect("spawn_cpu worker should finish after release");

    let reacquired = SplitShuffleBudget::acquire_for_limit(Some(256 * 1024 * 1024))
        .await?
        .expect("permit must become available immediately after worker exits");
    drop(reacquired);
    Ok(())
}

#[tokio::test]
async fn test_singleton_pq_multi_batch_mid_ingestion_disk_cap_fallback_counts_all_shuffled_rows()
-> Result<()> {
    use arrow_array::{UInt8Array, UInt32Array};
    use lance_core::datatypes::Schema as LanceSchema;
    use lance_file::writer::FileWriterOptions;
    use lance_io::spill::{LocalSpillStore, SpillStore};
    use lance_io::storage::Storage;
    use std::sync::atomic::AtomicBool;

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let store = Arc::new(Storage::local());
    let code_width = 64usize;
    // 10 * 2,048 = 20,480 rows -> 1.25 MiB PQ codes (> 1 MiB pinned transposer
    // buffer), guaranteeing Pass 1 hits `DiskCapExceeded` mid-ingestion on a
    // strict prefix before EOF.
    let num_batches = 10usize;
    let batch_rows = 2_048usize;
    let total_rows = num_batches * batch_rows;
    let (pq, storage_schema, input_schema) =
        streaming::optimize_tests::make_pq_stream_test_fixture(code_width, false);
    let batches: Vec<RecordBatch> = (0..num_batches)
        .map(|b| {
            let start = (b * batch_rows) as u64;
            let ids = UInt64Array::from_iter_values(start..start + batch_rows as u64);
            let pids = UInt32Array::from(vec![0u32; batch_rows]);
            let codes = vec![(b as u8).wrapping_add(1); batch_rows * code_width];
            let fsl =
                FixedSizeListArray::try_new_from_values(UInt8Array::from(codes), code_width as i32)
                    .unwrap();
            RecordBatch::try_new(
                Arc::clone(&input_schema),
                vec![Arc::new(ids), Arc::new(pids), Arc::new(fsl)],
            )
            .unwrap()
        })
        .collect();

    // Cap `LocalSpillStore` at 1 byte (without proactive `spill_scope`) so
    // Pass 1 enters `SpillPqPartitionTransposer`, fails mid-ingestion when
    // flushing the 1 MiB code buffer before EOF, and falls back to multi-pass
    // `write_pq_zero_spill_stripes`.
    let tiny_spill: Arc<dyn SpillStore> = Arc::new(LocalSpillStore::with_cap(1)?);
    let path = Path::from(dir.as_ref()).join("pq_mid_fallback_count.lance");
    let writer = file_versions::create_writer(
        ConcreteFileVersion::V2_1,
        store.create(&path).await?,
        LanceSchema::try_from(storage_schema.as_ref())?,
        FileWriterOptions::default(),
    )?;
    let config = streaming::FreshFlatStreamConfig {
        store: (*store).clone(),
        storage_path: path,
        format_version: ConcreteFileVersion::V2_1,
        transpose_codes: true,
        column: "vec".to_string(),
        quantizer: pq,
        identity_field: Field::new(ROW_ID, DataType::UInt64, false),
        storage_schema,
        frag_reuse_index: None,
        memory_budget_bytes: 1024,
        spill_scope: None,
        spill_store: Some(tiny_spill),
    };

    let opens = Arc::new(AtomicUsize::new(0));
    let first_pass_batches = Arc::new(AtomicUsize::new(0));
    let shuffled_counter = Arc::new(AtomicUsize::new(0));
    let counted = Arc::new(AtomicBool::new(false));
    let opens_cb = Arc::clone(&opens);
    let first_pass_cb = Arc::clone(&first_pass_batches);
    let counter_cb = Arc::clone(&shuffled_counter);
    let counted_cb = Arc::clone(&counted);
    let batches = Arc::new(batches);
    let open_stream: streaming::PartitionBatchStreamFactory = Arc::new(move || {
        let open_idx = opens_cb.fetch_add(1, Ordering::SeqCst);
        let batches = Arc::clone(&batches);
        let first_pass = Arc::clone(&first_pass_cb);
        let counter = Arc::clone(&counter_cb);
        let counted = Arc::clone(&counted_cb);
        Box::pin(async move {
            let raw = stream::iter(batches.as_ref().clone().into_iter().map(Ok))
                .inspect(move |_| {
                    if open_idx == 0 {
                        first_pass.fetch_add(1, Ordering::SeqCst);
                    }
                })
                .boxed();
            Ok(count_stream_rows_on_eof(raw, counter, counted))
        })
    });

    let writer_fn = streaming::make_flat_stream_writer_from_factory(
        open_stream,
        Some(total_rows),
        config,
        None,
    );
    let (mut fw, written_rows, _) =
        writer_fn(Some(writer), false, FileWriterOptions::default()).await?;
    fw.take().unwrap().finish().await?;

    let pass1_polled = first_pass_batches.load(Ordering::SeqCst);
    assert!(
        pass1_polled > 0 && pass1_polled < num_batches,
        "pass 1 must abort mid-ingestion on a strict prefix before EOF (polled {pass1_polled}/{num_batches} batches)"
    );
    assert!(
        opens.load(Ordering::SeqCst) >= 2,
        "expected aborted pass 1 + stripe replay, got {} opens",
        opens.load(Ordering::SeqCst)
    );
    assert_eq!(written_rows, total_rows);
    assert_eq!(
        shuffled_counter.load(Ordering::SeqCst),
        total_rows,
        "mid-ingestion DiskCapExceeded fallback must publish the full complete-pass row count"
    );
    Ok(())
}

#[test]
fn test_score_and_filter_raw_batch_full_window_fast_path_matches_loss_and_preserves_cosine_raw()
-> Result<()> {
    let dim = 4i32;
    let centroids_f32 = Float32Array::from(vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let centroids = FixedSizeListArray::try_new_from_values(centroids_f32, dim)?;

    let raw_vals = vec![
        3.0f32, 0.0, 0.0, 0.0, // unnormalized, nearest centroid 0
        0.0, 4.0, 0.0, 0.0, // unnormalized, nearest centroid 1
        2.0, 1.0, 0.0, 0.0, // nearest centroid 0
    ];
    let row_ids = Arc::new(UInt64Array::from(vec![10u64, 20, 30]));
    let vectors = Arc::new(FixedSizeListArray::try_new_from_values(
        Float32Array::from(raw_vals.clone()),
        dim,
    )?);
    let schema = Arc::new(arrow_schema::Schema::new(vec![
        ROW_ID_FIELD.as_ref().clone(),
        Field::new("vec", vectors.data_type().clone(), false),
    ]));
    let batch = RecordBatch::try_new(schema, vec![row_ids, vectors])?;

    // L2 full-window fast path: exact loss + part IDs, no temp column, raw values intact.
    let l2_scorer = IvfTransformer::new_partition_transformer_with_l2(
        centroids.clone(),
        DistanceType::L2,
        "vec",
        F32L2Kernel::Standard,
    );
    let (l2_out, l2_stay, l2_mig, l2_def) = score_and_filter_raw_batch(
        &batch,
        "vec",
        &l2_scorer,
        &centroids,
        DistanceType::L2,
        0..2,
        None,
        None,
        false,
        false,
        None,
    )?;
    assert_eq!(l2_out.num_rows(), 3);
    assert_eq!(l2_stay, 0.0);
    assert!(l2_mig.is_empty() && l2_def.is_empty());
    assert!(l2_out.column_by_name(WINDOW_RAW_VECTOR_COL).is_none());
    // Verify zero-copy fast path: output L2 vector column shares the exact
    // backing buffer pointer of the input batch (proving `filter_record_batch`
    // did not allocate/copy vectors).
    let in_ptr = batch
        .column_by_name("vec")
        .unwrap()
        .as_fixed_size_list()
        .values()
        .to_data()
        .buffers()[0]
        .as_ptr();
    let out_ptr = l2_out
        .column_by_name("vec")
        .unwrap()
        .as_fixed_size_list()
        .values()
        .to_data()
        .buffers()[0]
        .as_ptr();
    assert_eq!(
        out_ptr, in_ptr,
        "L2 full-window fast path must preserve the input vector buffer without filter copy"
    );
    let l2_parts = l2_out
        .column_by_name(PART_ID_COLUMN)
        .unwrap()
        .as_primitive::<datatypes::UInt32Type>();
    assert_eq!(l2_parts.values(), &[0u32, 1, 0]);
    let l2_loss: f64 = l2_out
        .metadata()
        .get(LOSS_METADATA_KEY)
        .unwrap()
        .parse()
        .unwrap();
    // Squared L2 distances: (3-1)^2=4, (4-1)^2=9, (2-1)^2+1^2=2 -> sum = 15.0
    assert!(
        (l2_loss - 15.0).abs() < 1e-4,
        "unexpected L2 loss {l2_loss}"
    );

    // Cosine full-window fast path: restores unnormalized raw vectors and preserves loss.
    let cos_scorer = IvfTransformer::new_partition_transformer_with_l2(
        centroids.clone(),
        DistanceType::Cosine,
        "vec",
        F32L2Kernel::Standard,
    );
    let (cos_out, cos_stay, cos_mig, cos_def) = score_and_filter_raw_batch(
        &batch,
        "vec",
        &cos_scorer,
        &centroids,
        DistanceType::Cosine,
        0..2,
        None,
        None,
        false,
        false,
        None,
    )?;
    assert_eq!(cos_out.num_rows(), 3);
    assert_eq!(cos_stay, 0.0);
    assert!(cos_mig.is_empty() && cos_def.is_empty());
    assert!(cos_out.column_by_name(WINDOW_RAW_VECTOR_COL).is_none());
    let restored = cos_out
        .column_by_name("vec")
        .unwrap()
        .as_fixed_size_list()
        .values()
        .as_primitive::<arrow_array::types::Float32Type>()
        .values();
    assert_eq!(restored, raw_vals.as_slice());
    assert!(cos_out.metadata().contains_key(LOSS_METADATA_KEY));
    Ok(())
}

#[tokio::test]
async fn test_windowed_non_streamed_hnsw_merge_enforces_decoded_peak_guard() -> Result<()> {
    use crate::index::DatasetIndexExt;
    use crate::index::vector::VectorIndexParams;
    use lance_index::IndexType;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::vector::pq::PQBuildParams;
    use lance_io::spill::LocalSpillStore;

    // 1. Direct guard math: K=1, 524,288 existing PQ128 rows, HNSW m=20 under 2 GiB.
    //    decoded peak = 524,288 * (3 * 136 + 736) = ~572 MiB > 512 MiB safe budget.
    let guard_2gib = NonStreamedMergeGuard {
        all_v2_flat_sources: false,
        storage_row_bytes: 136,
        hnsw_per_row_overhead: compute_hnsw_merge_per_row_overhead::<HNSW>(
            &HnswBuildParams::default().num_edges(20),
        ),
        memory_limit: Some(2 * 1024 * 1024 * 1024),
        cpus: 8,
    };
    let err = guard_2gib
        .concurrency_for_rows(524_288)
        .expect_err("524,288 PQ128 HNSW m=20 rows must exceed 2 GiB safe budget");
    assert!(
        err.to_string()
            .contains("exceeds execution worker safe budget"),
        "unexpected error: {err}"
    );
    // Moderate partition size must cap concurrency safely without erroring.
    let capped = guard_2gib
        .concurrency_for_rows(100_000)
        .expect("100k rows should fit 2 GiB safe budget")
        .expect("HNSW merge must return an explicit concurrency cap");
    assert!((1..=8).contains(&capped));

    // 2. End-to-end singleton (K=1) and subdivided multi-partition (K=4, tight spill cap)
    //    HNSW_PQ merges must BOTH enforce `NonStreamedMergeGuard`:
    //    - upfront existing-source check (`validate_existing_sources`),
    //    - singleton `old + streamed_new` check (`build_singleton_partition`), and
    //    - subdivided window `concurrency_for_window` check (`build_merge_partition_stream`).
    let dim = 32usize;
    let make_batch = |start: usize, count: usize| -> RecordBatch {
        let mut vals = Vec::with_capacity(count * dim);
        for r in start..(start + count) {
            for d in 0..dim {
                vals.push((((r * 31 + d * 13) % 97) as f32) * 0.01);
            }
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32).unwrap();
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            fsl.data_type().clone(),
            false,
        )]));
        RecordBatch::try_new(schema, vec![Arc::new(fsl)]).unwrap()
    };

    // Per-row HNSW m=20 + PQ(4,8) peak = 3 * 12 + 736 = 772 B/row.
    // - singleton_k1_existing: 320 existing rows (~247 KiB) > 128 KiB (512 KiB / 4) -> upfront reject.
    // - singleton_k1_combined: 320 existing (~247 KiB) <= 300 KiB (1.2 MB / 4) passes upfront,
    //   but 320 + 128 = 448 combined (~346 KiB) > 300 KiB -> rejected in build_singleton_partition.
    // - subdivided_k4_window: K=4, 320 existing (~80/part, ~62 KiB) + 512 new (~208/part, ~160 KiB)
    //   with 12 KiB spill cap forcing M>1 windows and 500 KiB mem limit (125 KiB safe budget) ->
    //   existing passes upfront, window combined rejected in concurrency_for_window.
    for (label, num_partitions, append_rows, spill_cap_bytes, tight_mem_limit) in [
        (
            "singleton_k1_existing",
            1usize,
            128usize,
            64 * 1024 * 1024u64,
            512 * 1024u64,
        ),
        (
            "singleton_k1_combined",
            1usize,
            128usize,
            64 * 1024 * 1024u64,
            1_200_000u64,
        ),
        (
            "subdivided_k4_window",
            4usize,
            512usize,
            12 * 1024u64,
            500 * 1024u64,
        ),
    ] {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let b0 = make_batch(0, 320);
        let schema = b0.schema();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(b0)], schema.clone()),
            dir.as_str(),
            None,
        )
        .await?;
        let params = VectorIndexParams::with_ivf_hnsw_pq_params(
            DistanceType::L2,
            IvfBuildParams::new(num_partitions),
            HnswBuildParams::default().num_edges(20).ef_construction(40),
            PQBuildParams::new(4, 8),
        );
        ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
            .await?;

        let b1 = make_batch(320, append_rows);
        ds.append(RecordBatchIterator::new(vec![Ok(b1)], schema), None)
            .await?;

        let spill_store: Arc<dyn lance_io::spill::SpillStore> =
            Arc::new(LocalSpillStore::with_cap(spill_cap_bytes)?);
        let session = Arc::new(crate::session::Session::default().with_spill_store(spill_store));
        let mut ds_capped = crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
            .with_session(session)
            .load()
            .await?;

        let err = TEST_MERGE_MEMORY_LIMIT_BYTES
            .scope(Some(tight_mem_limit), async {
                ds_capped.optimize_indices(&OptimizeOptions::merge(1)).await
            })
            .await
            .expect_err(&format!(
                "{label}: HNSW merge exceeding decoded peak budget must fail closed"
            ));
        assert!(
            err.to_string()
                .contains("exceeds execution worker safe budget"),
            "{label}: expected decoded-peak safe-budget rejection, got: {err}"
        );

        // With an ample memory limit, the exact same dataset + spill cap succeeds.
        TEST_MERGE_MEMORY_LIMIT_BYTES
            .scope(Some(2 * 1024 * 1024 * 1024), async {
                ds_capped.optimize_indices(&OptimizeOptions::merge(1)).await
            })
            .await?;
    }

    Ok(())
}

#[tokio::test]
async fn gate_repro_partition_windows_repeat_dataset_reads() -> Result<()> {
    use lance_io::spill::{LocalSpillStore, SpillStore};

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let rows = 2048usize;
    let dim = 16usize;
    let partitions = 32usize;
    let values = (0..rows)
        .flat_map(|r| {
            (0..dim).map(move |d| {
                (r % partitions) as f32 * 10.0 + ((r * 17 + d * 13) % 97) as f32 * 0.0001
            })
        })
        .collect::<Vec<_>>();
    let vectors = FixedSizeListArray::try_new_from_values(Float32Array::from(values), dim as i32)?;
    let batch = RecordBatch::try_from_iter([("vec", Arc::new(vectors) as ArrayRef)])?;
    let schema = batch.schema();
    let ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        Some(crate::dataset::WriteParams {
            max_rows_per_file: 512,
            ..Default::default()
        }),
    )
    .await?;
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(
            (0..partitions)
                .flat_map(|p| std::iter::repeat_n(p as f32 * 10.0, dim))
                .collect::<Vec<_>>(),
        ),
        dim as i32,
    )?;
    let model = IvfModel::new(centroids, None);
    let parent: Arc<dyn SpillStore> = Arc::new(LocalSpillStore::new()?);

    let run = |cap: u64| {
        let ds = ds.clone();
        let parent = Arc::clone(&parent);
        let model = model.clone();
        async move {
            let id = Uuid::new_v4();
            let scope = OperationSpillScope::new(&parent, cap)?;
            let metrics = scope.metrics().unwrap().clone();
            let source = RawVectorSource::dataset(
                Arc::new(ds.clone()),
                "vec".to_string(),
                None,
                false,
                false,
                Some(scope.clone()),
            );
            // Scale the >64MiB production condition down without allocating a
            // large fixture: such Dataset sources always disable raw caching.
            source.disable_replay();
            let mut options = BuildOptions::<FlatIndex, FlatQuantizer>::new(
                ds.clone(),
                "vec".to_string(),
                ds.indices_dir().join(id.to_string()),
                DistanceType::L2,
                None,
                None,
                None,
                (),
                None,
                false,
            );
            options.optimize_options = Some(OptimizeOptions::append());
            let mut input = BuildInput {
                ivf: Some(model),
                quantizer: Some(FlatQuantizer::new(dim, DistanceType::L2)),
                vectors: VectorInput::Replayable(source),
                update: None,
                spill_scope: Some(scope),
            };
            let before = ds.table_state.storage.io_stats_snapshot();
            let summary = build_ivf_index(&options, &mut input, Vec::new()).await?;
            let after = ds.table_state.storage.io_stats_snapshot();
            let bytes = after.read_bytes - before.read_bytes;
            let iops = after.read_iops - before.read_iops;
            assert_eq!(summary.num_vectors_shuffled, rows);
            let index = open::<FlatIndex>(&ds, id).await;
            assert_eq!(index.num_rows(), rows as u64);
            let snap = metrics.snapshot();
            assert!(
                snap.peak_charged_bytes <= cap,
                "peak spill {} exceeded cap {cap}",
                snap.peak_charged_bytes
            );
            assert_eq!(snap.charged_bytes, 0);
            Ok::<_, Error>((bytes, iops))
        }
    };

    let (large_bytes, large_iops) = run(16 * 1024 * 1024).await?;
    let (small_bytes, small_iops) = run(16 * 1024).await?;
    assert!(large_bytes > 0);
    assert!(
        small_bytes <= large_bytes * 2,
        "all rows survived, but windowing repeated dataset I/O: generous={large_bytes} B/{large_iops} reads; small={small_bytes} B/{small_iops} reads (ratio={:.2})",
        small_bytes as f64 / large_bytes as f64,
    );
    Ok(())
}

#[tokio::test]
async fn test_multi_window_disk_spill_deferred_new_rows_bounds_dataset_reads() -> Result<()> {
    use lance_io::spill::{LocalSpillStore, SpillStore};

    // Real multi-window disk-spill + loss-oracle test:
    // - 2048 rows x 1024D (4 KiB/row) across 2 fragments of 1024 rows each with
    //   coprime-strided `(r * 7) % 32` partitions so any 3 adjacent partitions
    //   never occupy adjacent rows, touching 96 non-contiguous runs per
    //   fragment (`runs > 64`) and directly exercising `should_scan_selected_rows`'s
    //   block-gap `Take` path.
    // - Compares persisted IVF loss across:
    //   (a) independent ground-truth L2 oracle,
    //   (b) default in-memory shuffle (`InMemoryShuffleReader`, verifying zero
    //       loss double-counting),
    //   (c) single-window disk shuffle (`FORCE_DISK_SHUFFLE = true`), and
    //   (d) tight-cap multi-window disk shuffle (`FORCE_DISK_SHUFFLE = true`,
    //       verifying `0 < peak <= cap` and `small_bytes <= large_bytes * 2`).
    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let rows = 2048usize;
    let dim = 1024usize;
    let partitions = 32usize;
    let values = (0..rows)
        .flat_map(|r| {
            let p = ((r * 7) % partitions) as f32 * 10.0;
            (0..dim).map(move |d| p + ((r * 17 + d * 13) % 97) as f32 * 0.0001)
        })
        .collect::<Vec<_>>();
    // Independent ground-truth L2 loss oracle: each row `r` is closest to
    // centroid `p = (r * 7) % partitions` (`p * 10.0` in every dimension).
    let oracle_loss: f64 = (0..rows)
        .map(|r| {
            let p = ((r * 7) % partitions) as f32 * 10.0;
            (0..dim)
                .map(|d| {
                    let v = p + ((r * 17 + d * 13) % 97) as f32 * 0.0001;
                    let diff = (v - p) as f64;
                    diff * diff
                })
                .sum::<f64>()
        })
        .sum();
    let vectors = FixedSizeListArray::try_new_from_values(Float32Array::from(values), dim as i32)?;
    let batch = RecordBatch::try_from_iter([("vec", Arc::new(vectors) as ArrayRef)])?;
    let schema = batch.schema();
    let ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        Some(crate::dataset::WriteParams {
            max_rows_per_file: 1024,
            ..Default::default()
        }),
    )
    .await?;
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(
            (0..partitions)
                .flat_map(|p| std::iter::repeat_n(p as f32 * 10.0, dim))
                .collect::<Vec<_>>(),
        ),
        dim as i32,
    )?;
    let model = IvfModel::new(centroids, None);
    let parent: Arc<dyn SpillStore> = Arc::new(LocalSpillStore::new()?);

    let run = |cap: u64, force_disk: bool| {
        let ds = ds.clone();
        let parent = Arc::clone(&parent);
        let model = model.clone();
        async move {
            let id = Uuid::new_v4();
            let scope = OperationSpillScope::new(&parent, cap)?;
            let metrics = scope.metrics().unwrap().clone();
            let source = RawVectorSource::dataset(
                Arc::new(ds.clone()),
                "vec".to_string(),
                None,
                false,
                false,
                Some(scope.clone()),
            );
            source.disable_replay();
            let mut options = BuildOptions::<FlatIndex, FlatQuantizer>::new(
                ds.clone(),
                "vec".to_string(),
                ds.indices_dir().join(id.to_string()),
                DistanceType::L2,
                None,
                None,
                None,
                (),
                None,
                false,
            );
            options.optimize_options = Some(OptimizeOptions::append());
            let mut input = BuildInput {
                ivf: Some(model),
                quantizer: Some(FlatQuantizer::new(dim, DistanceType::L2)),
                vectors: VectorInput::Replayable(source),
                update: None,
                spill_scope: Some(scope),
            };
            let before = ds.table_state.storage.io_stats_snapshot();
            let summary = if force_disk {
                in_memory_shuffle::FORCE_DISK_SHUFFLE
                    .scope(true, build_ivf_index(&options, &mut input, Vec::new()))
                    .await?
            } else {
                build_ivf_index(&options, &mut input, Vec::new()).await?
            };
            // Drop `BuildInput` so any cached `M == 1` `VectorInput::Shuffled`
            // reader releases its spill file before asserting zero residual quota.
            drop(input);
            let after = ds.table_state.storage.io_stats_snapshot();
            let bytes = after.read_bytes - before.read_bytes;
            let iops = after.read_iops - before.read_iops;
            assert_eq!(summary.num_vectors_shuffled, rows);
            let index = open::<FlatIndex>(&ds, id).await;
            assert_eq!(index.num_rows(), rows as u64);
            let snap = metrics.snapshot();
            assert!(
                snap.peak_charged_bytes <= cap,
                "peak spill {} exceeded cap {cap}",
                snap.peak_charged_bytes
            );
            assert_eq!(snap.charged_bytes, 0);
            Ok::<_, Error>((bytes, iops, snap.peak_charged_bytes, index))
        }
    };

    let (_ram_bytes, _ram_iops, ram_peak, idx_ram) = run(32 * 1024 * 1024, false).await?;
    assert_eq!(
        ram_peak, 0,
        "ample-RAM run should shuffle in memory with 0 B temp disk"
    );

    let (large_bytes, large_iops, large_peak, idx_large) = run(32 * 1024 * 1024, true).await?;
    // Each partition holds 64 rows * ~4.1 KiB * 1.05 = ~277 KiB; a 2 MiB cap
    // (50% target = 1 MiB) packs ~3 partitions per window (~10 multi-partition
    // disk-backed windows, 96 non-contiguous runs/fragment > 64).
    let tight_cap = 2 * 1024 * 1024;
    let (small_bytes, small_iops, small_peak, idx_small) = run(tight_cap, true).await?;
    assert!(large_peak > 0, "single-window disk run must spill to disk");
    assert!(
        small_peak > 0 && small_peak <= tight_cap,
        "multi-window disk run must genuinely spill within cap: peak={small_peak}, cap={tight_cap}"
    );
    assert!(
        small_bytes <= large_bytes * 2,
        "deferred multi-window selective fetch exceeded 2x dataset reads: generous={large_bytes} B/{large_iops} reads; tight={small_bytes} B/{small_iops} reads (ratio={:.2})",
        small_bytes as f64 / large_bytes as f64,
    );
    for (label, idx) in [
        ("in_memory_shuffle", &idx_ram),
        ("single_window_disk", &idx_large),
        ("multi_window_disk_deferred", &idx_small),
    ] {
        let loss = idx.ivf_model().loss().unwrap_or(0.0);
        assert!(
            (loss - oracle_loss).abs() <= 1e-3 * oracle_loss.abs().max(1.0),
            "{label}: persisted loss ({loss}) deviated from ground-truth L2 oracle ({oracle_loss})"
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_in_memory_shuffle_spills_seamlessly_to_disk_on_budget_overflow() -> Result<()> {
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use lance_io::spill::{LocalSpillStore, SpillStore};

    let num_partitions = 4usize;
    let batch_rows = 64usize;
    let num_batches = 6usize;
    let dim = 32usize;
    let mut batches = Vec::with_capacity(num_batches);
    let mut expected_loss = 0.0f64;
    let mut expected_counts = [0usize; 4];

    for b in 0..num_batches {
        let start = (b * batch_rows) as u64;
        let row_ids = UInt64Array::from_iter_values(start..start + batch_rows as u64);
        let part_ids = UInt32Array::from_iter_values((0..batch_rows).map(|i| {
            let p = (i + b) % num_partitions;
            expected_counts[p] += 1;
            p as u32
        }));
        let vals: Vec<f32> = (0..batch_rows * dim).map(|i| (i % 17) as f32).collect();
        let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32)?;
        let loss = (b + 1) as f64 * 1.5;
        expected_loss += loss;
        let batch = RecordBatch::try_from_iter([
            (ROW_ID, Arc::new(row_ids) as ArrayRef),
            (PART_ID_COLUMN, Arc::new(part_ids) as ArrayRef),
            ("vec", Arc::new(fsl) as ArrayRef),
        ])?
        .add_metadata(LOSS_METADATA_KEY.to_owned(), loss.to_string())?;
        batches.push(batch);
    }

    let parent: Arc<dyn SpillStore> = Arc::new(LocalSpillStore::new()?);
    let scope = OperationSpillScope::new(&parent, 16 * 1024 * 1024)?;
    let metrics = scope.metrics().unwrap().clone();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));

    // Part A: Pure in-memory shuffle strips `LOSS_METADATA_KEY` from every
    // emitted partition batch while preserving exact `total_loss()`, partition
    // counts, and pool release on drop.
    let ram_stream: BatchStream = stream::iter(batches.clone().into_iter().map(Ok)).boxed();
    let ram_reader = in_memory_shuffle::shuffle_window_in_memory_or_spill(
        ram_stream,
        num_partitions,
        ConcreteFileVersion::V2_1,
        Some(&scope),
        None,
        Arc::clone(&pool),
        1024 * 1024,
    )
    .await?;
    assert_eq!(metrics.snapshot().peak_charged_bytes, 0);
    assert!(
        (ram_reader.total_loss().unwrap_or(0.0) - expected_loss).abs() < 1e-6,
        "in-memory total_loss mismatch: got {:?}, expected {expected_loss}",
        ram_reader.total_loss()
    );
    for (p, &expected) in expected_counts.iter().enumerate() {
        assert_eq!(ram_reader.partition_size(p)?, expected);
        let mut s = ram_reader.read_partition(p).await?.expect("non-empty part");
        let mut seen = 0usize;
        while let Some(b) = s.try_next().await? {
            assert!(
                !b.schema().metadata().contains_key(LOSS_METADATA_KEY),
                "in-memory partition batch must strip LOSS_METADATA_KEY to prevent double counting"
            );
            seen += b.num_rows();
        }
        assert_eq!(seen, expected);
    }
    drop(ram_reader);
    assert_eq!(pool.reserved(), 0, "memory pool reservation must reach 0");

    // Part B: Budget sized so batches 0..2 buffer in RAM (`input_cap = 2.5 *
    // single_batch_bytes`) and batch 2 triggers mid-stream spill of the
    // buffered prefix + overflow batch + remaining tail into `TwoFileShuffler`.
    let single_batch_bytes = batches[0].get_array_memory_size();
    let mid_stream_budget = single_batch_bytes * 5;
    let spill_stream: BatchStream = stream::iter(batches.into_iter().map(Ok)).boxed();
    let reader = in_memory_shuffle::shuffle_window_in_memory_or_spill(
        spill_stream,
        num_partitions,
        ConcreteFileVersion::V2_1,
        Some(&scope),
        None,
        Arc::clone(&pool),
        mid_stream_budget,
    )
    .await?;

    for (p, &expected) in expected_counts.iter().enumerate() {
        assert_eq!(reader.partition_size(p)?, expected);
    }
    assert!(
        (reader.total_loss().unwrap_or(0.0) - expected_loss).abs() < 1e-6,
        "loss mismatch after RAM->disk spill: got {:?}, expected {expected_loss}",
        reader.total_loss()
    );
    assert!(
        metrics.snapshot().peak_charged_bytes > 0,
        "mid-stream overflow must spill buffered prefix + tail to OperationSpillScope disk"
    );
    drop(reader);
    assert_eq!(pool.reserved(), 0, "memory pool reservation must reach 0");
    assert_eq!(metrics.snapshot().charged_bytes, 0);
    Ok(())
}

#[test]
fn test_should_scan_selected_rows_unifies_local_and_cloud_block_coalescing() {
    use super::super::should_scan_selected_rows;

    const CLOUD_BLOCK: u64 = 64 * 1024;
    const LOCAL_BLOCK: u64 = 4 * 1024;

    // Cloud 10M x 1024D Float32 (4096 B/row), tail window = 23/1024 (2.25%):
    // avg gap ~172 KiB > 64 KiB -> must Take (not 44x full fragment scans).
    assert!(!should_scan_selected_rows(
        2_250,
        100_000,
        2_250,
        CLOUD_BLOCK,
        Some(4096),
    ));
    // Cloud 1536D Float32 (6144 B/row) at 5% selectivity: avg gap ~114 KiB > 64 KiB -> Take.
    assert!(!should_scan_selected_rows(
        5_000,
        100_000,
        5_000,
        CLOUD_BLOCK,
        Some(6144),
    ));
    // Cloud 128D Float32 (512 B/row) at 2.5% selectivity (e.g. rebalance split):
    // avg gap ~19.5 KiB <= 64 KiB -> Scan (avoid S3 GET explosion).
    assert!(should_scan_selected_rows(
        2_500,
        100_000,
        2_500,
        CLOUD_BLOCK,
        Some(512),
    ));
    // Local 1024D at 9.4% selectivity (`runs = 96 > 64`): avg gap ~36 KiB > 4 KiB -> Take.
    assert!(!should_scan_selected_rows(
        96,
        1024,
        96,
        LOCAL_BLOCK,
        Some(4096),
    ));
    // >= 25% selectivity scans on both local and cloud.
    assert!(should_scan_selected_rows(
        256,
        1024,
        256,
        LOCAL_BLOCK,
        Some(4096),
    ));
    assert!(should_scan_selected_rows(
        25_000,
        100_000,
        25_000,
        CLOUD_BLOCK,
        Some(4096),
    ));
    // Unknown fixed width (variable multivector) preserves 1/64 threshold.
    assert!(should_scan_selected_rows(
        2_000,
        100_000,
        2_000,
        CLOUD_BLOCK,
        None,
    ));
    assert!(!should_scan_selected_rows(
        1_000,
        100_000,
        1_000,
        CLOUD_BLOCK,
        None,
    ));
}

#[tokio::test]
async fn test_deferred_new_routing_compact_memory_and_spill_overflow() -> Result<()> {
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use lance_io::spill::{LocalSpillStore, SpillStore};

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
    let broker = MemoryPoolBroker::new(Arc::clone(&pool), "DeferredRoutingTest");
    let parent: Arc<dyn SpillStore> = Arc::new(LocalSpillStore::new()?);

    // 1. Compact memory for K = 4096 partitions x 100 fragments (20,000 rows):
    //    avoids O(K * F) RoaringTreemap heap explosion and tracks exact bytes.
    let k = 4096usize;
    let scope = OperationSpillScope::new(&parent, 4 * 1024 * 1024)?;
    let mut routing =
        deferred_routing::DeferredNewRouting::new(k, &broker, Some(scope.clone()), 1024 * 1024);
    let mut expected_w = RoaringTreemap::new();
    for frag in 0u64..100 {
        let mut entries = Vec::with_capacity(200);
        for off in 0u64..200 {
            let row_id = (frag << 32) | off;
            let p = ((frag * 200 + off) % k as u64) as u32;
            if (100..200).contains(&(p as usize)) {
                expected_w.insert(row_id);
            }
            entries.push((p, row_id));
        }
        routing.record_batch(&entries).await?;
    }
    assert!(routing.is_valid());
    assert_eq!(routing.spilled_chunk_count(), 0);
    // 20,000 u16 entries (~40 KiB) + 100 RowRuns (1.6 KiB) + 4096 u64 counts (32 KiB)
    // stays well below 256 KiB despite 409,600 (partition, fragment) pairs!
    assert!(
        routing.reserved_bytes() <= 256 * 1024,
        "compact routing reserved too much RAM: {} B",
        routing.reserved_bytes()
    );
    let extracted = routing.extract_window(100..200).await?;
    let mut got_w = RoaringTreemap::new();
    for (p, ids) in extracted {
        assert!((100..200).contains(&(p as usize)));
        got_w |= ids;
    }
    assert_eq!(got_w, expected_w);
    drop(routing);
    assert_eq!(pool.reserved(), 0);

    // 2. Tight RAM budget forces spill chunks onto `op_scope` while preserving
    //    `is_valid() == true` and 100% row recovery across spilled + RAM runs.
    let spill_scope = OperationSpillScope::new(&parent, 2 * 1024 * 1024)?;
    let spill_metrics = spill_scope.metrics().unwrap().clone();
    let mut spilled =
        deferred_routing::DeferredNewRouting::new(64, &broker, Some(spill_scope), 16 * 1024);
    let mut expected_p5 = RoaringTreemap::new();
    for batch_idx in 0u64..16 {
        let mut entries = Vec::with_capacity(2048);
        for off in 0u64..2048 {
            let row_id = batch_idx * 2048 + off;
            let p = ((row_id * 7) % 64) as u32;
            if p == 5 {
                expected_p5.insert(row_id);
            }
            entries.push((p, row_id));
        }
        spilled.record_batch(&entries).await?;
    }
    assert!(spilled.is_valid(), "spill flush should keep routing valid");
    assert!(
        spilled.spilled_chunk_count() > 0 && spilled.spilled_bytes() > 0,
        "tight RAM cap must flush routing chunks to op_scope"
    );
    let extracted = spilled.extract_window(5..6).await?;
    assert_eq!(extracted.len(), 1);
    assert_eq!(extracted[0].0, 5);
    assert_eq!(extracted[0].1, expected_p5);
    assert_eq!(spilled.partition_count(5), expected_p5.len());
    drop(spilled);
    assert_eq!(pool.reserved(), 0);
    assert_eq!(spill_metrics.snapshot().charged_bytes, 0);

    // 3. Exhausting both RAM and tiny spill cap degrades cleanly with 0 leaks.
    let tiny_scope = OperationSpillScope::new(&parent, 4 * 1024)?;
    let tiny_metrics = tiny_scope.metrics().unwrap().clone();
    let mut degraded =
        deferred_routing::DeferredNewRouting::new(64, &broker, Some(tiny_scope), 8 * 1024);
    for batch_idx in 0u64..8 {
        let entries: Vec<(u32, u64)> = (0u64..2048)
            .map(|off| (((off + batch_idx) % 64) as u32, batch_idx * 2048 + off))
            .collect();
        degraded.record_batch(&entries).await?;
    }
    assert!(!degraded.is_valid());
    assert_eq!(degraded.reserved_bytes(), 0);
    assert_eq!(pool.reserved(), 0);
    assert_eq!(tiny_metrics.snapshot().charged_bytes, 0);
    Ok(())
}

#[test]
fn test_should_reuse_partition_graph_skips_delta_neighbors() {
    let mut delta_neighbors = RoaringBitmap::new();
    delta_neighbors.insert(2);
    delta_neighbors.insert(7);

    // Non-neighbor existing partitions still reuse their old HNSW graph.
    assert!(should_reuse_partition_graph(
        true,
        Some(0),
        &delta_neighbors
    ));
    assert!(should_reuse_partition_graph(
        true,
        Some(5),
        &delta_neighbors
    ));
    // Delta-neighbor partitions skip old-graph reuse and rebuild cleanly like origin/main.
    assert!(!should_reuse_partition_graph(
        true,
        Some(2),
        &delta_neighbors
    ));
    assert!(!should_reuse_partition_graph(
        true,
        Some(7),
        &delta_neighbors
    ));
    // Split child partitions (`None`) and disabled `reuse_graphs` never reuse graphs.
    assert!(!should_reuse_partition_graph(true, None, &delta_neighbors));
    assert!(!should_reuse_partition_graph(
        false,
        Some(0),
        &delta_neighbors
    ));
}
