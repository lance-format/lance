// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! End-to-end tests for per-segment IVF vector norm bounds metadata (`lance:ivf:vector_norm_stats`)
//! and certified unit-norm `DistanceType::Dot` Auto-`nprobes` alignment.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{
    FixedSizeListArray, Float16Array, Float32Array, Int32Array, RecordBatch, RecordBatchIterator,
    cast::AsArray,
};
use arrow_schema::{DataType, Field, Schema};
use datafusion::physical_plan::{ExecutionPlan, collect};
use half::f16;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::cache::{CacheCodec, CacheEntry, LanceCache};
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::prefilter::NoFilter;
use lance_index::progress::NoopIndexBuildProgress;
use lance_index::vector::Query;
use lance_index::vector::bq::RQBuildParams;
use lance_index::vector::distributed::index_merger::merge_partial_vector_auxiliary_files;
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::ivf::storage::{IVF_VECTOR_NORM_STATS_KEY, VectorNormStats};
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_index::{INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, IndexType};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Path;
use lance_io::utils::CachedFileSize;
use lance_linalg::distance::DistanceType;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use uuid::Uuid;

use super::super::{IvfFlatIndex, IvfOpenContext, IvfStateEntryBox};
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::{Dataset, WriteMode, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::vector::VectorIndexParams;
use crate::index::vector::ivf::write_root_vector_index_from_auxiliary;
use crate::io::exec::knn::apply_auto_probe_policy;
use crate::session::Session;

fn make_vectors_batch(
    num_rows: usize,
    dim: usize,
    seed: u64,
    norm_range: (f32, f32),
    id_offset: i32,
) -> (RecordBatch, Arc<Schema>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut values = Vec::with_capacity(num_rows * dim);
    for _ in 0..num_rows {
        let mut v: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0_f32..1.0)).collect();
        let norm = v
            .iter()
            .map(|x| (*x as f64) * (*x as f64))
            .sum::<f64>()
            .sqrt() as f32;
        let target_norm = if (norm_range.1 - norm_range.0).abs() < 1e-7 {
            norm_range.0
        } else {
            rng.random_range(norm_range.0..=norm_range.1)
        };
        let scale = target_norm / norm.max(1e-6);
        for x in &mut v {
            *x *= scale;
        }
        values.extend_from_slice(&v);
    }
    let fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), dim as i32).unwrap();
    let ids = Int32Array::from_iter_values(id_offset..id_offset + num_rows as i32);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            true,
        ),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(fsl)]).unwrap();
    (batch, schema)
}

fn make_f16_unit_batch(num_rows: usize, dim: usize, seed: u64) -> (RecordBatch, Arc<Schema>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut values = Vec::with_capacity(num_rows * dim);
    for _ in 0..num_rows {
        let mut v: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0_f32..1.0)).collect();
        let norm = v
            .iter()
            .map(|x| (*x as f64) * (*x as f64))
            .sum::<f64>()
            .sqrt() as f32;
        for x in &mut v {
            values.push(f16::from_f32(*x / norm.max(1e-6)));
        }
    }
    let fsl =
        FixedSizeListArray::try_new_from_values(Float16Array::from(values), dim as i32).unwrap();
    let ids = Int32Array::from_iter_values(0..num_rows as i32);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float16, true)),
                dim as i32,
            ),
            true,
        ),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(fsl)]).unwrap();
    (batch, schema)
}

async fn read_file_norm_stats(
    dataset: &Dataset,
    index_uuid: &Uuid,
    file_name: &str,
) -> Option<VectorNormStats> {
    let path = dataset
        .indices_dir()
        .join(index_uuid.to_string())
        .join(file_name);
    let store = dataset.table_state.storage.clone();
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
    let fh = scheduler
        .open_file(&path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let reader = FileReader::try_open(
        fh,
        None,
        Arc::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    VectorNormStats::try_parse_metadata(&reader.schema().metadata)
}

async fn strip_norm_stats_key_from_index_file(
    dataset: &Dataset,
    index_uuid: &Uuid,
    file_name: &str,
) {
    // Replace the 27-byte `IVF_VECTOR_NORM_STATS_KEY` with an equal-length
    // unrelated key in the raw file bytes so file size, manifest cached file
    // size, protobuf varints, and footer offsets remain bit-for-bit intact
    // while removing `IVF_VECTOR_NORM_STATS_KEY` from parsed schema metadata.
    let path = dataset
        .indices_dir()
        .join(index_uuid.to_string())
        .join(file_name);
    let store = dataset.table_state.storage.clone();
    let mut bytes = store
        .open(&path)
        .await
        .unwrap()
        .get_all()
        .await
        .unwrap()
        .to_vec();
    let needle = IVF_VECTOR_NORM_STATS_KEY.as_bytes();
    let replacement = b"lance:ivf:vector_norm_strip";
    assert_eq!(needle.len(), replacement.len());
    let mut replaced = 0usize;
    let mut i = 0usize;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            bytes[i..i + needle.len()].copy_from_slice(replacement);
            replaced += 1;
            i += needle.len();
        } else {
            i += 1;
        }
    }
    assert!(
        replaced > 0,
        "expected {IVF_VECTOR_NORM_STATS_KEY} to be present in {path}"
    );
    store.put(&path, &bytes).await.unwrap();
    assert!(
        read_file_norm_stats(dataset, index_uuid, file_name)
            .await
            .is_none(),
        "stripped file must no longer expose {IVF_VECTOR_NORM_STATS_KEY}"
    );
}

#[tokio::test]
async fn test_norm_stats_fresh_builds_all_ivf_variants_and_dtypes() {
    let dim = 32;
    let num_rows = 512;

    // 1. Unit-norm Float32 Dot across IVF_FLAT, IVF_PQ, IVF_SQ, IVF_RQ, IVF_HNSW_FLAT
    let variants: Vec<(&str, VectorIndexParams)> = vec![
        (
            "ivf_flat",
            VectorIndexParams::ivf_flat(4, DistanceType::Dot),
        ),
        (
            "ivf_pq",
            VectorIndexParams::with_ivf_pq_params(
                DistanceType::Dot,
                IvfBuildParams::new(4),
                PQBuildParams::new(4, 8),
            ),
        ),
        (
            "ivf_sq",
            VectorIndexParams::with_ivf_sq_params(
                DistanceType::Dot,
                IvfBuildParams::new(4),
                SQBuildParams::default(),
            ),
        ),
        (
            "ivf_rq",
            VectorIndexParams::with_ivf_rq_params(
                DistanceType::Dot,
                IvfBuildParams::new(4),
                RQBuildParams::new(1),
            ),
        ),
        (
            "ivf_hnsw_flat",
            VectorIndexParams::ivf_hnsw(
                DistanceType::Dot,
                IvfBuildParams::new(4),
                HnswBuildParams::default(),
            ),
        ),
    ];

    for (name, params) in variants {
        let (batch, schema) = make_vectors_batch(num_rows, dim, 1001, (1.0, 1.0), 0);
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
        let uuid = ds.load_indices_by_name("vec_idx").await.unwrap()[0].uuid;
        let idx = ds
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let stats = idx
            .vector_norm_stats()
            .unwrap_or_else(|| panic!("{name}: missing vector_norm_stats"));
        assert!(
            stats.is_unit_norm(),
            "{name}: expected unit norm stats {stats:?}"
        );
        assert_eq!(stats.count, Some(num_rows as u64), "{name}: exact count");
        assert!(
            (stats.mean_norm.unwrap() - 1.0).abs() < 1e-4,
            "{name}: mean"
        );
        assert!(stats.cv_norm.unwrap() < 1e-4, "{name}: cv");
        assert!(
            idx.is_certified_unit_norm_dot(),
            "{name}: expected certified unit-norm Dot"
        );
        // Both index.idx and auxiliary.idx carry identical stats
        let idx_stats = read_file_norm_stats(&ds, &uuid, INDEX_FILE_NAME).await;
        let aux_stats = read_file_norm_stats(&ds, &uuid, INDEX_AUXILIARY_FILE_NAME).await;
        assert_eq!(idx_stats, Some(stats.clone()), "{name}: index.idx mismatch");
        assert_eq!(
            aux_stats,
            Some(stats.clone()),
            "{name}: auxiliary.idx mismatch"
        );
    }

    // 2. Float16 unit-norm Dot certifies cleanly
    let (batch16, schema16) = make_f16_unit_batch(256, 32, 2002);
    let mut ds16 = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch16)], schema16),
        "memory://",
        None,
    )
    .await
    .unwrap();
    ds16.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &VectorIndexParams::ivf_flat(4, DistanceType::Dot),
        true,
    )
    .await
    .unwrap();
    let uuid16 = ds16.load_indices_by_name("vec_idx").await.unwrap()[0].uuid;
    let idx16 = ds16
        .open_vector_index("vector", &uuid16, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(idx16.is_certified_unit_norm_dot());

    // 3. Non-unit Dot records accurate bounds & CV and stays uncertified
    let (batch_nu, schema_nu) = make_vectors_batch(256, 16, 3003, (0.5, 4.0), 0);
    let mut ds_nu = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch_nu)], schema_nu),
        "memory://",
        None,
    )
    .await
    .unwrap();
    ds_nu
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::ivf_flat(4, DistanceType::Dot),
            true,
        )
        .await
        .unwrap();
    let uuid_nu = ds_nu.load_indices_by_name("vec_idx").await.unwrap()[0].uuid;
    let idx_nu = ds_nu
        .open_vector_index("vector", &uuid_nu, &NoOpMetricsCollector)
        .await
        .unwrap();
    let stats_nu = idx_nu.vector_norm_stats().unwrap();
    assert!(stats_nu.min_norm >= 0.49 && stats_nu.max_norm <= 4.01);
    assert!(stats_nu.max_norm > 3.0);
    assert_eq!(stats_nu.count, Some(256));
    assert!(stats_nu.cv_norm.unwrap() > 0.2);
    assert!(!idx_nu.is_certified_unit_norm_dot());

    // 4. L2 & Cosine do NOT write vector norm stats and are never certified
    for metric in [DistanceType::L2, DistanceType::Cosine] {
        let (batch, schema) = make_vectors_batch(256, 16, 4004, (1.0, 1.0), 0);
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::ivf_flat(4, metric),
            true,
        )
        .await
        .unwrap();
        let uuid = ds.load_indices_by_name("vec_idx").await.unwrap()[0].uuid;
        let idx = ds
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(idx.vector_norm_stats().is_none(), "{metric:?}");
        assert!(!idx.is_certified_unit_norm_dot(), "{metric:?}");
    }
}

#[tokio::test]
async fn test_norm_stats_custom_non_unit_centroids_rejected_at_open() {
    let (batch, schema) = make_vectors_batch(256, 2, 5005, (1.0, 1.0), 0);
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    // Pre-supplied non-unit centroids: c_0 = (0.8, 1.6) (||c_0|| = 1.7888), c_1 = (-1.2, 0.5)
    let custom_centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.8_f32, 1.6, -1.2, 0.5]),
            2,
        )
        .unwrap(),
    );
    let ivf_params = IvfBuildParams::try_with_centroids(2, custom_centroids).unwrap();
    let params = VectorIndexParams::with_ivf_flat_params(DistanceType::Dot, ivf_params);
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &params,
        true,
    )
    .await
    .unwrap();
    let uuid = ds.load_indices_by_name("vec_idx").await.unwrap()[0].uuid;
    let idx = ds
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    // Corpus vectors ARE unit-norm, so stats record unit bounds,
    // yet open-time centroid verification rejects certification!
    assert!(idx.vector_norm_stats().unwrap().is_unit_norm());
    assert!(!idx.is_certified_unit_norm_dot());
}

#[tokio::test]
async fn test_norm_stats_remap_and_optimize_reconciliation_and_stale_defense() {
    let dim = 16;

    // --- 1. Remap with 0 drops preserves exact moments; with drops clears moments but keeps bounds ---
    let (batch, schema) = make_vectors_batch(256, dim, 6001, (1.0, 1.0), 0);
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 128,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &VectorIndexParams::ivf_flat(4, DistanceType::Dot),
        true,
    )
    .await
    .unwrap();

    // Compact with 0 deletions -> remap with 0 drops
    let mut ds_nodrop = ds.clone();
    compact_files(
        &mut ds_nodrop,
        CompactionOptions {
            target_rows_per_fragment: 1000,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let uuid0 = ds_nodrop.load_indices_by_name("vec_idx").await.unwrap()[0].uuid;
    let idx0 = ds_nodrop
        .open_vector_index("vector", &uuid0, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(idx0.is_certified_unit_norm_dot());
    assert_eq!(idx0.vector_norm_stats().unwrap().count, Some(256));

    // Delete 32 rows & compact -> remap with drops -> sound [min, max] preserved,
    // exact moments AND mean_centroid_sim cleared -> fails closed to uncertified!
    ds.delete("id < 32").await.unwrap();
    compact_files(
        &mut ds,
        CompactionOptions {
            target_rows_per_fragment: 1000,
            materialize_deletions: true,
            materialize_deletions_threshold: 0.0,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let uuid_drop = ds.load_indices_by_name("vec_idx").await.unwrap()[0].uuid;
    let idx_drop = ds
        .open_vector_index("vector", &uuid_drop, &NoOpMetricsCollector)
        .await
        .unwrap();
    let s_drop = idx_drop.vector_norm_stats().unwrap();
    assert!(s_drop.is_unit_norm());
    assert!(s_drop.count.is_none(), "row drops must clear exact moments");
    assert!(s_drop.cv_norm.is_none());
    assert!(
        s_drop.mean_centroid_sim.is_none(),
        "row drops must clear mean_centroid_sim"
    );
    assert!(
        !idx_drop.is_certified_unit_norm_dot(),
        "lossy remap must fail closed to shipped Dot"
    );

    // Lossless remap of an uncertified source (bounds-only) must NOT upgrade it to certified!
    let identity_map = lance_index::scalar::RowAddrTranslator::sync(
        lance_core::utils::row_addr_remap::RowAddrRemap::Direct(std::collections::HashMap::new()),
    );
    let mut all_frags = roaring::RoaringBitmap::new();
    for frag in ds.get_fragments() {
        all_frags.insert(frag.id() as u32);
    }
    let no_upgrade_uuid = Uuid::new_v4();
    crate::index::vector::ivf::remap_index_file_v3_with_budget(
        &ds,
        &no_upgrade_uuid,
        idx_drop.clone(),
        &identity_map,
        "vector".to_string(),
        Some(&all_frags),
        None,
    )
    .await
    .unwrap();
    let s_no_upgrade = read_file_norm_stats(&ds, &no_upgrade_uuid, INDEX_FILE_NAME)
        .await
        .unwrap();
    assert!(s_no_upgrade.mean_centroid_sim.is_none());
    assert!(!s_no_upgrade.has_valid_unit_norm_dot_centroid_sim());

    // Remap with ALL rows deleted (0 final rows) -> norm stats omitted (None), uncertified!
    let empty_mapping = lance_index::scalar::RowAddrTranslator::sync(
        lance_core::utils::row_addr_remap::RowAddrRemap::Direct(std::collections::HashMap::new()),
    );
    let empty_owned = roaring::RoaringBitmap::new();
    let empty_remap_uuid = Uuid::new_v4();
    crate::index::vector::ivf::remap_index_file_v3_with_budget(
        &ds,
        &empty_remap_uuid,
        idx_drop.clone(),
        &empty_mapping,
        "vector".to_string(),
        Some(&empty_owned),
        None,
    )
    .await
    .unwrap();
    assert!(
        read_file_norm_stats(&ds, &empty_remap_uuid, INDEX_FILE_NAME)
            .await
            .is_none(),
        "0-row remap must omit norm stats on index.idx"
    );
    assert!(
        read_file_norm_stats(&ds, &empty_remap_uuid, INDEX_AUXILIARY_FILE_NAME)
            .await
            .is_none(),
        "0-row remap must omit norm stats on auxiliary.idx"
    );

    // --- 2. optimize_indices: unit + unit (no drops) -> exact merged moments ---
    let (b1, schema) = make_vectors_batch(256, dim, 6101, (1.0, 1.0), 0);
    let (b2, _) = make_vectors_batch(256, dim, 6102, (1.0, 1.0), 256);
    let mut ds_uu = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b1)], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    ds_uu
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::ivf_flat(4, DistanceType::Dot),
            true,
        )
        .await
        .unwrap();
    ds_uu
        .append(RecordBatchIterator::new(vec![Ok(b2)], schema.clone()), None)
        .await
        .unwrap();
    ds_uu
        .optimize_indices(&OptimizeOptions::merge(2))
        .await
        .unwrap();
    let uu_meta = ds_uu.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(uu_meta.len(), 1);
    let idx_uu = ds_uu
        .open_vector_index("vector", &uu_meta[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(idx_uu.is_certified_unit_norm_dot());
    assert_eq!(idx_uu.vector_norm_stats().unwrap().count, Some(512));
    assert!(
        idx_uu
            .vector_norm_stats()
            .unwrap()
            .has_valid_unit_norm_dot_centroid_sim()
    );

    // --- 3. optimize_indices: unit + unit with soft deletions vs materialized deletions ---
    // Soft deletions stay physically inside the IVF segment (filtered at query time),
    // so merging without compaction preserves all 512 physical rows (exact moments!).
    // Materializing deletions first via `compact_files` turns segment 0 bounds-only
    // (`count == None`); merging that bounds-only segment with a fresh exact segment 1
    // must keep `count == None` while preserving unit-norm certification!
    let (b1, _) = make_vectors_batch(256, dim, 6201, (1.0, 1.0), 0);
    let (b2, _) = make_vectors_batch(256, dim, 6202, (1.0, 1.0), 256);
    let mut ds_uud = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b1)], schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 128,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds_uud
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::ivf_flat(4, DistanceType::Dot),
            true,
        )
        .await
        .unwrap();
    ds_uud.delete("id < 10").await.unwrap();
    compact_files(
        &mut ds_uud,
        CompactionOptions {
            target_rows_per_fragment: 1000,
            materialize_deletions: true,
            materialize_deletions_threshold: 0.0,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    ds_uud
        .append(RecordBatchIterator::new(vec![Ok(b2)], schema.clone()), None)
        .await
        .unwrap();
    ds_uud
        .optimize_indices(&OptimizeOptions::merge(2))
        .await
        .unwrap();
    let uud_meta = ds_uud.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(uud_meta.len(), 1);
    let idx_uud = ds_uud
        .open_vector_index("vector", &uud_meta[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let s_uud = idx_uud.vector_norm_stats().unwrap();
    assert!(s_uud.is_unit_norm());
    assert!(s_uud.count.is_none());
    assert!(s_uud.mean_centroid_sim.is_none());
    assert!(
        !idx_uud.is_certified_unit_norm_dot(),
        "merging a lossy bounds-only segment must fail closed to shipped Dot"
    );

    // --- 4. optimize_indices: unit + non-unit -> uncertified ---
    let (b1, _) = make_vectors_batch(256, dim, 6301, (1.0, 1.0), 0);
    let (b2, _) = make_vectors_batch(256, dim, 6302, (2.5, 4.0), 256);
    let mut ds_un = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b1)], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    ds_un
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::ivf_flat(4, DistanceType::Dot),
            true,
        )
        .await
        .unwrap();
    ds_un
        .append(RecordBatchIterator::new(vec![Ok(b2)], schema.clone()), None)
        .await
        .unwrap();
    ds_un
        .optimize_indices(&OptimizeOptions::merge(2))
        .await
        .unwrap();
    let un_meta = ds_un.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(un_meta.len(), 1);
    let idx_un = ds_un
        .open_vector_index("vector", &un_meta[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(!idx_un.is_certified_unit_norm_dot());
    assert!(idx_un.vector_norm_stats().unwrap().max_norm > 2.4);

    // --- 5. Stale IVF_FLAT merge defense: tagged unit + legacy untagged -> stripped from BOTH files ---
    let (b1, _) = make_vectors_batch(256, dim, 6401, (1.0, 1.0), 0);
    let (b2, _) = make_vectors_batch(256, dim, 6402, (3.0, 3.0), 256);
    let mut ds_stale = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b1)], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    ds_stale
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::ivf_flat(4, DistanceType::Dot),
            true,
        )
        .await
        .unwrap();
    // Append second batch as a separate delta segment, then strip norm stats from delta's index.idx
    // (simulating an untagged legacy segment while segment 0's auxiliary.idx still has unit stats!)
    ds_stale
        .append(RecordBatchIterator::new(vec![Ok(b2)], schema), None)
        .await
        .unwrap();
    ds_stale
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let segs = ds_stale.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(segs.len(), 2);
    strip_norm_stats_key_from_index_file(&ds_stale, &segs[1].uuid, INDEX_FILE_NAME).await;
    // Clear cache so merge reads stripped metadata fresh
    ds_stale.index_cache.clear().await;
    ds_stale.table_state.metadata_cache.clear().await;
    ds_stale
        .optimize_indices(&OptimizeOptions::merge(2))
        .await
        .unwrap();
    let merged = ds_stale.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(merged.len(), 1);
    let merged_uuid = merged[0].uuid;
    assert!(
        read_file_norm_stats(&ds_stale, &merged_uuid, INDEX_FILE_NAME)
            .await
            .is_none(),
        "merged index.idx must strip stale norm stats"
    );
    assert!(
        read_file_norm_stats(&ds_stale, &merged_uuid, INDEX_AUXILIARY_FILE_NAME)
            .await
            .is_none(),
        "merged auxiliary.idx must strip stale norm stats (Rule 0)"
    );
    let idx_merged = ds_stale
        .open_vector_index("vector", &merged_uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(!idx_merged.is_certified_unit_norm_dot());
}

#[tokio::test]
async fn test_norm_stats_four_way_cache_reconstruction_parity() {
    let dim = 16;
    let (batch, schema) = make_vectors_batch(512, dim, 7007, (1.0, 1.0), 0);
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &VectorIndexParams::ivf_flat(32, DistanceType::Dot),
        true,
    )
    .await
    .unwrap();
    let uuid = ds.load_indices_by_name("vec_idx").await.unwrap()[0].uuid;

    // (a) Cold open (`try_new`)
    ds.index_cache.clear().await;
    let cold_idx = ds
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    // (b) Live-cache hit
    let live_idx = ds
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    // (c) In-memory `IvfStateEntryBox` reconstruction (`from_cached_state`)
    let concrete = cold_idx.as_any().downcast_ref::<IvfFlatIndex>().unwrap();
    let exported = Arc::new(concrete.to_state_entry());
    let mem_recon = exported
        .state
        .reconstruct(
            ds.table_state.storage.clone(),
            ds.table_state.metadata_cache.as_ref(),
            LanceCache::no_cache(),
            None,
            IvfOpenContext::default(),
        )
        .await
        .unwrap();
    // (d) Persistent serialized disk-cache round-trip (`CacheCodec` on `IvfStateEntryBox`)
    // Zero codec change means pre-existing serialized entries reconstruct identically!
    let codec = CacheCodec::from_impl::<IvfStateEntryBox>();
    let mut encoded = Vec::new();
    codec
        .serialize(&(exported as CacheEntry), &mut encoded)
        .unwrap();
    let decoded = codec
        .deserialize(&bytes::Bytes::from(encoded))
        .hit()
        .unwrap()
        .downcast::<IvfStateEntryBox>()
        .unwrap();
    let disk_recon = decoded
        .state
        .reconstruct(
            ds.table_state.storage.clone(),
            ds.table_state.metadata_cache.as_ref(),
            LanceCache::no_cache(),
            None,
            IvfOpenContext::default(),
        )
        .await
        .unwrap();

    let expected_stats = cold_idx.vector_norm_stats().cloned();
    assert!(
        expected_stats
            .as_ref()
            .is_some_and(VectorNormStats::is_unit_norm)
    );
    assert!(cold_idx.is_certified_unit_norm_dot());

    let dists: Vec<f32> = (0..256).map(|i| 0.2 + (i as f32) * 0.0018).collect();
    let make_query = || Query {
        column: "vector".to_string(),
        key: Arc::new(Float32Array::from(vec![1.0_f32, 0.0])),
        k: 10,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: 1,
        maximum_nprobes: None,
        search_effort: 0.5,
        ef: None,
        refine_factor: None,
        metric_type: Some(DistanceType::Dot),
        use_index: true,
        query_parallelism: 0,
        dist_q_c: 0.0,
        approx_mode: Default::default(),
        segment_ef: Default::default(),
        rq_graph_scoring: Default::default(),
    };

    let mut budgets = Vec::new();
    for (label, idx) in [
        ("cold", cold_idx),
        ("live_cache", live_idx),
        ("mem_reconstruct", mem_recon),
        ("disk_serialized_reconstruct", disk_recon),
    ] {
        assert_eq!(idx.vector_norm_stats(), expected_stats.as_ref(), "{label}");
        assert!(idx.is_certified_unit_norm_dot(), "{label}");
        let mut q = make_query();
        apply_auto_probe_policy(&mut q, idx.as_ref(), &NoFilter, &NoFilter, &dists)
            .await
            .unwrap();
        budgets.push((label, q.minimum_nprobes));
    }
    let expected_budget = crate::dataset::retrieval::compute_auto_probe_nprobes_with_geometry(
        &make_query(),
        &dists,
        DistanceType::Dot,
        None,
        crate::dataset::retrieval::AutoProbeGeometry::new(true)
            .with_mean_centroid_sim(expected_stats.as_ref().and_then(|s| s.mean_centroid_sim)),
    )
    .unwrap();
    let r1_budget = crate::dataset::retrieval::compute_auto_probe_nprobes_with_geometry(
        &make_query(),
        &dists,
        DistanceType::Dot,
        None,
        crate::dataset::retrieval::AutoProbeGeometry::new(true).with_mean_centroid_sim(Some(1.0)),
    )
    .unwrap();
    // Must use exact r_bar-adjusted L2-equivalent budget strictly above both the k=10 floor (24)
    // and the r=1.0 budget, while remaining below shipped Dot (144).
    assert!(
        r1_budget > 24 && expected_budget > r1_budget && expected_budget < 144,
        "expected 24 < r1_budget ({r1_budget}) < expected_budget ({expected_budget}) < 144"
    );
    for (label, b) in budgets {
        assert_eq!(b, expected_budget, "{label}: budget mismatch");
    }
}

#[tokio::test]
async fn test_norm_stats_distributed_merger_and_root_synthesis_flat_and_hnsw() {
    // Build two real Dot shard indices (unit-norm) with shared centroids, run
    // `merge_partial_vector_auxiliary_files` + `write_root_vector_index_from_auxiliary`,
    // and verify both matching (preserved) and tampered/missing sibling index.idx (fail-closed)
    // for BOTH IVF_FLAT and IVF_HNSW_FLAT!
    let dim = 8;
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(
            Float32Array::from({
                let mut v = vec![0.0_f32; 4 * dim];
                for p in 0..4 {
                    v[p * dim + p] = 1.0;
                }
                v
            }),
            dim as i32,
        )
        .unwrap(),
    );

    for (label, is_hnsw) in [("ivf_flat", false), ("ivf_hnsw_flat", true)] {
        let (b0, schema) = make_vectors_batch(128, dim, 8101, (1.0, 1.0), 0);
        let (b1, _) = make_vectors_batch(128, dim, 8102, (1.0, 1.0), 128);

        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(b0)], schema.clone()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let make_params = || {
            let ivf = IvfBuildParams::try_with_centroids(4, centroids.clone()).unwrap();
            if is_hnsw {
                VectorIndexParams::ivf_hnsw(DistanceType::Dot, ivf, HnswBuildParams::default())
            } else {
                VectorIndexParams::with_ivf_flat_params(DistanceType::Dot, ivf)
            }
        };
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &make_params(),
            true,
        )
        .await
        .unwrap();
        ds.append(RecordBatchIterator::new(vec![Ok(b1)], schema), None)
            .await
            .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let segs = ds.load_indices_by_name("vec_idx").await.unwrap();
        assert_eq!(segs.len(), 2);

        let u0 = segs[0].uuid;
        let u1 = segs[1].uuid;
        let aux0 = ds
            .indices_dir()
            .join(u0.to_string())
            .join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = ds
            .indices_dir()
            .join(u1.to_string())
            .join(INDEX_AUXILIARY_FILE_NAME);
        let idx0 = ds.indices_dir().join(u0.to_string()).join(INDEX_FILE_NAME);
        let idx1 = ds.indices_dir().join(u1.to_string()).join(INDEX_FILE_NAME);
        let store = ds.table_state.storage.clone();

        // Case 1: Both shards have matching aux + index.idx -> preserved on unified aux & root index.idx
        let out_ok = Path::from(format!("_dist_merge_ok_{label}"));
        merge_partial_vector_auxiliary_files(
            store.as_ref(),
            &[aux0.clone(), aux1.clone()],
            &out_ok,
            Arc::new(NoopIndexBuildProgress),
        )
        .await
        .unwrap();
        write_root_vector_index_from_auxiliary(
            store.as_ref(),
            &out_ok,
            Some(IndexType::Vector),
            &[idx0.clone(), idx1.clone()],
            Arc::new(NoopIndexBuildProgress),
        )
        .await
        .unwrap();

        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let read_at = |p: Path| {
            let sched = scheduler.clone();
            async move {
                let fh = sched
                    .open_file(&p, &CachedFileSize::unknown())
                    .await
                    .unwrap();
                let r = FileReader::try_open(
                    fh,
                    None,
                    Arc::default(),
                    &LanceCache::no_cache(),
                    FileReaderOptions::default(),
                )
                .await
                .unwrap();
                VectorNormStats::try_parse_metadata(&r.schema().metadata)
            }
        };
        let unified_aux_stats = read_at(out_ok.clone().join(INDEX_AUXILIARY_FILE_NAME))
            .await
            .unwrap_or_else(|| panic!("{label}: unified aux missing norm stats"));
        let unified_root_stats = read_at(out_ok.clone().join(INDEX_FILE_NAME))
            .await
            .unwrap_or_else(|| panic!("{label}: root index.idx missing norm stats"));
        assert!(unified_aux_stats.is_unit_norm(), "{label}");
        assert_eq!(unified_aux_stats.count, Some(256), "{label}");
        assert!(unified_root_stats.approx_eq(&unified_aux_stats), "{label}");

        // Case 2: Strip norm stats from shard 1's index.idx while leaving shard 1's auxiliary.idx tagged
        // -> BOTH distributed merger AND root synthesis must fail closed (None)!
        strip_norm_stats_key_from_index_file(&ds, &u1, INDEX_FILE_NAME).await;
        let out_fail = Path::from(format!("_dist_merge_fail_{label}"));
        merge_partial_vector_auxiliary_files(
            store.as_ref(),
            &[aux0.clone(), aux1.clone()],
            &out_fail,
            Arc::new(NoopIndexBuildProgress),
        )
        .await
        .unwrap();
        assert!(
            read_at(out_fail.clone().join(INDEX_AUXILIARY_FILE_NAME))
                .await
                .is_none(),
            "{label}: merger must fail closed when sibling index.idx lacks matching stats"
        );
        // Also test root synthesis fail-closed directly against the still-tagged `out_ok` auxiliary.idx
        // when one source `index.idx` (`idx1`) no longer has matching stats!
        let out_root_fail = Path::from(format!("_dist_root_fail_{label}"));
        let aux_bytes = store
            .open(&out_ok.clone().join(INDEX_AUXILIARY_FILE_NAME))
            .await
            .unwrap()
            .get_all()
            .await
            .unwrap();
        store
            .put(
                &out_root_fail.clone().join(INDEX_AUXILIARY_FILE_NAME),
                &aux_bytes,
            )
            .await
            .unwrap();
        write_root_vector_index_from_auxiliary(
            store.as_ref(),
            &out_root_fail,
            Some(IndexType::Vector),
            &[idx0, idx1],
            Arc::new(NoopIndexBuildProgress),
        )
        .await
        .unwrap();
        assert!(
            read_at(out_root_fail.clone().join(INDEX_FILE_NAME))
                .await
                .is_none(),
            "{label}: root synthesis must fail closed when a source index.idx lacks matching stats"
        );
    }
}

/// Mandatory Gate 1 R3 -> Gate 2 verification fixture:
/// Selective-filter mixed-segment query (`certified unit-norm base` + `uncertified non-unit delta`)
/// that genuinely exercises late search across the shared barrier (`knn.rs:3184`) when early
/// probes find fewer than `k` eligible rows.
#[tokio::test]
async fn test_mixed_segment_selective_filter_exercises_late_search_shared_barrier() {
    let dim = 8;
    let num_parts = 64usize;
    let k = 10usize;

    // Construct 64 spread unit centroids in R^8 so query q = (1, 0, ..., 0) has strictly
    // ordered centroid distances across all 64 partitions.
    let mut cent_vals = Vec::with_capacity(num_parts * dim);
    let mut unit_centroids = Vec::with_capacity(num_parts);
    for p in 0..num_parts {
        // Angle theta goes smoothly from 0.0 (p=0, closest to q) to ~3.0 rad (p=63, farthest)
        let theta = (p as f64) * (3.0 / (num_parts - 1) as f64);
        let mut c = vec![0.0_f32; dim];
        c[0] = theta.cos() as f32;
        let sin_t = theta.sin() as f32;
        let axis = 1 + (p % (dim - 1));
        c[axis] = sin_t;
        let norm = c
            .iter()
            .map(|x| (*x as f64) * (*x as f64))
            .sum::<f64>()
            .sqrt() as f32;
        for x in &mut c {
            *x /= norm;
        }
        cent_vals.extend_from_slice(&c);
        unit_centroids.push(c);
    }
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(cent_vals), dim as i32).unwrap(),
    );

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("selected", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            true,
        ),
    ]));

    // Segment 1 (Certified Unit-Norm Base): 4 rows per partition (256 rows).
    // Mark ONLY rows in LATE partitions (p in 40..56 -> 16 rows) as `selected = 1`!
    // At k=10, Cosine's initial Auto budget on 64 spread partitions is < 40,
    // so Segment 1's early search finds ZERO eligible rows!
    let mut base_ids = Vec::new();
    let mut base_sel = Vec::new();
    let mut base_vecs = Vec::new();
    for (p, centroid) in unit_centroids.iter().enumerate().take(num_parts) {
        for r in 0..4 {
            let id = (p * 4 + r) as i32;
            base_ids.push(id);
            base_sel.push(if (40..56).contains(&p) && r == 0 {
                1
            } else {
                0
            });
            base_vecs.extend_from_slice(centroid);
        }
    }
    let base_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(base_ids)),
            Arc::new(Int32Array::from(base_sel)),
            Arc::new(
                FixedSizeListArray::try_new_from_values(Float32Array::from(base_vecs), dim as i32)
                    .unwrap(),
            ),
        ],
    )
    .unwrap();

    let session = Arc::new(Session::default());
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(base_batch)], schema.clone()),
        "memory://",
        Some(WriteParams {
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let ivf_params = IvfBuildParams::try_with_centroids(num_parts, centroids.clone()).unwrap();
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &VectorIndexParams::with_ivf_flat_params(DistanceType::Dot, ivf_params),
        true,
    )
    .await
    .unwrap();

    // Segment 2 (Uncertified Non-Unit Delta): 256 rows with norm = 3.0.
    // Mark ONLY 4 rows (in partitions 0..4, where cos(theta) > 0 so dot = 3*cos > 2.9,
    // making them the true top-4 Dot matches) as `selected = 1`.
    // Combined across both segments there are 16 + 4 = 20 eligible rows (> k = 10, so
    // `global_allowed > k` and late search CANNOT take the `<= k` unseen-row shortcut).
    // On Segment 2 (uncertified Dot, min_initial_nprobes = 144 >= 64), early search
    // finds ONLY those 4 eligible rows (< k = 10); on Segment 1 (certified unit-norm
    // Dot, initial budget < 40), early search finds 0 eligible rows.
    // Thus at the shared barrier (`knn.rs:3184`): found_so_far = 0 + 4 = 4 < 10,
    // forcing Segment 1 into genuine late search to probe partitions 40..46 and fill
    // the remaining 6 exact top-k rows!
    let mut delta_ids = Vec::new();
    let mut delta_sel = Vec::new();
    let mut delta_vecs = Vec::new();
    for (p, centroid) in unit_centroids.iter().enumerate().take(num_parts) {
        for r in 0..4 {
            let id = 10_000 + (p * 4 + r) as i32;
            delta_ids.push(id);
            delta_sel.push(if (0..4).contains(&p) && r == 0 { 1 } else { 0 });
            for &x in centroid {
                delta_vecs.push(x * 3.0);
            }
        }
    }
    let delta_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(delta_ids)),
            Arc::new(Int32Array::from(delta_sel)),
            Arc::new(
                FixedSizeListArray::try_new_from_values(Float32Array::from(delta_vecs), dim as i32)
                    .unwrap(),
            ),
        ],
    )
    .unwrap();

    ds.append(
        RecordBatchIterator::new(vec![Ok(delta_batch)], schema),
        Some(WriteParams {
            mode: WriteMode::Append,
            session: Some(session),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // Build delta as a separate segment (do NOT merge with base)
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let segs = ds.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(
        segs.len(),
        2,
        "must have 2 distinct segments (unit base + non-unit delta)"
    );
    let idx0 = ds
        .open_vector_index("vector", &segs[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let idx1 = ds
        .open_vector_index("vector", &segs[1].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        idx0.is_certified_unit_norm_dot(),
        "Segment 0 must be certified unit-norm Dot"
    );
    assert!(
        !idx1.is_certified_unit_norm_dot(),
        "Segment 1 must be uncertified non-unit Dot"
    );

    // Verify Segment 0's initial Auto budget is strictly below partition 40!
    let q_vec = Float32Array::from({
        let mut q = vec![0.0_f32; dim];
        q[0] = 1.0;
        q
    });
    let mut probe_q = Query {
        column: "vector".to_string(),
        key: Arc::new(q_vec.clone()),
        k,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: 1,
        maximum_nprobes: None,
        search_effort: 0.5,
        ef: None,
        refine_factor: None,
        metric_type: Some(DistanceType::Dot),
        use_index: true,
        query_parallelism: 0,
        dist_q_c: 0.0,
        approx_mode: Default::default(),
        segment_ef: Default::default(),
        rq_graph_scoring: Default::default(),
    };
    let (_, q_c_dists0) = idx0.find_partitions(&probe_q).unwrap();
    apply_auto_probe_policy(
        &mut probe_q,
        idx0.as_ref(),
        &NoFilter,
        &NoFilter,
        q_c_dists0.values(),
    )
    .await
    .unwrap();
    assert!(
        probe_q.minimum_nprobes < 40,
        "Segment 0 initial budget ({}) must be < 40 so early search finds 0 eligible rows and triggers late search!",
        probe_q.minimum_nprobes
    );

    // Execute the real DataFusion filtered ANN plan with Auto nprobes (no explicit nprobes)
    let mut scanner = ds.scan();
    scanner
        .project(&["id"])
        .unwrap()
        .filter("selected = 1")
        .unwrap()
        .prefilter(true)
        .nearest("vector", &q_vec, k)
        .unwrap()
        .distance_metric(DistanceType::Dot);
    let plan = scanner.create_plan().await.unwrap();
    let batches = collect(
        plan.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .unwrap();
    let returned_ids: Vec<i32> = batches
        .iter()
        .flat_map(|b| {
            b["id"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(
        returned_ids.len(),
        k,
        "must return full top-k across mixed segments"
    );

    // Verify exact Dot top-k ground truth over all 20 eligible rows:
    // Segment 1 eligible rows (p in 0..4): dot = 3.0 * cos(theta_p) > 2.9 (top 4!)
    // Segment 0 eligible rows (p in 40..56): dot = cos(theta_p) strictly decreasing with p
    // -> next 6 closest are Segment 0's p = 40..46!
    let mut expected_top_k: HashSet<i32> = (0..4).map(|p| 10_000 + (p * 4)).collect();
    expected_top_k.extend((40..46).map(|p| p * 4));
    let actual_set: HashSet<i32> = returned_ids.iter().copied().collect();
    assert_eq!(
        actual_set, expected_top_k,
        "late search across shared barrier must recover exact top-10 Dot matches from late partitions"
    );

    // Also inspect plan metrics to prove Segment 0 genuinely probed > initial budget (late search ran!)
    fn sum_partitions_searched(plan: &Arc<dyn ExecutionPlan>) -> usize {
        let mut total = 0;
        if let Some(metrics) = plan.metrics() {
            for m in metrics.iter() {
                if m.value().name() == "partitions_searched" {
                    total += m.value().as_usize();
                }
            }
        }
        for child in plan.children() {
            total += sum_partitions_searched(child);
        }
        total
    }
    let total_probed = sum_partitions_searched(&plan);
    // Segment 1 probes 64 in early search; Segment 0 probes `probe_q.minimum_nprobes` (< 40) in
    // early search and MUST probe late partitions (>= 46 total on Seg 0) to find 6+ eligible rows
    // in partitions 40..46 -> total_probed must strictly exceed `64 + probe_q.minimum_nprobes`!
    assert!(
        total_probed > 64 + probe_q.minimum_nprobes,
        "expected late search to probe beyond early budget (64 + {}), got total_probed={total_probed}",
        probe_q.minimum_nprobes
    );
}

async fn replace_norm_stats_json_in_place(
    dataset: &Dataset,
    index_uuid: &Uuid,
    file_name: &str,
    new_json: &str,
) {
    let path = dataset
        .indices_dir()
        .join(index_uuid.to_string())
        .join(file_name);
    let store = dataset.table_state.storage.clone();
    let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
    let fh = sched
        .open_file(&path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let reader = FileReader::try_open(
        fh,
        None,
        Arc::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let old_json = reader
        .metadata()
        .file_schema
        .metadata
        .get(IVF_VECTOR_NORM_STATS_KEY)
        .expect("expected existing norm stats metadata")
        .clone();
    assert!(
        new_json.len() <= old_json.len(),
        "new_json ({}) must fit within old_json ({})",
        new_json.len(),
        old_json.len()
    );
    let padded = format!("{new_json}{}", " ".repeat(old_json.len() - new_json.len()));
    let mut bytes = store
        .open(&path)
        .await
        .unwrap()
        .get_all()
        .await
        .unwrap()
        .to_vec();
    let needle = old_json.as_bytes();
    let repl = padded.as_bytes();
    let mut replaced = 0usize;
    let mut i = 0usize;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            bytes[i..i + needle.len()].copy_from_slice(repl);
            replaced += 1;
            i += needle.len();
        } else {
            i += 1;
        }
    }
    assert!(
        replaced > 0,
        "failed to locate old norm stats json in {path}"
    );
    store.put(&path, &bytes).await.unwrap();
}

#[tokio::test]
async fn test_open_rejects_mismatched_physical_count_and_bounds_only_with_sim() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dim = 16;
    let num_rows = 256;
    let (batch, schema) = make_vectors_batch(num_rows, dim, 101, (1.0, 1.0), 0);
    let mut ds = Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None)
        .await
        .unwrap();
    let params = VectorIndexParams::ivf_flat(4, DistanceType::Dot);
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vector_idx".to_string()),
        &params,
        true,
    )
    .await
    .unwrap();
    let indices = ds.load_indices_by_name("vector_idx").await.unwrap();
    let uuid = indices[0].uuid;

    // Baseline: genuine IVF_FLAT segment (0-row root IVF) opens certified with exact count == 256.
    let vidx = ds
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(vidx.is_certified_unit_norm_dot());
    assert_eq!(
        vidx.vector_norm_stats().and_then(|s| s.count),
        Some(num_rows as u64)
    );

    // 1. Mismatched physical row count (`count = 255` vs `storage.num_rows() = 256`) must fail closed.
    let bad_count = r#"{"version":1,"min_norm":1.0,"max_norm":1.0,"count":255,"mean_norm":1.0,"m2_norm":0.0,"cv_norm":0.0,"mean_centroid_sim":0.9}"#;
    replace_norm_stats_json_in_place(&ds, &uuid, INDEX_FILE_NAME, bad_count).await;
    let reopened = Dataset::open(uri).await.unwrap();
    let vidx_bad_count = reopened
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        vidx_bad_count.vector_norm_stats().is_none(),
        "exact metadata with mismatched count must be rejected on open"
    );
    assert!(!vidx_bad_count.is_certified_unit_norm_dot());

    // 2. Bounds-only metadata carrying `mean_centroid_sim` must be rejected on open.
    let bounds_with_sim = r#"{"version":1,"min_norm":1.0,"max_norm":1.0,"mean_centroid_sim":0.9}"#;
    replace_norm_stats_json_in_place(&reopened, &uuid, INDEX_FILE_NAME, bounds_with_sim).await;
    let reopened2 = Dataset::open(uri).await.unwrap();
    let vidx_bounds_sim = reopened2
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        vidx_bounds_sim.vector_norm_stats().is_none(),
        "bounds-only metadata carrying mean_centroid_sim must be rejected on open"
    );
    assert!(!vidx_bounds_sim.is_certified_unit_norm_dot());
}
