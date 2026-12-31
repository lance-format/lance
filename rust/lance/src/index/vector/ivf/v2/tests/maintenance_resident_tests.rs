// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Unit & instrumented tests for non-admitting maintenance cache isolation,
//! zero resident-column pinning, single-flight external v0 FRI scopes,
//! deadlock-free direct maintenance opens, bounded-window `IVF_RQ` merge I/O,
//! and oversized `IVF_RQ` streaming merge parity (LD-60).

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use arrow_array::{
    ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator,
    UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use lance_arrow::FixedSizeListArrayExt;
use lance_core::ROW_ADDR;
use lance_core::cache::{CacheKey, CacheSnapshotMode, LanceCache, QuickCacheBackend};
use lance_core::utils::address::RowAddress;
use lance_core::utils::request_planner::{RequestPlanner, RequestPlannerConfig};
use lance_core::utils::tempfile::TempStrDir;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::progress::noop_progress;
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::bq::{RQBuildParams, RQRotationType};
use lance_index::vector::flat::index::FlatIndex;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_index::vector::storage::{ResidentColumns, ResidentColumnsSetting};
use lance_index::{INDEX_AUXILIARY_FILE_NAME, IndexType};
use lance_io::storage::{
    BackendWrapper, CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult,
    MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path as StoragePath,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as StoreResult,
    StorageBackend, StorageParams,
};
use lance_linalg::distance::MetricType;
use lance_table::format::pb;
use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use prost::Message;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use roaring::RoaringBitmap;
use rstest::rstest;
use tokio::io::AsyncWriteExt;

use super::super::IVFIndex;
use super::super::aux_file_key;
use super::native_resident_tests::open_with_session;
use super::*;
use crate::dataset::ReadParams;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::transaction::{Operation, Transaction};
use crate::dataset::{CommitBuilder, Dataset, WriteMode, WriteParams};
use crate::index::append::vector_retention_tests::{ReadLog, ReadLogWrapper};
use crate::index::frag_reuse::{OpenPurpose, with_v0_fri_constructions};
use crate::index::frag_reuse_reader::tests::persist_fixture;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::optimize::{commit_optimize_indices, plan_optimize_indices};
use crate::index::vector::VectorIndexParams;
use crate::index::vector::builder::COLOCATE_PARTITION_PAGES_OVERRIDE;
use crate::index::vector::builder::pipeline::{
    RQ_MERGE_WINDOW_BUDGET_OVERRIDE, with_rq_merge_exec_stats,
};
use crate::index::{DatasetIndexExt, MergeIndexSegmentsOptions};
use crate::session::Session;
use crate::utils::test::copy_dir_all;

const EXTERNAL_V0_FRI_FILE: &str = "details.binpb";

#[derive(Debug, Clone)]
struct SentinelKey(String);

impl CacheKey for SentinelKey {
    type ValueType = Vec<u8>;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        std::borrow::Cow::Borrowed(&self.0)
    }

    fn type_name() -> &'static str {
        "Ld60SentinelKey"
    }
}

fn make_rq_batch(start_id: i32, num_rows: usize, dim: usize, seed: u64) -> RecordBatch {
    let mut rng = StdRng::seed_from_u64(seed);
    let ids = Int32Array::from_iter_values(start_id..start_id + num_rows as i32);
    let values = Float32Array::from_iter_values((0..num_rows * dim).map(|_| rng.random::<f32>()));
    let vectors = FixedSizeListArray::try_new_from_values(values, dim as i32).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("vector", vectors.data_type().clone(), false),
    ]));
    RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(vectors)]).unwrap()
}

async fn write_multi_segment_rq_dataset(
    uri: &str,
    num_segments: usize,
    rows_per_segment: usize,
    dim: usize,
    num_partitions: usize,
    num_bits: u8,
    stable_row_ids: bool,
) -> Dataset {
    let first = make_rq_batch(0, rows_per_segment, dim, 100);
    let schema = first.schema();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(first)], schema.clone()),
        uri,
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut rq = RQBuildParams::new(num_bits);
    rq.rotation_type = RQRotationType::Fast;
    let params = VectorIndexParams::with_ivf_rq_params(
        MetricType::L2,
        IvfBuildParams::new(num_partitions),
        rq,
    );
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".into()),
        &params,
        true,
    )
    .await
    .unwrap();

    for seg in 1..num_segments {
        let batch = make_rq_batch(
            (seg * rows_per_segment) as i32,
            rows_per_segment,
            dim,
            100 + seg as u64,
        );
        ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    ds
}

/// Spill an inline v0 FRI entry into a real external `details.binpb` file and
/// persist the updated manifest so every cold v0 FRI open performs a real
/// object-store GET on `details.binpb`.
async fn spill_v0_fri_to_external_file(dataset: &mut Dataset) {
    let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
    let fri = indices
        .iter_mut()
        .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
        .expect("compaction must publish v0 FRI");
    assert_eq!(fri.index_version, 0, "expected legacy v0 FRI");
    let mut details: pb::FragmentReuseIndexDetails =
        fri.index_details.as_ref().unwrap().to_msg().unwrap();
    let Some(pb::fragment_reuse_index_details::Content::Inline(content)) = details.content.take()
    else {
        panic!("expected inline v0 FRI before spilling to external file");
    };
    assert!(content.transitions.is_empty());
    let bytes = content.encode_to_vec();
    fri.uuid = uuid::Uuid::new_v4();
    let path = dataset
        .indices_dir()
        .join(fri.uuid.to_string())
        .join(EXTERNAL_V0_FRI_FILE);
    let mut writer = dataset.table_state.storage.create(&path).await.unwrap();
    writer.write_all(&bytes).await.unwrap();
    writer.shutdown().await.unwrap();
    details.content = Some(pb::fragment_reuse_index_details::Content::External(
        pb::ExternalFile {
            path: EXTERNAL_V0_FRI_FILE.into(),
            offset: 0,
            size: bytes.len() as u64,
        },
    ));
    fri.index_details = Some(Arc::new(prost_types::Any::from_msg(&details).unwrap()));
    persist_fixture(dataset, indices).await;

    // Verify persisted manifest genuinely holds an External v0 FRI entry.
    let verified = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
        .expect("persisted external v0 FRI missing")
        .clone();
    assert_eq!(verified.index_version, 0);
    let parsed: pb::FragmentReuseIndexDetails =
        verified.index_details.as_ref().unwrap().to_msg().unwrap();
    assert!(
        matches!(
            parsed.content,
            Some(pb::fragment_reuse_index_details::Content::External(ref f))
                if f.path == EXTERNAL_V0_FRI_FILE
        ),
        "expected external v0 FRI file {EXTERNAL_V0_FRI_FILE}, got {:?}",
        parsed.content
    );
}

async fn open_logged_dataset(uri: &str, log: Arc<ReadLog>, session: Session) -> Dataset {
    let store_params = StorageParams {
        backend_wrappers: vec![Arc::new(ReadLogWrapper(log))],
        ..Default::default()
    };
    DatasetBuilder::from_uri(uri)
        .with_read_params(ReadParams {
            session: Some(Arc::new(session)),
            store_params: Some(store_params),
            ..Default::default()
        })
        .load()
        .await
        .unwrap()
}

async fn collect_indexed_row_ids(dataset: &Dataset, index_name: &str) -> HashSet<u64> {
    let logical = dataset
        .open_logical_vector_index("vector", index_name)
        .await
        .unwrap();
    let mut ids = HashSet::new();
    for (_meta, seg) in logical.as_ivf().unwrap().segments() {
        for p in 0..seg.ivf_model().num_partitions() {
            let mut stream = seg
                .partition_reader(p, false, &NoOpMetricsCollector)
                .await
                .unwrap();
            while let Some(batch) = stream.try_next().await.unwrap() {
                let col = batch
                    .column_by_name(lance_core::ROW_ID)
                    .unwrap()
                    .as_primitive::<arrow::datatypes::UInt64Type>();
                ids.extend(col.values().iter().copied());
            }
        }
    }
    ids
}

async fn seed_sentinels(
    cache: &LanceCache,
    prefix: &str,
    count: usize,
    payload_bytes: usize,
) -> Vec<SentinelKey> {
    let mut keys = Vec::with_capacity(count);
    for i in 0..count {
        let key = SentinelKey(format!("{prefix}-{i}"));
        cache
            .insert_with_key(&key, Arc::new(vec![0xABu8; payload_bytes]))
            .await;
        keys.push(key);
    }
    keys
}

async fn assert_foreground_caches_untouched(
    ds: &Dataset,
    idx_sentinels: &[SentinelKey],
    meta_sentinels: &[SentinelKey],
    idx_size_before: usize,
    meta_size_before: usize,
    context: &str,
) {
    for key in idx_sentinels {
        if ds.index_cache.get_resident_with_key(key).await.is_none() {
            let diag = ds
                .index_cache
                .diagnostics_by_type(CacheSnapshotMode::Refreshed)
                .await;
            panic!(
                "{context}: foreground index_cache sentinel {} was evicted (size={}, size_bytes={}, diag={diag:?})",
                key.0,
                ds.index_cache.size().await,
                ds.index_cache.size_bytes().await,
            );
        }
    }
    for key in meta_sentinels {
        if ds
            .table_state
            .metadata_cache
            .as_ref()
            .get_resident_with_key(key)
            .await
            .is_none()
        {
            let meta: &LanceCache = ds.table_state.metadata_cache.as_ref();
            let diag = meta.diagnostics_by_type(CacheSnapshotMode::Refreshed).await;
            panic!(
                "{context}: foreground metadata_cache sentinel {} was evicted (size={}, size_bytes={}, diag={diag:?})",
                key.0,
                meta.size().await,
                meta.size_bytes().await,
            );
        }
    }
    let idx_size_after = ds.index_cache.size().await;
    if idx_size_after != idx_size_before {
        let diag = ds
            .index_cache
            .diagnostics_by_type(CacheSnapshotMode::Refreshed)
            .await;
        panic!(
            "{context}: must not admit to foreground index_cache ({idx_size_before} -> {idx_size_after}, diag={diag:?})"
        );
    }
    let meta: &LanceCache = ds.table_state.metadata_cache.as_ref();
    let meta_size_after = meta.size().await;
    if meta_size_after != meta_size_before {
        let diag = meta.diagnostics_by_type(CacheSnapshotMode::Refreshed).await;
        panic!(
            "{context}: must not admit to foreground metadata_cache ({meta_size_before} -> {meta_size_after}, diag={diag:?})"
        );
    }
}

async fn assert_post_commit_foreground_caches_isolated(
    ds: &Dataset,
    idx_sentinels: &[SentinelKey],
    meta_sentinels: &[SentinelKey],
    idx_size_before: usize,
    meta_size_before: usize,
    context: &str,
) {
    for key in idx_sentinels {
        if ds.index_cache.get_resident_with_key(key).await.is_none() {
            let diag = ds
                .index_cache
                .diagnostics_by_type(CacheSnapshotMode::Refreshed)
                .await;
            panic!(
                "{context}: foreground index_cache sentinel {} was evicted (size={}, size_bytes={}, diag={diag:?})",
                key.0,
                ds.index_cache.size().await,
                ds.index_cache.size_bytes().await,
            );
        }
    }
    for key in meta_sentinels {
        if ds
            .table_state
            .metadata_cache
            .as_ref()
            .get_resident_with_key(key)
            .await
            .is_none()
        {
            let meta: &LanceCache = ds.table_state.metadata_cache.as_ref();
            let diag = meta.diagnostics_by_type(CacheSnapshotMode::Refreshed).await;
            panic!(
                "{context}: foreground metadata_cache sentinel {} was evicted (size={}, size_bytes={}, diag={diag:?})",
                key.0,
                meta.size().await,
                meta.size_bytes().await,
            );
        }
    }
    // `Dataset::apply_commit` may cache only the newly committed version's
    // `ManifestKey` and `IndexMetadataKey` (never vector/resident state).
    let idx_size_after = ds.index_cache.size().await;
    if idx_size_after > idx_size_before + 4 {
        let diag = ds
            .index_cache
            .diagnostics_by_type(CacheSnapshotMode::Refreshed)
            .await;
        panic!(
            "{context}: unexpected index_cache growth after commit ({idx_size_before} -> {idx_size_after}, diag={diag:?})"
        );
    }
    let meta: &LanceCache = ds.table_state.metadata_cache.as_ref();
    let meta_size_after = meta.size().await;
    if meta_size_after > meta_size_before + 4 {
        let diag = meta.diagnostics_by_type(CacheSnapshotMode::Refreshed).await;
        panic!(
            "{context}: unexpected metadata_cache growth after commit ({meta_size_before} -> {meta_size_after}, diag={diag:?})"
        );
    }
    for seg in ds.load_indices_by_name("vec_idx").await.unwrap() {
        let aux_key = aux_file_key(&ds.table_state.storage, &ds.indices_dir(), &seg.uuid);
        assert!(
            ResidentColumns::shared(&aux_key).loaded_store().is_none(),
            "{context}: commit must not load ResidentColumns for segment {}",
            seg.uuid
        );
    }
}

async fn open_saturated_dataset(
    uri: &str,
) -> (
    Dataset,
    Arc<ReadLog>,
    Vec<SentinelKey>,
    Vec<SentinelKey>,
    usize,
    usize,
) {
    let idx_cap = 256 * 1024;
    // Leave enough headroom in `metadata_cache` for both the initial open's
    // `Manifest` + `Transaction` (~72 KiB) and `apply_commit`'s newly committed
    // `Manifest` + `Transaction` + `CatchUpTransaction` (~74 KiB) without
    // evicting any seeded sentinel.
    let meta_cap = 512 * 1024;
    let log = Arc::new(ReadLog::default());
    let session = Session::new(idx_cap, meta_cap, Arc::default())
        .with_index_resident_columns(ResidentColumnsSetting::On);
    let ds = open_logged_dataset(uri, log.clone(), session).await;
    let idx_sentinels = seed_sentinels(&ds.index_cache, "idx", 24, 8 * 1024).await;
    let meta_sentinels =
        seed_sentinels(ds.table_state.metadata_cache.as_ref(), "meta", 32, 8 * 1024).await;
    let idx_size_before = ds.index_cache.size().await;
    let meta_size_before = ds.table_state.metadata_cache.as_ref().size().await;
    (
        ds,
        log,
        idx_sentinels,
        meta_sentinels,
        idx_size_before,
        meta_size_before,
    )
}

#[tokio::test]
async fn zero_resident_pinning_and_foreground_eviction_release() {
    let dir = TempStrDir::default();
    let setup = write_multi_segment_rq_dataset(dir.as_str(), 2, 128, 32, 8, 4, false).await;
    let segs = setup.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(segs.len(), 2);
    let expected_ids = collect_indexed_row_ids(&setup, "vec_idx").await;
    drop(setup);

    // Timeout-bounded cold direct maintenance open (no FRI) must never deadlock
    // on recursive stored_listing initialization.
    {
        let cold_ds = Dataset::open(dir.as_str()).await.unwrap();
        let cold_maint = tokio::time::timeout(
            Duration::from_secs(10),
            cold_ds.open_vector_index_from_metadata_with_purpose(
                "vector",
                &segs[0],
                &NoOpMetricsCollector,
                OpenPurpose::Maintenance,
            ),
        )
        .await
        .expect("cold direct maintenance open timed out (listing deadlock)")
        .unwrap();
        let cold_ivf = cold_maint
            .as_any()
            .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
            .unwrap();
        assert!(!cold_ivf.resident_columns_enabled());
    }

    let backend = Arc::new(QuickCacheBackend::with_capacity(8 * 1024 * 1024));
    let session =
        Session::with_index_cache_backend(backend.clone(), 8 * 1024 * 1024, Arc::default())
            .with_index_resident_columns(ResidentColumnsSetting::On);
    let ds = open_with_session(dir.as_str(), session).await;

    // 1. Warm foreground query handle (`ResidentColumnsSetting::On`).
    let query_handle = ds
        .open_vector_index_from_metadata_with_purpose(
            "vector",
            &segs[0],
            &NoOpMetricsCollector,
            OpenPurpose::Query,
        )
        .await
        .unwrap();
    let q_ivf = query_handle
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
        .unwrap();
    assert!(q_ivf.resident_columns_enabled());
    assert!(q_ivf.storage.resident_columns().loaded_bytes().is_some());

    // 2. Open maintenance handles while foreground resident store is live.
    let maint_seg = tokio::time::timeout(
        Duration::from_secs(10),
        ds.open_vector_index_from_metadata_with_purpose(
            "vector",
            &segs[0],
            &NoOpMetricsCollector,
            OpenPurpose::Maintenance,
        ),
    )
    .await
    .expect("maintenance segment open timed out")
    .unwrap();
    let m_ivf = maint_seg
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
        .unwrap();
    assert!(!m_ivf.resident_columns_enabled());
    assert!(m_ivf.storage.resident_columns().loaded_bytes().is_none());

    let maint_logical = ds
        .open_logical_vector_index_for_maintenance("vector", "vec_idx")
        .await
        .unwrap();

    // 3. Evict foreground cache and drop query handle while BOTH maintenance
    //    handles remain alive: resident store for segs[0] MUST be released.
    let aux_key = aux_file_key(&ds.table_state.storage, &ds.indices_dir(), &segs[0].uuid);
    assert!(ResidentColumns::shared(&aux_key).loaded_store().is_some());

    drop(query_handle);
    ds.session().index_cache.clear().await;
    drop(ds);

    assert!(
        ResidentColumns::shared(&aux_key).loaded_store().is_none(),
        "maintenance handles must not pin ResidentSlot / ResidentColumnStore after foreground eviction"
    );

    // 4. Maintenance handles remain usable and merge produces exact parity.
    drop(maint_seg);
    drop(maint_logical);

    let mut merge_ds = open_with_session(
        dir.as_str(),
        Session::with_index_cache_backend(backend, 8 * 1024 * 1024, Arc::default())
            .with_index_resident_columns(ResidentColumnsSetting::On),
    )
    .await;
    merge_ds
        .optimize_indices(&OptimizeOptions::merge(2))
        .await
        .unwrap();
    let after_segs = merge_ds.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(after_segs.len(), 1);
    assert_eq!(
        collect_indexed_row_ids(&merge_ds, "vec_idx").await,
        expected_ids
    );
}

#[tokio::test]
async fn cold_external_v0_fri_single_construction_and_saturated_cache_isolation_across_all_maintenance_paths()
 {
    let base_dir = TempStrDir::default();
    // Create seg0, compact it with deferred index remap so a pending v0 FRI
    // exists on seg0, then append two post-compaction segments (seg1, seg2)
    // that are unaffected by the v0 FRI remap so split `OptimizeIndexMerge`
    // genuinely absorbs committed `old_segments` while cold external v0 FRI is
    // present in the manifest.
    let mut setup = write_multi_segment_rq_dataset(base_dir.as_str(), 1, 96, 32, 8, 4, false).await;
    // Delete 20% of rows (above materialization threshold) so deferred compaction
    // genuinely rewrites fragment 0 and publishes a v0 FRI.
    setup.delete("id % 5 = 0").await.unwrap();
    let metrics = compact_files(
        &mut setup,
        CompactionOptions {
            target_rows_per_fragment: 80,
            materialize_deletions: true,
            materialize_deletions_threshold: 0.05,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(
        metrics.fragments_removed > 0 && metrics.fragments_added > 0,
        "compaction must rewrite fragments to publish v0 FRI: {metrics:?}"
    );
    for seg in 1..3usize {
        let batch = make_rq_batch((seg * 96) as i32, 96, 32, 100 + seg as u64);
        let schema = batch.schema();
        setup = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            base_dir.as_str(),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        setup
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    spill_v0_fri_to_external_file(&mut setup).await;
    let initial_segs = setup.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(initial_segs.len(), 3);
    let expected_ids = collect_indexed_row_ids(&setup, "vec_idx").await;
    drop(setup);

    // Timeout-bounded cold direct maintenance open with external v0 FRI: must
    // complete without deadlock, construct v0 FRI exactly once, and read
    // `details.binpb` from origin exactly once.
    {
        let dir = TempStrDir::default();
        copy_dir_all(base_dir.as_ref(), dir.as_ref()).unwrap();
        let (ds, log, idx_s, meta_s, idx_sz, meta_sz) = open_saturated_dataset(dir.as_str()).await;
        log.clear();
        let (open_res, v0_open) = with_v0_fri_constructions(tokio::time::timeout(
            Duration::from_secs(10),
            ds.open_vector_index_from_metadata_with_purpose(
                "vector",
                &initial_segs[0],
                &NoOpMetricsCollector,
                OpenPurpose::Maintenance,
            ),
        ))
        .await;
        let idx = open_res
            .expect("cold direct maintenance open with external v0 FRI timed out")
            .unwrap();
        let ivf = idx
            .as_any()
            .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
            .unwrap();
        assert!(!ivf.resident_columns_enabled());
        assert_eq!(v0_open, 1);
        assert_eq!(log.file_gets(EXTERNAL_V0_FRI_FILE).0, 1);
        assert_foreground_caches_untouched(
            &ds,
            &idx_s,
            &meta_s,
            idx_sz,
            meta_sz,
            "after cold direct maintenance open with external v0 FRI",
        )
        .await;
    }

    // Path A: Distributed `plan_optimize_indices` -> `OptimizeIndexTask::execute_with_progress`
    //         -> `OptimizeIndexMerge::execute_with_progress` -> `commit_optimize_indices`.
    //         Append two 32-row unindexed fragments and bound `max_rows_per_task(Some(32))`
    //         so the split plan creates multiple tasks AND a real `OptimizeIndexMerge` with
    //         non-empty `old_segments` that executes `merge_vector_segments`.
    {
        let dir = TempStrDir::default();
        copy_dir_all(base_dir.as_ref(), dir.as_ref()).unwrap();
        let mut expected_ids_with_append = expected_ids.clone();
        for (start_id, seed) in [(10_000, 777u64), (10_100, 778u64)] {
            let extra = make_rq_batch(start_id, 32, 32, seed);
            let extra_schema = extra.schema();
            let appended_ds = Dataset::write(
                RecordBatchIterator::new(vec![Ok(extra)], extra_schema),
                dir.as_str(),
                Some(WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let new_frag_id = appended_ds.get_fragments().last().unwrap().id() as u32;
            for offset in 0..32u32 {
                expected_ids_with_append
                    .insert(u64::from(RowAddress::new_from_parts(new_frag_id, offset)));
            }
        }

        let (mut ds, log, idx_s, meta_s, idx_sz, meta_sz) =
            open_saturated_dataset(dir.as_str()).await;
        let split_opts = OptimizeOptions::merge(2).max_rows_per_task(Some(32));

        log.clear();
        let (plan_res, v0_plan) =
            with_v0_fri_constructions(plan_optimize_indices(&ds, &split_opts)).await;
        let plan = plan_res.unwrap();
        assert_eq!(
            v0_plan, 1,
            "plan_optimize_indices must construct cold external v0 FRI exactly once for K=3 segments"
        );
        assert_eq!(
            log.file_gets(EXTERNAL_V0_FRI_FILE).0,
            1,
            "plan_optimize_indices must GET external {EXTERNAL_V0_FRI_FILE} exactly once"
        );
        assert!(
            plan.tasks.len() >= 2,
            "expected >= 2 split OptimizeIndexTasks, got {}",
            plan.tasks.len()
        );
        assert!(
            plan.merges.iter().any(|m| !m.old_segments.is_empty()),
            "expected split OptimizeIndexMerge to absorb old_segments (non-vacuous merge worker)"
        );
        assert_foreground_caches_untouched(
            &ds,
            &idx_s,
            &meta_s,
            idx_sz,
            meta_sz,
            "after plan_optimize_indices",
        )
        .await;

        let mut built = Vec::new();
        for task in &plan.tasks {
            log.clear();
            let (res, v0_task) =
                with_v0_fri_constructions(task.execute_with_progress(&ds, noop_progress())).await;
            assert_eq!(
                v0_task, 1,
                "OptimizeIndexTask must construct cold external v0 FRI exactly once"
            );
            assert_eq!(
                log.file_gets(EXTERNAL_V0_FRI_FILE).0,
                1,
                "OptimizeIndexTask must GET external {EXTERNAL_V0_FRI_FILE} exactly once"
            );
            built.extend(res.unwrap());
            assert_foreground_caches_untouched(
                &ds,
                &idx_s,
                &meta_s,
                idx_sz,
                meta_sz,
                "after OptimizeIndexTask::execute_with_progress",
            )
            .await;
        }
        let mut merged = Vec::new();
        for merge in &plan.merges {
            assert!(
                !merge.old_segments.is_empty(),
                "split merge must absorb committed old_segments rather than pass-through"
            );
            log.clear();
            let (res, v0_merge) = with_v0_fri_constructions(merge.execute_with_progress(
                &ds,
                &built,
                noop_progress(),
            ))
            .await;
            assert_eq!(
                v0_merge,
                1,
                "OptimizeIndexMerge absorbing {} old_segments must construct cold external v0 FRI exactly once",
                merge.old_segments.len()
            );
            assert_eq!(
                log.file_gets(EXTERNAL_V0_FRI_FILE).0,
                1,
                "OptimizeIndexMerge must GET external {EXTERNAL_V0_FRI_FILE} exactly once"
            );
            merged.extend(res.unwrap());
            assert_foreground_caches_untouched(
                &ds,
                &idx_s,
                &meta_s,
                idx_sz,
                meta_sz,
                "after OptimizeIndexMerge::execute_with_progress",
            )
            .await;
        }

        // `commit_optimize_indices`: `lance` constructs v0 FRI once while
        // authorized `lance-table-runtime::apply_commit` performs <= 2 cold reads.
        log.clear();
        let (commit_res, v0_commit) =
            with_v0_fri_constructions(commit_optimize_indices(&mut ds, merged, &split_opts)).await;
        commit_res.unwrap();
        assert_eq!(
            v0_commit, 1,
            "commit_optimize_indices must construct cold external v0 FRI once in lance"
        );
        let commit_ext_gets = log.file_gets(EXTERNAL_V0_FRI_FILE).0;
        assert!(
            (1..=3).contains(&commit_ext_gets),
            "commit_optimize_indices external {EXTERNAL_V0_FRI_FILE} GETs={commit_ext_gets} (expected 1 lance + <=2 runtime apply_commit)"
        );
        assert_post_commit_foreground_caches_isolated(
            &ds,
            &idx_s,
            &meta_s,
            idx_sz,
            meta_sz,
            "after commit_optimize_indices",
        )
        .await;
        assert_eq!(
            collect_indexed_row_ids(&ds, "vec_idx").await,
            expected_ids_with_append
        );
    }

    // Path B: Local `optimize_indices(&OptimizeOptions::merge(2))` — single
    //         operation scope covers plan + execute + deferred catch-up + commit.
    {
        let dir = TempStrDir::default();
        copy_dir_all(base_dir.as_ref(), dir.as_ref()).unwrap();
        let (mut ds, log, idx_s, meta_s, idx_sz, meta_sz) =
            open_saturated_dataset(dir.as_str()).await;

        log.clear();
        let (res, v0_local) =
            with_v0_fri_constructions(ds.optimize_indices(&OptimizeOptions::merge(2))).await;
        res.unwrap();
        assert_eq!(
            v0_local, 1,
            "local optimize_indices must construct cold external v0 FRI exactly once across plan+execute+catchup+commit"
        );
        let local_ext_gets = log.file_gets(EXTERNAL_V0_FRI_FILE).0;
        assert!(
            (1..=3).contains(&local_ext_gets),
            "local optimize_indices external {EXTERNAL_V0_FRI_FILE} GETs={local_ext_gets} (expected 1 maintenance + <=2 authorized runtime apply_commit)"
        );
        assert_post_commit_foreground_caches_isolated(
            &ds,
            &idx_s,
            &meta_s,
            idx_sz,
            meta_sz,
            "after local optimize_indices",
        )
        .await;
        assert_eq!(collect_indexed_row_ids(&ds, "vec_idx").await, expected_ids);
    }

    // Path C: `plan_index_segment_merge` + `execute_index_merge_task` +
    //         `commit_index_merge_results` (which runs `validate_merge_output_files`).
    {
        let dir = TempStrDir::default();
        copy_dir_all(base_dir.as_ref(), dir.as_ref()).unwrap();
        let (mut ds, log, idx_s, meta_s, idx_sz, meta_sz) =
            open_saturated_dataset(dir.as_str()).await;

        log.clear();
        let (plan_res, v0_plan) =
            with_v0_fri_constructions(ds.plan_index_segment_merge("vec_idx", 2, None)).await;
        let merge_plan = plan_res.unwrap();
        assert_eq!(v0_plan, 1, "plan_index_segment_merge cold v0 FRI count");
        assert_eq!(log.file_gets(EXTERNAL_V0_FRI_FILE).0, 1);
        assert!(!merge_plan.tasks.is_empty());
        assert_foreground_caches_untouched(
            &ds,
            &idx_s,
            &meta_s,
            idx_sz,
            meta_sz,
            "after plan_index_segment_merge",
        )
        .await;

        let mut merge_results = Vec::new();
        for task in &merge_plan.tasks {
            log.clear();
            let (res, v0_exec) =
                with_v0_fri_constructions(ds.execute_index_merge_task(&merge_plan, task.task_id))
                    .await;
            assert_eq!(v0_exec, 1, "execute_index_merge_task cold v0 FRI count");
            assert_eq!(log.file_gets(EXTERNAL_V0_FRI_FILE).0, 1);
            merge_results.push(res.unwrap());
            assert_foreground_caches_untouched(
                &ds,
                &idx_s,
                &meta_s,
                idx_sz,
                meta_sz,
                "after execute_index_merge_task",
            )
            .await;
        }

        log.clear();
        let (commit_res, v0_commit) =
            with_v0_fri_constructions(ds.commit_index_merge_results(&merge_plan, merge_results))
                .await;
        commit_res.unwrap();
        assert_eq!(
            v0_commit, 1,
            "commit_index_merge_results must construct cold external v0 FRI once in lance"
        );
        let commit_ext_gets = log.file_gets(EXTERNAL_V0_FRI_FILE).0;
        assert!(
            (1..=3).contains(&commit_ext_gets),
            "commit_index_merge_results external {EXTERNAL_V0_FRI_FILE} GETs={commit_ext_gets} (expected 1 lance + <=2 runtime apply_commit)"
        );
        assert_post_commit_foreground_caches_isolated(
            &ds,
            &idx_s,
            &meta_s,
            idx_sz,
            meta_sz,
            "after commit_index_merge_results (including validate_merge_output_files)",
        )
        .await;
        assert_eq!(collect_indexed_row_ids(&ds, "vec_idx").await, expected_ids);
    }

    // Path D: `merge_existing_index_segments` & `merge_existing_index_segments_with_options`.
    {
        let dir = TempStrDir::default();
        copy_dir_all(base_dir.as_ref(), dir.as_ref()).unwrap();
        let (ds, log, idx_s, meta_s, idx_sz, meta_sz) = open_saturated_dataset(dir.as_str()).await;
        let segs = ds
            .without_foreground_cache_admission(Box::pin(ds.load_indices_by_name("vec_idx")))
            .await
            .unwrap();
        assert_eq!(segs.len(), 3);

        log.clear();
        let (m1_res, v0_m1) =
            with_v0_fri_constructions(ds.merge_existing_index_segments(segs[..2].to_vec())).await;
        m1_res.unwrap();
        assert_eq!(v0_m1, 1, "merge_existing_index_segments cold v0 FRI count");
        assert_eq!(log.file_gets(EXTERNAL_V0_FRI_FILE).0, 1);
        assert_foreground_caches_untouched(
            &ds,
            &idx_s,
            &meta_s,
            idx_sz,
            meta_sz,
            "after merge_existing_index_segments",
        )
        .await;

        log.clear();
        let (m2_res, v0_m2) =
            with_v0_fri_constructions(ds.merge_existing_index_segments_with_options(
                segs,
                &MergeIndexSegmentsOptions::default(),
            ))
            .await;
        m2_res.unwrap();
        assert_eq!(
            v0_m2, 1,
            "merge_existing_index_segments_with_options cold v0 FRI count"
        );
        assert_eq!(log.file_gets(EXTERNAL_V0_FRI_FILE).0, 1);
        assert_foreground_caches_untouched(
            &ds,
            &idx_s,
            &meta_s,
            idx_sz,
            meta_sz,
            "after merge_existing_index_segments_with_options",
        )
        .await;
    }

    // Path E: `refresh_merge` on the SAME cold external v0 FRI fixture + DataOverlay.
    {
        let dir = TempStrDir::default();
        copy_dir_all(base_dir.as_ref(), dir.as_ref()).unwrap();
        let mut ov_setup = Dataset::open(dir.as_str()).await.unwrap();
        let live_frag_id = ov_setup.get_fragments()[0].id() as u32;
        let addr = u64::from(RowAddress::new_from_parts(live_frag_id, 0));
        let updated_vec =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.5f32; 32]), 32)
                .unwrap();
        let mut overlay = ov_setup
            .get_fragment(live_frag_id as usize)
            .unwrap()
            .write_overlay(&ov_setup.schema().project(&["vector"]).unwrap())
            .await
            .unwrap();
        overlay
            .write_batch(
                &RecordBatch::try_from_iter([
                    (
                        ROW_ADDR,
                        Arc::new(UInt64Array::from(vec![addr])) as ArrayRef,
                    ),
                    ("vector", Arc::new(updated_vec) as ArrayRef),
                ])
                .unwrap(),
            )
            .await
            .unwrap();
        let tx = Transaction::new_from_version(
            ov_setup.version_id(),
            Operation::DataOverlay {
                groups: vec![overlay.finish().await.unwrap().unwrap()],
            },
        );
        ov_setup = CommitBuilder::new(Arc::new(ov_setup))
            .execute(tx)
            .await
            .unwrap();
        let segs = ov_setup.load_indices_by_name("vec_idx").await.unwrap();
        let mut coverage = RoaringBitmap::new();
        for seg in &segs {
            if let Some(bm) = &seg.fragment_bitmap {
                coverage |= bm;
            }
        }
        assert!(coverage.contains(live_frag_id));
        drop(ov_setup);

        let (ds, log, idx_s, meta_s, idx_sz, meta_sz) = open_saturated_dataset(dir.as_str()).await;
        log.clear();
        let (refreshed, v0_refresh) =
            with_v0_fri_constructions(crate::index::vector::merge::refresh_merge(
                &ds,
                &segs,
                &coverage,
                &OptimizeOptions::default(),
            ))
            .await;
        assert!(
            refreshed.unwrap().is_some(),
            "expected refresh_merge to rebuild overlaid vector segment"
        );
        assert_eq!(
            v0_refresh, 1,
            "refresh_merge must construct cold external v0 FRI exactly once"
        );
        assert_eq!(log.file_gets(EXTERNAL_V0_FRI_FILE).0, 1);
        assert_foreground_caches_untouched(
            &ds,
            &idx_s,
            &meta_s,
            idx_sz,
            meta_sz,
            "after refresh_merge on cold external v0 FRI",
        )
        .await;
        for seg in &segs {
            let aux_key = aux_file_key(&ds.table_state.storage, &ds.indices_dir(), &seg.uuid);
            assert!(
                ResidentColumns::shared(&aux_key).loaded_store().is_none(),
                "refresh_merge must not load or pin resident stores"
            );
        }
    }
}

#[tokio::test]
async fn windowed_rq_load_partitions_reduces_physical_gets_and_matches_per_partition() {
    let dir = TempStrDir::default();
    let setup = write_multi_segment_rq_dataset(dir.as_str(), 1, 2048, 64, 64, 4, false).await;
    let seg = setup.load_indices_by_name("vec_idx").await.unwrap()[0].clone();
    drop(setup);

    let log = Arc::new(ReadLog::default());
    let session =
        Session::new(0, 0, Arc::default()).with_index_resident_columns(ResidentColumnsSetting::Off);
    let ds = open_logged_dataset(dir.as_str(), log.clone(), session).await;

    let idx = ds
        .open_vector_index_from_metadata_with_purpose(
            "vector",
            &seg,
            &NoOpMetricsCollector,
            OpenPurpose::Maintenance,
        )
        .await
        .unwrap();
    let ivf = idx
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
        .unwrap();
    assert!(!ivf.resident_columns_enabled());

    let part_ids: Vec<usize> = (0..ivf.storage.num_partitions()).collect();
    let planner = Arc::new(RequestPlanner::try_new(RequestPlannerConfig::default()).unwrap());

    log.clear();
    let batched = ivf
        .storage
        .load_partitions(&part_ids, planner, None)
        .await
        .unwrap();
    let (batched_gets, _) = log.file_gets(INDEX_AUXILIARY_FILE_NAME);

    log.clear();
    let mut per_part = Vec::with_capacity(part_ids.len());
    for &p in &part_ids {
        per_part.push(ivf.storage.load_partition(p, None).await.unwrap());
    }
    let (per_part_gets, _) = log.file_gets(INDEX_AUXILIARY_FILE_NAME);

    assert!(
        batched_gets < per_part_gets,
        "batched load_partitions ({batched_gets} GETs) must beat per-partition load_partition ({per_part_gets} GETs)"
    );
    assert_eq!(batched.len(), per_part.len());
    for (p, (b_store, s_store)) in batched.iter().zip(per_part.iter()).enumerate() {
        let b_batches: Vec<RecordBatch> = b_store.to_batches().unwrap().collect();
        let s_batches: Vec<RecordBatch> = s_store.to_batches().unwrap().collect();
        assert_eq!(b_batches, s_batches, "partition {p} storage mismatch");
    }
}

async fn assert_merged_rq_bit_exact_parity(ds_a: &Dataset, ds_b: &Dataset) {
    let ids_a = collect_indexed_row_ids(ds_a, "vec_idx").await;
    let ids_b = collect_indexed_row_ids(ds_b, "vec_idx").await;
    assert_eq!(ids_a, ids_b);
    assert!(!ids_a.is_empty());

    let seg_a = ds_a.load_indices_by_name("vec_idx").await.unwrap();
    let seg_b = ds_b.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(seg_a.len(), 1);
    assert_eq!(seg_b.len(), 1);
    let idx_a = ds_a
        .open_vector_index("vector", &seg_a[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let idx_b = ds_b
        .open_vector_index("vector", &seg_b[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let ivf_a = idx_a
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
        .unwrap();
    let ivf_b = idx_b
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
        .unwrap();
    assert_eq!(
        ivf_a.storage.num_partitions(),
        ivf_b.storage.num_partitions()
    );
    for p in 0..ivf_a.storage.num_partitions() {
        let batches_a: Vec<RecordBatch> = ivf_a
            .storage
            .load_partition(p, None)
            .await
            .unwrap()
            .to_batches()
            .unwrap()
            .collect();
        let batches_b: Vec<RecordBatch> = ivf_b
            .storage
            .load_partition(p, None)
            .await
            .unwrap()
            .to_batches()
            .unwrap()
            .collect();
        assert_eq!(
            batches_a, batches_b,
            "partition {p} mismatch between streamed and batched RQ merge"
        );
    }
}

#[rstest]
#[tokio::test]
async fn old_source_only_and_appended_rq_merge_activation_and_streaming_parity(
    #[values(true, false)] stable_row_ids: bool,
    #[values(1u8, 4u8)] num_bits: u8,
    #[values(false, true)] colocate_pages: bool,
) {
    // Build ONE trained multi-segment IVF_RQ dataset, then copy the exact
    // directory so streamed (`window_budget = 1`) and normal (`64 MiB`) merges
    // operate on byte-for-byte identical trained rotations and centroids.
    // `colocate_pages = false` exercises legacy column-major multi-partition
    // batched `load_partitions` windows (`batched_wins > 0`), while
    // `colocate_pages = true` verifies colocated files stay on single-partition
    // `SingleGetIndex` reads (`batched_wins == 0`) while still activating
    // `StreamedOversized` when a partition exceeds `window_budget`.
    let base_dir = TempStrDir::default();
    let mut base_ds = COLOCATE_PARTITION_PAGES_OVERRIDE
        .scope(
            colocate_pages,
            write_multi_segment_rq_dataset(
                base_dir.as_str(),
                2,
                160,
                32,
                8,
                num_bits,
                stable_row_ids,
            ),
        )
        .await;
    base_ds.delete("id % 5 = 0").await.unwrap();
    let metrics = compact_files(
        &mut base_ds,
        CompactionOptions {
            target_rows_per_fragment: 140,
            materialize_deletions: true,
            materialize_deletions_threshold: 0.05,
            // Default stable-row-ID vector segments store stable row IDs
            // directly and reject `defer_index_remap=true`; address-domain
            // datasets exercise deferred FRI remapping during streaming merge.
            defer_index_remap: !stable_row_ids,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(metrics.fragments_removed > 0 && metrics.fragments_added > 0);
    drop(base_ds);

    // 1. Old-source-only merge (ZERO new shuffle rows): proves `source.index.partition_size`
    //    drives oversized streaming activation on both layouts and batched-windowed
    //    activation on non-colocated (column-major) sources only.
    {
        let dir_stream = TempStrDir::default();
        let dir_batched = TempStrDir::default();
        copy_dir_all(base_dir.as_ref(), dir_stream.as_ref()).unwrap();
        copy_dir_all(base_dir.as_ref(), dir_batched.as_ref()).unwrap();

        let mut ds_stream = Dataset::open(dir_stream.as_str()).await.unwrap();
        let mut ds_batched = Dataset::open(dir_batched.as_str()).await.unwrap();

        let (stream_res, stream_batched_wins, stream_parts) = with_rq_merge_exec_stats(
            RQ_MERGE_WINDOW_BUDGET_OVERRIDE
                .scope(1, ds_stream.optimize_indices(&OptimizeOptions::merge(2))),
        )
        .await;
        stream_res.unwrap();
        assert!(
            stream_parts > 0,
            "old-source-only merge with budget=1 must activate streamed oversized path (colocate={colocate_pages}, batched={stream_batched_wins}, streamed={stream_parts})"
        );

        let (batched_res, batched_wins, batched_streamed) =
            with_rq_merge_exec_stats(RQ_MERGE_WINDOW_BUDGET_OVERRIDE.scope(
                64 * 1024 * 1024,
                ds_batched.optimize_indices(&OptimizeOptions::merge(2)),
            ))
            .await;
        batched_res.unwrap();
        if colocate_pages {
            assert!(
                batched_wins == 0 && batched_streamed == 0,
                "colocated old-source-only merge with 64 MiB budget must route normal partitions to per-partition SingleGet reads (batched={batched_wins}, streamed={batched_streamed})"
            );
        } else {
            assert!(
                batched_wins > 0 && batched_streamed == 0,
                "column-major old-source-only merge with 64 MiB budget must activate batched windowed path (batched={batched_wins}, streamed={batched_streamed})"
            );
        }

        assert_merged_rq_bit_exact_parity(&ds_stream, &ds_batched).await;
    }

    // 2. Old sources + new appended shuffle rows: proves Phase A + Phase B
    //    streaming matches normal merge bit-for-bit on identical artifacts.
    {
        let dir_stream = TempStrDir::default();
        let dir_batched = TempStrDir::default();
        copy_dir_all(base_dir.as_ref(), dir_stream.as_ref()).unwrap();
        copy_dir_all(base_dir.as_ref(), dir_batched.as_ref()).unwrap();

        let extra = make_rq_batch(1000, 64, 32, 999);
        let schema = extra.schema();
        let mut ds_stream = Dataset::write(
            RecordBatchIterator::new(vec![Ok(extra.clone())], schema.clone()),
            dir_stream.as_str(),
            Some(WriteParams {
                mode: WriteMode::Append,
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut ds_batched = Dataset::write(
            RecordBatchIterator::new(vec![Ok(extra)], schema),
            dir_batched.as_str(),
            Some(WriteParams {
                mode: WriteMode::Append,
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let (stream_res, _, stream_parts) = with_rq_merge_exec_stats(
            RQ_MERGE_WINDOW_BUDGET_OVERRIDE
                .scope(1, ds_stream.optimize_indices(&OptimizeOptions::merge(2))),
        )
        .await;
        stream_res.unwrap();
        assert!(stream_parts > 0);

        let (batched_res, batched_wins, batched_streamed) =
            with_rq_merge_exec_stats(RQ_MERGE_WINDOW_BUDGET_OVERRIDE.scope(
                64 * 1024 * 1024,
                ds_batched.optimize_indices(&OptimizeOptions::merge(2)),
            ))
            .await;
        batched_res.unwrap();
        if colocate_pages {
            assert!(batched_wins == 0 && batched_streamed == 0);
        } else {
            assert!(batched_wins > 0 && batched_streamed == 0);
        }

        assert_merged_rq_bit_exact_parity(&ds_stream, &ds_batched).await;
    }
}

#[tokio::test]
async fn mixed_layout_colmajor_and_colocated_rq_merge_parity() {
    // Segment 0 written as legacy column-major (`colocate = false`), Segment 1
    // appended as colocated (`colocate = true`). Merging both exercises the
    // mixed-layout batched path (column-major `load_partitions` + bounded
    // ordered concurrent colocated `load_partition`) and proves bit-exact
    // parity with oversized streaming (`window_budget = 1`).
    let base_dir = TempStrDir::default();
    let first = make_rq_batch(0, 160, 32, 200);
    let schema = first.schema();
    let mut base_ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(first)], schema.clone()),
        base_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let mut rq = RQBuildParams::new(4);
    rq.rotation_type = RQRotationType::Fast;
    let params = VectorIndexParams::with_ivf_rq_params(MetricType::L2, IvfBuildParams::new(8), rq);
    COLOCATE_PARTITION_PAGES_OVERRIDE
        .scope(
            false,
            base_ds.create_index(
                &["vector"],
                IndexType::Vector,
                Some("vec_idx".into()),
                &params,
                true,
            ),
        )
        .await
        .unwrap();

    let second = make_rq_batch(160, 160, 32, 201);
    base_ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(second)], schema),
        base_dir.as_str(),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    COLOCATE_PARTITION_PAGES_OVERRIDE
        .scope(true, base_ds.optimize_indices(&OptimizeOptions::append()))
        .await
        .unwrap();

    base_ds.delete("id % 7 = 0").await.unwrap();
    drop(base_ds);

    let dir_stream = TempStrDir::default();
    let dir_batched = TempStrDir::default();
    copy_dir_all(base_dir.as_ref(), dir_stream.as_ref()).unwrap();
    copy_dir_all(base_dir.as_ref(), dir_batched.as_ref()).unwrap();

    let mut ds_stream = Dataset::open(dir_stream.as_str()).await.unwrap();
    let mut ds_batched = Dataset::open(dir_batched.as_str()).await.unwrap();

    let (stream_res, _, stream_parts) = with_rq_merge_exec_stats(
        RQ_MERGE_WINDOW_BUDGET_OVERRIDE
            .scope(1, ds_stream.optimize_indices(&OptimizeOptions::merge(2))),
    )
    .await;
    stream_res.unwrap();
    assert!(
        stream_parts > 0,
        "mixed-layout merge with budget=1 must activate streamed oversized path"
    );

    let (batched_res, batched_wins, batched_streamed) =
        with_rq_merge_exec_stats(RQ_MERGE_WINDOW_BUDGET_OVERRIDE.scope(
            32 * 1024 * 1024,
            ds_batched.optimize_indices(&OptimizeOptions::merge(2)),
        ))
        .await;
    batched_res.unwrap();
    assert!(
        batched_wins > 0 && batched_streamed == 0,
        "mixed-layout merge with 32 MiB budget must enter batched path (batched={batched_wins}, streamed={batched_streamed})"
    );

    assert_merged_rq_bit_exact_parity(&ds_stream, &ds_batched).await;
}

#[tokio::test]
async fn non_rq_vector_indexes_merge_cleanly_under_maintenance_isolation() {
    for index_kind in ["flat", "sq", "pq"] {
        let dir = TempStrDir::default();
        let batch0 = make_rq_batch(0, 256, 32, 42);
        let schema = batch0.schema();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch0)], schema.clone()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        let params = match index_kind {
            "flat" => {
                VectorIndexParams::with_ivf_flat_params(MetricType::L2, IvfBuildParams::new(4))
            }
            "sq" => VectorIndexParams::with_ivf_sq_params(
                MetricType::L2,
                IvfBuildParams::new(4),
                SQBuildParams::default(),
            ),
            "pq" => VectorIndexParams::with_ivf_pq_params(
                MetricType::L2,
                IvfBuildParams::new(4),
                PQBuildParams::new(4, 8),
            ),
            _ => unreachable!(),
        };
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();
        let batch1 = make_rq_batch(256, 128, 32, 43);
        ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch1)], schema),
            dir.as_str(),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let before_ids = collect_indexed_row_ids(&ds, "vec_idx").await;
        drop(ds);

        let (mut sat_ds, _log, idx_s, meta_s, idx_sz, meta_sz) =
            open_saturated_dataset(dir.as_str()).await;
        sat_ds
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();
        assert_post_commit_foreground_caches_isolated(
            &sat_ds,
            &idx_s,
            &meta_s,
            idx_sz,
            meta_sz,
            &format!("after {index_kind} optimize_indices"),
        )
        .await;
        assert_eq!(
            sat_ds.load_indices_by_name("vec_idx").await.unwrap().len(),
            1
        );
        assert_eq!(
            collect_indexed_row_ids(&sat_ds, "vec_idx").await,
            before_ids
        );
    }
}

#[derive(Debug)]
struct BlockingAuxIoControl {
    fail_uuid: Option<String>,
    fail_after_blocked: usize,
    blocked_reads: AtomicUsize,
    aux_data_reads_total: AtomicUsize,
    blocked_notify: tokio::sync::Notify,
    release: tokio::sync::Notify,
}

impl BlockingAuxIoControl {
    fn new(fail_uuid: Option<String>, fail_after_blocked: usize) -> Arc<Self> {
        Arc::new(Self {
            fail_uuid,
            fail_after_blocked,
            blocked_reads: AtomicUsize::new(0),
            aux_data_reads_total: AtomicUsize::new(0),
            blocked_notify: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
        })
    }

    fn is_data_page_read(path: &StoragePath, range_starts_at_zero: bool) -> bool {
        path.as_ref().ends_with(INDEX_AUXILIARY_FILE_NAME) && range_starts_at_zero
    }

    async fn intercept_data_read(&self, path: &StoragePath) -> StoreResult<()> {
        self.aux_data_reads_total.fetch_add(1, Ordering::SeqCst);
        if let Some(fail_uuid) = &self.fail_uuid
            && path.as_ref().contains(fail_uuid)
        {
            while self.blocked_reads.load(Ordering::SeqCst) < self.fail_after_blocked {
                self.blocked_notify.notified().await;
            }
            return Err(StorageError::Generic {
                store: "BlockingAuxStore",
                source: Box::new(std::io::Error::other(
                    "injected streaming RQ source producer I/O failure",
                )),
            });
        }
        self.blocked_reads.fetch_add(1, Ordering::SeqCst);
        self.blocked_notify.notify_waiters();
        self.release.notified().await;
        Ok(())
    }
}

#[derive(Debug)]
struct BlockingAuxStoreWrapper(Arc<BlockingAuxIoControl>);

impl BackendWrapper for BlockingAuxStoreWrapper {
    fn wrap(&self, _prefix: &str, inner: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(BlockingAuxStore {
            inner,
            control: self.0.clone(),
        })
    }
}

#[derive(Debug)]
struct BlockingAuxStore {
    inner: Arc<dyn StorageBackend>,
    control: Arc<BlockingAuxIoControl>,
}

impl std::fmt::Display for BlockingAuxStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BlockingAuxStore")
    }
}

#[lance_derive::async_trait]
impl StorageBackend for BlockingAuxStore {
    async fn put_opts(
        &self,
        path: &StoragePath,
        payload: PutPayload,
        options: PutOptions,
    ) -> StoreResult<PutResult> {
        self.inner.put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &StoragePath,
        options: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(path, options).await
    }

    async fn get_opts(&self, path: &StoragePath, options: GetOptions) -> StoreResult<GetResult> {
        let starts_at_zero = !options.head && options.range.as_ref().is_some_and(|r| r.start == 0);
        if BlockingAuxIoControl::is_data_page_read(path, starts_at_zero) {
            self.control.intercept_data_read(path).await?;
        }
        self.inner.get_opts(path, options).await
    }

    async fn get_ranges(
        &self,
        path: &StoragePath,
        ranges: &[std::ops::Range<u64>],
    ) -> StoreResult<Vec<bytes::Bytes>> {
        let starts_at_zero = ranges.iter().any(|r| r.start == 0);
        if BlockingAuxIoControl::is_data_page_read(path, starts_at_zero) {
            self.control.intercept_data_read(path).await?;
        }
        self.inner.get_ranges(path, ranges).await
    }

    fn delete_stream(
        &self,
        paths: futures::stream::BoxStream<'static, StoreResult<StoragePath>>,
    ) -> futures::stream::BoxStream<'static, StoreResult<StoragePath>> {
        self.inner.delete_stream(paths)
    }

    fn list(
        &self,
        prefix: Option<&StoragePath>,
    ) -> futures::stream::BoxStream<'static, StoreResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&StoragePath>,
        offset: &StoragePath,
    ) -> futures::stream::BoxStream<'static, StoreResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> StoreResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }

    async fn rename_opts(
        &self,
        from: &StoragePath,
        to: &StoragePath,
        options: RenameOptions,
    ) -> StoreResult<()> {
        self.inner.rename_opts(from, to, options).await
    }

    async fn list_with_delimiter(&self, prefix: Option<&StoragePath>) -> StoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &StoragePath,
        to: &StoragePath,
        options: CopyOptions,
    ) -> StoreResult<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[tokio::test]
async fn rq_merge_cancellation_and_memory_pool_enforcement() {
    use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool};
    use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
    use lance_index::vector::v3::shuffler::memory::{
        NoGrowMemoryPool, VectorMemoryPoolSpillMetrics,
    };

    // 3 legacy column-major segments x 2048 rows x 128d RQ4 ensures each
    // `auxiliary.idx` is well above the 64 KiB footer read so footer opens
    // (`range.start > 0`) pass through while partition-0 data reads
    // (`range.start == 0`) hit the gate.
    let base_dir = TempStrDir::default();
    let setup = COLOCATE_PARTITION_PAGES_OVERRIDE
        .scope(
            false,
            write_multi_segment_rq_dataset(base_dir.as_str(), 3, 2048, 128, 4, 4, false),
        )
        .await;
    let seg_uuids: Vec<String> = setup
        .load_indices_by_name("vec_idx")
        .await
        .unwrap()
        .into_iter()
        .map(|idx| idx.uuid.to_string())
        .collect();
    assert_eq!(seg_uuids.len(), 3);
    drop(setup);

    // Case 1: Dropping/cancelling an in-flight batched column-major RQ merge
    // while source `load_partitions` tasks are parked in object-store I/O must
    // immediately abort the `BoundedPartitionStream` job and stop issuing
    // further source reads.
    {
        let dir = TempStrDir::default();
        copy_dir_all(base_dir.as_ref(), dir.as_ref()).unwrap();
        let control = BlockingAuxIoControl::new(None, 0);
        let store_params = StorageParams {
            backend_wrappers: vec![Arc::new(BlockingAuxStoreWrapper(control.clone()))],
            ..Default::default()
        };
        let mut ds = DatasetBuilder::from_uri(dir.as_str())
            .with_read_params(ReadParams {
                store_params: Some(store_params),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();

        let merge_opts = OptimizeOptions::merge(3);
        let mut merge_fut = Box::pin(ds.optimize_indices(&merge_opts));

        let wait_blocked = async {
            while control.blocked_reads.load(Ordering::SeqCst) < 1 {
                control.blocked_notify.notified().await;
            }
        };

        tokio::select! {
            res = &mut merge_fut => {
                panic!("merge unexpectedly finished before blocking in I/O: {res:?}");
            }
            _ = tokio::time::timeout(Duration::from_secs(10), wait_blocked) => {}
        }
        assert!(
            control.blocked_reads.load(Ordering::SeqCst) >= 1,
            "expected batched RQ merge to be parked in auxiliary.idx data I/O"
        );

        // Cancel the merge while `control.release` remains CLOSED.
        drop(merge_fut);
        let reads_at_cancel = control.aux_data_reads_total.load(Ordering::SeqCst);
        control.release.notify_waiters();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            control.aux_data_reads_total.load(Ordering::SeqCst),
            reads_at_cancel,
            "aborted batched RQ merge must not issue additional source data reads after cancel"
        );
    }

    // Case 2: Source 0 returning an I/O error during an oversized streaming RQ
    // merge must fail fast without scheduling later sources.
    {
        let dir = TempStrDir::default();
        copy_dir_all(base_dir.as_ref(), dir.as_ref()).unwrap();
        let control = BlockingAuxIoControl::new(Some(seg_uuids[0].clone()), 0);
        let store_params = StorageParams {
            backend_wrappers: vec![Arc::new(BlockingAuxStoreWrapper(control.clone()))],
            ..Default::default()
        };
        let mut ds = DatasetBuilder::from_uri(dir.as_str())
            .with_read_params(ReadParams {
                store_params: Some(store_params),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();

        let err = tokio::time::timeout(
            Duration::from_secs(10),
            RQ_MERGE_WINDOW_BUDGET_OVERRIDE
                .scope(1, ds.optimize_indices(&OptimizeOptions::merge(3))),
        )
        .await
        .expect("source 0 I/O error must fail fast without hanging")
        .expect_err("expected injected source 0 I/O error to fail oversized merge");
        assert!(
            err.to_string()
                .contains("injected streaming RQ source producer I/O failure"),
            "unexpected merge error: {err}"
        );

        let reads_at_err = control.aux_data_reads_total.load(Ordering::SeqCst);
        control.release.notify_waiters();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            control.aux_data_reads_total.load(Ordering::SeqCst),
            reads_at_err,
            "failed oversized RQ merge must not schedule further source reads after error"
        );
    }

    // Case 3: Contended finite `MemoryPool` on legacy column-major `IVF_RQ`
    // incremental merge must enforce `peak_reserved <= pool_limit`, fall back
    // reactively via `PoolFallback::SplitInto` -> `PoolFallback::StreamExclusive`
    // (`make_merge_flat_stream_writer`), release 100% of reservations on finish,
    // and match an unconstrained batched oracle merge bit-for-bit.
    {
        let dir = TempStrDir::default();
        copy_dir_all(base_dir.as_ref(), dir.as_ref()).unwrap();
        let ds = Dataset::open(dir.as_str()).await.unwrap();
        let format_version = crate::index::vector::dataset_format_version(&ds);
        let metas = ds.load_indices_by_name("vec_idx").await.unwrap();
        let mut sources = Vec::with_capacity(metas.len());
        for meta in &metas {
            let idx = ds
                .open_vector_index("vector", &meta.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            sources.push(idx);
        }
        let first_ivf = sources[0]
            .as_any()
            .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
            .unwrap();
        let ivf_model = first_ivf.ivf_model().clone();
        let quantizer = match first_ivf.quantizer() {
            lance_index::vector::quantizer::Quantizer::Rabit(rq) => rq,
            other => panic!(
                "expected Rabit quantizer, got {:?}",
                other.quantization_type()
            ),
        };

        // 1) Oracle unconstrained batched merge.
        let oracle_uuid = uuid::Uuid::new_v4();
        let oracle_shuffler =
            create_owned_ivf_shuffler(ivf_model.num_partitions(), format_version, None).unwrap();
        let mut oracle_builder = crate::index::vector::builder::IvfIndexBuilder::<
            FlatIndex,
            RabitQuantizer,
        >::new_incremental(
            ds.clone(),
            "vector".to_string(),
            ds.indices_dir().join(oracle_uuid.to_string()),
            MetricType::L2,
            oracle_shuffler,
            (),
            None,
            OptimizeOptions::merge(3),
        )
        .unwrap();
        oracle_builder
            .with_ivf(ivf_model.clone())
            .with_quantizer(quantizer.clone())
            .with_existing_indices(sources.clone(), true)
            .shuffle_data(None::<futures::stream::Empty<lance_core::Result<RecordBatch>>>)
            .await
            .unwrap();
        let (oracle_res, oracle_batched_wins, oracle_streamed_parts) =
            Box::pin(with_rq_merge_exec_stats(oracle_builder.build())).await;
        oracle_res.unwrap();
        assert!(
            oracle_batched_wins > 0 && oracle_streamed_parts == 0,
            "unconstrained column-major RQ merge must take batched window path (batched={oracle_batched_wins}, streamed={oracle_streamed_parts})"
        );

        // 2) Contended finite pool merge: use a 64 MiB pool so static window
        //    planning groups all 4 partitions into one batched window, then
        //    hold almost all of the pool externally so the batched window fails
        //    `broker.try_acquire`, triggers `PoolFallback::SplitInto` ->
        //    `PoolFallback::StreamExclusive`, and completes strictly within the
        //    64 MiB ceiling.
        let pool_limit = 64 * 1024 * 1024usize;
        let merge_pool = NoGrowMemoryPool::new(pool_limit);
        let merge_pool_dyn: Arc<dyn MemoryPool> = merge_pool.clone();
        let holder = MemoryConsumer::new("external_rq_contention").register(&merge_pool_dyn);
        // Leave 256 KiB free: smaller than both the batched window (~1.35 MiB)
        // and any single partition (~386 KiB), while giving
        // `make_merge_flat_stream_writer` headroom for bounded chunked reads +
        // RQ packing.
        holder.try_grow(pool_limit - 256 * 1024).unwrap();

        let tight_uuid = uuid::Uuid::new_v4();
        let tight_shuffler =
            create_owned_ivf_shuffler(ivf_model.num_partitions(), format_version, None).unwrap();
        let mut tight_builder = crate::index::vector::builder::IvfIndexBuilder::<
            FlatIndex,
            RabitQuantizer,
        >::new_incremental(
            ds.clone(),
            "vector".to_string(),
            ds.indices_dir().join(tight_uuid.to_string()),
            MetricType::L2,
            tight_shuffler,
            (),
            None,
            OptimizeOptions::merge(3),
        )
        .unwrap();
        tight_builder
            .with_ivf(ivf_model)
            .with_quantizer(quantizer)
            .with_existing_indices(sources, true)
            .with_memory_pool(Arc::clone(&merge_pool_dyn))
            .shuffle_data(None::<futures::stream::Empty<lance_core::Result<RecordBatch>>>)
            .await
            .unwrap();

        let before = VectorMemoryPoolSpillMetrics::global().snapshot();
        let (tight_res, tight_batched_wins, tight_streamed_parts) =
            Box::pin(with_rq_merge_exec_stats(tight_builder.build())).await;
        tight_res.unwrap();
        let after = VectorMemoryPoolSpillMetrics::global().snapshot();

        assert!(
            after.window_split_events > before.window_split_events,
            "contended column-major RQ window must trigger PoolFallback::SplitInto: before={before:?}, after={after:?}"
        );
        assert!(
            after.merge_stream_fallbacks > before.merge_stream_fallbacks,
            "contended RQ singleton must trigger reactive PoolFallback::StreamExclusive: before={before:?}, after={after:?}"
        );
        assert!(
            tight_batched_wins == 0 && tight_streamed_parts > 0,
            "contended RQ merge must stream partitions reactively (batched={tight_batched_wins}, streamed={tight_streamed_parts})"
        );
        assert!(
            merge_pool.peak_reserved() <= pool_limit,
            "contended RQ merge peak ({}) must not exceed pool limit ({pool_limit})",
            merge_pool.peak_reserved()
        );
        drop(tight_builder);
        drop(holder);
        assert_eq!(
            merge_pool.reserved(),
            0,
            "contended RQ merge must release 100% of MemoryPool reservations on drop"
        );

        // Verify bit-exact partition row-ID parity between oracle and contended merge.
        let load_part_ids = |uuid: uuid::Uuid| {
            let ds = ds.clone();
            async move {
                let idx = IVFIndex::<FlatIndex, RabitQuantizer>::try_new(
                    ds.table_state.storage.clone(),
                    ds.indices_dir(),
                    uuid,
                    None,
                    ds.table_state.metadata_cache.as_ref(),
                    LanceCache::no_cache(),
                    std::collections::HashMap::new(),
                    crate::index::vector::ivf::v2::IvfOpenContext {
                        disable_resident_columns: true,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
                let mut parts = Vec::with_capacity(idx.ivf_model().num_partitions());
                for pid in 0..idx.ivf_model().num_partitions() {
                    let store = idx.storage().load_partition(pid, None).await.unwrap();
                    let batches: Vec<RecordBatch> = store.to_batches().unwrap().collect();
                    let mut ids = Vec::new();
                    for b in batches {
                        ids.extend_from_slice(
                            b[lance_core::ROW_ID]
                                .as_primitive::<arrow_array::types::UInt64Type>()
                                .values(),
                        );
                    }
                    ids.sort_unstable();
                    parts.push(ids);
                }
                parts
            }
        };
        assert_eq!(
            load_part_ids(tight_uuid).await,
            load_part_ids(oracle_uuid).await
        );
    }
}
