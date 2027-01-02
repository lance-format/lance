// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::tests::clustered_vector_batch;
use super::*;
use std::sync::Mutex;

use crate::dataset::ReadParams;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::transaction::{Operation, Transaction};
use crate::index::CreateIndexBuilder;
use crate::index::DatasetIndexExt;
use crate::index::loading::{DatasetIndexInternalExt, IvfIndexStateCacheKey};
use crate::index::vector::VectorIndexParams;
use crate::index::vector::ivf::{
    PlanningModelByteBudget, SteadyStateRebalance, SteadyStateRebalanceAccumulator,
    VectorQuerySummary, VectorSegmentCompatibility, VectorSegmentModelRef,
    inspect_vector_segment_planning_model, inspect_vector_segment_query_summary,
    select_steady_state_rebalance, trailing_shared_model_segments, v2::aux_file_key,
    validate_vector_query_summary_against_first, vector_models_match,
    vector_models_share_merge_model, vector_segment_compatibility,
};
use crate::session::{CacheSpec, Session};
use crate::utils::test::copy_test_data_to_tmp;
use arrow_array::{FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field, Schema};
use futures::stream::BoxStream;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::INDEX_AUXILIARY_FILE_NAME;
use lance_index::vector::bq::{RQBuildParams, RQRotationType};
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::storage::{ResidentColumns, ResidentColumnsSetting};
use lance_io::storage::StorageParams;
use lance_io::storage::{
    BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result as StoreResult, StorageBackend,
};
use lance_linalg::distance::MetricType;

#[derive(Debug, Default)]
struct ReadLog {
    entries: Mutex<Vec<(String, u64)>>,
}

impl ReadLog {
    fn clear(&self) {
        self.entries.lock().unwrap().clear();
    }

    fn record(&self, path: &Path, bytes: u64) {
        self.entries
            .lock()
            .unwrap()
            .push((path.as_ref().to_string(), bytes));
    }

    fn segment_reads(&self, uuid: &Uuid, file_name: &str) -> (usize, u64) {
        let needle = format!("{uuid}/{file_name}");
        let entries = self.entries.lock().unwrap();
        let mut count = 0usize;
        let mut bytes = 0u64;
        for (path, b) in entries.iter() {
            if path.contains(&needle) {
                count += 1;
                bytes += *b;
            }
        }
        (count, bytes)
    }

    fn segment_gets(&self, uuid: &Uuid, file_name: &str) -> (usize, u64) {
        let needle = format!("{uuid}/{file_name}");
        let entries = self.entries.lock().unwrap();
        let mut count = 0usize;
        let mut bytes = 0u64;
        for (path, b) in entries.iter() {
            if path.contains(&needle) && *b > 0 {
                count += 1;
                bytes += *b;
            }
        }
        (count, bytes)
    }

    fn any_segment_reads(&self, uuid: &Uuid) -> usize {
        let needle = uuid.to_string();
        self.entries
            .lock()
            .unwrap()
            .iter()
            .filter(|(path, _)| path.contains(&needle))
            .count()
    }
}

#[derive(Debug)]
struct ReadLogWrapper(Arc<ReadLog>);

impl BackendWrapper for ReadLogWrapper {
    fn wrap(&self, _prefix: &str, inner: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(ReadLogStore {
            inner,
            log: self.0.clone(),
            aux_delay: std::time::Duration::ZERO,
        })
    }
}

#[derive(Debug)]
struct DelayedAuxReadLogWrapper {
    log: Arc<ReadLog>,
    aux_delay: std::time::Duration,
}

impl BackendWrapper for DelayedAuxReadLogWrapper {
    fn wrap(&self, _prefix: &str, inner: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(ReadLogStore {
            inner,
            log: self.log.clone(),
            aux_delay: self.aux_delay,
        })
    }
}

#[derive(Debug)]
struct ReadLogStore {
    inner: Arc<dyn StorageBackend>,
    log: Arc<ReadLog>,
    aux_delay: std::time::Duration,
}

impl std::fmt::Display for ReadLogStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ReadLogStore")
    }
}

#[lance_derive::async_trait]
impl StorageBackend for ReadLogStore {
    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> StoreResult<PutResult> {
        self.inner.put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(path, options).await
    }

    async fn get_opts(&self, path: &Path, options: GetOptions) -> StoreResult<GetResult> {
        if !self.aux_delay.is_zero() && path.as_ref().ends_with(INDEX_AUXILIARY_FILE_NAME) {
            tokio::time::sleep(self.aux_delay).await;
        }
        let is_head = options.head;
        let res = self.inner.get_opts(path, options).await?;
        let bytes = if is_head {
            0
        } else {
            res.range.end.saturating_sub(res.range.start)
        };
        self.log.record(path, bytes);
        Ok(res)
    }

    async fn get_ranges(
        &self,
        path: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> StoreResult<Vec<bytes::Bytes>> {
        if !self.aux_delay.is_zero() && path.as_ref().ends_with(INDEX_AUXILIARY_FILE_NAME) {
            tokio::time::sleep(self.aux_delay).await;
        }
        let chunks = self.inner.get_ranges(path, ranges).await?;
        let total: u64 = chunks.iter().map(|b| b.len() as u64).sum();
        self.log.record(path, total);
        Ok(chunks)
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, StoreResult<Path>>,
    ) -> BoxStream<'static, StoreResult<Path>> {
        self.inner.delete_stream(paths)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> StoreResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> StoreResult<()> {
        self.inner.rename_opts(from, to, options).await
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StoreResult<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[derive(Debug)]
struct WritePhaseLivenessProgress {
    store: Arc<lance_io::storage::Storage>,
    index_dir: Path,
    tracked_uuids: Vec<Uuid>,
    observed: Mutex<Vec<(String, HashSet<Uuid>)>>,
}

impl WritePhaseLivenessProgress {
    fn new(dataset: &Dataset, tracked_uuids: Vec<Uuid>) -> Arc<Self> {
        Arc::new(Self {
            store: dataset.table_state.storage.clone(),
            index_dir: dataset.indices_dir(),
            tracked_uuids,
            observed: Mutex::new(Vec::new()),
        })
    }

    fn snapshots(&self) -> Vec<(String, HashSet<Uuid>)> {
        self.observed.lock().unwrap().clone()
    }
}

#[lance_derive::async_trait]
impl IndexBuildProgress for WritePhaseLivenessProgress {
    async fn stage_start(&self, stage: &str, _: Option<u64>, _: &str) -> Result<()> {
        let mut live = HashSet::new();
        for uuid in &self.tracked_uuids {
            let key = aux_file_key(&self.store, &self.index_dir, uuid);
            if ResidentColumns::shared(&key).loaded_store().is_some() {
                live.insert(*uuid);
            }
        }
        self.observed
            .lock()
            .unwrap()
            .push((stage.to_string(), live));
        Ok(())
    }

    async fn stage_progress(&self, _: &str, _: u64) -> Result<()> {
        Ok(())
    }

    async fn stage_complete(&self, _: &str) -> Result<()> {
        Ok(())
    }
}

fn rq_schema(dim: usize) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            true,
        ),
    ]))
}

fn rq_params_with_centroids(
    dim: usize,
    num_partitions: usize,
    target_partition_size: Option<usize>,
) -> VectorIndexParams {
    let mut centroid_vals = Vec::with_capacity(num_partitions * dim);
    for p in 0..num_partitions {
        let base = p as f32 * 50.0;
        for c in 0..dim {
            centroid_vals.push(base + c as f32 * 0.01);
        }
    }
    let centroids =
        FixedSizeListArray::try_new_from_values(Float32Array::from(centroid_vals), dim as i32)
            .unwrap();
    let mut ivf = IvfBuildParams::try_with_centroids(num_partitions, Arc::new(centroids)).unwrap();
    ivf.target_partition_size = target_partition_size;
    VectorIndexParams::with_ivf_rq_params(
        MetricType::L2,
        ivf,
        RQBuildParams::with_rotation_type(5, RQRotationType::Fast),
    )
}

async fn open_tracked_dataset(
    uri: &str,
    log: Arc<ReadLog>,
    index_cache_bytes: usize,
    metadata_cache_bytes: usize,
) -> Dataset {
    let session = Session::new(index_cache_bytes, metadata_cache_bytes, Default::default())
        .with_index_resident_columns(ResidentColumnsSetting::On);
    let store_params = StorageParams {
        backend_wrappers: vec![Arc::new(ReadLogWrapper(log))],
        io_parallelism: Some(1),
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

async fn build_multi_segment_rq_dataset(
    uri: &str,
    dim: usize,
    rows_per_seg: usize,
    num_live_segments: usize,
    num_dormant_segments: usize,
    num_partitions: usize,
    target_partition_size: Option<usize>,
) -> (Dataset, Vec<Uuid>, Vec<Uuid>, Fragment) {
    let schema = rq_schema(dim);
    let mut next_id = 0i32;
    let (first_batch, _) = clustered_vector_batch(schema.clone(), next_id, rows_per_seg, dim, 0.0);
    next_id += rows_per_seg as i32;
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(first_batch)], schema.clone()),
        uri,
        None,
    )
    .await
    .unwrap();
    let params = rq_params_with_centroids(dim, num_partitions, target_partition_size);
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();

    // Build dormant segments first, then delete all their rows so their
    // fragments are removed (stored rows present, effective coverage empty).
    for seg in 1..num_dormant_segments {
        let (batch, _) =
            clustered_vector_batch(schema.clone(), next_id, rows_per_seg, dim, seg as f32 * 5.0);
        next_id += rows_per_seg as i32;
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema.clone()), None)
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }

    let dormant_metas: Vec<IndexMetadata> = if num_dormant_segments > 0 {
        let metas = dataset.load_indices_by_name("vector_idx").await.unwrap();
        // Delete all rows in those fragments so they become dormant.
        dataset.delete(&format!("id < {next_id}")).await.unwrap();
        metas
    } else {
        Vec::new()
    };
    let dormant_uuids: Vec<Uuid> = dormant_metas.iter().map(|m| m.uuid).collect();

    if num_dormant_segments > 0 {
        dataset
            .append(
                RecordBatchIterator::new(
                    [Ok(clustered_vector_batch(
                        schema.clone(),
                        next_id,
                        rows_per_seg,
                        dim,
                        100.0,
                    )
                    .0)],
                    schema.clone(),
                ),
                None,
            )
            .await
            .unwrap();
        next_id += rows_per_seg as i32;
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_idx".to_string()),
                &params,
                true,
            )
            .await
            .unwrap();
    }

    for seg in 1..num_live_segments {
        let (batch, _) = clustered_vector_batch(
            schema.clone(),
            next_id,
            rows_per_seg,
            dim,
            100.0 + seg as f32 * 5.0,
        );
        next_id += rows_per_seg as i32;
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema.clone()), None)
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }

    // Re-register all captured dormant segments alongside live segments
    // (create_index replace=true and Operation::Delete prune empty segments).
    if !dormant_metas.is_empty() {
        let mut combined = dataset.load_indices().await.unwrap().as_ref().clone();
        let existing: HashSet<Uuid> = combined.iter().map(|m| m.uuid).collect();
        for dm in dormant_metas.iter().rev() {
            if !existing.contains(&dm.uuid) {
                combined.insert(0, dm.clone());
            }
        }
        crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, combined).await;
    }

    // Append one unindexed fragment.
    let (unindexed_batch, _) =
        clustered_vector_batch(schema.clone(), next_id, rows_per_seg, dim, 500.0);
    dataset
        .append(
            RecordBatchIterator::new([Ok(unindexed_batch)], schema),
            None,
        )
        .await
        .unwrap();
    let unindexed_frag = dataset.manifest.fragments.last().unwrap().clone();

    let all_indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let dormant_set: HashSet<Uuid> = dormant_uuids.iter().copied().collect();
    let live_uuids: Vec<Uuid> = all_indices
        .iter()
        .filter(|m| !dormant_set.contains(&m.uuid))
        .map(|m| m.uuid)
        .collect();
    assert_eq!(live_uuids.len(), num_live_segments);
    assert_eq!(dormant_uuids.len(), num_dormant_segments);
    (dataset, live_uuids, dormant_uuids, unindexed_frag)
}

#[tokio::test]
async fn test_h1_unselected_siblings_never_opened_and_write_phase_liveness() {
    let test_dir = TempStrDir::default();
    let uri = test_dir.as_str();
    let (setup_ds, live_uuids, dormant_uuids, unindexed_frag) =
        build_multi_segment_rq_dataset(uri, 64, 128, 4, 2, 2, None).await;
    drop(setup_ds);

    let log = Arc::new(ReadLog::default());
    let dataset = Arc::new(open_tracked_dataset(uri, log.clone(), 0, 0).await);
    let all_indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let by_uuid: HashMap<Uuid, &IndexMetadata> = all_indices.iter().map(|m| (m.uuid, m)).collect();
    let all_uuids: Vec<Uuid> = all_indices.iter().map(|m| m.uuid).collect();
    let subset_live = vec![by_uuid[&live_uuids[2]], by_uuid[&live_uuids[3]]];
    let unselected_live = &live_uuids[0..2];

    // 1) Subset append(): 0 reads on unselected live & dormant; write phase holds ONLY last selected segment.
    log.clear();
    let progress = WritePhaseLivenessProgress::new(dataset.as_ref(), all_uuids.clone());
    let mut opts = OptimizeOptions::append();
    opts.progress = progress.clone();
    let res = merge_indices_with_unindexed_frags(
        dataset.clone(),
        &subset_live,
        std::slice::from_ref(&unindexed_frag),
        &opts,
    )
    .await
    .unwrap()
    .unwrap();
    assert!(res.removed_indices.is_empty());
    for uuid in unselected_live.iter().chain(dormant_uuids.iter()) {
        assert_eq!(
            log.any_segment_reads(uuid),
            0,
            "unselected sibling {uuid} must not be read on subset append"
        );
    }
    let snaps = progress.snapshots();
    assert!(!snaps.is_empty(), "progress should observe write stages");
    let expected_append_live: HashSet<Uuid> = [live_uuids[3]].into_iter().collect();
    for (stage, live) in &snaps {
        assert_eq!(
            live, &expected_append_live,
            "append write stage '{stage}' must retain only reference segment"
        );
    }

    // 2) Subset retrain(): 0 reads on unselected & non-reference; 0 auxiliary reads on reference; 0 handles alive during rebuild!
    log.clear();
    let progress = WritePhaseLivenessProgress::new(dataset.as_ref(), all_uuids.clone());
    let mut opts = OptimizeOptions::retrain();
    opts.progress = progress.clone();
    let res = merge_indices_with_unindexed_frags(
        dataset.clone(),
        &subset_live,
        std::slice::from_ref(&unindexed_frag),
        &opts,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(res.removed_indices.len(), 2);
    for uuid in unselected_live
        .iter()
        .chain(dormant_uuids.iter())
        .chain(std::iter::once(&live_uuids[2]))
    {
        assert_eq!(
            log.any_segment_reads(uuid),
            0,
            "non-reference segment {uuid} must not be read on retrain"
        );
    }
    assert_eq!(
        log.segment_reads(&live_uuids[3], INDEX_AUXILIARY_FILE_NAME)
            .0,
        0,
        "retrain fast path must not read reference auxiliary.idx"
    );
    let snaps = progress.snapshots();
    assert!(!snaps.is_empty());
    for (stage, live) in &snaps {
        assert!(
            live.is_empty(),
            "retrain write stage '{stage}' must have 0 live handles, got {live:?}"
        );
    }

    // 3) Upgrade (max_rows_to_upgrade): 0 reads on unselected & non-reference; 0 live handles during rebuild!
    log.clear();
    let progress = WritePhaseLivenessProgress::new(dataset.as_ref(), all_uuids.clone());
    let mut opts = OptimizeOptions::default();
    opts.max_rows_to_upgrade = Some(10_000);
    opts.progress = progress.clone();
    let res = merge_indices_with_unindexed_frags(
        dataset.clone(),
        &subset_live,
        std::slice::from_ref(&unindexed_frag),
        &opts,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(res.removed_indices.len(), 2);
    for uuid in unselected_live
        .iter()
        .chain(dormant_uuids.iter())
        .chain(std::iter::once(&live_uuids[2]))
    {
        assert_eq!(log.any_segment_reads(uuid), 0);
    }
    assert_eq!(
        log.segment_reads(&live_uuids[3], INDEX_AUXILIARY_FILE_NAME)
            .0,
        0
    );
    for (stage, live) in progress.snapshots() {
        assert!(
            live.is_empty(),
            "upgrade write stage '{stage}' must have 0 live handles"
        );
    }

    // 4) Mixed live + dormant with merge(2): 0 reads on dormant segments,
    //    0 live handles for unmerged prefix live[0..2] or dormant during merge write!
    let all_refs: Vec<&IndexMetadata> = all_indices.iter().collect();
    log.clear();
    let progress = WritePhaseLivenessProgress::new(dataset.as_ref(), all_uuids.clone());
    let mut opts = OptimizeOptions::merge(2);
    opts.progress = progress.clone();
    let res = merge_indices_with_unindexed_frags(
        dataset.clone(),
        &all_refs,
        std::slice::from_ref(&unindexed_frag),
        &opts,
    )
    .await
    .unwrap()
    .unwrap();
    let removed_set: HashSet<Uuid> = res.removed_indices.iter().map(|m| m.uuid).collect();
    for d in &dormant_uuids {
        assert!(removed_set.contains(d), "dormant {d} must be removed");
        assert_eq!(
            log.any_segment_reads(d),
            0,
            "dormant sibling {d} must never be opened during mixed live+dormant merge"
        );
    }
    assert!(removed_set.contains(&live_uuids[2]));
    assert!(removed_set.contains(&live_uuids[3]));
    let expected_merge_live: HashSet<Uuid> = [live_uuids[2], live_uuids[3]].into_iter().collect();
    for (stage, live) in progress.snapshots() {
        assert_eq!(
            live, expected_merge_live,
            "merge(2) write stage '{stage}' must retain only trailing 2 live segments"
        );
    }

    // 5) All-dormant (rebuild_dormant): 0 reads on dormant[0], 0 aux reads on dormant[1], 0 live handles during rebuild!
    let dormant_refs: Vec<&IndexMetadata> = dormant_uuids.iter().map(|u| by_uuid[u]).collect();
    log.clear();
    let progress = WritePhaseLivenessProgress::new(dataset.as_ref(), all_uuids.clone());
    let mut opts = OptimizeOptions::default();
    opts.progress = progress.clone();
    let res = merge_indices_with_unindexed_frags(
        dataset.clone(),
        &dormant_refs,
        std::slice::from_ref(&unindexed_frag),
        &opts,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(res.removed_indices.len(), dormant_uuids.len());
    assert_eq!(log.any_segment_reads(&dormant_uuids[0]), 0);
    assert_eq!(
        log.segment_reads(&dormant_uuids[1], INDEX_AUXILIARY_FILE_NAME)
            .0,
        0
    );
    for (stage, live) in progress.snapshots() {
        assert!(
            live.is_empty(),
            "rebuild_dormant write stage '{stage}' must have 0 live handles"
        );
    }
}

#[tokio::test]
async fn test_h1_multi_segment_16_zero_cache_low_concurrency_bounded_loads() {
    let test_dir = TempStrDir::default();
    let uri = test_dir.as_str();
    let (setup_ds, live_uuids, dormant_uuids, unindexed_frag) =
        build_multi_segment_rq_dataset(uri, 128, 64, 16, 2, 2, None).await;
    drop(setup_ds);

    let log = Arc::new(ReadLog::default());
    let dataset = Arc::new(open_tracked_dataset(uri, log.clone(), 0, 0).await);
    let all_indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let by_uuid: HashMap<Uuid, &IndexMetadata> = all_indices.iter().map(|m| (m.uuid, m)).collect();
    let live_refs: Vec<&IndexMetadata> = live_uuids.iter().map(|u| by_uuid[u]).collect();
    let all_uuids: Vec<Uuid> = all_indices.iter().map(|m| m.uuid).collect();

    // 1) retrain(): 0 auxiliary reads across all 16 live segments, 0 dormant reads,
    //    and 0 live handles during write stages!
    log.clear();
    let progress = WritePhaseLivenessProgress::new(dataset.as_ref(), all_uuids.clone());
    let mut retrain_opts = OptimizeOptions::retrain();
    retrain_opts.progress = progress.clone();
    merge_indices_with_unindexed_frags(
        dataset.clone(),
        &live_refs,
        std::slice::from_ref(&unindexed_frag),
        &retrain_opts,
    )
    .await
    .unwrap()
    .unwrap();
    for u in &live_uuids {
        assert_eq!(
            log.segment_reads(u, INDEX_AUXILIARY_FILE_NAME).0,
            0,
            "16-segment retrain fast path must not read auxiliary.idx for {u}"
        );
    }
    for (stage, live) in progress.snapshots() {
        assert!(
            live.is_empty(),
            "16-segment retrain stage '{stage}' must retain 0 handles, got {live:?}"
        );
    }
    for d in &dormant_uuids {
        assert_eq!(log.any_segment_reads(d), 0);
    }

    // 2) append(): only the 1 reference segment (`live_uuids[15]`) loads full
    //    auxiliary resident data / remains live during write stages; the 15
    //    unselected prefix segments perform only bounded 4 KiB header reads and
    //    never become live; 0 dormant reads!
    log.clear();
    let progress = WritePhaseLivenessProgress::new(dataset.as_ref(), all_uuids.clone());
    let mut append_opts = OptimizeOptions::append();
    append_opts.progress = progress.clone();
    let append_res = merge_indices_with_unindexed_frags(
        dataset.clone(),
        &live_refs,
        std::slice::from_ref(&unindexed_frag),
        &append_opts,
    )
    .await
    .unwrap()
    .unwrap();
    let expected_append_live: HashSet<Uuid> = [live_uuids[15]].into_iter().collect();
    assert!(!progress.snapshots().is_empty());
    for (stage, live) in progress.snapshots() {
        assert_eq!(
            live, expected_append_live,
            "16-segment append stage '{stage}' must retain only reference segment"
        );
    }
    for u in &live_uuids[..15] {
        let (_, aux_bytes) = log.segment_reads(u, INDEX_AUXILIARY_FILE_NAME);
        assert!(
            aux_bytes <= 4096,
            "unselected prefix segment {u} must only do bounded header read on append, got {aux_bytes} B"
        );
    }
    assert!(append_res.removed_indices.is_empty());
    for d in &dormant_uuids {
        assert_eq!(log.any_segment_reads(d), 0);
    }

    // 3) merge(2): only the trailing 2 segments (`live_uuids[14..16]`) are live
    //    during write stages; the 14 unselected prefix segments only perform
    //    bounded 4 KiB header reads; 0 dormant reads!
    log.clear();
    let progress = WritePhaseLivenessProgress::new(dataset.as_ref(), all_uuids);
    let mut merge_opts = OptimizeOptions::merge(2);
    merge_opts.progress = progress.clone();
    let merge_res = merge_indices_with_unindexed_frags(
        dataset.clone(),
        &live_refs,
        std::slice::from_ref(&unindexed_frag),
        &merge_opts,
    )
    .await
    .unwrap()
    .unwrap();
    let expected_merge_live: HashSet<Uuid> = [live_uuids[14], live_uuids[15]].into_iter().collect();
    assert!(!progress.snapshots().is_empty());
    for (stage, live) in progress.snapshots() {
        assert_eq!(
            live, expected_merge_live,
            "16-segment merge(2) stage '{stage}' must retain only trailing 2 segments"
        );
    }
    for u in &live_uuids[..14] {
        let (_, aux_bytes) = log.segment_reads(u, INDEX_AUXILIARY_FILE_NAME);
        assert!(
            aux_bytes <= 4096,
            "unselected prefix segment {u} must only do bounded header read on merge(2), got {aux_bytes} B"
        );
    }
    assert_eq!(merge_res.removed_indices.len(), 2);
    for d in &dormant_uuids {
        assert_eq!(log.any_segment_reads(d), 0);
    }
}

#[tokio::test]
async fn test_h1_steady_state_split_single_segment_and_dormant_oracle() {
    const DIM: usize = 32;
    // Use default target_partition_size (256) so split_threshold = 4 * 256 = 1024.
    let test_dir = TempStrDir::default();
    let uri = test_dir.as_str();
    let schema = rq_schema(DIM);

    // Fixed 2 centroids far apart so we can create balanced segments (256 rows
    // per partition) and one heavily skewed segment (1100 rows in centroid 0 > 1024).
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values(
            std::iter::repeat_n(0.0f32, DIM).chain(std::iter::repeat_n(1000.0f32, DIM)),
        ),
        DIM as i32,
    )
    .unwrap();
    let make_params = || {
        let ivf = IvfBuildParams::try_with_centroids(2, Arc::new(centroids.clone())).unwrap();
        VectorIndexParams::with_ivf_rq_params(
            MetricType::L2,
            ivf,
            RQBuildParams::with_rotation_type(5, RQRotationType::Fast),
        )
    };
    let balanced_batch = |start_id: i32| {
        let mut values = Vec::with_capacity(512 * DIM);
        for r in 0..256 {
            for c in 0..DIM {
                values.push(0.0 + r as f32 * 0.01 + c as f32 * 0.001);
            }
        }
        for r in 0..256 {
            for c in 0..DIM {
                values.push(1000.0 + r as f32 * 0.01 + c as f32 * 0.001);
            }
        }
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(start_id..start_id + 512)),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
                        .unwrap(),
                ),
            ],
        )
        .unwrap()
    };
    let skewed_batch = |start_id: i32| {
        // 1100 rows near centroid 0 (> default split_threshold=1024) + 256 near centroid 1.
        let mut values = Vec::with_capacity(1356 * DIM);
        for r in 0..1100 {
            for c in 0..DIM {
                values.push(0.0 + r as f32 * 0.005 + c as f32 * 0.001);
            }
        }
        for r in 0..256 {
            for c in 0..DIM {
                values.push(1000.0 + r as f32 * 0.01 + c as f32 * 0.001);
            }
        }
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(start_id..start_id + 1356)),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
                        .unwrap(),
                ),
            ],
        )
        .unwrap()
    };

    let mut next_id = 0i32;
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(balanced_batch(next_id))], schema.clone()),
        uri,
        None,
    )
    .await
    .unwrap();
    next_id += 512;
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".to_string()),
            &make_params(),
            true,
        )
        .await
        .unwrap();
    // Create 2 dormant segments first.
    dataset
        .append(
            RecordBatchIterator::new([Ok(balanced_batch(next_id))], schema.clone()),
            None,
        )
        .await
        .unwrap();
    next_id += 512;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let dormant_metas = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let dormant_uuids: Vec<Uuid> = dormant_metas.iter().map(|m| m.uuid).collect();
    assert_eq!(dormant_uuids.len(), 2);
    dataset.delete(&format!("id < {next_id}")).await.unwrap();

    // Add 4 packed IVF_RQ live segments where segment #1 is the skewed target `S_split`.
    for i in 0..4 {
        let batch = if i == 1 {
            let b = skewed_batch(next_id);
            next_id += 1356;
            b
        } else {
            let b = balanced_batch(next_id);
            next_id += 512;
            b
        };
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema.clone()), None)
            .await
            .unwrap();
        if i == 0 {
            dataset
                .create_index(
                    &["vector"],
                    IndexType::Vector,
                    Some("vector_idx".to_string()),
                    &make_params(),
                    true,
                )
                .await
                .unwrap();
        } else {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
    }
    let live_metas = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let live_uuids: Vec<Uuid> = live_metas.iter().map(|m| m.uuid).collect();
    assert_eq!(live_uuids.len(), 4);
    // Re-register both dormant segments in the manifest alongside the 4 live segments.
    let mut combined = dataset.load_indices().await.unwrap().as_ref().clone();
    let existing: HashSet<Uuid> = combined.iter().map(|m| m.uuid).collect();
    for dm in dormant_metas.iter().rev() {
        if !existing.contains(&dm.uuid) {
            combined.insert(0, dm.clone());
        }
    }
    crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, combined).await;
    let s_split = live_uuids[1];
    drop(dataset);

    let log = Arc::new(ReadLog::default());
    let dataset = Arc::new(open_tracked_dataset(uri, log.clone(), 0, 0).await);
    let all_indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let all_refs: Vec<&IndexMetadata> = all_indices.iter().collect();
    let all_uuids: Vec<Uuid> = all_indices.iter().map(|m| m.uuid).collect();

    log.clear();
    let progress = WritePhaseLivenessProgress::new(dataset.as_ref(), all_uuids);
    let mut opts = OptimizeOptions::default();
    opts.progress = progress.clone();
    let res = merge_indices_with_unindexed_frags(dataset.clone(), &all_refs, &[], &opts)
        .await
        .unwrap()
        .unwrap();

    // Verify oracle: ONLY 1 live segment (`s_split`) + exact dormant set removed!
    let dormant_set: HashSet<Uuid> = dormant_uuids.iter().copied().collect();
    let removed_set: HashSet<Uuid> = res.removed_indices.iter().map(|m| m.uuid).collect();
    let removed_live: Vec<Uuid> = removed_set
        .iter()
        .copied()
        .filter(|u| !dormant_set.contains(u))
        .collect();
    assert_eq!(removed_live, vec![s_split]);
    for d in &dormant_uuids {
        assert!(removed_set.contains(d));
        assert_eq!(
            log.any_segment_reads(d),
            0,
            "dormant segment {d} must not be opened during steady-state split"
        );
    }
    // Write phase must hold ONLY `s_split`.
    let expected_live: HashSet<Uuid> = [s_split].into_iter().collect();
    let snaps = progress.snapshots();
    assert!(!snaps.is_empty());
    for (stage, live) in &snaps {
        assert_eq!(
            live, &expected_live,
            "steady-state split stage '{stage}' must retain only S_split"
        );
    }
}

#[tokio::test]
async fn test_h1_legacy_4bit_pq_merge_1_succeeds_and_error_ordering() {
    let test_dir = copy_test_data_to_tmp("v0.24.1/legacy_ivf_pq_4bit_unpacked_appended").unwrap();
    let mut dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(segments.len(), 2);
    let seg_refs: Vec<&IndexMetadata> = segments.iter().collect();

    // 1) merge(1) with NO unindexed rows MUST succeed (unmerged unreadable base is not rewritten).
    let merged_one = merge_indices_with_unindexed_frags(
        Arc::new(dataset.clone()),
        &seg_refs,
        &[],
        &OptimizeOptions::merge(1),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(merged_one.removed_indices.len(), 1);
    assert_eq!(merged_one.removed_indices[0].uuid, segments[1].uuid);

    // 2) merge(2) with NO unindexed rows MUST fail (unreadable base is an actual merge source).
    let err = merge_indices_with_unindexed_frags(
        Arc::new(dataset.clone()),
        &seg_refs,
        &[],
        &OptimizeOptions::merge(2),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, Error::NotSupported { .. }),
        "expected NotSupported on merge(2), got {err:?}"
    );

    // 3) Adding new unindexed rows: append() and merge(1) MUST fail on unreadable prefix.
    let schema = Arc::new(arrow_schema::Schema::from(dataset.schema()));
    let new_vectors = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..64 * 16).map(|i| (i % 7) as f32 * 0.1)),
        16,
    )
    .unwrap();
    let new_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(arrow_array::Int64Array::from_iter_values(576..640)),
            Arc::new(new_vectors),
        ],
    )
    .unwrap();
    dataset
        .append(RecordBatchIterator::new([Ok(new_batch)], schema), None)
        .await
        .unwrap();
    let unindexed_frag = dataset.manifest.fragments.last().unwrap().clone();
    let segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let seg_refs: Vec<&IndexMetadata> = segments.iter().collect();

    for opts in [OptimizeOptions::append(), OptimizeOptions::merge(1)] {
        let err = merge_indices_with_unindexed_frags(
            Arc::new(dataset.clone()),
            &seg_refs,
            std::slice::from_ref(&unindexed_frag),
            &opts,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }),
            "expected NotSupported with new rows for {opts:?}, got {err:?}"
        );
    }

    // 4) Error ordering: query incompatibility on a later segment beats
    //    legacy readability error on segment 0.
    let cosine_params = VectorIndexParams::ivf_flat(2, MetricType::Cosine);
    let cosine_seg =
        CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &cosine_params)
            .name("vector_idx".to_string())
            .replace(true)
            .fragments(vec![unindexed_frag.id as u32])
            .execute_uncommitted()
            .await
            .unwrap();
    // Append another unindexed fragment so `!unindexed.is_empty()` triggers both
    // query-compatibility validation and legacy-readability deferral.
    let extra_schema = Arc::new(arrow_schema::Schema::from(dataset.schema()));
    let extra_vectors = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..64 * 16).map(|i| (i % 11) as f32 * 0.1)),
        16,
    )
    .unwrap();
    let extra_batch = RecordBatch::try_new(
        extra_schema.clone(),
        vec![
            Arc::new(arrow_array::Int64Array::from_iter_values(640..704)),
            Arc::new(extra_vectors),
        ],
    )
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(extra_batch)], extra_schema),
            None,
        )
        .await
        .unwrap();
    let extra_unindexed = dataset.manifest.fragments.last().unwrap().clone();

    // Persist incompatible cosine segment directly into manifest bypassing commit check.
    let mut all_with_cosine = dataset.load_indices().await.unwrap().as_ref().clone();
    all_with_cosine.push(cosine_seg);
    crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, all_with_cosine).await;

    let segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(segments.len(), 3);
    let seg_refs: Vec<&IndexMetadata> = segments.iter().collect();
    for opts in [OptimizeOptions::append(), OptimizeOptions::merge(1)] {
        let err = merge_indices_with_unindexed_frags(
            Arc::new(dataset.clone()),
            &seg_refs,
            std::slice::from_ref(&extra_unindexed),
            &opts,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::Index { .. }) && err.to_string().contains("has metric"),
            "query incompatibility on segment 2 must beat legacy readability on segment 0 for {opts:?}, got {err:?}"
        );
    }
}

#[tokio::test]
async fn test_h1_retained_prefix_validates_auxiliary_identity_domain() {
    let test_dir = TempStrDir::default();
    let uri = test_dir.as_str();
    let (mut dataset, live_uuids, _dormant, unindexed_frag) =
        build_multi_segment_rq_dataset(uri, 32, 64, 3, 0, 2, None).await;

    // 1) Contradictory identity domain: mark all segments as row-address domain
    //    (`VECTOR_ROW_ADDR_DOMAIN_VERSION`) so manifest-level domain consistency
    //    passes, while segment 0's `auxiliary.idx` stores `_rowid` (written under v2).
    let aux_path = dataset
        .indices_dir()
        .join(live_uuids[0].to_string())
        .join(INDEX_AUXILIARY_FILE_NAME);
    let mut v4_metas = dataset.load_indices().await.unwrap().as_ref().clone();
    for meta in &mut v4_metas {
        meta.index_version = lance_index::VECTOR_ROW_ADDR_DOMAIN_VERSION as i32;
    }
    crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, v4_metas).await;

    let ds_contradictory = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(Arc::new(Session::new(0, 0, Default::default()))),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let segments = ds_contradictory
        .load_indices_by_name("vector_idx")
        .await
        .unwrap();
    let seg_refs: Vec<&IndexMetadata> = segments.iter().collect();
    for opts in [OptimizeOptions::append(), OptimizeOptions::merge(1)] {
        let err = merge_indices_with_unindexed_frags(
            ds_contradictory.clone(),
            &seg_refs,
            std::slice::from_ref(&unindexed_frag),
            &opts,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::Index { .. }) && err.to_string().contains("row-address"),
            "expected identity domain mismatch error on retained prefix for {opts:?}, got {err:?}"
        );
    }

    // Restore v2 metadata before testing missing auxiliary.idx so identity-domain
    // does not mask the missing-file check.
    let mut v2_metas = dataset.load_indices().await.unwrap().as_ref().clone();
    for meta in &mut v2_metas {
        meta.index_version = 2;
    }
    crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, v2_metas).await;

    // 2) Delete segment 0's `auxiliary.idx`: retained prefix in both append() and merge(1).
    dataset.table_state.storage.delete(&aux_path).await.unwrap();

    let ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(Arc::new(Session::new(0, 0, Default::default()))),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let segments = ds.load_indices_by_name("vector_idx").await.unwrap();
    let seg_refs: Vec<&IndexMetadata> = segments.iter().collect();

    for opts in [OptimizeOptions::append(), OptimizeOptions::merge(1)] {
        let err = merge_indices_with_unindexed_frags(
            ds.clone(),
            &seg_refs,
            std::slice::from_ref(&unindexed_frag),
            &opts,
        )
        .await
        .unwrap_err();
        assert!(
            err.is_not_found() || err.to_string().contains(INDEX_AUXILIARY_FILE_NAME),
            "expected missing auxiliary.idx error for {opts:?}, got {err:?}"
        );
    }
}

#[tokio::test]
async fn test_h1_without_admission_nonzero_cache_cold_warm_and_release() {
    // Part 1: Modern IVF_RQ Branch A (`retrain()`) fallback with non-empty
    // mismatched `VectorIndexDetails` (manifest declares Cosine while on-disk
    // segment is L2 -> skips `infer_missing_vector_details`, forces Branch A
    // `without_admission` full open!) under a NON-ZERO 64 MiB index cache:
    // verify reference segment genuinely performs full auxiliary load (>4 KiB),
    // prefix segment is untouched, 0 entries admitted to index_cache, AND handle
    // is released (`loaded_store().is_none()`) before write stages!
    let rq_dir = TempStrDir::default();
    let rq_uri = rq_dir.as_str();
    let (mut rq_ds, rq_live, _dormant, rq_unindexed) =
        build_multi_segment_rq_dataset(rq_uri, 64, 128, 2, 0, 2, None).await;
    let mismatched_details = Arc::new(crate::index::vector::details::vector_index_details(
        &VectorIndexParams::with_ivf_rq_params(
            MetricType::Cosine,
            IvfBuildParams::new(2),
            RQBuildParams::with_rotation_type(5, RQRotationType::Fast),
        ),
        None,
    ));
    let mut mismatched_indices = rq_ds.load_indices().await.unwrap().as_ref().clone();
    for meta in &mut mismatched_indices {
        meta.index_details = Some(mismatched_details.clone());
    }
    crate::index::frag_reuse_reader::tests::persist_fixture(&mut rq_ds, mismatched_indices).await;
    drop(rq_ds);

    let log = Arc::new(ReadLog::default());
    let cached_rq_ds = Arc::new(
        open_tracked_dataset(rq_uri, log.clone(), 64 * 1024 * 1024, 16 * 1024 * 1024).await,
    );
    let rq_segs = cached_rq_ds
        .load_indices_by_name("vector_idx")
        .await
        .unwrap();
    let rq_refs: Vec<&IndexMetadata> = rq_segs.iter().collect();
    let progress = WritePhaseLivenessProgress::new(cached_rq_ds.as_ref(), rq_live.clone());
    let mut retrain_opts = OptimizeOptions::retrain();
    retrain_opts.progress = progress.clone();
    let cache_size_before = cached_rq_ds.index_cache.size().await;
    log.clear();
    let res = merge_indices_with_unindexed_frags(
        cached_rq_ds.clone(),
        &rq_refs,
        std::slice::from_ref(&rq_unindexed),
        &retrain_opts,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(res.removed_indices.len(), 2);
    // Scoped non-vacuity check: fallback genuinely opened the multi-bit IVF_RQ
    // reference segment (full auxiliary read > 4 KiB) while never touching
    // prefix segment 0, yet admitted 0 entries to index_cache and released the
    // handle before rebuild_vector_segment started!
    assert_eq!(
        log.any_segment_reads(&rq_live[0]),
        0,
        "Branch A IVF_RQ fallback must not touch prefix segment 0"
    );
    let (ref_aux_reads, ref_aux_bytes) = log.segment_reads(&rq_live[1], INDEX_AUXILIARY_FILE_NAME);
    assert!(
        ref_aux_reads > 0 && ref_aux_bytes > 4096,
        "Branch A IVF_RQ fallback must genuinely open reference segment auxiliary.idx (reads={ref_aux_reads}, bytes={ref_aux_bytes})"
    );
    let cache_size_after = cached_rq_ds.index_cache.size().await;
    assert_eq!(
        cache_size_after, cache_size_before,
        "Branch A IVF_RQ fallback under without_admission must not admit entries to non-zero index_cache"
    );
    let snaps = progress.snapshots();
    assert!(!snaps.is_empty());
    for (stage, live) in &snaps {
        assert!(
            live.is_empty(),
            "Branch A IVF_RQ fallback must release handle before write stage '{stage}', still live: {live:?}"
        );
    }

    // Part 2: Legacy v0.1 fixture (triggers fallback on Branch D1 merge(1) prefix
    // segment 0 AND Branch A retrain) with NON-ZERO 64 MiB cache AND ReadLog
    // to prove both cold 0-admission AND warm-cache reuse (0 store reads)!
    let legacy_dir = copy_test_data_to_tmp("v0.24.1/legacy_ivf_pq_4bit_unpacked_appended").unwrap();
    let legacy_uri = legacy_dir.path_str();
    let legacy_log = Arc::new(ReadLog::default());
    let cold_ds = Arc::new(
        open_tracked_dataset(
            &legacy_uri,
            legacy_log.clone(),
            64 * 1024 * 1024,
            16 * 1024 * 1024,
        )
        .await,
    );
    let legacy_segs = cold_ds.load_indices_by_name("vector_idx").await.unwrap();
    let legacy_refs: Vec<&IndexMetadata> = legacy_segs.iter().collect();

    // Cold cache Branch D1 (`merge(1)`): segment 0 is a legacy v0.1 prefix fallback
    // opened under `without_admission`; assert segment 0 is read on cold miss
    // yet NOT admitted to `index_cache`!
    legacy_log.clear();
    let cache_before = cold_ds.index_cache.size().await;
    let res = merge_indices_with_unindexed_frags(
        cold_ds.clone(),
        &legacy_refs,
        &[],
        &OptimizeOptions::merge(1),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(res.removed_indices.len(), 1);
    assert!(
        legacy_log.any_segment_reads(&legacy_segs[0].uuid) > 0,
        "cold legacy prefix fallback must read segment 0 from store"
    );
    let legacy_key_0 =
        crate::index::loading::LegacyVectorIndexCacheKey::new(&legacy_segs[0].uuid, None);
    assert!(
        cold_ds
            .index_cache
            .get_with_key(&legacy_key_0)
            .await
            .is_none(),
        "throwaway prefix fallback must not admit segment 0 into non-zero index_cache (before={cache_before}, after={})",
        cold_ds.index_cache.size().await
    );

    // Cold cache Branch A (`retrain()`): reference segment is legacy v0.1 fallback
    // opened under `without_admission`; assert 0 legacy index entries admitted!
    let cold_ds2 = Arc::new(
        DatasetBuilder::from_uri(&legacy_uri)
            .with_read_params(ReadParams {
                session: Some(Arc::new(Session::new(
                    64 * 1024 * 1024,
                    16 * 1024 * 1024,
                    Default::default(),
                ))),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let legacy_segs2 = cold_ds2.load_indices_by_name("vector_idx").await.unwrap();
    let legacy_refs2: Vec<&IndexMetadata> = legacy_segs2.iter().collect();
    let _ = merge_indices_with_unindexed_frags(
        cold_ds2.clone(),
        &legacy_refs2,
        &[],
        &OptimizeOptions::retrain(),
    )
    .await
    .unwrap()
    .unwrap();
    let legacy_key_1 =
        crate::index::loading::LegacyVectorIndexCacheKey::new(&legacy_segs2[1].uuid, None);
    assert!(
        cold_ds2
            .index_cache
            .get_with_key(&legacy_key_1)
            .await
            .is_none(),
        "throwaway retrain fallback must not admit reference segment into non-zero index_cache"
    );

    // Warm cache: pre-open segment 0 so it IS in index_cache, clear ReadLog,
    // then run merge(1) -> assert 0 store reads on segment 0 (proving actual
    // cache HIT/reuse!) AND existing warm entry remains intact!
    let _warm_handle = cold_ds
        .open_vector_index("vector", &legacy_segs[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        cold_ds
            .index_cache
            .get_with_key(&legacy_key_0)
            .await
            .is_some(),
        "warm cache precondition"
    );
    legacy_log.clear();
    let _ = merge_indices_with_unindexed_frags(
        cold_ds.clone(),
        &legacy_refs,
        &[],
        &OptimizeOptions::merge(1),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(
        legacy_log.any_segment_reads(&legacy_segs[0].uuid),
        0,
        "warm legacy prefix fallback must reuse cached entry with 0 store reads"
    );
    assert!(
        cold_ds
            .index_cache
            .get_with_key(&legacy_key_0)
            .await
            .is_some(),
        "existing warm cache entry must remain intact"
    );

    // Part 3: Modern v2 warm-session `IvfIndexStateCacheKey` + `FileMetadataCacheKey`
    // fast path: once segments are cached in a warm session, inspection in
    // `append()`, `merge(2)`, steady-state `default()`, and `rebalancing_append`
    // must hit the cached portable state with ZERO store reads on unselected segments!
    let warm_dir = TempStrDir::default();
    let warm_uri = warm_dir.as_str();
    let (setup_ds, warm_live, _warm_dormant, warm_unindexed) =
        build_multi_segment_rq_dataset(warm_uri, 32, 64, 4, 0, 2, Some(64)).await;
    drop(setup_ds);

    let warm_log = Arc::new(ReadLog::default());
    let warm_ds = Arc::new(
        open_tracked_dataset(
            warm_uri,
            warm_log.clone(),
            64 * 1024 * 1024,
            16 * 1024 * 1024,
        )
        .await,
    );
    let warm_segs = warm_ds.load_indices_by_name("vector_idx").await.unwrap();
    let warm_refs: Vec<&IndexMetadata> = warm_segs.iter().collect();
    // Pre-warm `IvfIndexStateCacheKey` + `FileMetadataCacheKey` for all 4 segments.
    for seg in &warm_segs {
        let _ = warm_ds
            .open_vector_index_from_metadata_with_purpose(
                "vector",
                seg,
                &NoOpMetricsCollector,
                OpenPurpose::Maintenance,
            )
            .await
            .unwrap();
        let store = warm_ds.storage_for_index(seg).await.unwrap();
        let idx_path = warm_ds
            .indice_files_dir(seg)
            .unwrap()
            .join(seg.uuid.to_string())
            .join(lance_index::INDEX_FILE_NAME);
        let state_key =
            IvfIndexStateCacheKey::new(&seg.uuid, &store.store_prefix, idx_path.as_ref());
        assert!(
            warm_ds.index_cache.get_with_key(&state_key).await.is_some(),
            "warm IvfIndexStateCacheKey precondition for {}",
            seg.uuid
        );
    }

    // Warm `append()`: prefix segments 0..3 must incur 0 store reads!
    warm_log.clear();
    let _ = merge_indices_with_unindexed_frags(
        warm_ds.clone(),
        &warm_refs,
        std::slice::from_ref(&warm_unindexed),
        &OptimizeOptions::append(),
    )
    .await
    .unwrap()
    .unwrap();
    for u in &warm_live[..3] {
        assert_eq!(
            warm_log.any_segment_reads(u),
            0,
            "warm-session append must reuse IvfIndexStateCacheKey with 0 store reads on prefix {u}"
        );
    }

    // Warm `merge(2)`: prefix segments 0..2 must incur 0 store reads!
    warm_log.clear();
    let _ = merge_indices_with_unindexed_frags(
        warm_ds.clone(),
        &warm_refs,
        std::slice::from_ref(&warm_unindexed),
        &OptimizeOptions::merge(2),
    )
    .await
    .unwrap()
    .unwrap();
    for u in &warm_live[..2] {
        assert_eq!(
            warm_log.any_segment_reads(u),
            0,
            "warm-session merge(2) must reuse IvfIndexStateCacheKey with 0 store reads on prefix {u}"
        );
    }

    // Warm steady-state `default()` (balanced -> NoOp): ALL 4 segments must incur 0 store reads!
    warm_log.clear();
    let _ = merge_indices_with_unindexed_frags(
        warm_ds.clone(),
        &warm_refs,
        &[],
        &OptimizeOptions::default(),
    )
    .await
    .unwrap();
    for u in &warm_live {
        assert_eq!(
            warm_log.any_segment_reads(u),
            0,
            "warm-session steady-state default() must reuse IvfIndexStateCacheKey with 0 store reads on {u}"
        );
    }
}

async fn assert_physical_planning_parity(
    dataset: &Dataset,
    expected_compat: VectorSegmentCompatibility,
    expected_rebalance: Option<SteadyStateRebalance>,
    expected_trailing: usize,
) {
    let logical = dataset
        .open_logical_vector_index_for_maintenance("vector", "vector_idx")
        .await
        .unwrap();
    let view = logical.as_ivf().unwrap();
    let ref_compat = vector_segment_compatibility(&view, "differential check").unwrap();
    let ref_rebalance = select_steady_state_rebalance(&view, ref_compat).unwrap();
    let ref_trailing = trailing_shared_model_segments(&view);
    assert_eq!(ref_compat, expected_compat);
    assert_eq!(ref_rebalance, expected_rebalance);
    assert_eq!(ref_trailing, expected_trailing);

    // Exercise the ACTUAL new H1 physical-model inspection path
    // (`inspect_vector_segment_planning_model` + `SteadyStateRebalanceAccumulator`
    // + streaming trailing-window scan) on a fresh zero-cache Dataset handle!
    let cold_ds = DatasetBuilder::from_uri(dataset.uri())
        .with_read_params(ReadParams {
            session: Some(Arc::new(Session::new(0, 0, Default::default()))),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let segs = cold_ds.load_indices_by_name("vector_idx").await.unwrap();

    let mut acc = SteadyStateRebalanceAccumulator::new();
    let mut first_model: Option<VectorSegmentModelRef> = None;
    let mut actual_compat = VectorSegmentCompatibility::SharedModel;
    let mut prev_model: Option<VectorSegmentModelRef> = None;
    let mut actual_trailing = 0usize;
    let model_budget = Arc::new(PlanningModelByteBudget::default());
    for (idx, meta) in segs.iter().enumerate() {
        let info =
            inspect_vector_segment_planning_model(&cold_ds, "vector", meta, &model_budget, None)
                .await
                .unwrap()
                .expect("modern IVF_RQ segment must use inspect_vector_segment_planning_model");
        acc.observe_parts(
            meta,
            info.model.query.index_type(),
            info.num_partitions,
            &info.partition_lengths,
        );
        let model = info.model;
        if let Some(first) = &first_model {
            validate_vector_query_summary_against_first(
                &first.query,
                idx,
                &model.query,
                "differential check",
            )
            .unwrap();
            if actual_compat == VectorSegmentCompatibility::SharedModel
                && !vector_models_match(first, &model)
            {
                actual_compat = VectorSegmentCompatibility::QueryCompatibleModelsDiffer;
            }
        } else {
            first_model = Some(model.clone());
        }
        if model.is_legacy {
            actual_trailing = 0;
            prev_model = Some(model);
        } else if let Some(prev) = &prev_model
            && !prev.is_legacy
            && vector_models_share_merge_model(prev, &model)
        {
            actual_trailing += 1;
        } else {
            actual_trailing = 1;
            prev_model = Some(model);
        }
    }
    assert_eq!(actual_compat, ref_compat);
    assert_eq!(acc.finish(actual_compat), ref_rebalance);
    assert_eq!(actual_trailing, ref_trailing);
}

#[tokio::test]
async fn test_h1_rebalance_accumulator_and_trailing_window_differential_parity() {
    const DIM: usize = 32;
    let schema = rq_schema(DIM);
    let centroids_a = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values(
            std::iter::repeat_n(0.0f32, DIM).chain(std::iter::repeat_n(1000.0f32, DIM)),
        ),
        DIM as i32,
    )
    .unwrap();
    let centroids_b = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values(
            std::iter::repeat_n(-500.0f32, DIM).chain(std::iter::repeat_n(500.0f32, DIM)),
        ),
        DIM as i32,
    )
    .unwrap();
    let params_for = |centroids: &FixedSizeListArray| {
        let ivf = IvfBuildParams::try_with_centroids(2, Arc::new(centroids.clone())).unwrap();
        VectorIndexParams::with_ivf_rq_params(
            MetricType::L2,
            ivf,
            RQBuildParams::with_rotation_type(5, RQRotationType::Fast),
        )
    };
    let make_batch = |start_id: i32, n0: usize, c0: f32, n1: usize, c1: f32| {
        let total = n0 + n1;
        let mut values = Vec::with_capacity(total * DIM);
        for r in 0..n0 {
            for c in 0..DIM {
                values.push(c0 + r as f32 * 0.005 + c as f32 * 0.001);
            }
        }
        for r in 0..n1 {
            for c in 0..DIM {
                values.push(c1 + r as f32 * 0.005 + c as f32 * 0.001);
            }
        }
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(
                    start_id..start_id + total as i32,
                )),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
                        .unwrap(),
                ),
            ],
        )
        .unwrap()
    };

    // Case 1: Shared-model BALANCED (default target=256, 200+200 per seg -> steady-state None).
    {
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(make_batch(0, 200, 0.0, 200, 1000.0))], schema.clone()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".to_string()),
            &params_for(&centroids_a),
            true,
        )
        .await
        .unwrap();
        ds.append(
            RecordBatchIterator::new([Ok(make_batch(400, 200, 0.0, 200, 1000.0))], schema.clone()),
            None,
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_physical_planning_parity(&ds, VectorSegmentCompatibility::SharedModel, None, 2)
            .await;
    }

    // Case 2: Shared-model JOIN / underfilled (partition 1 has only 8 rows across 2 segs < join threshold -> MergeAll).
    {
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(make_batch(0, 200, 0.0, 4, 1000.0))], schema.clone()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".to_string()),
            &params_for(&centroids_a),
            true,
        )
        .await
        .unwrap();
        ds.append(
            RecordBatchIterator::new([Ok(make_batch(300, 200, 0.0, 4, 1000.0))], schema.clone()),
            None,
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_physical_planning_parity(
            &ds,
            VectorSegmentCompatibility::SharedModel,
            Some(SteadyStateRebalance::MergeAll),
            2,
        )
        .await;
    }

    // Case 3: Shared-model SPLIT at real default threshold 4 * 256 = 1024 -> Segment(seg1).
    {
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(make_batch(0, 200, 0.0, 200, 1000.0))], schema.clone()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".to_string()),
            &params_for(&centroids_a),
            true,
        )
        .await
        .unwrap();
        ds.append(
            RecordBatchIterator::new(
                [Ok(make_batch(400, 1100, 0.0, 200, 1000.0))],
                schema.clone(),
            ),
            None,
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let segs = ds.load_indices_by_name("vector_idx").await.unwrap();
        assert_physical_planning_parity(
            &ds,
            VectorSegmentCompatibility::SharedModel,
            Some(SteadyStateRebalance::Segment(segs[1].uuid)),
            2,
        )
        .await;
    }

    // Case 4 & 5: Heterogeneous models + PARTIAL rebalancing trailing window
    // (2 segs model A + 2 segs model B -> trailing_shared_model_segments == 2,
    // and rebalancing_append merges ONLY the trailing 2 model-B segments!).
    {
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(make_batch(0, 200, 0.0, 200, 1000.0))], schema.clone()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".to_string()),
            &params_for(&centroids_a),
            true,
        )
        .await
        .unwrap();
        ds.append(
            RecordBatchIterator::new([Ok(make_batch(400, 200, 0.0, 200, 1000.0))], schema.clone()),
            None,
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        // Add segment 2 with distinct model B (`centroids_b`).
        ds.append(
            RecordBatchIterator::new(
                [Ok(make_batch(800, 200, -500.0, 200, 500.0))],
                schema.clone(),
            ),
            None,
        )
        .await
        .unwrap();
        let frag2 = ds.manifest.fragments.last().unwrap().id as u32;
        let seg_b0 = CreateIndexBuilder::new(
            &mut ds,
            &["vector"],
            IndexType::Vector,
            &params_for(&centroids_b),
        )
        .name("vector_idx".to_string())
        .replace(true)
        .fragments(vec![frag2])
        .execute_uncommitted()
        .await
        .unwrap();
        let txn = Transaction::new(
            ds.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![seg_b0],
                removed_indices: vec![],
            },
            None,
        );
        ds.apply_commit(txn, &Default::default(), &Default::default())
            .await
            .unwrap();

        // Trailing run length = 1 (single model-B segment at tail).
        assert_physical_planning_parity(
            &ds,
            VectorSegmentCompatibility::QueryCompatibleModelsDiffer,
            None,
            1,
        )
        .await;

        // Append another batch -> segment 3 shares model B with segment 2 -> trailing run length = 2!
        ds.append(
            RecordBatchIterator::new(
                [Ok(make_batch(1200, 200, -500.0, 200, 500.0))],
                schema.clone(),
            ),
            None,
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_physical_planning_parity(
            &ds,
            VectorSegmentCompatibility::QueryCompatibleModelsDiffer,
            None,
            2,
        )
        .await;

        // Now append an unindexed batch and run `rebalancing_append` (`enable_partition_rebalancing = true`):
        // verify it merges ONLY the 2 trailing model-B segments (NOT the 2 prefix model-A segments)
        // and never opens prefix segments' `auxiliary.idx`!
        let segs_before = ds.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(segs_before.len(), 4);
        ds.append(
            RecordBatchIterator::new(
                [Ok(make_batch(1600, 200, -500.0, 200, 500.0))],
                schema.clone(),
            ),
            None,
        )
        .await
        .unwrap();
        let unindexed = ds.manifest.fragments.last().unwrap().clone();
        drop(ds);
        let log = Arc::new(ReadLog::default());
        let tracked = Arc::new(open_tracked_dataset(dir.as_str(), log.clone(), 0, 0).await);
        let segs_now = tracked.load_indices_by_name("vector_idx").await.unwrap();
        let seg_refs: Vec<&IndexMetadata> = segs_now.iter().collect();
        let mut rebal_opts = OptimizeOptions::append();
        rebal_opts.enable_partition_rebalancing = true;
        log.clear();
        let res = merge_indices_with_unindexed_frags(
            tracked.clone(),
            &seg_refs,
            std::slice::from_ref(&unindexed),
            &rebal_opts,
        )
        .await
        .unwrap()
        .unwrap();
        let removed_ids: HashSet<Uuid> = res.removed_indices.iter().map(|m| m.uuid).collect();
        let expected_removed: HashSet<Uuid> = [segs_before[2].uuid, segs_before[3].uuid]
            .into_iter()
            .collect();
        assert_eq!(
            removed_ids, expected_removed,
            "partial rebalancing window must merge only the trailing 2 compatible segments"
        );
        let trailing_reads: Vec<(usize, u64)> = segs_before[2..]
            .iter()
            .map(|t| log.segment_reads(&t.uuid, INDEX_AUXILIARY_FILE_NAME))
            .collect();
        for (trailing, (reads, bytes)) in segs_before[2..].iter().zip(&trailing_reads) {
            assert!(
                *reads > 2 && *bytes > 0,
                "partial rebalancing must open and read merged trailing segment {} auxiliary.idx (reads={reads}, bytes={bytes})",
                trailing.uuid
            );
        }
        let min_trailing_bytes = trailing_reads.iter().map(|(_, b)| *b).min().unwrap();
        for prefix in &segs_before[..2] {
            let (prefix_reads, prefix_bytes) =
                log.segment_reads(&prefix.uuid, INDEX_AUXILIARY_FILE_NAME);
            assert!(
                prefix_reads <= 3 && prefix_bytes < min_trailing_bytes,
                "partial rebalancing must only inspect header of unselected prefix segment {} auxiliary.idx, never open its data pages (prefix reads={prefix_reads}, bytes={prefix_bytes} vs min_trailing_bytes={min_trailing_bytes})",
                prefix.uuid
            );
        }
    }
}

#[tokio::test]
async fn test_h1_maintenance_visibility_and_error_semantics_parity() {
    let test_dir = TempStrDir::default();
    let uri = test_dir.as_str();
    let (dataset, live_uuids, dormant_uuids, unindexed_frag) =
        build_multi_segment_rq_dataset(uri, 32, 64, 2, 1, 2, None).await;
    let ds = Arc::new(dataset);
    let all_indices = ds.load_indices_by_name("vector_idx").await.unwrap();
    let by_uuid: HashMap<Uuid, &IndexMetadata> = all_indices.iter().map(|m| (m.uuid, m)).collect();

    // 1) Duplicate UUID in old_indices -> exact Error::Index
    let dup = vec![by_uuid[&live_uuids[0]], by_uuid[&live_uuids[0]]];
    let err = merge_indices_with_unindexed_frags(
        ds.clone(),
        &dup,
        std::slice::from_ref(&unindexed_frag),
        &OptimizeOptions::append(),
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("does not contain requested segment"),
        "expected duplicate/missing segment error, got {err:?}"
    );

    // 2) Missing UUID -> exact Error::Index
    let mut missing_meta = (*by_uuid[&live_uuids[0]]).clone();
    missing_meta.uuid = Uuid::new_v4();
    let err = merge_indices_with_unindexed_frags(
        ds.clone(),
        &[&missing_meta],
        std::slice::from_ref(&unindexed_frag),
        &OptimizeOptions::append(),
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("does not contain requested segment"),
        "expected missing segment error, got {err:?}"
    );

    // 3) Provisional local_fragment_aliases on excluded dormant segment in mixed live+dormant
    let mut aliased_dormant = (*by_uuid[&dormant_uuids[0]]).clone();
    aliased_dormant.local_fragment_aliases.insert(1, 2);
    let mixed_with_alias = vec![by_uuid[&live_uuids[0]], &aliased_dormant];
    let err = merge_indices_with_unindexed_frags(
        ds.clone(),
        &mixed_with_alias,
        std::slice::from_ref(&unindexed_frag),
        &OptimizeOptions::append(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, Error::NotSupported { .. })
            && err.to_string().contains("provisional fragment ids"),
        "expected provisional alias error on excluded dormant segment, got {err:?}"
    );

    // 4) Pending FRI (Fragment Reuse Index) covering existing vector segments:
    //    compact fragments with `defer_index_remap: true`, append a new fragment,
    //    then verify `append()`, `merge(1)`, and `default()` all succeed with
    //    correct coverage and search recall!
    {
        let fri_dir = TempStrDir::default();
        let (mut fri_ds, _live, _dormant, _unindexed) =
            build_multi_segment_rq_dataset(fri_dir.as_str(), 32, 64, 3, 0, 2, None).await;
        // First index the extra unindexed fragment so all 4 fragments are covered,
        // then compact with deferred index remap to materialize a pending FRI.
        fri_ds
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        // Delete a slice of fragment 0 and compact with deferred index remap to
        // materialize a real pending Fragment Reuse Index (FRI).
        fri_ds.delete("id < 16").await.unwrap();
        let compact_opts = CompactionOptions {
            target_rows_per_fragment: 1024,
            defer_index_remap: true,
            ..Default::default()
        };
        let metrics = compact_files(&mut fri_ds, compact_opts, None)
            .await
            .unwrap();
        assert!(
            metrics.fragments_removed > 0,
            "compaction must compact fragments to create a pending FRI"
        );
        assert!(
            fri_ds
                .load_index_by_name(lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
                .await
                .unwrap()
                .is_some(),
            "compaction with defer_index_remap must materialize a pending FRI"
        );
        // Append one unindexed fragment while FRI is pending.
        let schema = rq_schema(32);
        let (extra_batch, _) = clustered_vector_batch(schema.clone(), 90_000, 64, 32, 250.0);
        fri_ds
            .append(
                RecordBatchIterator::new([Ok(extra_batch)], schema.clone()),
                None,
            )
            .await
            .unwrap();
        // Verify `append()` under pending FRI succeeds and indexes the new fragment.
        fri_ds
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let stats_json = fri_ds.index_statistics("vector_idx").await.unwrap();
        let stats: serde_json::Value = serde_json::from_str(&stats_json).unwrap();
        assert_eq!(
            stats["num_unindexed_rows"].as_u64(),
            Some(0),
            "append under pending FRI must leave 0 unindexed rows: {stats}"
        );
        // Append another fragment and verify `merge(1)` + `default()` under pending FRI.
        let (extra_batch2, _) = clustered_vector_batch(schema.clone(), 91_000, 64, 32, 300.0);
        fri_ds
            .append(RecordBatchIterator::new([Ok(extra_batch2)], schema), None)
            .await
            .unwrap();
        fri_ds
            .optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();
        let stats_json2 = fri_ds.index_statistics("vector_idx").await.unwrap();
        let stats2: serde_json::Value = serde_json::from_str(&stats_json2).unwrap();
        assert_eq!(
            stats2["num_unindexed_rows"].as_u64(),
            Some(0),
            "merge(1) under pending FRI must leave 0 unindexed rows: {stats2}"
        );
    }

    // 5) Definition-only vector index (created on an empty table so it stores only
    //    its definition with no files / empty fragment_bitmap):
    //    appending enough vectors and optimizing via `append()` and `default()`
    //    must train cleanly from the definition with 0 unindexed rows!
    for opts in [OptimizeOptions::append(), OptimizeOptions::default()] {
        let def_dir = TempStrDir::default();
        let schema = rq_schema(32);
        let empty_batch = RecordBatch::new_empty(schema.clone());
        let mut def_ds = Dataset::write(
            RecordBatchIterator::new([Ok(empty_batch)], schema.clone()),
            def_dir.as_str(),
            None,
        )
        .await
        .unwrap();
        let def_params = VectorIndexParams::with_ivf_rq_params(
            MetricType::L2,
            IvfBuildParams::new(16),
            RQBuildParams::with_rotation_type(1, RQRotationType::Fast),
        );
        def_ds
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_idx".to_string()),
                &def_params,
                true,
            )
            .await
            .unwrap();
        let def_segs = def_ds.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(def_segs.len(), 1);
        assert!(
            is_definition_only_segment(&def_segs[0]),
            "precondition: segment must be definition-only"
        );

        let (train_batch, _) = clustered_vector_batch(schema.clone(), 100, 128, 32, 10.0);
        def_ds
            .append(RecordBatchIterator::new([Ok(train_batch)], schema), None)
            .await
            .unwrap();
        def_ds.optimize_indices(&opts).await.unwrap();
        let after_segs = def_ds.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(after_segs.len(), 1);
        assert!(
            !is_definition_only_segment(&after_segs[0]),
            "optimize ({opts:?}) must materialize trained segment from definition-only index"
        );
        let stats_json = def_ds.index_statistics("vector_idx").await.unwrap();
        let stats: serde_json::Value = serde_json::from_str(&stats_json).unwrap();
        assert_eq!(
            stats["num_unindexed_rows"].as_u64(),
            Some(0),
            "definition-only optimize ({opts:?}) must index all rows: {stats}"
        );
    }
}

#[test]
fn test_h1_model_fingerprint_differential_parity_all_quantizers() {
    use lance_index::vector::bq::builder::RabitQuantizer;
    use lance_index::vector::flat::index::{FlatBinQuantizer, FlatQuantizer};
    use lance_index::vector::pq::ProductQuantizer;
    use lance_index::vector::quantizer::{Quantization, Quantizer};
    use lance_index::vector::sq::ScalarQuantizer;
    use lance_index::vector::v3::subindex::SubIndexType;
    use lance_linalg::distance::DistanceType;

    // Fixed-size fingerprint invariant: never retains Arrow centroid or quantizer tensors.
    assert!(
        std::mem::size_of::<VectorSegmentModelRef>() <= 128,
        "VectorSegmentModelRef must stay compact (got {} bytes)",
        std::mem::size_of::<VectorSegmentModelRef>()
    );
    assert!(
        !std::mem::needs_drop::<VectorSegmentModelRef>(),
        "VectorSegmentModelRef must own zero heap allocations"
    );

    let make_centroids = |dim: usize, offset_val: f32| {
        FixedSizeListArray::try_new_from_values(
            Float32Array::from_iter_values((0..(4 * dim)).map(|i| offset_val + i as f32 * 0.125)),
            dim as i32,
        )
        .unwrap()
    };

    let make_ref = |ty: std::any::TypeId,
                    dim: usize,
                    centroids: Option<&FixedSizeListArray>,
                    quantizer: &Quantizer| {
        let qtype = quantizer.quantization_type();
        let query = VectorQuerySummary {
            metric: DistanceType::L2,
            dimension: dim,
            sub_index_type: (SubIndexType::Flat, qtype),
            quantization_type: qtype,
        };
        VectorSegmentModelRef::from_parts(ty, 1, false, query, centroids, quantizer)
    };

    let ty_a = std::any::TypeId::of::<u32>();
    let ty_b = std::any::TypeId::of::<u64>();
    let c_1024_a = make_centroids(1024, 1.0);
    let c_1024_b = make_centroids(1024, 2.0);

    // Sliced centroids with identical logical values must hash identically.
    let doubled = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values(
            (0..(4 * 1024))
                .map(|i| 9.0 + i as f32)
                .chain((0..(4 * 1024)).map(|i| 1.0 + i as f32 * 0.125)),
        ),
        1024,
    )
    .unwrap();
    let sliced_c_1024_a = doubled.slice(4, 4);

    // 1. Flat & FlatBin + sliced centroids + missing centroids + TypeId mismatch.
    let q_flat_a = Quantizer::Flat(FlatQuantizer::new(1024, DistanceType::L2));
    let q_flat_b = Quantizer::Flat(FlatQuantizer::new(512, DistanceType::L2));
    let q_bin = Quantizer::FlatBin(FlatBinQuantizer::new(1024, DistanceType::Hamming));
    let r_flat_1 = make_ref(ty_a, 1024, Some(&c_1024_a), &q_flat_a);
    let r_flat_sliced = make_ref(ty_a, 1024, Some(&sliced_c_1024_a), &q_flat_a);
    let r_flat_diff_c = make_ref(ty_a, 1024, Some(&c_1024_b), &q_flat_a);
    let r_flat_none_c = make_ref(ty_a, 1024, None, &q_flat_a);
    let r_flat_diff_ty = make_ref(ty_b, 1024, Some(&c_1024_a), &q_flat_a);
    let r_flat_diff_dim = make_ref(ty_a, 512, Some(&c_1024_a), &q_flat_b);
    let r_bin = make_ref(ty_a, 1024, Some(&c_1024_a), &q_bin);

    assert!(vector_models_match(&r_flat_1, &r_flat_sliced));
    assert!(!vector_models_match(&r_flat_1, &r_flat_diff_c));
    assert!(!vector_models_match(&r_flat_1, &r_flat_none_c));
    assert!(!vector_models_match(&r_flat_1, &r_flat_diff_ty));
    assert!(!vector_models_match(&r_flat_1, &r_flat_diff_dim));
    assert!(!vector_models_match(&r_flat_1, &r_bin));

    // 2. ProductQuantizer: codebook equality & single-element perturbation.
    let cb_a = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..(256 * 16)).map(|i| i as f32 * 0.01)),
        16,
    )
    .unwrap();
    let mut cb_b_vals: Vec<f32> = (0..(256 * 16)).map(|i| i as f32 * 0.01).collect();
    cb_b_vals[123] += 1.0;
    let cb_b = FixedSizeListArray::try_new_from_values(Float32Array::from(cb_b_vals), 16).unwrap();
    let q_pq_a = Quantizer::Product(ProductQuantizer::new(4, 8, 16, cb_a, DistanceType::L2));
    let q_pq_b = Quantizer::Product(ProductQuantizer::new(4, 8, 16, cb_b, DistanceType::L2));
    let c_16 = make_centroids(16, 0.5);
    assert!(vector_models_match(
        &make_ref(ty_a, 16, Some(&c_16), &q_pq_a),
        &make_ref(ty_a, 16, Some(&c_16), &q_pq_a),
    ));
    assert!(!vector_models_match(
        &make_ref(ty_a, 16, Some(&c_16), &q_pq_a),
        &make_ref(ty_a, 16, Some(&c_16), &q_pq_b),
    ));

    // 3. ScalarQuantizer: preserves Rust f64 equality (-0.0 == +0.0) and detects bound change.
    let q_sq_pos = Quantizer::Scalar(ScalarQuantizer::with_bounds(8, 16, 0.0..1.0));
    let q_sq_neg = Quantizer::Scalar(ScalarQuantizer::with_bounds(8, 16, -0.0..1.0));
    let q_sq_diff = Quantizer::Scalar(ScalarQuantizer::with_bounds(8, 16, 0.0..2.0));
    assert!(vector_models_match(
        &make_ref(ty_a, 16, Some(&c_16), &q_sq_pos),
        &make_ref(ty_a, 16, Some(&c_16), &q_sq_neg),
    ));
    assert!(!vector_models_match(
        &make_ref(ty_a, 16, Some(&c_16), &q_sq_pos),
        &make_ref(ty_a, 16, Some(&c_16), &q_sq_diff),
    ));

    // 4. RabitQuantizer (Fast and Matrix): distinct random signs / matrices do not collide.
    let rq_fast_a = RabitQuantizer::new_with_rotation::<arrow_array::types::Float32Type>(
        1,
        16,
        RQRotationType::Fast,
    );
    let rq_fast_b = RabitQuantizer::new_with_rotation::<arrow_array::types::Float32Type>(
        1,
        16,
        RQRotationType::Fast,
    );
    let rq_mat_a = RabitQuantizer::new_with_rotation::<arrow_array::types::Float32Type>(
        1,
        16,
        RQRotationType::Matrix,
    );
    let q_rq_fast_a = Quantizer::Rabit(rq_fast_a.clone());
    let q_rq_fast_b = Quantizer::Rabit(rq_fast_b.clone());
    let q_rq_mat_a = Quantizer::Rabit(rq_mat_a);
    assert!(vector_models_match(
        &make_ref(ty_a, 16, Some(&c_16), &q_rq_fast_a),
        &make_ref(ty_a, 16, Some(&c_16), &q_rq_fast_a),
    ));
    assert!(!vector_models_match(
        &make_ref(ty_a, 16, Some(&c_16), &q_rq_fast_a),
        &make_ref(ty_a, 16, Some(&c_16), &q_rq_mat_a),
    ));
    if rq_fast_a.metadata(None).fast_rotation_signs != rq_fast_b.metadata(None).fast_rotation_signs
    {
        assert!(!vector_models_match(
            &make_ref(ty_a, 16, Some(&c_16), &q_rq_fast_a),
            &make_ref(ty_a, 16, Some(&c_16), &q_rq_fast_b),
        ));
    }
}

#[tokio::test]
async fn test_h1_high_dim_concurrent_planning_bounds_model_bytes_with_slow_segment_0() {
    const DIM: usize = 1024;
    const NUM_PARTITIONS: usize = 64;
    const NUM_SEGS: usize = 6;
    let schema = rq_schema(DIM);

    let centroids_a = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..(NUM_PARTITIONS * DIM)).map(|i| {
            let p = i / DIM;
            let d = i % DIM;
            (p as f32) * 0.5 + (d as f32) * 0.001
        })),
        DIM as i32,
    )
    .unwrap();
    let centroids_b = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..(NUM_PARTITIONS * DIM)).map(|i| {
            let p = i / DIM;
            let d = i % DIM;
            -5.0 + (p as f32) * 0.5 + (d as f32) * 0.001
        })),
        DIM as i32,
    )
    .unwrap();

    let params_for = |centroids: &FixedSizeListArray| {
        let ivf = IvfBuildParams::try_with_centroids(NUM_PARTITIONS, Arc::new(centroids.clone()))
            .unwrap();
        VectorIndexParams::with_ivf_rq_params(
            MetricType::L2,
            ivf,
            RQBuildParams::with_rotation_type(1, RQRotationType::Fast),
        )
    };
    let make_batch = |start_id: i32, shift: f32| {
        let n = 128usize;
        let mut values = Vec::with_capacity(n * DIM);
        for r in 0..n {
            let p = r % NUM_PARTITIONS;
            for d in 0..DIM {
                values.push(shift + (p as f32) * 0.5 + (d as f32) * 0.001 + (r as f32) * 1e-4);
            }
        }
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(start_id..start_id + n as i32)),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
                        .unwrap(),
                ),
            ],
        )
        .unwrap()
    };

    let dir = TempStrDir::default();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(make_batch(0, 0.0))], schema.clone()),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vector_idx".to_string()),
        &params_for(&centroids_a),
        true,
    )
    .await
    .unwrap();
    for seg_i in 1..4 {
        ds.append(
            RecordBatchIterator::new([Ok(make_batch(seg_i * 1000, 0.0))], schema.clone()),
            None,
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    // Add 2 trailing heterogeneous model-B segments (total 6 segments).
    ds.append(
        RecordBatchIterator::new([Ok(make_batch(4000, -5.0))], schema.clone()),
        None,
    )
    .await
    .unwrap();
    let frag4 = ds.manifest.fragments.last().unwrap().id as u32;
    let seg_b0 = CreateIndexBuilder::new(
        &mut ds,
        &["vector"],
        IndexType::Vector,
        &params_for(&centroids_b),
    )
    .name("vector_idx".to_string())
    .replace(true)
    .fragments(vec![frag4])
    .execute_uncommitted()
    .await
    .unwrap();
    let txn = Transaction::new(
        ds.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![seg_b0],
            removed_indices: vec![],
        },
        None,
    );
    ds.apply_commit(txn, &Default::default(), &Default::default())
        .await
        .unwrap();
    ds.append(
        RecordBatchIterator::new([Ok(make_batch(5000, -5.0))], schema.clone()),
        None,
    )
    .await
    .unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    // Verify bounded concurrent model bytes under `.buffered(8)` even when segment 0 stalls
    // and segments 1..5 all complete ahead of it!
    // Each segment's centroids are 64 * 1024 * 4 = 256 KiB -> estimated_model_bytes ~= 516 KiB.
    // A 600 KiB budget forces at most 1 segment to hold raw+decoded model bytes at once.
    let cold_ds = Arc::new(
        DatasetBuilder::from_uri(dir.as_str())
            .with_read_params(ReadParams {
                session: Some(Arc::new(Session::new(0, 0, Default::default()))),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let segs = cold_ds.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(segs.len(), NUM_SEGS);

    let tight_budget = Arc::new(PlanningModelByteBudget::new(600 * 1024));
    let mut plan_stream = stream::iter((0..segs.len()).map(|idx| {
        let ds = cold_ds.clone();
        let meta = segs[idx].clone();
        let budget = tight_budget.clone();
        async move {
            let info =
                inspect_vector_segment_planning_model(ds.as_ref(), "vector", &meta, &budget, None)
                    .await?
                    .expect("modern dim=1024 IVF_RQ segment must use planning inspection");
            if idx == 0 {
                // Stall segment 0 AFTER its budget guard has already been released,
                // forcing segments 1..5 to complete and sit in `.buffered(8)` ahead of it.
                tokio::time::sleep(std::time::Duration::from_millis(80)).await;
            }
            Ok::<_, Error>((idx, info))
        }
    }))
    .buffered(8);

    let mut models = Vec::with_capacity(NUM_SEGS);
    while let Some(item) = plan_stream.next().await {
        let (idx, info) = item.unwrap();
        assert_eq!(idx, models.len(), "ordered consumption must be preserved");
        assert_eq!(info.model.query.dimension, DIM);
        models.push(info.model);
    }

    // Peak in-flight model bytes must be bounded to <= 1 segment (~520 KiB), NOT 6x (~3.1 MiB).
    let peak = tight_budget.peak_in_flight_bytes();
    assert!(
        peak > 500 * 1024 && peak < 800 * 1024,
        "expected peak_in_flight_bytes bounded to single dim=1024 segment (~520 KiB), got {peak} bytes"
    );
    // Segments 0..4 share model A; segments 4..6 share model B.
    for i in 1..4 {
        assert!(vector_models_match(&models[0], &models[i]));
    }
    assert!(!vector_models_match(&models[0], &models[4]));
    assert!(vector_models_match(&models[4], &models[5]));

    // End-to-end check on dim=1024: default optimize appends on hetero, and
    // rebalancing_append merges ONLY the trailing 2 model-B segments.
    ds.append(
        RecordBatchIterator::new([Ok(make_batch(6000, -5.0))], schema.clone()),
        None,
    )
    .await
    .unwrap();
    ds.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let after_default = ds.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(
        after_default.len(),
        NUM_SEGS + 1,
        "default hetero optimize on dim=1024 must append without merging prefix segments"
    );

    ds.append(
        RecordBatchIterator::new([Ok(make_batch(7000, -5.0))], schema),
        None,
    )
    .await
    .unwrap();
    let mut rebal_opts = OptimizeOptions::append();
    rebal_opts.enable_partition_rebalancing = true;
    ds.optimize_indices(&rebal_opts).await.unwrap();
    let after_rebal = ds.load_indices_by_name("vector_idx").await.unwrap();
    // 4 model-A prefix segments preserved + 3 model-B trailing segments merged into 1 = 5 segments.
    assert_eq!(
        after_rebal.len(),
        5,
        "rebalancing_append on dim=1024 must merge only the trailing compatible model-B segments"
    );
}

#[derive(Debug, Default)]
struct PersistentTierCacheBackend {
    ram: Mutex<HashMap<lance_core::cache::InternalCacheKey, lance_core::cache::CacheEntry>>,
    disk: Mutex<HashMap<lance_core::cache::InternalCacheKey, (&'static str, bytes::Bytes)>>,
    disk_deserializations_by_type: Mutex<HashMap<&'static str, usize>>,
    resident_lookups: std::sync::atomic::AtomicUsize,
}

impl PersistentTierCacheBackend {
    fn evict_ram(&self) {
        self.ram.lock().unwrap().clear();
    }

    fn disk_entries_for_type(&self, type_id: &str) -> usize {
        self.disk
            .lock()
            .unwrap()
            .values()
            .filter(|(ty, _)| *ty == type_id)
            .count()
    }

    fn disk_deserializations_for_type(&self, type_id: &str) -> usize {
        self.disk_deserializations_by_type
            .lock()
            .unwrap()
            .get(type_id)
            .copied()
            .unwrap_or(0)
    }

    fn total_disk_deserializations(&self) -> usize {
        self.disk_deserializations_by_type
            .lock()
            .unwrap()
            .values()
            .sum()
    }

    fn reset_counters(&self) {
        self.disk_deserializations_by_type.lock().unwrap().clear();
        self.resident_lookups
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    fn resident_lookups(&self) -> usize {
        self.resident_lookups
            .load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[lance_derive::async_trait]
impl lance_core::cache::CacheBackend for PersistentTierCacheBackend {
    async fn get_resident(
        &self,
        key: &lance_core::cache::InternalCacheKey,
    ) -> Option<lance_core::cache::CacheEntry> {
        self.resident_lookups
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.ram.lock().unwrap().get(key).cloned()
    }

    async fn peek_resident(&self, key: &lance_core::cache::InternalCacheKey) -> bool {
        self.ram.lock().unwrap().contains_key(key)
    }

    async fn peek_tier(
        &self,
        key: &lance_core::cache::InternalCacheKey,
    ) -> lance_core::cache::CacheTier {
        if self.ram.lock().unwrap().contains_key(key) {
            lance_core::cache::CacheTier::Resident
        } else if self.disk.lock().unwrap().contains_key(key) {
            lance_core::cache::CacheTier::Local
        } else {
            lance_core::cache::CacheTier::Absent
        }
    }

    async fn get(
        &self,
        key: &lance_core::cache::InternalCacheKey,
        codec: Option<lance_core::cache::CacheCodec>,
    ) -> Option<lance_core::cache::CacheEntry> {
        if let Some(hit) = self.ram.lock().unwrap().get(key).cloned() {
            return Some(hit);
        }
        let (_, disk_bytes) = self.disk.lock().unwrap().get(key).cloned()?;
        let codec = codec?;
        *self
            .disk_deserializations_by_type
            .lock()
            .unwrap()
            .entry(codec.type_id())
            .or_insert(0) += 1;
        match codec.deserialize(&disk_bytes) {
            lance_core::cache::CacheDecode::Hit(entry) => {
                self.ram.lock().unwrap().insert(*key, entry.clone());
                Some(entry)
            }
            lance_core::cache::CacheDecode::Miss(_) => None,
        }
    }

    async fn insert(
        &self,
        key: &lance_core::cache::InternalCacheKey,
        entry: lance_core::cache::CacheEntry,
        _size_bytes: usize,
        codec: Option<lance_core::cache::CacheCodec>,
    ) {
        self.ram.lock().unwrap().insert(*key, entry.clone());
        if let Some(codec) = codec {
            let mut buf = Vec::new();
            if codec.serialize(&entry, &mut buf).is_ok() {
                self.disk
                    .lock()
                    .unwrap()
                    .insert(*key, (codec.type_id(), bytes::Bytes::from(buf)));
            }
        }
    }

    async fn get_or_insert<'a>(
        &self,
        key: &lance_core::cache::InternalCacheKey,
        loader: lance_core::cache::CacheLoader<'a>,
        codec: Option<lance_core::cache::CacheCodec>,
    ) -> Result<(lance_core::cache::CacheEntry, bool)> {
        if let Some(hit) = self.get(key, codec).await {
            return Ok((hit, true));
        }
        let (entry, size) = loader.await?;
        self.insert(key, entry.clone(), size, codec).await;
        Ok((entry, false))
    }

    async fn clear(&self) {
        self.ram.lock().unwrap().clear();
        self.disk.lock().unwrap().clear();
    }

    async fn num_entries(&self) -> usize {
        self.ram.lock().unwrap().len()
    }

    async fn size_bytes(&self) -> usize {
        self.ram.lock().unwrap().len()
    }
}

#[tokio::test]
async fn test_h1_persistent_cache_cold_ram_uses_bounded_planning_with_delayed_aux_reads() {
    const DIM: usize = 1024;
    const NUM_PARTITIONS: usize = 64;
    const NUM_SEGS: usize = 4;
    let schema = rq_schema(DIM);

    let centroids_a = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..(NUM_PARTITIONS * DIM)).map(|i| {
            let p = i / DIM;
            let d = i % DIM;
            (p as f32) * 0.5 + (d as f32) * 0.001
        })),
        DIM as i32,
    )
    .unwrap();
    let centroids_b = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..(NUM_PARTITIONS * DIM)).map(|i| {
            let p = i / DIM;
            let d = i % DIM;
            -5.0 + (p as f32) * 0.5 + (d as f32) * 0.001
        })),
        DIM as i32,
    )
    .unwrap();
    let params_for = |centroids: &FixedSizeListArray| {
        let ivf = IvfBuildParams::try_with_centroids(NUM_PARTITIONS, Arc::new(centroids.clone()))
            .unwrap();
        VectorIndexParams::with_ivf_rq_params(
            MetricType::L2,
            ivf,
            RQBuildParams::with_rotation_type(1, RQRotationType::Fast),
        )
    };
    let make_batch = |start_id: i32, shift: f32| {
        let n = 128usize;
        let mut values = Vec::with_capacity(n * DIM);
        for r in 0..n {
            let p = r % NUM_PARTITIONS;
            for d in 0..DIM {
                values.push(shift + (p as f32) * 0.5 + (d as f32) * 0.001 + (r as f32) * 1e-4);
            }
        }
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(start_id..start_id + n as i32)),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
                        .unwrap(),
                ),
            ],
        )
        .unwrap()
    };

    // Build 4-segment heterogeneous dim=1024 IVF_RQ dataset (2 model-A + 2 model-B).
    let dir = TempStrDir::default();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(make_batch(0, 0.0))], schema.clone()),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vector_idx".to_string()),
        &params_for(&centroids_a),
        true,
    )
    .await
    .unwrap();
    ds.append(
        RecordBatchIterator::new([Ok(make_batch(1000, 0.0))], schema.clone()),
        None,
    )
    .await
    .unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    ds.append(
        RecordBatchIterator::new([Ok(make_batch(2000, -5.0))], schema.clone()),
        None,
    )
    .await
    .unwrap();
    let frag2 = ds.manifest.fragments.last().unwrap().id as u32;
    let seg_b0 = CreateIndexBuilder::new(
        &mut ds,
        &["vector"],
        IndexType::Vector,
        &params_for(&centroids_b),
    )
    .name("vector_idx".to_string())
    .replace(true)
    .fragments(vec![frag2])
    .execute_uncommitted()
    .await
    .unwrap();
    let txn = Transaction::new(
        ds.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![seg_b0],
            removed_indices: vec![],
        },
        None,
    );
    ds.apply_commit(txn, &Default::default(), &Default::default())
        .await
        .unwrap();
    ds.append(
        RecordBatchIterator::new([Ok(make_batch(3000, -5.0))], schema.clone()),
        None,
    )
    .await
    .unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    // Open dataset with a persistent tiered index cache backend and delayed auxiliary.idx reads.
    let backend = Arc::new(PersistentTierCacheBackend::default());
    let session = Arc::new(Session::with_cache_backends(
        CacheSpec::Backend(backend.clone()),
        CacheSpec::Size(0),
        Default::default(),
    ));
    let log = Arc::new(ReadLog::default());
    let store_params = StorageParams {
        backend_wrappers: vec![Arc::new(DelayedAuxReadLogWrapper {
            log: log.clone(),
            aux_delay: std::time::Duration::from_millis(40),
        })],
        ..Default::default()
    };
    let tiered_ds = Arc::new(
        DatasetBuilder::from_uri(dir.as_str())
            .with_read_params(ReadParams {
                session: Some(session.clone()),
                store_params: Some(store_params.clone()),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let segs = tiered_ds.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(segs.len(), NUM_SEGS);

    let ivf_state_type_id = <IvfIndexStateCacheKey<'_> as lance_core::cache::CacheKey>::codec()
        .expect("IvfIndexStateCacheKey must define a persistent codec")
        .type_id();

    // Seed both RAM and persistent disk tier with real serialized IvfIndexState entries.
    for seg in &segs {
        let _ = tiered_ds
            .open_vector_index("vector", &seg.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
    }
    assert_eq!(
        backend.disk_entries_for_type(ivf_state_type_id),
        NUM_SEGS,
        "persistent disk tier must contain serialized IvfIndexState for all {NUM_SEGS} segments"
    );

    // Evict RAM while keeping the persistent disk tier warm (cold RAM, warm disk).
    backend.evict_ram();
    backend.reset_counters();
    log.clear();

    for seg in &segs {
        let store = tiered_ds.storage_for_index(seg).await.unwrap();
        let idx_path = tiered_ds
            .indice_files_dir(seg)
            .unwrap()
            .join(seg.uuid.to_string())
            .join(INDEX_FILE_NAME);
        let state_key =
            IvfIndexStateCacheKey::new(&seg.uuid, &store.store_prefix, idx_path.as_ref());
        assert!(
            !tiered_ds
                .index_cache
                .peek_resident_with_key(&state_key)
                .await,
            "RAM must be cold before planning"
        );
        assert_eq!(
            tiered_ds.index_cache.peek_tier_with_key(&state_key).await,
            lance_core::cache::CacheTier::Local,
            "persistent disk tier must be warm before planning"
        );
    }

    // 1. Concurrent query-summary inspection with delayed auxiliary reads must NOT
    //    deserialize full IVF tensors from the persistent disk tier.
    let summaries: Vec<_> = stream::iter(segs.iter().cloned().map(|meta| {
        let ds = tiered_ds.clone();
        async move {
            inspect_vector_segment_query_summary(ds.as_ref(), "vector", &meta, true, None, None)
                .await
        }
    }))
    .buffered(8)
    .try_collect()
    .await
    .unwrap();
    assert_eq!(summaries.len(), NUM_SEGS);
    for s in &summaries {
        assert_eq!(s.as_ref().unwrap().dimension, DIM);
    }
    assert_eq!(
        backend.total_disk_deserializations(),
        0,
        "query-summary planning shortcut must not deserialize persistent disk cache entries"
    );
    assert!(
        backend.resident_lookups() >= NUM_SEGS,
        "query-summary planning must check RAM-resident entries via get_resident_with_key"
    );

    // 2. Concurrent planning-model inspection with delayed auxiliary reads must route
    //    cold-RAM persistent entries through `PlanningModelByteBudget` (0 disk deserializations).
    backend.reset_counters();
    let tight_budget = Arc::new(PlanningModelByteBudget::new(600 * 1024));
    let infos: Vec<_> = stream::iter(segs.iter().cloned().map(|meta| {
        let ds = tiered_ds.clone();
        let budget = tight_budget.clone();
        async move {
            inspect_vector_segment_planning_model(ds.as_ref(), "vector", &meta, &budget, None)
                .await?
                .ok_or_else(|| Error::index("expected modern planning model"))
        }
    }))
    .buffered(8)
    .try_collect()
    .await
    .unwrap();
    assert_eq!(
        backend.total_disk_deserializations(),
        0,
        "planning-model inspection must not bypass PlanningModelByteBudget via persistent disk cache"
    );
    let peak = tight_budget.peak_in_flight_bytes();
    assert!(
        peak > 500 * 1024 && peak < 800 * 1024,
        "cold-RAM persistent entries must flow through bounded inspection (~520 KiB), got {peak} bytes"
    );
    assert!(vector_models_match(&infos[0].model, &infos[1].model));
    assert!(!vector_models_match(&infos[0].model, &infos[2].model));
    assert!(vector_models_match(&infos[2].model, &infos[3].model));

    // 3a. End-to-end `rebalancing_append` with 0 unindexed frags (NoOp) must deserialize
    //     0 persistent IVF state entries across all 4 segments.
    backend.reset_counters();
    let seg_refs: Vec<&_> = segs.iter().collect();
    let mut rebal_noop_opts = OptimizeOptions::append();
    rebal_noop_opts.enable_partition_rebalancing = true;
    let noop_res =
        merge_indices_with_unindexed_frags(tiered_ds.clone(), &seg_refs, &[], &rebal_noop_opts)
            .await
            .unwrap();
    assert!(noop_res.is_none());
    assert_eq!(
        backend.disk_deserializations_for_type(ivf_state_type_id),
        0,
        "end-to-end rebalancing_append NoOp planning must trigger 0 persistent IvfIndexState deserializations"
    );

    // 3b. End-to-end steady-state `default()` (0 unindexed frags, NoOp) must deserialize
    //     0 persistent IVF state entries across all 4 segments.
    backend.evict_ram();
    backend.reset_counters();
    let default_noop_res = merge_indices_with_unindexed_frags(
        tiered_ds.clone(),
        &seg_refs,
        &[],
        &OptimizeOptions::default(),
    )
    .await
    .unwrap();
    assert!(default_noop_res.is_none());
    assert_eq!(
        backend.disk_deserializations_for_type(ivf_state_type_id),
        0,
        "end-to-end steady-state default() NoOp planning must trigger 0 persistent IvfIndexState deserializations"
    );

    // 4. End-to-end `append()` with 1 new unindexed fragment must only open the selected target
    //    segment (at most 1 IvfIndexState disk deserialization, never the unselected prefix segments).
    ds.append(
        RecordBatchIterator::new([Ok(make_batch(4000, -5.0))], schema),
        None,
    )
    .await
    .unwrap();
    let tiered_ds_v2 = Arc::new(
        DatasetBuilder::from_uri(dir.as_str())
            .with_read_params(ReadParams {
                session: Some(session),
                store_params: Some(store_params),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let segs_v2 = tiered_ds_v2
        .load_indices_by_name("vector_idx")
        .await
        .unwrap();
    let seg_refs_v2: Vec<&_> = segs_v2.iter().collect();
    let unindexed_frag = tiered_ds_v2.manifest.fragments.last().unwrap().clone();
    backend.evict_ram();
    backend.reset_counters();
    let _ = merge_indices_with_unindexed_frags(
        tiered_ds_v2.clone(),
        &seg_refs_v2,
        &[unindexed_frag],
        &OptimizeOptions::append(),
    )
    .await
    .unwrap();
    assert_eq!(
        backend.disk_deserializations_for_type(ivf_state_type_id),
        1,
        "end-to-end append() must deserialize only the 1 selected target IvfIndexState, never unselected prefix segments"
    );

    // 5. Contrast check: true RAM-resident entries STILL use the fast planning shortcut with
    //    0 persistent disk deserializations and 0 index.idx object-store reads.
    for seg in &segs_v2 {
        let _ = tiered_ds_v2
            .open_vector_index("vector", &seg.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
    }
    backend.reset_counters();
    log.clear();
    for seg in &segs_v2 {
        let summary = inspect_vector_segment_query_summary(
            tiered_ds_v2.as_ref(),
            "vector",
            seg,
            true,
            None,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(summary.dimension, DIM);
        let info = inspect_vector_segment_planning_model(
            tiered_ds_v2.as_ref(),
            "vector",
            seg,
            &tight_budget,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(info.model.query.dimension, DIM);
        let (idx_reads, _) = log.segment_reads(&seg.uuid, INDEX_FILE_NAME);
        assert_eq!(
            idx_reads, 0,
            "RAM-resident planning shortcut must incur 0 index.idx store reads for {}",
            seg.uuid
        );
    }
    assert_eq!(
        backend.total_disk_deserializations(),
        0,
        "RAM-resident shortcut must not hit persistent disk deserialization"
    );
}

#[tokio::test]
async fn test_h1_large_block_size_bypasses_small_reader_for_cold_planning() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim: i32 = 128;
    let num_partitions: usize = 16_384; // 16,384 * 128 * 4 = 8 MiB centroids per segment

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            true,
        ),
    ]));
    let make_batch = |start: i32, count: i32| {
        let ids = Int32Array::from_iter_values(start..start + count);
        let vals: Vec<f32> = (0..(count as usize * dim as usize))
            .map(|i| (((start as usize + i) % 97) as f32) * 0.01)
            .collect();
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim).unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(vectors)]).unwrap()
    };

    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(make_batch(0, 16))], schema.clone()),
        uri,
        None,
    )
    .await
    .unwrap();

    let centroid_values: Vec<f32> = (0..num_partitions * dim as usize)
        .map(|i| ((i % 251) as f32) * 0.001)
        .collect();
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(centroid_values), dim).unwrap(),
    );
    let ivf = IvfBuildParams::try_with_centroids(num_partitions, centroids).unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        MetricType::L2,
        ivf,
        RQBuildParams::with_rotation_type(1, RQRotationType::Fast),
    );
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vector_idx".into()),
        &params,
        true,
    )
    .await
    .unwrap();

    for seg_i in 1..3i32 {
        ds.append(
            RecordBatchIterator::new([Ok(make_batch(seg_i * 100, 16))], schema.clone()),
            None,
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    // Add one extra unindexed fragment for end-to-end append() check.
    ds.append(
        RecordBatchIterator::new([Ok(make_batch(300, 16))], schema.clone()),
        None,
    )
    .await
    .unwrap();

    let segs = ds.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(segs.len(), 3);
    for seg in &segs {
        let idx_size = seg.file_size_map().get(INDEX_FILE_NAME).copied().unwrap();
        assert!(
            idx_size >= 8 * 1024 * 1024,
            "expected >= 8 MiB index.idx for segment {}, got {idx_size} B",
            seg.uuid
        );
    }

    // Open with a 16 MiB block_size (> 8 MiB index.idx size), where `Storage::open`
    // would choose `SmallReader` and download the entire 8+ MiB file on first read.
    let log = Arc::new(ReadLog::default());
    let cold_session = Arc::new(Session::new(0, 0, Default::default()));
    let cold_ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_block_size(16 * 1024 * 1024)
            .with_read_params(ReadParams {
                session: Some(cold_session),
                store_params: Some(StorageParams {
                    block_size: Some(16 * 1024 * 1024),
                    backend_wrappers: vec![Arc::new(ReadLogWrapper(log.clone()))],
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );

    // 1. Cold `inspect_vector_segment_query_summary` must bypass `SmallReader` and
    //    skip the 8+ MiB centroid payload on every segment.
    log.clear();
    let budget = Arc::new(PlanningModelByteBudget::default());
    for seg in &segs {
        let summary = inspect_vector_segment_query_summary(
            cold_ds.as_ref(),
            "vector",
            seg,
            true,
            Some(&budget),
            None,
        )
        .await
        .unwrap()
        .expect("modern IVF_RQ segment must use bounded query-summary path");
        assert_eq!(summary.dimension, dim as usize);
        let (_, idx_bytes) = log.segment_reads(&seg.uuid, INDEX_FILE_NAME);
        let (_, aux_bytes) = log.segment_reads(&seg.uuid, INDEX_AUXILIARY_FILE_NAME);
        // 16,384 partitions carry ~80 KiB of IVF offset/length header varints
        // before the 8 MiB centroid tensor, so bounded header probing reads
        // < 256 KiB instead of downloading the entire >= 8 MiB `index.idx`.
        assert!(
            idx_bytes > 0 && idx_bytes < 256 * 1024,
            "query-summary with 16 MiB block_size must bypass SmallReader on 8+ MiB index.idx for {}, read {idx_bytes} B",
            seg.uuid
        );
        assert!(
            aux_bytes > 0 && aux_bytes <= 4096,
            "query-summary with 16 MiB block_size must read bounded tail on auxiliary.idx for {}, read {aux_bytes} B",
            seg.uuid
        );
    }

    // 2. RAM-resident `IvfIndexState` with cold `metadata_cache` (0 B) must also
    //    bypass `SmallReader` in `validate_cached_or_read_aux_identity_domain`.
    let warm_index_cold_meta_log = Arc::new(ReadLog::default());
    let warm_index_cold_meta_ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_block_size(16 * 1024 * 1024)
            .with_read_params(ReadParams {
                session: Some(Arc::new(Session::new(
                    64 * 1024 * 1024,
                    0,
                    Default::default(),
                ))),
                store_params: Some(StorageParams {
                    block_size: Some(16 * 1024 * 1024),
                    backend_wrappers: vec![Arc::new(ReadLogWrapper(
                        warm_index_cold_meta_log.clone(),
                    ))],
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let _ = warm_index_cold_meta_ds
        .open_vector_index("vector", &segs[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    warm_index_cold_meta_log.clear();
    let summary0 = inspect_vector_segment_query_summary(
        warm_index_cold_meta_ds.as_ref(),
        "vector",
        &segs[0],
        true,
        Some(&budget),
        None,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(summary0.dimension, dim as usize);
    let (idx0_reads, _) = warm_index_cold_meta_log.segment_reads(&segs[0].uuid, INDEX_FILE_NAME);
    let (_, aux0_bytes) =
        warm_index_cold_meta_log.segment_reads(&segs[0].uuid, INDEX_AUXILIARY_FILE_NAME);
    assert_eq!(
        idx0_reads, 0,
        "RAM-resident shortcut must issue 0 index.idx reads"
    );
    assert!(
        aux0_bytes > 0 && aux0_bytes <= 4096,
        "validate_cached_or_read_aux_identity_domain with 16 MiB block_size must read <= 4 KiB tail, read {aux0_bytes} B"
    );

    // 3. End-to-end `append()` with 16 MiB block_size must not download the 8+ MiB
    //    `index.idx` files of unselected prefix segments.
    log.clear();
    let seg_refs: Vec<&_> = segs.iter().collect();
    let unindexed_frag = cold_ds.manifest.fragments.last().unwrap().clone();
    let _ = merge_indices_with_unindexed_frags(
        cold_ds.clone(),
        &seg_refs,
        &[unindexed_frag],
        &OptimizeOptions::append(),
    )
    .await
    .unwrap();
    for unselected in &segs[..2] {
        let (_, idx_bytes) = log.segment_reads(&unselected.uuid, INDEX_FILE_NAME);
        let (_, aux_bytes) = log.segment_reads(&unselected.uuid, INDEX_AUXILIARY_FILE_NAME);
        assert!(
            idx_bytes > 0 && idx_bytes < 256 * 1024,
            "end-to-end append() with 16 MiB block_size must bypass SmallReader on unselected 8+ MiB index.idx {}, read {idx_bytes} B",
            unselected.uuid
        );
        assert!(
            aux_bytes > 0 && aux_bytes <= 4096,
            "end-to-end append() with 16 MiB block_size must keep auxiliary.idx tail bounded for {}, read {aux_bytes} B",
            unselected.uuid
        );
    }
}

#[tokio::test]
async fn test_h1_legacy_pq_in_schema_budgets_expanded_schema_and_inline_quantizer() {
    let test_dir = copy_test_data_to_tmp("v0.27.1/pq_in_schema").unwrap();
    let uri = test_dir.path_str();

    let log = Arc::new(ReadLog::default());
    let ds = Arc::new(
        DatasetBuilder::from_uri(&uri)
            .with_block_size(16 * 1024 * 1024)
            .with_read_params(ReadParams {
                session: Some(Arc::new(Session::new(0, 0, Default::default()))),
                store_params: Some(StorageParams {
                    block_size: Some(16 * 1024 * 1024),
                    backend_wrappers: vec![Arc::new(ReadLogWrapper(log.clone()))],
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );

    let segs = ds.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(segs.len(), 1);
    let seg = &segs[0];
    let aux_disk_size = std::fs::metadata(format!(
        "{}/_indices/{}/{}",
        uri, seg.uuid, INDEX_AUXILIARY_FILE_NAME
    ))
    .unwrap()
    .len();
    assert!(
        aux_disk_size > 100_000,
        "expected > 100 KiB v0.27.1/pq_in_schema auxiliary.idx, got {aux_disk_size} B"
    );

    // 1. `inspect_vector_segment_query_summary` must gate the 118 KiB expanded
    //    auxiliary schema read under `PlanningModelByteBudget` BEFORE reading it,
    //    and bypass `SmallReader` even with 16 MiB `block_size`.
    log.clear();
    let summary_budget = Arc::new(PlanningModelByteBudget::default());
    let summary = inspect_vector_segment_query_summary(
        ds.as_ref(),
        "vec",
        seg,
        true,
        Some(&summary_budget),
        None,
    )
    .await
    .unwrap()
    .expect("v0.27.1/pq_in_schema must succeed on bounded query-summary path");
    assert_eq!(
        summary.quantization_type,
        lance_index::vector::quantizer::QuantizationType::Product
    );
    let summary_peak = summary_budget.peak_in_flight_bytes();
    assert!(
        summary_peak >= 200_000,
        "expanded auxiliary.idx schema (> 100 KiB) must be budgeted before read, got peak {summary_peak} B"
    );
    let (_, summary_aux_bytes) = log.segment_reads(&seg.uuid, INDEX_AUXILIARY_FILE_NAME);
    assert!(
        summary_aux_bytes > 100_000 && summary_aux_bytes < aux_disk_size,
        "query-summary on pq_in_schema with 16 MiB block_size must use bounded range reads (skipping data pages), read {summary_aux_bytes} B vs file {aux_disk_size} B"
    );

    // 2. Concurrent `inspect_vector_segment_planning_model` calls on inline PQ must
    //    account for the expanded schema + inline PQ codebook under a tight
    //    `PlanningModelByteBudget` (serializing 8 concurrent tasks without exceeding
    //    the budget or deadlocking) and produce an exact `VectorSegmentModelRef`
    //    matching full `open_vector_index`.
    log.clear();
    let tight_budget = Arc::new(PlanningModelByteBudget::new(400 * 1024));
    let infos: Vec<_> = stream::iter((0..8).map(|_| {
        let ds = ds.clone();
        let meta = seg.clone();
        let budget = tight_budget.clone();
        async move {
            inspect_vector_segment_planning_model(ds.as_ref(), "vec", &meta, &budget, None)
                .await?
                .ok_or_else(|| Error::index("expected modern planning info for pq_in_schema"))
        }
    }))
    .buffered(8)
    .try_collect()
    .await
    .unwrap();
    assert_eq!(infos.len(), 8);
    let plan_peak = tight_budget.peak_in_flight_bytes();
    assert!(
        (300_000..=400 * 1024).contains(&plan_peak),
        "inline pq_in_schema planning must budget expanded schema + inline PQ (~354 KiB) and bound 8 concurrent tasks to <= 400 KiB, got peak {plan_peak} B"
    );

    // Exact model parity against canonical full open.
    let full_index = ds
        .open_vector_index("vec", &seg.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let full_ref = VectorSegmentModelRef::of_index(seg, full_index.as_ref());
    assert!(
        vector_models_share_merge_model(&infos[0].model, &full_ref),
        "inline pq_in_schema VectorSegmentModelRef must match canonical open_vector_index"
    );
}

#[tokio::test]
async fn test_h1_small_modern_model_file_uses_single_physical_get() {
    // Part 1: Checked-in modern v2.1 external-codebook IVF_PQ fixture
    // (`fri_straddle_pre_6610`) with 18 KiB auxiliary.idx (> 4 KiB, <= 64 KiB)
    // and default cloud 64 KiB block_size must use 1 physical GET per file.
    let fixture_dir = copy_test_data_to_tmp("fri_straddle_pre_6610/fri_straddle_dataset").unwrap();
    let fixture_uri = fixture_dir.path_str();
    let fixture_log = Arc::new(ReadLog::default());
    let fixture_ds = Arc::new(
        DatasetBuilder::from_uri(&fixture_uri)
            .with_block_size(64 * 1024)
            .with_read_params(ReadParams {
                session: Some(Arc::new(Session::new(0, 0, Default::default()))),
                store_params: Some(StorageParams {
                    block_size: Some(64 * 1024),
                    backend_wrappers: vec![Arc::new(ReadLogWrapper(fixture_log.clone()))],
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );

    let fixture_segs = fixture_ds.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(fixture_segs.len(), 2);
    let budget = Arc::new(PlanningModelByteBudget::default());

    for seg in &fixture_segs {
        let idx_disk_size = std::fs::metadata(format!(
            "{}/_indices/{}/{}",
            fixture_uri, seg.uuid, INDEX_FILE_NAME
        ))
        .unwrap()
        .len();
        let aux_disk_size = std::fs::metadata(format!(
            "{}/_indices/{}/{}",
            fixture_uri, seg.uuid, INDEX_AUXILIARY_FILE_NAME
        ))
        .unwrap()
        .len();
        assert!(
            (4096 + 1..=64 * 1024).contains(&aux_disk_size),
            "expected 4 KiB < auxiliary.idx <= 64 KiB for {}, got {aux_disk_size} B",
            seg.uuid
        );

        fixture_log.clear();
        let info =
            inspect_vector_segment_planning_model(fixture_ds.as_ref(), "vec", seg, &budget, None)
                .await
                .unwrap()
                .expect("fri_straddle_pre_6610 segment must use bounded planning path");
        let (idx_gets, idx_bytes) = fixture_log.segment_gets(&seg.uuid, INDEX_FILE_NAME);
        let (aux_gets, aux_bytes) = fixture_log.segment_gets(&seg.uuid, INDEX_AUXILIARY_FILE_NAME);
        assert_eq!(
            idx_gets, 1,
            "small index.idx ({idx_disk_size} B) with 64 KiB block_size must use 1 physical GET, got {idx_gets}"
        );
        assert_eq!(idx_bytes, idx_disk_size);
        assert_eq!(
            aux_gets, 1,
            "small external-codebook auxiliary.idx ({aux_disk_size} B) with 64 KiB block_size must use 1 physical GET, got {aux_gets}"
        );
        assert_eq!(aux_bytes, aux_disk_size);

        // Verify parity against canonical full open.
        let full_index = fixture_ds
            .open_vector_index("vec", &seg.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let full_ref = VectorSegmentModelRef::of_index(seg, full_index.as_ref());
        assert!(vector_models_share_merge_model(&info.model, &full_ref));

        fixture_log.clear();
        let summary = inspect_vector_segment_query_summary(
            fixture_ds.as_ref(),
            "vec",
            seg,
            true,
            Some(&budget),
            None,
        )
        .await
        .unwrap()
        .expect("fri_straddle_pre_6610 segment must use bounded query-summary path");
        assert_eq!(summary.dimension, 16);
        let (sum_idx_gets, _) = fixture_log.segment_gets(&seg.uuid, INDEX_FILE_NAME);
        let (sum_aux_gets, sum_aux_bytes) =
            fixture_log.segment_gets(&seg.uuid, INDEX_AUXILIARY_FILE_NAME);
        assert_eq!(sum_idx_gets, 1);
        assert_eq!(sum_aux_gets, 1);
        assert!(sum_aux_bytes <= 4096);
    }

    // Part 2: Modern external-codebook IVF_PQ dataset with populated
    // `file_size_map()` and 64 KiB block_size must incur 0 HEADs + 1 GET per
    // small model file during direct planning and end-to-end cold `default()`
    // and `rebalancing_append()` maintenance.
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim: i32 = 32;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            true,
        ),
    ]));
    let make_batch = |start: i32, count: i32| {
        let ids = Int32Array::from_iter_values(start..start + count);
        let vals: Vec<f32> = (0..(count as usize * dim as usize))
            .map(|i| (((start as usize * 17 + i * 31) % 257) as f32) * 0.01)
            .collect();
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim).unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(vectors)]).unwrap()
    };

    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(make_batch(0, 256))], schema.clone()),
        uri,
        None,
    )
    .await
    .unwrap();
    let params = VectorIndexParams::with_ivf_pq_params(
        MetricType::L2,
        IvfBuildParams::new(1),
        PQBuildParams {
            num_sub_vectors: 8,
            num_bits: 8,
            max_iters: 10,
            ..Default::default()
        },
    );
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vector_idx".into()),
        &params,
        true,
    )
    .await
    .unwrap();
    ds.append(
        RecordBatchIterator::new([Ok(make_batch(256, 32))], schema.clone()),
        None,
    )
    .await
    .unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    // Leave a 3rd unindexed fragment for end-to-end rebalancing_append().
    ds.append(
        RecordBatchIterator::new([Ok(make_batch(512, 32))], schema.clone()),
        None,
    )
    .await
    .unwrap();

    let segs = ds.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(segs.len(), 2);
    for seg in &segs {
        let idx_size = seg.file_size_map().get(INDEX_FILE_NAME).copied().unwrap();
        let aux_size = seg
            .file_size_map()
            .get(INDEX_AUXILIARY_FILE_NAME)
            .copied()
            .unwrap();
        assert!(
            idx_size <= 64 * 1024,
            "expected <= 64 KiB index.idx, got {idx_size} B"
        );
        assert!(
            (16 * 1024..=64 * 1024).contains(&aux_size),
            "expected 16 KiB <= auxiliary.idx <= 64 KiB (32 KiB PQ codebook), got {aux_size} B"
        );
    }

    let log = Arc::new(ReadLog::default());
    let cold_ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_block_size(64 * 1024)
            .with_read_params(ReadParams {
                session: Some(Arc::new(Session::new(0, 0, Default::default()))),
                store_params: Some(StorageParams {
                    block_size: Some(64 * 1024),
                    backend_wrappers: vec![Arc::new(ReadLogWrapper(log.clone()))],
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );

    // Cold `default()` with no unindexed fragments plans both segments cleanly
    // with 1 total store request (0 HEAD + 1 GET) per file.
    let seg_refs: Vec<&_> = segs.iter().collect();
    log.clear();
    let _ = merge_indices_with_unindexed_frags(
        cold_ds.clone(),
        &seg_refs,
        &[],
        &OptimizeOptions::default(),
    )
    .await
    .unwrap();
    for seg in &segs {
        let (idx_reqs, _) = log.segment_reads(&seg.uuid, INDEX_FILE_NAME);
        let (aux_reqs, _) = log.segment_reads(&seg.uuid, INDEX_AUXILIARY_FILE_NAME);
        let (idx_gets, _) = log.segment_gets(&seg.uuid, INDEX_FILE_NAME);
        let (aux_gets, _) = log.segment_gets(&seg.uuid, INDEX_AUXILIARY_FILE_NAME);
        assert_eq!(
            (idx_reqs, idx_gets),
            (1, 1),
            "cold default() planning must issue 1 request (1 GET, 0 HEAD) for small index.idx {}",
            seg.uuid
        );
        assert_eq!(
            (aux_reqs, aux_gets),
            (1, 1),
            "cold default() planning must issue 1 request (1 GET, 0 HEAD) for small auxiliary.idx {}",
            seg.uuid
        );
    }

    // Cold rebalancing-append planning with no unindexed fragments inspects
    // every segment via `inspect_vector_segment_planning_model` with 1 GET
    // (0 HEAD) per small model file.
    log.clear();
    let mut rebal_opts = OptimizeOptions::append();
    rebal_opts.enable_partition_rebalancing = true;
    let _ = merge_indices_with_unindexed_frags(cold_ds.clone(), &seg_refs, &[], &rebal_opts)
        .await
        .unwrap();
    for seg in &segs {
        let (idx_reqs, _) = log.segment_reads(&seg.uuid, INDEX_FILE_NAME);
        let (aux_reqs, _) = log.segment_reads(&seg.uuid, INDEX_AUXILIARY_FILE_NAME);
        let (idx_gets, _) = log.segment_gets(&seg.uuid, INDEX_FILE_NAME);
        let (aux_gets, _) = log.segment_gets(&seg.uuid, INDEX_AUXILIARY_FILE_NAME);
        assert_eq!(
            (idx_reqs, idx_gets),
            (1, 1),
            "cold rebalancing-append planning must issue 1 request (1 GET, 0 HEAD) for small index.idx {}",
            seg.uuid
        );
        assert_eq!(
            (aux_reqs, aux_gets),
            (1, 1),
            "cold rebalancing-append planning must issue 1 request (1 GET, 0 HEAD) for small auxiliary.idx {}",
            seg.uuid
        );
    }

    // Cold `merge(1)` with an unindexed fragment keeps `segs[0]` unselected
    // and inspects it in 1 GET (0 HEAD) per file.
    log.clear();
    let unindexed_frag = cold_ds.manifest.fragments.last().unwrap().clone();
    let _ = merge_indices_with_unindexed_frags(
        cold_ds.clone(),
        &seg_refs,
        &[unindexed_frag],
        &OptimizeOptions::merge(1),
    )
    .await
    .unwrap();
    let unselected = &segs[0];
    let (idx_reqs, _) = log.segment_reads(&unselected.uuid, INDEX_FILE_NAME);
    let (aux_reqs, _) = log.segment_reads(&unselected.uuid, INDEX_AUXILIARY_FILE_NAME);
    let (idx_gets, _) = log.segment_gets(&unselected.uuid, INDEX_FILE_NAME);
    let (aux_gets, _) = log.segment_gets(&unselected.uuid, INDEX_AUXILIARY_FILE_NAME);
    assert_eq!(
        (idx_reqs, idx_gets),
        (1, 1),
        "cold merge(1) must issue 1 request (1 GET, 0 HEAD) for unselected small index.idx {}",
        unselected.uuid
    );
    assert_eq!(
        (aux_reqs, aux_gets),
        (1, 1),
        "cold merge(1) must issue 1 request (1 GET, 0 HEAD) for unselected small auxiliary.idx {}",
        unselected.uuid
    );
}

#[tokio::test]
async fn test_h1_forced_fallback_uses_cache_isolated_inspection_opener() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim: i32 = 32;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            true,
        ),
    ]));
    let make_batch = |start: i32, count: i32| {
        let ids = Int32Array::from_iter_values(start..start + count);
        let vals: Vec<f32> = (0..(count as usize * dim as usize))
            .map(|i| (((start as usize * 13 + i * 29) % 251) as f32) * 0.01)
            .collect();
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim).unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(vectors)]).unwrap()
    };

    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(make_batch(0, 256))], schema.clone()),
        uri,
        None,
    )
    .await
    .unwrap();
    let params = VectorIndexParams::with_ivf_pq_params(
        MetricType::L2,
        IvfBuildParams::new(1),
        PQBuildParams {
            num_sub_vectors: 8,
            num_bits: 8,
            max_iters: 10,
            ..Default::default()
        },
    );
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vector_idx".into()),
        &params,
        true,
    )
    .await
    .unwrap();
    for seg_i in 1..3i32 {
        ds.append(
            RecordBatchIterator::new([Ok(make_batch(seg_i * 300, 32))], schema.clone()),
            None,
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    // Add an unindexed fragment for end-to-end append() / merge(1) tests.
    ds.append(
        RecordBatchIterator::new([Ok(make_batch(900, 32))], schema.clone()),
        None,
    )
    .await
    .unwrap();

    // Persist oversized auxiliary.idx metadata_size_hint (> 8 MiB
    // MAX_COMPAT_METADATA_BYTES) directly into the dataset manifest so
    // `merge_indices_with_unindexed_frags` reloads the oversized hints from
    // disk and is guaranteed to route every segment through Tier-2 fallback.
    let orig_segs = ds.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(orig_segs.len(), 3);
    let oversized_hint = std::num::NonZeroU64::new(9 * 1024 * 1024);
    let forced_manifest_segs: Vec<_> = orig_segs
        .iter()
        .cloned()
        .map(|mut seg| {
            if let Some(files) = seg.files.as_mut() {
                for f in files {
                    if f.path == INDEX_AUXILIARY_FILE_NAME {
                        f.file_metadata_size_bytes = oversized_hint;
                    }
                }
            }
            seg
        })
        .collect();
    let txn = Transaction::new(
        ds.manifest.version,
        Operation::CreateIndex {
            new_indices: forced_manifest_segs,
            removed_indices: orig_segs,
        },
        None,
    );
    ds.apply_commit(txn, &Default::default(), &Default::default())
        .await
        .unwrap();

    // Seed persistent disk tier of `PersistentTierCacheBackend` for all 3 segments.
    let backend = Arc::new(PersistentTierCacheBackend::default());
    let warm_session = Arc::new(Session::with_cache_backends(
        CacheSpec::Backend(backend.clone()),
        CacheSpec::Size(0),
        Default::default(),
    ));
    let warm_ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(warm_session),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let forced_fallback_segs = warm_ds.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(forced_fallback_segs.len(), 3);
    for seg in &forced_fallback_segs {
        assert_eq!(
            seg.file_metadata_size_map().get(INDEX_AUXILIARY_FILE_NAME),
            Some(&(9 * 1024 * 1024)),
            "persisted manifest metadata must carry oversized hint for {}",
            seg.uuid
        );
        let _ = warm_ds
            .open_vector_index("vector", &seg.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
    }
    let ivf_state_type_id = <IvfIndexStateCacheKey<'_> as lance_core::cache::CacheKey>::codec()
        .expect("IvfIndexStateCacheKey must define a persistent codec")
        .type_id();
    assert_eq!(backend.disk_entries_for_type(ivf_state_type_id), 3);
    let forced_refs: Vec<&_> = forced_fallback_segs.iter().collect();

    let count_fallback_opens = |check_segs: &[IndexMetadata]| -> usize {
        check_segs
            .iter()
            .map(|s| vector_plan::fallback_inspection_opens_for_uuid(&s.uuid))
            .sum()
    };

    // Helper to open a fresh dataset with cold-RAM/warm-disk index_cache and a
    // clean, nonzero 16 MiB metadata_cache.
    let open_cold_ram_nonzero_meta = || {
        let backend = backend.clone();
        let uri = uri.to_string();
        async move {
            backend.evict_ram();
            backend.reset_counters();
            let session = Arc::new(Session::with_cache_backends(
                CacheSpec::Backend(backend),
                CacheSpec::Size(16 * 1024 * 1024),
                Default::default(),
            ));
            Arc::new(
                DatasetBuilder::from_uri(&uri)
                    .with_read_params(ReadParams {
                        session: Some(session),
                        ..Default::default()
                    })
                    .load()
                    .await
                    .unwrap(),
            )
        }
    };

    let assert_segments_not_cached = |ds: Arc<Dataset>, check_segs: Vec<IndexMetadata>| async move {
        for seg in &check_segs {
            let store = ds.storage_for_index(seg).await.unwrap();
            let seg_dir = ds.indice_files_dir(seg).unwrap().join(seg.uuid.to_string());
            let idx_path = seg_dir.clone().join(INDEX_FILE_NAME);
            let aux_path = seg_dir.join(INDEX_AUXILIARY_FILE_NAME);
            let state_key =
                IvfIndexStateCacheKey::new(&seg.uuid, &store.store_prefix, idx_path.as_ref());
            assert!(
                !ds.index_cache.peek_resident_with_key(&state_key).await,
                "forced fallback must not promote/admit IvfIndexState into RAM for {}",
                seg.uuid
            );
            assert!(
                ds.table_state
                    .metadata_cache
                    .with_key_prefix(idx_path.as_ref())
                    .get_resident_with_key(&crate::index::vector::ivf::v2::FileMetadataCacheKey)
                    .await
                    .is_none(),
                "forced fallback must not admit index.idx metadata into metadata_cache for {}",
                seg.uuid
            );
            assert!(
                ds.table_state
                    .metadata_cache
                    .with_key_prefix(aux_path.as_ref())
                    .get_resident_with_key(&crate::index::vector::ivf::v2::FileMetadataCacheKey)
                    .await
                    .is_none(),
                "forced fallback must not admit auxiliary.idx metadata (inline PQ) into metadata_cache for {}",
                seg.uuid
            );
        }
    };

    // Confirm Tier-1 inspection actually returns Ok(None) (forcing Tier-2 fallback).
    let probe_ds = open_cold_ram_nonzero_meta().await;
    let budget = Arc::new(PlanningModelByteBudget::default());
    assert!(
        inspect_vector_segment_query_summary(
            probe_ds.as_ref(),
            "vector",
            &forced_fallback_segs[0],
            true,
            Some(&budget),
            None,
        )
        .await
        .unwrap()
        .is_none()
    );
    assert!(
        inspect_vector_segment_planning_model(
            probe_ds.as_ref(),
            "vector",
            &forced_fallback_segs[0],
            &budget,
            None,
        )
        .await
        .unwrap()
        .is_none()
    );

    // 1. Forced fallback on `default()` NoOp: 3 fallback opens, 0 disk deserializations, 0 RAM/metadata admissions.
    let ds_default = open_cold_ram_nonzero_meta().await;
    let before = count_fallback_opens(&forced_fallback_segs);
    let default_res = merge_indices_with_unindexed_frags(
        ds_default.clone(),
        &forced_refs,
        &[],
        &OptimizeOptions::default(),
    )
    .await
    .unwrap();
    assert!(
        default_res.is_none(),
        "balanced 1-partition steady-state default() must return NoOp"
    );
    assert_eq!(
        count_fallback_opens(&forced_fallback_segs) - before,
        3,
        "default() must route all 3 persisted oversized-hint segments through Tier-2 fallback"
    );
    assert_eq!(
        backend.disk_deserializations_for_type(ivf_state_type_id),
        0,
        "forced-fallback default() must not promote persistent disk IvfIndexState entries"
    );
    assert_segments_not_cached(ds_default, forced_fallback_segs.clone()).await;

    // 2. Forced fallback on rebalancing-append NoOp: 3 fallback opens, 0 disk deserializations, 0 RAM/metadata admissions.
    let ds_rebal = open_cold_ram_nonzero_meta().await;
    let before = count_fallback_opens(&forced_fallback_segs);
    let mut rebal_opts = OptimizeOptions::append();
    rebal_opts.enable_partition_rebalancing = true;
    let rebal_res =
        merge_indices_with_unindexed_frags(ds_rebal.clone(), &forced_refs, &[], &rebal_opts)
            .await
            .unwrap();
    assert!(
        rebal_res.is_none(),
        "rebalancing_append with no unindexed fragments must return NoOp"
    );
    assert_eq!(
        count_fallback_opens(&forced_fallback_segs) - before,
        3,
        "rebalancing_append must route all 3 persisted oversized-hint segments through Tier-2 fallback"
    );
    assert_eq!(
        backend.disk_deserializations_for_type(ivf_state_type_id),
        0,
        "forced-fallback rebalancing_append must not promote persistent disk IvfIndexState entries"
    );
    assert_segments_not_cached(ds_rebal, forced_fallback_segs.clone()).await;

    // 3. Forced fallback on `append()` with unindexed fragment: unselected prefix
    //    segments [0..2] must run through Tier-2 fallback (2 opens) with 0 RAM/metadata
    //    admissions and at most 1 disk deserialization (the selected reference segment [2]).
    let ds_append = open_cold_ram_nonzero_meta().await;
    let before = count_fallback_opens(&forced_fallback_segs[..2]);
    let unindexed_frag = ds_append.manifest.fragments.last().unwrap().clone();
    let _ = merge_indices_with_unindexed_frags(
        ds_append.clone(),
        &forced_refs,
        std::slice::from_ref(&unindexed_frag),
        &OptimizeOptions::append(),
    )
    .await
    .unwrap();
    assert_eq!(
        count_fallback_opens(&forced_fallback_segs[..2]) - before,
        2,
        "append() must route both unselected persisted oversized-hint prefix segments through Tier-2 fallback"
    );
    assert!(
        backend.disk_deserializations_for_type(ivf_state_type_id) <= 1,
        "forced-fallback append() must not promote unselected prefix segments from disk, got {}",
        backend.disk_deserializations_for_type(ivf_state_type_id)
    );
    assert_segments_not_cached(ds_append, forced_fallback_segs[..2].to_vec()).await;

    // 4. Forced fallback on `merge(1)` with unindexed fragment: unselected prefix
    //    segments [0..2] must run through Tier-2 fallback (2 opens) with 0 RAM/metadata
    //    admissions and at most 1 disk deserialization (the selected merge source [2]).
    let ds_merge1 = open_cold_ram_nonzero_meta().await;
    let before = count_fallback_opens(&forced_fallback_segs[..2]);
    let _ = merge_indices_with_unindexed_frags(
        ds_merge1.clone(),
        &forced_refs,
        &[unindexed_frag],
        &OptimizeOptions::merge(1),
    )
    .await
    .unwrap();
    assert_eq!(
        count_fallback_opens(&forced_fallback_segs[..2]) - before,
        2,
        "merge(1) must route both unselected persisted oversized-hint prefix segments through Tier-2 fallback"
    );
    assert!(
        backend.disk_deserializations_for_type(ivf_state_type_id) <= 1,
        "forced-fallback merge(1) must not promote unselected prefix segments from disk, got {}",
        backend.disk_deserializations_for_type(ivf_state_type_id)
    );
    assert_segments_not_cached(ds_merge1, forced_fallback_segs[..2].to_vec()).await;
}

#[tokio::test]
async fn test_h1_warm_legacy_v0_fri_reuses_scoped_cache_without_store_reads() {
    let legacy_dir = copy_test_data_to_tmp("v0.24.1/legacy_ivf_pq_4bit_unpacked_appended").unwrap();
    let legacy_uri = legacy_dir.path_str();

    // Compact with deferred index remap on a pre-FRI-flag legacy dataset to
    // materialize a real v0 Fragment Reuse Index with a nonempty cache ID.
    let mut setup_ds = Dataset::open(&legacy_uri).await.unwrap();
    let metrics = compact_files(
        &mut setup_ds,
        CompactionOptions {
            target_rows_per_fragment: 100_000,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(
        metrics.fragments_removed > 0,
        "compaction must merge legacy fragments to create a v0 FRI"
    );

    let log = Arc::new(ReadLog::default());
    let warm_ds = Arc::new(
        DatasetBuilder::from_uri(&legacy_uri)
            .with_read_params(ReadParams {
                session: Some(Arc::new(Session::new(
                    64 * 1024 * 1024,
                    16 * 1024 * 1024,
                    Default::default(),
                ))),
                store_params: Some(StorageParams {
                    backend_wrappers: vec![Arc::new(ReadLogWrapper(log.clone()))],
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );

    let legacy_segs = warm_ds.load_indices_by_name("vector_idx").await.unwrap();
    assert!(legacy_segs.len() >= 2);
    let seg0 = &legacy_segs[0];
    let fri_uuid = validate_maintenance_segment_metadata(warm_ds.as_ref(), seg0, None)
        .await
        .unwrap()
        .expect("legacy dataset compacted with defer_index_remap must resolve a nonempty v0 FRI cache ID");

    // Warm legacy segment 0 under its v0 FRI-scoped cache key.
    let _warm_handle = warm_ds
        .open_vector_index("vector", &seg0.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let scoped_key =
        crate::index::loading::LegacyVectorIndexCacheKey::new(&seg0.uuid, Some(&fri_uuid));
    let unscoped_key = crate::index::loading::LegacyVectorIndexCacheKey::new(&seg0.uuid, None);
    assert!(
        warm_ds
            .index_cache
            .peek_resident_with_key(&scoped_key)
            .await,
        "warm legacy segment must be resident under its v0 FRI-scoped cache key"
    );
    assert!(
        !warm_ds
            .index_cache
            .peek_resident_with_key(&unscoped_key)
            .await,
        "unscoped None key must be absent when v0 FRI cache ID is nonempty"
    );

    // 1. Direct Tier-1 probes must detect the resident FRI-scoped legacy entry
    //    and return Ok(None) with 0 physical store reads on segment 0.
    let budget = Arc::new(PlanningModelByteBudget::default());
    log.clear();
    assert!(
        inspect_vector_segment_query_summary(
            warm_ds.as_ref(),
            "vector",
            seg0,
            true,
            Some(&budget),
            Some(&fri_uuid),
        )
        .await
        .unwrap()
        .is_none()
    );
    assert!(
        inspect_vector_segment_planning_model(
            warm_ds.as_ref(),
            "vector",
            seg0,
            &budget,
            Some(&fri_uuid),
        )
        .await
        .unwrap()
        .is_none()
    );
    assert_eq!(
        log.any_segment_reads(&seg0.uuid),
        0,
        "Tier-1 probes carrying v0 FRI cache ID must incur 0 physical reads on warm legacy segment"
    );

    // 2. End-to-end `merge(1)` and `default()` planning must both reuse the
    //    warm v0 FRI-scoped legacy entry with 0 physical store reads on segment 0.
    let legacy_refs: Vec<&_> = legacy_segs.iter().collect();
    log.clear();
    let _ = merge_indices_with_unindexed_frags(
        warm_ds.clone(),
        &legacy_refs,
        &[],
        &OptimizeOptions::merge(1),
    )
    .await
    .unwrap();
    assert_eq!(
        log.any_segment_reads(&seg0.uuid),
        0,
        "end-to-end merge(1) must incur 0 physical reads on warm legacy v0-FRI prefix segment"
    );

    log.clear();
    let _ = merge_indices_with_unindexed_frags(
        warm_ds.clone(),
        &legacy_refs,
        &[],
        &OptimizeOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        log.any_segment_reads(&seg0.uuid),
        0,
        "end-to-end default() must incur 0 physical reads on warm legacy v0-FRI segment"
    );
}

/// Regression test verifying that vector maintenance planning on a cold FRI v1
/// (tagged) snapshot shares a single per-pass `CompatibilityFriSession`
/// across all segments (both Tier-1 concurrent metadata validation and Tier-2
/// fallback inspection), building the snapshot-wide `FriQueryPlan` at most once
/// per planning pass instead of O(N) times and admitting nothing into
/// `dataset.index_cache`.
#[tokio::test]
async fn test_h1_cold_v1_tagged_fri_planning_shares_single_fri_session() {
    let dir = TempStrDir::default();
    let uri = format!("{}/cold_v1_tagged_fri", dir.as_str());
    let (mut ds, live_uuids, _dormant, _unindexed) =
        build_multi_segment_rq_dataset(&uri, 8, 64, 4, 0, 1, None).await;
    assert_eq!(live_uuids.len(), 4);

    // Commit a real v1 tagged-FRI rewrite over indexed fragments 0 and 1.
    ds.apply_commit(
        Transaction::new(
            ds.manifest.version,
            Operation::ReserveFragments { num_fragments: 20 },
            None,
        ),
        &Default::default(),
        &Default::default(),
    )
    .await
    .unwrap();
    let old_fragments: Vec<Fragment> = ds
        .fragments()
        .iter()
        .filter(|f| f.id == 0 || f.id == 1)
        .cloned()
        .collect();
    assert_eq!(old_fragments.len(), 2);
    let (transition, new_fragments) =
        crate::index::frag_reuse_reader::tests::prepare_partition(&ds, &[0, 1], 10).await;
    let frag_reuse_index = Some(
        crate::index::frag_reuse::frag_reuse_entry_appending(&ds, vec![transition])
            .await
            .unwrap(),
    );
    ds.apply_commit(
        Transaction::new(
            ds.manifest.version,
            Operation::Rewrite {
                groups: vec![crate::dataset::transaction::RewriteGroup {
                    old_fragments,
                    new_fragments,
                }],
                rewritten_indices: vec![],
                frag_reuse_index,
            },
            None,
        ),
        &Default::default(),
        &Default::default(),
    )
    .await
    .unwrap();

    let fri_meta = ds
        .load_index_by_name(lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
        .await
        .unwrap()
        .expect("v1 tagged FRI must exist after rewrite");
    assert_eq!(fri_meta.index_version, 1);

    // Load with a zero-cap cold Session so `dataset.index_cache` can never
    // cache `FriQueryPlan`; every planning pass genuinely runs cold.
    let cold_zero_ds = Arc::new(
        DatasetBuilder::from_uri(&uri)
            .with_session(Arc::new(Session::new(0, 0, Default::default())))
            .load()
            .await
            .unwrap(),
    );
    let segs = cold_zero_ds
        .load_indices_by_name("vector_idx")
        .await
        .unwrap();
    assert_eq!(segs.len(), 4);

    let mut rebal_opts = OptimizeOptions::append();
    rebal_opts.enable_partition_rebalancing = true;

    // 1. All four planning branches in `plan_vector_index_write` must build the
    //    snapshot-wide `FriQueryPlan` once across all inspected segments.
    //    (`merge(1)` also opens 1 selected write-source suffix segment outside
    //    the planning session, so on a zero-cap cache its total uncached builds
    //    equal 1 planning + 1 selected write-source open = 2, strictly below N=4.)
    for (label, opts, expected_total_builds) in [
        ("append", OptimizeOptions::append(), 1usize),
        ("merge(1)", OptimizeOptions::merge(1), 2usize),
        ("rebalancing_append", rebal_opts.clone(), 1usize),
        ("default", OptimizeOptions::default(), 1usize),
    ] {
        let ((plan_res, session_builds), total_builds) =
            crate::index::frag_reuse::with_fri_query_plan_builds(
                crate::index::frag_reuse::with_compatibility_fri_plan_builds(
                    plan_vector_index_write(
                        &cold_zero_ds,
                        "vector_idx",
                        "vector",
                        &segs,
                        false,
                        &opts,
                    ),
                ),
            )
            .await;
        plan_res.unwrap();
        assert_eq!(
            session_builds, 1,
            "{label} planning on cold v1 FRI must initialize CompatibilityFriSession once, got {session_builds}"
        );
        assert_eq!(
            total_builds, expected_total_builds,
            "{label} planning on cold v1 FRI built {total_builds} uncached FriQueryPlans, expected {expected_total_builds}"
        );
    }

    // 2. Forced Tier-2 fallback on multiple segments must share the same
    //    `CompatibilityFriSession` as Tier-1 validation (still exactly 1 total
    //    uncached `fri_query_plan` build across 4 Tier-1 + 2 Tier-2 calls).
    let oversized_hint = std::num::NonZeroU64::new(9 * 1024 * 1024);
    let mut fallback_segs = segs.clone();
    for seg in fallback_segs.iter_mut().take(2) {
        if let Some(files) = seg.files.as_mut() {
            for f in files {
                if f.path == INDEX_AUXILIARY_FILE_NAME {
                    f.file_metadata_size_bytes = oversized_hint;
                }
            }
        }
    }
    let fb0_before = vector_plan::fallback_inspection_opens_for_uuid(&fallback_segs[0].uuid);
    let fb1_before = vector_plan::fallback_inspection_opens_for_uuid(&fallback_segs[1].uuid);
    let ((fb_res, fb_session_builds), fb_total_builds) =
        crate::index::frag_reuse::with_fri_query_plan_builds(
            crate::index::frag_reuse::with_compatibility_fri_plan_builds(plan_vector_index_write(
                &cold_zero_ds,
                "vector_idx",
                "vector",
                &fallback_segs,
                false,
                &OptimizeOptions::append(),
            )),
        )
        .await;
    fb_res.unwrap();
    assert_eq!(
        vector_plan::fallback_inspection_opens_for_uuid(&fallback_segs[0].uuid) - fb0_before,
        1
    );
    assert_eq!(
        vector_plan::fallback_inspection_opens_for_uuid(&fallback_segs[1].uuid) - fb1_before,
        1
    );
    assert_eq!(fb_session_builds, 1);
    assert_eq!(
        fb_total_builds, 1,
        "Tier-1 validation + Tier-2 fallback opens must build only 1 uncached FriQueryPlan total, got {fb_total_builds}"
    );

    // 3. End-to-end `merge_indices_with_unindexed_frags` on cold v1 FRI must
    //    likewise build the uncached plan once across all 4 segments.
    let seg_refs: Vec<&_> = segs.iter().collect();
    let ((e2e_res, e2e_session_builds), e2e_total_builds) =
        crate::index::frag_reuse::with_fri_query_plan_builds(
            crate::index::frag_reuse::with_compatibility_fri_plan_builds(
                merge_indices_with_unindexed_frags(
                    cold_zero_ds.clone(),
                    &seg_refs,
                    &[],
                    &OptimizeOptions::append(),
                ),
            ),
        )
        .await;
    assert!(e2e_res.unwrap().is_none());
    assert_eq!(e2e_session_builds, 1);
    assert_eq!(
        e2e_total_builds, 1,
        "end-to-end append planning on cold v1 FRI must build only 1 uncached FriQueryPlan total, got {e2e_total_builds}"
    );

    // 4. On a nonzero cold Session, `plan_vector_index_write` must still build
    //    the plan once without admitting anything into `dataset.index_cache`.
    let cold_nonzero_ds = Arc::new(
        DatasetBuilder::from_uri(&uri)
            .with_session(Arc::new(Session::new(
                16 * 1024 * 1024,
                16 * 1024 * 1024,
                Default::default(),
            )))
            .load()
            .await
            .unwrap(),
    );
    let cache_before = cold_nonzero_ds.index_cache.size_bytes().await;
    let ((nz_res, nz_session_builds), nz_total_builds) =
        crate::index::frag_reuse::with_fri_query_plan_builds(
            crate::index::frag_reuse::with_compatibility_fri_plan_builds(plan_vector_index_write(
                &cold_nonzero_ds,
                "vector_idx",
                "vector",
                &segs,
                false,
                &OptimizeOptions::append(),
            )),
        )
        .await;
    nz_res.unwrap();
    assert_eq!(nz_session_builds, 1);
    assert_eq!(nz_total_builds, 1);
    assert_eq!(
        cold_nonzero_ds.index_cache.size_bytes().await,
        cache_before,
        "shared CompatibilityFriSession planning must not admit into dataset.index_cache"
    );
}

#[tokio::test]
async fn test_composed_steady_state_rebalance_plan_combined_split_and_starvation_fallback() {
    let dim = 16usize;
    let schema = rq_schema(dim);
    let make_constant_batch = |start_id: i32, rows: usize, value: f32| {
        let ids = Int32Array::from_iter_values(start_id..start_id + rows as i32);
        let vals = Float32Array::from(vec![value; rows * dim]);
        let vecs = FixedSizeListArray::try_new_from_values(vals, dim as i32).unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(vecs)]).unwrap()
    };
    let make_varied_batch = |start_id: i32, rows: usize, base: f32| {
        clustered_vector_batch(schema.clone(), start_id, rows, dim, base).0
    };

    // Case 1: Shared-model combined split `3T + 3T > 4T` where neither segment
    // alone exceeds `4T` (`T = 16`, `split_threshold = 64`, `join_threshold = 4`).
    {
        let dir = TempStrDir::default();
        let params = rq_params_with_centroids(dim, 2, Some(16));
        let mut ds = Dataset::write(
            RecordBatchIterator::new(
                [
                    Ok(make_varied_batch(0, 48, 0.0)),
                    Ok(make_varied_batch(48, 16, 50.0)),
                ],
                schema.clone(),
            ),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
        ds.append(
            RecordBatchIterator::new(
                [
                    Ok(make_varied_batch(100, 48, 0.5)),
                    Ok(make_varied_batch(148, 16, 50.5)),
                ],
                schema.clone(),
            ),
            None,
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(
            ds.load_indices_by_name("vector_idx").await.unwrap().len(),
            2
        );

        // Both SteadyStateRebalanceAccumulator and descriptor planner detect MergeAll.
        assert_physical_planning_parity(
            &ds,
            VectorSegmentCompatibility::SharedModel,
            Some(SteadyStateRebalance::MergeAll),
            2,
        )
        .await;

        // End-to-end default optimize converges into 1 segment with >2 partitions.
        ds.optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let after = ds.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(after.len(), 1);
        let opened = ds
            .open_vector_index("vector", &after[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(opened.ivf_model().num_partitions() > 2);
    }

    // Case 2: Composed starvation `(5T_dup, 3T) + (T, 3T)` where segment 0 has
    // an unsplittable 5T duplicate partition (so single-segment rebalance yields
    // `indices_merged == 0`), and partition 1 has combined `3T + 3T = 6T > 4T`
    // splittable rows across the two shared-model segments -> falls back cleanly
    // to `MergeAll` instead of stalling or committing an empty manifest!
    {
        let dir = TempStrDir::default();
        let params = rq_params_with_centroids(dim, 2, Some(16));
        let mut ds = Dataset::write(
            RecordBatchIterator::new(
                [
                    Ok(make_constant_batch(0, 80, 0.0)), // 5T identical duplicates in part 0
                    Ok(make_varied_batch(80, 48, 50.0)), // 3T splittable rows in part 1
                ],
                schema.clone(),
            ),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
        ds.append(
            RecordBatchIterator::new(
                [
                    Ok(make_constant_batch(200, 16, 0.0)), // T in part 0
                    Ok(make_varied_batch(216, 48, 50.5)),  // 3T in part 1 (combined 6T > 4T!)
                ],
                schema.clone(),
            ),
            None,
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(
            ds.load_indices_by_name("vector_idx").await.unwrap().len(),
            2
        );

        // Single-segment rebalance on seg0 fails to split duplicates, then
        // `merge_all_fallback` converges both segments and splits part 1!
        ds.optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let after = ds.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(after.len(), 1);
        let opened = ds
            .open_vector_index("vector", &after[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(
            opened.ivf_model().num_partitions() > 2,
            "fallback merge must split combined oversized partition 1"
        );
    }
}
