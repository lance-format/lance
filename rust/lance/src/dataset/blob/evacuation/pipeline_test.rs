// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::{HashMap, HashSet},
    fmt, fs,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field};
use async_trait::async_trait;
use futures::{StreamExt, stream::BoxStream};
use lance_arrow::BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY;
use lance_core::utils::tempfile::TempStrDir;
use lance_file::version::LanceFileVersion;
use lance_io::object_store::ObjectStoreParams;
use lance_io::storage::{
    BackendWrapper, CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult,
    MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path as ObjPath,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as OSResult,
    StorageBackend, UploadPart,
};
use lance_table::format::BasePath;
use lance_table_runtime::blob::{BlobDescriptor, BlobDescriptorArrayBuilder, blob_field};
use rstest::rstest;

use super::*;
use crate::dataset::{
    InsertBuilder, ReadParams, WriteParams, blob::test_util::managed_blob_schema,
    builder::DatasetBuilder,
};

mod discovery;

#[derive(Debug, Default)]
struct AtomicGauge {
    in_flight: AtomicUsize,
    peak: AtomicUsize,
    total: AtomicUsize,
}

impl AtomicGauge {
    fn reset(&self) {
        self.in_flight.store(0, Ordering::SeqCst);
        self.peak.store(0, Ordering::SeqCst);
        self.total.store(0, Ordering::SeqCst);
    }

    fn enter(&self) {
        self.total.fetch_add(1, Ordering::SeqCst);
        let current = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(current, Ordering::SeqCst);
    }

    fn exit(&self) {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
    }

    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }

    fn total(&self) -> usize {
        self.total.load(Ordering::SeqCst)
    }
}

#[derive(Debug)]
struct PhaseProbe {
    enabled: AtomicBool,
    hold_until: usize,
    reference_lists: AtomicGauge,
    heads: AtomicGauge,
    data_gets: AtomicGauge,
    blob_io: AtomicGauge,
    blob_gets: AtomicGauge,
    data_puts: AtomicGauge,
    blob_range_lens: Mutex<Vec<u64>>,
}

impl PhaseProbe {
    fn new(hold_until: usize) -> Arc<Self> {
        Arc::new(Self {
            enabled: AtomicBool::new(false),
            hold_until,
            reference_lists: AtomicGauge::default(),
            heads: AtomicGauge::default(),
            data_gets: AtomicGauge::default(),
            blob_io: AtomicGauge::default(),
            blob_gets: AtomicGauge::default(),
            data_puts: AtomicGauge::default(),
            blob_range_lens: Mutex::new(Vec::new()),
        })
    }

    fn start(&self) {
        self.reference_lists.reset();
        self.heads.reset();
        self.data_gets.reset();
        self.blob_io.reset();
        self.blob_gets.reset();
        self.data_puts.reset();
        self.blob_range_lens.lock().unwrap().clear();
        self.enabled.store(true, Ordering::SeqCst);
    }

    async fn delay_reference_list(&self) {
        self.reference_lists.enter();
        // Give a concurrently polled sibling list a chance to enter even on
        // an empty store, without relying on a wall-clock timeout.
        tokio::task::yield_now().await;
        self.reference_lists.exit();
    }

    async fn wait_for_overlap(&self, gauge: &AtomicGauge) {
        if self.hold_until <= 1 {
            return;
        }
        let _ = tokio::time::timeout(Duration::from_millis(300), async {
            while gauge.peak() < self.hold_until {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await;
    }
}

// Wrap via Arc<PhaseProbe> so the inner store owns a strong reference.
#[derive(Debug)]
struct PhaseProbeWrapper(Arc<PhaseProbe>);

impl BackendWrapper for PhaseProbeWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(PhaseProbeStore {
            inner: original,
            probe: self.0.clone(),
        })
    }
}

#[derive(Debug)]
struct PhaseProbeStore {
    inner: Arc<dyn StorageBackend>,
    probe: Arc<PhaseProbe>,
}

impl fmt::Display for PhaseProbeStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PhaseProbeStore")
    }
}

fn is_data_path(location: &ObjPath) -> bool {
    let raw = location.as_ref();
    raw.contains("data/") && location.extension() == Some("lance")
}

#[async_trait]
impl StorageBackend for PhaseProbeStore {
    async fn put_opts(
        &self,
        location: &ObjPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        if self.probe.enabled.load(Ordering::SeqCst) && is_data_path(location) {
            self.probe.data_puts.enter();
            self.probe.wait_for_overlap(&self.probe.data_puts).await;
            let result = self.inner.put_opts(location, payload, opts).await;
            self.probe.data_puts.exit();
            return result;
        }
        if self.probe.enabled.load(Ordering::SeqCst) && location.extension() == Some("blob") {
            self.probe.blob_io.enter();
            tokio::task::yield_now().await;
            let result = self.inner.put_opts(location, payload, opts).await;
            self.probe.blob_io.exit();
            return result;
        }
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjPath,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        if self.probe.enabled.load(Ordering::SeqCst) && is_data_path(location) {
            self.probe.data_puts.enter();
            self.probe.wait_for_overlap(&self.probe.data_puts).await;
            let result = self.inner.put_multipart_opts(location, opts).await;
            self.probe.data_puts.exit();
            return result;
        }
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &ObjPath, options: GetOptions) -> OSResult<GetResult> {
        if !self.probe.enabled.load(Ordering::SeqCst) {
            return self.inner.get_opts(location, options).await;
        }
        if options.head && location.extension() == Some("blob") {
            self.probe.heads.enter();
            self.probe.wait_for_overlap(&self.probe.heads).await;
            let result = self.inner.get_opts(location, options).await;
            self.probe.heads.exit();
            return result;
        }
        if !options.head && location.extension() == Some("blob") {
            if let Some(range) = &options.range {
                self.probe
                    .blob_range_lens
                    .lock()
                    .unwrap()
                    .push(range.end - range.start);
            }
            self.probe.blob_io.enter();
            self.probe.blob_gets.enter();
            tokio::task::yield_now().await;
            self.probe.wait_for_overlap(&self.probe.blob_gets).await;
            let result = self.inner.get_opts(location, options).await;
            self.probe.blob_gets.exit();
            self.probe.blob_io.exit();
            return result;
        }
        if !options.head && is_data_path(location) {
            self.probe.data_gets.enter();
            self.probe.wait_for_overlap(&self.probe.data_gets).await;
            let result = self.inner.get_opts(location, options).await;
            self.probe.data_gets.exit();
            return result;
        }
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &ObjPath,
        ranges: &[std::ops::Range<u64>],
    ) -> OSResult<Vec<bytes::Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<ObjPath>>,
    ) -> BoxStream<'static, OSResult<ObjPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&ObjPath>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        let entries = self.inner.list(prefix);
        if self.probe.enabled.load(Ordering::SeqCst)
            && prefix.is_some_and(|p| p.as_ref().ends_with("_refs/branches"))
        {
            let probe = self.probe.clone();
            return futures::stream::once(async move {
                probe.delay_reference_list().await;
                entries
            })
            .flatten()
            .boxed();
        }
        entries
    }

    fn list_with_offset(
        &self,
        prefix: Option<&ObjPath>,
        offset: &ObjPath,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&ObjPath>) -> OSResult<ListResult> {
        if self.probe.enabled.load(Ordering::SeqCst)
            && prefix.is_some_and(|p| p.as_ref().ends_with("_refs/tags"))
        {
            self.probe.delay_reference_list().await;
        }
        self.inner.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> OSResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }

    async fn copy_opts(&self, from: &ObjPath, to: &ObjPath, options: CopyOptions) -> OSResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &ObjPath,
        to: &ObjPath,
        options: RenameOptions,
    ) -> OSResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[derive(Debug)]
struct BarrierFailWrapper {
    arrived: Arc<AtomicUsize>,
}

impl BarrierFailWrapper {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            arrived: Arc::new(AtomicUsize::new(0)),
        })
    }

    async fn on_data_put(&self) -> OSResult<()> {
        let slot = self.arrived.fetch_add(1, Ordering::SeqCst) + 1;
        // With two writers, the first PUT must complete to admit the third.
        if slot == 2 {
            tokio::time::timeout(Duration::from_secs(5), async {
                while self.arrived.load(Ordering::SeqCst) < 3 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("third PUT must be in flight before injecting failure");
            return Err(StorageError::Generic {
                store: "BarrierFailStore",
                source: "injected concurrent rewrite error".into(),
            });
        }
        if slot == 3 {
            // Delay slot #3 so it finishes after slot #2 already errored.
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        Ok(())
    }
}

impl BackendWrapper for BarrierFailWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(BarrierFailStore {
            inner: original,
            state: Arc::new(Self {
                arrived: self.arrived.clone(),
            }),
        })
    }
}

#[derive(Debug)]
struct BarrierFailStore {
    inner: Arc<dyn StorageBackend>,
    state: Arc<BarrierFailWrapper>,
}

impl fmt::Display for BarrierFailStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BarrierFailStore")
    }
}

#[derive(Debug)]
struct BarrierFailUpload {
    inner: Box<dyn MultipartUpload>,
    state: Arc<BarrierFailWrapper>,
}

#[async_trait]
impl MultipartUpload for BarrierFailUpload {
    async fn abort(&mut self) -> OSResult<()> {
        self.inner.abort().await
    }

    async fn complete(&mut self) -> OSResult<PutResult> {
        self.state.on_data_put().await?;
        self.inner.complete().await
    }

    fn put_part(&mut self, payload: PutPayload) -> UploadPart {
        self.inner.put_part(payload)
    }
}

#[async_trait]
impl StorageBackend for BarrierFailStore {
    async fn put_opts(
        &self,
        location: &ObjPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        if is_data_path(location) {
            self.state.on_data_put().await?;
        }
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjPath,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        let upload = self.inner.put_multipart_opts(location, opts).await?;
        if is_data_path(location) {
            return Ok(Box::new(BarrierFailUpload {
                inner: upload,
                state: self.state.clone(),
            }));
        }
        Ok(upload)
    }

    async fn get_opts(&self, location: &ObjPath, options: GetOptions) -> OSResult<GetResult> {
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &ObjPath,
        ranges: &[std::ops::Range<u64>],
    ) -> OSResult<Vec<bytes::Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<ObjPath>>,
    ) -> BoxStream<'static, OSResult<ObjPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&ObjPath>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&ObjPath>,
        offset: &ObjPath,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&ObjPath>) -> OSResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> OSResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }

    async fn copy_opts(&self, from: &ObjPath, to: &ObjPath, options: CopyOptions) -> OSResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &ObjPath,
        to: &ObjPath,
        options: RenameOptions,
    ) -> OSResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

fn data_files(dir: &TempStrDir) -> HashSet<std::path::PathBuf> {
    fs::read_dir(std::path::Path::new(dir.as_ref()).join("data"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "lance"))
        .collect()
}

fn blob_files(dir: &TempStrDir) -> HashSet<std::path::PathBuf> {
    let root = std::path::Path::new(dir.as_ref()).join("_blobs");
    if !root.exists() {
        return HashSet::new();
    }
    fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "blob"))
        .collect()
}

fn write_sparse_pack(root: &std::path::Path, name: &str, size: usize, seed: u8) -> Vec<u8> {
    let blobs_dir = root.join("_blobs");
    fs::create_dir_all(&blobs_dir).unwrap();
    let payload: Vec<u8> = (0..size)
        .map(|idx| seed.wrapping_add((idx % 251) as u8))
        .collect();
    fs::write(blobs_dir.join(name), &payload).unwrap();
    payload
}

async fn write_dataset(
    dir: &TempStrDir,
    columns: Vec<(Field, ArrayRef)>,
    params: WriteParams,
) -> Dataset {
    let (fields, arrays) = columns.into_iter().unzip();
    let schema = Arc::new(managed_blob_schema(fields));
    let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
    let write_params = WriteParams {
        data_storage_version: params.data_storage_version.or(Some(LanceFileVersion::V2_2)),
        ..params
    };
    InsertBuilder::new(dir)
        .with_params(&write_params)
        .execute_stream(RecordBatchIterator::new([Ok(batch)], schema))
        .await
        .unwrap()
}

async fn read_all_blobs(ds: Arc<Dataset>, col: &str) -> Vec<Option<Vec<u8>>> {
    let count = ds.count_rows(None).await.unwrap();
    let indices: Vec<u64> = (0..count as u64).collect();
    let mut out = Vec::with_capacity(count);
    for item in ds.take_blobs_by_indices(&indices, col).await.unwrap() {
        match item {
            Some(blob) => out.push(Some(blob.read().await.unwrap().to_vec())),
            None => out.push(None),
        }
    }
    out
}

async fn build_multi_fragment_sparse_dataset(
    primary_dir: &TempStrDir,
    payload_dir: &std::path::Path,
    frag_count: usize,
    two_cols: bool,
    base_id: Option<u32>,
) -> (Dataset, HashMap<i32, (Vec<u8>, Vec<u8>)>) {
    let mut ids = Vec::new();
    let mut col_a = BlobDescriptorArrayBuilder::for_field(&blob_field("a", true)).unwrap();
    let mut col_b = BlobDescriptorArrayBuilder::for_field(&blob_field("b", true)).unwrap();
    let mut expected = HashMap::new();
    let blob_len = 4096_usize;
    let pack_len = blob_len * 10;

    for frag in 0..frag_count {
        let pack_name = format!("pack_{frag}.blob");
        let pack_bytes = write_sparse_pack(payload_dir, &pack_name, pack_len, frag as u8);
        let uri = format!("_blobs/{pack_name}");
        for slot in 0..10_usize {
            let id = (frag * 10 + slot) as i32;
            ids.push(id);
            let offset = (slot * blob_len) as u64;
            let desc = BlobDescriptor::Managed {
                base_id,
                uri: uri.clone(),
                offset,
                size: blob_len as u64,
            };
            col_a.push(desc.clone()).unwrap();
            col_b.push(desc).unwrap();
            let slice = pack_bytes[offset as usize..offset as usize + blob_len].to_vec();
            expected.insert(id, (slice.clone(), slice));
        }
    }

    let mut columns = vec![
        (
            Field::new("id", DataType::Int32, false),
            Arc::new(Int32Array::from(ids)) as ArrayRef,
        ),
        col_a.finish().unwrap().into_parts(),
    ];
    if two_cols {
        columns.push(col_b.finish().unwrap().into_parts());
    }

    let initial_bases = base_id.map(|id| {
        vec![BasePath::new(
            id,
            format!("file://{}", payload_dir.display()),
            None,
            true,
        )]
    });
    let target_bases = base_id.map(|id| vec![id]);
    let mut ds = write_dataset(
        primary_dir,
        columns,
        WriteParams {
            max_rows_per_file: 10,
            initial_bases,
            target_bases,
            ..Default::default()
        },
    )
    .await;

    // Delete 60% of rows in every fragment so every pack meets routine thresholds.
    ds.delete("id % 10 >= 4").await.unwrap();
    expected.retain(|id, _| id % 10 < 4);
    (ds, expected)
}

#[tokio::test]
async fn evacuation_overlaps_io_across_all_phases_within_store_cap() {
    // These scenarios require two concurrent writers regardless of the host settings.
    if crate::utils::test::rerun_in_child_process(&[
        ("LANCE_UPLOAD_CONCURRENCY", None),
        ("LANCE_INITIAL_UPLOAD_SIZE", None),
    ]) {
        return;
    }
    let dir = TempStrDir::default();
    let (mut ds, mut expected) = build_multi_fragment_sparse_dataset(
        &dir,
        std::path::Path::new(dir.as_ref()),
        8,
        true,
        None,
    )
    .await;
    // Create two tagged historical versions pinning packs 0..8.
    ds.tags().create("v1", ds.version_id()).await.unwrap();
    ds.delete("id = 3").await.unwrap();
    expected.remove(&3);
    let v2_version = ds.version_id();
    ds.tags().create("v2", v2_version).await.unwrap();
    let pinned_packs = blob_files(&dir);
    assert_eq!(pinned_packs.len(), 8);
    let v2_fragment_files: HashMap<u64, Vec<String>> = ds
        .get_fragments()
        .into_iter()
        .map(|f| {
            let paths = f
                .metadata()
                .files
                .iter()
                .map(|df| df.path.clone())
                .collect();
            (f.id() as u64, paths)
        })
        .collect();

    // Append 8 unpinned sparse fragments/packs at HEAD after v2.
    let blob_len = 4096_usize;
    let pack_len = blob_len * 10;
    let mut ids = Vec::new();
    let mut col_a = BlobDescriptorArrayBuilder::for_field(&blob_field("a", true)).unwrap();
    let mut col_b = BlobDescriptorArrayBuilder::for_field(&blob_field("b", true)).unwrap();
    for frag in 0..8_usize {
        let pack_name = format!("unpinned_{frag}.blob");
        let pack_bytes = write_sparse_pack(
            std::path::Path::new(dir.as_ref()),
            &pack_name,
            pack_len,
            0x80 + frag as u8,
        );
        let uri = format!("_blobs/{pack_name}");
        for slot in 0..10_usize {
            let id = (100 + frag * 10 + slot) as i32;
            ids.push(id);
            let offset = (slot * blob_len) as u64;
            let desc = BlobDescriptor::Managed {
                base_id: None,
                uri: uri.clone(),
                offset,
                size: blob_len as u64,
            };
            col_a.push(desc.clone()).unwrap();
            col_b.push(desc).unwrap();
            if slot < 4 {
                let slice = pack_bytes[offset as usize..offset as usize + blob_len].to_vec();
                expected.insert(id, (slice.clone(), slice));
            }
        }
    }
    let (a_field, a_arr) = col_a.finish().unwrap().into_parts();
    let (b_field, b_arr) = col_b.finish().unwrap().into_parts();
    let schema = Arc::new(managed_blob_schema(vec![
        Field::new("id", DataType::Int32, false),
        a_field,
        b_field,
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(ids)) as ArrayRef, a_arr, b_arr],
    )
    .unwrap();
    let mut ds = InsertBuilder::new(&dir)
        .with_params(&WriteParams {
            mode: crate::dataset::WriteMode::Append,
            max_rows_per_file: 10,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        })
        .execute_stream(RecordBatchIterator::new([Ok(batch)], schema))
        .await
        .unwrap();
    ds.delete("id >= 100 AND id % 10 >= 4").await.unwrap();
    let before_evac_blobs = blob_files(&dir);
    assert_eq!(before_evac_blobs.len(), 16);

    let probe = PhaseProbe::new(2);
    let mut ds = DatasetBuilder::from_uri(dir.as_ref())
        .with_read_params(ReadParams {
            store_options: Some(ObjectStoreParams {
                io_parallelism: Some(4),
                block_size: Some(64 * 1024),
                backend_wrappers: vec![Arc::new(PhaseProbeWrapper(probe.clone()))],
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();

    probe.start();
    // Routine mode exercises Phases 1 through 6: v1/v2 pin packs 0..8 while
    // the 8 unpinned sparse packs at HEAD evacuate.
    let metrics = ds
        .evacuate_blob_packs(PackEvacuationOptions::default())
        .await
        .unwrap();
    assert_eq!(metrics.objects_evacuated, 8);
    assert_eq!(metrics.fragments_rewritten, 8);
    assert!(
        probe.heads.peak() >= 2 && probe.heads.peak() <= 4,
        "head_peak={}",
        probe.heads.peak()
    );
    assert!(
        probe.data_gets.peak() >= 2 && probe.data_gets.peak() <= 4,
        "data_get_peak={}",
        probe.data_gets.peak()
    );
    assert!(
        probe.blob_gets.peak() >= 2 && probe.blob_gets.peak() <= 4,
        "blob_get_peak={}",
        probe.blob_gets.peak()
    );
    assert!(
        probe.data_puts.peak() >= 2 && probe.data_puts.peak() <= 4,
        "data_put_peak={}",
        probe.data_puts.peak()
    );

    let after_evac_blobs = blob_files(&dir);
    assert!(
        pinned_packs.is_subset(&after_evac_blobs),
        "pinned packs missing after evacuation"
    );
    assert_eq!(
        after_evac_blobs.difference(&before_evac_blobs).count(),
        metrics.packs_written
    );

    let ds = Arc::new(Dataset::open(dir.as_ref()).await.unwrap());
    for frag in ds.get_fragments() {
        if let Some(v2_paths) = v2_fragment_files.get(&(frag.id() as u64)) {
            let head_paths: Vec<String> = frag
                .metadata()
                .files
                .iter()
                .map(|df| df.path.clone())
                .collect();
            assert_eq!(
                &head_paths,
                v2_paths,
                "pinned fragment {} changed",
                frag.id()
            );
        }
    }
    let actual_a = read_all_blobs(ds.clone(), "a").await;
    let actual_b = read_all_blobs(ds, "b").await;
    let mut sorted: Vec<_> = expected.into_iter().collect();
    sorted.sort_by_key(|(id, _)| *id);
    for (idx, (_, (want_a, want_b))) in sorted.into_iter().enumerate() {
        assert_eq!(actual_a[idx].as_deref(), Some(want_a.as_slice()));
        assert_eq!(actual_b[idx].as_deref(), Some(want_b.as_slice()));
    }
}

#[tokio::test]
async fn evacuation_respects_tighter_registered_base_io_parallelism() {
    let primary_dir = TempStrDir::default();
    let base_dir = TempStrDir::default();
    let base_uri = format!("file://{}", base_dir.as_ref());
    let _ = build_multi_fragment_sparse_dataset(
        &primary_dir,
        std::path::Path::new(base_dir.as_ref()),
        12,
        false,
        Some(7),
    )
    .await;

    let base_probe = PhaseProbe::new(2);
    let mut ds = DatasetBuilder::from_uri(primary_dir.as_ref())
        .with_read_params(ReadParams {
            store_options: Some(ObjectStoreParams {
                io_parallelism: Some(16),
                ..Default::default()
            }),
            ..Default::default()
        })
        .with_base_store_params(
            &base_uri,
            ObjectStoreParams {
                io_parallelism: Some(2),
                block_size: Some(64 * 1024),
                backend_wrappers: vec![Arc::new(PhaseProbeWrapper(base_probe.clone()))],
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();

    base_probe.start();
    let metrics = ds
        .evacuate_blob_packs(PackEvacuationOptions::default())
        .await
        .unwrap();
    assert_eq!(metrics.objects_evacuated, 12);
    assert!(
        base_probe.heads.peak() >= 2 && base_probe.heads.peak() <= 2,
        "base head_peak={}",
        base_probe.heads.peak()
    );
    assert!(
        base_probe.data_gets.peak() >= 2 && base_probe.data_gets.peak() <= 2,
        "base data_get_peak={}",
        base_probe.data_gets.peak()
    );
    assert!(
        base_probe.blob_gets.peak() >= 2 && base_probe.blob_gets.peak() <= 2,
        "base blob_get_peak={}",
        base_probe.blob_gets.peak()
    );
}

#[rstest]
#[case::dead_50_pct(4096)]
#[case::dead_80_pct(16384)]
#[tokio::test]
async fn evacuation_coalesces_sparse_pack_gets_and_preserves_pack_rotation(
    #[case] gap_bytes: usize,
) {
    let dir = TempStrDir::default();
    let blob_len = 4096_usize;
    let count = 50_usize;
    let stride = blob_len + gap_bytes;
    let pack_bytes = write_sparse_pack(
        std::path::Path::new(dir.as_ref()),
        "sparse.blob",
        count * stride,
        0x33,
    );

    let mut field = blob_field("blob", false);
    let mut metadata = field.metadata().clone();
    metadata.insert(
        BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY.to_string(),
        (100 * 1024).to_string(),
    );
    field = field.with_metadata(metadata);
    let mut builder = BlobDescriptorArrayBuilder::for_field(&field).unwrap();
    let mut expected = Vec::with_capacity(count);
    for idx in 0..count {
        let offset = (idx * stride) as u64;
        builder
            .push(BlobDescriptor::Managed {
                base_id: None,
                uri: "_blobs/sparse.blob".into(),
                offset,
                size: blob_len as u64,
            })
            .unwrap();
        expected.push(pack_bytes[offset as usize..offset as usize + blob_len].to_vec());
    }
    let (field, array) = builder.finish().unwrap().into_parts();
    write_dataset(&dir, vec![(field, array)], WriteParams::default()).await;

    let probe = PhaseProbe::new(1);
    let mut ds = DatasetBuilder::from_uri(dir.as_ref())
        .with_read_params(ReadParams {
            store_options: Some(ObjectStoreParams {
                block_size: Some(64 * 1024),
                io_parallelism: Some(4),
                backend_wrappers: vec![Arc::new(PhaseProbeWrapper(probe.clone()))],
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();

    probe.start();
    let metrics = ds
        .evacuate_blob_packs(PackEvacuationOptions::default())
        .await
        .unwrap();
    assert!(
        probe.blob_gets.total() <= 2,
        "expected coalesced blob GETs <= 2, got {}",
        probe.blob_gets.total()
    );
    assert!(metrics.packs_written >= 2, "{metrics:?}");
    assert_eq!(metrics.live_bytes_rewritten, (count * blob_len) as u64);

    let ds = Arc::new(Dataset::open(dir.as_ref()).await.unwrap());
    let actual = read_all_blobs(ds, "blob").await;
    for (idx, want) in expected.iter().enumerate() {
        assert_eq!(actual[idx].as_deref(), Some(want.as_slice()));
    }
}

#[tokio::test]
async fn evacuation_streams_oversized_blob_without_coalescing_buffer() {
    let dir = TempStrDir::default();
    let huge_len = 256 * 1024_usize;
    let small_len = 4096_usize;
    let gap_len = 4096_usize;
    let small_count = 10_usize;
    let total_len = huge_len + small_count * (small_len + gap_len);
    let pack_bytes = write_sparse_pack(
        std::path::Path::new(dir.as_ref()),
        "mixed.blob",
        total_len,
        0x5a,
    );

    let mut builder = BlobDescriptorArrayBuilder::for_field(&blob_field("blob", false)).unwrap();
    let mut expected = Vec::with_capacity(small_count + 1);
    builder
        .push(BlobDescriptor::Managed {
            base_id: None,
            uri: "_blobs/mixed.blob".into(),
            offset: 0,
            size: huge_len as u64,
        })
        .unwrap();
    expected.push(pack_bytes[..huge_len].to_vec());
    for idx in 0..small_count {
        let offset = (huge_len + idx * (small_len + gap_len) + gap_len) as u64;
        builder
            .push(BlobDescriptor::Managed {
                base_id: None,
                uri: "_blobs/mixed.blob".into(),
                offset,
                size: small_len as u64,
            })
            .unwrap();
        expected.push(pack_bytes[offset as usize..offset as usize + small_len].to_vec());
    }
    write_dataset(
        &dir,
        vec![builder.finish().unwrap().into_parts()],
        WriteParams::default(),
    )
    .await;

    let probe = PhaseProbe::new(1);
    let ds = DatasetBuilder::from_uri(dir.as_ref())
        .with_read_params(ReadParams {
            store_options: Some(ObjectStoreParams {
                block_size: Some(64 * 1024),
                io_parallelism: Some(4),
                backend_wrappers: vec![Arc::new(PhaseProbeWrapper(probe.clone()))],
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let capped_store = ds
        .table_state
        .object_store
        .with_max_iop_size_for_test(64 * 1024);
    let mut ds = ds.with_object_store(Arc::new(capped_store), None);

    probe.start();
    let metrics = ds
        .evacuate_blob_packs(PackEvacuationOptions {
            force: true,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(metrics.objects_evacuated, 1);
    let lens = probe.blob_range_lens.lock().unwrap().clone();
    assert!(!lens.is_empty());
    assert!(
        lens.iter().all(|&len| len <= 64 * 1024),
        "found get_range > 64 KiB: {lens:?}"
    );
    assert!(
        probe.blob_gets.total() <= 6,
        "expected small blobs to coalesce alongside streamed 256 KiB blob, got {}",
        probe.blob_gets.total()
    );

    let ds = Arc::new(Dataset::open(dir.as_ref()).await.unwrap());
    let actual = read_all_blobs(ds, "blob").await;
    for (idx, want) in expected.iter().enumerate() {
        assert_eq!(actual[idx].as_deref(), Some(want.as_slice()));
    }
}

#[tokio::test]
async fn evacuation_concurrent_rewrite_failure_reclaims_completed_and_in_flight_files() {
    // These scenarios require two concurrent writers regardless of the host settings.
    if crate::utils::test::rerun_in_child_process(&[
        ("LANCE_UPLOAD_CONCURRENCY", None),
        ("LANCE_INITIAL_UPLOAD_SIZE", None),
    ]) {
        return;
    }
    let dir = TempStrDir::default();
    build_multi_fragment_sparse_dataset(&dir, std::path::Path::new(dir.as_ref()), 6, false, None)
        .await;
    let orig_data = data_files(&dir);
    let orig_blobs = blob_files(&dir);

    let wrapper = BarrierFailWrapper::new();
    let arrived = wrapper.arrived.clone();
    let mut ds = DatasetBuilder::from_uri(dir.as_ref())
        .with_read_params(ReadParams {
            store_options: Some(ObjectStoreParams {
                io_parallelism: Some(2),
                backend_wrappers: vec![wrapper],
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();

    let err = ds
        .evacuate_blob_packs(PackEvacuationOptions {
            force: true,
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("injected concurrent rewrite error"),
        "{err:?}"
    );
    assert!(
        arrived.load(Ordering::SeqCst) >= 3,
        "expected at least three data PUTs, got {}",
        arrived.load(Ordering::SeqCst)
    );
    assert_eq!(data_files(&dir), orig_data);
    assert_eq!(blob_files(&dir), orig_blobs);
}
