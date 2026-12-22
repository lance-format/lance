// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use bytes::Bytes;
use chrono::Utc;
use futures::StreamExt;
use lance_derive::async_trait;
use lance_io::object_store::{ObjectStore, ObjectStoreParams};
use lance_io::storage::{
    Attributes, BackendConfig, CopyOptions, Error as StorageError, GetOptions, GetResult,
    GetResultPayload, ListResult, MultipartUpload, ObjectMeta, PaginatedListOptions,
    PaginatedListResult, Path, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    RenameOptions, Result as StorageResult, StorageBackend,
};
use lance_io::utils::testing::TestObjectStoreProvider;
use tokio::sync::{Notify, Semaphore};
use url::Url;

#[derive(Debug)]
pub struct RecordingRangeObjectStore {
    pub data: Bytes,
    pub gate: Option<Arc<Semaphore>>,
    pub head_requests: AtomicUsize,
    pub requested_ranges: std::sync::Mutex<Vec<Range<u64>>>,
    pub started_blob_requests: Arc<AtomicUsize>,
    pub active_blob_requests: AtomicUsize,
    pub peak_active_blob_requests: AtomicUsize,
    pub request_started: Arc<Notify>,
}

impl RecordingRangeObjectStore {
    pub fn new(data: Bytes) -> Self {
        Self {
            data,
            gate: None,
            head_requests: AtomicUsize::new(0),
            requested_ranges: std::sync::Mutex::new(Vec::new()),
            started_blob_requests: Arc::new(AtomicUsize::new(0)),
            active_blob_requests: AtomicUsize::new(0),
            peak_active_blob_requests: AtomicUsize::new(0),
            request_started: Arc::new(Notify::new()),
        }
    }

    pub fn with_gate(data: Bytes, gate: Arc<Semaphore>) -> Self {
        Self {
            data,
            gate: Some(gate),
            head_requests: AtomicUsize::new(0),
            requested_ranges: std::sync::Mutex::new(Vec::new()),
            started_blob_requests: Arc::new(AtomicUsize::new(0)),
            active_blob_requests: AtomicUsize::new(0),
            peak_active_blob_requests: AtomicUsize::new(0),
            request_started: Arc::new(Notify::new()),
        }
    }

    pub async fn wait_for_blob_requests(&self, expected: usize) {
        loop {
            let request_started = self.request_started.notified();
            if self.started_blob_requests.load(Ordering::Acquire) >= expected {
                return;
            }
            request_started.await;
        }
    }

    pub fn peak_active_blob_requests(&self) -> usize {
        self.peak_active_blob_requests.load(Ordering::Acquire)
    }

    pub fn requested_ranges(&self) -> Vec<Range<u64>> {
        self.requested_ranges.lock().unwrap().clone()
    }

    pub fn requested_blob_ranges(&self) -> Vec<Range<u64>> {
        let full_object = 0..self.data.len() as u64;
        self.requested_ranges()
            .into_iter()
            .filter(|range| range != &full_object)
            .collect()
    }

    pub fn object_meta(&self, location: &Path) -> ObjectMeta {
        ObjectMeta {
            location: location.clone(),
            last_modified: Utc::now(),
            size: self.data.len() as u64,
            e_tag: None,
            version: None,
        }
    }
}

impl std::fmt::Display for RecordingRangeObjectStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RecordingRangeObjectStore")
    }
}

#[async_trait]
impl StorageBackend for RecordingRangeObjectStore {
    async fn put_opts(
        &self,
        _location: &Path,
        _bytes: PutPayload,
        _opts: PutOptions,
    ) -> StorageResult<PutResult> {
        unimplemented!("put_opts is not used by these tests")
    }

    async fn put_multipart_opts(
        &self,
        _location: &Path,
        _opts: PutMultipartOptions,
    ) -> StorageResult<Box<dyn MultipartUpload>> {
        unimplemented!("put_multipart_opts is not used by these tests")
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
        if options.head {
            self.head_requests.fetch_add(1, Ordering::Relaxed);
        }
        let range = match (options.range, options.suffix) {
            (Some(range), _) => range,
            (None, None) => 0..self.data.len() as u64,
            (None, Some(suffix)) => {
                return Err(StorageError::NotSupported {
                    source: format!("unsupported suffix range request {suffix}").into(),
                });
            }
        };
        let is_full_object_probe = range.start == 0 && range.end == self.data.len() as u64;
        self.requested_ranges.lock().unwrap().push(range.clone());
        if !is_full_object_probe {
            let active = self.active_blob_requests.fetch_add(1, Ordering::AcqRel) + 1;
            self.peak_active_blob_requests
                .fetch_max(active, Ordering::AcqRel);
            self.started_blob_requests.fetch_add(1, Ordering::AcqRel);
            self.request_started.notify_waiters();
            if let Some(gate) = &self.gate {
                gate.acquire()
                    .await
                    .expect("test gate should remain open")
                    .forget();
            }
            self.active_blob_requests.fetch_sub(1, Ordering::AcqRel);
        }
        let bytes = self.data.slice(range.start as usize..range.end as usize);
        Ok(GetResult {
            payload: GetResultPayload::Stream(
                futures::stream::once(async move { Ok(bytes) }).boxed(),
            ),
            meta: self.object_meta(location),
            range,
            attributes: Attributes::default(),
            extensions: Default::default(),
        })
    }

    async fn get_ranges(
        &self,
        _location: &Path,
        _ranges: &[Range<u64>],
    ) -> StorageResult<Vec<Bytes>> {
        unimplemented!("get_ranges is not used by these tests")
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, StorageResult<Path>>,
    ) -> futures::stream::BoxStream<'static, StorageResult<Path>> {
        let started = self.started_blob_requests.clone();
        let request_started = self.request_started.clone();
        let gate = self.gate.clone();
        locations
            .then(move |location| {
                let started = started.clone();
                let request_started = request_started.clone();
                let gate = gate.clone();
                async move {
                    let path = location?;
                    started.fetch_add(1, Ordering::Release);
                    request_started.notify_waiters();
                    if let Some(gate) = gate {
                        gate.acquire().await.unwrap().forget();
                    }
                    Ok(path)
                }
            })
            .boxed()
    }

    fn list(
        &self,
        _prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
        unimplemented!("list is not used by these tests")
    }

    fn list_with_offset(
        &self,
        _prefix: Option<&Path>,
        _offset: &Path,
    ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
        unimplemented!("list_with_offset is not used by these tests")
    }

    async fn list_paginated(
        &self,
        _prefix: Option<&str>,
        _opts: PaginatedListOptions,
    ) -> StorageResult<PaginatedListResult> {
        unimplemented!("list_paginated is not used by these tests")
    }

    async fn list_with_delimiter(&self, _prefix: Option<&Path>) -> StorageResult<ListResult> {
        unimplemented!("list_with_delimiter is not used by these tests")
    }

    async fn copy_opts(
        &self,
        _from: &Path,
        _to: &Path,
        _options: CopyOptions,
    ) -> StorageResult<()> {
        unimplemented!("copy_opts is not used by these tests")
    }

    async fn rename_opts(
        &self,
        _from: &Path,
        _to: &Path,
        _options: RenameOptions,
    ) -> StorageResult<()> {
        unimplemented!("rename_opts is not used by these tests")
    }
}

pub fn recording_range_store_with_url_and_block_size(
    data: Bytes,
    url: &str,
    block_size: Option<usize>,
) -> (Arc<ObjectStore>, Arc<RecordingRangeObjectStore>) {
    const TEST_RANGE_STORE_SIZE: usize = 128 * 1024;
    let mut padded = vec![0; TEST_RANGE_STORE_SIZE.max(data.len())];
    padded[..data.len()].copy_from_slice(data.as_ref());
    let inner = Arc::new(RecordingRangeObjectStore::new(Bytes::from(padded)));
    let parsed = Url::parse(url).unwrap();
    let mut config = BackendConfig::new(inner.clone(), parsed.scheme().to_string());
    config.io_parallelism = lance_io::object_store::DEFAULT_LOCAL_IO_PARALLELISM;
    config.is_remote = true;
    let store = Arc::new(TestObjectStoreProvider(config).build(
        parsed,
        &ObjectStoreParams {
            block_size,
            ..Default::default()
        },
    ));
    (store, inner)
}

pub fn recording_range_store_with_url(
    data: Bytes,
    url: &str,
) -> (Arc<ObjectStore>, Arc<RecordingRangeObjectStore>) {
    recording_range_store_with_url_and_block_size(data, url, None)
}

pub fn recording_range_store(data: Bytes) -> (Arc<ObjectStore>, Arc<RecordingRangeObjectStore>) {
    recording_range_store_with_url(data, "mock://recording/blob-range-tests")
}

pub fn gated_range_store(
    data: Bytes,
    url: &str,
) -> (
    Arc<ObjectStore>,
    Arc<RecordingRangeObjectStore>,
    Arc<Semaphore>,
) {
    const TEST_RANGE_STORE_SIZE: usize = 128 * 1024;
    let mut padded = vec![0; TEST_RANGE_STORE_SIZE.max(data.len())];
    padded[..data.len()].copy_from_slice(data.as_ref());
    let gate = Arc::new(Semaphore::new(0));
    let inner = Arc::new(RecordingRangeObjectStore::with_gate(
        Bytes::from(padded),
        gate.clone(),
    ));
    let parsed = Url::parse(url).unwrap();
    let mut config = BackendConfig::new(inner.clone(), parsed.scheme().to_string());
    config.io_parallelism = lance_io::object_store::DEFAULT_LOCAL_IO_PARALLELISM;
    config.is_remote = true;
    let store =
        Arc::new(TestObjectStoreProvider(config).build(parsed, &ObjectStoreParams::default()));
    (store, inner, gate)
}

#[derive(Debug)]
pub struct RejectEmptyRangeObjectStore;

impl std::fmt::Display for RejectEmptyRangeObjectStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RejectEmptyRangeObjectStore")
    }
}

#[async_trait]
impl StorageBackend for RejectEmptyRangeObjectStore {
    async fn put_opts(
        &self,
        _location: &Path,
        _bytes: PutPayload,
        _opts: PutOptions,
    ) -> StorageResult<PutResult> {
        unimplemented!("put_opts is not used by these tests")
    }

    async fn put_multipart_opts(
        &self,
        _location: &Path,
        _opts: PutMultipartOptions,
    ) -> StorageResult<Box<dyn MultipartUpload>> {
        unimplemented!("put_multipart_opts is not used by these tests")
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
        let Some(range) = options.range else {
            unreachable!("blob reads should always request a bounded range")
        };
        if range.start == range.end {
            return Err(StorageError::Generic {
                store: "RejectEmptyRangeObjectStore",
                source: format!(
                    "Range started at {} and ended at {}",
                    range.start, range.end
                )
                .into(),
            });
        }
        Err(StorageError::NotSupported {
            source: format!("unexpected non-empty range {range:?} for {location}").into(),
        })
    }

    async fn get_ranges(
        &self,
        _location: &Path,
        _ranges: &[Range<u64>],
    ) -> StorageResult<Vec<Bytes>> {
        unimplemented!("get_ranges is not used by these tests")
    }

    fn delete_stream(
        &self,
        _locations: futures::stream::BoxStream<'static, StorageResult<Path>>,
    ) -> futures::stream::BoxStream<'static, StorageResult<Path>> {
        unimplemented!("delete_stream is not used by these tests")
    }

    fn list(
        &self,
        _prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
        unimplemented!("list is not used by these tests")
    }

    fn list_with_offset(
        &self,
        _prefix: Option<&Path>,
        _offset: &Path,
    ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
        unimplemented!("list_with_offset is not used by these tests")
    }

    async fn list_paginated(
        &self,
        _prefix: Option<&str>,
        _opts: PaginatedListOptions,
    ) -> StorageResult<PaginatedListResult> {
        unimplemented!("list_paginated is not used by these tests")
    }

    async fn list_with_delimiter(&self, _prefix: Option<&Path>) -> StorageResult<ListResult> {
        unimplemented!("list_with_delimiter is not used by these tests")
    }

    async fn copy_opts(
        &self,
        _from: &Path,
        _to: &Path,
        _options: CopyOptions,
    ) -> StorageResult<()> {
        unimplemented!("copy_opts is not used by these tests")
    }

    async fn rename_opts(
        &self,
        _from: &Path,
        _to: &Path,
        _options: RenameOptions,
    ) -> StorageResult<()> {
        unimplemented!("rename_opts is not used by these tests")
    }
}

pub fn reject_empty_range_store() -> Arc<ObjectStore> {
    let parsed = Url::parse("mock:///blob-tests").unwrap();
    let mut config = BackendConfig::new(
        Arc::new(RejectEmptyRangeObjectStore),
        parsed.scheme().to_string(),
    );
    config.io_parallelism = lance_io::object_store::DEFAULT_LOCAL_IO_PARALLELISM;
    config.is_remote = true;
    Arc::new(TestObjectStoreProvider(config).build(parsed, &ObjectStoreParams::default()))
}
