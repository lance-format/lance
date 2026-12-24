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
use lance_io::storage::{
    BackendConfig, Error as StorageError, Metadata, Path, ReadOptions, ReadResponse,
    Result as StorageResult, StatOptions, StorageBackend, StorageWriter, WriteCondition,
    WritePayload,
};
use lance_io::storage::{Storage, StorageParams};
use lance_io::utils::testing::TestStorageProvider;
use tokio::sync::{Notify, Semaphore};
use url::Url;

#[derive(Debug)]
pub struct RecordingRangeStorage {
    pub data: Bytes,
    pub gate: Option<Arc<Semaphore>>,
    pub head_requests: AtomicUsize,
    pub requested_ranges: std::sync::Mutex<Vec<Range<u64>>>,
    pub started_blob_requests: Arc<AtomicUsize>,
    pub active_blob_requests: AtomicUsize,
    pub peak_active_blob_requests: AtomicUsize,
    pub request_started: Arc<Notify>,
}

impl RecordingRangeStorage {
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

    pub fn object_meta(&self, location: &Path) -> Metadata {
        Metadata {
            location: location.clone(),
            last_modified: Utc::now(),
            size: self.data.len() as u64,
            e_tag: None,
            version: None,
        }
    }
}

impl std::fmt::Display for RecordingRangeStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RecordingRangeStorage")
    }
}

#[async_trait]
impl StorageBackend for RecordingRangeStorage {
    fn capabilities(&self) -> lance_io::storage::Capabilities {
        Default::default()
    }
    async fn write(
        &self,
        _location: &Path,
        _bytes: WritePayload,
        _opts: WriteCondition,
    ) -> StorageResult<Option<String>> {
        unimplemented!("put_opts is not used by these tests")
    }
    async fn writer(
        &self,
        _location: &Path,
        _opts: WriteCondition,
    ) -> StorageResult<Box<dyn StorageWriter>> {
        unimplemented!("put_multipart_opts is not used by these tests")
    }
    async fn stat(&self, location: &Path, _options: StatOptions) -> StorageResult<Metadata> {
        self.head_requests.fetch_add(1, Ordering::Relaxed);
        self.requested_ranges
            .lock()
            .unwrap()
            .push(0..self.data.len() as u64);
        Ok(self.object_meta(location))
    }
    async fn read(&self, location: &Path, options: ReadOptions) -> StorageResult<ReadResponse> {
        let range = match options.span {
            lance_io::storage::ReadSpan::Range(range) => range,
            lance_io::storage::ReadSpan::Full => 0..self.data.len() as u64,
            lance_io::storage::ReadSpan::Suffix(suffix) => {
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
        Ok(ReadResponse {
            body: futures::stream::once(async move { Ok(bytes) }).boxed(),
            meta: self.object_meta(location),
            range,
            resume: None,
        })
    }
    async fn delete(
        &self,
        targets: &[lance_io::storage::DeleteTarget],
    ) -> lance_io::storage::Result<lance_io::storage::DeleteReport> {
        for _ in targets {
            self.started_blob_requests.fetch_add(1, Ordering::Release);
            self.request_started.notify_waiters();
            if let Some(gate) = &self.gate {
                gate.acquire().await.unwrap().forget();
            }
        }
        Ok(lance_io::storage::DeleteReport {
            outcomes: targets.iter().map(|_| Ok(())).collect(),
            request_error: None,
        })
    }
    fn list(
        &self,
        _req: lance_io::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ListPage>>
    {
        unimplemented!("list is not used by these tests")
    }
    async fn copy(&self, _from: &Path, _to: &Path, _options: WriteCondition) -> StorageResult<()> {
        unimplemented!("copy_opts is not used by these tests")
    }
    async fn rename(
        &self,
        _from: &Path,
        _to: &Path,
        _options: WriteCondition,
    ) -> StorageResult<()> {
        unimplemented!("rename_opts is not used by these tests")
    }
}

pub fn recording_range_store_with_url_and_block_size(
    data: Bytes,
    url: &str,
    block_size: Option<usize>,
) -> (Arc<Storage>, Arc<RecordingRangeStorage>) {
    const TEST_RANGE_STORE_SIZE: usize = 128 * 1024;
    let mut padded = vec![0; TEST_RANGE_STORE_SIZE.max(data.len())];
    padded[..data.len()].copy_from_slice(data.as_ref());
    let inner = Arc::new(RecordingRangeStorage::new(Bytes::from(padded)));
    let parsed = Url::parse(url).unwrap();
    let mut config = BackendConfig::new(inner.clone(), parsed.scheme().to_string());
    config.io_parallelism = lance_io::storage::DEFAULT_LOCAL_IO_PARALLELISM;
    config.is_remote = true;
    let store = Arc::new(TestStorageProvider(config).build(
        parsed,
        &StorageParams {
            block_size,
            ..Default::default()
        },
    ));
    (store, inner)
}

pub fn recording_range_store_with_url(
    data: Bytes,
    url: &str,
) -> (Arc<Storage>, Arc<RecordingRangeStorage>) {
    recording_range_store_with_url_and_block_size(data, url, None)
}

pub fn recording_range_store(data: Bytes) -> (Arc<Storage>, Arc<RecordingRangeStorage>) {
    recording_range_store_with_url(data, "mock://recording/blob-range-tests")
}

pub fn gated_range_store(
    data: Bytes,
    url: &str,
) -> (Arc<Storage>, Arc<RecordingRangeStorage>, Arc<Semaphore>) {
    const TEST_RANGE_STORE_SIZE: usize = 128 * 1024;
    let mut padded = vec![0; TEST_RANGE_STORE_SIZE.max(data.len())];
    padded[..data.len()].copy_from_slice(data.as_ref());
    let gate = Arc::new(Semaphore::new(0));
    let inner = Arc::new(RecordingRangeStorage::with_gate(
        Bytes::from(padded),
        gate.clone(),
    ));
    let parsed = Url::parse(url).unwrap();
    let mut config = BackendConfig::new(inner.clone(), parsed.scheme().to_string());
    config.io_parallelism = lance_io::storage::DEFAULT_LOCAL_IO_PARALLELISM;
    config.is_remote = true;
    let store = Arc::new(TestStorageProvider(config).build(parsed, &StorageParams::default()));
    (store, inner, gate)
}

#[derive(Debug)]
pub struct RejectEmptyRangeStorage;

impl std::fmt::Display for RejectEmptyRangeStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RejectEmptyRangeStorage")
    }
}

#[async_trait]
impl StorageBackend for RejectEmptyRangeStorage {
    fn capabilities(&self) -> lance_io::storage::Capabilities {
        Default::default()
    }
    async fn write(
        &self,
        _location: &Path,
        _bytes: WritePayload,
        _opts: WriteCondition,
    ) -> StorageResult<Option<String>> {
        unimplemented!("put_opts is not used by these tests")
    }
    async fn writer(
        &self,
        _location: &Path,
        _opts: WriteCondition,
    ) -> StorageResult<Box<dyn StorageWriter>> {
        unimplemented!("put_multipart_opts is not used by these tests")
    }
    async fn stat(&self, location: &Path, _options: StatOptions) -> StorageResult<Metadata> {
        self.read(location, Default::default())
            .await
            .map(|r| r.meta)
    }
    async fn read(&self, location: &Path, options: ReadOptions) -> StorageResult<ReadResponse> {
        let lance_io::storage::ReadSpan::Range(range) = options.span else {
            unreachable!("blob reads should always request a bounded range")
        };
        if range.start == range.end {
            return Err(StorageError::Io {
                status: None,
                retryable: true,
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
    async fn delete(
        &self,
        _targets: &[lance_io::storage::DeleteTarget],
    ) -> lance_io::storage::Result<lance_io::storage::DeleteReport> {
        unimplemented!("delete_stream is not used by these tests")
    }
    fn list(
        &self,
        _req: lance_io::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ListPage>>
    {
        unimplemented!("list is not used by these tests")
    }
    async fn copy(&self, _from: &Path, _to: &Path, _options: WriteCondition) -> StorageResult<()> {
        unimplemented!("copy_opts is not used by these tests")
    }
    async fn rename(
        &self,
        _from: &Path,
        _to: &Path,
        _options: WriteCondition,
    ) -> StorageResult<()> {
        unimplemented!("rename_opts is not used by these tests")
    }
}

pub fn reject_empty_range_store() -> Arc<Storage> {
    let parsed = Url::parse("mock:///blob-tests").unwrap();
    let mut config = BackendConfig::new(
        Arc::new(RejectEmptyRangeStorage),
        parsed.scheme().to_string(),
    );
    config.io_parallelism = lance_io::storage::DEFAULT_LOCAL_IO_PARALLELISM;
    config.is_remote = true;
    Arc::new(TestStorageProvider(config).build(parsed, &StorageParams::default()))
}
