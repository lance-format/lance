// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use crate::storage::{
    Metadata, ReadOptions, ReadResponse, Result, StatOptions, WriteCondition, WritePayload,
    path::Path,
};
use async_trait::async_trait;
use futures::StreamExt;

use crate::storage::backend::{StorageBackend, StorageWriter};

/// Per-operation delays for exercising concurrent IO paths with [`DelayedBackend`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DelayConfig {
    /// Delay before each metadata, object, or multi-range read.
    pub wait_get_per_call: Duration,
    /// Delay before each put, uploaded part, copy, or rename.
    pub wait_put_per_call: Duration,
    /// Delay before each valid path in a deletion stream.
    pub wait_delete_per_call: Duration,
    /// Delay before starting a streaming list, including lists with an offset.
    pub wait_list_per_call: Duration,
    /// Delay before each successful entry in a streaming list.
    pub wait_list_per_entry: Duration,
}

/// Injects latency while preserving backend payloads, conditions and bulk operations.
/// Delimiter listings are passed through without delay.
///
/// ```
/// use std::{sync::Arc, time::Duration};
/// use lance_io::utils::testing::{DelayConfig, DelayedBackend};
///
/// let backend = DelayedBackend::new(lance_io::storage::backend::object_store::from_object_store(Arc::new(object_store::memory::InMemory::new())), DelayConfig {
///     wait_get_per_call: Duration::from_millis(10),
///     ..Default::default()
/// });
/// backend.config_mut(|config| config.wait_get_per_call = Duration::ZERO);
/// ```
#[derive(Debug)]
pub struct DelayedBackend {
    inner: Arc<dyn StorageBackend>,
    config: Mutex<DelayConfig>,
}

impl DelayedBackend {
    /// Wrap a backend with the specified operation delays.
    pub fn new(inner: Arc<dyn StorageBackend>, config: DelayConfig) -> Self {
        Self {
            inner,
            config: Mutex::new(config),
        }
    }

    /// Update delays for subsequent operations; existing uploads and listing
    /// streams retain the delays they captured when created.
    pub fn config_mut(&self, update: impl FnOnce(&mut DelayConfig)) {
        update(&mut self.config.lock().unwrap());
    }

    fn config(&self) -> DelayConfig {
        *self.config.lock().unwrap()
    }
}

impl std::fmt::Display for DelayedBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DelayedBackend({})", self.inner)
    }
}

#[async_trait]
impl StorageBackend for DelayedBackend {
    fn capabilities(&self) -> crate::storage::Capabilities {
        self.inner.capabilities()
    }
    async fn write(
        &self,
        location: &Path,
        payload: WritePayload,
        opts: WriteCondition,
    ) -> Result<Option<String>> {
        tokio::time::sleep(self.config().wait_put_per_call).await;
        self.inner.write(location, payload, opts).await
    }
    async fn writer(
        &self,
        location: &Path,
        opts: WriteCondition,
    ) -> Result<Box<dyn StorageWriter>> {
        Ok(Box::new(DelayedUpload {
            inner: self.inner.writer(location, opts).await?,
            delay: self.config().wait_put_per_call,
        }))
    }
    async fn stat(&self, location: &Path, opts: StatOptions) -> Result<Metadata> {
        tokio::time::sleep(self.config().wait_get_per_call).await;
        self.inner.stat(location, opts).await
    }
    async fn read(&self, location: &Path, opts: ReadOptions) -> Result<ReadResponse> {
        tokio::time::sleep(self.config().wait_get_per_call).await;
        self.inner.read(location, opts).await
    }
    async fn delete(
        &self,
        targets: &[crate::storage::DeleteTarget],
    ) -> crate::storage::Result<crate::storage::DeleteReport> {
        tokio::time::sleep(self.config().wait_delete_per_call).await;
        self.inner.delete(targets).await
    }
    fn list(
        &self,
        req: crate::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, crate::storage::Result<crate::storage::ListPage>> {
        let config = self.config();
        let stream = self.inner.list(req);
        futures::stream::once(async move {
            tokio::time::sleep(config.wait_list_per_call).await;
            stream.then(move |item| async move {
                if item.is_ok() {
                    tokio::time::sleep(config.wait_list_per_entry).await;
                }
                item
            })
        })
        .flatten()
        .boxed()
    }
    async fn copy(&self, from: &Path, to: &Path, opts: WriteCondition) -> Result<()> {
        tokio::time::sleep(self.config().wait_put_per_call).await;
        self.inner.copy(from, to, opts).await
    }
    async fn rename(&self, from: &Path, to: &Path, opts: WriteCondition) -> Result<()> {
        tokio::time::sleep(self.config().wait_put_per_call).await;
        self.inner.rename(from, to, opts).await
    }
}

#[derive(Debug)]
struct DelayedUpload {
    inner: Box<dyn StorageWriter>,
    delay: Duration,
}

#[async_trait]
impl crate::storage::StorageWriter for DelayedUpload {
    async fn write(&mut self, payload: bytes::Bytes) -> crate::storage::Result<()> {
        tokio::time::sleep(self.delay).await;
        self.inner.write(payload).await
    }
    async fn finish(self: Box<Self>) -> crate::storage::Result<Option<String>> {
        self.inner.finish().await
    }
    async fn abort(self: Box<Self>) -> crate::storage::Result<()> {
        self.inner.abort().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;

    use crate::storage::backend::object_store::from_object_store;
    use ::object_store::local::LocalFileSystem;
    use futures::TryStreamExt;
    use tokio::time::Instant;

    #[tokio::test(start_paused = true)]
    async fn local_payload_and_updated_delay() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("file"), b"contents").unwrap();
        let backend = DelayedBackend::new(
            from_object_store(Arc::new(
                LocalFileSystem::new_with_prefix(dir.path()).unwrap(),
            )),
            DelayConfig {
                wait_get_per_call: Duration::from_secs(1),
                ..Default::default()
            },
        );
        let start = Instant::now();
        let result = backend
            .read(&"file".into(), ReadOptions::default())
            .await
            .unwrap();
        assert!(start.elapsed() >= Duration::from_secs(1));
        assert_eq!(result.range, 0..result.meta.size);
        assert_eq!(result.bytes().await.unwrap(), "contents");

        backend.config_mut(|config| config.wait_get_per_call = Duration::ZERO);
        let start = Instant::now();
        backend
            .read(&"file".into(), ReadOptions::default())
            .await
            .unwrap();
        assert!(start.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test(start_paused = true)]
    async fn multipart_lifecycle_and_list_delays() {
        let backend = DelayedBackend::new(
            crate::storage::backend::object_store::from_object_store(Arc::new(
                object_store::memory::InMemory::new(),
            )),
            DelayConfig {
                wait_put_per_call: Duration::from_secs(1),
                wait_list_per_call: Duration::from_secs(2),
                wait_list_per_entry: Duration::from_secs(3),
                ..Default::default()
            },
        );
        let backend = &backend as &dyn StorageBackend;
        let mut upload = backend
            .writer(&"a".into(), Default::default())
            .await
            .unwrap();
        let start = Instant::now();
        upload.write(Bytes::from_static(b"payload")).await.unwrap();
        assert!(start.elapsed() >= Duration::from_secs(1));
        upload.finish().await.unwrap();
        assert_eq!(
            backend
                .read(&"a".into(), Default::default())
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap(),
            "payload"
        );

        let mut aborted = backend
            .writer(&"b".into(), Default::default())
            .await
            .unwrap();
        aborted.write(Bytes::from_static(b"discard")).await.unwrap();
        aborted.abort().await.unwrap();
        assert!(matches!(
            backend.stat(&"b".into(), Default::default()).await,
            Err(crate::storage::Error::NotFound { .. })
        ));

        let start = Instant::now();
        let objects = crate::storage::operations::objects(backend, None, Some(&Path::default()))
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(objects.len(), 1);
        assert_eq!(objects[0].location, Path::from("a"));
        assert!(start.elapsed() >= Duration::from_secs(5));
        assert!(start.elapsed() < Duration::from_secs(6));
    }
}
