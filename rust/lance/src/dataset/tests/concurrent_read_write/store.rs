// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use futures::StreamExt;
use lance_io::storage::{
    BackendWrapper, Metadata, Path, ReadOptions, ReadResponse, Result as StorageResult,
    StatOptions, StorageBackend, StorageWriter, WriteCondition, WritePayload,
};
use tokio::sync::{Notify, watch};

// Each gate belongs to the reader's store. The writer uses an independent store.
#[derive(Clone, Debug)]
pub(super) enum Request {
    File(String),
    Versions,
}

#[derive(Clone, Debug)]
pub(super) struct ReadGate {
    request: Request,
    pub(super) entered: Arc<Notify>,
    pub(super) open: watch::Sender<bool>,
}

impl ReadGate {
    pub(super) fn new(request: Request) -> Self {
        Self {
            request,
            entered: Arc::new(Notify::new()),
            open: watch::channel(true).0,
        }
    }

    fn matches(&self, path: &Path) -> bool {
        match &self.request {
            Request::File(name) => path.filename() == Some(name.as_str()),
            Request::Versions => path.parts().any(|part| part.as_ref() == "_versions"),
        }
    }

    async fn wait(&self) {
        let mut open = self.open.subscribe();
        if !*open.borrow() {
            self.entered.notify_one();
            open.wait_for(|ready| *ready).await.unwrap();
        }
    }
}

impl BackendWrapper for ReadGate {
    fn wrap(&self, _prefix: &str, inner: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(GatedStore {
            inner,
            gate: self.clone(),
        })
    }
}

#[derive(Debug)]
struct GatedStore {
    inner: Arc<dyn StorageBackend>,
    gate: ReadGate,
}

impl std::fmt::Display for GatedStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GatedStore({})", self.inner)
    }
}

#[lance_derive::async_trait]
impl StorageBackend for GatedStore {
    fn capabilities(&self) -> lance_io::storage::Capabilities {
        self.inner.capabilities()
    }
    async fn stat(&self, path: &Path, opts: StatOptions) -> StorageResult<Metadata> {
        // File gates wait on content. Discovery may legitimately use a HEAD request.
        if self.gate.matches(path) && (matches!(self.gate.request, Request::Versions)) {
            self.gate.wait().await;
        }
        self.inner.stat(path, opts).await
    }
    async fn read(&self, path: &Path, opts: ReadOptions) -> StorageResult<ReadResponse> {
        // File gates wait on content. Discovery may legitimately use a HEAD request.
        if self.gate.matches(path) && (true || matches!(self.gate.request, Request::Versions)) {
            self.gate.wait().await;
        }
        self.inner.read(path, opts).await
    }
    fn list(
        &self,
        req: lance_io::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ListPage>>
    {
        let prefix = req
            .prefix
            .as_deref()
            .and_then(|p| lance_io::storage::Path::parse(p).ok());
        let prefix = prefix.as_ref();
        let entries = self.inner.list(req);
        if matches!(self.gate.request, Request::Versions)
            && prefix.is_some_and(|p| self.gate.matches(p))
        {
            let gate = self.gate.clone();
            return futures::stream::once(async move {
                gate.wait().await;
                entries
            })
            .flatten()
            .boxed();
        }
        entries
    }
    async fn write(
        &self,
        path: &Path,
        data: WritePayload,
        opts: WriteCondition,
    ) -> StorageResult<Option<String>> {
        self.inner.write(path, data, opts).await
    }
    async fn writer(
        &self,
        path: &Path,
        opts: WriteCondition,
    ) -> StorageResult<Box<dyn StorageWriter>> {
        self.inner.writer(path, opts).await
    }
    async fn delete(
        &self,
        targets: &[lance_io::storage::DeleteTarget],
    ) -> lance_io::storage::Result<lance_io::storage::DeleteReport> {
        self.inner.delete(targets).await
    }
    async fn copy(&self, from: &Path, to: &Path, opts: WriteCondition) -> StorageResult<()> {
        self.inner.copy(from, to, opts).await
    }
    async fn rename(&self, from: &Path, to: &Path, opts: WriteCondition) -> StorageResult<()> {
        self.inner.rename(from, to, opts).await
    }
}
