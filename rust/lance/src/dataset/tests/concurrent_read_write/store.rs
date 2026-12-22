// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use futures::{StreamExt, stream::BoxStream};
use lance_io::storage::{
    BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result as StorageResult, StorageBackend,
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
    async fn get_opts(&self, path: &Path, opts: GetOptions) -> StorageResult<GetResult> {
        // File gates wait on content. Discovery may legitimately use a HEAD request.
        if self.gate.matches(path) && (!opts.head || matches!(self.gate.request, Request::Versions))
        {
            self.gate.wait().await;
        }
        self.inner.get_opts(path, opts).await
    }

    async fn get_ranges(
        &self,
        path: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> StorageResult<Vec<bytes::Bytes>> {
        if self.gate.matches(path) {
            self.gate.wait().await;
        }
        self.inner.get_ranges(path, ranges).await
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        let entries = self.inner.list(prefix);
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

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        let entries = self.inner.list_with_offset(prefix, offset);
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

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
        if matches!(self.gate.request, Request::Versions)
            && prefix.is_some_and(|p| self.gate.matches(p))
        {
            self.gate.wait().await;
        }
        self.inner.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> StorageResult<PaginatedListResult> {
        if matches!(self.gate.request, Request::Versions)
            && prefix.is_some_and(|p| p.contains("_versions"))
        {
            self.gate.wait().await;
        }
        self.inner.list_paginated(prefix, options).await
    }

    async fn put_opts(
        &self,
        path: &Path,
        data: PutPayload,
        opts: PutOptions,
    ) -> StorageResult<PutResult> {
        self.inner.put_opts(path, data, opts).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        opts: PutMultipartOptions,
    ) -> StorageResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(path, opts).await
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, StorageResult<Path>>,
    ) -> BoxStream<'static, StorageResult<Path>> {
        self.inner.delete_stream(paths)
    }

    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StorageResult<()> {
        self.inner.copy_opts(from, to, opts).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, opts: RenameOptions) -> StorageResult<()> {
        self.inner.rename_opts(from, to, opts).await
    }
}
