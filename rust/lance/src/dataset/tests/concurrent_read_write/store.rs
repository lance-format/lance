// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use futures::{StreamExt, stream::BoxStream};
use lance_io::object_store::WrappingObjectStore;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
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

impl WrappingObjectStore for ReadGate {
    fn wrap(&self, _prefix: &str, inner: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
        Arc::new(GatedStore {
            inner,
            gate: self.clone(),
        })
    }

    fn wrap_paginated(
        &self,
        _prefix: &str,
        original: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        match self.request {
            Request::Versions => None,
            Request::File(_) => Some(original),
        }
    }
}

#[derive(Debug)]
struct GatedStore {
    inner: Arc<dyn ObjectStore>,
    gate: ReadGate,
}

impl std::fmt::Display for GatedStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GatedStore({})", self.inner)
    }
}

#[lance_derive::async_trait]
impl ObjectStore for GatedStore {
    async fn get_opts(&self, path: &Path, opts: GetOptions) -> object_store::Result<GetResult> {
        // File gates wait on content. Discovery may legitimately use a HEAD request.
        if self.gate.matches(path) && (!opts.head || matches!(self.gate.request, Request::Versions))
        {
            self.gate.wait().await;
        }
        self.inner.get_opts(path, opts).await
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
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

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        if matches!(self.gate.request, Request::Versions)
            && prefix.is_some_and(|p| self.gate.matches(p))
        {
            self.gate.wait().await;
        }
        self.inner.list_with_delimiter(prefix).await
    }

    async fn put_opts(
        &self,
        path: &Path,
        data: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(path, data, opts).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(path, opts).await
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(paths)
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}
