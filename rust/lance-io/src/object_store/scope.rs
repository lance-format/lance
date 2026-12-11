// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use futures::stream::{self, BoxStream};
use futures::{StreamExt, TryStreamExt};
use lance_derive::async_trait;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore as OSObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    RenameOptions, Result,
};

use super::ObjectStore;
use super::rooted_local::RootedLocal;

#[derive(Debug)]
pub(super) struct StoreScope {
    pub(super) root: Path,
    pub(super) local: Option<Arc<RootedLocal>>,
    // Retain the registry binding, which is cached by weak reference.
    pub(super) _origin: Option<Arc<ObjectStore>>,
}

impl StoreScope {
    pub(super) fn check(&self, path: &Path) -> Result<()> {
        if path.prefix_matches(&self.root) {
            Ok(())
        } else {
            Err(object_store::Error::PermissionDenied {
                path: path.to_string(),
                source: format!("Object path is outside the table root {}", self.root).into(),
            })
        }
    }
}

/// Keep the backend's object keys for manifest and commit handlers while
/// bounding every operation exposed through `ObjectStore::inner`.
#[derive(Debug)]
pub(super) struct ScopedStore {
    pub(super) inner: Arc<dyn OSObjectStore>,
    pub(super) scope: Arc<StoreScope>,
}

impl fmt::Display for ScopedStore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "ScopedStore({}, {})",
            self.inner, self.scope.root
        )
    }
}

#[async_trait]
impl OSObjectStore for ScopedStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> Result<PutResult> {
        self.scope.check(location)?;
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        self.scope.check(location)?;
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        self.scope.check(location)?;
        match &self.scope.local {
            Some(local) => local.get_opts(location, options).await,
            None => self.inner.get_opts(location, options).await,
        }
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        self.scope.check(location)?;
        match &self.scope.local {
            Some(local) => local.get_ranges(location, ranges).await,
            None => self.inner.get_ranges(location, ranges).await,
        }
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        let scope = self.scope.clone();
        self.inner.delete_stream(
            locations
                .and_then(move |path| futures::future::ready(scope.check(&path).map(|_| path)))
                .boxed(),
        )
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        let prefix = prefix.unwrap_or(&self.scope.root);
        if let Err(error) = self.scope.check(prefix) {
            return stream::iter([Err(error)]).boxed();
        }
        match &self.scope.local {
            Some(local) => local.list(prefix),
            None => self.inner.list(Some(prefix)),
        }
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        let prefix = prefix.unwrap_or(&self.scope.root);
        if let Err(error) = self.scope.check(prefix) {
            return stream::iter([Err(error)]).boxed();
        }
        match &self.scope.local {
            Some(local) => {
                let offset = offset.clone();
                local
                    .list(prefix)
                    .try_filter(move |meta| futures::future::ready(meta.location > offset))
                    .boxed()
            }
            None => self.inner.list_with_offset(Some(prefix), offset),
        }
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        let prefix = prefix.unwrap_or(&self.scope.root);
        self.scope.check(prefix)?;
        match &self.scope.local {
            Some(local) => local.list_dir(prefix).await,
            None => self.inner.list_with_delimiter(Some(prefix)).await,
        }
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
        self.scope.check(from)?;
        self.scope.check(to)?;
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> Result<()> {
        self.scope.check(from)?;
        self.scope.check(to)?;
        self.inner.rename_opts(from, to, options).await
    }
}
