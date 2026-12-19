// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Datasets opened through stores that fail reads of chosen objects.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use lance_io::object_store::ObjectStoreParams;

use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;

/// An object store whose reads of one suffix can be failed on demand, so a
/// transient storage fault can be told apart from a missing object.
#[derive(Debug)]
struct FailingReadWrapper {
    /// Reads of a path ending in this suffix fail while `failing` is set.
    suffix: String,
    failing: Arc<AtomicBool>,
}

impl lance_io::object_store::WrappingObjectStore for FailingReadWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn object_store::ObjectStore>,
    ) -> Arc<dyn object_store::ObjectStore> {
        Arc::new(FailingReadStore {
            inner: original,
            suffix: self.suffix.clone(),
            failing: self.failing.clone(),
        })
    }

    // The wrapper fails paths, so a pushed-down listing must not walk past it.
    fn wrap_paginated(
        &self,
        _store_prefix: &str,
        _original: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        None
    }
}

#[derive(Debug)]
pub struct FailingReadStore {
    inner: Arc<dyn object_store::ObjectStore>,
    suffix: String,
    failing: Arc<AtomicBool>,
}

impl FailingReadStore {
    fn fails(&self, location: &object_store::path::Path) -> bool {
        self.failing.load(Ordering::SeqCst) && location.as_ref().ends_with(&self.suffix)
    }

    /// A generic error, deliberately NOT `NotFound`: the point is that a fault
    /// that says nothing about the object's existence must not be read as a
    /// format verdict.
    pub fn injected_error() -> object_store::Error {
        object_store::Error::Generic {
            store: "failing-read-test-store",
            source: "injected transient read failure".to_string().into(),
        }
    }
}

impl std::fmt::Display for FailingReadStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FailingReadStore({})", self.inner)
    }
}

#[lance_derive::async_trait]
impl object_store::ObjectStore for FailingReadStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        if self.fails(location) {
            return Err(Self::injected_error());
        }
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &object_store::path::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> object_store::Result<Vec<bytes::Bytes>> {
        if self.fails(location) {
            return Err(Self::injected_error());
        }
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&object_store::path::Path>,
        offset: &object_store::path::Path,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        opts: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }

    async fn rename_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        opts: object_store::RenameOptions,
    ) -> object_store::Result<()> {
        self.inner.rename_opts(from, to, opts).await
    }
}

/// Reopens `path` through a store that fails reads of `suffix` while the
/// returned flag is set.
pub async fn open_with_failing_reads(path: &str, suffix: String) -> (Dataset, Arc<AtomicBool>) {
    let failing = Arc::new(AtomicBool::new(false));
    let dataset = DatasetBuilder::from_uri(path)
        .with_store_params(ObjectStoreParams {
            object_store_wrapper: Some(Arc::new(FailingReadWrapper {
                suffix,
                failing: failing.clone(),
            })),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    (dataset, failing)
}
