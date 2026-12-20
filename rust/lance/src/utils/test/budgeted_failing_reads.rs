// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use lance_io::object_store::ObjectStoreParams;

use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;

/// A generic error, deliberately NOT `NotFound`: a fault that says nothing
/// about the object's existence must not be read as a format verdict.
fn injected_error() -> object_store::Error {
    object_store::Error::Generic {
        store: "failing-read-test-store",
        source: "injected transient read failure".to_string().into(),
    }
}

/// Reopens `path` through a store that fails reads of `suffix` only while a
/// shared budget of failures is left, so a test can clear the fault after a
/// known number of probes instead of on a wall-clock edge.
///
/// The maintenance plan build probes the marker twice for the same segment --
/// once in its own `load_indices`, once in `missing_coverage_reason` -- and
/// only a fault confined to the first probe produces the state this test is
/// about.
pub async fn open_with_budgeted_failing_reads(
    path: &str,
    suffix: String,
    budget: usize,
) -> (Dataset, Arc<AtomicUsize>) {
    let remaining = Arc::new(AtomicUsize::new(budget));
    let dataset = DatasetBuilder::from_uri(path)
        .with_store_params(ObjectStoreParams {
            object_store_wrapper: Some(Arc::new(BudgetedFailingReadWrapper {
                suffix,
                remaining: remaining.clone(),
            })),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    (dataset, remaining)
}

#[derive(Debug)]
struct BudgetedFailingReadWrapper {
    suffix: String,
    remaining: Arc<AtomicUsize>,
}

impl lance_io::object_store::WrappingObjectStore for BudgetedFailingReadWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn object_store::ObjectStore>,
    ) -> Arc<dyn object_store::ObjectStore> {
        Arc::new(BudgetedFailingReadStore {
            inner: original,
            suffix: self.suffix.clone(),
            remaining: self.remaining.clone(),
        })
    }

    fn wrap_paginated(
        &self,
        _store_prefix: &str,
        _original: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        None
    }
}

#[derive(Debug)]
struct BudgetedFailingReadStore {
    inner: Arc<dyn object_store::ObjectStore>,
    suffix: String,
    remaining: Arc<AtomicUsize>,
}

impl BudgetedFailingReadStore {
    /// Consumes one unit of the budget when `location` matches.
    fn fails(&self, location: &object_store::path::Path) -> bool {
        if !location.as_ref().ends_with(&self.suffix) {
            return false;
        }
        self.remaining
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                left.checked_sub(1)
            })
            .is_ok()
    }
}

impl std::fmt::Display for BudgetedFailingReadStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BudgetedFailingReadStore({})", self.inner)
    }
}

#[lance_derive::async_trait]
impl object_store::ObjectStore for BudgetedFailingReadStore {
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
            return Err(injected_error());
        }
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &object_store::path::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> object_store::Result<Vec<bytes::Bytes>> {
        if self.fails(location) {
            return Err(injected_error());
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
