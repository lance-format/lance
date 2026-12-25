// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Wrappers around [`StorageBackend`] that apply tracing.

use std::sync::Arc;

use futures::StreamExt;
use lance_core::utils::tracing::StreamTracingExt;
use tracing::{Instrument, Span, instrument};

use crate::storage::{
    Metadata, Path, ReadOptions, ReadResponse, Result as StorageResult, StatOptions,
    StorageBackend, StorageWriter, WriteCondition, WritePayload,
};

#[derive(Debug)]
pub struct TracedBackendMultipartUpload {
    write_span: Span,
    target: Box<dyn StorageWriter>,
    write_size: usize,
}

#[lance_derive::async_trait]
impl crate::storage::StorageWriter for TracedBackendMultipartUpload {
    async fn write(&mut self, data: bytes::Bytes) -> crate::storage::Result<()> {
        self.write_size += data.len();
        self.target
            .write(data)
            .instrument(self.write_span.clone())
            .await
    }
    async fn finish(self: Box<Self>) -> crate::storage::Result<Option<String>> {
        let res = self.target.finish().await?;
        self.write_span.record("size", self.write_size);
        Ok(res)
    }
    async fn abort(self: Box<Self>) -> crate::storage::Result<()> {
        self.target.abort().await
    }
}

#[derive(Debug)]
pub struct TracedBackend {
    target: Arc<dyn StorageBackend>,
}

impl std::fmt::Display for TracedBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_fmt(format_args!("TracedBackend({})", self.target))
    }
}

#[async_trait::async_trait]
#[deny(clippy::missing_trait_methods)]
impl StorageBackend for TracedBackend {
    fn capabilities(&self) -> crate::storage::Capabilities {
        self.target.capabilities()
    }
    #[instrument(level = "debug", skip(self, bytes, location, opts), fields(path = location.as_ref(), size = bytes.content_length()))]
    async fn write(
        &self,
        location: &Path,
        bytes: WritePayload,
        opts: WriteCondition,
    ) -> StorageResult<Option<String>> {
        self.target.write(location, bytes, opts).await
    }
    #[instrument(level = "debug", skip(self, location, opts), fields(path = location.as_ref(), size = tracing::field::Empty))]
    async fn writer(
        &self,
        location: &Path,
        opts: WriteCondition,
    ) -> StorageResult<Box<dyn StorageWriter>> {
        let upload = self.target.writer(location, opts).await?;
        Ok(Box::new(TracedBackendMultipartUpload {
            target: upload,
            write_span: tracing::Span::current(),
            write_size: 0,
        }))
    }
    #[instrument(level = "debug", skip(self, options, location), fields(path = location.as_ref(), size = tracing::field::Empty))]
    async fn stat(&self, location: &Path, options: StatOptions) -> StorageResult<Metadata> {
        let res = self.target.stat(location, options).await?;
        let span = tracing::Span::current();
        span.record("size", res.size);
        Ok(res)
    }
    #[instrument(level = "debug", skip(self, options, location), fields(path = location.as_ref(), size = tracing::field::Empty))]
    async fn read(&self, location: &Path, options: ReadOptions) -> StorageResult<ReadResponse> {
        let res = self.target.read(location, options).await?;
        let span = tracing::Span::current();
        span.record("size", res.range.end - res.range.start);
        Ok(res)
    }
    #[instrument(level = "debug", skip_all)]
    async fn delete(
        &self,
        targets: &[crate::storage::DeleteTarget],
    ) -> crate::storage::Result<crate::storage::DeleteReport> {
        self.target.delete(targets).await
    }
    #[instrument(level="debug",skip_all,fields(prefix=req.prefix.as_deref()))]
    fn list(
        &self,
        req: crate::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, crate::storage::Result<crate::storage::ListPage>> {
        self.target.list(req).stream_in_current_span().boxed()
    }
    #[instrument(level = "debug", skip(self, from, to, opts), fields(from = from.as_ref(), to = to.as_ref()))]
    async fn copy(&self, from: &Path, to: &Path, opts: WriteCondition) -> StorageResult<()> {
        self.target.copy(from, to, opts).await
    }
    #[instrument(level = "debug", skip(self, from, to, opts), fields(from = from.as_ref(), to = to.as_ref()))]
    async fn rename(&self, from: &Path, to: &Path, opts: WriteCondition) -> StorageResult<()> {
        self.target.rename(from, to, opts).await
    }
}

pub trait StorageBackendTracingExt {
    fn traced(self) -> Arc<dyn StorageBackend>;
}

impl StorageBackendTracingExt for Arc<dyn StorageBackend> {
    fn traced(self) -> Arc<dyn StorageBackend> {
        Arc::new(TracedBackend { target: self })
    }
}

impl<T: StorageBackend> StorageBackendTracingExt for Arc<T> {
    fn traced(self) -> Arc<dyn StorageBackend> {
        Arc::new(TracedBackend { target: self })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use bytes::Bytes;
    use object_store::memory::InMemory;
    use tracing_mock::{expect, subscriber};

    fn payload(data: &[u8]) -> WritePayload {
        WritePayload::from(Bytes::copy_from_slice(data))
    }

    fn make_store() -> Arc<dyn StorageBackend> {
        crate::storage::backend::object_store::from_object_store(Arc::new(InMemory::new())).traced()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_put_records_path_and_size() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";

        let span = expect::span().named("write");
        let (sub, handle) = subscriber::mock()
            .new_span(
                span.clone().with_fields(
                    expect::field("path")
                        .with_value(&"a/b.bin")
                        .and(expect::field("size").with_value(&data.len()))
                        .only(),
                ),
            )
            .enter(span.clone())
            .exit(span.clone())
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        make_store()
            .write(&path, payload(data), Default::default())
            .await
            .unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_get_records_path_and_size() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";
        let size = data.len() as u64;

        let store = make_store();
        store
            .write(&path, payload(data), Default::default())
            .await
            .unwrap();

        let span = expect::span().named("read");
        let (sub, handle) = subscriber::mock()
            .new_span(
                span.clone()
                    .with_fields(expect::field("path").with_value(&"a/b.bin").only()),
            )
            .enter(span.clone())
            .record(span.clone(), expect::field("size").with_value(&size))
            .exit(span.clone())
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        store.read(&path, Default::default()).await.unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_get_range_records_path_and_size() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";

        let store = make_store();
        store
            .write(&path, payload(data), Default::default())
            .await
            .unwrap();

        let range = 2u64..7u64;
        let size = range.end - range.start;

        let span = expect::span().named("read");
        let (sub, handle) = subscriber::mock()
            .new_span(
                span.clone()
                    .with_fields(expect::field("path").with_value(&"a/b.bin").only()),
            )
            .enter(span.clone())
            .record(span.clone(), expect::field("size").with_value(&size))
            .exit(span.clone())
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        store
            .read(
                &path,
                crate::storage::ReadOptions {
                    span: crate::storage::ReadSpan::Range(range),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_head_records_path() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";
        let size = data.len() as u64;

        let store = make_store();
        store
            .write(&path, payload(data), Default::default())
            .await
            .unwrap();

        let span = expect::span().named("stat");
        let (sub, handle) = subscriber::mock()
            .new_span(
                span.clone()
                    .with_fields(expect::field("path").with_value(&"a/b.bin").only()),
            )
            .enter(span.clone())
            .record(span.clone(), expect::field("size").with_value(&size))
            .exit(span.clone())
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        store.stat(&path, Default::default()).await.unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_delete_records_path() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";

        let store = make_store();
        store
            .write(&path, payload(data), Default::default())
            .await
            .unwrap();

        let span = expect::span().named("delete");
        let (sub, handle) = subscriber::mock()
            .new_span(span.clone())
            .enter(span.clone())
            .exit(span.clone())
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        store
            .delete(&[crate::storage::DeleteTarget::Object(path.clone())])
            .await
            .unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_copy_records_from_and_to() {
        let from = Path::from("a/src.bin");
        let to = Path::from("a/dst.bin");
        let data = b"hello world";

        let store = make_store();
        store
            .write(&from, payload(data), Default::default())
            .await
            .unwrap();

        let span = expect::span().named("copy");
        let (sub, handle) = subscriber::mock()
            .new_span(
                span.clone().with_fields(
                    expect::field("from")
                        .with_value(&"a/src.bin")
                        .and(expect::field("to").with_value(&"a/dst.bin"))
                        .only(),
                ),
            )
            .enter(span.clone())
            .exit(span.clone())
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        store.copy(&from, &to, Default::default()).await.unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_put_multipart_records_path() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";

        let put_mp_span = expect::span().named("writer");
        let (sub, handle) = subscriber::mock()
            .new_span(put_mp_span.with_fields(expect::field("path").with_value(&"a/b.bin").only()))
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        let store = make_store();
        let mut upload = store.writer(&path, Default::default()).await.unwrap();
        upload.write(bytes::Bytes::from_static(data)).await.unwrap();
        upload.finish().await.unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_traced_backend_records_put_get_and_list_paginated() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";
        let backend = make_store();

        let put_span = expect::span().named("write");
        let (sub, handle) = subscriber::mock()
            .new_span(
                put_span.clone().with_fields(
                    expect::field("path")
                        .with_value(&"a/b.bin")
                        .and(expect::field("size").with_value(&data.len()))
                        .only(),
                ),
            )
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        backend
            .write(&path, WritePayload::from_static(data), Default::default())
            .await
            .unwrap();
        drop(_guard);
        handle.assert_finished();

        let get_span = expect::span().named("read");
        let (sub, handle) = subscriber::mock()
            .new_span(
                get_span
                    .clone()
                    .with_fields(expect::field("path").with_value(&"a/b.bin").only()),
            )
            .enter(get_span.clone())
            .record(
                get_span.clone(),
                expect::field("size").with_value(&(data.len() as u64)),
            )
            .exit(get_span)
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        let read = backend
            .read(&path, Default::default())
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(read.as_ref(), data);
        drop(_guard);
        handle.assert_finished();

        let page_span = expect::span().named("list");
        let (sub, handle) = subscriber::mock()
            .new_span(page_span.with_fields(expect::field("prefix").with_value(&"a/").only()))
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        let err = async {
            use futures::TryStreamExt;
            backend
                .list(crate::storage::ListRequest {
                    prefix: Some("a/").map(|v| v.to_string()),
                    limit: std::num::NonZeroU64::new(1),
                    ..Default::default()
                })
                .try_next()
                .await
                .map(|p| crate::storage::PaginatedListResult::from(p.unwrap_or_default()))
        }
        .await
        .unwrap_err();
        assert!(matches!(err, crate::storage::Error::NotSupported { .. }));
        drop(_guard);
        handle.assert_finished();
    }
}
