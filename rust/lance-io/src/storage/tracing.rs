// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Wrappers around [`StorageBackend`] that apply tracing.

use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use futures::StreamExt;
use futures::stream::BoxStream;
use lance_core::utils::tracing::StreamTracingExt;
use tracing::{Instrument, Span, instrument};

use crate::storage::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result as StorageResult, StorageBackend, UploadPart,
};

#[derive(Debug)]
pub struct TracedBackendMultipartUpload {
    write_span: Span,
    target: Box<dyn MultipartUpload>,
    write_size: usize,
}

#[lance_derive::async_trait]
impl MultipartUpload for TracedBackendMultipartUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        let write_span = self.write_span.clone();
        self.write_size += data.content_length();
        let fut = self.target.put_part(data);
        Box::pin(fut.instrument(write_span))
    }

    #[instrument(level = "debug", skip_all)]
    async fn complete(&mut self) -> StorageResult<PutResult> {
        let res = self.target.complete().await?;
        self.write_span.record("size", self.write_size);
        Ok(res)
    }

    #[instrument(level = "debug", skip_all)]
    async fn abort(&mut self) -> StorageResult<()> {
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
    #[instrument(level = "debug", skip(self, bytes, location, opts), fields(path = location.as_ref(), size = bytes.content_length()))]
    async fn put_opts(
        &self,
        location: &Path,
        bytes: PutPayload,
        opts: PutOptions,
    ) -> StorageResult<PutResult> {
        self.target.put_opts(location, bytes, opts).await
    }

    #[instrument(level = "debug", skip(self, location, opts), fields(path = location.as_ref(), size = tracing::field::Empty))]
    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> StorageResult<Box<dyn MultipartUpload>> {
        let upload = self.target.put_multipart_opts(location, opts).await?;
        Ok(Box::new(TracedBackendMultipartUpload {
            target: upload,
            write_span: tracing::Span::current(),
            write_size: 0,
        }))
    }

    #[instrument(level = "debug", skip(self, options, location), fields(path = location.as_ref(), size = tracing::field::Empty))]
    async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
        let res = self.target.get_opts(location, options).await?;
        let span = tracing::Span::current();
        span.record("size", res.range.end - res.range.start);
        Ok(res)
    }

    #[instrument(level = "debug", skip(self, location), fields(path = location.as_ref(), size = ranges.iter().map(|r| r.end - r.start).sum::<u64>()))]
    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> StorageResult<Vec<Bytes>> {
        self.target.get_ranges(location, ranges).await
    }

    #[instrument(level = "debug", skip_all)]
    fn delete_stream(
        &self,
        locations: BoxStream<'static, StorageResult<Path>>,
    ) -> BoxStream<'static, StorageResult<Path>> {
        self.target
            .delete_stream(locations)
            .stream_in_current_span()
            .boxed()
    }

    #[instrument(level = "debug", skip(self, prefix), fields(prefix = prefix.map(|p| p.as_ref())))]
    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        self.target.list(prefix).stream_in_current_span().boxed()
    }

    #[instrument(level = "debug", skip(self, prefix, offset), fields(prefix = prefix.map(|p| p.as_ref()), offset = offset.as_ref()))]
    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        self.target
            .list_with_offset(prefix, offset)
            .stream_in_current_span()
            .boxed()
    }

    #[instrument(level = "debug", skip(self, prefix), fields(prefix = prefix.map(|p| p.as_ref())))]
    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
        self.target.list_with_delimiter(prefix).await
    }

    #[instrument(level = "debug", skip(self, prefix, options), fields(prefix = prefix))]
    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> StorageResult<PaginatedListResult> {
        self.target.list_paginated(prefix, options).await
    }

    #[instrument(level = "debug", skip(self, from, to, opts), fields(from = from.as_ref(), to = to.as_ref()))]
    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StorageResult<()> {
        self.target.copy_opts(from, to, opts).await
    }

    #[instrument(level = "debug", skip(self, from, to, opts), fields(from = from.as_ref(), to = to.as_ref()))]
    async fn rename_opts(&self, from: &Path, to: &Path, opts: RenameOptions) -> StorageResult<()> {
        self.target.rename_opts(from, to, opts).await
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

    fn payload(data: &[u8]) -> PutPayload {
        PutPayload::from(Bytes::copy_from_slice(data))
    }

    fn make_store() -> Arc<dyn StorageBackend> {
        crate::storage::backend::object_store::from_object_store(Arc::new(InMemory::new())).traced()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_put_records_path_and_size() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";

        let span = expect::span().named("put_opts");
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
        make_store().put(&path, payload(data)).await.unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_get_records_path_and_size() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";
        let size = data.len() as u64;

        let store = make_store();
        store.put(&path, payload(data)).await.unwrap();

        let span = expect::span().named("get_opts");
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
        store.get(&path).await.unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_get_range_records_path_and_size() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";

        let store = make_store();
        store.put(&path, payload(data)).await.unwrap();

        let range = 2u64..7u64;
        let size = range.end - range.start;

        let span = expect::span().named("get_opts");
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
        store.get_range(&path, range).await.unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_get_ranges_records_path_and_total_size() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";

        let store = make_store();
        store.put(&path, payload(data)).await.unwrap();

        let ranges = [2u64..5u64, 6u64..9u64];
        let size: u64 = ranges.iter().map(|r| r.end - r.start).sum();

        let span = expect::span().named("get_ranges");
        let (sub, handle) = subscriber::mock()
            .new_span(
                span.clone().with_fields(
                    expect::field("path")
                        .with_value(&"a/b.bin")
                        .and(expect::field("size").with_value(&size)),
                ),
            )
            .enter(span.clone())
            .exit(span.clone())
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        store.get_ranges(&path, &ranges).await.unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_head_records_path() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";
        let size = data.len() as u64;

        let store = make_store();
        store.put(&path, payload(data)).await.unwrap();

        let span = expect::span().named("get_opts");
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
        store.head(&path).await.unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_delete_records_path() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";

        let store = make_store();
        store.put(&path, payload(data)).await.unwrap();

        let span = expect::span().named("delete_stream");
        let (sub, handle) = subscriber::mock()
            .new_span(span.clone())
            .enter(span.clone())
            .exit(span.clone())
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        store.delete(&path).await.unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_copy_records_from_and_to() {
        let from = Path::from("a/src.bin");
        let to = Path::from("a/dst.bin");
        let data = b"hello world";

        let store = make_store();
        store.put(&from, payload(data)).await.unwrap();

        let span = expect::span().named("copy_opts");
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
        store.copy(&from, &to).await.unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_put_multipart_records_path() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";

        let put_mp_span = expect::span().named("put_multipart_opts");
        let (sub, handle) = subscriber::mock()
            .new_span(put_mp_span.with_fields(expect::field("path").with_value(&"a/b.bin").only()))
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        let store = make_store();
        let mut upload = store.put_multipart(&path).await.unwrap();
        upload.put_part(payload(data)).await.unwrap();
        upload.complete().await.unwrap();
        drop(_guard);

        handle.assert_finished();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_traced_backend_records_put_get_and_list_paginated() {
        let path = Path::from("a/b.bin");
        let data = b"hello world";
        let backend = make_store();

        let put_span = expect::span().named("put_opts");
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
            .put(&path, PutPayload::from_static(data))
            .await
            .unwrap();
        drop(_guard);
        handle.assert_finished();

        let get_span = expect::span().named("get_opts");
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
        let read = backend.get(&path).await.unwrap().bytes().await.unwrap();
        assert_eq!(read.as_ref(), data);
        drop(_guard);
        handle.assert_finished();

        let page_span = expect::span().named("list_paginated");
        let (sub, handle) = subscriber::mock()
            .new_span(page_span.with_fields(expect::field("prefix").with_value(&"a/").only()))
            .run_with_handle();

        let _guard = tracing::subscriber::set_default(sub);
        let err = backend
            .list_paginated(Some("a/"), PaginatedListOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(err, crate::storage::Error::NotSupported { .. }));
        drop(_guard);
        handle.assert_finished();
    }
}
