// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{future::Future, pin::Pin, sync::Arc, task::Poll, time::Duration};

use futures::stream::BoxStream;
use futures::{Stream, StreamExt};
use rand::Rng;
use tokio::time::Sleep;

use crate::storage::hf_throttle::is_storage_huggingface_rate_limited;
use crate::storage::{Error, ObjectMeta, Path, Result as StorageResult, Storage, StorageBackend};

const DEFAULT_BASE_RETRY_DELAY: Duration = Duration::from_millis(100);
const DEFAULT_MAX_RETRY_DELAY: Duration = Duration::from_secs(5);

/// A stream that does outer retries on list operations.
///
/// This is to handle request responses that the underlying backend doesn't handle,
/// such as the error `error decoding response body` from queries to GCS.
pub struct ListRetryStream {
    backend: Arc<dyn StorageBackend>,
    current_stream: BoxStream<'static, StorageResult<ObjectMeta>>,
    prefix: Option<Path>,
    // An initial offset is safe to replay even on an unordered store.
    initial_offset: Option<Path>,
    last_successful_key: Option<Path>,
    can_resume_with_offset: bool,
    is_done: bool,
    max_retries: usize,
    current_retries: usize,
    retry_sleep: Option<Pin<Box<Sleep>>>,
    base_retry_delay: Duration,
    max_retry_delay: Duration,
}

impl ListRetryStream {
    pub(super) fn new(
        storage: &Storage,
        prefix: Option<Path>,
        offset: Option<Path>,
        max_retries: usize,
    ) -> Self {
        let current_stream =
            Self::list_from(storage.inner.as_ref(), prefix.as_ref(), offset.as_ref());
        Self::with_initial_stream(storage, prefix, offset, max_retries, current_stream)
    }

    fn list_from(
        backend: &dyn StorageBackend,
        prefix: Option<&Path>,
        offset: Option<&Path>,
    ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        match offset {
            Some(offset) => backend.list_with_offset(prefix, offset),
            None => backend.list(prefix),
        }
    }

    pub(super) fn with_initial_stream(
        storage: &Storage,
        prefix: Option<Path>,
        initial_offset: Option<Path>,
        max_retries: usize,
        current_stream: BoxStream<'static, StorageResult<ObjectMeta>>,
    ) -> Self {
        Self {
            backend: storage.inner.clone(),
            current_stream,
            prefix,
            initial_offset,
            last_successful_key: None,
            // OpenDAL lists raw keys but compares offsets as escaped Paths.
            // Even an unescaped cursor like "z" would skip a later "é" ("%C3%A9").
            can_resume_with_offset: storage.list_is_lexically_ordered
                && !storage.uses_opendal_path_encoding(),
            is_done: false,
            max_retries,
            current_retries: 0,
            retry_sleep: None,
            base_retry_delay: DEFAULT_BASE_RETRY_DELAY,
            max_retry_delay: DEFAULT_MAX_RETRY_DELAY,
        }
    }

    #[cfg(test)]
    fn new_with_backoff(
        storage: &Storage,
        prefix: Option<Path>,
        max_retries: usize,
        base_retry_delay: Duration,
        max_retry_delay: Duration,
    ) -> Self {
        let mut stream = Self::new(storage, prefix, None, max_retries);
        stream.base_retry_delay = base_retry_delay;
        stream.max_retry_delay = max_retry_delay;
        stream
    }

    fn is_retryable(error: &Error) -> bool {
        !is_storage_huggingface_rate_limited(error)
            && !matches!(
                error,
                Error::NotFound { .. }
                    | Error::InvalidPath { .. }
                    | Error::InvalidInput { .. }
                    | Error::NotSupported { .. }
            )
    }

    fn retry_delay(&self) -> Duration {
        let exponent = self.current_retries.saturating_sub(1).min(16) as u32;
        let base_ms = self.base_retry_delay.as_millis().max(1);
        let max_ms = self.max_retry_delay.as_millis().max(base_ms);
        let cap_ms = base_ms.saturating_mul(1_u128 << exponent).min(max_ms);
        let min_ms = (cap_ms / 2).max(1);
        let delay_ms = if cap_ms > min_ms {
            rand::rng().random_range(min_ms..=cap_ms)
        } else {
            cap_ms
        };
        Duration::from_millis(delay_ms.min(u64::MAX as u128) as u64)
    }

    fn recreate_stream(&mut self) {
        self.current_stream = Self::list_from(
            self.backend.as_ref(),
            self.prefix.as_ref(),
            self.last_successful_key
                .as_ref()
                .or(self.initial_offset.as_ref()),
        );
    }
}

impl Stream for ListRetryStream {
    type Item = StorageResult<ObjectMeta>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.is_done {
            return Poll::Ready(None);
        }
        loop {
            if let Some(sleep) = this.retry_sleep.as_mut() {
                match sleep.as_mut().poll(cx) {
                    Poll::Ready(()) => {
                        this.retry_sleep = None;
                        this.recreate_stream();
                    }
                    Poll::Pending => return Poll::Pending,
                }
            }

            match this.current_stream.poll_next_unpin(cx) {
                Poll::Ready(Some(Ok(meta))) => {
                    this.last_successful_key = Some(meta.location.clone());
                    return Poll::Ready(Some(Ok(meta)));
                }
                Poll::Ready(None) => {
                    return Poll::Ready(None);
                }
                Poll::Ready(Some(Err(error))) if Self::is_retryable(&error) => {
                    if !this.can_resume_with_offset && this.last_successful_key.is_some() {
                        this.is_done = true;
                        return Poll::Ready(Some(Err(error)));
                    }
                    if this.current_retries < this.max_retries {
                        this.current_retries += 1;
                        this.retry_sleep = Some(Box::pin(tokio::time::sleep(this.retry_delay())));
                        continue;
                    } else {
                        return Poll::Ready(Some(Err(error)));
                    }
                }
                Poll::Ready(Some(Err(error))) => {
                    return Poll::Ready(Some(Err(error)));
                }
                Poll::Pending => {
                    return Poll::Pending;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::fmt::{Debug, Display, Formatter};
    use std::ops::Range;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    use bytes::Bytes;
    use futures::{TryStreamExt, stream};
    use lance_derive::async_trait;
    use object_store::memory::InMemory;

    use crate::storage::{
        CopyOptions, GetOptions, GetResult, ListOptions, ListResult, MultipartUpload,
        PaginatedListOptions, PaginatedListResult, PutMultipartOptions, PutOptions, PutPayload,
        PutResult, RenameOptions,
    };

    fn assert_send<T: Send>() {}

    #[test]
    fn test_list_retry_stream_send() {
        assert_send::<ListRetryStream>();
    }

    fn object_meta(path: &str) -> ObjectMeta {
        ObjectMeta {
            location: Path::from(path),
            last_modified: chrono::Utc::now(),
            size: 1,
            e_tag: None,
            version: None,
        }
    }

    fn retryable_error() -> Error {
        Error::Generic {
            store: "scripted",
            source: "retryable list error".into(),
        }
    }

    fn not_found_error() -> Error {
        Error::NotFound {
            path: "missing".to_string(),
            source: "missing".into(),
        }
    }

    struct ScriptedListBackend {
        inner: Arc<dyn StorageBackend>,
        list_streams: Mutex<VecDeque<Vec<StorageResult<ObjectMeta>>>>,
        offset_streams: Mutex<VecDeque<Vec<StorageResult<ObjectMeta>>>>,
        list_calls: AtomicUsize,
        offset_calls: AtomicUsize,
        last_offset: Mutex<Option<Path>>,
    }

    impl ScriptedListBackend {
        fn new(
            list_streams: Vec<Vec<StorageResult<ObjectMeta>>>,
            offset_streams: Vec<Vec<StorageResult<ObjectMeta>>>,
        ) -> Self {
            Self {
                inner: crate::storage::backend::object_store::from_object_store(Arc::new(
                    InMemory::new(),
                )),
                list_streams: Mutex::new(list_streams.into()),
                offset_streams: Mutex::new(offset_streams.into()),
                list_calls: AtomicUsize::new(0),
                offset_calls: AtomicUsize::new(0),
                last_offset: Mutex::new(None),
            }
        }

        fn list_calls(&self) -> usize {
            self.list_calls.load(Ordering::SeqCst)
        }

        fn offset_calls(&self) -> usize {
            self.offset_calls.load(Ordering::SeqCst)
        }

        fn last_offset(&self) -> Option<Path> {
            self.last_offset.lock().unwrap().clone()
        }
    }

    impl Display for ScriptedListBackend {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "ScriptedListBackend")
        }
    }

    impl Debug for ScriptedListBackend {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("ScriptedListBackend").finish()
        }
    }

    #[async_trait]
    impl StorageBackend for ScriptedListBackend {
        async fn put_opts(
            &self,
            location: &Path,
            bytes: PutPayload,
            opts: PutOptions,
        ) -> StorageResult<PutResult> {
            self.inner.put_opts(location, bytes, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[Range<u64>],
        ) -> StorageResult<Vec<Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, StorageResult<Path>>,
        ) -> BoxStream<'static, StorageResult<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(&self, _prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            self.list_calls.fetch_add(1, Ordering::SeqCst);
            let results = self
                .list_streams
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_default();
            stream::iter(results).boxed()
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            self.offset_calls.fetch_add(1, Ordering::SeqCst);
            *self.last_offset.lock().unwrap() = Some(offset.clone());
            match self.offset_streams.lock().unwrap().pop_front() {
                Some(results) => stream::iter(results).boxed(),
                None => self.inner.list_with_offset(prefix, offset),
            }
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> StorageResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, options).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StorageResult<()> {
            self.inner.copy_opts(from, to, opts).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: RenameOptions,
        ) -> StorageResult<()> {
            self.inner.rename_opts(from, to, opts).await
        }
    }

    #[tokio::test]
    async fn test_list_retry_stream_retries_after_backoff() {
        let store = Arc::new(ScriptedListBackend::new(
            vec![
                vec![Err(retryable_error())],
                vec![Ok(object_meta("prefix/file"))],
            ],
            vec![],
        ));
        let stream = ListRetryStream::new_with_backoff(
            &Storage::memory().with_test_backend(store.clone()),
            Some(Path::from("prefix")),
            1,
            Duration::from_millis(20),
            Duration::from_millis(20),
        );

        let start = Instant::now();
        let items = stream.collect::<Vec<_>>().await;

        assert_eq!(items.len(), 1);
        assert!(items[0].is_ok());
        assert_eq!(store.list_calls(), 2);
        assert!(
            start.elapsed() >= Duration::from_millis(10),
            "retry should wait before recreating the list stream"
        );
    }

    #[tokio::test]
    async fn test_list_retry_stream_resumes_after_last_successful_key() {
        let store = Arc::new(ScriptedListBackend::new(
            vec![vec![Ok(object_meta("prefix/a")), Err(retryable_error())]],
            vec![vec![Ok(object_meta("prefix/b"))]],
        ));
        let mut storage = Storage::memory().with_test_backend(store.clone());
        storage.list_is_lexically_ordered = true;
        let stream = storage.list(Some(&Path::from("prefix")));

        let items = stream.collect::<Vec<_>>().await;

        assert_eq!(items.len(), 2);
        assert_eq!(items[0].as_ref().unwrap().location, Path::from("prefix/a"));
        assert_eq!(items[1].as_ref().unwrap().location, Path::from("prefix/b"));
        assert_eq!(store.list_calls(), 1);
        assert_eq!(store.offset_calls(), 1);
        assert_eq!(store.last_offset(), Some(Path::from("prefix/a")));
    }

    #[cfg(feature = "aws")]
    #[rstest::rstest]
    #[case::punctuation("prefix/#x", "prefix/$")]
    #[case::unicode("prefix/z", "prefix/é")]
    #[tokio::test]
    async fn opendal_partial_listing_propagates_error(
        #[case] first: &str,
        #[case] unseen: &str,
        #[values(false, true)] recursive_delete: bool,
    ) {
        let storage = Storage::opendal_memory_for_test();
        let prefix = Path::from("prefix");
        let first = Path::from(first);
        let unseen = Path::from(unseen);
        for key in [&first, &unseen] {
            storage
                .backend()
                .put(key, PutPayload::from_static(b"x"))
                .await
                .unwrap();
        }
        let mut files = storage.list(Some(&prefix));
        let emitted = files.try_next().await.unwrap().unwrap();
        assert_eq!(emitted.location, first);
        assert_eq!(files.try_next().await.unwrap().unwrap().location, unseen);
        assert!(unseen < first, "escaping reverses the backend order");

        let mut backend =
            ScriptedListBackend::new(vec![vec![Ok(emitted), Err(retryable_error())]], vec![]);
        backend.inner = storage.backend();
        let backend = Arc::new(backend);
        let storage = storage.with_test_backend(backend.clone());
        let error = if recursive_delete {
            storage.remove_dir_all(prefix).await.unwrap_err()
        } else {
            let mut files = storage.list(Some(&prefix));
            assert_eq!(files.try_next().await.unwrap().unwrap().location, first);
            files.try_next().await.unwrap_err()
        };
        assert!(
            error.to_string().contains("retryable list error"),
            "{error}"
        );
        assert_eq!(backend.offset_calls(), 0);
    }

    #[rstest::rstest]
    #[case::unordered(false, false)]
    #[case::opendal(true, true)]
    #[tokio::test]
    async fn retry_before_first_file_preserves_initial_offset(
        #[case] ordered: bool,
        #[case] opendal: bool,
    ) {
        let backend = Arc::new(ScriptedListBackend::new(
            vec![],
            vec![
                vec![Err(retryable_error())],
                vec![Ok(object_meta("prefix/b"))],
            ],
        ));
        let mut storage = Storage::memory().with_test_backend(backend.clone());
        storage.list_is_lexically_ordered = ordered;
        storage.opendal_path_encoding = opendal;
        let options = ListOptions::default().with_offset(Path::from("prefix/a"));
        let mut files = storage.list_with_options(Some(&Path::from("prefix")), options);
        assert_eq!(
            files.try_next().await.unwrap().unwrap().location,
            Path::from("prefix/b")
        );
        assert_eq!(backend.offset_calls(), 2);
        assert_eq!(backend.last_offset(), Some(Path::from("prefix/a")));
    }

    #[tokio::test]
    async fn retry_resumes_after_filtered_file_and_keeps_inclusive_cutoff() {
        let cutoff = chrono::DateTime::UNIX_EPOCH;
        let file = |key: &str, seconds| {
            let mut meta = object_meta(key);
            meta.last_modified = cutoff + chrono::Duration::seconds(seconds);
            Ok(meta)
        };
        let backend = Arc::new(ScriptedListBackend::new(
            vec![],
            vec![
                vec![
                    file("prefix/b", 0),
                    file("prefix/c", 1),
                    Err(retryable_error()),
                ],
                vec![file("prefix/d", 1), file("prefix/e", -1)],
            ],
        ));
        let mut storage = Storage::memory().with_test_backend(backend.clone());
        storage.list_is_lexically_ordered = true;
        let options = ListOptions::default()
            .with_offset(Path::from("prefix/a"))
            .with_unmodified_since(cutoff);
        let keys = storage
            .list_with_options(Some(&Path::from("prefix")), options)
            .map_ok(|meta| meta.location.to_string())
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(keys, ["prefix/b", "prefix/e"]);
        assert_eq!(backend.last_offset(), Some(Path::from("prefix/c")));
    }

    #[tokio::test]
    async fn test_list_retry_stream_non_retryable_errors_return_immediately() {
        let store = Arc::new(ScriptedListBackend::new(
            vec![vec![Err(not_found_error())]],
            vec![],
        ));
        let stream = ListRetryStream::new_with_backoff(
            &Storage::memory().with_test_backend(store.clone()),
            Some(Path::from("prefix")),
            5,
            Duration::from_millis(1),
            Duration::from_millis(1),
        );

        let items = stream.collect::<Vec<_>>().await;

        assert_eq!(items.len(), 1);
        assert!(matches!(
            items.into_iter().next().unwrap(),
            Err(Error::NotFound { .. })
        ));
        assert_eq!(store.list_calls(), 1);
        assert_eq!(store.offset_calls(), 0);
    }

    #[tokio::test]
    #[rstest::rstest]
    #[case::retry_before_first_item(false, false, 2, false)]
    #[case::partial_unordered_listing(true, false, 1, true)]
    #[case::exhausted_before_first_item(false, true, 2, true)]
    async fn test_unordered_listing_failure(
        #[case] is_partial: bool,
        #[case] is_exhausted: bool,
        #[case] expected_list_calls: usize,
        #[case] expects_error: bool,
    ) {
        let first = if is_partial {
            vec![
                Ok(object_meta("prefix/b")),
                Err(retryable_error()),
                Ok(object_meta("prefix/a")),
            ]
        } else {
            vec![Err(retryable_error())]
        };
        let second = if is_exhausted {
            vec![Err(retryable_error())]
        } else {
            vec![Ok(object_meta("prefix/a"))]
        };
        let store = Arc::new(ScriptedListBackend::new(vec![first, second], vec![]));
        store
            .inner
            .put(&Path::from("prefix/a"), Bytes::new().into())
            .await
            .unwrap();
        store
            .inner
            .put(&Path::from("prefix/b"), Bytes::new().into())
            .await
            .unwrap();
        if is_partial {
            let remaining = store
                .inner
                .list_with_offset(Some(&Path::from("prefix")), &Path::from("prefix/b"))
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert!(remaining.is_empty(), "the offset hides the unseen a");
        }
        let mut storage = Storage::memory().with_test_backend(store.clone());
        storage.list_is_lexically_ordered = false;
        let stream = ListRetryStream::new_with_backoff(
            &storage,
            Some(Path::from("prefix")),
            1,
            Duration::from_millis(1),
            Duration::from_millis(1),
        );

        let items = stream.collect::<Vec<_>>().await;
        assert_eq!(store.list_calls(), expected_list_calls);
        assert_eq!(store.offset_calls(), 0);
        assert_eq!(items.len(), if is_partial { 2 } else { 1 });
        if is_partial {
            assert_eq!(items[0].as_ref().unwrap().location, Path::from("prefix/b"));
        }
        if expects_error {
            let error = items.last().unwrap().as_ref().unwrap_err();
            assert!(matches!(
                error,
                Error::Generic {
                    store: "scripted",
                    ..
                }
            ));
            assert_eq!(error.to_string(), retryable_error().to_string());
        } else {
            assert_eq!(items[0].as_ref().unwrap().location, Path::from("prefix/a"));
        }
    }

    #[tokio::test]
    async fn test_list_retry_stream_lists_and_rejects_non_retryable() {
        assert!(!ListRetryStream::is_retryable(&Error::InvalidInput {
            source: "bad".into()
        }));
        assert!(!ListRetryStream::is_retryable(&Error::NotSupported {
            source: "unsupported".into()
        }));
        let backend =
            crate::storage::backend::object_store::from_object_store(Arc::new(InMemory::new()));
        backend
            .put(&Path::from("prefix/a"), PutPayload::from_static(b"a"))
            .await
            .unwrap();
        backend
            .put(&Path::from("prefix/b"), PutPayload::from_static(b"b"))
            .await
            .unwrap();
        let storage = Storage::memory().with_test_backend(backend);
        let items: Vec<_> = ListRetryStream::new(&storage, Some(Path::from("prefix")), None, 3)
            .try_collect()
            .await
            .unwrap();
        let mut names: Vec<_> = items.into_iter().map(|m| m.location.to_string()).collect();
        names.sort();
        assert_eq!(names, vec!["prefix/a", "prefix/b"]);
    }
}
