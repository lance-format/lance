// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{future::Future, pin::Pin, sync::Arc, task::Poll, time::Duration};

use futures::{Stream, StreamExt};
use rand::Rng;
use tokio::time::Sleep;

use crate::storage::{Metadata, Path, Result as StorageResult, StorageBackend};

const DEFAULT_BASE_RETRY_DELAY: Duration = Duration::from_millis(100);
const DEFAULT_MAX_RETRY_DELAY: Duration = Duration::from_secs(5);

/// A stream that does outer retries on list operations.
///
/// This is to handle request responses that the underlying backend doesn't handle,
/// such as the error `error decoding response body` from queries to GCS.
pub struct ListRetryStream {
    backend: Arc<dyn StorageBackend>,
    current_stream: super::operations::KeyedObjects,
    prefix: Option<Path>,
    last_successful_key: Option<String>,
    is_lexically_ordered: bool,
    is_done: bool,
    max_retries: usize,
    current_retries: usize,
    retry_sleep: Option<Pin<Box<Sleep>>>,
    base_retry_delay: Duration,
    max_retry_delay: Duration,
}

impl ListRetryStream {
    pub fn new(backend: Arc<dyn StorageBackend>, prefix: Option<Path>, max_retries: usize) -> Self {
        let current_stream =
            super::operations::keyed_objects(backend.as_ref(), prefix.as_ref(), None);
        Self::with_initial_stream(backend, prefix, max_retries, current_stream)
    }

    pub(super) fn with_initial_stream(
        backend: Arc<dyn StorageBackend>,
        prefix: Option<Path>,
        max_retries: usize,
        current_stream: super::operations::KeyedObjects,
    ) -> Self {
        Self {
            backend,
            current_stream,
            prefix,
            last_successful_key: None,
            is_lexically_ordered: false,
            is_done: false,
            max_retries,
            current_retries: 0,
            retry_sleep: None,
            base_retry_delay: DEFAULT_BASE_RETRY_DELAY,
            max_retry_delay: DEFAULT_MAX_RETRY_DELAY,
        }
    }

    /// Allow retries after emitting entries when the store guarantees lexical listing order.
    ///
    /// Without this guarantee, a failed listing can only be retried before its
    /// first entry: an offset would exclude unseen entries that sort before the
    /// last emitted key.
    pub fn with_lexical_ordering(mut self, is_lexically_ordered: bool) -> Self {
        self.is_lexically_ordered = is_lexically_ordered;
        self
    }

    #[cfg(test)]
    fn new_with_backoff(
        backend: Arc<dyn StorageBackend>,
        prefix: Option<Path>,
        max_retries: usize,
        base_retry_delay: Duration,
        max_retry_delay: Duration,
    ) -> Self {
        let mut stream = Self::new(backend, prefix, max_retries);
        stream.base_retry_delay = base_retry_delay;
        stream.max_retry_delay = max_retry_delay;
        stream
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
        self.current_stream = if let Some(offset) = self.last_successful_key.as_ref() {
            super::operations::keyed_objects(
                self.backend.as_ref(),
                self.prefix.as_ref(),
                Some(offset.clone()),
            )
        } else {
            super::operations::keyed_objects(self.backend.as_ref(), self.prefix.as_ref(), None)
        };
    }
}

impl Stream for ListRetryStream {
    type Item = StorageResult<Metadata>;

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
                Poll::Ready(Some(Ok((meta, raw_key)))) => {
                    this.last_successful_key =
                        Some(raw_key.unwrap_or_else(|| meta.location.to_string()));
                    return Poll::Ready(Some(Ok(meta)));
                }
                Poll::Ready(None) => {
                    return Poll::Ready(None);
                }
                Poll::Ready(Some(Err(error))) if error.is_retryable_read() => {
                    if !this.is_lexically_ordered && this.last_successful_key.is_some() {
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
    use crate::storage::Error;
    use std::collections::VecDeque;
    use std::fmt::{Debug, Display, Formatter};

    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    use bytes::Bytes;
    use futures::{TryStreamExt, stream};
    use lance_derive::async_trait;
    use object_store::memory::InMemory;

    use crate::storage::{
        Metadata, ReadOptions, ReadResponse, StatOptions, StorageWriter, WriteCondition,
        WritePayload,
    };

    fn assert_send<T: Send>() {}

    #[test]
    fn test_list_retry_stream_send() {
        assert_send::<ListRetryStream>();
    }

    fn object_meta(path: &str) -> Metadata {
        Metadata {
            location: Path::from(path),
            last_modified: chrono::Utc::now(),
            size: 1,
            e_tag: None,
            version: None,
        }
    }

    fn retryable_error() -> Error {
        Error::Io {
            status: None,
            retryable: true,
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
        list_streams: Mutex<VecDeque<Vec<StorageResult<Metadata>>>>,
        offset_streams: Mutex<VecDeque<Vec<StorageResult<Metadata>>>>,
        list_calls: AtomicUsize,
        offset_calls: AtomicUsize,
        last_offset: Mutex<Option<Path>>,
    }

    impl ScriptedListBackend {
        fn new(
            list_streams: Vec<Vec<StorageResult<Metadata>>>,
            offset_streams: Vec<Vec<StorageResult<Metadata>>>,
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
        fn capabilities(&self) -> crate::storage::Capabilities {
            self.inner.capabilities()
        }
        async fn write(
            &self,
            location: &Path,
            bytes: WritePayload,
            opts: WriteCondition,
        ) -> StorageResult<Option<String>> {
            self.inner.write(location, bytes, opts).await
        }
        async fn writer(
            &self,
            location: &Path,
            opts: WriteCondition,
        ) -> StorageResult<Box<dyn StorageWriter>> {
            self.inner.writer(location, opts).await
        }
        async fn stat(&self, location: &Path, options: StatOptions) -> StorageResult<Metadata> {
            self.inner.stat(location, options).await
        }
        async fn read(&self, location: &Path, options: ReadOptions) -> StorageResult<ReadResponse> {
            self.inner.read(location, options).await
        }
        async fn delete(
            &self,
            targets: &[crate::storage::DeleteTarget],
        ) -> crate::storage::Result<crate::storage::DeleteReport> {
            self.inner.delete(targets).await
        }
        fn list(
            &self,
            req: crate::storage::ListRequest,
        ) -> futures::stream::BoxStream<'static, crate::storage::Result<crate::storage::ListPage>>
        {
            if let Some(offset) = req.offset.as_deref() {
                self.offset_calls.fetch_add(1, Ordering::SeqCst);
                *self.last_offset.lock().unwrap() = Some(Path::parse(offset).unwrap());
                return match self.offset_streams.lock().unwrap().pop_front() {
                    Some(results) => stream::iter(results)
                        .map_ok(|meta| crate::storage::ListPage {
                            entries: vec![crate::storage::ListEntry::Object {
                                meta,
                                raw_key: None,
                            }],
                            next_token: None,
                        })
                        .boxed(),
                    None => self.inner.list(req),
                };
            }
            self.list_calls.fetch_add(1, Ordering::SeqCst);
            let results = self
                .list_streams
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_default();
            stream::iter(results)
                .map_ok(|meta| crate::storage::ListPage {
                    entries: vec![crate::storage::ListEntry::Object {
                        meta,
                        raw_key: None,
                    }],
                    next_token: None,
                })
                .boxed()
        }
        async fn copy(&self, from: &Path, to: &Path, opts: WriteCondition) -> StorageResult<()> {
            self.inner.copy(from, to, opts).await
        }
        async fn rename(&self, from: &Path, to: &Path, opts: WriteCondition) -> StorageResult<()> {
            self.inner.rename(from, to, opts).await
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
            store.clone(),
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
        let stream = ListRetryStream::new_with_backoff(
            store.clone(),
            Some(Path::from("prefix")),
            1,
            Duration::from_millis(1),
            Duration::from_millis(1),
        )
        .with_lexical_ordering(true);

        let items = stream.collect::<Vec<_>>().await;

        assert_eq!(items.len(), 2);
        assert_eq!(items[0].as_ref().unwrap().location, Path::from("prefix/a"));
        assert_eq!(items[1].as_ref().unwrap().location, Path::from("prefix/b"));
        assert_eq!(store.list_calls(), 1);
        assert_eq!(store.offset_calls(), 1);
        assert_eq!(store.last_offset(), Some(Path::from("prefix/a")));
    }

    #[tokio::test]
    async fn test_list_retry_stream_non_retryable_errors_return_immediately() {
        let store = Arc::new(ScriptedListBackend::new(
            vec![vec![Err(not_found_error())]],
            vec![],
        ));
        let stream = ListRetryStream::new_with_backoff(
            store.clone(),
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
            .write(
                &Path::from("prefix/a"),
                Bytes::new().into(),
                Default::default(),
            )
            .await
            .unwrap();
        store
            .inner
            .write(
                &Path::from("prefix/b"),
                Bytes::new().into(),
                Default::default(),
            )
            .await
            .unwrap();
        if is_partial {
            let remaining = store
                .inner
                .list(crate::storage::ListRequest {
                    prefix: Some(Path::from("prefix")).map(|v| v.to_string()),
                    offset: Some("prefix/b".into()),
                    ..Default::default()
                })
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert!(remaining.is_empty(), "the offset hides the unseen a");
        }
        let stream = ListRetryStream::new_with_backoff(
            store.clone(),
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
            assert!(matches!(error, Error::Io { .. }));
            assert_eq!(error.to_string(), retryable_error().to_string());
        } else {
            assert_eq!(items[0].as_ref().unwrap().location, Path::from("prefix/a"));
        }
    }

    #[tokio::test]
    async fn test_list_retry_stream_lists_and_rejects_non_retryable() {
        assert!(!Error::is_retryable_read(&Error::InvalidInput {
            source: "bad".into()
        }));
        assert!(!Error::is_retryable_read(&Error::NotSupported {
            source: "unsupported".into()
        }));
        let backend =
            crate::storage::backend::object_store::from_object_store(Arc::new(InMemory::new()));
        backend
            .write(
                &Path::from("prefix/a"),
                WritePayload::from_static(b"a"),
                Default::default(),
            )
            .await
            .unwrap();
        backend
            .write(
                &Path::from("prefix/b"),
                WritePayload::from_static(b"b"),
                Default::default(),
            )
            .await
            .unwrap();
        let items: Vec<_> = ListRetryStream::new(backend, Some(Path::from("prefix")), 3)
            .with_lexical_ordering(true)
            .try_collect()
            .await
            .unwrap();
        let mut names: Vec<_> = items.into_iter().map(|m| m.location.to_string()).collect();
        names.sort();
        assert_eq!(names, vec!["prefix/a", "prefix/b"]);
    }
}
