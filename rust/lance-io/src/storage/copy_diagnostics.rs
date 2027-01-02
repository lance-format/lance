// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Optional, file-scoped observations of bulk copy futures.
//!
//! Attach a callback with [`CopyObserver::operation_observer`](super::CopyObserver::operation_observer).
//! Each invocation of the factory scopes a copy of one source to one destination. Join events
//! by operation ID within a process. Tokio task IDs can be absent outside spawned tasks, and
//! the read and write branches of a copy may share a task. Wakes are attributed to the waker
//! registered at poll time. A later poll can register a different waker.
//!
//! HTTP events cover Lance native and standalone metering connectors. Each dispatch
//! identifies one attempt, including retries. Server receipt remains unknown without
//! a unique match in service logs. Missing events alone cannot establish what happened.
//! Backoff and permit events cover Lance-owned waits.
//!
//! Credential events cover storage options refresh gates and the AWS SDK credential
//! adapter. Each cache ID identifies an anonymous cache instance within the process.
//! It carries no information about the cloud provider or the reason for refreshing.
//! Nested caches have distinct IDs. External transports and credential providers can
//! correlate their own observations with [`CopyOperationId::current`].

use std::future::{Future, poll_fn};
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Wake, Waker};
use std::time::Instant;

#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
use object_store::client::{HttpClient, HttpError, HttpRequest, HttpResponse, HttpResponseBody};
use tokio::task::Id;

/// One Lance operation. Range ends are exclusive and part indices start at zero.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CopyOperation {
    SourceMetadata,
    ReadRange { start: usize, end: usize },
    OpenStream,
    ReadStream { offset: usize },
    Write { offset: usize },
    Shutdown,
    SinglePut,
    CreateMultipart,
    UploadPart { index: u16, bytes: usize },
    CompleteMultipart,
    NativeCopy,
    DestinationMetadata,
}

/// A process-local identifier for joining a copy observation to lower-level diagnostics.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CopyOperationId(u64);

impl CopyOperationId {
    /// The current operation while Lance polls an observed future. A transport or
    /// credential provider spawning a task can capture this ID before spawning.
    ///
    /// ```
    /// use lance_io::storage::copy_diagnostics::CopyOperationId;
    /// let operation = CopyOperationId::current().map(CopyOperationId::get);
    /// ```
    pub fn current() -> Option<Self> {
        CURRENT.try_with(|(operation, _)| operation.id).ok()
    }

    /// Numeric identifier for structured diagnostics.
    pub fn get(self) -> u64 {
        self.0
    }
}

tokio::task_local! { static CURRENT: (Operation, CopyOperationObserver); }

#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
pub(super) async fn execute_http_attempt(
    client: &HttpClient,
    request: HttpRequest,
) -> Result<HttpResponse, HttpError> {
    let Some((attempt, operation, observer)) = start_http_attempt() else {
        return client.execute(request).await;
    };
    let response = client.execute(request).await.inspect_err(|_| {
        operation.report(
            &observer,
            CopyOperationEvent::HttpError { attempt },
            tokio::task::try_id(),
        );
    })?;
    operation.report(
        &observer,
        CopyOperationEvent::HttpResponse {
            attempt,
            status: response.status().as_u16(),
            request_id: provider_request_id(response.headers()).map(str::to_owned),
        },
        tokio::task::try_id(),
    );

    // The caller may consume the body after the dispatching operation has returned.
    Ok(response.map(|inner| {
        HttpResponseBody::new(ObservedBody {
            inner,
            attempt,
            operation,
            observer: Some(observer),
        })
    }))
}

#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
struct ObservedBody {
    inner: HttpResponseBody,
    attempt: u64,
    operation: Operation,
    observer: Option<CopyOperationObserver>,
}

#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
impl http_body::Body for ObservedBody {
    type Data = bytes::Bytes;
    type Error = HttpError;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        use std::task::Poll;

        let frame = std::task::ready!(std::pin::Pin::new(&mut self.inner).poll_frame(cx));
        if matches!(frame, None | Some(Err(_)))
            && let Some(observer) = self.observer.take()
        {
            self.operation.report(
                &observer,
                CopyOperationEvent::HttpBodyReturned {
                    attempt: self.attempt,
                    success: frame.is_none(),
                },
                tokio::task::try_id(),
            );
        }
        Poll::Ready(frame)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}

#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
fn provider_request_id(headers: &http::HeaderMap) -> Option<&str> {
    // Proxies can repeat or combine fields. Never pick one of several possible IDs.
    let mut id = None;
    for name in ["x-amz-request-id", "x-ms-request-id", "x-goog-request-id"] {
        for value in headers.get_all(name) {
            let value = value.to_str().ok()?;
            if value.is_empty()
                || value.bytes().any(|b| b.is_ascii_whitespace() || b == b',')
                || id.is_some_and(|previous| previous != value)
            {
                return None;
            }
            id = Some(value);
        }
    }
    id
}

#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
fn start_http_attempt() -> Option<(u64, Operation, CopyOperationObserver)> {
    CURRENT
        .try_with(|(operation, observer)| {
            static NEXT_ATTEMPT: AtomicU64 = AtomicU64::new(1);
            let attempt = NEXT_ATTEMPT.fetch_add(1, Ordering::Relaxed);
            operation.report(
                observer,
                CopyOperationEvent::HttpDispatch { attempt },
                tokio::task::try_id(),
            );
            (attempt, *operation, observer.clone())
        })
        .ok()
}

pub(crate) fn next_credential_cache_id() -> u64 {
    static NEXT_CACHE: AtomicU64 = AtomicU64::new(1);
    NEXT_CACHE.fetch_add(1, Ordering::Relaxed)
}

/// Captures the operation before suspension so dropping a guard on cancellation
/// can report the resource release even outside the original task-local scope.
pub(crate) fn credential_lock_acquired(cache: u64) -> impl Drop {
    struct Ownership(Option<(Operation, CopyOperationObserver)>, u64);
    impl Drop for Ownership {
        fn drop(&mut self) {
            if let Some((operation, observer)) = &self.0 {
                operation.report(
                    observer,
                    CopyOperationEvent::CredentialLockReleasing { cache: self.1 },
                    tokio::task::try_id(),
                );
            }
        }
    }
    let scope = CURRENT
        .try_with(|(operation, observer)| {
            operation.report(
                observer,
                CopyOperationEvent::CredentialLockAcquired { cache },
                tokio::task::try_id(),
            );
            (*operation, observer.clone())
        })
        .ok();
    Ownership(scope, cache)
}

pub(crate) fn record_current(event: impl FnOnce() -> CopyOperationEvent) {
    let _ = CURRENT.try_with(|(operation, observer)| {
        operation.report(observer, event(), tokio::task::try_id());
    });
}

/// Client-side future lifecycle. Polls and wakes indicate scheduling activity only.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CopyOperationEvent {
    Submitted,
    Poll,
    /// The waker supplied to this future was invoked. Other sources can also wake its task.
    Wake,
    Returned {
        success: bool,
    },
    /// The writer reaped this part's result from its join set.
    Collected,
    /// An acquisition of a Lance AIMD token began or returned.
    PermitWaiting,
    PermitAcquired,
    /// A Lance retry loop is about to sleep before its next attempt.
    Backoff {
        duration: std::time::Duration,
    },
    /// Lance handed one request to its configured HTTP transport.
    HttpDispatch {
        attempt: u64,
    },
    /// The transport returned response headers. The request ID is present only when
    /// all recognized provider request ID values are usable and agree.
    HttpResponse {
        attempt: u64,
        status: u16,
        request_id: Option<String>,
    },
    HttpError {
        attempt: u64,
    },
    /// The response body reached EOF or returned a read error. Success refers to
    /// the read, regardless of HTTP status. Dropping an unread or partial body emits no event.
    /// This can follow the dispatching operation's return for streaming reads.
    HttpBodyReturned {
        attempt: u64,
        success: bool,
    },
    /// A caller is acquiring a refresh lock. It may find fresh options after acquiring it.
    CredentialLockWaiting {
        cache: u64,
    },
    /// The caller holds the refresh lock. A cache recheck can avoid a provider call.
    CredentialLockAcquired {
        cache: u64,
    },
    /// The owner is releasing the refresh lock, including on cancellation.
    CredentialLockReleasing {
        cache: u64,
    },
    /// The lock owner is calling the provider. Cancellation can release the lock
    /// without a corresponding provider return.
    CredentialRefreshStarted {
        cache: u64,
    },
    /// The provider returned under the refresh lock. Success describes the provider result.
    CredentialRefreshReturned {
        cache: u64,
        success: bool,
    },
}

/// A single event. `task` identifies the polling, submitting or collecting Tokio task
/// when available. For a wake it identifies the task that registered the waker.
#[derive(Clone, Debug)]
pub struct CopyObservation {
    pub id: CopyOperationId,
    pub operation: CopyOperation,
    pub event: CopyOperationEvent,
    pub at: Instant,
    pub task: Option<Id>,
}

/// A callback for a single source/destination pair. Invocations from independent tasks
/// can overlap. Implementations must return promptly, including on the wake path.
pub type CopyOperationObserver = Arc<dyn Fn(CopyObservation) + Send + Sync>;

#[derive(Clone, Default)]
pub(crate) struct CopyDiagnostics(pub(crate) Option<CopyOperationObserver>);

#[derive(Clone, Copy)]
pub(crate) struct Operation {
    id: CopyOperationId,
    kind: CopyOperation,
}

impl Operation {
    fn report(self, observer: &CopyOperationObserver, event: CopyOperationEvent, task: Option<Id>) {
        observer(CopyObservation {
            id: self.id,
            operation: self.kind,
            event,
            at: Instant::now(),
            task,
        });
    }
}

struct OperationWaker {
    parent: Waker,
    task: Option<Id>,
    operation: Operation,
    observer: CopyOperationObserver,
}

impl Wake for OperationWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.operation
            .report(&self.observer, CopyOperationEvent::Wake, self.task);
        self.parent.wake_by_ref();
    }
}

impl CopyDiagnostics {
    #[cfg(test)]
    pub(crate) fn recording() -> (Self, Arc<std::sync::Mutex<Vec<CopyObservation>>>) {
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = events.clone();
        (
            Self(Some(Arc::new(move |event| {
                captured.lock().unwrap().push(event)
            }))),
            events,
        )
    }

    pub(crate) fn submit(&self, kind: CopyOperation) -> Option<Operation> {
        let observer = self.0.as_ref()?;
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let operation = Operation {
            id: CopyOperationId(NEXT_ID.fetch_add(1, Ordering::Relaxed)),
            kind,
        };
        operation.report(
            observer,
            CopyOperationEvent::Submitted,
            tokio::task::try_id(),
        );
        Some(operation)
    }

    pub(crate) fn in_scope<T>(&self, operation: Option<Operation>, f: impl FnOnce() -> T) -> T {
        match (&self.0, operation) {
            (Some(observer), Some(operation)) => {
                CURRENT.sync_scope((operation, observer.clone()), f)
            }
            _ => f(),
        }
    }

    pub(crate) fn collected(&self, operation: Option<Operation>) {
        if let (Some(observer), Some(operation)) = (&self.0, operation) {
            operation.report(
                observer,
                CopyOperationEvent::Collected,
                tokio::task::try_id(),
            );
        }
    }

    pub(crate) async fn run<T, E>(
        &self,
        kind: CopyOperation,
        future: impl Future<Output = Result<T, E>>,
    ) -> Result<T, E> {
        self.run_submitted(self.submit(kind), future).await
    }

    pub(crate) async fn run_submitted<T, E>(
        &self,
        operation: Option<Operation>,
        future: impl Future<Output = Result<T, E>>,
    ) -> Result<T, E> {
        let (Some(observer), Some(operation)) = (&self.0, operation) else {
            return future.await;
        };
        let mut future = pin!(future);
        let mut registered: Option<Arc<OperationWaker>> = None;
        CURRENT
            .scope(
                (operation, observer.clone()),
                poll_fn(|cx| {
                    let task = tokio::task::try_id();
                    operation.report(observer, CopyOperationEvent::Poll, task);
                    if registered.as_ref().is_some_and(|proxy| {
                        proxy.task != task || !proxy.parent.will_wake(cx.waker())
                    }) {
                        registered = None;
                    }
                    let proxy = registered.get_or_insert_with(|| {
                        Arc::new(OperationWaker {
                            parent: cx.waker().clone(),
                            task,
                            operation,
                            observer: observer.clone(),
                        })
                    });
                    let waker = Waker::from(proxy.clone());
                    let result = future.as_mut().poll(&mut Context::from_waker(&waker));
                    if let std::task::Poll::Ready(value) = &result {
                        operation.report(
                            observer,
                            CopyOperationEvent::Returned {
                                success: value.is_ok(),
                            },
                            task,
                        );
                    }
                    result
                }),
            )
            .await
    }
}

#[cfg(all(test, any(feature = "aws", feature = "azure", feature = "gcp")))]
mod tests {
    use super::*;
    use bytes::Bytes;
    use object_store::client::{HttpErrorKind, HttpRequestBody, HttpResponseBody, HttpService};
    use rstest::rstest;

    const AWS: &str = "x-amz-request-id";
    const AZURE: &str = "x-ms-request-id";
    const GCS: &str = "x-goog-request-id";

    #[derive(Debug)]
    enum ResponseFixture {
        Response(&'static [(&'static str, &'static [u8])]),
        Interrupted,
    }

    #[lance_derive::async_trait]
    impl HttpService for ResponseFixture {
        async fn call(&self, _: HttpRequest) -> Result<HttpResponse, HttpError> {
            let Self::Response(fields) = *self else {
                return Err(HttpError::new(
                    HttpErrorKind::Interrupted,
                    std::io::Error::other("injected failure"),
                ));
            };
            let mut response = http::Response::builder().status(503);
            for &(name, value) in fields {
                response = response.header(name, value);
            }
            Ok(response.body(HttpResponseBody::from(Bytes::new())).unwrap())
        }
    }

    #[rstest]
    #[case::single(ResponseFixture::Response(&[(AZURE, b"abc")]), Some("abc"))]
    #[case::identical(ResponseFixture::Response(&[(AWS, b"abc"), (AWS, b"abc"), (GCS, b"abc")]), Some("abc"))]
    #[case::conflicting_duplicates(ResponseFixture::Response(&[(GCS, b"abc"), (GCS, b"def")]), None)]
    #[case::conflicting_names(ResponseFixture::Response(&[(AWS, b"abc"), (AZURE, b"def")]), None)]
    #[case::empty(ResponseFixture::Response(&[(GCS, b"")]), None)]
    #[case::whitespace(ResponseFixture::Response(&[(GCS, b" \t")]), None)]
    #[case::invalid_bytes(ResponseFixture::Response(&[(AWS, b"\xff"), (GCS, b"abc")]), None)]
    #[case::mixed_empty(ResponseFixture::Response(&[(AWS, b"abc"), (AWS, b"")]), None)]
    #[case::combined(ResponseFixture::Response(&[(AZURE, b"abc,def")]), None)]
    #[case::upload_only(ResponseFixture::Response(&[("x-guploader-uploadid", b"abc")]), None)]
    #[case::transport_error(ResponseFixture::Interrupted, None)]
    #[tokio::test]
    async fn observed_http_attempt(
        #[case] fixture: ResponseFixture,
        #[case] expected_id: Option<&str>,
    ) {
        let has_response = matches!(fixture, ResponseFixture::Response(_));
        let client = HttpClient::new(fixture);
        let (diagnostics, events) = CopyDiagnostics::recording();
        let result = diagnostics
            .run(
                CopyOperation::SourceMetadata,
                execute_http_attempt(&client, http::Request::new(HttpRequestBody::empty())),
            )
            .await;
        let events = events.lock().unwrap();
        let mut transport = events.iter().filter_map(|op| match &op.event {
            CopyOperationEvent::HttpDispatch { .. }
            | CopyOperationEvent::HttpResponse { .. }
            | CopyOperationEvent::HttpError { .. } => Some(&op.event),
            _ => None,
        });
        let Some(CopyOperationEvent::HttpDispatch { attempt }) = transport.next() else {
            panic!("missing dispatch");
        };
        if has_response {
            assert_eq!(result.unwrap().status(), 503);
            assert!(
                matches!(transport.next(), Some(CopyOperationEvent::HttpResponse {
                attempt: returned, status: 503, request_id
            }) if returned == attempt && request_id.as_deref() == expected_id)
            );
        } else {
            assert!(
                matches!(result, Err(error) if matches!(error.kind(), HttpErrorKind::Interrupted))
            );
            assert!(
                matches!(transport.next(), Some(CopyOperationEvent::HttpError { attempt: failed }) if failed == attempt)
            );
        }
        assert!(transport.next().is_none());
    }
}
