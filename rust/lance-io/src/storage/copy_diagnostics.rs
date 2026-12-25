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
use std::future::{Future, poll_fn};
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Wake, Waker};
use std::time::Instant;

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
    pub fn get(self) -> u64 {
        self.0
    }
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
    /// The caller collected the result of a streaming write.
    Collected,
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
        poll_fn(|cx| {
            let task = tokio::task::try_id();
            operation.report(observer, CopyOperationEvent::Poll, task);
            if registered
                .as_ref()
                .is_some_and(|proxy| proxy.task != task || !proxy.parent.will_wake(cx.waker()))
            {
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
        })
        .await
    }
}
