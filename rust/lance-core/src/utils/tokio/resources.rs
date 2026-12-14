// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Experimental, unstable cross-crate resource API.
//!
//! Task ownership for cooperative memory admission.

use std::convert::Infallible;
use std::mem::{size_of, size_of_val};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;

use futures::{FutureExt, future::BoxFuture};
use tracing::Instrument;

use crate::{
    Error, Result,
    utils::memory::{MemoryLease, MemoryReserver},
};

use super::{global_cpu_runtime, spawn_cpu};

/// Extra control space per pending task, beyond closure and future sizes. Covers
/// runtime task handles, pool registration, and reservation owners inside the
/// operation's pool rather than as an unbounded per-task runtime allowance.
const TASK_CONTROL_HEADROOM_BYTES: usize = 4096;
struct TaskMemory {
    _input_owner: Arc<dyn Send + Sync>,
    _control: Box<dyn Send + Sync>,
}

/// Memory owners transferred with a CPU task's result. Keep them until that
/// result's backing allocations and retained slices are freed or transferred to
/// another accounted owner.
#[doc(hidden)]
pub struct CpuTaskResources {
    _workspace: Box<dyn MemoryLease>,
    reserved_bytes: usize,
    // Keep task control charged through workspace/owner destruction.
    _input_and_control: Arc<TaskMemory>,
}

/// A value and the memory reservations that accompany its backing allocations.
/// Field drop order frees the value before returning its allowance.
#[doc(hidden)]
pub struct MemoryOwned<T> {
    value: T,
    resources: CpuTaskResources,
}

impl<T> MemoryOwned<T> {
    /// This value's control and workspace reservations, excluding separately
    /// retained input/schema/model owners. Count an owner only once when sharing
    /// it with `Arc`. This measures reserved allowance, not physical allocation.
    ///
    /// ```
    /// # use lance_core::utils::tokio::MemoryOwned;
    /// fn retained_allowance<T>(value: &MemoryOwned<T>) -> usize {
    ///     value.reserved_bytes()
    /// }
    /// ```
    #[doc(hidden)]
    pub fn reserved_bytes(&self) -> usize {
        self.resources.reserved_bytes
    }

    /// Borrow the result while retaining all of its reservations. Any derived
    /// slice or clone must keep this owner alive; use [`Self::into_parts`] when
    /// transferring backing allocations to another consumer.
    #[doc(hidden)]
    pub fn value(&self) -> &T {
        &self.value
    }

    /// Transfer to a consumer that keeps `resources` until `value`'s backing
    /// allocations and any retained slices are freed or transferred.
    ///
    /// ```
    /// # use lance_core::utils::tokio::MemoryOwned;
    /// fn consume(result: MemoryOwned<Vec<u8>>) {
    ///     let (bytes, resources) = result.into_parts();
    ///     drop(bytes);
    ///     drop(resources);
    /// }
    /// ```
    #[doc(hidden)]
    pub fn into_parts(self) -> (T, CpuTaskResources) {
        (self.value, self.resources)
    }
}

/// A lazy CPU task whose result retains its accounting owners.
#[doc(hidden)]
pub type ResourceCpuTask<T> = BoxFuture<'static, Result<MemoryOwned<T>>>;

struct ChargedWork<F> {
    // Also preserve ownership if a queued CPU closure is dropped before running.
    work: F,
    resources: CpuTaskResources,
}

struct CpuTaskOutcome<T> {
    value: std::thread::Result<Result<T>>,
    resources: CpuTaskResources,
}

impl<T, F: FnOnce() -> Result<T>> ChargedWork<F> {
    fn execute(self) -> CpuTaskOutcome<T> {
        // Hand owners back even on a fallible result or panic. Pool release and
        // panic propagation belong to the surrounding async task, after the
        // CPU closure has returned. Cancellation also leaves this result owned.
        let value = catch_unwind(AssertUnwindSafe(self.work));
        CpuTaskOutcome {
            value,
            resources: self.resources,
        }
    }
}

struct PendingWork<F> {
    work: F,
    pool: Arc<dyn MemoryReserver>,
    stage: &'static str,
    workspace_bytes: usize,
    reserved_bytes: usize,
    memory: Arc<TaskMemory>,
}

impl<T: Send + 'static, F: FnOnce() -> Result<T> + Send + 'static> PendingWork<F> {
    async fn run(self) -> Result<MemoryOwned<T>> {
        let group = self.pool.task_group();
        let running = group
            .as_ref()
            .map(|group| group.start(self.stage))
            .transpose()?;
        // Acquire outside the CPU closure. No worker waits for memory or for
        // another pipeline stage that might require the same worker to run.
        let workspace = self.pool.reserve_lease(self.stage, self.workspace_bytes)?;
        let charged = ChargedWork {
            work: self.work,
            resources: CpuTaskResources {
                _input_and_control: self.memory,
                _workspace: workspace,
                reserved_bytes: self.reserved_bytes,
            },
        };
        // A detached blocking task drops an unclaimed result on its worker.
        // Keep an independent async driver awaiting that result even when this
        // caller is cancelled or its runtime shuts down. Native reservations
        // and retained I/O owners are consequently released outside the CPU
        // closure and its blocking-task completion path.
        let (completed, outcome) = tokio::sync::oneshot::channel();
        let driver = async move {
            let outcome = match spawn_cpu(move || {
                let outcome = if group.as_ref().is_some_and(|group| group.is_cancelled()) {
                    // Do not enter queued native work after its operation stops.
                    // Its owners still return to the async completion driver.
                    CpuTaskOutcome {
                        value: Ok(Err(Error::execution(
                            "resource CPU task cancelled before execution",
                        ))),
                        resources: charged.resources,
                    }
                } else {
                    charged.execute()
                };
                Ok::<_, Infallible>(outcome)
            })
            .await
            {
                Ok(outcome) => outcome,
                Err(never) => match never {},
            };
            // A cancelled receiver drops its unclaimed backing here, before
            // announcing completion. The channel is only used by this async
            // driver; the pure CPU closure never sends or waits.
            let _ = completed.send(outcome);
        }
        .instrument(tracing::Span::current());
        // Charge the concrete completion future separately before Tokio stores it.
        // The fixed surcharge covers opaque runtime/channel bookkeeping.
        let driver_control = self
            .pool
            .reserve("CPU completion future", size_of_val(&driver))?;
        let driver = async move {
            // Task completion includes disposition and completion-only control.
            let completion = (driver_control, running);
            driver.await;
            drop(completion);
        };
        global_cpu_runtime().spawn(driver).await.map_err(|source| {
            Error::internal(format!(
                "CPU completion driver failed: stage={}, {source}",
                self.stage
            ))
        })?;
        let outcome = outcome.await.map_err(|source| {
            Error::internal(format!(
                "CPU completion driver lost its outcome: stage={}, {source}",
                self.stage
            ))
        })?;
        let CpuTaskOutcome { value, resources } = outcome;
        let value = match value {
            Ok(result) => result?,
            Err(panic) => resume_unwind(panic),
        };
        Ok(MemoryOwned { value, resources })
    }
}

/// Prepare pure CPU work under an operation's memory pool, dispatching only when
/// polled. Admit control memory before boxing the future and workspace before
/// spawning work. Ownership survives a cancelled await and follows pending output.
///
/// `workspace_bytes` must cover audited peak temporary and result backing
/// allocations; inline task and result layout is charged separately.
/// `input_owner` must already own charges for all retained inputs; share it when
/// several tasks reference one backing. Poll tasks sequentially
/// when the operation leaves workspace for only one result at a time.
///
/// Like [`spawn_cpu`], `work` must never do I/O, wait, lock, or use channels.
///
/// ```
/// # use std::sync::Arc;
/// # use lance_core::{Result, utils::{memory::MemoryReserver, tokio::cpu_task_with_resources}};
/// # async fn example(pool: Arc<dyn MemoryReserver>) -> Result<()> {
/// let task = cpu_task_with_resources(pool, "encoded page", 1024, Arc::new(()),
///     || Ok(vec![0_u8; 1024]))?;
/// let result = task.await?;
/// assert_eq!(result.value().len(), 1024);
/// # Ok(())
/// # }
/// ```
#[doc(hidden)]
pub fn cpu_task_with_resources<T, F>(
    pool: Arc<dyn MemoryReserver>,
    stage: &'static str,
    workspace_bytes: usize,
    input_owner: Arc<dyn Send + Sync>,
    work: F,
) -> Result<ResourceCpuTask<T>>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T> + Send + 'static,
{
    // Pending futures, the independent completion driver, blocking-task storage
    // and their inline results can coexist. Count their control allocations and
    // consumer names before allocating any of those task objects.
    // Account the concrete submitted-work and result envelopes; the lazy
    // future and completion driver receive their own measured reservations.
    let control_bytes = size_of::<ChargedWork<F>>()
        .checked_add(size_of::<CpuTaskOutcome<T>>())
        // The native task result and completion channel can coexist.
        .and_then(|bytes| bytes.checked_add(size_of::<std::thread::Result<Result<T>>>()))
        .and_then(|bytes| bytes.checked_add(stage.len()))
        .and_then(|bytes| bytes.checked_add(TASK_CONTROL_HEADROOM_BYTES))
        .ok_or_else(|| Error::invalid_input("CPU task control size overflow"))?;
    let reserved_bytes = control_bytes.checked_add(workspace_bytes).ok_or_else(|| {
        Error::invalid_input(format!("CPU task total size overflow: stage={stage}, control_bytes={control_bytes}, workspace_bytes={workspace_bytes}"))
    })?;
    let control = pool.reserve("CPU task control", control_bytes)?;
    let memory = Arc::new(TaskMemory {
        _input_owner: input_owner,
        _control: control,
    });
    let pool_for_future = pool.clone();
    let future = PendingWork {
        work,
        pool,
        stage,
        workspace_bytes,
        reserved_bytes,
        memory,
    }
    .run();
    let future_control = pool_for_future.reserve("CPU task control", size_of_val(&future))?;
    Ok(async move {
        let result = future.await;
        drop(future_control);
        result
    }
    .boxed())
}
