// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Execution resources shared by all stages of one index operation.
//!
//! Trainers and maintenance paths must implement the owned resource contract
//! before accepting bounded execution; unsupported routes decline explicitly.
//! Constructing a context alone does not bound an index build.
//!
//! Accounting is cooperative: callers reserve before allocating and retain the
//! reservation until the allocation is released. It does not measure process RSS,
//! existing caches, or caller-owned inputs. Infallible DataFusion `grow` calls are
//! accounting notifications, so bounded operators must use `try_grow` instead.

pub mod admission;
mod output;
mod parameters;
mod statistics;

pub use output::IndexBuildOutput;
pub use statistics::{IndexBuildResourceStats, IndexBuildStatistics};
use statistics::{MeasuredMemoryPool, MemoryUsage};

use admission::{IndexBuildGrant, process_index_build_coordinator, resolve_index_build_options};

use std::fmt::{self, Display};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use datafusion_common::{DataFusionError, Result as DataFusionResult};
use datafusion_execution::{
    disk_manager::{DiskManager, DiskManagerBuilder, DiskManagerMode},
    memory_pool::{
        FairSpillPool, MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
        UnboundedMemoryPool,
    },
    runtime_env::{RuntimeEnv, RuntimeEnvBuilder},
};
use lance_core::{
    Error, Result,
    utils::memory::{MemoryLease, MemoryReserver},
};
use lance_io::spill::{PreparedSpillIo, SpillResources, SpillStore};
use tokio::sync::Notify;

/// Execution-only limits for one create or optimize invocation.
///
/// Omitted limits retain existing behavior in the absence of a process policy.
/// Limits must be positive. These values must never be saved in index metadata.
///
/// ```
/// use lance_index_core::resources::IndexBuildOptions;
/// let options = IndexBuildOptions {
///     memory_limit_bytes: Some(256 * 1024 * 1024),
///     spill_limit_bytes: Some(1024 * 1024 * 1024),
/// };
/// options.validate()?;
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexBuildOptions {
    /// Total operation grant in bytes, including runtime headroom; None uses the
    /// process default if installed and otherwise preserves existing tuning.
    pub memory_limit_bytes: Option<usize>,
    /// Maximum temporary index bytes; None preserves existing scratch policy.
    pub spill_limit_bytes: Option<u64>,
}

/// Numeric FTS preflight, without materializing tokenizer configuration.
/// Use [`Self::parse`] before admission to bound scratch for escaped field names.
/// The Serde implementation is retained for callers that already bound their input.
///
/// ```
/// # use lance_index_core::resources::FtsMemoryLimit;
/// let limit = FtsMemoryLimit::parse(r#"{"memory_limit":64}"#)?;
/// assert_eq!(limit.memory_limit_mb, Some(64));
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(serde::Deserialize)]
pub struct FtsMemoryLimit {
    /// Explicit legacy MiB setting, before applying any process default.
    #[serde(rename = "memory_limit", alias = "worker_memory_limit_mb")]
    pub memory_limit_mb: Option<usize>,
}

impl IndexBuildOptions {
    /// Reject zero limits before creating streams, models, or output files.
    pub fn validate(&self) -> Result<()> {
        if self.memory_limit_bytes == Some(0) {
            return Err(Error::invalid_input(
                "memory_limit_bytes=0 must be positive",
            ));
        }
        if self.spill_limit_bytes == Some(0) {
            return Err(Error::invalid_input("spill_limit_bytes=0 must be positive"));
        }
        Ok(())
    }

    /// Resolve the older FTS memory limit (MiB), rejecting simultaneous settings.
    /// Environment defaults should only be applied after resolving explicit values.
    pub fn with_fts_memory_limit_mb(mut self, memory_limit_mb: Option<usize>) -> Result<Self> {
        if let Some(memory_limit_mb) = memory_limit_mb {
            if self.memory_limit_bytes.is_some() {
                return Err(Error::invalid_input(format!(
                    "FTS memory_limit_mb={memory_limit_mb} conflicts with memory_limit_bytes={:?}",
                    self.memory_limit_bytes
                )));
            }
            self.memory_limit_bytes =
                Some(memory_limit_mb.checked_mul(1024 * 1024).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "FTS memory_limit_mb={memory_limit_mb} overflows bytes"
                    ))
                })?);
        }
        self.validate()?;
        Ok(self)
    }

    /// Whether this invocation requires resource-aware execution.
    pub fn is_bounded(&self) -> bool {
        self.memory_limit_bytes.is_some() || self.spill_limit_bytes.is_some()
    }

    /// Refuse operation limits for a stage without bounded execution support.
    #[doc(hidden)]
    pub fn require_unbounded(&self, stage: &str) -> Result<()> {
        if self.is_bounded() {
            return Err(Error::not_supported(format!(
                "index build stage '{stage}' does not support memory_limit_bytes={:?}, spill_limit_bytes={:?}",
                self.memory_limit_bytes, self.spill_limit_bytes
            )));
        }
        Ok(())
    }
}

/// Bookkeeping and runtime allowance deducted from a finite operation grant.
/// This covers the resource context and small control structures, not decoded
/// data or operator buffers, which must reserve from the operator pool.
pub const INDEX_BUILD_RUNTIME_HEADROOM_BYTES: usize = 64 * 1024;

/// Shared resources for one invocation and all its child stages.
///
/// Clone the `Arc` to share resources; constructing another context creates
/// another allowance and must not be used for nested stages. Consumers, tasks,
/// and retained buffers must keep their reservations and context alive.
pub struct IndexBuildResources {
    tasks: Arc<SpillJobs>,
    statistics: IndexBuildStatistics,
    outputs: Arc<output::OutputRegistry>,
    options: IndexBuildOptions,
    pool: Arc<dyn MemoryPool>,
    scratch: Arc<dyn SpillStore>,
    writer_resources: Arc<IndexSpillMemoryPool>,
    runtime: Arc<RuntimeEnv>,
    grant: Option<Arc<IndexBuildGrant>>,
}

impl fmt::Debug for IndexBuildResources {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IndexBuildResources")
            .field("options", &self.options)
            .field("pool", &self.pool)
            .finish_non_exhaustive()
    }
}

impl IndexBuildResources {
    /// Resolve resources before materialization. A finite scratch option uses a
    /// fresh operation-scoped allowance on the supplied store. Native DataFusion
    /// spilling is disabled whenever either limit is set because its post-write
    /// checks and reader ownership do not enforce the resource contract.
    /// The bounded runtime also disables its DataFusion caches.
    /// Native DataFusion sorts remain memory-only. Resource-owned scalar sorts
    /// use the shared scratch store instead; no second full disk allowance is
    /// created.
    /// This synchronous constructor refuses an installed process policy; use
    /// [`Self::acquire`] to obtain its grant. Creating a standalone context closes
    /// the process configuration window, including when its limits are omitted.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_index_core::resources::{IndexBuildOptions, IndexBuildResources};
    /// # use lance_io::spill::LocalSpillStore;
    /// let scratch = Arc::new(LocalSpillStore::default());
    /// let resources = IndexBuildResources::try_new(IndexBuildOptions::default(), scratch)?;
    /// assert!(!resources.options().is_bounded());
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn try_new(options: IndexBuildOptions, scratch: Arc<dyn SpillStore>) -> Result<Arc<Self>> {
        options.validate()?;
        admission::check_unscoped_index_build("standalone index resource context")?;
        Self::with_grant(options, scratch, None)
    }

    /// Resolve the process policy at operation entry and wait for its complete
    /// grant before constructing pools or scratch state. No input is accepted
    /// here: callers must defer scanning and ownership transfer until admission.
    /// Child stages clone the resulting context instead of acquiring again.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_index_core::resources::{IndexBuildOptions, IndexBuildResources};
    /// # use lance_io::spill::SpillStore;
    /// # async fn example(scratch: Arc<dyn SpillStore>) -> lance_core::Result<()> {
    /// let resources = IndexBuildResources::acquire(IndexBuildOptions {
    ///     memory_limit_bytes: Some(128 * 1024 * 1024),
    ///     ..Default::default()
    /// }, scratch).await?;
    /// let reservation = resources.reservation("model", false);
    /// reservation.try_grow(4096).map_err(|error| lance_core::Error::External {
    ///     source: Box::new(error),
    /// })?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn acquire(
        options: IndexBuildOptions,
        scratch: Arc<dyn SpillStore>,
    ) -> Result<Arc<Self>> {
        let coordinator = process_index_build_coordinator();
        if let Some(coordinator) = &coordinator {
            coordinator.check_callback_origin()?;
        }
        let options = resolve_index_build_options(options, coordinator.as_deref())?;
        let grant = if let Some(coordinator) = coordinator {
            Some(coordinator.admit(options.memory_limit_bytes).await?)
        } else {
            None
        };
        Self::with_grant(options, scratch, grant)
    }

    fn with_grant(
        options: IndexBuildOptions,
        scratch: Arc<dyn SpillStore>,
        grant: Option<Arc<IndexBuildGrant>>,
    ) -> Result<Arc<Self>> {
        options.validate()?;
        let pool: Arc<dyn MemoryPool> = if let Some(limit) = options.memory_limit_bytes {
            // Creation, drain and directory cleanup use the existing task/lifetime
            // machinery. Per-file cleanup ownership is charged by the spill store.
            let runtime_headroom = INDEX_BUILD_RUNTIME_HEADROOM_BYTES;
            let operator_limit = limit.checked_sub(runtime_headroom)
                .filter(|limit| *limit > 0)
                .ok_or_else(|| Error::External {
                    source: Box::new(DataFusionError::ResourcesExhausted(format!(
                        "index build stage 'runtime headroom': requested_bytes={}, budget_bytes={limit}, available_bytes={limit}, runtime_headroom_bytes={runtime_headroom}",
                        runtime_headroom + 1
                    ))),
                })?;
            Arc::new(BuildMemoryPool::new(operator_limit))
        } else {
            Arc::new(UnboundedMemoryPool::default())
        };
        let memory = Arc::new(MemoryUsage::default());
        let pool: Arc<dyn MemoryPool> = Arc::new(MeasuredMemoryPool {
            inner: pool,
            usage: memory.clone(),
            grant: grant.clone(),
            updates: Mutex::new(()),
        });
        let tasks = Arc::new(SpillJobs::default());
        let scratch_resources = Arc::new(IndexSpillMemoryPool {
            pool: pool.clone(),
            tasks: tasks.clone(),
        });
        let (scratch, spill) = if options.is_bounded() {
            let (scratch, metrics) = scratch
                .scope_with_resources(options.spill_limit_bytes, scratch_resources.clone())?;
            (scratch, Some(metrics))
        } else {
            (scratch, None)
        };
        let mut runtime_builder = RuntimeEnvBuilder::new().with_memory_pool(pool.clone());
        if options.is_bounded() {
            runtime_builder = runtime_builder
                .with_disk_manager_builder(
                    DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
                )
                .with_metadata_cache_limit(0)
                .with_object_list_cache_limit(0)
                .with_file_statistics_cache_limit(0);
        }
        let runtime = runtime_builder
            .build_arc()
            .map_err(|source| Error::External {
                source: Box::new(source),
            })?;
        let statistics = IndexBuildStatistics {
            memory,
            tasks: tasks.clone(),
            spill,
            admission_wait: grant
                .as_ref()
                .map(|grant| grant.admission_wait())
                .unwrap_or_default(),
        };
        Ok(Arc::new(Self {
            statistics,
            tasks,
            outputs: Arc::new(output::OutputRegistry::default()),
            grant,
            options,
            pool,
            scratch,
            writer_resources: scratch_resources,
            runtime,
        }))
    }

    /// Execute callbacks in the operation's admission scope. Awaited reentrant
    /// top-level admission fails rather than waiting behind this operation.
    pub async fn scope<F: std::future::Future>(&self, future: F) -> F::Output {
        if let Some(grant) = &self.grant {
            grant.scope(future).await
        } else {
            future.await
        }
    }

    /// Run one invocation and drain its dispatched scratch I/O before returning.
    /// Completion and cancellation close scratch dispatch. Started jobs and
    /// their reservations can outlive a dropped invocation future.
    /// Child stages use [`Self::scope`] to share this invocation.
    ///
    /// ```
    /// # use lance_index_core::resources::IndexBuildResources;
    /// # async fn example(resources: &IndexBuildResources) -> lance_core::Result<()> {
    /// resources.run(async { Ok(()) }).await
    /// # }
    /// ```
    pub async fn run<T>(&self, future: impl std::future::Future<Output = Result<T>>) -> Result<T> {
        self.outputs.begin()?;
        let mut cancellation = CancelInvocation {
            tasks: &self.tasks,
            outputs: &self.outputs,
            armed: true,
        };
        let result = self.scope(future).await;
        self.tasks.cancel();
        self.tasks.wait().await;
        self.outputs.finish(result.is_ok());
        cancellation.armed = false;
        result
    }

    /// Join a parent invocation, or own cleanup when called as a standalone stage.
    /// A fresh context still permits only one top-level invocation. Child stages
    /// leave publication and task completion to their parent.
    ///
    /// ```
    /// # use lance_index_core::resources::IndexBuildResources;
    /// # async fn example(resources: &IndexBuildResources) -> lance_core::Result<()> {
    /// resources.run_child(async { Ok(()) }).await
    /// # }
    /// ```
    pub async fn run_child<T>(
        &self,
        future: impl std::future::Future<Output = Result<T>>,
    ) -> Result<T> {
        if self.outputs.is_building() {
            self.scope(future).await
        } else {
            self.run(future).await
        }
    }

    /// Register an output for publication and failed-build cleanup. During an
    /// active invocation, `path` must be a platform-native absolute path. Create
    /// the file at that path with no-replace semantics and retain exclusive
    /// ownership until cleanup or publication completes. Acknowledge successful
    /// creation through [`IndexBuildOutput::published`].
    /// Raw stage helpers outside [`Self::run`] retain their existing output policy.
    ///
    /// ```
    /// # use std::path::Path;
    /// # use lance_index_core::resources::IndexBuildResources;
    /// # fn example(resources: &IndexBuildResources, absolute_index_dir: &Path) -> lance_core::Result<()> {
    /// let path = absolute_index_dir.join("data.lance");
    /// let _owner = resources.output_lifecycle(&path)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn output_lifecycle(
        &self,
        path: &std::path::Path,
    ) -> Result<Option<Arc<IndexBuildOutput>>> {
        self.outputs.register(path, self)
    }

    /// Preserve complete output once metadata publication may have started.
    /// A cancelled commit await cannot establish whether publication succeeded;
    /// uncertain complete orphans remain eligible for normal dataset cleanup.
    ///
    /// ```
    /// # use lance_index_core::resources::IndexBuildResources;
    /// # fn example(resources: &IndexBuildResources) {
    /// resources.mark_publication_started();
    /// # }
    /// ```
    pub fn mark_publication_started(&self) {
        self.outputs.publishing();
    }

    /// Permit cleanup after a write-once publication was verified to belong
    /// to another invocation.
    #[doc(hidden)]
    pub fn mark_publication_conflicted(&self) {
        self.outputs.publication_conflicted();
    }

    /// Resolved limits, including the full grant rather than only operator bytes.
    pub fn options(&self) -> &IndexBuildOptions {
        &self.options
    }

    /// Identical pool to inject into every training scan and internal sort.
    pub fn memory_pool(&self) -> &Arc<dyn MemoryPool> {
        &self.pool
    }

    /// Observe counters without retaining this invocation or its admission grant.
    ///
    /// ```
    /// # use lance_index_core::resources::IndexBuildResources;
    /// # fn example(resources: &IndexBuildResources) {
    /// let statistics = resources.statistics();
    /// assert_eq!(statistics.snapshot().accounted_memory_bytes, resources.memory_pool().reserved());
    /// # }
    /// ```
    pub fn statistics(&self) -> IndexBuildStatistics {
        self.statistics.clone()
    }

    /// Scratch shared by native index stages throughout this operation.
    pub fn spill_store(&self) -> &Arc<dyn SpillStore> {
        &self.scratch
    }

    /// Allocation and dispatch owner for resource-aware writers. It is the
    /// same owner installed on this invocation's bounded scratch scope.
    #[doc(hidden)]
    pub fn writer_resources(&self) -> Arc<dyn SpillResources> {
        self.writer_resources.clone()
    }

    /// Admit file reads from the same pool as build workspace.
    #[doc(hidden)]
    pub fn payload_read_budget(&self) -> Arc<dyn lance_io::scheduler::PayloadReadBudget> {
        self.writer_resources.clone()
    }

    /// The operation pool used for scalar workspaces and retained batches.
    #[doc(hidden)]
    pub fn scratch_memory_pool(&self) -> Arc<dyn MemoryReserver> {
        self.writer_resources.clone()
    }

    /// One DataFusion runtime for this operation. Forward it to every execution
    /// so all operators draw from the build pool and share the disk policy.
    pub fn runtime_env(&self) -> &Arc<RuntimeEnv> {
        &self.runtime
    }

    /// DataFusion's scratch manager. It refuses native spill for bounded builds.
    pub fn disk_manager(&self) -> &Arc<DiskManager> {
        &self.runtime.disk_manager
    }

    /// Register a stage. Grow the returned reservation with `try_grow` before
    /// allocating, and keep it alive as long as any backing allocation is retained.
    pub fn reservation(&self, stage: impl Into<String>, can_spill: bool) -> MemoryReservation {
        MemoryConsumer::new(stage)
            .with_can_spill(can_spill)
            .register(&self.pool)
    }

    /// Reject a trainer or maintenance route that has not implemented accounting.
    pub fn require_unbounded(&self, stage: &str) -> Result<()> {
        self.options.require_unbounded(stage)
    }
}

struct CancelInvocation<'a> {
    tasks: &'a SpillJobs,
    outputs: &'a output::OutputRegistry,
    armed: bool,
}

impl Drop for CancelInvocation<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.tasks.cancel();
            self.outputs.finish(false);
        }
    }
}

// Allowance for the blocking job's task, handle, and completion state.
const SPILL_JOB_BYTES: usize = 1024;

#[derive(Debug)]
struct IndexSpillMemoryPool {
    pool: Arc<dyn MemoryPool>,
    tasks: Arc<SpillJobs>,
}

struct BuildMemoryLease(MemoryReservation);

impl MemoryLease for BuildMemoryLease {
    fn try_shrink(&mut self, bytes: usize) -> Result<bool> {
        let released = self
            .0
            .size()
            .checked_sub(bytes)
            .ok_or_else(|| Error::invalid_input("cannot grow a workspace by shrinking it"))?;
        self.0.shrink(released);
        Ok(true)
    }
}

impl MemoryReserver for IndexSpillMemoryPool {
    fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>> {
        SpillResources::reserve(self, stage, bytes)
    }

    fn reserve_lease(&self, stage: &str, bytes: usize) -> Result<Box<dyn MemoryLease>> {
        let reservation = MemoryConsumer::new(stage).register(&self.pool);
        reservation
            .try_grow(bytes)
            .map_err(|error| Error::External {
                source: Box::new(error),
            })?;
        Ok(Box::new(BuildMemoryLease(reservation)))
    }

    fn memory_limit_bytes(&self) -> Option<usize> {
        match self.pool.memory_limit() {
            MemoryLimit::Finite(bytes) => Some(bytes),
            _ => None,
        }
    }

    fn is_capacity_error(&self, error: &Error) -> bool {
        matches!(error, Error::External { source }
            if matches!(source.downcast_ref::<DataFusionError>(), Some(DataFusionError::ResourcesExhausted(_))))
    }
}

impl lance_io::scheduler::PayloadReadBudget for IndexSpillMemoryPool {
    fn reserve(&self, bytes: u64) -> Result<Box<dyn Send + Sync>> {
        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::invalid_input("index payload reservation exceeds usize"))?;
        SpillResources::reserve(self, "index file payload", bytes).map_err(|error| {
            if self.is_capacity_error(&error) {
                Error::backpressure(error.to_string())
            } else {
                error
            }
        })
    }
}

impl SpillResources for IndexSpillMemoryPool {
    fn check_open(&self, stage: &str) -> Result<()> {
        self.tasks.check_open(stage)
    }

    fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>> {
        let reservation = MemoryConsumer::new(stage).register(&self.pool);
        reservation
            .try_grow(bytes)
            .map_err(|error| Error::External {
                source: Box::new(error),
            })?;
        Ok(Box::new(reservation))
    }

    fn prepare_io(&self, stage: &'static str) -> Result<Box<dyn PreparedSpillIo>> {
        let reservation = SpillResources::reserve(self, stage, SPILL_JOB_BYTES)?;
        Ok(Box::new(SpillDispatch {
            tasks: self.tasks.clone(),
            reservation,
            stage,
        }))
    }
}

struct SpillDispatch {
    tasks: Arc<SpillJobs>,
    reservation: Box<dyn Send + Sync>,
    stage: &'static str,
}

impl PreparedSpillIo for SpillDispatch {
    fn start(self: Box<Self>) -> Result<Box<dyn Send + Sync>> {
        let mut state = self
            .tasks
            .state
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        self.tasks.check_open(self.stage)?;
        state.active += 1;
        state.peak = state.peak.max(state.active);
        drop(state);
        Ok(Box::new(SpillJob {
            tasks: self.tasks,
            reservation: Some(self.reservation),
        }))
    }
}

#[derive(Debug, Default)]
pub(super) struct SpillJobs {
    closed: AtomicBool,
    state: Mutex<SpillJobState>,
    drained: Notify,
}

#[derive(Debug, Default)]
struct SpillJobState {
    active: usize,
    peak: usize,
}

impl SpillJobs {
    fn cancel(&self) {
        // Serialize closing with dispatch. Buffered writes only need to
        // observe this flag before accepting input.
        let _state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        self.closed.store(true, Ordering::Release);
    }

    fn check_open(&self, stage: &str) -> Result<()> {
        if self.closed.load(Ordering::Acquire) {
            return Err(Error::execution(format!(
                "index build closed before '{stage}'"
            )));
        }
        Ok(())
    }

    fn counts(&self) -> (usize, usize) {
        let state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        (state.active, state.peak)
    }

    async fn wait(&self) {
        loop {
            let drained = self.drained.notified();
            if self.counts().0 == 0 {
                return;
            }
            drained.await;
        }
    }
}

struct SpillJob {
    tasks: Arc<SpillJobs>,
    reservation: Option<Box<dyn Send + Sync>>,
}

impl Drop for SpillJob {
    fn drop(&mut self) {
        drop(self.reservation.take());
        let mut state = self
            .tasks
            .state
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        state.active -= 1;
        if state.active == 0 {
            self.tasks.drained.notify_waiters();
        }
    }
}

/// Fair shares alone allow over-admission when consumers register after an
/// existing consumer has grown. Serialize the aggregate check with pool growth.
#[derive(Debug)]
struct BuildMemoryPool {
    inner: FairSpillPool,
    limit: usize,
    admission: Mutex<()>,
}

impl BuildMemoryPool {
    fn new(limit: usize) -> Self {
        Self {
            inner: FairSpillPool::new(limit),
            limit,
            admission: Mutex::new(()),
        }
    }
}

impl Display for BuildMemoryPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "index build pool (budget_bytes={}, used_bytes={})",
            self.limit,
            self.reserved()
        )
    }
}

impl MemoryPool for BuildMemoryPool {
    fn name(&self) -> &str {
        "index-build"
    }
    fn register(&self, consumer: &MemoryConsumer) {
        self.inner.register(consumer);
    }
    fn unregister(&self, consumer: &MemoryConsumer) {
        self.inner.unregister(consumer);
    }
    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        let _admission = self.admission.lock().unwrap_or_else(|err| err.into_inner());
        self.inner.grow(reservation, additional);
    }
    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.inner.shrink(reservation, shrink);
    }
    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> DataFusionResult<()> {
        let _admission = self.admission.lock().unwrap_or_else(|err| err.into_inner());
        let used = self.inner.reserved();
        let available = self.limit.saturating_sub(used);
        if additional > available {
            return Err(DataFusionError::ResourcesExhausted(format!(
                "index build stage '{}': requested_bytes={additional}, budget_bytes={}, available_bytes={available}",
                reservation.consumer().name(),
                self.limit
            )));
        }
        self.inner.try_grow(reservation, additional)
    }
    fn reserved(&self) -> usize {
        self.inner.reserved()
    }
    fn memory_limit(&self) -> MemoryLimit {
        MemoryLimit::Finite(self.limit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_io::spill::LocalSpillStore;
    use tokio::io::AsyncWriteExt;

    #[rstest::rstest]
    #[case::source_error(false)]
    #[case::future_drop(true)]
    #[test]
    fn resource_invocation_keeps_detached_io_until_completion(#[case] future_drop: bool) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let scratch = Arc::new(LocalSpillStore::default());
            let resources = IndexBuildResources::try_new(
                IndexBuildOptions {
                    memory_limit_bytes: Some(8 << 20),
                    ..Default::default()
                },
                scratch.clone(),
            )
            .unwrap();
            let statistics = resources.statistics();
            let (mut writer, spill) = resources.spill_store().new_spill().await.unwrap();
            let (release, proceed) = std::sync::mpsc::channel();
            let (started, entered) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                proceed.recv().unwrap();
            });
            entered.await.unwrap();
            writer.write_all(b"detached bytes").await.unwrap();
            let mut flush = Box::pin(writer.flush());
            assert!(futures::poll!(&mut flush).is_pending());
            drop(flush);
            drop(writer);
            drop(spill);
            assert_eq!(statistics.snapshot().dispatched_tasks, 1);
            assert!(statistics.snapshot().accounted_memory_bytes > 0);
            let mut invocation = Box::pin(resources.run(async {
                if future_drop {
                    futures::future::pending::<()>().await;
                }
                Err::<(), _>(Error::invalid_input("injected invocation failure"))
            }));
            assert!(futures::poll!(&mut invocation).is_pending());
            if future_drop {
                drop(invocation);
                let error = resources.spill_store().new_spill().await.err().unwrap();
                assert!(matches!(error, Error::Execution { .. }));
                assert!(error.to_string().contains("create spill"));
                let tasks = resources.tasks.clone();
                drop(resources);
                assert!(statistics.snapshot().accounted_memory_bytes > 0);
                release.send(()).unwrap();
                tasks.wait().await;
            } else {
                release.send(()).unwrap();
                let error = invocation.await.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }));
                assert!(error.to_string().contains("injected invocation failure"));
            }
            blocker.await.unwrap();
            tokio::time::timeout(std::time::Duration::from_secs(2), async {
                while statistics.snapshot().accounted_memory_bytes != 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            let snapshot = statistics.snapshot();
            assert_eq!(snapshot.dispatched_tasks, 0);
            assert_eq!(snapshot.spill.unwrap().charged_bytes, 0);
        });
    }

    #[test]
    fn explicit_options_and_fts_units() {
        for options in [
            IndexBuildOptions {
                memory_limit_bytes: Some(0),
                ..Default::default()
            },
            IndexBuildOptions {
                spill_limit_bytes: Some(0),
                ..Default::default()
            },
        ] {
            let error = options.validate().unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("must be positive"));
        }
        let options = IndexBuildOptions::default()
            .with_fts_memory_limit_mb(Some(2))
            .unwrap();
        assert_eq!(options.memory_limit_bytes, Some(2 * 1024 * 1024));
        let error = options.with_fts_memory_limit_mb(Some(3)).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("conflicts"));
        assert!(
            IndexBuildOptions::default()
                .with_fts_memory_limit_mb(Some(usize::MAX))
                .is_err()
        );
    }

    #[test]
    fn dynamic_consumers_cannot_exceed_aggregate_pool() {
        let pool: Arc<dyn MemoryPool> = Arc::new(BuildMemoryPool::new(100));
        let first = MemoryConsumer::new("first")
            .with_can_spill(true)
            .register(&pool);
        first.try_grow(80).unwrap();
        let second = MemoryConsumer::new("second")
            .with_can_spill(true)
            .register(&pool);
        let error = second.try_grow(21).unwrap_err();
        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        assert!(error.to_string().contains("available_bytes=20"));
        second.try_grow(20).unwrap();
        assert_eq!(pool.reserved(), 100);
        assert!(second.try_grow(usize::MAX).is_err());
        drop(first);
        drop(second);
        assert_eq!(pool.reserved(), 0);
    }

    #[rstest::rstest]
    #[case::memory_only(Some(8 * 1024 * 1024), None)]
    #[case::disk_only(None, Some(100))]
    #[case::both(Some(8 * 1024 * 1024), Some(100))]
    #[test]
    fn bounded_resources_refuse_unaccounted_native_spill(
        #[case] memory: Option<usize>,
        #[case] disk: Option<u64>,
    ) {
        let resources = IndexBuildResources::try_new(
            IndexBuildOptions {
                memory_limit_bytes: memory,
                spill_limit_bytes: disk,
            },
            Arc::new(LocalSpillStore::default()),
        )
        .unwrap();
        let caches = &resources.runtime_env().cache_manager;
        assert_eq!(caches.get_metadata_cache_limit(), 0);
        assert_eq!(caches.get_list_files_cache_limit(), 0);
        assert_eq!(caches.get_file_statistic_cache_limit(), 0);
        let error = resources
            .disk_manager()
            .create_tmp_file("index-sort")
            .err()
            .unwrap();
        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
    }

    #[tokio::test]
    async fn scratch_limit_is_shared_and_native_scratch_is_disabled() {
        let resources = IndexBuildResources::try_new(
            IndexBuildOptions {
                spill_limit_bytes: Some(100),
                ..Default::default()
            },
            Arc::new(LocalSpillStore::default()),
        )
        .unwrap();
        let (mut writer, spill) = resources.spill_store().new_spill().await.unwrap();
        writer.write_all(&[0; 60]).await.unwrap();
        lance_io::traits::Writer::shutdown(writer.as_mut())
            .await
            .unwrap();
        let (mut second, second_spill) = resources.spill_store().new_spill().await.unwrap();
        let error = second.write_all(&[0; 41]).await.unwrap_err();
        assert!(matches!(
            Error::from(error),
            Error::DiskCapExceeded { cap_bytes: 100, .. }
        ));
        let error = resources
            .disk_manager()
            .create_tmp_file("index-sort")
            .err()
            .unwrap();
        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        drop(writer);
        drop(spill);
        second.write_all(&[0; 100]).await.unwrap();
        lance_io::traits::Writer::shutdown(second.as_mut())
            .await
            .unwrap();
        drop(second);
        drop(second_spill);
    }

    #[tokio::test]
    async fn scoped_scratch_preserves_parent_quota_and_read_slice_ownership() {
        let scratch = Arc::new(LocalSpillStore::with_cap(12).unwrap());
        let resources = IndexBuildResources::try_new(
            IndexBuildOptions {
                memory_limit_bytes: Some(1 << 20),
                spill_limit_bytes: Some(10),
            },
            scratch.clone(),
        )
        .unwrap();
        let stats = resources.statistics();
        let (mut original, original_spill) = scratch.new_spill().await.unwrap();
        original.write_all(&[0; 8]).await.unwrap();
        let (mut writer, spill) = resources.spill_store().new_spill().await.unwrap();
        let error = writer.write_all(&[1; 5]).await.unwrap_err();
        assert!(matches!(
            error
                .get_ref()
                .and_then(|error| error.downcast_ref::<Error>()),
            Some(Error::DiskCapExceeded { .. })
        ));
        assert_eq!(
            lance_io::traits::Writer::tell(writer.as_mut())
                .await
                .unwrap(),
            0
        );
        drop(original);
        drop(original_spill);

        writer.write_all(&[1; 10]).await.unwrap();
        lance_io::traits::Writer::shutdown(writer.as_mut())
            .await
            .unwrap();
        let reader = spill.reader().await.unwrap();

        let reservation = resources.reservation("fill build pool", false);
        let MemoryLimit::Finite(limit) = resources.memory_pool().memory_limit() else {
            panic!("expected a finite operator limit");
        };
        reservation
            .try_grow(limit - resources.memory_pool().reserved())
            .unwrap();
        let error = reader.get_all().await.unwrap_err();
        assert!(error.to_string().contains("spill read buffer"), "{error}");
        assert_eq!(stats.snapshot().spill.unwrap().bytes_read, 0);
        drop(reservation);

        let bytes = reader.get_all().await.unwrap();
        let slice = bytes.slice(1..2);
        drop(bytes);
        drop(reader);
        drop(spill);
        drop(writer);
        drop(resources);
        assert!(stats.snapshot().accounted_memory_bytes >= 10);
        assert_eq!(slice.as_ref(), &[1]);
        drop(slice);
        assert_eq!(stats.snapshot().accounted_memory_bytes, 0);
        assert_eq!(stats.snapshot().spill.unwrap().charged_bytes, 0);
    }

    fn native_spill_path(parent: &std::path::Path, store_path: &str) -> std::path::PathBuf {
        // Object store paths omit the filesystem root and may escape parent names.
        let mut suffix = store_path.rsplit('/');
        let file = suffix.next().unwrap();
        let scratch = suffix.next().unwrap();
        parent.join(scratch).join(file)
    }

    #[test]
    fn pending_scratch_cleanup_retains_grant_after_runtime_shutdown() {
        use admission::{IndexBuildCoordinator, IndexBuildCoordinatorConfig};
        use std::time::Duration;

        let destination = lance_core::utils::tempfile::TempDir::default();
        let scratch = Arc::new(
            LocalSpillStore::with_cap(64)
                .unwrap()
                .with_parent_dir(destination.std_path()),
        );
        let other_scratch = Arc::new(LocalSpillStore::default());
        let bytes = 1 << 20;
        let coordinator = IndexBuildCoordinator::try_new(IndexBuildCoordinatorConfig {
            total_memory_limit_bytes: bytes + 4096 + 512,
            default_memory_limit_bytes: bytes,
            max_queued_builds: 1,
        })
        .unwrap();
        let runtime = || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
        };
        let options = IndexBuildOptions {
            memory_limit_bytes: Some(bytes),
            spill_limit_bytes: Some(64),
        };
        let mut next = Box::pin(coordinator.admit(None));
        let (path, statistics) = runtime().block_on(async {
            let grant = coordinator.admit(None).await.unwrap();
            let resources =
                IndexBuildResources::with_grant(options.clone(), scratch.clone(), Some(grant))
                    .unwrap();
            let statistics = resources.statistics();
            assert!(futures::poll!(&mut next).is_pending());
            assert_eq!(coordinator.stats().queued_builds, 1);
            let path = resources
                .run(async {
                    let (mut writer, spill) = resources.spill_store().new_spill().await?;
                    writer.write_all(&[0; 64]).await?;
                    lance_io::traits::Writer::shutdown(writer.as_mut()).await?;
                    let reader = spill.reader().await?;
                    let path = native_spill_path(destination.std_path(), reader.path().as_ref());
                    drop(reader);
                    std::fs::remove_file(&path)?;
                    std::fs::create_dir(&path)?;
                    drop(writer);
                    drop(spill);
                    Ok(path)
                })
                .await
                .unwrap();
            drop(resources);
            (path, statistics)
        });
        assert_eq!(coordinator.stats().granted_memory_bytes, bytes);
        assert_eq!(coordinator.stats().queued_builds, 1);
        assert_eq!(statistics.snapshot().pending_spill_cleanup_files, 1);
        assert_eq!(statistics.snapshot().spill.unwrap().charged_bytes, 64);
        runtime().block_on(async {
            let (mut parent_writer, parent_spill) = scratch.new_spill().await.unwrap();
            let error = parent_writer.write_all(&[0]).await.unwrap_err();
            assert!(matches!(
                error
                    .get_ref()
                    .and_then(|error| error.downcast_ref::<Error>()),
                Some(Error::DiskCapExceeded { .. })
            ));
            std::fs::remove_dir(&path).unwrap();
            let grant = tokio::time::timeout(Duration::from_secs(3), next)
                .await
                .unwrap()
                .unwrap();
            parent_writer.write_all(&[0; 64]).await.unwrap();
            drop(parent_writer);
            drop(parent_spill);
            let other =
                IndexBuildResources::with_grant(options, other_scratch, Some(grant)).unwrap();
            assert_eq!(coordinator.stats().queued_builds, 0);
            assert_eq!(coordinator.stats().active_builds, 1);
            drop(other);
        });
        let final_stats = statistics.snapshot();
        assert_eq!(final_stats.pending_spill_cleanup_files, 0);
        assert_eq!(final_stats.spill.unwrap().charged_bytes, 0);
        assert_eq!(final_stats.accounted_memory_bytes, 0);
        assert_eq!(coordinator.stats().granted_memory_bytes, 0);
        assert_eq!(coordinator.stats().active_builds, 0);
    }

    #[tokio::test]
    async fn failed_scratch_cleanup_does_not_block_another_file() {
        let directory = lance_core::utils::tempfile::TempDir::default();
        let scratch = Arc::new(LocalSpillStore::default().with_parent_dir(directory.std_path()));
        let make_pending = || async {
            let resources = IndexBuildResources::try_new(
                IndexBuildOptions {
                    spill_limit_bytes: Some(8),
                    ..Default::default()
                },
                scratch.clone(),
            )
            .unwrap();
            let (mut writer, spill) = resources.spill_store().new_spill().await.unwrap();
            writer.write_all(&[0; 8]).await.unwrap();
            lance_io::traits::Writer::shutdown(writer.as_mut())
                .await
                .unwrap();
            let reader = spill.reader().await.unwrap();
            let path = native_spill_path(directory.std_path(), reader.path().as_ref());
            drop(reader);
            std::fs::remove_file(&path).unwrap();
            std::fs::create_dir(&path).unwrap();
            drop(writer);
            drop(spill);
            (path, resources.statistics())
        };
        let (blocked, first) = make_pending().await;
        let (ready, second) = make_pending().await;
        std::fs::remove_dir(ready).unwrap();
        let wait_for_cleanup = |stats: IndexBuildStatistics| async move {
            tokio::time::timeout(std::time::Duration::from_secs(3), async {
                while stats.snapshot().accounted_memory_bytes != 0 {
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
            })
            .await
            .unwrap();
            assert_eq!(stats.snapshot().pending_spill_cleanup_files, 0);
            assert_eq!(stats.snapshot().spill.unwrap().charged_bytes, 0);
        };
        wait_for_cleanup(second).await;
        assert_eq!(first.snapshot().pending_spill_cleanup_files, 1);
        assert_eq!(first.snapshot().spill.unwrap().charged_bytes, 8);
        std::fs::remove_dir(blocked).unwrap();
        wait_for_cleanup(first).await;
    }

    #[rstest::rstest]
    #[case::completed_empty(false, false)]
    #[case::completed_buffered(false, true)]
    #[case::cancelled_empty(true, false)]
    #[case::cancelled_buffered(true, true)]
    #[tokio::test]
    async fn closed_invocation_refuses_new_spill_bytes(
        #[case] cancel: bool,
        #[case] buffered: bool,
    ) {
        let resources = IndexBuildResources::try_new(
            IndexBuildOptions {
                memory_limit_bytes: Some(1 << 20),
                spill_limit_bytes: Some(8),
            },
            Arc::new(LocalSpillStore::default()),
        )
        .unwrap();
        let statistics = resources.statistics();
        let (mut writer, _spill) = resources.spill_store().new_spill().await.unwrap();

        let mut invocation = Box::pin(resources.run(async {
            if buffered {
                // Leave a prepaid dispatch token and use the entire disk quota.
                writer.write_all(b"buffered").await?;
            }
            if cancel {
                futures::future::pending::<()>().await;
            }
            Ok(())
        }));
        if cancel {
            assert!(futures::poll!(&mut invocation).is_pending());
            drop(invocation);
        } else {
            invocation.await.unwrap();
        }

        let position = writer.tell().await.unwrap();
        let before = statistics.snapshot();
        assert_eq!(position, if buffered { 8 } else { 0 });
        assert_eq!(before.dispatched_tasks, 0);
        let mut write = Box::pin(writer.write(b"!"));
        let std::task::Poll::Ready(result) = futures::poll!(&mut write) else {
            panic!("a closed invocation must refuse a spill write immediately");
        };
        let error = result.unwrap_err();
        assert!(matches!(
            error
                .get_ref()
                .and_then(|error| error.downcast_ref::<Error>()),
            Some(Error::Execution { .. })
        ));
        assert!(
            error
                .to_string()
                .contains("index build closed before 'write spill'")
        );
        drop(write);
        assert_eq!(writer.tell().await.unwrap(), position);
        assert_eq!(statistics.snapshot(), before);
    }

    #[rstest::rstest]
    #[case::normal_pool(1 << 20)]
    #[case::below_buffer_target(24 << 10)]
    #[tokio::test]
    async fn bounded_spill_coalesces_small_writes(#[case] operator_bytes: usize) {
        let resources = IndexBuildResources::try_new(
            IndexBuildOptions {
                memory_limit_bytes: Some(INDEX_BUILD_RUNTIME_HEADROOM_BYTES + operator_bytes),
                ..Default::default()
            },
            Arc::new(LocalSpillStore::default()),
        )
        .unwrap();
        let statistics = resources.statistics();
        let (mut writer, spill) = resources.spill_store().new_spill().await.unwrap();
        let writes = (0..32_u8)
            .map(|value| vec![value; 4096])
            .collect::<Vec<_>>();
        let mut expected = Vec::new();
        for (index, bytes) in writes.into_iter().enumerate() {
            writer.write_all(&bytes).await.unwrap();
            expected.extend(bytes);
            // More than one small write fits before the first dispatch, even
            // when the pool cannot fund the normal foreground target.
            if index < 2 || operator_bytes >= (1 << 20) {
                assert_eq!(statistics.snapshot().spill.unwrap().bytes_written, 0);
                assert_eq!(statistics.snapshot().dispatched_tasks, 0);
            }
        }
        lance_io::traits::Writer::shutdown(writer.as_mut())
            .await
            .unwrap();
        let reader = spill.reader().await.unwrap();
        let mut actual = Vec::new();
        for start in (0..expected.len()).step_by(512) {
            actual.extend_from_slice(
                &reader
                    .get_range_u64(start as u64..start as u64 + 512)
                    .await
                    .unwrap(),
            );
        }
        assert_eq!(actual, expected);
        let peak = statistics.snapshot().peak_accounted_memory_bytes;
        assert!(peak <= operator_bytes, "{peak} > {operator_bytes}");
    }

    #[test]
    fn headroom_is_inside_the_operation_limit() {
        let options = IndexBuildOptions {
            memory_limit_bytes: Some(INDEX_BUILD_RUNTIME_HEADROOM_BYTES + 100),
            ..Default::default()
        };
        let resources =
            IndexBuildResources::try_new(options, Arc::new(LocalSpillStore::default())).unwrap();
        let reservation = resources.reservation("model", false);
        reservation.try_grow(100).unwrap();
        assert!(reservation.try_grow(1).is_err());
        let error = resources
            .require_unbounded("unsupported trainer")
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("unsupported trainer"));
        let error = IndexBuildResources::try_new(
            IndexBuildOptions {
                memory_limit_bytes: Some(INDEX_BUILD_RUNTIME_HEADROOM_BYTES),
                ..Default::default()
            },
            Arc::new(LocalSpillStore::default()),
        )
        .unwrap_err();
        assert!(matches!(error, Error::External { .. }));
        assert!(error.to_string().contains("runtime_headroom_bytes"));
    }

    #[tokio::test]
    async fn statistics_observe_usage_without_retaining_grants() {
        use admission::{IndexBuildCoordinator, IndexBuildCoordinatorConfig};
        let bytes = 8 * 1024 * 1024;
        let coordinator = IndexBuildCoordinator::try_new(IndexBuildCoordinatorConfig {
            total_memory_limit_bytes: bytes + 4096 + 512,
            default_memory_limit_bytes: bytes,
            max_queued_builds: 1,
        })
        .unwrap();
        let grant = coordinator.admit(None).await.unwrap();
        let resources = IndexBuildResources::with_grant(
            IndexBuildOptions {
                memory_limit_bytes: Some(bytes),
                spill_limit_bytes: Some(1024),
            },
            Arc::new(LocalSpillStore::default()),
            Some(grant),
        )
        .unwrap();
        let statistics = resources.statistics();
        let reservation = resources.reservation("diagnostics", false);
        reservation.try_grow(4096).unwrap();
        assert_eq!(statistics.snapshot().accounted_memory_bytes, 4096);
        assert_eq!(statistics.snapshot().peak_accounted_memory_bytes, 4096);
        let process = coordinator.resource_stats();
        assert_eq!(process.accounted_memory_bytes, 4096);
        assert_eq!(process.peak_accounted_memory_bytes, 4096);
        assert_eq!(process.admission.granted_memory_bytes, bytes);
        assert_eq!(process.admitted_builds, 1);
        assert_eq!(process.admission_wait, statistics.snapshot().admission_wait);
        reservation.try_grow(2048).unwrap();
        reservation.shrink(1024);
        assert_eq!(statistics.snapshot().peak_accounted_memory_bytes, 6144);
        drop(reservation);
        drop(resources);
        assert_eq!(statistics.snapshot().accounted_memory_bytes, 0);
        assert_eq!(statistics.snapshot().peak_accounted_memory_bytes, 6144);
        assert_eq!(coordinator.resource_stats().accounted_memory_bytes, 0);
        assert_eq!(coordinator.resource_stats().admission.active_builds, 0);
        assert_eq!(statistics.snapshot().spill.unwrap().live_files, 0);
        assert_eq!(
            coordinator.resource_stats().peak_accounted_memory_bytes,
            6144
        );
    }
}
