// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! FIFO whole-operation admission. No input stream is owned or polled here.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use futures::task::AtomicWaker;
use lance_core::{Error, Result};

use super::{INDEX_BUILD_RUNTIME_HEADROOM_BYTES, IndexBuildOptions};

/// Immutable process-wide index-build admission policy.
///
/// All sizes are bytes. Install before the first index operation. The total
/// includes bounded coordinator and queue overhead, so the usable allowance is
/// slightly smaller. A default grant must fit that usable allowance.
///
/// ```
/// use lance_index_core::resources::admission::IndexBuildCoordinatorConfig;
/// let config = IndexBuildCoordinatorConfig {
///     total_memory_limit_bytes: 4 * 1024 * 1024 * 1024,
///     default_memory_limit_bytes: 1024 * 1024 * 1024,
///     max_queued_builds: 32,
/// };
/// config.validate()?;
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexBuildCoordinatorConfig {
    /// Aggregate grants plus coordinator and queue overhead, in bytes.
    pub total_memory_limit_bytes: usize,
    /// Full grant assigned when an operation omits its memory limit.
    pub default_memory_limit_bytes: usize,
    /// Maximum requests waiting without materializing build data.
    pub max_queued_builds: usize,
}

impl IndexBuildCoordinatorConfig {
    /// Reserved bytes for fixed state, queue
    /// slots, and their wakers. Slots are allocated once, so releasing a grant
    /// never allocates queue metadata.
    pub fn overhead_bytes(&self) -> Result<usize> {
        self.max_queued_builds
            .checked_mul(512)
            .and_then(|bytes| bytes.checked_add(4096))
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "max_queued_builds={} overflows coordinator overhead",
                    self.max_queued_builds
                ))
            })
    }

    /// Validate sizes without allocating the queue or admitting work.
    pub fn validate(&self) -> Result<()> {
        if self.total_memory_limit_bytes == 0
            || self.default_memory_limit_bytes == 0
            || self.max_queued_builds == 0
        {
            return Err(Error::invalid_input(format!(
                "index build coordinator values must be positive: {self:?}"
            )));
        }
        let overhead = self.overhead_bytes()?;
        let usable = self
            .total_memory_limit_bytes
            .checked_sub(overhead)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "total_memory_limit_bytes={} must exceed coordinator_overhead_bytes={overhead}",
                    self.total_memory_limit_bytes
                ))
            })?;
        if self.default_memory_limit_bytes <= INDEX_BUILD_RUNTIME_HEADROOM_BYTES
            || self.default_memory_limit_bytes > usable
        {
            return Err(Error::invalid_input(format!(
                "default_memory_limit_bytes={} must exceed runtime_headroom_bytes={INDEX_BUILD_RUNTIME_HEADROOM_BYTES} and fit usable_memory_bytes={usable} (total_memory_limit_bytes={}, coordinator_overhead_bytes={overhead})",
                self.default_memory_limit_bytes, self.total_memory_limit_bytes
            )));
        }
        Ok(())
    }
}

#[derive(Debug)]
struct QueueState {
    queue: VecDeque<usize>,
    occupied: Vec<bool>,
}

/// One allowance shared across datasets, sessions, bindings and async runtimes.
///
/// Admission futures use a short queue lock. Grant release only updates atomics
/// and wakes preallocated slots; it does not acquire the queue lock or depend on
/// the runtime which originally admitted the operation.
#[derive(Debug)]
pub struct IndexBuildCoordinator {
    config: IndexBuildCoordinatorConfig,
    usable: usize,
    granted: AtomicUsize,
    peak_granted: AtomicUsize,
    active: AtomicUsize,
    accounted_memory: AtomicUsize,
    peak_accounted_memory: AtomicUsize,
    admission_wait_ns: AtomicU64,
    admitted: AtomicU64,
    queue: Mutex<QueueState>,
    wakers: Box<[AtomicWaker]>,
}

/// An instantaneous admission snapshot; granted bytes are reserved capacity,
/// not measured operator usage or process RSS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexBuildAdmissionStats {
    /// Current sum of full operation grants.
    pub granted_memory_bytes: usize,
    /// Highest sum of simultaneously held grants.
    pub peak_granted_memory_bytes: usize,
    /// Operations currently holding grants.
    pub active_builds: usize,
    /// Requests waiting without polling input or creating output.
    pub queued_builds: usize,
    /// Coordinator, queue, allowance outside operation grants.
    pub coordinator_overhead_bytes: usize,
}

/// Process diagnostics. Grants reserve capacity; accounted memory measures live
/// pool reservations and prepaid workspaces, not allocator usage or process RSS.
///
/// ```
/// # use lance_index_core::resources::admission::index_build_process_stats;
/// if let Some(stats) = index_build_process_stats() {
///     assert!(stats.accounted_memory_bytes <= stats.peak_accounted_memory_bytes);
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct IndexBuildProcessStats {
    /// Whole-grant admission, queue occupancy, and fixed process overhead.
    pub admission: IndexBuildAdmissionStats,
    /// Live pool reservations; excludes fixed runtime/coordinator headroom.
    pub accounted_memory_bytes: usize,
    /// Highest simultaneous sum of pool reservations across all invocations.
    pub peak_accounted_memory_bytes: usize,
    /// Cumulative successful admission wait, saturating at u64::MAX nanoseconds.
    pub admission_wait: Duration,
    /// Total successful admissions, saturating at u64::MAX.
    pub admitted_builds: u64,
}

impl IndexBuildCoordinator {
    /// Construct an isolated coordinator. Application policy should be installed
    /// with [`configure_index_build_coordinator`] instead of creating one per session.
    pub(crate) fn try_new(config: IndexBuildCoordinatorConfig) -> Result<Arc<Self>> {
        config.validate()?;
        let usable = config.total_memory_limit_bytes - config.overhead_bytes()?;
        let mut wakers = Vec::new();
        wakers
            .try_reserve_exact(config.max_queued_builds)
            .map_err(|error| {
                Error::invalid_input(format!(
                    "cannot allocate max_queued_builds={}: {error}",
                    config.max_queued_builds
                ))
            })?;
        wakers.resize_with(config.max_queued_builds, AtomicWaker::new);
        let mut queue = VecDeque::new();
        queue
            .try_reserve_exact(config.max_queued_builds)
            .map_err(|error| {
                Error::invalid_input(format!("cannot allocate admission queue: {error}"))
            })?;
        let mut occupied = Vec::new();
        occupied
            .try_reserve_exact(config.max_queued_builds)
            .map_err(|error| {
                Error::invalid_input(format!("cannot allocate admission slots: {error}"))
            })?;
        occupied.resize(config.max_queued_builds, false);
        Ok(Arc::new(Self {
            queue: Mutex::new(QueueState { queue, occupied }),
            wakers: wakers.into_boxed_slice(),
            config,
            usable,
            granted: AtomicUsize::new(0),
            peak_granted: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            accounted_memory: AtomicUsize::new(0),
            peak_accounted_memory: AtomicUsize::new(0),
            admission_wait_ns: AtomicU64::new(0),
            admitted: AtomicU64::new(0),
        }))
    }

    pub(super) fn check_callback_origin(&self) -> Result<()> {
        if ACTIVE_BUILD
            .try_with(|parent| {
                parent.lifetime.strong_count() != 0
                    && std::ptr::eq(Arc::as_ptr(&parent.coordinator), self)
            })
            .unwrap_or(false)
        {
            return Err(Error::invalid_input(
                "reentrant index build admission must reuse the parent grant; waiting could depend on the caller's own grant",
            ));
        }
        Ok(())
    }

    /// Immutable installed policy.
    pub fn config(&self) -> &IndexBuildCoordinatorConfig {
        &self.config
    }

    /// Admit a complete grant before taking ownership of a stream or allocating
    /// build data. Dropping a queued future removes its request. Child builds
    /// must reuse their parent's grant, rather than calling this method again.
    pub fn admit(self: &Arc<Self>, memory_limit_bytes: Option<usize>) -> IndexBuildAdmission {
        IndexBuildAdmission {
            coordinator: self.clone(),
            requested: memory_limit_bytes.unwrap_or(self.config.default_memory_limit_bytes),
            slot: None,
            started: Instant::now(),
            completed: false,
        }
    }

    /// Report reserved grants separately from actual memory use.
    pub fn stats(&self) -> IndexBuildAdmissionStats {
        let queue = self.queue.lock().unwrap_or_else(|error| error.into_inner());
        let granted = self.granted.load(Ordering::Acquire);
        IndexBuildAdmissionStats {
            granted_memory_bytes: granted,
            // Growth publishes granted before its peak; concurrent observation
            // must still report a peak at least as large as the observed usage.
            peak_granted_memory_bytes: self.peak_granted.load(Ordering::Acquire).max(granted),
            active_builds: self.active.load(Ordering::Acquire),
            queued_builds: queue.queue.len(),
            coordinator_overhead_bytes: self.config.total_memory_limit_bytes - self.usable,
        }
    }

    /// Read process accounting alongside admission. Fields are independently
    /// updated; use monotonic peaks or quiescent snapshots for comparisons.
    pub fn resource_stats(&self) -> IndexBuildProcessStats {
        let current = self.accounted_memory.load(Ordering::Acquire);
        IndexBuildProcessStats {
            admission: self.stats(),
            accounted_memory_bytes: current,
            peak_accounted_memory_bytes: self
                .peak_accounted_memory
                .load(Ordering::Acquire)
                .max(current),
            admission_wait: Duration::from_nanos(self.admission_wait_ns.load(Ordering::Acquire)),
            admitted_builds: self.admitted.load(Ordering::Acquire),
        }
    }

    fn record_wait(&self, wait: Duration) {
        let nanos = u64::try_from(wait.as_nanos()).unwrap_or(u64::MAX);
        let _ =
            self.admission_wait_ns
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |previous| {
                    Some(previous.saturating_add(nanos))
                });
        let _ = self
            .admitted
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |previous| {
                Some(previous.saturating_add(1))
            });
    }

    fn record_memory(&self, previous: usize, current: usize) {
        if current >= previous {
            let additional = current - previous;
            let before = self
                .accounted_memory
                .fetch_add(additional, Ordering::AcqRel);
            self.peak_accounted_memory
                .fetch_max(before + additional, Ordering::Relaxed);
        } else {
            let released = previous - current;
            let before = self.accounted_memory.fetch_sub(released, Ordering::AcqRel);
            debug_assert!(
                before >= released,
                "index build memory accounting released twice"
            );
        }
    }

    fn try_grant(&self, bytes: usize) -> bool {
        let result = self
            .granted
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|next| *next <= self.usable)
            });
        if let Ok(previous) = result {
            self.peak_granted
                .fetch_max(previous + bytes, Ordering::Relaxed);
            self.active.fetch_add(1, Ordering::Release);
            true
        } else {
            false
        }
    }

    fn wake_waiters(&self) {
        // Waking all bounded slots lets each request recheck FIFO eligibility.
        // No lock, queue allocation, blocking send, or async runtime is needed.
        for waker in &self.wakers {
            waker.wake();
        }
    }
}

/// Cancellation-aware request for one full operation grant.
#[must_use = "admission does not occur until the future is polled"]
pub struct IndexBuildAdmission {
    coordinator: Arc<IndexBuildCoordinator>,
    requested: usize,
    slot: Option<usize>,
    started: Instant,
    completed: bool,
}

impl IndexBuildAdmission {
    fn remove_queue_slot(&mut self) {
        if let Some(slot) = self.slot.take() {
            let mut state = self
                .coordinator
                .queue
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            state.queue.retain(|queued| *queued != slot);
            state.occupied[slot] = false;
            self.coordinator.wakers[slot].take();
            drop(state);
            self.coordinator.wake_waiters();
        }
    }
}

impl Future for IndexBuildAdmission {
    type Output = Result<Arc<IndexBuildGrant>>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if this.completed {
            return Poll::Ready(Err(Error::invalid_input(
                "index admission future polled after completion",
            )));
        }
        let coordinator = this.coordinator.clone();
        if this.requested <= INDEX_BUILD_RUNTIME_HEADROOM_BYTES
            || this.requested > coordinator.usable
        {
            this.remove_queue_slot();
            this.completed = true;
            return Poll::Ready(Err(Error::invalid_input(format!(
                "index build requested_bytes={} must exceed runtime_headroom_bytes={INDEX_BUILD_RUNTIME_HEADROOM_BYTES} and fit usable_memory_bytes={} (total_memory_limit_bytes={}, coordinator_overhead_bytes={})",
                this.requested,
                coordinator.usable,
                coordinator.config.total_memory_limit_bytes,
                coordinator.config.total_memory_limit_bytes - coordinator.usable
            ))));
        }
        if let Err(error) = coordinator.check_callback_origin() {
            this.remove_queue_slot();
            this.completed = true;
            return Poll::Ready(Err(error));
        }
        let mut state = coordinator
            .queue
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if this.slot.is_none() && state.queue.is_empty() && coordinator.try_grant(this.requested) {
            this.completed = true;
            let admission_wait = this.started.elapsed();
            coordinator.record_wait(admission_wait);
            return Poll::Ready(Ok(Arc::new(IndexBuildGrant {
                coordinator: coordinator.clone(),
                bytes: this.requested,
                admission_wait,
                lifetime: Arc::new(()),
            })));
        }
        let slot = if let Some(slot) = this.slot {
            slot
        } else {
            let Some(slot) = state.occupied.iter().position(|occupied| !occupied) else {
                this.completed = true;
                return Poll::Ready(Err(Error::execution(format!(
                    "index build admission queue full: max_queued_builds={}, requested_bytes={}, available_bytes={}",
                    coordinator.config.max_queued_builds,
                    this.requested,
                    coordinator
                        .usable
                        .saturating_sub(coordinator.granted.load(Ordering::Acquire))
                ))));
            };
            state.occupied[slot] = true;
            state.queue.push_back(slot);
            this.slot = Some(slot);
            slot
        };
        coordinator.wakers[slot].register(cx.waker());
        if state.queue.front() == Some(&slot) && coordinator.try_grant(this.requested) {
            state.queue.pop_front();
            state.occupied[slot] = false;
            coordinator.wakers[slot].take();
            this.slot = None;
            this.completed = true;
            drop(state);
            coordinator.wake_waiters();
            let admission_wait = this.started.elapsed();
            coordinator.record_wait(admission_wait);
            Poll::Ready(Ok(Arc::new(IndexBuildGrant {
                coordinator,
                bytes: this.requested,
                admission_wait,
                lifetime: Arc::new(()),
            })))
        } else {
            Poll::Pending
        }
    }
}

impl Drop for IndexBuildAdmission {
    fn drop(&mut self) {
        self.remove_queue_slot();
    }
}

/// Shared ownership of an admitted operation. The last task/buffer owner returns
/// the full grant, including runtime headroom, exactly once.
#[derive(Debug)]
pub struct IndexBuildGrant {
    coordinator: Arc<IndexBuildCoordinator>,
    bytes: usize,
    admission_wait: Duration,
    lifetime: Arc<()>,
}

impl IndexBuildGrant {
    pub(super) fn record_memory(&self, previous: usize, current: usize) {
        self.coordinator.record_memory(previous, current);
    }
    /// Whole operation allowance, including runtime headroom.
    pub fn memory_limit_bytes(&self) -> usize {
        self.bytes
    }

    /// Time spent obtaining admission, before materialization.
    pub fn admission_wait(&self) -> Duration {
        self.admission_wait
    }

    /// Mark callback execution so an awaited callback cannot recursively queue
    /// another top-level build behind its own grant. Explicit child stages share
    /// the parent resources without entering admission again.
    pub async fn scope<F: Future>(&self, future: F) -> F::Output {
        ACTIVE_BUILD
            .scope(
                ActiveBuildScope {
                    coordinator: self.coordinator.clone(),
                    lifetime: Arc::downgrade(&self.lifetime),
                },
                future,
            )
            .await
    }
}

impl Drop for IndexBuildGrant {
    fn drop(&mut self) {
        let previous = self
            .coordinator
            .granted
            .fetch_sub(self.bytes, Ordering::AcqRel);
        debug_assert!(previous >= self.bytes, "index build grant released twice");
        self.coordinator.active.fetch_sub(1, Ordering::Release);
        self.coordinator.wake_waiters();
    }
}

#[derive(Debug, Clone)]
struct ActiveBuildScope {
    coordinator: Arc<IndexBuildCoordinator>,
    lifetime: Weak<()>,
}

tokio::task_local! { static ACTIVE_BUILD: ActiveBuildScope; }

/// Admission origin for a synchronous callback dispatched outside its async poll.
///
/// This does not retain the parent's grant. While the grant is alive, recursive
/// admission fails promptly instead of queuing behind the callback's own build.
/// Once released, delayed callbacks may start independent builds normally.
///
/// ```
/// # use lance_index_core::resources::admission::{IndexBuildGrant, capture_index_build_callback_scope};
/// # async fn example(grant: &IndexBuildGrant) {
/// let scope = grant.scope(async { capture_index_build_callback_scope() }).await;
/// if let Some(scope) = scope {
///     assert_eq!(scope.run(|| 42), 42);
/// }
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct IndexBuildCallbackScope(ActiveBuildScope);

impl IndexBuildCallbackScope {
    /// Invoke a callback with its live parent's admission origin, restoring the
    /// previous scope on return or unwind. See [`Self`] for a complete example.
    pub fn run<T>(&self, callback: impl FnOnce() -> T) -> T {
        let Some(_lifetime) = self.0.lifetime.upgrade() else {
            return callback();
        };
        ACTIVE_BUILD.sync_scope(self.0.clone(), callback)
    }
}

/// Capture admission origin before handing a callback to another thread/pump.
/// Returns `None` outside an admitted operation. See [`IndexBuildCallbackScope`].
pub fn capture_index_build_callback_scope() -> Option<IndexBuildCallbackScope> {
    ACTIVE_BUILD
        .try_with(|scope| IndexBuildCallbackScope(scope.clone()))
        .ok()
}

#[derive(Default)]
struct ProcessPolicy {
    started: bool,
    coordinator: Option<Arc<IndexBuildCoordinator>>,
}

static PROCESS_POLICY: Mutex<ProcessPolicy> = Mutex::new(ProcessPolicy {
    started: false,
    coordinator: None,
});

/// Install the process policy before the first index-build operation. Repeating
/// an identical configuration is idempotent; conflicting or late installation
/// returns an error and never creates another allowance.
///
/// ```
/// use lance_index_core::resources::admission::{
///     configure_index_build_coordinator, IndexBuildCoordinatorConfig,
/// };
/// configure_index_build_coordinator(IndexBuildCoordinatorConfig {
///     total_memory_limit_bytes: 512 * 1024 * 1024,
///     default_memory_limit_bytes: 128 * 1024 * 1024,
///     max_queued_builds: 4,
/// })?;
/// # Ok::<(), lance_core::Error>(())
/// ```
pub fn configure_index_build_coordinator(config: IndexBuildCoordinatorConfig) -> Result<()> {
    config.validate()?;
    let mut policy = PROCESS_POLICY
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if let Some(existing) = &policy.coordinator {
        if existing.config == config {
            return Ok(());
        }
        return Err(Error::invalid_input(format!(
            "index build coordinator already configured: existing={:?}, requested={config:?}",
            existing.config
        )));
    }
    if policy.started {
        return Err(Error::invalid_input(
            "index build coordinator must be configured before the first index-build operation",
        ));
    }
    policy.coordinator = Some(IndexBuildCoordinator::try_new(config)?);
    Ok(())
}

/// Read admission metrics without marking an operation as started. Observing
/// metrics before installation does not close the configuration window.
///
/// ```
/// let stats = lance_index_core::resources::admission::index_build_admission_stats();
/// if let Some(stats) = stats {
///     assert!(stats.peak_granted_memory_bytes >= stats.granted_memory_bytes);
/// }
/// ```
pub fn index_build_admission_stats() -> Option<IndexBuildAdmissionStats> {
    let coordinator = PROCESS_POLICY
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .coordinator
        .clone();
    coordinator.map(|coordinator| coordinator.stats())
}

/// Read process accounting without closing the policy-installation window.
/// See [`IndexBuildProcessStats`] for an example and the accounting scope.
pub fn index_build_process_stats() -> Option<IndexBuildProcessStats> {
    let coordinator = PROCESS_POLICY
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .coordinator
        .clone();
    coordinator.map(|coordinator| coordinator.resource_stats())
}

/// Resolve policy at operation entry, including for sessions opened before
/// installation. Calling this without an installed policy preserves existing
/// behavior but closes the process configuration window.
pub fn process_index_build_coordinator() -> Option<Arc<IndexBuildCoordinator>> {
    let mut policy = PROCESS_POLICY
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    policy.started = true;
    policy.coordinator.clone()
}

/// Refuse an old build entry that cannot accept an admitted resource context.
/// This check must happen before polling supplied input or spawning workers.
/// Resource-aware overloads must pass their parent context directly instead.
pub fn check_unscoped_index_build(stage: &str) -> Result<()> {
    if let Some(coordinator) = process_index_build_coordinator() {
        return Err(Error::not_supported(format!(
            "index build stage '{stage}' requires an admitted resource context under the process policy: default_memory_limit_bytes={}",
            coordinator.config.default_memory_limit_bytes,
        )));
    }
    Ok(())
}

/// Resolve operation limits under the installed process policy without allowing
/// an omitted limit to opt out of admission.
pub fn resolve_index_build_options(
    mut options: IndexBuildOptions,
    coordinator: Option<&IndexBuildCoordinator>,
) -> Result<IndexBuildOptions> {
    options.validate()?;
    if let Some(coordinator) = coordinator {
        options
            .memory_limit_bytes
            .get_or_insert(coordinator.config.default_memory_limit_bytes);
    }
    Ok(options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_io::spill::LocalSpillStore;
    use std::process::Command;
    use tokio::sync::oneshot;

    const GRANT: usize = 128 * 1024;

    fn coordinator(grants: usize, queue: usize) -> Arc<IndexBuildCoordinator> {
        IndexBuildCoordinator::try_new(IndexBuildCoordinatorConfig {
            total_memory_limit_bytes: grants * GRANT + 4096 + queue * 512,
            default_memory_limit_bytes: GRANT,
            max_queued_builds: queue,
        })
        .unwrap()
    }

    #[tokio::test]
    async fn full_grants_fifo_and_queue_cancellation() {
        let coordinator = coordinator(2, 3);
        let first = coordinator.admit(None).await.unwrap();
        let second = coordinator.admit(None).await.unwrap();
        let mut large = Box::pin(coordinator.admit(Some(2 * GRANT)));
        let mut small = Box::pin(coordinator.admit(None));
        assert!(futures::poll!(&mut large).is_pending());
        assert!(futures::poll!(&mut small).is_pending());
        assert_eq!(coordinator.stats().queued_builds, 2);
        drop(first);
        assert!(futures::poll!(&mut large).is_pending());
        // Smaller requests must not bypass the head of the queue.
        assert!(futures::poll!(&mut small).is_pending());
        drop(large);
        let admitted = small.await.unwrap();
        assert_eq!(coordinator.stats().granted_memory_bytes, 2 * GRANT);
        drop(second);
        drop(admitted);
        let stats = coordinator.stats();
        assert_eq!(stats.active_builds, 0);
        assert_eq!(stats.queued_builds, 0);
        assert_eq!(stats.granted_memory_bytes, 0);
        assert_eq!(stats.peak_granted_memory_bytes, 2 * GRANT);
    }

    #[tokio::test]
    async fn byte_grants_are_not_truncated_to_permit_counts() {
        let coordinator = IndexBuildCoordinator::try_new(IndexBuildCoordinatorConfig {
            total_memory_limit_bytes: usize::MAX,
            default_memory_limit_bytes: usize::MAX - 4608,
            max_queued_builds: 1,
        })
        .unwrap();
        let grant = coordinator.admit(None).await.unwrap();
        assert_eq!(grant.memory_limit_bytes(), usize::MAX - 4608);
        assert_eq!(coordinator.stats().granted_memory_bytes, usize::MAX - 4608);
        let mut next = Box::pin(coordinator.admit(Some(GRANT)));
        // This addition would overflow usize without checked admission.
        assert!(futures::poll!(&mut next).is_pending());
        drop(grant);
        let next = next.await.unwrap();
        assert_eq!(next.memory_limit_bytes(), GRANT);
        drop(next);
        assert_eq!(coordinator.stats().granted_memory_bytes, 0);
    }

    #[rstest::rstest]
    #[case::zero(0)]
    #[case::no_operator_workspace(INDEX_BUILD_RUNTIME_HEADROOM_BYTES)]
    #[case::larger_than_usable(GRANT + 1)]
    #[case::integer_max(usize::MAX)]
    #[tokio::test]
    async fn impossible_requests_fail_without_queueing(#[case] requested: usize) {
        let coordinator = coordinator(1, 1);
        let error = coordinator.admit(Some(requested)).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("requested_bytes="));
        assert_eq!(coordinator.stats().queued_builds, 0);
        assert_eq!(coordinator.stats().granted_memory_bytes, 0);
    }

    #[tokio::test]
    async fn full_queue_fails_without_leaking() {
        let coordinator = coordinator(1, 1);
        let grant = coordinator.admit(None).await.unwrap();
        let mut queued = Box::pin(coordinator.admit(None));
        assert!(futures::poll!(&mut queued).is_pending());
        let error = coordinator.admit(None).await.unwrap_err();
        assert!(matches!(error, Error::Execution { .. }));
        assert!(error.to_string().contains("max_queued_builds=1"));
        drop(queued);
        assert_eq!(coordinator.stats().queued_builds, 0);
        drop(grant);
        let grant = coordinator.admit(None).await.unwrap();
        drop(grant);
        assert_eq!(coordinator.stats().granted_memory_bytes, 0);
    }

    #[rstest::rstest]
    #[case::live_parent(true)]
    #[case::released_parent(false)]
    #[tokio::test]
    async fn resource_callback_scope_across_threads(#[case] is_parent_live: bool) {
        let coordinator = coordinator(1, 1);
        let mut parent = Some(coordinator.admit(None).await.unwrap());
        assert!(capture_index_build_callback_scope().is_none());
        let scope = parent
            .as_ref()
            .unwrap()
            .scope(async { capture_index_build_callback_scope().unwrap() })
            .await;
        if !is_parent_live {
            drop(parent.take());
            // Capturing a callback must not retain the completed grant.
            assert_eq!(coordinator.stats().active_builds, 0);
        }
        let other = coordinator.clone();
        let result = std::thread::spawn(move || {
            let mut admission = Box::pin(other.admit(None));
            scope.run(|| {
                admission
                    .as_mut()
                    .poll(&mut Context::from_waker(futures::task::noop_waker_ref()))
            })
        })
        .join()
        .unwrap();
        if is_parent_live {
            let Poll::Ready(Err(error)) = result else {
                panic!("callback admission must fail promptly");
            };
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains("reentrant"));
        } else {
            let Poll::Ready(Ok(grant)) = result else {
                panic!("released callback origin must allow independent admission");
            };
            assert_eq!(grant.memory_limit_bytes(), GRANT);
            drop(grant);
        }
        drop(parent);
        assert_eq!(coordinator.stats().active_builds, 0);
        assert_eq!(coordinator.stats().queued_builds, 0);
        assert!(capture_index_build_callback_scope().is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn detached_work_retains_grant_and_reentrant_admission_fails() {
        let coordinator = coordinator(1, 2);
        let grant = coordinator.admit(None).await.unwrap();
        let error = grant.scope(coordinator.admit(None)).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("reentrant"));
        let (release, wait) = oneshot::channel();
        let task_grant = grant.clone();
        let worker = tokio::spawn(async move {
            let _owner = task_grant;
            wait.await.unwrap();
        });
        drop(grant);
        let mut next = Box::pin(coordinator.admit(None));
        assert!(futures::poll!(&mut next).is_pending());
        release.send(()).unwrap();
        worker.await.unwrap();
        drop(next.await.unwrap());
        assert_eq!(coordinator.stats().granted_memory_bytes, 0);
    }

    #[tokio::test]
    async fn reentrant_error_removes_a_previously_queued_slot_immediately() {
        let coordinator = coordinator(1, 1);
        let grant = coordinator.admit(None).await.unwrap();
        let mut queued = Box::pin(coordinator.admit(None));
        assert!(futures::poll!(&mut queued).is_pending());
        let result = grant.scope(async { futures::poll!(&mut queued) }).await;
        let Poll::Ready(Err(error)) = result else {
            panic!("expected reentrant rejection")
        };
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("reentrant"));
        // A completed future may remain allocated; it must not occupy the queue.
        assert_eq!(coordinator.stats().queued_builds, 0);
        drop(grant);
        drop(coordinator.admit(None).await.unwrap());
        drop(queued);
        assert_eq!(coordinator.stats().granted_memory_bytes, 0);
    }

    #[test]
    fn grants_survive_originating_runtime_shutdown() {
        let coordinator = coordinator(1, 2);
        let original = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let grant = original.block_on(coordinator.admit(None)).unwrap();
        drop(original);
        let second = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        second.block_on(async {
            let mut queued = Box::pin(coordinator.admit(None));
            assert!(futures::poll!(&mut queued).is_pending());
            // Grant release also works on a plain OS thread without a runtime.
            std::thread::spawn(move || drop(grant)).join().unwrap();
            let grant = tokio::time::timeout(Duration::from_secs(1), queued)
                .await
                .unwrap()
                .unwrap();
            drop(grant);
        });
        assert_eq!(coordinator.stats().active_builds, 0);
    }

    #[tokio::test]
    async fn release_does_not_take_the_queue_lock() {
        let coordinator = coordinator(1, 1);
        let grant = coordinator.admit(None).await.unwrap();
        let guard = coordinator.queue.lock().unwrap();
        let (finished, ready) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            drop(grant);
            finished.send(()).unwrap();
        });
        ready.recv_timeout(Duration::from_secs(1)).unwrap();
        drop(guard);
        thread.join().unwrap();
        assert_eq!(coordinator.stats().granted_memory_bytes, 0);
    }

    #[tokio::test]
    async fn cancellation_racing_release_reclaims_exactly_once() {
        let coordinator = coordinator(1, 1);
        for _ in 0..16 {
            let grant = coordinator.admit(None).await.unwrap();
            let mut queued = Box::pin(coordinator.admit(None));
            assert!(futures::poll!(&mut queued).is_pending());
            let thread = std::thread::spawn(move || drop(grant));
            drop(queued);
            thread.join().unwrap();
            assert_eq!(coordinator.stats().granted_memory_bytes, 0);
            assert_eq!(coordinator.stats().queued_builds, 0);
        }
    }

    #[test]
    fn coordinator_overhead_includes_preallocated_slots() {
        let coordinator = coordinator(1, 32);
        let queue = coordinator.queue.lock().unwrap();
        let allocation_bytes = std::mem::size_of::<IndexBuildCoordinator>()
            + queue.queue.capacity() * std::mem::size_of::<usize>()
            + queue.occupied.capacity()
            + coordinator.wakers.len() * std::mem::size_of::<AtomicWaker>()
            + 32 * std::mem::size_of::<IndexBuildAdmission>();
        assert!(allocation_bytes <= coordinator.config.overhead_bytes().unwrap());
    }

    #[rstest::rstest]
    #[case::zero_total(0, GRANT, 1)]
    #[case::zero_default(GRANT + 4608, 0, 1)]
    #[case::zero_queue(GRANT + 4608, GRANT, 0)]
    #[case::default_too_large(GRANT + 4608, usize::MAX, 1)]
    #[case::queue_overhead_overflow(usize::MAX, GRANT, usize::MAX)]
    fn invalid_configuration(
        #[case] total_memory_limit_bytes: usize,
        #[case] default_memory_limit_bytes: usize,
        #[case] max_queued_builds: usize,
    ) {
        let config = IndexBuildCoordinatorConfig {
            total_memory_limit_bytes,
            default_memory_limit_bytes,
            max_queued_builds,
        };
        let error = config.validate().unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(!error.to_string().is_empty());
    }

    #[test]
    fn defaults_resolve_only_when_policy_exists() {
        let coordinator = coordinator(1, 1);
        let resolved =
            resolve_index_build_options(IndexBuildOptions::default(), Some(&coordinator)).unwrap();
        assert_eq!(resolved.memory_limit_bytes, Some(GRANT));
        assert_eq!(
            resolve_index_build_options(IndexBuildOptions::default(), None).unwrap(),
            IndexBuildOptions::default()
        );
    }

    #[rstest::rstest]
    #[case::install("install")]
    #[case::late("late")]
    #[case::late_context("late_context")]
    #[case::single_cpu("single_cpu")]
    #[case::blocking_callback("blocking_callback")]
    fn process_policy_in_subprocess(#[case] mode: &str) {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "resources::admission::tests::process_policy_child",
                "--nocapture",
            ])
            .env("LANCE_INDEX_ADMISSION_TEST", mode)
            .env("LANCE_CPU_THREADS", "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn process_policy_child() {
        let Ok(mode) = std::env::var("LANCE_INDEX_ADMISSION_TEST") else {
            return;
        };
        let config = coordinator(1, 1).config.clone();
        if mode == "blocking_callback" {
            use super::super::IndexBuildResources;
            configure_index_build_coordinator(config).unwrap();
            let runtime = tokio::runtime::Builder::new_current_thread()
                .max_blocking_threads(1)
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                use lance_io::spill::SpillStore;
                let scratch = Arc::new(LocalSpillStore::default());
                drop(scratch.new_spill().await.unwrap());
                let parent =
                    IndexBuildResources::acquire(IndexBuildOptions::default(), scratch.clone())
                        .await
                        .unwrap();
                let scope = parent
                    .scope(async { capture_index_build_callback_scope().unwrap() })
                    .await;
                let before = scratch.metrics().snapshot();
                let coordinator = process_index_build_coordinator().unwrap();
                let mut next = Box::pin(coordinator.admit(None));
                assert!(futures::poll!(&mut next).is_pending());
                let before_queue = coordinator.stats().queued_builds;
                let handle = tokio::runtime::Handle::current();
                let callback = tokio::task::spawn_blocking(move || {
                    scope.run(|| {
                        handle.block_on(async {
                            tokio::time::timeout(
                                Duration::from_secs(1),
                                IndexBuildResources::acquire(
                                    IndexBuildOptions::default(),
                                    scratch.clone(),
                                ),
                            )
                            .await
                            .unwrap()
                            .unwrap_err()
                        })
                    })
                });
                let error = callback.await.unwrap();
                assert!(matches!(error, Error::InvalidInput { .. }));
                assert!(
                    error
                        .to_string()
                        .contains("reentrant index build admission")
                );
                assert_eq!(coordinator.stats().queued_builds, before_queue);
                assert_eq!(parent.statistics().snapshot().peak_dispatched_tasks, 0);
                assert_eq!(before.cleanup_failures, 0);
                drop(parent);
                drop(next.await.unwrap());
            });
        } else if mode == "single_cpu" {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                let coordinator = coordinator(1, 1);
                let grant = coordinator.admit(None).await.unwrap();
                let (send, mut recv) = tokio::sync::mpsc::channel(1);
                let producer_grant = grant.clone();
                let producer = tokio::spawn(async move {
                    for _ in 0..4 {
                        let owner = producer_grant.clone();
                        let output = lance_core::utils::tokio::spawn_cpu(move || {
                            let mut values = (0..1024u64).rev().collect::<Vec<_>>();
                            for _ in 0..16 {
                                values.reverse();
                                values.sort_unstable();
                            }
                            Ok::<_, Error>((values, owner))
                        })
                        .await
                        .unwrap();
                        send.send(output).await.unwrap();
                    }
                });
                let consumer = tokio::spawn(async move {
                    let mut count = 0;
                    while let Some((values, owner)) = recv.recv().await {
                        let (sum, owner) = lance_core::utils::tokio::spawn_cpu(move || {
                            let sum =
                                (0..128).fold(0, |total, _| total + values.iter().sum::<u64>());
                            Ok::<_, Error>((sum, owner))
                        })
                        .await
                        .unwrap();
                        assert_eq!(sum, 128 * (1023 * 1024 / 2));
                        drop(owner);
                        count += 1;
                    }
                    assert_eq!(count, 4);
                });
                let mut next = Box::pin(coordinator.admit(None));
                assert!(futures::poll!(&mut next).is_pending());
                drop(grant);
                tokio::time::timeout(Duration::from_secs(1), async {
                    producer.await.unwrap();
                    consumer.await.unwrap();
                    drop(next.await.unwrap());
                })
                .await
                .unwrap();
                assert_eq!(coordinator.stats().active_builds, 0);
                assert_eq!(coordinator.stats().peak_granted_memory_bytes, GRANT);
            });
        } else if mode == "late" || mode == "late_context" {
            if mode == "late_context" {
                let resources = super::super::IndexBuildResources::try_new(
                    IndexBuildOptions::default(),
                    Arc::new(LocalSpillStore::default()),
                )
                .unwrap();
                drop(resources);
            } else {
                assert!(process_index_build_coordinator().is_none());
            }
            let error = configure_index_build_coordinator(config).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("before the first"));
        } else {
            assert!(index_build_admission_stats().is_none());
            configure_index_build_coordinator(config.clone()).unwrap();
            assert_eq!(index_build_admission_stats().unwrap().active_builds, 0);
            let first = process_index_build_coordinator().unwrap();
            let error = super::super::IndexBuildResources::try_new(
                IndexBuildOptions::default(),
                Arc::new(LocalSpillStore::default()),
            )
            .unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }));
            assert!(
                error
                    .to_string()
                    .contains("default_memory_limit_bytes=131072")
            );
            configure_index_build_coordinator(config.clone()).unwrap();
            let second = process_index_build_coordinator().unwrap();
            assert!(Arc::ptr_eq(&first, &second));
            let different = IndexBuildCoordinatorConfig {
                max_queued_builds: 2,
                total_memory_limit_bytes: config.total_memory_limit_bytes + 512,
                ..config
            };
            let error = configure_index_build_coordinator(different).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("already configured"));
        }
    }
}
