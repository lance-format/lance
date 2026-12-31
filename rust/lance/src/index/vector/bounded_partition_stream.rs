// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::{Context, Poll};

use futures::Stream;
use futures::future::BoxFuture;
use futures::task::AtomicWaker;
use lance_core::utils::tokio::capture_compute_concurrency;
use lance_core::{Error, Result};
use lance_index::vector::v3::shuffler::memory::{MemoryPoolBroker, MemoryPoolLease};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinSet;

/// Aggregate writer cache pool reserved across all concurrent non-colocated
/// segment remap builders on uncapped (>= 2 GiB) hosts.
///
/// Combined with [`UNCAPPED_SHARED_DECODED_BUDGET_BYTES`] (`192 MiB`), this
/// bounds total active decoded + cross-partition writer cache working sets to
/// `<= 256 MiB` without holding semaphore permits across partition boundaries.
pub const WRITER_CACHE_POOL_BYTES: usize = 64 * 1024 * 1024;
const UNCAPPED_SHARED_DECODED_BUDGET_BYTES: usize = 192 * 1024 * 1024;
const MIN_CONSTRAINED_SHARED_DECODED_BUDGET_BYTES: usize = 2 * 1024 * 1024;
const MAX_CONSTRAINED_SHARED_DECODED_BUDGET_BYTES: usize = 32 * 1024 * 1024;
const MIN_PER_BUILDER_WRITER_CACHE_BYTES: usize = 2 * 1024 * 1024;
const MAX_PER_BUILDER_WRITER_CACHE_BYTES: usize = 16 * 1024 * 1024;

/// Shared FIFO decoded-byte admission budget across one or more concurrent
/// `IvfIndexBuilder` remap streams.
///
/// Charges are measured in KiB (`1024`-byte units) against a `tokio::sync::Semaphore`.
/// Downward reconciliation immediately splits and releases excess permits. Upward
/// reconciliation (for variable-width multivector rows whose materialized size
/// exceeds the schema estimate) uses non-blocking `try_acquire_many_owned`; any
/// unacquired shortfall is tracked in `unbacked_kib`, halting new future-partition
/// admissions across all builders until already-admitted lower-ID partitions drain
/// and release their permits.
pub struct SharedDecodedBudget {
    semaphore: Arc<Semaphore>,
    max_kib: u32,
    partition_budget_bytes: usize,
    max_concurrent_builders: usize,
    unbacked_kib: AtomicUsize,
    unbacked_cleared: Notify,
    #[cfg(test)]
    peak_kib: AtomicUsize,
}

impl SharedDecodedBudget {
    pub fn new(partition_budget_bytes: usize, max_concurrent_builders: usize) -> Self {
        let partition_budget_bytes = partition_budget_bytes.max(1024);
        let max_kib = u32::try_from(partition_budget_bytes.div_ceil(1024))
            .unwrap_or(u32::MAX)
            .max(1);
        Self {
            semaphore: Arc::new(Semaphore::new(max_kib as usize)),
            max_kib,
            partition_budget_bytes,
            max_concurrent_builders: max_concurrent_builders.max(1),
            unbacked_kib: AtomicUsize::new(0),
            unbacked_cleared: Notify::new(),
            #[cfg(test)]
            peak_kib: AtomicUsize::new(0),
        }
    }

    pub fn for_memory_limit(memory_limit: Option<u64>, max_concurrent_builders: usize) -> Self {
        let partition_budget_bytes =
            if let Some(limit) = lance_core::memory::constrained_cgroup_limit_bytes(memory_limit) {
                (limit / 12).clamp(
                    MIN_CONSTRAINED_SHARED_DECODED_BUDGET_BYTES as u64,
                    MAX_CONSTRAINED_SHARED_DECODED_BUDGET_BYTES as u64,
                ) as usize
            } else {
                UNCAPPED_SHARED_DECODED_BUDGET_BYTES
            };
        Self::new(partition_budget_bytes, max_concurrent_builders)
    }

    pub fn partition_budget_bytes(&self) -> usize {
        self.partition_budget_bytes
    }

    /// Static per-builder writer `data_cache_bytes` cap when
    /// `colocate_partition_pages == false` on uncapped hosts.
    pub fn per_builder_writer_cache_bytes(&self) -> usize {
        (WRITER_CACHE_POOL_BYTES / self.max_concurrent_builders.max(1)).clamp(
            MIN_PER_BUILDER_WRITER_CACHE_BYTES,
            MAX_PER_BUILDER_WRITER_CACHE_BYTES,
        )
    }

    fn charge_kib(&self, weight_bytes: usize) -> u32 {
        let kib = u32::try_from(weight_bytes.div_ceil(1024)).unwrap_or(self.max_kib);
        kib.clamp(1, self.max_kib)
    }

    #[cfg(test)]
    pub fn max_kib(&self) -> usize {
        self.max_kib as usize
    }

    #[cfg(test)]
    pub fn available_kib(&self) -> usize {
        self.semaphore.available_permits()
    }

    #[cfg(test)]
    pub fn unbacked_kib(&self) -> usize {
        self.unbacked_kib.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub fn peak_kib(&self) -> usize {
        self.peak_kib.load(Ordering::Acquire)
    }

    #[cfg(test)]
    fn record_peak(&self) {
        let reserved = (self.max_kib as usize)
            .saturating_sub(self.semaphore.available_permits())
            .saturating_add(self.unbacked_kib.load(Ordering::Acquire));
        self.peak_kib.fetch_max(reserved, Ordering::AcqRel);
    }

    pub async fn acquire_owned(self: Arc<Self>, weight_bytes: usize) -> Result<SharedBudgetPermit> {
        let charge_kib = self.charge_kib(weight_bytes);
        loop {
            while self.unbacked_kib.load(Ordering::Acquire) > 0 {
                let notified = self.unbacked_cleared.notified();
                if self.unbacked_kib.load(Ordering::Acquire) == 0 {
                    break;
                }
                notified.await;
            }
            let permit = self
                .semaphore
                .clone()
                .acquire_many_owned(charge_kib)
                .await
                .map_err(|_| Error::internal("shared decoded budget semaphore closed"))?;
            // A waiter queued on the semaphore before `unbacked_kib` rose can
            // wake up while debt is still active. Release and retry so new
            // future-partition admissions wait for debt to drain.
            if self.unbacked_kib.load(Ordering::Acquire) > 0 {
                drop(permit);
                continue;
            }
            #[cfg(test)]
            self.record_peak();
            return Ok(SharedBudgetPermit {
                budget: self,
                permit: Some(permit),
                held_kib: charge_kib,
                unbacked_kib: 0,
            });
        }
    }
}

pub struct SharedBudgetPermit {
    budget: Arc<SharedDecodedBudget>,
    permit: Option<OwnedSemaphorePermit>,
    held_kib: u32,
    unbacked_kib: usize,
}

impl SharedBudgetPermit {
    pub fn reconcile(&mut self, actual_bytes: usize) {
        let target_kib = self.budget.charge_kib(actual_bytes);
        let current_total = (self.held_kib as usize).saturating_add(self.unbacked_kib);
        let target = target_kib as usize;
        match target.cmp(&current_total) {
            std::cmp::Ordering::Less => {
                let mut excess = current_total - target;
                if self.unbacked_kib > 0 {
                    let drop_debt = excess.min(self.unbacked_kib);
                    self.unbacked_kib -= drop_debt;
                    excess -= drop_debt;
                    let prev = self
                        .budget
                        .unbacked_kib
                        .fetch_sub(drop_debt, Ordering::AcqRel);
                    if prev == drop_debt {
                        self.budget.unbacked_cleared.notify_waiters();
                    }
                }
                if excess > 0
                    && let Some(permit) = self.permit.as_mut()
                {
                    let release = excess.min((self.held_kib as usize).saturating_sub(1));
                    if release > 0
                        && let Some(split) = permit.split(release)
                    {
                        self.held_kib = self.held_kib.saturating_sub(release as u32);
                        drop(split);
                    }
                }
            }
            std::cmp::Ordering::Greater => {
                let mut extra = (target - current_total) as u32;
                if let Some(permit) = self.permit.as_mut() {
                    match self.budget.semaphore.clone().try_acquire_many_owned(extra) {
                        Ok(more) => {
                            permit.merge(more);
                            self.held_kib = self.held_kib.saturating_add(extra);
                            extra = 0;
                        }
                        Err(_) => {
                            let avail = u32::try_from(self.budget.semaphore.available_permits())
                                .unwrap_or(extra)
                                .min(extra);
                            if avail > 0
                                && let Ok(more) =
                                    self.budget.semaphore.clone().try_acquire_many_owned(avail)
                            {
                                permit.merge(more);
                                self.held_kib = self.held_kib.saturating_add(avail);
                                extra = extra.saturating_sub(avail);
                            }
                        }
                    }
                }
                if extra > 0 {
                    let shortfall = extra as usize;
                    self.unbacked_kib = self.unbacked_kib.saturating_add(shortfall);
                    self.budget
                        .unbacked_kib
                        .fetch_add(shortfall, Ordering::AcqRel);
                }
                #[cfg(test)]
                self.budget.record_peak();
            }
            std::cmp::Ordering::Equal => {}
        }
    }
}

impl Drop for SharedBudgetPermit {
    fn drop(&mut self) {
        // Return semaphore permits before waking debt waiters so woken callers
        // observe the freed capacity immediately.
        drop(self.permit.take());
        if self.unbacked_kib > 0 {
            let prev = self
                .budget
                .unbacked_kib
                .fetch_sub(self.unbacked_kib, Ordering::AcqRel);
            if prev == self.unbacked_kib {
                self.budget.unbacked_cleared.notify_waiters();
            }
        }
    }
}

/// Work admitted to [`BoundedPartitionStream`].
pub(super) type WeightedJobStarter<T> = Box<
    dyn FnOnce(AdmissionPermit) -> BoxFuture<'static, Result<(T, AdmissionPermit)>>
        + Send
        + 'static,
>;

/// Reactive fallback invoked when `MemoryPool::try_grow` rejects a job on an
/// otherwise empty IVF build budget (`current_entries == 0`).
pub(super) enum PoolFallback<T> {
    /// Split a multi-partition window into ascending singleton jobs placed at
    /// the front of `front_queue` (drained BEFORE `input`).
    SplitInto(Vec<WeightedJob<T>>),
    /// Run an exclusive streaming job when `current_entries == 0`,
    /// `broker.unbacked_bytes() == 0`, and no other exclusive job is active.
    StreamExclusive(WeightedJobStarter<T>),
}

type PoolFallbackFn<T> = Box<dyn FnOnce() -> PoolFallback<T> + Send + 'static>;

pub(super) struct WeightedJob<T> {
    weight_bytes: usize,
    start: WeightedJobStarter<T>,
    fallback: Option<PoolFallbackFn<T>>,
    exclusive_streaming: bool,
}

impl<T> WeightedJob<T> {
    #[cfg(test)]
    pub(super) fn new(
        weight_bytes: usize,
        future: impl Future<Output = Result<T>> + Send + 'static,
    ) -> Self {
        Self {
            weight_bytes,
            start: Box::new(move |permit| {
                Box::pin(async move { future.await.map(|value| (value, permit)) })
            }),
            fallback: None,
            exclusive_streaming: false,
        }
    }

    pub(super) fn with_permit<F, Fut>(weight_bytes: usize, start: F) -> Self
    where
        F: FnOnce(AdmissionPermit) -> Fut + Send + 'static,
        Fut: Future<Output = Result<(T, AdmissionPermit)>> + Send + 'static,
    {
        Self {
            weight_bytes,
            start: Box::new(move |permit| Box::pin(start(permit))),
            fallback: None,
            exclusive_streaming: false,
        }
    }

    pub(super) fn with_pool_fallback<F, Fut, Fb>(
        weight_bytes: usize,
        start: F,
        fallback: Fb,
    ) -> Self
    where
        F: FnOnce(AdmissionPermit) -> Fut + Send + 'static,
        Fut: Future<Output = Result<(T, AdmissionPermit)>> + Send + 'static,
        Fb: FnOnce() -> PoolFallback<T> + Send + 'static,
    {
        Self {
            weight_bytes,
            start: Box::new(move |permit| Box::pin(start(permit))),
            fallback: Some(Box::new(fallback)),
            exclusive_streaming: false,
        }
    }

    pub(super) fn exclusive_streaming(start: WeightedJobStarter<T>) -> Self {
        Self {
            weight_bytes: 0,
            start,
            fallback: None,
            exclusive_streaming: true,
        }
    }
}

/// A completed job whose admission charge remains held until the result is dropped.
///
/// Keeping the permit with a result bounds both active builds and results waiting for
/// an earlier partition to finish.
pub(super) struct Budgeted<T> {
    pub(super) value: T,
    pub(super) permit: Option<Arc<AdmissionPermit>>,
    pub(super) entry_permit: Option<OwnedSemaphorePermit>,
    pub(super) output_lease: Option<MemoryPoolLease>,
}

impl<T> Budgeted<T> {
    pub(super) fn untracked(value: T) -> Self {
        Self {
            value,
            permit: None,
            entry_permit: None,
            output_lease: None,
        }
    }
}

/// Buffers out-of-order partition results and exposes only the next id to write.
pub(super) struct OrderedPartitionResults<T> {
    next_partition_id: usize,
    num_partitions: usize,
    pending: BTreeMap<usize, T>,
}

impl<T> OrderedPartitionResults<T> {
    pub(super) fn new(num_partitions: usize) -> Self {
        Self {
            next_partition_id: 0,
            num_partitions,
            pending: BTreeMap::new(),
        }
    }

    pub(super) fn push(&mut self, partition_id: usize, value: T) -> Result<()> {
        if partition_id >= self.num_partitions {
            return Err(Error::internal(format!(
                "partition build returned out-of-range partition id {} for {} partitions",
                partition_id, self.num_partitions
            )));
        }
        if partition_id < self.next_partition_id
            || self.pending.insert(partition_id, value).is_some()
        {
            return Err(Error::internal(format!(
                "partition build returned duplicate partition id {}",
                partition_id
            )));
        }
        Ok(())
    }

    pub(super) fn pop_next(&mut self) -> Option<(usize, T)> {
        let partition_id = self.next_partition_id;
        let value = self.pending.remove(&partition_id)?;
        self.next_partition_id += 1;
        Some((partition_id, value))
    }

    pub(super) fn finish(&self) -> Result<()> {
        if self.next_partition_id != self.num_partitions {
            return Err(Error::internal(format!(
                "partition build stream ended before partition {} of {}; buffered partition ids: {:?}",
                self.next_partition_id,
                self.num_partitions,
                self.pending.keys().copied().collect::<Vec<_>>()
            )));
        }
        Ok(())
    }
}

pub(super) struct AdmissionPermit {
    budget: Arc<Budget>,
    charged_bytes: usize,
    shared_permit: Option<SharedBudgetPermit>,
    broker_lease: Option<MemoryPoolLease>,
    exclusive_flag: Option<Arc<AtomicBool>>,
}

impl AdmissionPermit {
    /// Bytes currently reserved by this permit (from the broker lease when
    /// attached, else the static budget charge).
    pub(super) fn reserved_bytes(&self) -> usize {
        self.broker_lease
            .as_ref()
            .map(MemoryPoolLease::reserved_bytes)
            .unwrap_or(self.charged_bytes)
    }

    /// Detach the underlying `MemoryPoolLease` so a window job can transfer
    /// input-buffer ownership into a shared `Arc<WindowInputGuard>` that drops
    /// as soon as all `spawn_cpu` build tasks complete.
    pub(super) fn take_broker_lease(&mut self) -> Option<MemoryPoolLease> {
        self.broker_lease.take()
    }

    /// Reconcile the pre-decode admission charge to the materialized size.
    ///
    /// Oversized values remain charged at the cap. Estimates are conservative,
    /// so this normally releases capacity; an underestimate is still reflected
    /// in the budget to prevent admitting additional work against stale usage.
    pub(super) fn reconcile(&mut self, actual_bytes: usize) {
        if let Some(shared_permit) = self.shared_permit.as_mut() {
            shared_permit.reconcile(actual_bytes);
        }
        if let Some(lease) = self.broker_lease.as_mut() {
            lease.reconcile(actual_bytes);
        }
        let charged_bytes = actual_bytes.min(self.budget.max_bytes);
        match charged_bytes.cmp(&self.charged_bytes) {
            std::cmp::Ordering::Less => {
                self.budget
                    .current_bytes
                    .fetch_sub(self.charged_bytes - charged_bytes, Ordering::AcqRel);
            }
            std::cmp::Ordering::Greater => {
                let additional_bytes = charged_bytes - self.charged_bytes;
                let current_bytes = self
                    .budget
                    .current_bytes
                    .fetch_add(additional_bytes, Ordering::AcqRel)
                    + additional_bytes;
                #[cfg(not(test))]
                let _ = current_bytes;
                #[cfg(test)]
                self.budget
                    .peak_bytes
                    .fetch_max(current_bytes, Ordering::AcqRel);
            }
            std::cmp::Ordering::Equal => {}
        }
        self.charged_bytes = charged_bytes;
        self.budget.waker.wake();
    }
}

impl Drop for AdmissionPermit {
    fn drop(&mut self) {
        drop(self.broker_lease.take());
        drop(self.shared_permit.take());
        if let Some(flag) = self.exclusive_flag.take() {
            flag.store(false, Ordering::Release);
        }
        self.budget
            .current_bytes
            .fetch_sub(self.charged_bytes, Ordering::AcqRel);
        self.budget.current_entries.fetch_sub(1, Ordering::AcqRel);
        self.budget.waker.wake();
    }
}

struct Budget {
    max_bytes: usize,
    max_entries: usize,
    current_bytes: AtomicUsize,
    current_entries: AtomicUsize,
    waker: AtomicWaker,
    #[cfg(test)]
    peak_bytes: AtomicUsize,
    #[cfg(test)]
    peak_entries: AtomicUsize,
}

impl Budget {
    fn can_admit(&self, weight_bytes: usize) -> bool {
        let current_bytes = self.current_bytes.load(Ordering::Acquire);
        let current_entries = self.current_entries.load(Ordering::Acquire);
        if current_entries >= self.max_entries {
            return false;
        }
        if weight_bytes > self.max_bytes {
            // An oversized (hotspot) partition is charged at the cap and must run
            // alone. It cannot strand the oldest partition behind later work.
            return current_entries == 0;
        }
        current_bytes
            .checked_add(weight_bytes)
            .is_some_and(|total| total <= self.max_bytes)
    }

    fn admit(
        self: &Arc<Self>,
        weight_bytes: usize,
        shared_permit: Option<SharedBudgetPermit>,
        broker_lease: Option<MemoryPoolLease>,
        exclusive_flag: Option<Arc<AtomicBool>>,
    ) -> AdmissionPermit {
        let charged_bytes = weight_bytes.min(self.max_bytes);
        let current_bytes = self
            .current_bytes
            .fetch_add(charged_bytes, Ordering::AcqRel)
            + charged_bytes;
        let current_entries = self.current_entries.fetch_add(1, Ordering::AcqRel) + 1;
        #[cfg(not(test))]
        let _ = (current_bytes, current_entries);
        #[cfg(test)]
        {
            self.peak_bytes.fetch_max(current_bytes, Ordering::AcqRel);
            self.peak_entries
                .fetch_max(current_entries, Ordering::AcqRel);
        }
        AdmissionPermit {
            budget: self.clone(),
            charged_bytes,
            shared_permit,
            broker_lease,
            exclusive_flag,
        }
    }
}

type PendingSharedAcquire<T> = (
    WeightedJob<T>,
    BoxFuture<'static, Result<SharedBudgetPermit>>,
);

/// Runs partition jobs out of order while bounding active and completed work.
///
/// The input is polled in partition order. A job is admitted only when both its
/// byte charge and the total number of active/completed entries fit. Oversized
/// jobs are charged at the byte cap and admitted only when the budget is empty.
///
/// Each admitted job runs as its own task, so it keeps making progress while the
/// consumer is busy with an earlier result. Otherwise a job paused mid-read can
/// hold a reader lock that the consumer needs (for example, to stream an earlier
/// oversized partition from the same file), and neither side ever proceeds.
/// Dropping the stream, or the first error, aborts every job still running.
pub(super) struct BoundedPartitionStream<S, T> {
    input: S,
    pending: Option<WeightedJob<T>>,
    front_queue: VecDeque<WeightedJob<T>>,
    pending_shared_acquire: Option<PendingSharedAcquire<T>>,
    shared_budget: Option<Arc<SharedDecodedBudget>>,
    broker: Option<Arc<MemoryPoolBroker>>,
    exclusive_active: Arc<AtomicBool>,
    in_flight: JoinSet<Result<Budgeted<T>>>,
    budget: Arc<Budget>,
    max_concurrency: usize,
    is_input_done: bool,
    is_failed: bool,
}

impl<S, T: Send + 'static> BoundedPartitionStream<S, T>
where
    S: Stream<Item = Result<WeightedJob<T>>> + Unpin,
{
    pub(super) fn try_new(
        input: S,
        max_concurrency: usize,
        max_bytes: usize,
        max_entries: usize,
    ) -> Result<Self> {
        Self::try_new_with_shared_budget(input, max_concurrency, max_bytes, max_entries, None)
    }

    pub(super) fn try_new_with_shared_budget(
        input: S,
        max_concurrency: usize,
        max_bytes: usize,
        max_entries: usize,
        shared_budget: Option<Arc<SharedDecodedBudget>>,
    ) -> Result<Self> {
        Self::try_new_inner(
            input,
            max_concurrency,
            max_bytes,
            max_entries,
            shared_budget,
            None,
        )
    }

    pub(super) fn try_new_with_memory_pool(
        input: S,
        max_concurrency: usize,
        max_bytes: usize,
        max_entries: usize,
        broker: Arc<MemoryPoolBroker>,
    ) -> Result<Self> {
        Self::try_new_inner(
            input,
            max_concurrency,
            max_bytes,
            max_entries,
            None,
            Some(broker),
        )
    }

    fn try_new_inner(
        input: S,
        max_concurrency: usize,
        max_bytes: usize,
        max_entries: usize,
        shared_budget: Option<Arc<SharedDecodedBudget>>,
        broker: Option<Arc<MemoryPoolBroker>>,
    ) -> Result<Self> {
        if max_concurrency == 0 || max_bytes == 0 || max_entries == 0 {
            return Err(Error::invalid_input(format!(
                "bounded partition stream limits must be non-zero: max_concurrency={}, max_bytes={}, max_entries={}",
                max_concurrency, max_bytes, max_entries
            )));
        }
        Ok(Self {
            input,
            pending: None,
            front_queue: VecDeque::new(),
            pending_shared_acquire: None,
            shared_budget,
            broker,
            exclusive_active: Arc::new(AtomicBool::new(false)),
            in_flight: JoinSet::new(),
            budget: Arc::new(Budget {
                max_bytes,
                max_entries,
                current_bytes: AtomicUsize::new(0),
                current_entries: AtomicUsize::new(0),
                waker: AtomicWaker::new(),
                #[cfg(test)]
                peak_bytes: AtomicUsize::new(0),
                #[cfg(test)]
                peak_entries: AtomicUsize::new(0),
            }),
            max_concurrency,
            is_input_done: false,
            is_failed: false,
        })
    }

    fn start(
        &mut self,
        job: WeightedJob<T>,
        shared_permit: Option<SharedBudgetPermit>,
        broker_lease: Option<MemoryPoolLease>,
        exclusive_flag: Option<Arc<AtomicBool>>,
    ) {
        let permit = self.budget.admit(
            job.weight_bytes,
            shared_permit,
            broker_lease,
            exclusive_flag,
        );
        let future = (job.start)(permit);
        self.in_flight
            .spawn(lance_core::cache::with_current_admission(
                capture_compute_concurrency(async move {
                    future.await.map(|(value, permit)| Budgeted {
                        value,
                        permit: Some(Arc::new(permit)),
                        entry_permit: None,
                        output_lease: None,
                    })
                }),
            ));
    }

    fn fail(&mut self) {
        self.is_failed = true;
        self.pending = None;
        self.front_queue.clear();
        self.pending_shared_acquire = None;
        self.in_flight = JoinSet::new();
    }

    #[cfg(test)]
    fn stats(&self) -> (usize, usize, usize, usize) {
        (
            self.budget.current_bytes.load(Ordering::Acquire),
            self.budget.peak_bytes.load(Ordering::Acquire),
            self.budget.current_entries.load(Ordering::Acquire),
            self.budget.peak_entries.load(Ordering::Acquire),
        )
    }
}

impl<S, T: Send + 'static> Stream for BoundedPartitionStream<S, T>
where
    S: Stream<Item = Result<WeightedJob<T>>> + Unpin,
{
    type Item = Result<Budgeted<T>>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.is_failed {
            return Poll::Ready(None);
        }
        self.budget.waker.register(cx.waker());
        if let Some(broker) = &self.broker {
            broker.register_waker(cx.waker());
        }

        loop {
            if self.in_flight.len() >= self.max_concurrency {
                break;
            }
            if self.exclusive_active.load(Ordering::Acquire) {
                break;
            }
            if let Some(broker) = &self.broker
                && broker.unbacked_bytes() > 0
            {
                break;
            }

            if let Some((job, mut acquire_fut)) = self.pending_shared_acquire.take() {
                match acquire_fut.as_mut().poll(cx) {
                    Poll::Ready(Ok(shared_permit)) => {
                        self.start(job, Some(shared_permit), None, None);
                        continue;
                    }
                    Poll::Ready(Err(error)) => {
                        self.fail();
                        return Poll::Ready(Some(Err(error)));
                    }
                    Poll::Pending => {
                        // Leave the shared acquisition parked and fall through to
                        // poll `self.in_flight` so already-admitted partitions
                        // keep making progress and releasing permits.
                        self.pending_shared_acquire = Some((job, acquire_fut));
                        break;
                    }
                }
            }

            // Strict admission priority: `pending` -> `front_queue` -> `input`.
            let next_job = if let Some(job) = self.pending.take() {
                Some(job)
            } else if let Some(job) = self.front_queue.pop_front() {
                Some(job)
            } else if !self.is_input_done {
                match Pin::new(&mut self.input).poll_next(cx) {
                    Poll::Ready(Some(Ok(job))) => Some(job),
                    Poll::Ready(Some(Err(error))) => {
                        self.fail();
                        return Poll::Ready(Some(Err(error)));
                    }
                    Poll::Ready(None) => {
                        self.is_input_done = true;
                        None
                    }
                    Poll::Pending => None,
                }
            } else {
                None
            };

            let Some(mut job) = next_job else {
                break;
            };

            if job.exclusive_streaming {
                let current_entries = self.budget.current_entries.load(Ordering::Acquire);
                if current_entries > 0 || self.exclusive_active.load(Ordering::Acquire) {
                    self.pending = Some(job);
                    break;
                }
                self.exclusive_active.store(true, Ordering::Release);
                let empty_lease = self.broker.as_ref().map(|b| b.empty_lease());
                let flag = Arc::clone(&self.exclusive_active);
                self.start(job, None, empty_lease, Some(flag));
                continue;
            }

            if let Some(broker) = self.broker.clone() {
                let current_entries = self.budget.current_entries.load(Ordering::Acquire);
                if !self.budget.can_admit(job.weight_bytes) {
                    self.pending = Some(job);
                    break;
                }
                match broker.try_acquire(job.weight_bytes) {
                    Ok(lease) => {
                        self.start(job, None, Some(lease), None);
                        continue;
                    }
                    Err(err) => {
                        if current_entries > 0 {
                            self.pending = Some(job);
                            break;
                        }
                        if let Some(fallback_fn) = job.fallback.take() {
                            match fallback_fn() {
                                PoolFallback::SplitInto(children) => {
                                    for child in children.into_iter().rev() {
                                        self.front_queue.push_front(child);
                                    }
                                    continue;
                                }
                                PoolFallback::StreamExclusive(stream_start) => {
                                    self.pending =
                                        Some(WeightedJob::exclusive_streaming(stream_start));
                                    continue;
                                }
                            }
                        }
                        self.fail();
                        return Poll::Ready(Some(Err(err)));
                    }
                }
            }

            if !self.budget.can_admit(job.weight_bytes) {
                self.pending = Some(job);
                break;
            }
            if let Some(shared_budget) = self.shared_budget.clone() {
                let weight = job.weight_bytes;
                let acquire_fut = Box::pin(shared_budget.acquire_owned(weight));
                self.pending_shared_acquire = Some((job, acquire_fut));
                continue;
            }
            self.start(job, None, None, None);
        }

        match self.in_flight.poll_join_next(cx) {
            Poll::Ready(Some(Ok(Ok(output)))) => Poll::Ready(Some(Ok(output))),
            Poll::Ready(Some(Ok(Err(error)))) => {
                self.fail();
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(Some(Err(join_error))) => match join_error.try_into_panic() {
                Ok(panic) => std::panic::resume_unwind(panic),
                Err(join_error) => {
                    self.fail();
                    Poll::Ready(Some(Err(join_error.into())))
                }
            },
            Poll::Ready(None)
                if self.is_input_done
                    && self.pending.is_none()
                    && self.front_queue.is_empty()
                    && self.pending_shared_acquire.is_none() =>
            {
                Poll::Ready(None)
            }
            Poll::Ready(None) | Poll::Pending => Poll::Pending,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use futures::stream;
    use futures::{StreamExt, TryStreamExt};

    use super::*;

    /// The runtime drops an aborted job shortly after the abort, not inside it.
    async fn wait_until(condition: impl Fn() -> bool) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while !condition() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("aborted job was never dropped");
    }

    #[tokio::test]
    async fn slow_head_does_not_block_later_jobs() {
        let jobs = (0..4).map(|partition_id| {
            Ok(WeightedJob::new(1, async move {
                tokio::time::sleep(Duration::from_millis(if partition_id == 0 {
                    40
                } else {
                    1
                }))
                .await;
                Ok(partition_id)
            }))
        });
        let mut output = BoundedPartitionStream::try_new(stream::iter(jobs), 4, 4, 4).unwrap();
        let first = output.next().await.unwrap().unwrap();
        assert_ne!(first.value, 0);
        let mut completed = vec![first.value];
        completed.extend(
            output
                .map(|result| result.unwrap().value)
                .collect::<Vec<_>>()
                .await,
        );
        completed.sort_unstable();
        assert_eq!(completed, vec![0, 1, 2, 3]);
    }

    /// Job 1 holds a lock across an await, as a partition read holds a page
    /// reader lock across its I/O. The consumer needs that lock to finish job
    /// 0's result and does not poll the stream meanwhile.
    #[tokio::test]
    async fn admitted_jobs_progress_while_the_consumer_is_not_polling() {
        let lock = Arc::new(tokio::sync::Mutex::new(()));
        let (io_done, io_wait) = tokio::sync::oneshot::channel::<()>();
        let job_lock = lock.clone();
        let jobs = vec![
            Ok(WeightedJob::new(1, async { Ok(0) })),
            Ok(WeightedJob::new(1, async move {
                let _guard = job_lock.lock().await;
                io_wait.await.unwrap();
                Ok(1)
            })),
        ];
        let mut output = BoundedPartitionStream::try_new(stream::iter(jobs), 2, 2, 2).unwrap();
        let first = output.next().await.unwrap().unwrap();
        assert_eq!(first.value, 0);
        // A consumer waiting on an earlier partition polls once more, so job 1
        // has started.
        assert!(futures::poll!(output.next()).is_pending());
        io_done.send(()).unwrap();

        let _guard = tokio::time::timeout(Duration::from_secs(10), lock.lock())
            .await
            .expect("job 1 stopped while holding the lock");
        assert_eq!(output.next().await.unwrap().unwrap().value, 1);
    }

    #[tokio::test]
    async fn byte_and_entry_caps_include_completed_results() {
        let jobs =
            (0..5).map(|partition_id| Ok(WeightedJob::new(3, async move { Ok(partition_id) })));
        let mut output = BoundedPartitionStream::try_new(stream::iter(jobs), 5, 6, 2).unwrap();
        let first = output.next().await.unwrap().unwrap();
        let second = output.next().await.unwrap().unwrap();
        let (_, peak_bytes, current_entries, peak_entries) = output.stats();
        assert_eq!(peak_bytes, 6);
        assert_eq!(current_entries, 2);
        assert_eq!(peak_entries, 2);
        drop((first, second));
        let mut remaining = 0;
        while let Some(result) = output.next().await {
            drop(result.unwrap());
            remaining += 1;
        }
        assert_eq!(remaining, 3);
        let (current_bytes, peak_bytes, current_entries, peak_entries) = output.stats();
        assert_eq!(current_bytes, 0);
        assert_eq!(peak_bytes, 6);
        assert_eq!(current_entries, 0);
        assert_eq!(peak_entries, 2);
    }

    #[tokio::test]
    async fn oversized_job_is_exclusive() {
        let jobs = vec![
            Ok(WeightedJob::new(2, async { Ok(0) })),
            Ok(WeightedJob::new(20, async { Ok(1) })),
            Ok(WeightedJob::new(2, async { Ok(2) })),
        ];
        let mut output = BoundedPartitionStream::try_new(stream::iter(jobs), 3, 8, 3).unwrap();
        let first = output.next().await.unwrap().unwrap();
        assert_eq!(first.value, 0);
        drop(first);
        let oversized = output.next().await.unwrap().unwrap();
        assert_eq!(oversized.value, 1);
        let (current_bytes, peak_bytes, current_entries, _) = output.stats();
        assert_eq!(current_bytes, 8);
        assert_eq!(peak_bytes, 8);
        assert_eq!(current_entries, 1);
        drop(oversized);
        assert_eq!(output.next().await.unwrap().unwrap().value, 2);
    }

    #[tokio::test]
    async fn oversized_materialization_starts_only_after_exclusive_admission() {
        let oversized_materialized = Arc::new(AtomicBool::new(false));
        let marker = oversized_materialized.clone();
        let jobs = vec![
            Ok(WeightedJob::new(2, async { Ok(0) })),
            Ok(WeightedJob::with_permit(
                20,
                move |mut admission| async move {
                    marker.store(true, Ordering::Release);
                    admission.reconcile(20);
                    Ok((1, admission))
                },
            )),
        ];
        let mut output = BoundedPartitionStream::try_new(stream::iter(jobs), 2, 8, 2).unwrap();

        let first = output.next().await.unwrap().unwrap();
        assert_eq!(first.value, 0);
        assert!(!oversized_materialized.load(Ordering::Acquire));

        drop(first);
        let oversized = output.next().await.unwrap().unwrap();
        assert_eq!(oversized.value, 1);
        assert!(oversized_materialized.load(Ordering::Acquire));
        let (current_bytes, peak_bytes, current_entries, _) = output.stats();
        assert_eq!(current_bytes, 8);
        assert_eq!(peak_bytes, 8);
        assert_eq!(current_entries, 1);
    }

    #[tokio::test]
    async fn actual_size_reconciliation_releases_admission_capacity() {
        let jobs = vec![
            Ok(WeightedJob::with_permit(8, |mut admission| async move {
                admission.reconcile(2);
                Ok((0, admission))
            })),
            Ok(WeightedJob::new(6, async { Ok(1) })),
        ];
        let mut output = BoundedPartitionStream::try_new(stream::iter(jobs), 2, 8, 2).unwrap();

        let first = output.next().await.unwrap().unwrap();
        assert_eq!(first.value, 0);
        // Job 1 fits only after job 0 reconciles down to 2 bytes, so it runs
        // while job 0's result is still held, without exceeding the byte cap.
        let second = output.next().await.unwrap().unwrap();
        assert_eq!(second.value, 1);
        let (current_bytes, peak_bytes, current_entries, peak_entries) = output.stats();
        assert_eq!(current_bytes, 8);
        assert_eq!(peak_bytes, 8);
        assert_eq!(current_entries, 2);
        assert_eq!(peak_entries, 2);
        drop((first, second));
    }

    #[tokio::test]
    async fn expanded_window_results_respect_partition_entry_cap() {
        struct ResidentResult(usize, Arc<AtomicUsize>);

        impl ResidentResult {
            fn new(value: usize, resident: Arc<AtomicUsize>) -> Self {
                resident.fetch_add(1, Ordering::AcqRel);
                Self(value, resident)
            }
        }

        impl Drop for ResidentResult {
            fn drop(&mut self) {
                self.1.fetch_sub(1, Ordering::AcqRel);
            }
        }

        let resident = Arc::new(AtomicUsize::new(0));
        let partition_entries = Arc::new(tokio::sync::Semaphore::new(1));
        let resident_for_job = resident.clone();
        let entries_for_job = partition_entries.clone();
        let jobs = vec![Ok(WeightedJob::with_permit(
            1,
            move |admission| async move {
                let builds = stream::iter((0..8).map(move |value| {
                    let resident = resident_for_job.clone();
                    let partition_entries = entries_for_job.clone();
                    async move {
                        let entry_permit = partition_entries.acquire_owned().await.unwrap();
                        Ok::<_, Error>((ResidentResult::new(value, resident), entry_permit))
                    }
                }))
                .buffer_unordered(8)
                .boxed();
                Ok((builds, admission))
            },
        ))];
        let windows = BoundedPartitionStream::try_new(stream::iter(jobs), 1, 1, 1).unwrap();
        let mut output = windows
            .map_ok(|window| {
                let Budgeted {
                    value: builds,
                    permit,
                    entry_permit,
                    output_lease: _,
                } = window;
                assert!(entry_permit.is_none());
                builds.map_ok(move |(value, entry_permit)| Budgeted {
                    value,
                    permit: permit.clone(),
                    entry_permit: Some(entry_permit),
                    output_lease: None,
                })
            })
            .try_flatten_unordered(Some(1))
            .boxed();

        let first = output.next().await.unwrap().unwrap();
        assert!(first.value.0 < 8);
        assert_eq!(resident.load(Ordering::Acquire), 1);
        assert!(
            tokio::time::timeout(Duration::from_millis(10), output.next())
                .await
                .is_err()
        );

        drop(first);
        while let Some(result) = output.next().await {
            let result = result.unwrap();
            assert_eq!(resident.load(Ordering::Acquire), 1);
            drop(result);
        }
        assert_eq!(resident.load(Ordering::Acquire), 0);
    }

    #[tokio::test]
    async fn shared_results_keep_their_window_entry_until_the_last_drop() {
        use futures::FutureExt;

        let jobs = (0..3).map(|i| Ok(WeightedJob::new(1, async move { Ok(i) })));
        let mut output = BoundedPartitionStream::try_new(stream::iter(jobs), 2, 64, 2).unwrap();
        let first = output.try_next().await.unwrap().unwrap();
        let second = output.try_next().await.unwrap().unwrap();
        // Simulate another partition result that retains a backing slice and
        // the same admission permit as the first result.
        let last_sibling = first.permit.clone().unwrap();
        drop(first);
        assert!(output.try_next().now_or_never().is_none());
        assert_eq!(output.stats(), (2, 2, 2, 2));
        drop(last_sibling);
        let third = output.try_next().await.unwrap().unwrap();
        assert_eq!(third.value, 2);
        drop((second, third));
        assert!(output.try_next().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn dropping_a_held_result_wakes_budget_blocked_stream() {
        let jobs = vec![
            Ok(WeightedJob::new(1, async { Ok(0) })),
            Ok(WeightedJob::new(1, async { Ok(1) })),
        ];
        let mut output = BoundedPartitionStream::try_new(stream::iter(jobs), 2, 1, 1).unwrap();
        let first = output.next().await.unwrap().unwrap();
        let next = output.next();
        tokio::pin!(next);
        assert!(
            tokio::time::timeout(Duration::from_millis(10), &mut next)
                .await
                .is_err()
        );
        drop(first);
        let second = tokio::time::timeout(Duration::from_millis(100), &mut next)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(second.value, 1);
    }

    #[tokio::test]
    async fn error_drops_pending_work() {
        let was_dropped = Arc::new(AtomicBool::new(false));
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let guard = DropFlag(was_dropped.clone());
        let jobs = vec![
            Ok(WeightedJob::new(1, async {
                Err::<usize, _>(Error::internal("build failed"))
            })),
            Ok(WeightedJob::new(1, async move {
                let _guard = guard;
                futures::future::pending::<()>().await;
                Ok(1)
            })),
        ];
        let mut output = BoundedPartitionStream::try_new(stream::iter(jobs), 2, 2, 2).unwrap();
        let Err(error) = output.next().await.unwrap() else {
            panic!("expected build failure");
        };
        assert!(error.to_string().contains("build failed"));
        wait_until(|| was_dropped.load(Ordering::Acquire)).await;
        assert!(output.next().await.is_none());
    }

    #[tokio::test]
    async fn dropping_stream_cancels_in_flight_work() {
        let was_dropped = Arc::new(AtomicBool::new(false));
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let guard = DropFlag(was_dropped.clone());
        let jobs = vec![Ok(WeightedJob::new(1, async move {
            let _guard = guard;
            futures::future::pending::<()>().await;
            Ok(0)
        }))];
        let mut output = BoundedPartitionStream::try_new(stream::iter(jobs), 1, 1, 1).unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(10), output.next())
                .await
                .is_err()
        );
        drop(output);
        wait_until(|| was_dropped.load(Ordering::Acquire)).await;
    }

    #[test]
    fn ordered_results_drain_in_partition_order_and_include_empty_values() {
        let mut results = OrderedPartitionResults::new(4);
        results.push(2, Some(2)).unwrap();
        assert!(results.pop_next().is_none());
        results.push(0, Some(0)).unwrap();
        assert_eq!(results.pop_next(), Some((0, Some(0))));
        results.push(1, None).unwrap();
        assert_eq!(results.pop_next(), Some((1, None)));
        assert_eq!(results.pop_next(), Some((2, Some(2))));
        results.push(3, Some(3)).unwrap();
        assert_eq!(results.pop_next(), Some((3, Some(3))));
        results.finish().unwrap();
    }

    #[test]
    fn ordered_results_reject_duplicate_out_of_range_and_missing() {
        let mut pending_duplicate = OrderedPartitionResults::new(2);
        pending_duplicate.push(1, 1).unwrap();
        let error = pending_duplicate.push(1, 1).unwrap_err();
        assert!(error.to_string().contains("duplicate partition id 1"));

        let mut written_duplicate = OrderedPartitionResults::new(2);
        written_duplicate.push(0, 0).unwrap();
        assert_eq!(written_duplicate.pop_next(), Some((0, 0)));
        let error = written_duplicate.push(0, 0).unwrap_err();
        assert!(error.to_string().contains("duplicate partition id 0"));

        let mut out_of_range = OrderedPartitionResults::new(2);
        let error = out_of_range.push(2, 2).unwrap_err();
        assert!(error.to_string().contains("out-of-range partition id 2"));

        let mut missing = OrderedPartitionResults::new(3);
        missing.push(1, 1).unwrap();
        let error = missing.finish().unwrap_err();
        assert!(error.to_string().contains("ended before partition 0 of 3"));
        assert!(error.to_string().contains("[1]"));
    }

    #[tokio::test]
    async fn shared_decoded_budget_bounds_concurrent_builders_and_preserves_progress() {
        // 4 KiB shared budget across 3 concurrent builders; Builder 0 delays
        // partition 0 while later partitions complete and an oversized partition
        // follows, proving FIFO progress without deadlock and bounded peak_kib.
        let shared = Arc::new(SharedDecodedBudget::new(4 * 1024, 3));
        let mut handles = Vec::new();
        for builder_id in 0..3usize {
            let shared = Arc::clone(&shared);
            handles.push(tokio::spawn(async move {
                let jobs = (0..5usize).map(move |part_id| {
                    let weight = if builder_id == 0 && part_id == 3 {
                        8 * 1024 // oversized (> 4 KiB cap)
                    } else {
                        2 * 1024
                    };
                    Ok(WeightedJob::with_permit(
                        weight,
                        move |mut permit| async move {
                            if builder_id == 0 && part_id == 0 {
                                tokio::time::sleep(Duration::from_millis(30)).await;
                            } else {
                                tokio::time::sleep(Duration::from_millis(2)).await;
                            }
                            permit.reconcile(1024);
                            Ok((part_id, permit))
                        },
                    ))
                });
                let mut stream = BoundedPartitionStream::try_new_with_shared_budget(
                    stream::iter(jobs),
                    2,
                    4 * 1024,
                    4,
                    Some(shared),
                )
                .unwrap();
                let mut ordered = OrderedPartitionResults::new(5);
                let mut seen = Vec::new();
                while let Some(item) = stream.next().await {
                    let budgeted = item.unwrap();
                    ordered.push(budgeted.value, budgeted).unwrap();
                    while let Some((pid, budgeted)) = ordered.pop_next() {
                        seen.push(pid);
                        drop(budgeted);
                    }
                }
                ordered.finish().unwrap();
                assert_eq!(seen, vec![0, 1, 2, 3, 4]);
            }));
        }
        for handle in handles {
            handle.await.unwrap();
        }
        assert!(shared.peak_kib() <= shared.max_kib());
        assert_eq!(shared.available_kib(), shared.max_kib());
        assert_eq!(shared.unbacked_kib(), 0);
    }

    #[tokio::test]
    async fn shared_decoded_budget_upward_reconcile_post_acquire_recheck_and_drain() {
        // Exact Gate 1 R3 #1 interleaving:
        // 1. Shared budget = 4 KiB.
        // 2. Partition A0 holds 2 KiB; Partition A1 holds 2 KiB (0 KiB free).
        // 3. Waiter B queues on `acquire_owned(2 KiB)` BEFORE `unbacked_kib` rises.
        // 4. Partition A1 reconciles upward to 4 KiB -> `unbacked_kib` becomes 2.
        // 5. Partition A0 finishes and drops its 2 KiB semaphore permit while
        //    A1's `unbacked_kib == 2` is still active -> Waiter B's queued
        //    semaphore acquire wakes, MUST observe `unbacked_kib > 0`, release
        //    its permit, and stay parked until A1 drains!
        // 6. Partition A1 drops -> `unbacked_kib == 0` -> Waiter B completes.
        let shared = Arc::new(SharedDecodedBudget::new(4 * 1024, 2));
        let permit_a0 = Arc::clone(&shared).acquire_owned(2 * 1024).await.unwrap();
        let mut permit_a1 = Arc::clone(&shared).acquire_owned(2 * 1024).await.unwrap();
        assert_eq!(shared.available_kib(), 0);

        let b_acquired = Arc::new(AtomicBool::new(false));
        let b_acquired_task = Arc::clone(&b_acquired);
        let shared_b = Arc::clone(&shared);
        let waiter_b = tokio::spawn(async move {
            let permit = shared_b.acquire_owned(2 * 1024).await.unwrap();
            b_acquired_task.store(true, Ordering::Release);
            permit
        });
        // Give Waiter B time to park inside `semaphore.acquire_many_owned`.
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!b_acquired.load(Ordering::Acquire));

        // Upward reconcile on A1 while semaphore has 0 permits -> unbacked_kib = 2.
        permit_a1.reconcile(4 * 1024);
        assert_eq!(shared.unbacked_kib(), 2);

        // Drop A0 while A1 still holds debt: B's queued semaphore acquire wakes,
        // rechecks `unbacked_kib > 0`, drops permit, and MUST NOT acquire yet.
        drop(permit_a0);
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(
            !b_acquired.load(Ordering::Acquire),
            "waiter queued before debt rose must not acquire while unbacked_kib > 0"
        );
        assert_eq!(shared.available_kib(), 2);
        assert_eq!(shared.unbacked_kib(), 2);

        // Now drop A1 (clearing debt) -> B wakes and acquires cleanly.
        drop(permit_a1);
        let permit_b = tokio::time::timeout(Duration::from_secs(2), waiter_b)
            .await
            .expect("waiter_b should wake after debt clears")
            .unwrap();
        assert!(b_acquired.load(Ordering::Acquire));
        assert_eq!(shared.unbacked_kib(), 0);
        drop(permit_b);
        assert_eq!(shared.available_kib(), shared.max_kib());
    }

    #[tokio::test]
    async fn shared_decoded_budget_fail_and_cancellation_release_pending_and_active_permits() {
        // Case 1: Injected error triggers `fail()` while a later partition is
        // parked in `pending_shared_acquire` and another is in flight.
        let shared = Arc::new(SharedDecodedBudget::new(2 * 1024, 2));
        let jobs = vec![
            Ok(WeightedJob::new(1024, async move {
                tokio::time::sleep(Duration::from_millis(15)).await;
                Err::<usize, Error>(Error::internal("injected partition failure"))
            })),
            Ok(WeightedJob::new(1024, async move {
                futures::future::pending::<()>().await;
                Ok(1usize)
            })),
            Ok(WeightedJob::new(1024, async move { Ok(2usize) })),
        ];
        let mut failing_stream = BoundedPartitionStream::try_new_with_shared_budget(
            stream::iter(jobs),
            3,
            4 * 1024,
            4,
            Some(Arc::clone(&shared)),
        )
        .unwrap();
        let Err(err) = failing_stream.next().await.unwrap() else {
            panic!("expected failing job to return error");
        };
        assert!(err.to_string().contains("injected partition failure"));
        // Even BEFORE dropping `failing_stream`, `fail()` aborted `in_flight`
        // and cleared `pending_shared_acquire`, releasing every permit.
        wait_until(|| shared.available_kib() == shared.max_kib()).await;
        assert_eq!(shared.unbacked_kib(), 0);
        assert!(failing_stream.next().await.is_none());
        drop(failing_stream);

        // Case 2: Dropping a stream mid-flight while parked on `pending_shared_acquire`
        // releases all permits so a sibling builder completes cleanly.
        let holder = Arc::clone(&shared).acquire_owned(2 * 1024).await.unwrap();
        let parked_jobs = vec![Ok(WeightedJob::new(1024, async move { Ok(0usize) }))];
        let mut cancelled_stream = BoundedPartitionStream::try_new_with_shared_budget(
            stream::iter(parked_jobs),
            1,
            2 * 1024,
            1,
            Some(Arc::clone(&shared)),
        )
        .unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(15), cancelled_stream.next())
                .await
                .is_err()
        );
        drop(cancelled_stream);
        drop(holder);

        let sibling_jobs = vec![Ok(WeightedJob::new(2 * 1024, async move { Ok(42usize) }))];
        let mut sibling = BoundedPartitionStream::try_new_with_shared_budget(
            stream::iter(sibling_jobs),
            1,
            2 * 1024,
            1,
            Some(Arc::clone(&shared)),
        )
        .unwrap();
        assert_eq!(sibling.next().await.unwrap().unwrap().value, 42);
        drop(sibling);
        assert_eq!(shared.available_kib(), shared.max_kib());
        assert_eq!(shared.unbacked_kib(), 0);
    }

    #[test]
    fn shared_decoded_budget_writer_cache_pool_cap() {
        // Uncapped host with 8 concurrent builders: 192 MiB partition budget +
        // 8 * 8 MiB = 64 MiB writer cache pool = 256 MiB total ceiling.
        let uncapped = SharedDecodedBudget::for_memory_limit(None, 8);
        assert_eq!(uncapped.partition_budget_bytes(), 192 * 1024 * 1024);
        assert_eq!(uncapped.per_builder_writer_cache_bytes(), 8 * 1024 * 1024);
        assert!(
            uncapped.partition_budget_bytes() + 8 * uncapped.per_builder_writer_cache_bytes()
                <= 256 * 1024 * 1024
        );

        // Tight 192 MiB cgroup (concurrency = 1): 16 MiB partition budget.
        let tight = SharedDecodedBudget::for_memory_limit(Some(192 * 1024 * 1024), 1);
        assert_eq!(tight.partition_budget_bytes(), 16 * 1024 * 1024);
    }

    #[tokio::test]
    async fn memory_pool_split_priority_pending_front_queue_input_and_exclusive_isolation() {
        use std::sync::Mutex;
        use std::sync::atomic::AtomicUsize;

        use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool};
        use lance_index::vector::v3::shuffler::memory::MemoryPoolBroker;

        use crate::index::vector::builder::memory_pool::NoGrowMemoryPool;

        // 1. Strict `pending -> front_queue -> input` admission priority when a
        //    multi-partition window splits under MemoryPool pressure.
        let pool = NoGrowMemoryPool::new(100);
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
        let broker = MemoryPoolBroker::new(Arc::clone(&pool_dyn), "test_split_priority");
        let order = Arc::new(Mutex::new(Vec::<usize>::new()));

        let make_singleton = |id: usize, order: Arc<Mutex<Vec<usize>>>| {
            WeightedJob::new(30, async move {
                order.lock().unwrap().push(id);
                Ok(id)
            })
        };

        // Hold 50 bytes externally so a 90-byte window fails `try_grow` on an
        // empty stream and splits into three 30-byte singletons (which DO fit
        // into the remaining 50 bytes, one at a time!).
        let external = MemoryConsumer::new("external_holder").register(&pool_dyn);
        external.try_grow(50).unwrap();

        let o0 = Arc::clone(&order);
        let o1 = Arc::clone(&order);
        let o2 = Arc::clone(&order);
        let o3 = Arc::clone(&order);
        let split_called = Arc::new(AtomicUsize::new(0));
        let split_called_clone = Arc::clone(&split_called);

        let window_job = WeightedJob::with_pool_fallback(
            90,
            move |_permit| async move {
                panic!("oversized window should split instead of executing directly");
            },
            move || {
                split_called_clone.fetch_add(1, Ordering::SeqCst);
                PoolFallback::SplitInto(vec![
                    make_singleton(0, Arc::clone(&o0)),
                    make_singleton(1, Arc::clone(&o1)),
                    make_singleton(2, Arc::clone(&o2)),
                ])
            },
        );
        let later_job = make_singleton(3, o3);

        let mut stream = BoundedPartitionStream::try_new_with_memory_pool(
            stream::iter(vec![Ok(window_job), Ok(later_job)]),
            4,
            100,
            8,
            Arc::clone(&broker),
        )
        .unwrap();

        let mut out = Vec::new();
        while let Some(item) = stream.next().await {
            let budgeted = item.unwrap();
            out.push(budgeted.value);
            drop(budgeted);
        }
        assert_eq!(split_called.load(Ordering::SeqCst), 1);
        assert_eq!(out, vec![0, 1, 2, 3]);
        assert_eq!(*order.lock().unwrap(), vec![0, 1, 2, 3]);
        assert!(pool.peak_reserved() <= 100);
        drop(stream);
        drop(external);
        assert_eq!(pool.reserved(), 0);

        // 2. Exclusive streaming fallback waits for `in_flight == 0`, runs alone
        //    with `reserved_bytes() == 0`, and resumes normal jobs afterward.
        let active = Arc::new(AtomicUsize::new(0));
        let max_during_exclusive = Arc::new(AtomicUsize::new(0));
        let exclusive_reserved = Arc::new(AtomicUsize::new(usize::MAX));
        let a_ok = Arc::clone(&active);
        let a_ex = Arc::clone(&active);
        let max_ex = Arc::clone(&max_during_exclusive);
        let ex_res = Arc::clone(&exclusive_reserved);
        let a_after = Arc::clone(&active);

        let first = WeightedJob::new(40, async move {
            a_ok.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(15)).await;
            a_ok.fetch_sub(1, Ordering::SeqCst);
            Ok(10usize)
        });
        let oversized = WeightedJob::with_pool_fallback(
            200,
            move |_permit| async move {
                panic!("oversized singleton should use StreamExclusive fallback");
            },
            move || {
                let a_ex = Arc::clone(&a_ex);
                let max_ex = Arc::clone(&max_ex);
                let ex_res = Arc::clone(&ex_res);
                PoolFallback::StreamExclusive(Box::new(move |permit| {
                    Box::pin(async move {
                        ex_res.store(permit.reserved_bytes(), Ordering::SeqCst);
                        let prev = a_ex.fetch_add(1, Ordering::SeqCst);
                        max_ex.fetch_max(prev + 1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(15)).await;
                        a_ex.fetch_sub(1, Ordering::SeqCst);
                        Ok((20usize, permit))
                    })
                }))
            },
        );
        let after = WeightedJob::new(40, async move {
            a_after.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(5)).await;
            a_after.fetch_sub(1, Ordering::SeqCst);
            Ok(30usize)
        });

        let mut ex_stream = BoundedPartitionStream::try_new_with_memory_pool(
            stream::iter(vec![Ok(first), Ok(oversized), Ok(after)]),
            4,
            100,
            8,
            Arc::clone(&broker),
        )
        .unwrap();
        let mut ex_out = Vec::new();
        while let Some(item) = ex_stream.next().await {
            let budgeted = item.unwrap();
            ex_out.push(budgeted.value);
            drop(budgeted);
        }
        assert_eq!(ex_out, vec![10, 20, 30]);
        assert_eq!(exclusive_reserved.load(Ordering::SeqCst), 0);
        assert_eq!(max_during_exclusive.load(Ordering::SeqCst), 1);
        drop(ex_stream);
        assert_eq!(pool.reserved(), 0);
    }
}
