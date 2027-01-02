// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cell::UnsafeCell;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, OnceLock, atomic};
use std::task::{Context, Poll};
use std::time::Duration;

use futures::{Future, FutureExt};
use tokio::runtime::{Builder, Runtime};
use tracing::Span;

use crate::Error;

/// Process-wide defaults for Lance's compute pool.
///
/// Each `None` uses the corresponding environment variable, then the automatic
/// default. Explicit values take precedence over the environment. See [`configure`].
///
/// ```
/// use lance_core::utils::tokio::ComputeConfig;
/// let config = ComputeConfig { cpu_threads: Some(4), ..Default::default() };
/// assert_eq!(config.cpu_threads, Some(4));
/// ```
#[derive(Debug, Default, Clone, Copy)]
pub struct ComputeConfig {
    /// Number of compute workers, at least 1. Defaults to `LANCE_CPU_THREADS`,
    /// then the visible CPU count minus the I/O core reservation (at least 1).
    pub cpu_threads: Option<usize>,
    /// Cores reserved for I/O and control tasks; 0 reserves nothing. Defaults to
    /// `LANCE_IO_CORE_RESERVATION`, then a quarter of visible CPUs, capped at 2.
    /// This is subtracted from the CPU count only when no worker count is set.
    /// An explicit reservation must then leave at least one visible CPU.
    pub io_core_reservation: Option<usize>,
}

struct ResolvedComputeConfig {
    cpu_threads: usize,
    io_core_reservation: usize,
}

// One cell makes configuration atomic with respect to both public getters and
// runtime creation. In particular, reading the reservation also fixes the pool size.
static COMPUTE_CONFIG: OnceLock<ResolvedComputeConfig> = OnceLock::new();

/// Configure process-wide compute defaults before their first use.
///
/// This can be called after starting threads, without mutating the environment.
/// Returns [`Error::InvalidInput`] for invalid values or if configuration was
/// already fixed by this function, a compute-parallelism getter,
/// [`IO_CORE_RESERVATION`], or the CPU runtime. Failed validation does not fix
/// the configuration. Operation-specific limits still apply independently.
///
/// ```
/// use lance_core::utils::tokio::{configure, ComputeConfig};
/// # fn example() -> lance_core::Result<()> {
/// configure(ComputeConfig { cpu_threads: Some(4), io_core_reservation: Some(0) })?;
/// # Ok(())
/// # }
/// ```
pub fn configure(config: ComputeConfig) -> crate::Result<()> {
    let resolved = config.resolve()?;
    COMPUTE_CONFIG.set(resolved).map_err(|_| {
        Error::invalid_input("compute configuration is already fixed by configuration or first use")
    })
}

impl ComputeConfig {
    fn resolve(self) -> crate::Result<ResolvedComputeConfig> {
        let cpu_threads = match self.cpu_threads {
            Some(0) => {
                return Err(Error::invalid_input(
                    "cpu_threads must be at least 1, got 0",
                ));
            }
            Some(value) => Some(value),
            None => std::env::var("LANCE_CPU_THREADS")
                .ok()
                .map(|raw| crate::utils::parse::parse_env_int("LANCE_CPU_THREADS", &raw, 1))
                .transpose()
                .map_err(Error::invalid_input)?,
        };
        let cpus = num_cpus::get();
        let io_core_reservation = match self.io_core_reservation {
            Some(value) => {
                if cpu_threads.is_none() && value >= cpus {
                    return Err(Error::invalid_input(format!(
                        "io_core_reservation must be less than the visible CPU count {cpus}, got {value}"
                    )));
                }
                value
            }
            None => match std::env::var("LANCE_IO_CORE_RESERVATION") {
                Ok(raw) => crate::utils::parse::parse_env_int("LANCE_IO_CORE_RESERVATION", &raw, 0)
                    .map_err(Error::invalid_input)?,
                Err(_) => default_io_core_reservation(cpus),
            },
        };
        let cpu_threads = cpu_threads.unwrap_or_else(|| {
            if cpus <= io_core_reservation && cpus > 2 {
                log::warn!(
                    "Number of CPUs ({cpus}) is less than or equal to the IO core reservation \
                    ({io_core_reservation}); using 1 CPU for compute intensive tasks."
                );
            }
            cpus.saturating_sub(io_core_reservation).max(1)
        });
        Ok(ResolvedComputeConfig {
            cpu_threads,
            io_core_reservation,
        })
    }
}

fn compute_config() -> &'static ResolvedComputeConfig {
    COMPUTE_CONFIG.get_or_init(|| {
        ComputeConfig::default()
            .resolve()
            .unwrap_or_else(|error| panic!("{error}"))
    })
}

tokio::task_local! {
    static COMPUTE_CONCURRENCY: Option<NonZeroUsize>;
}

/// Process-wide compute parallelism, unaffected by operation-specific limits.
///
/// Use this when initializing shared runtimes or cached defaults, so the first
/// operation to initialize them cannot change other operations' parallelism.
///
/// ```
/// use lance_core::utils::tokio::get_global_num_compute_intensive_cpus;
/// let process_default = get_global_num_compute_intensive_cpus();
/// assert!(process_default > 0);
/// ```
pub fn get_global_num_compute_intensive_cpus() -> usize {
    compute_config().cpu_threads
}

/// Compute parallelism for the current operation, or the process-wide default.
pub fn get_num_compute_intensive_cpus() -> usize {
    limit_compute_concurrency(get_global_num_compute_intensive_cpus())
}

/// Apply the current operation's limit to a stage's configured parallelism.
/// Without an operation-specific limit, the configured value is unchanged.
///
/// ```
/// # use std::num::NonZeroUsize;
/// # use lance_core::utils::tokio::{with_compute_concurrency, limit_compute_concurrency};
/// # async fn example() {
/// with_compute_concurrency(NonZeroUsize::new(2).unwrap(), async {
///     assert_eq!(limit_compute_concurrency(8), 2);
///     assert_eq!(limit_compute_concurrency(1), 1);
/// }).await;
/// # }
/// ```
pub fn limit_compute_concurrency(parallelism: usize) -> usize {
    COMPUTE_CONCURRENCY
        .try_with(|limit| limit.map_or(parallelism, |limit| parallelism.min(limit.get())))
        .unwrap_or(parallelism)
}

/// Limit compute-stage parallelism while polling a future.
///
/// The limit is inherited by [`spawn`] and [`spawn_cpu`]. Nested scopes can
/// reduce it further. This controls stages that consult
/// [`get_num_compute_intensive_cpus`] or [`limit_compute_concurrency`]; it does
/// not resize shared runtimes or limit Rayon, I/O, or unrelated operations.
///
/// ```
/// # use std::num::NonZeroUsize;
/// # use lance_core::utils::tokio::{with_compute_concurrency, get_num_compute_intensive_cpus};
/// # async fn example() {
/// with_compute_concurrency(NonZeroUsize::new(1).unwrap(), async {
///     assert_eq!(get_num_compute_intensive_cpus(), 1);
/// }).await;
/// # }
/// ```
pub async fn with_compute_concurrency<T>(
    limit: NonZeroUsize,
    future: impl Future<Output = T>,
) -> T {
    let limit = COMPUTE_CONCURRENCY
        .try_with(|outer| outer.map_or(limit, |outer| outer.min(limit)))
        .unwrap_or(limit);
    COMPUTE_CONCURRENCY.scope(Some(limit), future).await
}

/// Capture the current compute limit for a future spawned outside [`spawn`],
/// for example with [`tokio::task::JoinSet::spawn`]. The limit is captured when
/// this function is called, rather than when the returned future is polled.
///
/// ```
/// # use std::num::NonZeroUsize;
/// # use lance_core::utils::tokio::{capture_compute_concurrency, with_compute_concurrency,
/// #     limit_compute_concurrency};
/// # async fn example() -> Result<(), tokio::task::JoinError> {
/// let mut tasks = tokio::task::JoinSet::new();
/// with_compute_concurrency(NonZeroUsize::new(1).unwrap(), async {
///     tasks.spawn(capture_compute_concurrency(async {
///         limit_compute_concurrency(8)
///     }));
/// }).await;
/// assert_eq!(tasks.join_next().await.unwrap()?, 1);
/// # Ok(())
/// # }
/// ```
pub fn capture_compute_concurrency<T>(future: impl Future<Output = T>) -> impl Future<Output = T> {
    COMPUTE_CONCURRENCY.scope(
        COMPUTE_CONCURRENCY.try_with(|limit| *limit).ok().flatten(),
        future,
    )
}

/// Number of CPU cores held back for I/O and control tasks.
///
/// Overridable via the `LANCE_IO_CORE_RESERVATION` environment variable. When
/// unset it is a quarter of the visible logical CPUs, rounded down and capped
/// at 2: `0` on up to 3 CPUs, `1` on 4 to 7, and `2` on 8 or more. `0` is
/// allowed (reserve nothing); [`get_num_compute_intensive_cpus`] subtracts this
/// from the core count to size the compute pool. Reading this also fixes the
/// process-wide compute configuration. Use [`configure`] to set these defaults
/// programmatically and receive validation errors instead of panicking on an
/// invalid environment variable at first access.
pub static IO_CORE_RESERVATION: LazyLock<usize> =
    LazyLock::new(|| compute_config().io_core_reservation);

/// The I/O core reservation when `LANCE_IO_CORE_RESERVATION` is unset: a quarter
/// of the visible cores, at most 2. A flat 2 left a 3-core machine, such as a
/// CPU-limited pod or a small Spark executor, with a single compute thread.
fn default_io_core_reservation(cpus: usize) -> usize {
    (cpus / 4).min(2)
}

fn create_runtime() -> Runtime {
    Builder::new_multi_thread()
        .thread_name("lance-cpu")
        .max_blocking_threads(get_global_num_compute_intensive_cpus())
        .worker_threads(1)
        // keep the thread alive "forever"
        .thread_keep_alive(Duration::from_secs(u64::MAX))
        .build()
        .unwrap()
}

static CPU_RUNTIME: atomic::AtomicPtr<Runtime> = atomic::AtomicPtr::new(std::ptr::null_mut());

static RUNTIME_INSTALLED: atomic::AtomicBool = atomic::AtomicBool::new(false);

static ATFORK_INSTALLED: atomic::AtomicBool = atomic::AtomicBool::new(false);

fn global_cpu_runtime() -> &'static Runtime {
    loop {
        let ptr = CPU_RUNTIME.load(Ordering::SeqCst);
        if !ptr.is_null() {
            // SAFETY: `ptr` was produced by `Box::into_raw` below and is only ever
            // reset to null by `atfork_tokio_child` in the forked child (single-
            // threaded, async-signal context). The `Box` is never reclaimed, so the
            // `Runtime` lives for the rest of the process.
            return unsafe { &*ptr };
        }
        if !RUNTIME_INSTALLED.fetch_or(true, Ordering::SeqCst) {
            break;
        }
        std::thread::yield_now();
    }
    if !ATFORK_INSTALLED.fetch_or(true, Ordering::SeqCst) {
        install_atfork();
    }
    let new_ptr = Box::into_raw(Box::new(create_runtime()));
    CPU_RUNTIME.store(new_ptr, Ordering::SeqCst);
    // SAFETY: `new_ptr` was just obtained from `Box::into_raw`, so it is non-null,
    // aligned, and points to a live `Runtime` that is never reclaimed.
    unsafe { &*new_ptr }
}

/// After a fork() operation, force re-creation of the BackgroundExecutor. Note: this function
/// runs in "async-signal context" which means that we can't (safely) do much here.
extern "C" fn atfork_tokio_child() {
    CPU_RUNTIME.store(std::ptr::null_mut(), Ordering::SeqCst);
    RUNTIME_INSTALLED.store(false, Ordering::SeqCst);
}

#[cfg(not(windows))]
fn install_atfork() {
    // SAFETY: `atfork_tokio_child` has the required C ABI and signature and is
    // valid for the process lifetime. The other handlers are `None`, and the
    // child handler performs only atomic stores.
    unsafe { libc::pthread_atfork(None, None, Some(atfork_tokio_child)) };
}

#[cfg(windows)]
fn install_atfork() {}

/// Spawn a future onto the current tokio runtime, like [`tokio::spawn`].
///
/// Prefer this over [`tokio::spawn`] in library code. `tokio::spawn` instantiates
/// tokio's task machinery (task cell, harness, vtable, `catch_unwind`, drop glue,
/// about 1.7K LLVM IR lines) once per future type, and every `async` block is its
/// own type. This hands tokio a single non-generic future type instead, so that
/// machinery is instantiated once for the whole program. The future and its
/// output share one extra allocation.
///
/// The returned handle mirrors [`tokio::task::JoinHandle`]: awaiting it yields
/// the task's output or a [`tokio::task::JoinError`], and it offers the same
/// `abort`/`abort_handle`/`is_finished` controls.
///
/// ```
/// # use lance_core::utils::tokio::spawn;
/// # async fn example() -> Result<(), tokio::task::JoinError> {
/// let output = spawn(async { 42 }).await?;
/// assert_eq!(output, 42);
/// # Ok(())
/// # }
/// ```
#[track_caller]
pub fn spawn<T: Send + 'static>(future: impl Future<Output = T> + Send + 'static) -> JoinHandle<T> {
    let task = Arc::new(SpawnedTask {
        stage: UnsafeCell::new(Stage::Running(future)),
    });
    JoinHandle {
        handle: spawn_erased_task(ErasedTask {
            task: task.clone(),
            compute_concurrency: COMPUTE_CONCURRENCY.try_with(|limit| *limit).ok().flatten(),
        }),
        task,
    }
}

/// Keep tokio's generic `spawn` instantiated for one concrete future type, in
/// this one place, instead of at every `spawn` call site.
#[track_caller]
fn spawn_erased_task(task: ErasedTask) -> tokio::task::JoinHandle<()> {
    tokio::spawn(task)
}

/// Handle to a task started with [`spawn`]. Awaiting it behaves like awaiting a
/// [`tokio::task::JoinHandle`].
pub struct JoinHandle<T> {
    handle: tokio::task::JoinHandle<()>,
    task: Arc<dyn TakeOutput<T>>,
}

impl<T> JoinHandle<T> {
    /// See [`tokio::task::JoinHandle::abort`].
    pub fn abort(&self) {
        self.handle.abort();
    }

    /// See [`tokio::task::JoinHandle::is_finished`].
    pub fn is_finished(&self) -> bool {
        self.handle.is_finished()
    }

    /// See [`tokio::task::JoinHandle::abort_handle`].
    pub fn abort_handle(&self) -> tokio::task::AbortHandle {
        self.handle.abort_handle()
    }
}

impl<T> std::fmt::Debug for JoinHandle<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.handle.fmt(f)
    }
}

impl<T> Future for JoinHandle<T> {
    type Output = Result<T, tokio::task::JoinError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.handle.poll_unpin(cx).map_ok(|()| {
            // SAFETY: `Ok` means tokio dropped the `ErasedTask` before it
            // reported completion (see `SpawnedTask`), so this is the only
            // remaining access to the stage.
            unsafe { self.task.take_output() }
                .expect("spawned task completed without storing its output")
        })
    }
}

/// A spawned future and, once it completes, its output.
///
/// The stage is shared between the task and its [`JoinHandle`] without locks.
/// Access is sequenced by the task lifecycle rather than synchronized: while the
/// task is alive, only tokio touches the stage, through the task's exclusive
/// `ErasedTask` (polled or dropped by one thread at a time).
///
/// The handle reads the stage only after its [`tokio::task::JoinHandle`] resolved
/// with `Ok`, and tokio drops the future before it reports that: the poll that
/// returns `Ready` drops the `ErasedTask`, the task then transitions to complete
/// with a release store, and the handle reads the output only after an acquire
/// load of that state. So both the poll that wrote the stage and the drop that
/// may touch it again happen before `take_output`.
struct SpawnedTask<F: Future> {
    stage: UnsafeCell<Stage<F, F::Output>>,
}

enum Stage<F, T> {
    Running(F),
    Finished(T),
    Consumed,
}

// SAFETY: the stage is never accessed concurrently (see `SpawnedTask`), so
// sharing it across threads only requires its contents to be `Send`.
unsafe impl<F: Future + Send> Send for SpawnedTask<F> where F::Output: Send {}
// SAFETY: shared references reach the stage only through the lifecycle-sequenced
// paths described on `SpawnedTask`, which never access it concurrently. Both the
// future and its output are `Send`.
unsafe impl<F: Future + Send> Sync for SpawnedTask<F> where F::Output: Send {}

trait PollErased: Send + Sync {
    /// # Safety
    ///
    /// Must only be called by the owning `ErasedTask`.
    unsafe fn poll_erased(&self, cx: &mut Context<'_>) -> Poll<()>;

    /// # Safety
    ///
    /// Must only be called by the owning `ErasedTask`.
    unsafe fn drop_future(&self);
}

trait TakeOutput<T>: Send + Sync {
    /// # Safety
    ///
    /// Must only be called after the task's `ErasedTask` has been dropped.
    unsafe fn take_output(&self) -> Option<T>;
}

impl<F: Future + Send> PollErased for SpawnedTask<F>
where
    F::Output: Send,
{
    unsafe fn poll_erased(&self, cx: &mut Context<'_>) -> Poll<()> {
        // SAFETY: the caller has exclusive access to the stage.
        let stage = unsafe { &mut *self.stage.get() };
        let Stage::Running(future) = stage else {
            panic!("spawned task polled after completion");
        };
        // SAFETY: the future lives inside an `Arc` allocation and is only ever
        // dropped in place, never moved, so it stays pinned.
        let output = std::task::ready!(unsafe { Pin::new_unchecked(future) }.poll(cx));
        *stage = Stage::Finished(output);
        Poll::Ready(())
    }

    unsafe fn drop_future(&self) {
        // SAFETY: the caller has exclusive access to the stage.
        let stage = unsafe { &mut *self.stage.get() };
        if matches!(stage, Stage::Running(_)) {
            // Drop an unfinished future now, as tokio would on abort or
            // shutdown, rather than when the last handle goes away.
            *stage = Stage::Consumed;
        }
    }
}

impl<F: Future + Send> TakeOutput<F::Output> for SpawnedTask<F>
where
    F::Output: Send,
{
    unsafe fn take_output(&self) -> Option<F::Output> {
        // SAFETY: the caller guarantees the task side is gone.
        match std::mem::replace(unsafe { &mut *self.stage.get() }, Stage::Consumed) {
            Stage::Finished(output) => Some(output),
            _ => None,
        }
    }
}

/// The single future type handed to `tokio::spawn`.
struct ErasedTask {
    task: Arc<dyn PollErased>,
    compute_concurrency: Option<NonZeroUsize>,
}

impl Future for ErasedTask {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        // SAFETY: `ErasedTask` is the task side's only access to the stage, and
        // tokio polls a task from one thread at a time.
        COMPUTE_CONCURRENCY.sync_scope(self.compute_concurrency, || unsafe {
            self.task.poll_erased(cx)
        })
    }
}

impl Drop for ErasedTask {
    fn drop(&mut self) {
        // SAFETY: as in `poll`; the handle does not read the stage until this
        // drop has happened.
        COMPUTE_CONCURRENCY.sync_scope(self.compute_concurrency, || unsafe {
            self.task.drop_future()
        });
    }
}

tokio::task_local! {
    static CPU_WORK_OWNER: Arc<dyn Send + Sync>;
}

/// Capture the current allocation owner before scheduling an async encode.
#[doc(hidden)]
pub fn cpu_work_owner() -> Option<Arc<dyn Send + Sync>> {
    CPU_WORK_OWNER.try_with(Arc::clone).ok()
}

/// Retain an allocation owner in CPU jobs dispatched while polling this future.
#[doc(hidden)]
pub async fn with_cpu_work_owner<F: Future>(owner: Arc<dyn Send + Sync>, future: F) -> F::Output {
    CPU_WORK_OWNER.scope(owner, future).await
}

tokio::task_local! {
    static CPU_CANCELLATION: CpuCancellation;
}

/// Tells a running [`spawn_cpu`] closure that its future was dropped, so nobody
/// will read its result.
///
/// Checking costs one relaxed atomic load.
///
/// ```
/// # use lance_core::Result;
/// use lance_core::utils::tokio::{CpuCancellation, spawn_cpu};
///
/// async fn sum(blocks: Vec<Vec<u64>>) -> Result<u64> {
///     spawn_cpu(move || {
///         let cancellation = CpuCancellation::current();
///         let mut total = 0;
///         for block in blocks {
///             cancellation.check()?;
///             total += block.iter().sum::<u64>();
///         }
///         Ok(total)
///     })
///     .await
/// }
/// ```
#[derive(Debug, Clone, Default)]
pub struct CpuCancellation(Option<Arc<AtomicBool>>);

impl CpuCancellation {
    /// The signal of the `spawn_cpu` closure running on this thread. Outside
    /// such a closure, a signal that is never cancelled.
    pub fn current() -> Self {
        CPU_CANCELLATION.try_with(Self::clone).unwrap_or_default()
    }

    /// Whether the future returned by `spawn_cpu` was dropped before the closure
    /// finished.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        // Relaxed: the flag only ends work early and publishes no other data.
        self.0
            .as_ref()
            .is_some_and(|is_cancelled| is_cancelled.load(Ordering::Relaxed))
    }

    /// Return an error if [`Self::is_cancelled`], to leave the closure with `?`.
    /// The error is discarded with the closure's result.
    #[inline]
    pub fn check(&self) -> crate::Result<()> {
        if self.is_cancelled() {
            return Err(Error::execution(
                "CPU task cancelled: its future was dropped",
            ));
        }
        Ok(())
    }
}

/// Immediately dispatch a CPU-intensive task.
///
/// A dedicated thread pool keeps Tokio's worker threads available for I/O
/// and control requests. Dropping the returned future cancels work that is
/// still queued. A closure that has started runs to completion, unless it checks
/// [`CpuCancellation`]. Long-running closures should, at natural boundaries such
/// as one block of input.
///
/// This can also be used to convert a big chunk of synchronous work into a future
/// so that it can be run in parallel with something like StreamExt::buffered()
///
/// # Only hand over substantial CPU work
///
/// Dispatching to the pool has real overhead (a `spawn_blocking` hop and a task
/// completion handoff). As a rule of thumb the closure should be expected to do at
/// least ~100µs of CPU work; below that the thread-pool overhead is likely to
/// outweigh any parallelism benefit, and the work is better left inline.
///
/// # The task must never wait on anything
///
/// The CPU pool is sized to [`get_global_num_compute_intensive_cpus`], which is
/// `max(1, num_cpus - LANCE_IO_CORE_RESERVATION)`. On a big host that is plenty of
/// workers (e.g. 62 on a 64-core box), but in resource-constrained environments it can
/// collapse to a **single blocking thread** — on a 1-vCPU VM, with `LANCE_CPU_THREADS=1`,
/// or when an explicit `LANCE_IO_CORE_RESERVATION` leaves one core, the pool has exactly
/// one worker. A closure passed to `spawn_cpu` occupies one of these threads for its entire
/// lifetime, including any time it spends *parked*. So the closure must only consume
/// CPU and return; it must
/// **never** block, wait, or park. Concretely, the closure must not, directly or
/// transitively:
///
/// * **No channels** — no blocking send/recv (`send_blocking`, blocking `recv`, etc.).
///   A full/empty channel parks the thread, and whatever would drain/fill the channel
///   may need the same pool to run.
/// * **No I/O** — no file, network, or object-store reads/writes, and no disk spills.
///   I/O parks the thread while making no progress on CPU work.
/// * **No locks** — no acquiring a contended lock (or any lock that is held across an
///   `.await` elsewhere). Waiting for the lock parks the thread.
/// * **No `block_on` / `.blocking_*`** — never drive or wait on another async task
///   from inside the closure.
///
/// If any of these hold, the parked thread can starve the exact work that would
/// unblock it, deadlocking the whole pool with no timeout and no error — a silent
/// hang at 0% CPU. (See <https://github.com/lancedb/lance/pull/7423>.) When work
/// needs to wait on a channel/lock/I/O, keep the waiting in an async task and only
/// hand the pure-CPU portion to `spawn_cpu`, e.g. build each batch with `spawn_cpu`
/// and dispatch it with `tx.send(batch).await` in the surrounding async code.
pub fn spawn_cpu<
    E: std::error::Error + Send + 'static,
    F: FnOnce() -> std::result::Result<R, E> + Send + 'static,
    R: Send + 'static,
>(
    func: F,
) -> impl Future<Output = std::result::Result<R, E>> {
    // The closure and its output share one allocation, and only the non-generic
    // `spawn_erased` touches tokio, so tokio's blocking-task machinery (task
    // cell, harness, vtable, drop glue) is instantiated once rather than once
    // per closure type in every calling crate.
    let task = Arc::new(CpuTask {
        func: UnsafeCell::new(Some(func)),
        _owner: cpu_work_owner(),
        output: UnsafeCell::new(None),
    });
    spawn_erased(task.clone()).map(move |res| match res {
        // SAFETY: the join handle resolved, so `run` has returned on the CPU
        // thread and tokio's task-completion handoff orders its write to
        // `output` before this read. Nothing else touches `output`.
        Ok(()) => unsafe { (*task.output.get()).take() }
            .expect("spawn_cpu task completed without storing its output"),
        // Awaited through the join handle, not a result channel: a panic in
        // `func` arrives as a `JoinError` still carrying its payload, so
        // resuming it re-raises the original panic in the caller.
        Err(join_error) => match join_error.try_into_panic() {
            Ok(panic) => std::panic::resume_unwind(panic),
            // The CPU runtime outlives every caller, so its tasks are not
            // cancelled out from under one.
            Err(join_error) => panic!("spawn_cpu task failed: {join_error}"),
        },
    })
}

/// A closure and the slot for its output, shared between the caller and the
/// CPU thread without locks. Access is sequenced by the task lifecycle rather
/// than synchronized per field: `func` is only touched by `run`, and `output`
/// is written by `run` and read by the caller only after the task completes.
struct CpuTask<F, T> {
    func: UnsafeCell<Option<F>>,
    output: UnsafeCell<Option<T>>,
    _owner: Option<Arc<dyn Send + Sync>>,
}

// SAFETY: the fields are never accessed concurrently (see `CpuTask`), so
// sharing across threads only requires the contents to be `Send`.
unsafe impl<F: Send, T: Send> Sync for CpuTask<F, T> {}

trait RunOnce: Send + Sync {
    /// # Safety
    ///
    /// Must be called at most once, and `output` must not be read until it
    /// returns.
    unsafe fn run(&self);
}

impl<F: FnOnce() -> T + Send, T: Send> RunOnce for CpuTask<F, T> {
    unsafe fn run(&self) {
        // SAFETY: upheld by the caller of `run`; see `RunOnce::run`.
        let func = unsafe { (*self.func.get()).take() }.expect("spawn_cpu task runs once");
        let output = func();
        // SAFETY: `run` has exclusive access to `output` until it returns, and
        // the caller reads the slot only after this task's join handle resolves.
        unsafe { *self.output.get() = Some(output) };
    }
}

struct CpuJoinHandle {
    handle: tokio::task::JoinHandle<()>,
    is_cancelled: Arc<AtomicBool>,
}

impl Drop for CpuJoinHandle {
    fn drop(&mut self) {
        // A finished closure may have returned state that still holds its signal.
        if !self.handle.is_finished() {
            // `abort` only stops a closure that has not started.
            self.is_cancelled.store(true, Ordering::Relaxed);
            self.handle.abort();
        }
    }
}

impl Future for CpuJoinHandle {
    type Output = std::result::Result<(), tokio::task::JoinError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.handle).poll(cx)
    }
}

fn spawn_erased(task: Arc<dyn RunOnce>) -> CpuJoinHandle {
    // Propagate the current span into the task
    let span = Span::current();
    let compute_concurrency = COMPUTE_CONCURRENCY.try_with(|limit| *limit).ok().flatten();
    let is_cancelled = Arc::new(AtomicBool::new(false));
    let cancellation = CpuCancellation(Some(is_cancelled.clone()));
    let handle = global_cpu_runtime().spawn_blocking(move || {
        let _span_guard = span.enter();
        COMPUTE_CONCURRENCY.sync_scope(compute_concurrency, || {
            // SAFETY: Tokio runs a blocking task at most once, and the caller in
            // `spawn_cpu` reads `output` only after this task's join handle resolves.
            CPU_CANCELLATION.sync_scope(cancellation, || unsafe { task.run() })
        });
    });
    CpuJoinHandle {
        handle,
        is_cancelled,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[rstest::rstest]
    #[case::explicit("explicit")]
    #[case::reservation("reservation")]
    #[case::environment("environment")]
    #[case::late_compute("late_compute")]
    #[case::late_reservation("late_reservation")]
    #[case::late_runtime("late_runtime")]
    #[case::drop_queued_cpu("drop_queued_cpu")]
    #[case::drop_started_cpu("drop_started_cpu")]
    #[case::race("race")]
    #[case::invalid_cpu("invalid_cpu")]
    #[case::invalid_reservation("invalid_reservation")]
    #[case::invalid_cpu_environment("invalid_cpu_environment")]
    #[case::invalid_reservation_environment("invalid_reservation_environment")]
    #[tokio::test]
    async fn compute_configuration(#[case] case: &str) {
        // Each child has fresh globals, without mutating the environment of
        // other tests or depending on which test first starts the CPU pool.
        const CHILD_ENV: &str = "LANCE_TEST_COMPUTE_CONFIG_CHILD";
        if std::env::var_os(CHILD_ENV).is_none() {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args([
                    "--exact",
                    std::thread::current().name().unwrap(),
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .env_remove("LANCE_CPU_THREADS")
                .env_remove("LANCE_IO_CORE_RESERVATION");
            match case {
                "explicit" => {
                    command
                        .env("LANCE_CPU_THREADS", "bad")
                        .env("LANCE_IO_CORE_RESERVATION", "bad");
                }
                "environment" => {
                    command
                        .env("LANCE_CPU_THREADS", " 3 ")
                        .env("LANCE_IO_CORE_RESERVATION", "0");
                }
                "drop_queued_cpu" | "drop_started_cpu" => {
                    command.env("LANCE_CPU_THREADS", "1");
                }
                "invalid_cpu_environment" => {
                    command.env("LANCE_CPU_THREADS", "0");
                }
                "invalid_reservation_environment" => {
                    command.env("LANCE_IO_CORE_RESERVATION", "bad");
                }
                _ => {}
            }
            let output = command.output().unwrap();
            assert!(
                output.status.success(),
                "child test failed: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
            return;
        }

        let explicit = ComputeConfig {
            cpu_threads: Some(2),
            io_core_reservation: Some(0),
        };
        match case {
            "explicit" => {
                configure(explicit).unwrap();
                assert_eq!(get_global_num_compute_intensive_cpus(), 2);
                assert_eq!(*IO_CORE_RESERVATION, 0);
                with_compute_concurrency(NonZeroUsize::new(1).unwrap(), async {
                    assert_eq!(get_num_compute_intensive_cpus(), 1);
                    assert_eq!(get_global_num_compute_intensive_cpus(), 2);
                    assert_eq!(
                        spawn_cpu(|| Ok::<_, Error>(get_num_compute_intensive_cpus()))
                            .await
                            .unwrap(),
                        1
                    );
                })
                .await;
            }
            "reservation" => {
                configure(ComputeConfig {
                    io_core_reservation: Some(0),
                    ..Default::default()
                })
                .unwrap();
                assert_eq!(get_global_num_compute_intensive_cpus(), num_cpus::get());
                assert_eq!(*IO_CORE_RESERVATION, 0);
            }
            "environment" => {
                configure(ComputeConfig::default()).unwrap();
                assert_eq!(get_global_num_compute_intensive_cpus(), 3);
                assert_eq!(*IO_CORE_RESERVATION, 0);
            }
            "late_compute" => {
                get_num_compute_intensive_cpus();
            }
            "late_reservation" => {
                let _reservation = *IO_CORE_RESERVATION;
            }
            "late_runtime" => {
                spawn_cpu(|| Ok::<_, Error>(())).await.unwrap();
            }
            "drop_queued_cpu" => assert_dropped_queued_cpu_work_is_skipped().await,
            "drop_started_cpu" => assert_dropped_started_cpu_work_completes().await,
            "race" => {
                let barrier = Arc::new(std::sync::Barrier::new(2));
                let reader_barrier = barrier.clone();
                let reader = std::thread::spawn(move || {
                    reader_barrier.wait();
                    (
                        get_global_num_compute_intensive_cpus(),
                        *IO_CORE_RESERVATION,
                    )
                });
                barrier.wait();
                let configured = configure(explicit).is_ok();
                let observed = reader.join().unwrap();
                if configured {
                    assert_eq!(observed, (2, 0));
                } else {
                    let cpus = num_cpus::get();
                    let reservation = default_io_core_reservation(cpus);
                    assert_eq!(observed, (cpus - reservation, reservation));
                }
            }
            _ => {
                let (config, expected) = match case {
                    "invalid_cpu" => (
                        ComputeConfig {
                            cpu_threads: Some(0),
                            ..explicit
                        },
                        "cpu_threads",
                    ),
                    "invalid_reservation" => (
                        ComputeConfig {
                            cpu_threads: None,
                            io_core_reservation: Some(usize::MAX),
                        },
                        "io_core_reservation",
                    ),
                    "invalid_cpu_environment" => (ComputeConfig::default(), "LANCE_CPU_THREADS"),
                    "invalid_reservation_environment" => {
                        (ComputeConfig::default(), "LANCE_IO_CORE_RESERVATION")
                    }
                    _ => unreachable!(),
                };
                let error = configure(config).unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }));
                assert!(error.to_string().contains(expected), "{error}");
                // An error must not consume the one configuration opportunity.
                configure(explicit).unwrap();
                assert_eq!(get_global_num_compute_intensive_cpus(), 2);
            }
        }
        let error = configure(explicit).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("already fixed"), "{error}");
    }

    async fn assert_dropped_queued_cpu_work_is_skipped() {
        assert_eq!(get_global_num_compute_intensive_cpus(), 1);
        let timeout = Duration::from_secs(5);
        let (occupying, occupied) = tokio::sync::oneshot::channel();
        let (release, released) = std::sync::mpsc::channel();
        // Occupy the only worker with a test blocker outside spawn_cpu.
        let blocker = global_cpu_runtime().spawn_blocking(move || {
            occupying.send(()).unwrap();
            released.recv_timeout(timeout).unwrap();
        });
        tokio::time::timeout(timeout, occupied)
            .await
            .unwrap()
            .unwrap();

        let started = Arc::new(atomic::AtomicBool::new(false));
        let queued_started = started.clone();
        let queued = spawn_cpu(move || {
            queued_started.store(true, Ordering::Relaxed);
            Ok::<_, Error>(())
        });
        drop(queued);
        release.send(()).unwrap();
        blocker.await.unwrap();

        tokio::time::timeout(timeout, spawn_cpu(|| Ok::<_, Error>(())))
            .await
            .unwrap()
            .unwrap();
        assert!(!started.load(Ordering::Relaxed), "the queued closure ran");
    }

    async fn assert_dropped_started_cpu_work_completes() {
        assert_eq!(get_global_num_compute_intensive_cpus(), 1);
        let timeout = Duration::from_secs(5);
        let owner = Arc::new(vec![1_u8; 1024]);
        let weak_owner = Arc::downgrade(&owner);
        let (starting, started) = tokio::sync::oneshot::channel();
        let (release, released) = std::sync::mpsc::channel();
        let (completing, completed) = tokio::sync::oneshot::channel();
        let running = spawn_cpu(move || {
            starting.send(()).unwrap();
            // Hold the worker at a test-only checkpoint until the caller drops the future.
            released.recv_timeout(timeout).unwrap();
            let checksum = owner.iter().map(|&byte| u64::from(byte)).sum::<u64>();
            completing.send(checksum).unwrap();
            Ok::<_, Error>(())
        });
        tokio::time::timeout(timeout, started)
            .await
            .unwrap()
            .unwrap();
        drop(running);
        assert!(
            weak_owner.upgrade().is_some(),
            "the running job lost its owner"
        );
        release.send(()).unwrap();
        assert_eq!(
            tokio::time::timeout(timeout, completed)
                .await
                .unwrap()
                .unwrap(),
            1024
        );
        tokio::time::timeout(timeout, spawn_cpu(|| Ok::<_, Error>(())))
            .await
            .unwrap()
            .unwrap();
        assert!(weak_owner.upgrade().is_none());
    }

    #[tokio::test]
    async fn dropping_the_future_cancels_only_its_own_running_closure() {
        // Outside `spawn_cpu` nothing is ever cancelled.
        CpuCancellation::current().check().unwrap();

        let (starting, started) = tokio::sync::oneshot::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let (observing, observed) = tokio::sync::oneshot::channel();
        let running = spawn_cpu(move || {
            let cancellation = CpuCancellation::current();
            let before = cancellation.is_cancelled();
            starting.send(()).unwrap();
            // Hold the worker until the caller drops the future.
            released.recv().unwrap();
            observing.send((before, cancellation.check())).unwrap();
            Ok::<_, Error>(())
        });
        started.await.unwrap();
        drop(running);
        release.send(()).unwrap();
        let (before, after) = observed.await.unwrap();
        assert!(!before);
        let error = after.unwrap_err();
        assert!(matches!(error, Error::Execution { .. }), "{error}");
        assert!(error.to_string().contains("future was dropped"), "{error}");

        // The worker thread that ran the cancelled closure starts clean.
        spawn_cpu(|| CpuCancellation::current().check())
            .await
            .unwrap();

        // State built in one closure stays usable after that closure returned.
        let returned = spawn_cpu(|| Ok::<_, Error>(CpuCancellation::current()))
            .await
            .unwrap();
        returned.check().unwrap();
    }

    #[tokio::test]
    async fn compute_concurrency_scopes_are_isolated_and_restored() {
        let global = get_global_num_compute_intensive_cpus();
        let check = |limit| async move {
            with_compute_concurrency(NonZeroUsize::new(limit).unwrap(), async move {
                tokio::task::yield_now().await;
                assert_eq!(limit_compute_concurrency(usize::MAX), limit);
                assert_eq!(get_num_compute_intensive_cpus(), global.min(limit));
                assert_eq!(get_global_num_compute_intensive_cpus(), global);
                with_compute_concurrency(NonZeroUsize::new(limit + 1).unwrap(), async {
                    assert_eq!(limit_compute_concurrency(usize::MAX), limit);
                })
                .await;
            })
            .await;
        };
        tokio::join!(check(1), check(3));
        assert_eq!(get_num_compute_intensive_cpus(), global);
        assert_eq!(limit_compute_concurrency(usize::MAX), usize::MAX);
    }

    #[tokio::test]
    async fn compute_concurrency_is_inherited_by_async_and_cpu_tasks() {
        let (task, cpu, captured) =
            with_compute_concurrency(NonZeroUsize::new(1).unwrap(), async {
                let task = spawn(async {
                    tokio::task::yield_now().await;
                    limit_compute_concurrency(usize::MAX)
                });
                let cpu =
                    spawn_cpu(|| Ok::<_, std::io::Error>(limit_compute_concurrency(usize::MAX)));
                let captured = capture_compute_concurrency(async {
                    tokio::task::yield_now().await;
                    limit_compute_concurrency(usize::MAX)
                });
                (task, cpu, captured)
            })
            .await;
        // The originating scope has ended before these futures are polled here.
        assert_eq!(task.await.unwrap(), 1);
        assert_eq!(cpu.await.unwrap(), 1);
        assert_eq!(tokio::spawn(captured).await.unwrap(), 1);
        assert_eq!(limit_compute_concurrency(usize::MAX), usize::MAX);
    }

    #[tokio::test]
    async fn compute_concurrency_preconstructed_scope_cannot_raise_outer_limit() {
        let inner = with_compute_concurrency(NonZeroUsize::new(3).unwrap(), async {
            assert_eq!(limit_compute_concurrency(usize::MAX), 1);
        });
        with_compute_concurrency(NonZeroUsize::new(1).unwrap(), inner).await;
    }

    #[tokio::test]
    async fn compute_concurrency_scope_is_restored_after_panic() {
        let limited = with_compute_concurrency(NonZeroUsize::new(1).unwrap(), async {
            assert_eq!(limit_compute_concurrency(usize::MAX), 1);
            panic!("scoped operation failed");
        });
        assert!(
            std::panic::AssertUnwindSafe(limited)
                .catch_unwind()
                .await
                .is_err()
        );
        assert_eq!(limit_compute_concurrency(usize::MAX), usize::MAX);
    }

    #[tokio::test]
    async fn compute_concurrency_scope_is_restored_after_cancellation() {
        let mut limited = Box::pin(with_compute_concurrency(
            NonZeroUsize::new(1).unwrap(),
            async {
                assert_eq!(get_num_compute_intensive_cpus(), 1);
                std::future::pending::<()>().await;
            },
        ));
        assert!(futures::poll!(limited.as_mut()).is_pending());
        assert_eq!(limit_compute_concurrency(usize::MAX), usize::MAX);
        drop(limited);
        assert_eq!(
            get_num_compute_intensive_cpus(),
            get_global_num_compute_intensive_cpus()
        );
    }

    /// The successful path must hand back the closure's own output.
    ///
    /// The output travels through an erased, type-independent task, so this
    /// pins the typed contract: the caller receives the exact value the
    /// closure returned, moved out of the task rather than re-created.
    #[tokio::test]
    async fn spawn_cpu_returns_the_closure_output() {
        let result = spawn_cpu(|| -> std::result::Result<(u32, String), std::io::Error> {
            Ok((7, String::from("done")))
        })
        .await;

        assert_eq!(
            result.expect("the closure succeeded"),
            (7, "done".to_string())
        );
    }

    /// A panic in the closure must reach the caller intact.
    ///
    /// Reporting the closure's outcome over a channel loses it: the sender
    /// drops unsent and the caller can only see an opaque receive error, so
    /// every panic in every `spawn_cpu` closure looks the same.
    #[tokio::test]
    async fn spawn_cpu_reraises_the_closure_panic() {
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let joined = tokio::spawn(async {
            spawn_cpu(|| -> std::result::Result<(), std::io::Error> {
                panic!("the original message")
            })
            .await
        })
        .await;
        std::panic::set_hook(hook);

        let payload = joined
            .expect_err("the closure's panic propagates to the caller")
            .into_panic();
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .expect("the original payload survives");
        assert_eq!(message, "the original message");
    }

    #[tokio::test]
    async fn spawn_returns_the_future_output() {
        let output = spawn(async { String::from("done") }).await.unwrap();
        assert_eq!(output, "done");
    }

    /// The stage has to survive across polls: a future that is pending first
    /// and ready later still hands back its output.
    #[tokio::test]
    async fn spawn_returns_the_output_after_a_pending_poll() {
        let output = spawn(async {
            tokio::task::yield_now().await;
            String::from("done")
        })
        .await
        .unwrap();
        assert_eq!(output, "done");
    }

    #[tokio::test]
    async fn spawn_reports_a_panic_with_its_payload() {
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let result = spawn(async { panic!("the original message") }).await;
        std::panic::set_hook(hook);

        let payload = result.expect_err("the panic is reported").into_panic();
        assert_eq!(
            payload.downcast_ref::<&str>().copied(),
            Some("the original message")
        );
    }

    /// Aborting must drop the in-flight future right away, as `tokio::spawn`
    /// does, even though the handle keeps the shared allocation alive.
    #[tokio::test]
    async fn spawn_abort_drops_the_future_before_the_handle() {
        struct SetOnDrop(Arc<atomic::AtomicBool>);
        impl Drop for SetOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let dropped = Arc::new(atomic::AtomicBool::new(false));
        let guard = SetOnDrop(dropped.clone());
        let mut handle = spawn(async move {
            let _guard = guard;
            futures::future::pending::<()>().await;
        });
        handle.abort();
        let err = (&mut handle)
            .await
            .expect_err("an aborted task is cancelled");
        assert!(err.is_cancelled());
        assert!(dropped.load(Ordering::SeqCst));
        drop(handle);
    }

    #[rstest::rstest]
    #[case::one_cpu(1, 0)]
    #[case::two_cpus(2, 0)]
    #[case::three_cpus(3, 0)]
    #[case::four_cpus(4, 1)]
    #[case::seven_cpus(7, 1)]
    #[case::eight_cpus(8, 2)]
    #[case::many_cpus(64, 2)]
    fn default_io_core_reservation_leaves_small_machines_their_cores(
        #[case] cpus: usize,
        #[case] expected: usize,
    ) {
        assert_eq!(default_io_core_reservation(cpus), expected);
    }
}
