// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The switch that turns memory observation on, and the sampler that tracks
//! peak memory over windows of time.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, Once, PoisonError, Weak};
use std::time::{Duration, Instant};

use super::proc::{ProcessMemory, read_process_memory};
use crate::utils::parse::str_to_bool;
use crate::{Error, Result};

/// Environment variable that turns memory observation on, until the process
/// calls [`set_observation`].
///
/// It takes a boolean such as `1`/`0`, `true`/`false`, `on`/`off` or
/// `yes`/`no`, in any case; unset or empty means off. Any other value makes
/// the observed operations fail with an invalid-input error, keeps a MemWAL
/// shard writer with a memtable from opening, and reports no memory metric.
/// The variable is read once per process, when Lance first needs it.
pub const OBSERVE_ENV_VAR: &str = "LANCE_MEMORY_OBSERVE";

/// How often the process-wide sampler reads memory while a window is open.
const SAMPLE_INTERVAL: Duration = Duration::from_millis(100);

/// Process and cgroup memory attached to an index progress event, in bytes.
///
/// Unavailable readings are `None`. Only a completed stage has `peak_bytes`,
/// a lower bound on its process-wide peak RSS. Heap and component accounting
/// are not included.
///
/// ```
/// # use lance_core::memory::MemorySnapshot;
/// let memory = MemorySnapshot::default();
/// assert_eq!(memory.peak_bytes, None);
/// ```
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MemorySnapshot {
    /// Current resident set size of the process.
    pub rss_bytes: Option<u64>,
    /// Memory charged to the cgroup that sets the tightest limit.
    pub cgroup_bytes: Option<u64>,
    /// The cgroup's memory limit, when finite and available.
    pub cgroup_limit_bytes: Option<u64>,
    /// Peak RSS of the completed stage, absent on start and progress events.
    pub peak_bytes: Option<u64>,
}

static OBSERVE_FLAG: LazyLock<std::result::Result<bool, String>> =
    LazyLock::new(|| match std::env::var(OBSERVE_ENV_VAR) {
        Ok(value) => parse_observe_flag(Some(&value)),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(value)) => Err(invalid_flag_message(&value)),
    });

const UNSET: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

/// What [`set_observation`] last set, or `UNSET` before its first call. It
/// never returns to `UNSET`, so once a call has made the switch valid, it stays
/// valid.
static SWITCH: AtomicU8 = AtomicU8::new(UNSET);

/// Switches memory observation on or off for this process, in place of
/// [`OBSERVE_ENV_VAR`].
///
/// Until the first call, the variable decides; from then on, for the rest of
/// the process, the latest call does, whatever the variable holds, so an
/// invalid value no longer fails anything. An operation, such as an index
/// build, checks the switch once, before its first stage: switched off later,
/// it still reports in full, and one that checked while observation was off
/// reports nothing. In the same way, the component gauge counts the I/O
/// schedulers, DataFusion pools and MemWAL writers created while observation
/// is on, never one created before. While observation is off,
/// [`refresh_metrics`](super::refresh_metrics) leaves the gauges at their last
/// values.
///
/// The setting belongs to this process: a child created with `fork` starts
/// with it, and any other child process follows its own environment.
///
/// ```
/// # fn observe_some_builds() {
/// lance_core::memory::set_observation(true);
/// // ... the operations to observe ...
/// lance_core::memory::set_observation(false);
/// # }
/// ```
pub fn set_observation(enabled: bool) {
    // Nothing else is published through the switch, so relaxed ordering suffices.
    SWITCH.store(if enabled { ON } else { OFF }, Ordering::Relaxed);
}

fn parse_observe_flag(value: Option<&str>) -> std::result::Result<bool, String> {
    let Some(value) = value else {
        return Ok(false);
    };
    if value.trim().is_empty() {
        return Ok(false);
    }
    str_to_bool(value.trim()).ok_or_else(|| invalid_flag_message(value))
}

fn invalid_flag_message(value: &(impl fmt::Debug + ?Sized)) -> String {
    format!("{OBSERVE_ENV_VAR}={value:?} is invalid, expected a boolean such as 1/0 or true/false")
}

/// Whether observation is on: as [`set_observation`] last set it or, before its
/// first call, as [`OBSERVE_ENV_VAR`] sets it, read once per process.
pub(super) fn observe_flag() -> Result<bool> {
    match SWITCH.load(Ordering::Relaxed) {
        UNSET => OBSERVE_FLAG.clone().map_err(Error::invalid_input),
        switch => Ok(switch == ON),
    }
}

/// Whether observation is on, as [`observe_flag`] decides, without the error:
/// cheap enough for paths that create many objects. An invalid
/// [`OBSERVE_ENV_VAR`] counts as off.
#[cfg(feature = "metrics")]
pub(super) fn observing() -> bool {
    match SWITCH.load(Ordering::Relaxed) {
        UNSET => matches!(*OBSERVE_FLAG, Ok(true)),
        switch => switch == ON,
    }
}

/// Logs once that the switch is on where the process cannot be read.
pub(super) fn warn_unsupported() {
    static UNSUPPORTED: Once = Once::new();
    UNSUPPORTED.call_once(|| {
        if cfg!(feature = "metrics") {
            tracing::warn!(
                "Memory observation is switched on, but the process gauges, the operation peaks and \
                 the memory events need Linux and stay off; lance_memory_component_bytes is \
                 still reported"
            );
        } else {
            tracing::warn!(
                "Memory observation is switched on, but Lance is built without the `metrics` \
                 feature, so no memory metric is reported"
            );
        }
    });
}

type ReadMemory = Box<dyn Fn() -> Option<ProcessMemory> + Send + Sync>;
type ReadCgroup = Box<dyn Fn() -> (Option<u64>, Option<u64>) + Send + Sync>;
type Clock = Box<dyn Fn() -> Instant + Send + Sync>;

#[derive(Debug)]
struct CachedMemory {
    snapshot: MemorySnapshot,
    read_at: Instant,
}

/// The largest RSS read while a window was open.
#[derive(Debug)]
struct WindowState {
    max_rss_bytes: AtomicU64,
}

#[derive(Debug, Default)]
struct SamplerState {
    windows: Vec<Weak<WindowState>>,
    stopped: bool,
}

/// What the sampler thread shares with the observer that started it.
struct Shared {
    read: ReadMemory,
    read_cgroup: ReadCgroup,
    now: Clock,
    current: Mutex<Option<CachedMemory>>,
    state: Mutex<SamplerState>,
    wake: Condvar,
    ticks: AtomicU64,
    parked: AtomicBool,
}

impl fmt::Debug for Shared {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Shared")
            .field("state", &self.state)
            .field("ticks", &self.ticks)
            .field("parked", &self.parked)
            .finish_non_exhaustive()
    }
}

impl Shared {
    fn lock_state(&self) -> MutexGuard<'_, SamplerState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Reads memory once and raises the maximum of every window open at the
    /// time. Every reading counts this way, including the ones taken when a
    /// window opens or closes, so a window is never below one nested in it.
    fn sample(&self) -> Option<ProcessMemory> {
        // The windows are collected before the read, so that a reading never
        // counts for a window opened after it, and the read happens outside
        // the lock, so that opening a window never waits behind it.
        let open: Vec<Arc<WindowState>> = {
            let mut state = self.lock_state();
            state.windows.retain(|window| window.strong_count() > 0);
            state.windows.iter().filter_map(Weak::upgrade).collect()
        };
        let memory = (self.read)();
        if let Some(memory) = memory {
            for window in &open {
                window
                    .max_rss_bytes
                    .fetch_max(memory.rss_bytes, Ordering::Relaxed);
            }
        }
        memory
    }

    /// Serializing the read with the cache lookup also coalesces concurrent
    /// requests. Cache failed readings too, rather than retrying each event or
    /// passing off an earlier successful reading as current.
    fn snapshot(&self, force: bool) -> (Option<ProcessMemory>, MemorySnapshot) {
        let mut current = self.current.lock().unwrap_or_else(PoisonError::into_inner);
        if !force
            && let Some(cached) = current.as_ref()
            && (self.now)().duration_since(cached.read_at) < SAMPLE_INTERVAL
        {
            return (None, cached.snapshot);
        }
        let memory = self.sample();
        let (cgroup_bytes, cgroup_limit_bytes) = (self.read_cgroup)();
        let snapshot = MemorySnapshot {
            rss_bytes: memory.map(|memory| memory.rss_bytes),
            cgroup_bytes,
            cgroup_limit_bytes,
            peak_bytes: None,
        };
        *current = Some(CachedMemory {
            snapshot,
            read_at: (self.now)(),
        });
        (memory, snapshot)
    }

    fn tick(&self) {
        self.sample();
        self.ticks.fetch_add(1, Ordering::Relaxed);
    }

    fn run(&self, interval: Duration) {
        let mut state = self.lock_state();
        loop {
            if state.stopped {
                return;
            }
            state.windows.retain(|window| window.strong_count() > 0);
            if state.windows.is_empty() {
                self.parked.store(true, Ordering::Release);
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
                self.parked.store(false, Ordering::Release);
                continue;
            }
            drop(state);
            self.tick();
            state = self.lock_state();
            if !state.stopped {
                state = self
                    .wake
                    .wait_timeout(state, interval)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
        }
    }
}

/// Tracks the peak resident set size (RSS) of the process over windows of
/// time, such as an operation and its stages.
///
/// One background thread samples memory while at least one window is open and
/// sleeps otherwise. It reads `/proc`, so windows report a peak on Linux only.
/// Public for the `lance` crate, which observes its operations with it.
#[doc(hidden)]
#[derive(Debug)]
pub struct MemoryObserver {
    shared: Arc<Shared>,
    /// `None` leaves sampling to the caller, which only tests do.
    interval: Option<Duration>,
    /// Whether the sampler thread runs; a failed start is retried with the
    /// next window.
    sampler_running: Mutex<bool>,
}

impl MemoryObserver {
    /// The process-wide observer, or `None` while observation is off (see
    /// [`set_observation`]).
    ///
    /// Observation also needs Linux; elsewhere this logs a warning once and
    /// returns `None`.
    ///
    /// # Errors
    ///
    /// Returns an invalid-input error when [`OBSERVE_ENV_VAR`] holds something
    /// other than a boolean and [`set_observation`] has not been called.
    ///
    /// ```
    /// # use lance_core::memory::MemoryObserver;
    /// if let Some(observer) = MemoryObserver::global().unwrap() {
    ///     let window = observer.open_window();
    ///     // ... the work to observe ...
    ///     let _peak_bytes = window.close();
    /// }
    /// ```
    pub fn global() -> Result<Option<Arc<Self>>> {
        if !observe_flag()? {
            return Ok(None);
        }
        if !cfg!(target_os = "linux") {
            warn_unsupported();
            return Ok(None);
        }
        Ok(Some(observer_for(&PROCESS_OBSERVER, std::process::id())))
    }

    /// An observer of this process that samples memory every `interval` while
    /// a window is open.
    ///
    /// # Panics
    ///
    /// Panics if `interval` is zero.
    ///
    /// ```
    /// # use std::time::Duration;
    /// # use lance_core::memory::MemoryObserver;
    /// let observer = MemoryObserver::new(Duration::from_millis(10));
    /// let window = observer.open_window();
    /// // ... the work to observe ...
    /// let peak_bytes = window.close();
    /// # #[cfg(target_os = "linux")]
    /// # assert!(peak_bytes.is_some());
    /// ```
    pub fn new(interval: Duration) -> Self {
        assert!(
            !interval.is_zero(),
            "the memory sampling interval must be positive"
        );
        Self::with_reader(Box::new(read_process_memory), Some(interval))
    }

    fn with_reader(read: ReadMemory, interval: Option<Duration>) -> Self {
        Self::with_sources(
            read,
            Box::new(super::events::cgroup_memory),
            Box::new(Instant::now),
            interval,
        )
    }

    fn with_sources(
        read: ReadMemory,
        read_cgroup: ReadCgroup,
        now: Clock,
        interval: Option<Duration>,
    ) -> Self {
        Self {
            shared: Arc::new(Shared {
                read,
                read_cgroup,
                now,
                current: Mutex::new(None),
                state: Mutex::new(SamplerState::default()),
                wake: Condvar::new(),
                ticks: AtomicU64::new(0),
                parked: AtomicBool::new(false),
            }),
            interval,
            sampler_running: Mutex::new(false),
        }
    }

    /// Opens a window of time whose peak [`StageWindow::close`] reports.
    pub fn open_window(&self) -> StageWindow {
        let start = self.shared.sample();
        self.window_from(start)
    }

    /// Opens a window and returns fresh current readings from its opening
    /// sample. This refreshes the shared cache used by [`Self::current_memory`].
    pub fn open_window_with_memory(&self) -> (StageWindow, MemorySnapshot) {
        let (start, memory) = self.shared.snapshot(true);
        (self.window_from(start), memory)
    }

    /// Current readings, shared across all callers for up to 100 ms. A refresh
    /// also contributes its RSS to every open window, but emits no event.
    pub fn current_memory(&self) -> MemorySnapshot {
        self.shared.snapshot(false).1
    }

    /// Fresh current readings, also replacing the shared cache. This samples
    /// every open window but does not attach a stage peak or emit an event.
    pub fn refresh_memory(&self) -> MemorySnapshot {
        self.shared.snapshot(true).1
    }

    fn window_from(&self, start: Option<ProcessMemory>) -> StageWindow {
        let window = Arc::new(WindowState {
            max_rss_bytes: AtomicU64::new(start.map_or(0, |memory| memory.rss_bytes)),
        });
        self.shared
            .lock_state()
            .windows
            .push(Arc::downgrade(&window));
        self.shared.wake.notify_one();
        self.start_sampler();
        StageWindow {
            window,
            shared: Arc::clone(&self.shared),
            start_peak_rss_bytes: start.map(|memory| memory.peak_rss_bytes),
        }
    }

    fn start_sampler(&self) {
        let Some(interval) = self.interval else {
            return;
        };
        let mut running = self
            .sampler_running
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if *running {
            return;
        }
        let shared = Arc::clone(&self.shared);
        match std::thread::Builder::new()
            .name("lance-memory-sampler".to_string())
            .spawn(move || shared.run(interval))
        {
            Ok(_) => *running = true,
            Err(err) => {
                static SPAWN_FAILED: Once = Once::new();
                SPAWN_FAILED.call_once(|| {
                    tracing::warn!(
                        "Could not start the memory sampler thread, retrying with the next \
                         stage; until then stage peaks come from stage boundaries only: {err}"
                    );
                });
            }
        }
    }
}

impl Drop for MemoryObserver {
    fn drop(&mut self) {
        self.shared.lock_state().stopped = true;
        self.shared.wake.notify_all();
    }
}

/// A window of time opened by [`MemoryObserver::open_window`].
#[doc(hidden)]
#[derive(Debug)]
pub struct StageWindow {
    window: Arc<WindowState>,
    shared: Arc<Shared>,
    start_peak_rss_bytes: Option<u64>,
}

impl StageWindow {
    /// The largest RSS of the process while the window was open, in bytes, or
    /// `None` where the platform reports no memory.
    ///
    /// The value is a lower bound: a spike between two readings is missed
    /// unless it raised the peak RSS the kernel keeps for the process
    /// (`VmHWM`). It covers the whole process, so work running beside the
    /// window counts too.
    pub fn close(self) -> Option<u64> {
        // This reading also counts for the windows that stay open.
        let end = self.shared.sample();
        self.peak(end)
    }

    /// Fresh current readings and the stage peak, obtained from one closing
    /// process-memory read that also counts for every other open window. The
    /// shared cache keeps only current readings, never this window's peak.
    pub fn close_with_memory(self) -> MemorySnapshot {
        let (end, mut memory) = self.shared.snapshot(true);
        memory.peak_bytes = self.peak(end);
        memory
    }

    fn peak(&self, end: Option<ProcessMemory>) -> Option<u64> {
        let mut peak = self.window.max_rss_bytes.load(Ordering::Relaxed);
        // A peak that rose while the window was open happened inside it.
        if let Some(end) = end
            && self
                .start_peak_rss_bytes
                .is_some_and(|start| end.peak_rss_bytes > start)
        {
            peak = peak.max(end.peak_rss_bytes);
        }
        (peak > 0).then_some(peak)
    }
}

/// The process-wide observer and the process it was created in.
struct ProcessObserver {
    pid: u32,
    observer: Arc<MemoryObserver>,
}

static PROCESS_OBSERVER: AtomicPtr<ProcessObserver> = AtomicPtr::new(std::ptr::null_mut());

/// The observer of process `pid`, created on first use.
///
/// A child forked after the observer started inherits it without its sampler
/// thread, and possibly with the sampler's lock held at the moment of the
/// fork. The child therefore installs an observer of its own and never
/// touches the inherited one, which is leaked; the slot is a raw pointer
/// rather than a lock for the same reason.
fn observer_for(slot: &AtomicPtr<ProcessObserver>, pid: u32) -> Arc<MemoryObserver> {
    loop {
        let current = slot.load(Ordering::Acquire);
        // SAFETY: non-null values of the slot come from `Box::into_raw` below
        // and are never freed, so a loaded pointer stays valid.
        if let Some(installed) = unsafe { current.as_ref() }
            && installed.pid == pid
        {
            return Arc::clone(&installed.observer);
        }
        let fresh = Box::into_raw(Box::new(ProcessObserver {
            pid,
            observer: Arc::new(MemoryObserver::new(SAMPLE_INTERVAL)),
        }));
        match slot.compare_exchange(current, fresh, Ordering::AcqRel, Ordering::Acquire) {
            // SAFETY: `fresh` came from `Box::into_raw` above and the slot now
            // owns it for the rest of the process.
            Ok(_) => return Arc::clone(&unsafe { &*fresh }.observer),
            // SAFETY: another thread installed its observer first, so `fresh`
            // was never shared and can be freed here.
            Err(_) => drop(unsafe { Box::from_raw(fresh) }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;
    use std::sync::Barrier;

    /// Memory readings a test sets by hand in place of `/proc`.
    #[derive(Debug, Default)]
    struct ScriptedMemory {
        rss_bytes: AtomicU64,
        peak_rss_bytes: AtomicU64,
    }

    impl ScriptedMemory {
        fn set_rss(&self, rss_bytes: u64) {
            self.rss_bytes.store(rss_bytes, Ordering::Relaxed);
            self.peak_rss_bytes.fetch_max(rss_bytes, Ordering::Relaxed);
        }

        /// A spike between two samples: only the all-time peak remembers it.
        fn spike(&self, rss_bytes: u64) {
            self.peak_rss_bytes.fetch_max(rss_bytes, Ordering::Relaxed);
        }
    }

    fn scripted_observer(
        memory: &Arc<ScriptedMemory>,
        interval: Option<Duration>,
    ) -> MemoryObserver {
        let memory = Arc::clone(memory);
        MemoryObserver::with_reader(
            Box::new(move || {
                Some(ProcessMemory {
                    rss_bytes: memory.rss_bytes.load(Ordering::Relaxed),
                    peak_rss_bytes: memory.peak_rss_bytes.load(Ordering::Relaxed),
                })
            }),
            interval,
        )
    }

    /// Scripted memory whose all-time peak was set before any window opens,
    /// so that only the readings see what happens inside a window.
    fn memory_after_an_earlier_peak() -> Arc<ScriptedMemory> {
        let memory = Arc::new(ScriptedMemory::default());
        memory.set_rss(1000);
        memory.set_rss(100);
        memory
    }

    fn wait_until(what: &str, condition: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !condition() {
            assert!(Instant::now() < deadline, "timed out waiting until {what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[derive(Debug)]
    struct SnapshotSource {
        memory: Mutex<Option<ProcessMemory>>,
        cgroup: Mutex<(Option<u64>, Option<u64>)>,
        elapsed_ms: AtomicU64,
        process_reads: AtomicU64,
        cgroup_reads: AtomicU64,
    }

    fn snapshot_observer() -> (MemoryObserver, Arc<SnapshotSource>) {
        let source = Arc::new(SnapshotSource {
            memory: Mutex::new(Some(ProcessMemory {
                rss_bytes: 100,
                peak_rss_bytes: 1000,
            })),
            cgroup: Mutex::new((Some(200), Some(500))),
            elapsed_ms: AtomicU64::new(0),
            process_reads: AtomicU64::new(0),
            cgroup_reads: AtomicU64::new(0),
        });
        let process = source.clone();
        let cgroup = source.clone();
        let clock = source.clone();
        let start = Instant::now();
        let observer = MemoryObserver::with_sources(
            Box::new(move || {
                process.process_reads.fetch_add(1, Ordering::Relaxed);
                *process.memory.lock().unwrap()
            }),
            Box::new(move || {
                cgroup.cgroup_reads.fetch_add(1, Ordering::Relaxed);
                *cgroup.cgroup.lock().unwrap()
            }),
            Box::new(move || {
                start + Duration::from_millis(clock.elapsed_ms.load(Ordering::Relaxed))
            }),
            None,
        );
        (observer, source)
    }

    #[rstest]
    #[case::immediate(0, 1, Some(100), (Some(200), Some(500)))]
    #[case::before_expiry(99, 1, Some(100), (Some(200), Some(500)))]
    #[case::at_expiry(100, 2, Some(300), (Some(400), Some(600)))]
    #[case::after_expiry(101, 2, Some(300), (Some(400), Some(600)))]
    fn test_current_memory_cache(
        #[case] elapsed_ms: u64,
        #[case] reads: u64,
        #[case] rss_bytes: Option<u64>,
        #[case] cgroup: (Option<u64>, Option<u64>),
    ) {
        let (observer, source) = snapshot_observer();
        assert_eq!(
            observer.current_memory(),
            MemorySnapshot {
                rss_bytes: Some(100),
                cgroup_bytes: Some(200),
                cgroup_limit_bytes: Some(500),
                peak_bytes: None,
            }
        );
        source.memory.lock().unwrap().as_mut().unwrap().rss_bytes = 300;
        *source.cgroup.lock().unwrap() = (Some(400), Some(600));
        source.elapsed_ms.store(elapsed_ms, Ordering::Relaxed);
        assert_eq!(
            observer.current_memory(),
            MemorySnapshot {
                rss_bytes,
                cgroup_bytes: cgroup.0,
                cgroup_limit_bytes: cgroup.1,
                peak_bytes: None,
            }
        );
        assert_eq!(source.process_reads.load(Ordering::Relaxed), reads);
        assert_eq!(source.cgroup_reads.load(Ordering::Relaxed), reads);
    }

    #[test]
    fn test_concurrent_progress_requests_share_one_reading() {
        let (observer, source) = snapshot_observer();
        let barrier = Barrier::new(8);
        for round in 0..2 {
            source.elapsed_ms.store(round * 100, Ordering::Relaxed);
            source.memory.lock().unwrap().as_mut().unwrap().rss_bytes = 100 + round;
            std::thread::scope(|scope| {
                let threads: Vec<_> = (0..8)
                    .map(|_| {
                        scope.spawn(|| {
                            barrier.wait();
                            observer.current_memory()
                        })
                    })
                    .collect();
                for thread in threads {
                    assert_eq!(thread.join().unwrap().rss_bytes, Some(100 + round));
                }
            });
            assert_eq!(source.process_reads.load(Ordering::Relaxed), round + 1);
            assert_eq!(source.cgroup_reads.load(Ordering::Relaxed), round + 1);
        }
    }

    #[rstest]
    #[case::rss_unavailable(None, (Some(200), Some(500)))]
    #[case::cgroup_unavailable(Some(100), (None, None))]
    #[case::limit_unavailable(Some(100), (Some(200), None))]
    #[case::usage_unavailable(Some(100), (None, Some(500)))]
    #[case::all_unavailable(None, (None, None))]
    fn test_snapshot_sources_fail_independently(
        #[case] rss_bytes: Option<u64>,
        #[case] cgroup: (Option<u64>, Option<u64>),
    ) {
        let (observer, source) = snapshot_observer();
        *source.memory.lock().unwrap() = rss_bytes.map(|rss_bytes| ProcessMemory {
            rss_bytes,
            peak_rss_bytes: 1000,
        });
        *source.cgroup.lock().unwrap() = cgroup;
        assert_eq!(
            observer.current_memory(),
            MemorySnapshot {
                rss_bytes,
                cgroup_bytes: cgroup.0,
                cgroup_limit_bytes: cgroup.1,
                peak_bytes: None,
            }
        );
    }

    #[test]
    fn test_failed_readings_are_cached_without_stale_values() {
        let (observer, source) = snapshot_observer();
        assert_eq!(observer.current_memory().rss_bytes, Some(100));
        *source.memory.lock().unwrap() = None;
        *source.cgroup.lock().unwrap() = (None, None);
        source.elapsed_ms.store(100, Ordering::Relaxed);
        assert_eq!(observer.current_memory(), MemorySnapshot::default());
        *source.memory.lock().unwrap() = Some(ProcessMemory {
            rss_bytes: 300,
            peak_rss_bytes: 1000,
        });
        *source.cgroup.lock().unwrap() = (Some(400), Some(500));
        source.elapsed_ms.store(199, Ordering::Relaxed);
        assert_eq!(observer.current_memory(), MemorySnapshot::default());
        assert_eq!(source.process_reads.load(Ordering::Relaxed), 2);
        assert_eq!(source.cgroup_reads.load(Ordering::Relaxed), 2);
        source.elapsed_ms.store(200, Ordering::Relaxed);
        assert_eq!(observer.current_memory().rss_bytes, Some(300));
        assert_eq!(source.process_reads.load(Ordering::Relaxed), 3);
    }

    #[rstest]
    #[case::sampled_peak(1000, 400)]
    #[case::kernel_peak(1500, 1500)]
    fn test_snapshot_boundaries_force_one_read_and_preserve_nested_peaks(
        #[case] peak_rss_bytes: u64,
        #[case] peak_bytes: u64,
    ) {
        let (observer, source) = snapshot_observer();
        let (outer, start) = observer.open_window_with_memory();
        assert_eq!(start.rss_bytes, Some(100));
        assert_eq!(start.peak_bytes, None);
        source.memory.lock().unwrap().as_mut().unwrap().rss_bytes = 300;
        *source.cgroup.lock().unwrap() = (Some(350), None);
        let (inner, start) = observer.open_window_with_memory();
        assert_eq!(start.rss_bytes, Some(300));
        assert_eq!(start.cgroup_bytes, Some(350));
        assert_eq!(start.cgroup_limit_bytes, None);
        assert_eq!(source.process_reads.load(Ordering::Relaxed), 2);
        *source.memory.lock().unwrap() = Some(ProcessMemory {
            rss_bytes: 400,
            peak_rss_bytes,
        });
        *source.cgroup.lock().unwrap() = (None, Some(600));
        let complete = inner.close_with_memory();
        assert_eq!(complete.rss_bytes, Some(400));
        assert_eq!(complete.cgroup_bytes, None);
        assert_eq!(complete.cgroup_limit_bytes, Some(600));
        assert_eq!(complete.peak_bytes, Some(peak_bytes));
        assert_eq!(source.process_reads.load(Ordering::Relaxed), 3);
        assert_eq!(source.cgroup_reads.load(Ordering::Relaxed), 3);
        assert_eq!(
            observer.current_memory(),
            MemorySnapshot {
                peak_bytes: None,
                ..complete
            }
        );
        source.memory.lock().unwrap().as_mut().unwrap().rss_bytes = 100;
        let complete = outer.close_with_memory();
        assert_eq!(complete.rss_bytes, Some(100));
        assert_eq!(complete.peak_bytes, Some(peak_bytes));
        assert_eq!(source.process_reads.load(Ordering::Relaxed), 4);
        assert_eq!(source.cgroup_reads.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn test_failed_boundary_reads_replace_successful_cached_values() {
        let (observer, source) = snapshot_observer();
        assert_eq!(observer.current_memory().rss_bytes, Some(100));
        *source.memory.lock().unwrap() = None;
        *source.cgroup.lock().unwrap() = (None, None);
        let (window, memory) = observer.open_window_with_memory();
        assert_eq!(memory, MemorySnapshot::default());
        assert_eq!(observer.current_memory(), memory);
        *source.memory.lock().unwrap() = Some(ProcessMemory {
            rss_bytes: 300,
            peak_rss_bytes: 1000,
        });
        // No opening VmHWM is available, so the earlier kernel peak cannot
        // be attributed to the window. Its closing RSS still counts.
        assert_eq!(window.close_with_memory().peak_bytes, Some(300));
        let (window, _) = observer.open_window_with_memory();
        *source.memory.lock().unwrap() = None;
        let memory = window.close_with_memory();
        assert_eq!(
            memory,
            MemorySnapshot {
                peak_bytes: Some(300),
                ..MemorySnapshot::default()
            }
        );
        assert_eq!(observer.current_memory(), MemorySnapshot::default());
    }

    #[test]
    fn test_progress_refresh_counts_for_every_open_window() {
        let (observer, source) = snapshot_observer();
        let outer = observer.open_window();
        let inner = observer.open_window();
        source.memory.lock().unwrap().as_mut().unwrap().rss_bytes = 300;
        assert_eq!(observer.current_memory().rss_bytes, Some(300));
        source.memory.lock().unwrap().as_mut().unwrap().rss_bytes = 100;
        assert_eq!(inner.close(), Some(300));
        assert_eq!(outer.close(), Some(300));
    }

    #[test]
    fn test_legacy_windows_do_not_read_cgroups_or_fill_the_snapshot_cache() {
        let (observer, source) = snapshot_observer();
        let window = observer.open_window();
        observer.shared.tick();
        assert_eq!(window.close(), Some(100));
        assert_eq!(source.process_reads.load(Ordering::Relaxed), 3);
        assert_eq!(source.cgroup_reads.load(Ordering::Relaxed), 0);
        assert!(observer.shared.current.lock().unwrap().is_none());
    }

    #[rstest]
    #[case::unset(None, Ok(false))]
    #[case::empty(Some(""), Ok(false))]
    #[case::one(Some("1"), Ok(true))]
    #[case::word(Some("true"), Ok(true))]
    #[case::upper_case(Some("ON"), Ok(true))]
    #[case::padded(Some(" yes "), Ok(true))]
    #[case::zero(Some("0"), Ok(false))]
    #[case::off(Some("off"), Ok(false))]
    #[case::not_a_boolean(
        Some("maybe"),
        Err(r#"LANCE_MEMORY_OBSERVE="maybe" is invalid, expected a boolean such as 1/0 or true/false"#)
    )]
    fn test_parse_observe_flag(
        #[case] value: Option<&str>,
        #[case] expected: std::result::Result<bool, &str>,
    ) {
        assert_eq!(
            parse_observe_flag(value),
            expected.map_err(ToString::to_string)
        );
    }

    #[test]
    fn test_observation_is_off_unless_switched_on() {
        assert!(
            std::env::var_os(OBSERVE_ENV_VAR).is_none(),
            "this test needs {OBSERVE_ENV_VAR} unset"
        );
        assert!(MemoryObserver::global().unwrap().is_none());
    }

    /// Set in the child process that `test_set_observation_takes_over` runs, to
    /// what the variable alone decides there: `invalid` or `on`.
    const SWITCH_CHILD: &str = "LANCE_MEMORY_SWITCH_TEST_CHILD";

    #[rstest]
    #[case::invalid("maybe", "invalid", true)]
    #[case::on("1", "on", true)]
    // A wrong premise must fail the child, which shows that its body runs.
    #[case::wrong_premise("1", "invalid", false)]
    fn test_set_observation_takes_over(
        #[case] variable: &str,
        #[case] premise: &str,
        #[case] child_passes: bool,
    ) {
        // Other tests in this process need observation off, so the switch is
        // flipped in a child process.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "memory::observer::tests::test_set_observation_takes_over_child",
            ])
            .env(SWITCH_CHILD, premise)
            .env(OBSERVE_ENV_VAR, variable)
            .output()
            .unwrap();
        let summary = if child_passes {
            "test result: ok. 1 passed;"
        } else {
            "test result: FAILED. 0 passed; 1 failed;"
        };
        assert!(
            String::from_utf8_lossy(&output.stdout).contains(summary),
            "expected {summary:?} from the child process: {output:?}"
        );
    }

    #[test]
    fn test_set_observation_takes_over_child() {
        let Some(premise) = std::env::var_os(SWITCH_CHILD) else {
            return;
        };
        // Until the first call the variable decides.
        match premise.to_str() {
            Some("invalid") => assert!(observe_flag().is_err()),
            Some("on") => assert!(observe_flag().unwrap()),
            other => panic!("unknown premise {other:?}"),
        }
        #[cfg(feature = "metrics")]
        assert_eq!(observing(), premise == "on");
        for enabled in [true, false, true] {
            set_observation(enabled);
            assert_eq!(observe_flag().unwrap(), enabled);
            #[cfg(feature = "metrics")]
            assert_eq!(observing(), enabled);
            assert_eq!(
                MemoryObserver::global().unwrap().is_some(),
                enabled && cfg!(target_os = "linux")
            );
        }
    }

    #[test]
    fn test_peak_is_the_largest_sample() {
        let memory = memory_after_an_earlier_peak();
        let observer = scripted_observer(&memory, None);
        let window = observer.open_window();
        memory.set_rss(300);
        observer.shared.tick();
        memory.set_rss(200);
        observer.shared.tick();
        memory.set_rss(150);
        assert_eq!(window.close(), Some(300));
    }

    #[test]
    fn test_peak_starts_from_the_rss_at_open() {
        let memory = Arc::new(ScriptedMemory::default());
        memory.set_rss(500);
        let observer = scripted_observer(&memory, None);
        let window = observer.open_window();
        memory.set_rss(100);
        observer.shared.tick();
        assert_eq!(window.close(), Some(500));
    }

    #[test]
    fn test_peak_catches_a_spike_between_samples() {
        let memory = Arc::new(ScriptedMemory::default());
        memory.set_rss(100);
        let observer = scripted_observer(&memory, None);
        let window = observer.open_window();
        memory.spike(900);
        memory.set_rss(120);
        assert_eq!(window.close(), Some(900));
    }

    #[test]
    fn test_peak_ignores_a_spike_before_the_window() {
        let memory = Arc::new(ScriptedMemory::default());
        memory.set_rss(100);
        memory.spike(900);
        let observer = scripted_observer(&memory, None);
        let window = observer.open_window();
        memory.set_rss(200);
        assert_eq!(window.close(), Some(200));
    }

    #[test]
    fn test_windows_track_their_own_peaks() {
        let memory = Arc::new(ScriptedMemory::default());
        memory.set_rss(100);
        let observer = scripted_observer(&memory, None);
        let first = observer.open_window();
        memory.set_rss(400);
        observer.shared.tick();
        memory.set_rss(100);
        let second = observer.open_window();
        observer.shared.tick();
        assert_eq!(second.close(), Some(100));
        assert_eq!(first.close(), Some(400));
    }

    #[test]
    fn test_every_reading_counts_for_every_open_window() {
        let memory = memory_after_an_earlier_peak();
        let observer = scripted_observer(&memory, None);
        let build = observer.open_window();
        memory.set_rss(300);
        let first = observer.open_window();
        memory.set_rss(100);
        assert_eq!(first.close(), Some(300));
        memory.set_rss(500);
        let second = observer.open_window();
        memory.set_rss(700);
        assert_eq!(second.close(), Some(700));
        memory.set_rss(100);
        // No sample was taken, yet the build saw what its stages saw.
        assert_eq!(build.close(), Some(700));
    }

    #[test]
    fn test_dropped_windows_are_pruned() {
        let memory = Arc::new(ScriptedMemory::default());
        memory.set_rss(100);
        let observer = scripted_observer(&memory, None);
        drop(observer.open_window());
        let open = observer.open_window();
        assert_eq!(observer.shared.lock_state().windows.len(), 1);
        drop(open);
        observer.shared.tick();
        assert!(observer.shared.lock_state().windows.is_empty());
    }

    #[test]
    fn test_no_readings_means_no_peak() {
        let observer = MemoryObserver::with_reader(Box::new(|| None), None);
        let window = observer.open_window();
        observer.shared.tick();
        assert_eq!(window.close(), None);
    }

    #[test]
    fn test_sampler_runs_only_while_a_window_is_open() {
        let memory = Arc::new(ScriptedMemory::default());
        memory.set_rss(100);
        let observer = scripted_observer(&memory, Some(Duration::from_millis(1)));
        // The second round checks that a window wakes the parked sampler.
        for _ in 0..2 {
            let window = observer.open_window();
            let ticks = observer.shared.ticks.load(Ordering::Relaxed);
            wait_until("the sampler ticks twice", || {
                observer.shared.ticks.load(Ordering::Relaxed) >= ticks + 2
            });
            assert_eq!(window.close(), Some(100));
            wait_until("the sampler parks", || {
                observer.shared.parked.load(Ordering::Acquire)
            });
        }
    }

    #[test]
    #[should_panic(expected = "must be positive")]
    fn test_a_zero_interval_is_rejected() {
        MemoryObserver::new(Duration::ZERO);
    }

    #[test]
    fn test_forked_child_replaces_the_inherited_observer() {
        let slot = AtomicPtr::new(std::ptr::null_mut());
        let parent = observer_for(&slot, 1);
        assert_eq!(parent.interval, Some(SAMPLE_INTERVAL));
        assert!(Arc::ptr_eq(&parent, &observer_for(&slot, 1)));
        let child = observer_for(&slot, 2);
        assert!(!Arc::ptr_eq(&parent, &child));
        assert!(Arc::ptr_eq(&child, &observer_for(&slot, 2)));
    }
}
