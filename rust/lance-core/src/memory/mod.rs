// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Opt-in observation of the process's memory.
//!
//! Observation is off unless [`set_observation`] turns it on or, before its
//! first call, [`OBSERVE_ENV_VAR`] (`LANCE_MEMORY_OBSERVE`) is
//! set to a true value such as `1`. While it is on, Lance reads the process's
//! resident set size (RSS) during the operations it observes, such as index
//! builds, compaction, `optimize_indices`, MemWAL flushes and writes, and
//! reports every stage and the whole operation in two ways:
//!
//! - as trace events on the [`TRACE_MEMORY`] target, one when the stage or
//!   operation starts and one with its peak when it completes, each carrying
//!   the id of the operation and the current memory of the process and of its
//!   cgroup;
//! - through the `metrics` crate facade when Lance is built with the `metrics`
//!   feature, as the peak of every stage and of the whole operation next to
//!   gauges for the process and its cgroup.
//!
//! Index progress consumers can also request [`MemorySnapshot`] values at stage
//! boundaries and during progress, independently of the `metrics` feature or a
//! recorder. Intermediate readings share a cache for up to 100 ms.
//!
//! Process and cgroup readings come from `/proc` and cgroupfs, so they are
//! available on Linux only. The Python and Java bridges additionally pass
//! [`read_glibc_heap`] to [`refresh_metrics_with_heap`] to report allocator
//! statistics on GNU/Linux.
//!
//! On every platform, the same switch and feature also report how many bytes
//! the I/O schedulers, the DataFusion memory pools that Lance builds from its
//! execution options and the MemWAL writers of the process hold, from their
//! own accounting.
//!
//! An application that installs its own recorder registers the metrics once
//! and refreshes the gauges from its collection loop; the Python and Java
//! OpenTelemetry bridges do both automatically:
//!
//! ```
//! lance_core::memory::describe_metrics();
//! // ... on every collection:
//! lance_core::memory::refresh_metrics();
//! ```
//!
//! [`TRACE_MEMORY`]: crate::utils::tracing::TRACE_MEMORY

#[cfg(any(test, target_os = "linux"))]
mod cgroup;
mod components;
mod events;
mod heap;
mod ivf;
mod observer;
mod proc;
mod report;
mod scope;
mod telemetry;

pub use components::{Component, register_component};
pub use heap::{HeapMemory, HeapProvider, read_glibc_heap};
#[doc(hidden)]
pub use ivf::IvfPartitionCopies;
pub use observer::{MemoryObserver, MemorySnapshot, OBSERVE_ENV_VAR, StageWindow, set_observation};
pub use report::OperationReport;
pub use scope::{ObservedOperation, OperationScope, Stage, StageReporter};
pub use telemetry::{
    METRIC_CGROUP, METRIC_CGROUP_LIMIT, METRIC_COMPONENT, METRIC_HEAP_FREE, METRIC_HEAP_IN_USE,
    METRIC_IVF_PARTITION_BACKING, METRIC_OPERATION_PEAK, METRIC_RSS, METRIC_RSS_PEAK,
    METRIC_STAGE_PEAK, PEAK_BOUNDS, describe_metrics, histogram_bounds, refresh_metrics,
    refresh_metrics_with_heap,
};

/// The tightest finite cgroup memory limit of this process and its ancestors
/// in bytes. Returns `None` when unlimited, unavailable, or outside Linux.
///
/// Each call reads cgroupfs, so callers sizing process defaults should reuse
/// the result across operations.
pub fn cgroup_memory_limit_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        cgroup::read_cgroup_memory()?.limit_bytes
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Process cgroup memory limits strictly below this threshold are treated as
/// constrained by internal decode and vector-index memory bounds.
const CONSTRAINED_CGROUP_MEMORY_THRESHOLD_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Returns `memory_limit` when it represents a constrained cgroup memory limit
/// (strictly below 2 GiB), or `None` when uncapped or at/above the threshold.
///
/// A reported `Some(0)` limit is treated as constrained (`0 < 2 GiB`); callers
/// apply their own byte ratios and minimum/maximum bounds.
#[doc(hidden)]
pub const fn constrained_cgroup_limit_bytes(memory_limit: Option<u64>) -> Option<u64> {
    match memory_limit {
        Some(limit) if limit < CONSTRAINED_CGROUP_MEMORY_THRESHOLD_BYTES => Some(limit),
        _ => None,
    }
}

/// Best-effort writeback and OS page-cache eviction for a local file on Linux.
///
/// Inside tight Linux cgroup v2 containers (`memory.max` with swap disabled),
/// sequential multi-hundred-MiB spill or fragment writes can accumulate dirty page
/// cache faster than kernel writeback and trigger a memcg OOM-kill even while
/// anonymous RSS is small. Flushing and advising `POSIX_FADV_DONTNEED` bounds
/// dirty pages and evicts clean pages immediately.
#[doc(hidden)]
pub fn release_file_page_cache(path: &std::path::Path) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        if let Ok(handle) = std::fs::File::open(path) {
            let _ = handle.sync_data();
            // SAFETY: `handle` is a valid open file descriptor for the duration of the call;
            // `offset = 0, len = 0` advises the kernel over the entire file and does not affect
            // memory safety or Rust invariants.
            let _ =
                unsafe { libc::posix_fadvise(handle.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = path;
}

/// Best-effort OS page-cache eviction for an already-synced clean prefix `[0, len)` of a local
/// file on Linux without calling `fdatasync`.
///
/// Used at spill read boundaries to drop already-consumed clean pages while leaving upcoming
/// kernel readahead pages intact. Passing `len == 0` (or a value exceeding `libc::off_t::MAX`)
/// advises over the entire file.
#[doc(hidden)]
pub fn evict_clean_file_page_cache(path: &std::path::Path, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        if let Ok(handle) = std::fs::File::open(path) {
            let advisory_len = libc::off_t::try_from(len).unwrap_or(0);
            // SAFETY: `handle` is a valid open file descriptor for the duration of the call;
            // `POSIX_FADV_DONTNEED` is purely advisory and does not affect memory safety.
            let _ = unsafe {
                libc::posix_fadvise(
                    handle.as_raw_fd(),
                    0,
                    advisory_len,
                    libc::POSIX_FADV_DONTNEED,
                )
            };
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (path, len);
    }
}

/// Best-effort return of unused glibc arena pages to the OS on GNU/Linux.
#[doc(hidden)]
pub fn trim_glibc_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // SAFETY: `malloc_trim(0)` is thread-safe in glibc and releases unused free pages
        // back to the OS without invalidating any live allocation.
        let _ = unsafe { libc::malloc_trim(0) };
    }
}

/// Below this, advising huge pages is skipped: allocations this small don't
/// reach even one 2 MiB huge page, so there's nothing to save, and advising
/// them risks nudging unrelated heap metadata that shares their first page.
const HUGE_PAGE_ADVISE_THRESHOLD_BYTES: usize = 2 * 1024 * 1024;

/// Environment variable that enables [`advise_huge_pages`]'s `MADV_HUGEPAGE`
/// hint for large decode buffers. Takes a boolean such as `1`/`0` or
/// `true`/`false`, in any case; unset, empty, or unparseable means off.
///
/// Off by default: when the kernel doesn't already have a huge page on
/// hand, `MADV_HUGEPAGE` can make it attempt synchronous compaction to
/// produce one, which on a fragmented or memory-pressured host costs far
/// more than the first-touch faults it saves. Enable this only after
/// confirming that cost is acceptable on the target host -- for example,
/// huge pages are pre-reserved there, or `defrag` is not set to
/// `always`/`madvise` in `/sys/kernel/mm/transparent_hugepage/defrag`.
pub const HUGE_PAGE_ADVISE_ENV_VAR: &str = "LANCE_DECODE_HUGE_PAGES";

/// Read once per process: later changes to [`HUGE_PAGE_ADVISE_ENV_VAR`] have
/// no effect. This matches [`OBSERVE_ENV_VAR`](super::OBSERVE_ENV_VAR)'s
/// pattern of a process-lifetime environment read, here for a setting that
/// is cheap to check on every call this crate makes on a hot decode path.
static HUGE_PAGE_ADVISE_ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    std::env::var(HUGE_PAGE_ADVISE_ENV_VAR)
        .ok()
        .and_then(|value| crate::utils::parse::str_to_bool(value.trim()))
        .unwrap_or(false)
});

/// Best-effort request that the kernel back a large, freshly reserved
/// buffer's future page faults with transparent huge pages, on Linux, when
/// opted in via [`HUGE_PAGE_ADVISE_ENV_VAR`].
///
/// A fresh allocation's first-touch page faults are a real cost: each 4 KiB
/// page is its own fault, and decoding a large column into a buffer reserved
/// just for that batch can spend as much CPU faulting pages as it spends
/// decompressing. Advising `MADV_HUGEPAGE` over the allocation lets the
/// kernel back those faults with 2 MiB pages instead, cutting the fault
/// count by roughly three orders of magnitude when a huge page is already
/// available. When one isn't, the kernel can instead spend far longer
/// synchronously compacting memory to produce one -- which is why this is
/// opt-in rather than automatic.
///
/// Outside Linux, below [`HUGE_PAGE_ADVISE_THRESHOLD_BYTES`], or without the
/// environment variable set, this does nothing at all.
///
/// Call this right after reserving capacity and before writing into it: the
/// advice governs future page faults, not pages the caller already touched.
#[doc(hidden)]
pub fn advise_huge_pages(buf: &Vec<u8>) {
    #[cfg(target_os = "linux")]
    {
        if !*HUGE_PAGE_ADVISE_ENABLED {
            return;
        }
        let len = buf.capacity();
        if len < HUGE_PAGE_ADVISE_THRESHOLD_BYTES {
            return;
        }
        // `madvise` rejects any address that isn't aligned to the system
        // page size, but a `Vec`'s allocator only guarantees word alignment.
        // Round the advised range's start up and its end down to a page
        // boundary so it never reaches past the buffer into an adjacent
        // allocation; an unaligned call would otherwise just fail with
        // EINVAL and advise nothing.
        let page_size = page_size_bytes();
        let start = buf.as_ptr() as usize;
        let end = start + len;
        let aligned_start = start.next_multiple_of(page_size);
        let aligned_end = end - (end % page_size);
        if aligned_end <= aligned_start
            || aligned_end - aligned_start < HUGE_PAGE_ADVISE_THRESHOLD_BYTES
        {
            return;
        }
        // SAFETY: `[aligned_start, aligned_end)` lies within `buf`'s
        // allocation, which is live for the duration of this call.
        // `madvise` is purely advisory: the kernel either marks the range
        // for transparent huge pages or leaves it unchanged on failure, and
        // never unmaps or frees memory as a result.
        let _ = unsafe {
            libc::madvise(
                aligned_start as *mut libc::c_void,
                aligned_end - aligned_start,
                libc::MADV_HUGEPAGE,
            )
        };
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = buf;
    }
}

/// The system page size in bytes, read once via `sysconf` and cached: this
/// is called on every large decode buffer, so it avoids a syscall per call.
#[cfg(target_os = "linux")]
fn page_size_bytes() -> usize {
    static PAGE_SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        // SAFETY: `sysconf` takes no pointers; `_SC_PAGESIZE` is always
        // queryable and returns a small positive value on Linux.
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(size).unwrap_or(4096)
    })
}

/// Taken by every test that emits memory events. Tracing caches a callsite's
/// interest when it is first hit, and while only one scoped subscriber exists
/// it asks just the thread that hits it: a test emitting without a subscriber
/// could then turn the callsite off for the subscriber of a test running in
/// parallel.
#[cfg(test)]
static EMITTING: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{
        CONSTRAINED_CGROUP_MEMORY_THRESHOLD_BYTES, HUGE_PAGE_ADVISE_ENV_VAR,
        HUGE_PAGE_ADVISE_THRESHOLD_BYTES, advise_huge_pages, constrained_cgroup_limit_bytes,
    };

    #[rstest]
    #[case::uncapped(None, None)]
    #[case::zero(Some(0), Some(0))]
    #[case::below_threshold(
        Some(CONSTRAINED_CGROUP_MEMORY_THRESHOLD_BYTES - 1),
        Some(CONSTRAINED_CGROUP_MEMORY_THRESHOLD_BYTES - 1)
    )]
    #[case::exact_threshold(Some(CONSTRAINED_CGROUP_MEMORY_THRESHOLD_BYTES), None)]
    #[case::above_threshold(Some(CONSTRAINED_CGROUP_MEMORY_THRESHOLD_BYTES + 1), None)]
    fn test_constrained_cgroup_limit_bytes(
        #[case] memory_limit: Option<u64>,
        #[case] expected: Option<u64>,
    ) {
        assert_eq!(constrained_cgroup_limit_bytes(memory_limit), expected);
    }

    /// Below the threshold, advising is skipped outright; this just confirms
    /// that path doesn't panic or otherwise misbehave on a small buffer.
    #[test]
    fn test_advise_huge_pages_is_a_noop_below_threshold() {
        let buf: Vec<u8> = Vec::with_capacity(4096);
        advise_huge_pages(&buf);
    }

    /// Advising is purely a hint to the kernel about future page faults; it
    /// must never change what a caller reads back from the buffer.
    #[test]
    fn test_advise_huge_pages_preserves_buffer_contents() {
        let mut buf: Vec<u8> = Vec::with_capacity(HUGE_PAGE_ADVISE_THRESHOLD_BYTES * 2);
        advise_huge_pages(&buf);
        buf.extend(std::iter::repeat_n(
            0xABu8,
            HUGE_PAGE_ADVISE_THRESHOLD_BYTES * 2,
        ));
        assert!(buf.iter().all(|&byte| byte == 0xAB));
    }

    /// Advising an empty, zero-capacity buffer must not dereference a
    /// dangling pointer.
    #[test]
    fn test_advise_huge_pages_handles_empty_buffer() {
        let buf: Vec<u8> = Vec::new();
        advise_huge_pages(&buf);
    }

    #[cfg(target_os = "linux")]
    fn anon_huge_pages_kb() -> Option<u64> {
        let rollup = std::fs::read_to_string("/proc/self/smaps_rollup").ok()?;
        rollup.lines().find_map(|line| {
            line.strip_prefix("AnonHugePages:")?
                .trim()
                .trim_end_matches(" kB")
                .trim()
                .parse()
                .ok()
        })
    }

    #[cfg(target_os = "linux")]
    fn transparent_huge_pages_available() -> bool {
        std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
            .map(|contents| contents.contains("[madvise]") || contents.contains("[always]"))
            .unwrap_or(false)
    }

    /// Allocates a large buffer, advises it, and touches every page so a
    /// huge page would actually have to be faulted in, not just offered.
    #[cfg(target_os = "linux")]
    fn touch_advised_buffer() -> Option<u64> {
        let size = HUGE_PAGE_ADVISE_THRESHOLD_BYTES * 8;
        let mut buf: Vec<u8> = Vec::with_capacity(size);
        advise_huge_pages(&buf);
        buf.resize(size, 0xAB);
        let mut touched = 0u64;
        for chunk in buf.chunks(4096) {
            touched += chunk[0] as u64;
        }
        std::hint::black_box(touched);
        anon_huge_pages_kb()
    }

    /// Without [`HUGE_PAGE_ADVISE_ENV_VAR`] set, advising must stay off even
    /// for a buffer well above the threshold: this is the opt-in requirement
    /// itself, not just the alignment it depends on.
    #[cfg(target_os = "linux")]
    #[test]
    fn test_advise_huge_pages_is_disabled_by_default() {
        assert!(
            std::env::var_os(HUGE_PAGE_ADVISE_ENV_VAR).is_none(),
            "this test needs {HUGE_PAGE_ADVISE_ENV_VAR} unset"
        );
        if let Some(anon_huge_kb) = touch_advised_buffer() {
            assert_eq!(
                anon_huge_kb, 0,
                "advising must stay off without {HUGE_PAGE_ADVISE_ENV_VAR}"
            );
        }
    }

    /// A `Vec`'s allocator only guarantees word alignment, not page
    /// alignment, so an unaligned `madvise` call fails with `EINVAL` and
    /// silently advises nothing. This is a regression test for exactly that:
    /// it reads back from `/proc` whether the kernel actually backed the
    /// buffer with a transparent huge page, which only happens if the call
    /// was aligned correctly and actually took effect.
    ///
    /// The flag is read once per process, so exercising the enabled path
    /// needs a child process set up with it, the same pattern this crate's
    /// `OBSERVE_ENV_VAR` tests use in `memory::observer::tests`.
    #[cfg(target_os = "linux")]
    #[test]
    fn test_advise_huge_pages_actually_backs_buffer_with_huge_pages() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "memory::tests::test_advise_huge_pages_actually_backs_buffer_with_huge_pages_child",
            ])
            .env(HUGE_PAGE_ADVISE_ENV_VAR, "1")
            .output()
            .unwrap();
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("test result: ok. 1 passed;"),
            "the child test did not run or did not pass: {output:?}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_advise_huge_pages_actually_backs_buffer_with_huge_pages_child() {
        if std::env::var_os(HUGE_PAGE_ADVISE_ENV_VAR).is_none() {
            return;
        }
        if !transparent_huge_pages_available() {
            return;
        }
        let Some(anon_huge_kb) = touch_advised_buffer() else {
            return;
        };
        assert!(
            anon_huge_kb * 1024 >= HUGE_PAGE_ADVISE_THRESHOLD_BYTES as u64,
            "expected at least one huge page backing the advised buffer, got {anon_huge_kb} kB"
        );
    }
}
