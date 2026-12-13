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

    use super::{CONSTRAINED_CGROUP_MEMORY_THRESHOLD_BYTES, constrained_cgroup_limit_bytes};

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
}
