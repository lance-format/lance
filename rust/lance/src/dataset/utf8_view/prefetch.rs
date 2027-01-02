// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Best-effort read-ahead for immutable, whole-file mappings.
//! Runs on the same blocking worker as the subsequent frame reads.

#[cfg(target_os = "macos")]
use std::os::{
    fd::AsRawFd,
    unix::fs::{MetadataExt, OpenOptionsExt},
};
use std::{fs::File, io, ops::Range, path::PathBuf, sync::LazyLock};

static PAGE_SIZE: LazyLock<Option<usize>> = LazyLock::new(|| {
    // SAFETY: sysconf takes a constant and does not dereference any pointers.
    usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .ok()
        .filter(|n| n.is_power_of_two())
});

/// One budget per take, shared by every fragment and every batch of headers.
/// Callers may not consume the payload until all views have been assembled.
pub(super) struct Budget {
    bytes: usize,
    ranges: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            // Cap speculative data and the syscall cost of very sparse takes.
            bytes: 256 * 1024 * 1024,
            ranges: 4096,
        }
    }
}

impl Budget {
    pub(super) fn available(&self) -> bool {
        self.ranges > 0 && PAGE_SIZE.is_some_and(|p| self.bytes >= p)
    }
}

/// Keep the mapping alive separately. Opening a descriptor per cold batch
/// avoids retaining one per fragment for the entire snapshot.
pub(super) struct Source {
    path: PathBuf,
    #[cfg(target_os = "macos")]
    identity: Option<(u64, u64)>,
}

impl Source {
    pub(super) fn new(path: PathBuf, file: &File) -> Self {
        #[cfg(target_os = "linux")]
        let _ = file;
        Self {
            path,
            #[cfg(target_os = "macos")]
            identity: file.metadata().ok().map(|m| (m.dev(), m.ino())),
        }
    }
}

#[derive(Default)]
pub(super) struct Plan {
    ranges: Vec<Range<usize>>,
}

impl Plan {
    /// Round outwards to OS pages and merge adjacent selections as we go.
    /// Unordered requests may conservatively spend the budget sooner.
    pub(super) fn add(&mut self, range: Range<usize>, budget: &mut Budget) {
        let Some(page) = *PAGE_SIZE else { return };
        if range.is_empty() || !budget.available() {
            return;
        }
        let start = range.start / page * page;
        let end = range.end.div_ceil(page).saturating_mul(page);
        let max_len = budget.bytes / page * page;
        if let Some(last) = self.ranges.last_mut()
            && last.start <= start
            && start <= last.end
        {
            let extra = end.saturating_sub(last.end).min(max_len);
            budget.bytes -= extra;
            last.end += extra;
        } else {
            let end = end.min(start.saturating_add(max_len));
            budget.bytes -= end - start;
            budget.ranges -= 1;
            self.ranges.push(start..end);
        }
    }

    fn coalesce(&mut self, len: usize) {
        if !self.ranges.is_sorted_by_key(|r| r.start) {
            self.ranges.sort_unstable_by_key(|r| r.start);
            self.ranges.dedup_by(|next, prev| {
                if next.start > prev.end {
                    return false;
                }
                prev.end = prev.end.max(next.end);
                true
            });
        }
        if let Some(last) = self.ranges.last_mut() {
            last.end = last.end.min(len);
        }
    }

    pub(super) fn submit(mut self, data: &[u8], source: &Source) {
        let Some(page) = *PAGE_SIZE else { return };
        self.coalesce(data.len());
        if self.ranges.is_empty() || (self.ranges.len() == 1 && self.ranges[0].len() <= page) {
            return;
        }
        if !cold(&self.ranges, page, |offset| resident(data, offset)) {
            return;
        }
        if let Err(err) = advise(data, source, &self.ranges) {
            log::debug!(
                "Skipping mapped read-ahead for {}: {err}",
                source.path.display()
            );
        }
    }
}

// Probe a few selected pages, not the whole mapping. Even a stale or masked
// residency answer affects only the decision to issue an optional hint.
fn cold(ranges: &[Range<usize>], page: usize, mut resident: impl FnMut(usize) -> bool) -> bool {
    const SAMPLES: usize = 8;
    let pages = ranges.iter().map(|r| r.len().div_ceil(page)).sum::<usize>();
    let samples = pages.min(SAMPLES);
    let mut missing = 0;
    let mut first = 0;
    let mut i = 0;
    for range in ranges {
        let end = first + range.len().div_ceil(page);
        while i < samples && i * pages / samples < end {
            let offset = range.start + (i * pages / samples - first) * page;
            if !resident(offset) {
                missing += 1;
                if missing >= 2 {
                    return true;
                }
            }
            i += 1;
        }
        first = end;
    }
    false
}

fn resident(data: &[u8], offset: usize) -> bool {
    let mut status = 0u8;
    // SAFETY: data is the live whole-file mapping. The sampled address is
    // page aligned and in bounds. A one-byte query needs one status byte.
    let result = unsafe {
        libc::mincore(
            data[offset..].as_ptr().cast_mut().cast(),
            1,
            std::ptr::from_mut(&mut status).cast(),
        )
    };
    // Treat denied probes as resident to avoid speculative I/O on hot data.
    result != 0 || status & 1 != 0
}

#[cfg(target_os = "linux")]
fn advise(data: &[u8], _source: &Source, ranges: &[Range<usize>]) -> io::Result<()> {
    // Linux limits the readahead started by a single WILLNEED. Split large
    // contiguous selections, without making one syscall per page.
    const CHUNK: usize = 1024 * 1024;
    let chunk_size = CHUNK.max(PAGE_SIZE.unwrap_or(CHUNK));
    for range in ranges {
        for bytes in data[range.clone()].chunks(chunk_size) {
            // SAFETY: each slice is part of the live mapping. WILLNEED
            // schedules reads and cannot modify or discard the mapped bytes.
            if unsafe {
                libc::madvise(
                    bytes.as_ptr().cast_mut().cast(),
                    bytes.len(),
                    libc::MADV_WILLNEED,
                )
            } != 0
            {
                return Err(io::Error::last_os_error());
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn advise(_data: &[u8], source: &Source, ranges: &[Range<usize>]) -> io::Result<()> {
    // Darwin <sys/fcntl.h>. libc exposes radvisory but not the vector ABI.
    const F_RDADVISEV: libc::c_int = 116;
    const READ_ADVISE_RANGES_MAX: usize = 64;
    #[repr(C)]
    struct AdvisoryList {
        flags: libc::c_uint,
        count: libc::c_uint,
        ranges: *const libc::radvisory,
    }

    // Do not pin a descriptor per fragment for the lifetime of the reader.
    // Unlinked data still works through the mapping if reopening fails.
    let file = File::options()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(&source.path)?;
    let meta = file.metadata()?;
    if source.identity != Some((meta.dev(), meta.ino())) {
        return Ok(());
    }
    let fd = file.as_raw_fd();
    let mut vector = true;
    let mut batch = Vec::with_capacity(READ_ADVISE_RANGES_MAX);
    for chunk in ranges.chunks(READ_ADVISE_RANGES_MAX) {
        batch.clear();
        batch.extend(chunk.iter().map(|range| libc::radvisory {
            ra_offset: range.start as libc::off_t,
            // The byte budget fits in c_int.
            ra_count: range.len() as libc::c_int,
        }));
        if vector {
            let list = AdvisoryList {
                flags: 0,
                count: batch.len() as libc::c_uint,
                ranges: batch.as_ptr(),
            };
            // SAFETY: both the repr(C) header and the array of count
            // initialized entries remain live during the fcntl call.
            if unsafe { libc::fcntl(fd, F_RDADVISEV, &list) } == 0 {
                continue;
            }
            // Older Darwin kernels may only support the scalar command.
            vector = false;
        }
        for item in &batch {
            // SAFETY: F_RDADVISE reads one live radvisory structure.
            if unsafe { libc::fcntl(fd, libc::F_RDADVISE, item) } != 0 {
                return Err(io::Error::last_os_error());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs::File, io::Write};

    #[test]
    fn unsorted_and_overlapping_ranges_are_aligned_and_clipped() {
        let p = PAGE_SIZE.unwrap();
        let mut plan = Plan::default();
        let mut budget = Budget::default();
        for r in [
            5 * p + 1..5 * p + 7,
            2 * p..3 * p,
            5 * p..5 * p + 2,
            1..p + 2,
            p..p + 1,
            0..0,
        ] {
            plan.add(r, &mut budget);
        }
        plan.coalesce(5 * p + 7);
        assert_eq!(plan.ranges, [0..3 * p, 5 * p..5 * p + 7]);
    }

    #[test]
    fn shared_budget_limits_large_rows_and_multiple_files() {
        let p = PAGE_SIZE.unwrap();
        let mut budget = Budget {
            bytes: 3 * p,
            ranges: 4,
        };
        let mut first = Plan::default();
        first.add(1..p, &mut budget);
        let mut second = Plan::default();
        second.add(p..7 * p, &mut budget);
        assert_eq!(second.ranges[0], p..3 * p);
        assert!(!budget.available());
        let mut third = Plan::default();
        third.add(5 * p..7 * p, &mut budget);
        assert!(third.ranges.is_empty());
        let mut sparse = Budget {
            bytes: 9 * p,
            ranges: 2,
        };
        third.add(p..2 * p, &mut sparse);
        third.add(3 * p..4 * p, &mut sparse);
        third.add(6 * p..7 * p, &mut sparse);
        assert_eq!(third.ranges.len(), 2);
        assert!(!sparse.available());
    }

    #[test]
    fn probe_only_selected_pages_and_skip_warm_selections() {
        let ranges = [0..4096, 16384..16385];
        let mut seen = Vec::new();
        assert!(cold(&ranges, 4096, |off| {
            seen.push(off);
            false
        }));
        assert_eq!(seen, [0, 16384]);
        assert!(!cold(&ranges, 4096, |off| off == 0));
        let mut probes = 0;
        assert!(!cold(&[0..40960, 81920..163840], 4096, |_| {
            probes += 1;
            true
        }));
        assert_eq!(probes, 8);
    }

    #[test]
    fn native_advice_accepts_sparse_batches_and_a_partial_last_page() -> io::Result<()> {
        let p = PAGE_SIZE.unwrap();
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mapped");
        let mut output = File::create(&path)?;
        let len = 256 * p + 11;
        output.write_all(&vec![42; len])?;
        drop(output);
        let file = File::open(&path)?;
        // SAFETY: this test owns the file and has finished writing it.
        let data = unsafe { memmap2::Mmap::map(&file)? };
        let ranges: Vec<_> = (0..=256)
            .step_by(2)
            .map(|i| i * p..(i * p + p).min(len))
            .collect();
        let source = Source::new(path.clone(), &file);
        advise(&data, &source, &ranges)?;
        assert_eq!(data[len - 1], 42);
        let _ = resident(&data, 256 * p);
        // Hints may be unavailable after a compaction unlinks a data file.
        std::fs::remove_file(&path)?;
        let mut plan = Plan::default();
        let mut budget = Budget::default();
        plan.add(0..len, &mut budget);
        plan.submit(&data, &source);
        assert_eq!(data[0], 42);
        Ok(())
    }
}
