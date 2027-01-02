// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Memory accounting of the cgroup the current process runs in.

use std::path::Path;
use std::sync::atomic::{AtomicPtr, Ordering};

use crate::utils::cgroup::{Cgroup, Controller, Version, discover};
/// cgroup v1 reports a group without a limit as the largest page-aligned
/// `i64`, so the value depends on the page size. Anything at or above this
/// floor means no limit for pages of up to 1 MiB.
const V1_UNLIMITED_FLOOR: u64 = i64::MAX as u64 & !0xF_FFFF;

/// The memory of the cgroup whose limit applies to the process, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CgroupMemory {
    /// Memory charged to the group that sets the tightest limit, or to the
    /// process's own group when no group sets one.
    pub(super) current_bytes: Option<u64>,
    /// `None` when no group on the way to the root sets a limit.
    pub(super) limit_bytes: Option<u64>,
}

impl Version {
    fn usage_file(self) -> &'static str {
        match self {
            Self::V1 => "memory.usage_in_bytes",
            Self::V2 => "memory.current",
        }
    }

    fn limit_file(self) -> &'static str {
        match self {
            Self::V1 => "memory.limit_in_bytes",
            Self::V2 => "memory.max",
        }
    }
}

/// Memory of the process's cgroup, or `None` when it is not in a memory cgroup.
#[cfg(target_os = "linux")]
pub(super) fn read_cgroup_memory() -> Option<CgroupMemory> {
    static DISCOVERED: AtomicPtr<Discovered> = AtomicPtr::new(std::ptr::null_mut());
    cached_files(&DISCOVERED, Path::new("/")).map(read)
}

/// The groups found for one membership of the process.
struct Discovered {
    /// `/proc/self/cgroup` when the groups were found.
    membership: String,
    files: Cgroup,
}

/// The process's memory cgroup under `root`, found again only when
/// `/proc/self/cgroup` changes, as it does when the process is moved to another
/// group. Finding it parses `/proc/self/mountinfo` and probes the files of the
/// groups, while memory events read the group at every stage boundary. A
/// lookup that finds no group is not kept, since a read can fail for a moment.
///
/// The slot is a raw pointer rather than a lock: a child forked while another
/// thread of its parent held a lock would wait on it forever. Each lookup that a
/// newer one replaces is leaked, once per move of the process.
fn cached_files(slot: &AtomicPtr<Discovered>, root: &Path) -> Option<&'static Cgroup> {
    let membership = std::fs::read_to_string(root.join("proc/self/cgroup")).ok()?;
    loop {
        let current = slot.load(Ordering::Acquire);
        // SAFETY: non-null values of the slot come from `Box::into_raw` below
        // and are never freed, so a loaded pointer stays valid.
        if let Some(discovered) = unsafe { current.as_ref() }
            && discovered.membership == membership
        {
            return Some(&discovered.files);
        }
        let fresh = Box::into_raw(Box::new(Discovered {
            files: discover(root, &membership, Controller::Memory)?,
            membership: membership.clone(),
        }));
        match slot.compare_exchange(current, fresh, Ordering::AcqRel, Ordering::Acquire) {
            // SAFETY: `fresh` came from `Box::into_raw` above and the slot now
            // owns it for the rest of the process.
            Ok(_) => return Some(&unsafe { &*fresh }.files),
            // SAFETY: another thread installed its lookup first, so `fresh`
            // was never shared and can be freed here.
            Err(_) => drop(unsafe { Box::from_raw(fresh) }),
        }
    }
}

fn read(files: &Cgroup) -> CgroupMemory {
    let version = files.version;
    // An ancestor's usage includes everything below it, so when several groups
    // share the tightest limit the outermost one runs out first.
    let tightest = files
        .groups
        .iter()
        .rev()
        .filter_map(|group| Some((read_limit(version, group)?, group)))
        .min_by_key(|(limit, _)| *limit);
    let usage_group = tightest
        .map(|(_, group)| group)
        .or_else(|| files.groups.first());
    CgroupMemory {
        current_bytes: usage_group.and_then(|group| read_bytes(&group.join(version.usage_file()))),
        limit_bytes: tightest.map(|(limit, _)| limit),
    }
}

fn read_limit(version: Version, group: &Path) -> Option<u64> {
    let limit = read_bytes(&group.join(version.limit_file()))?;
    (version == Version::V2 || limit < V1_UNLIMITED_FLOOR).then_some(limit)
}

/// A byte count file; v2's `max` (no limit) reads as `None`.
fn read_bytes(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::tempfile::TempStdDir;
    use rstest::rstest;

    const V2_MOUNTINFO: &str = "25 1 259:9 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p9 rw\n\
        35 25 0:30 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime shared:9 - cgroup2 cgroup2 rw,nsdelegate\n";
    const V2_CONTAINER_MOUNTINFO: &str = "25 1 259:9 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p9 rw\n\
        35 25 0:30 /system.slice/docker-abc.scope /sys/fs/cgroup ro,nosuid shared:9 - cgroup2 cgroup2 rw\n";
    const V1_MOUNTINFO: &str = "25 1 259:9 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p9 rw\n\
        36 25 0:31 / /sys/fs/cgroup/cpu rw,nosuid shared:10 - cgroup cgroup rw,cpu,cpuacct\n\
        37 25 0:32 / /sys/fs/cgroup/memory rw,nosuid shared:11 - cgroup cgroup rw,memory\n";
    const V1_CONTAINER_MOUNTINFO: &str = "25 1 259:9 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p9 rw\n\
        37 25 0:32 /docker/abc /sys/fs/cgroup/memory ro,nosuid shared:11 - cgroup cgroup rw,memory\n";
    const HYBRID_MOUNTINFO: &str = "25 1 259:9 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p9 rw\n\
        35 25 0:30 / /sys/fs/cgroup/unified rw,nosuid shared:9 - cgroup2 cgroup2 rw,nsdelegate\n\
        37 25 0:32 / /sys/fs/cgroup/memory rw,nosuid shared:11 - cgroup cgroup rw,memory\n";
    /// What cgroup v1 reports for a group without a limit with 4 KiB pages.
    const V1_UNLIMITED_4K: &str = "9223372036854771712";
    /// The same with 64 KiB pages.
    const V1_UNLIMITED_64K: &str = "9223372036854710272";

    /// A fake filesystem root holding `files`, as `(path below the root, contents)`.
    fn fake_root(files: &[(&str, &str)]) -> TempStdDir {
        let root = TempStdDir::default();
        for (path, contents) in files {
            let path = root.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let contents = contents.replace("{pid}", &std::process::id().to_string());
            std::fs::write(path, contents).unwrap();
        }
        root
    }

    #[rstest]
    #[case::v2_own_limit(&[
        ("proc/self/mountinfo", V2_MOUNTINFO),
        ("proc/self/cgroup", "0::/app.slice/lance.scope\n"),
        ("sys/fs/cgroup/app.slice/lance.scope/memory.current", "100\n"),
        ("sys/fs/cgroup/app.slice/lance.scope/memory.max", "1000\n"),
        ("sys/fs/cgroup/app.slice/memory.current", "300\n"),
        ("sys/fs/cgroup/app.slice/memory.max", "max\n"),
    ], Some(CgroupMemory { current_bytes: Some(100), limit_bytes: Some(1000) }))]
    #[case::v2_tighter_ancestor(&[
        ("proc/self/mountinfo", V2_MOUNTINFO),
        ("proc/self/cgroup", "0::/app.slice/lance.scope\n"),
        ("sys/fs/cgroup/app.slice/lance.scope/memory.current", "100\n"),
        ("sys/fs/cgroup/app.slice/lance.scope/memory.max", "1000\n"),
        ("sys/fs/cgroup/app.slice/memory.current", "300\n"),
        ("sys/fs/cgroup/app.slice/memory.max", "500\n"),
    ], Some(CgroupMemory { current_bytes: Some(300), limit_bytes: Some(500) }))]
    #[case::v2_shared_limit_reports_the_outer_group(&[
        ("proc/self/mountinfo", V2_MOUNTINFO),
        ("proc/self/cgroup", "0::/app.slice/lance.scope\n"),
        ("sys/fs/cgroup/app.slice/lance.scope/memory.current", "100\n"),
        ("sys/fs/cgroup/app.slice/lance.scope/memory.max", "500\n"),
        ("sys/fs/cgroup/app.slice/memory.current", "300\n"),
        ("sys/fs/cgroup/app.slice/memory.max", "500\n"),
    ], Some(CgroupMemory { current_bytes: Some(300), limit_bytes: Some(500) }))]
    #[case::v2_unlimited(&[
        ("proc/self/mountinfo", V2_MOUNTINFO),
        ("proc/self/cgroup", "0::/app.slice/lance.scope\n"),
        ("sys/fs/cgroup/app.slice/lance.scope/memory.current", "100\n"),
        ("sys/fs/cgroup/app.slice/lance.scope/memory.max", "max\n"),
        ("sys/fs/cgroup/app.slice/memory.current", "300\n"),
        ("sys/fs/cgroup/app.slice/memory.max", "max\n"),
    ], Some(CgroupMemory { current_bytes: Some(100), limit_bytes: None }))]
    #[case::v2_container_host_path(&[
        ("proc/self/mountinfo", V2_MOUNTINFO),
        ("proc/self/cgroup", "0::/system.slice/docker-abc.scope\n"),
        ("sys/fs/cgroup/memory.current", "100\n"),
        ("sys/fs/cgroup/memory.max", "800\n"),
    ], Some(CgroupMemory { current_bytes: Some(100), limit_bytes: Some(800) }))]
    #[case::v2_nested_in_container(&[
        ("proc/self/mountinfo", V2_CONTAINER_MOUNTINFO),
        ("proc/self/cgroup", "0::/system.slice/docker-abc.scope/worker\n"),
        ("sys/fs/cgroup/worker/memory.current", "100\n"),
        ("sys/fs/cgroup/worker/memory.max", "500\n"),
        ("sys/fs/cgroup/memory.current", "300\n"),
        ("sys/fs/cgroup/memory.max", "800\n"),
    ], Some(CgroupMemory { current_bytes: Some(100), limit_bytes: Some(500) }))]
    #[case::v1_limited(&[
        ("proc/self/mountinfo", V1_MOUNTINFO),
        ("proc/self/cgroup", "5:cpu,cpuacct:/lance\n4:memory:/lance\n0::/lance\n"),
        ("sys/fs/cgroup/memory/lance/memory.usage_in_bytes", "100\n"),
        ("sys/fs/cgroup/memory/lance/memory.limit_in_bytes", "1000\n"),
        ("sys/fs/cgroup/memory/memory.usage_in_bytes", "300\n"),
        ("sys/fs/cgroup/memory/memory.limit_in_bytes", V1_UNLIMITED_4K),
    ], Some(CgroupMemory { current_bytes: Some(100), limit_bytes: Some(1000) }))]
    #[case::v1_tighter_ancestor(&[
        ("proc/self/mountinfo", V1_MOUNTINFO),
        ("proc/self/cgroup", "4:memory:/app/lance\n"),
        ("sys/fs/cgroup/memory/app/lance/memory.usage_in_bytes", "100\n"),
        ("sys/fs/cgroup/memory/app/lance/memory.limit_in_bytes", V1_UNLIMITED_4K),
        ("sys/fs/cgroup/memory/app/memory.usage_in_bytes", "300\n"),
        ("sys/fs/cgroup/memory/app/memory.limit_in_bytes", "500\n"),
    ], Some(CgroupMemory { current_bytes: Some(300), limit_bytes: Some(500) }))]
    #[case::v1_unlimited(&[
        ("proc/self/mountinfo", V1_MOUNTINFO),
        ("proc/self/cgroup", "4:memory:/lance\n"),
        ("sys/fs/cgroup/memory/lance/memory.usage_in_bytes", "100\n"),
        ("sys/fs/cgroup/memory/lance/memory.limit_in_bytes", V1_UNLIMITED_4K),
    ], Some(CgroupMemory { current_bytes: Some(100), limit_bytes: None }))]
    #[case::v1_unlimited_with_64k_pages(&[
        ("proc/self/mountinfo", V1_MOUNTINFO),
        ("proc/self/cgroup", "4:memory:/lance\n"),
        ("sys/fs/cgroup/memory/lance/memory.usage_in_bytes", "100\n"),
        ("sys/fs/cgroup/memory/lance/memory.limit_in_bytes", V1_UNLIMITED_64K),
    ], Some(CgroupMemory { current_bytes: Some(100), limit_bytes: None }))]
    #[case::v1_container_host_path(&[
        ("proc/self/mountinfo", V1_MOUNTINFO),
        ("proc/self/cgroup", "4:memory:/docker/abc\n"),
        ("sys/fs/cgroup/memory/memory.usage_in_bytes", "100\n"),
        ("sys/fs/cgroup/memory/memory.limit_in_bytes", "800\n"),
    ], Some(CgroupMemory { current_bytes: Some(100), limit_bytes: Some(800) }))]
    #[case::v1_nested_in_container(&[
        ("proc/self/mountinfo", V1_CONTAINER_MOUNTINFO),
        ("proc/self/cgroup", "4:memory:/docker/abc/worker\n"),
        ("sys/fs/cgroup/memory/worker/memory.usage_in_bytes", "100\n"),
        ("sys/fs/cgroup/memory/worker/memory.limit_in_bytes", "500\n"),
        ("sys/fs/cgroup/memory/memory.usage_in_bytes", "300\n"),
        ("sys/fs/cgroup/memory/memory.limit_in_bytes", "800\n"),
    ], Some(CgroupMemory { current_bytes: Some(100), limit_bytes: Some(500) }))]
    #[case::hybrid_reports_through_v1(&[
        ("proc/self/mountinfo", HYBRID_MOUNTINFO),
        ("proc/self/cgroup", "4:memory:/lance\n0::/lance\n"),
        ("sys/fs/cgroup/unified/lance/cgroup.procs", "1\n"),
        ("sys/fs/cgroup/memory/lance/memory.usage_in_bytes", "100\n"),
        ("sys/fs/cgroup/memory/lance/memory.limit_in_bytes", "1000\n"),
    ], Some(CgroupMemory { current_bytes: Some(100), limit_bytes: Some(1000) }))]
    #[case::no_cgroup_mount(&[
        ("proc/self/mountinfo", "25 1 259:9 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p9 rw\n"),
        ("proc/self/cgroup", "0::/\n"),
    ], None)]
    #[case::v1_without_mountinfo(&[
        ("proc/self/cgroup", "4:memory:/kubepods/pod/container\n"),
        ("sys/fs/cgroup/memory/cgroup.procs", "{pid}\n"),
        ("sys/fs/cgroup/memory/memory.usage_in_bytes", "100\n"),
        ("sys/fs/cgroup/memory/memory.limit_in_bytes", "800\n"),
    ], Some(CgroupMemory { current_bytes: Some(100), limit_bytes: Some(800) }))]
    #[case::v2_without_mountinfo(&[
        ("proc/self/cgroup", "0::/app/worker\n"),
        ("sys/fs/cgroup/app/worker/cgroup.procs", "{pid}\n"),
        ("sys/fs/cgroup/app/worker/memory.current", "100\n"),
        ("sys/fs/cgroup/app/worker/memory.max", "800\n"),
        ("sys/fs/cgroup/app/memory.current", "300\n"),
        ("sys/fs/cgroup/app/memory.max", "500\n"),
    ], Some(CgroupMemory { current_bytes: Some(300), limit_bytes: Some(500) }))]
    fn test_discover_and_read(
        #[case] files: &[(&str, &str)],
        #[case] expected: Option<CgroupMemory>,
    ) {
        let root = fake_root(files);
        let membership = std::fs::read_to_string(root.join("proc/self/cgroup")).unwrap();
        assert_eq!(
            discover(&root, &membership, Controller::Memory)
                .as_ref()
                .map(read),
            expected
        );
    }

    #[test]
    fn test_the_group_is_found_again_only_after_a_move() {
        let root = fake_root(&[
            ("proc/self/mountinfo", ""),
            ("proc/self/cgroup", "0::/a\n"),
            ("sys/fs/cgroup/a/memory.current", "100\n"),
            ("sys/fs/cgroup/a/memory.max", "1000\n"),
            ("sys/fs/cgroup/b/memory.current", "200\n"),
            ("sys/fs/cgroup/b/memory.max", "2000\n"),
        ]);
        let write = |path: &str, contents: &str| std::fs::write(root.join(path), contents).unwrap();
        let slot = AtomicPtr::new(std::ptr::null_mut());
        let memory = || cached_files(&slot, &root).map(read);
        let memory_of = |current_bytes, limit_bytes| {
            Some(CgroupMemory {
                current_bytes: Some(current_bytes),
                limit_bytes: Some(limit_bytes),
            })
        };
        // A lookup that finds no group, here because the mounts could not be
        // read, is tried again on the next reading.
        assert_eq!(memory(), None);
        write("proc/self/mountinfo", V2_MOUNTINFO);
        assert_eq!(memory(), memory_of(100, 1000));
        // Usage and limit are read every time, while the mounts, which no
        // longer show any cgroup, are not read again.
        write("sys/fs/cgroup/a/memory.current", "150\n");
        write("sys/fs/cgroup/a/memory.max", "500\n");
        write("proc/self/mountinfo", "");
        assert_eq!(memory(), memory_of(150, 500));
        // A move shows in the membership, and the group is found again.
        write("proc/self/mountinfo", V2_MOUNTINFO);
        write("proc/self/cgroup", "0::/b\n");
        assert_eq!(memory(), memory_of(200, 2000));
    }
}
