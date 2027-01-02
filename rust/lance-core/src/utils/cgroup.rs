// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Linux cgroup discovery shared by CPU sizing and memory accounting.

use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Version {
    V1,
    V2,
}

#[derive(Clone, Copy)]
pub enum Controller {
    Cpu,
    Memory,
}

impl Controller {
    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Memory => "memory",
        }
    }

    fn probe_file(self, version: Version) -> &'static str {
        match (self, version) {
            (Self::Cpu, Version::V1) => "cpu.cfs_quota_us",
            (Self::Cpu, Version::V2) => "cpu.max",
            (Self::Memory, Version::V1) => "memory.usage_in_bytes",
            (Self::Memory, Version::V2) => "memory.current",
        }
    }

    fn standard_mounts(self, version: Version) -> &'static [&'static str] {
        match (self, version) {
            (_, Version::V2) => &["sys/fs/cgroup", "sys/fs/cgroup/unified"],
            (Self::Cpu, Version::V1) => &[
                "sys/fs/cgroup/cpu",
                "sys/fs/cgroup/cpu,cpuacct",
                "sys/fs/cgroup/cpuacct,cpu",
            ],
            (Self::Memory, Version::V1) => &["sys/fs/cgroup/memory"],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cgroup {
    pub version: Version,
    /// The process's own group first, then its visible ancestors up to the mount.
    pub groups: Vec<PathBuf>,
}

/// Find a controller under `root` (`/` outside tests). On hybrid hosts the
/// unified hierarchy may lack this controller, so also try its v1 hierarchy.
pub fn discover(root: &Path, membership: &str, controller: Controller) -> Option<Cgroup> {
    let mountinfo = std::fs::read_to_string(root.join("proc/self/mountinfo")).ok();
    [Version::V2, Version::V1].into_iter().find_map(|version| {
        let path = membership.lines().find_map(|line| {
            let mut fields = line.splitn(3, ':');
            let hierarchy_id = fields.next()?;
            let controllers = fields.next()?;
            let path = fields.next()?;
            let matches = match version {
                Version::V2 => hierarchy_id == "0" && controllers.is_empty(),
                Version::V1 => controllers.split(',').any(|name| name == controller.name()),
            };
            matches.then_some(path)
        })?;
        let probe = controller.probe_file(version);
        let (mount, own) = if let Some(mountinfo) = &mountinfo {
            let (mount_root, mount_point) = match version {
                Version::V2 => find_mount(mountinfo, "cgroup2", None)?,
                Version::V1 => find_mount(mountinfo, "cgroup", Some(controller.name()))?,
            };
            let mount = root.join(mount_point.trim_start_matches('/'));
            // A bind mount can expose only the container's subtree while
            // membership still names the host's full cgroup path.
            let relative = Path::new(path)
                .strip_prefix(mount_root)
                .unwrap_or(Path::new(path.trim_start_matches('/')));
            let own = [mount.join(relative), mount.clone()]
                .into_iter()
                .find(|group| group.join(probe).is_file())?;
            (mount, own)
        } else {
            verified_standard_group(root, Path::new(path), controller, version)?
        };
        let groups = own
            .ancestors()
            .take_while(|group| group.starts_with(&mount))
            .map(Path::to_path_buf)
            .collect();
        Some(Cgroup { version, groups })
    })
}

/// Without mountinfo we cannot infer which subtree a bind mount exposes.
/// Try membership suffixes, but use a candidate only when cgroup.procs proves
/// it contains this process. File existence alone could select a sibling or
/// ancestor and apply limits that do not describe the process's own group.
fn verified_standard_group(
    root: &Path,
    path: &Path,
    controller: Controller,
    version: Version,
) -> Option<(PathBuf, PathBuf)> {
    let relative = path.strip_prefix("/").ok()?;
    if relative
        .components()
        .any(|part| !matches!(part, Component::Normal(_)))
    {
        return None;
    }
    let pid = std::process::id();
    controller
        .standard_mounts(version)
        .iter()
        .find_map(|point| {
            let mount = root.join(point);
            let mut suffix = relative;
            loop {
                let group = mount.join(suffix);
                if group.join(controller.probe_file(version)).is_file()
                    && std::fs::read_to_string(group.join("cgroup.procs"))
                        .ok()
                        .is_some_and(|procs| {
                            procs.lines().any(|line| line.trim().parse() == Ok(pid))
                        })
                {
                    return Some((mount, group));
                }
                if suffix.as_os_str().is_empty() {
                    return None;
                }
                let mut components = suffix.components();
                components.next();
                suffix = components.as_path();
            }
        })
}

/// Root and mount point of the first `fstype` mount, optionally requiring a
/// controller among its super options.
fn find_mount<'a>(
    mountinfo: &'a str,
    fstype: &str,
    option: Option<&str>,
) -> Option<(&'a str, &'a str)> {
    mountinfo.lines().find_map(|line| {
        let (mount_fields, filesystem_fields) = line.split_once(" - ")?;
        let mut filesystem_fields = filesystem_fields.split_whitespace();
        if filesystem_fields.next()? != fstype {
            return None;
        }
        if let Some(option) = option {
            let super_options = filesystem_fields.nth(1)?;
            if !super_options
                .split(',')
                .any(|candidate| candidate == option)
            {
                return None;
            }
        }
        let mut mount_fields = mount_fields.split_whitespace().skip(3);
        Some((mount_fields.next()?, mount_fields.next()?))
    })
}

/// The tightest finite CPU quota, rounded up to whole workers. Keep affinity
/// detection separate: it may be narrower than the quota.
pub fn cpu_quota(root: &Path) -> Option<usize> {
    let membership = std::fs::read_to_string(root.join("proc/self/cgroup")).ok()?;
    let cgroup = discover(root, &membership, Controller::Cpu)?;
    cgroup
        .groups
        .iter()
        .filter_map(|group| {
            let (quota, period) = match cgroup.version {
                Version::V1 => (
                    std::fs::read_to_string(group.join("cpu.cfs_quota_us")).ok()?,
                    std::fs::read_to_string(group.join("cpu.cfs_period_us")).ok()?,
                ),
                Version::V2 => {
                    let max = std::fs::read_to_string(group.join("cpu.max")).ok()?;
                    let mut fields = max.split_whitespace();
                    let quota = fields.next()?.to_owned();
                    let period = fields.next()?.to_owned();
                    if fields.next().is_some() {
                        return None;
                    }
                    (quota, period)
                }
            };
            // v1's -1 and v2's max are unlimited; invalid or unreadable files
            // likewise supply no additional constraint.
            let quota = quota.trim().parse::<u64>().ok()?;
            let period = period.trim().parse::<u64>().ok()?;
            if quota == 0 || period == 0 {
                return None;
            }
            usize::try_from(quota.div_ceil(period)).ok()
        })
        .min()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::tempfile::TempStdDir;
    use rstest::rstest;

    #[rstest]
    #[case::v1_cpu(
        Version::V1,
        "cpu",
        "kubepods/pod/container",
        "/kubepods/pod/container"
    )]
    #[case::v1_combined_bind_mount(Version::V1, "cpu,cpuacct", "", "/kubepods/pod/container")]
    #[case::v1_reversed_controllers(Version::V1, "cpuacct,cpu", "", "/kubepods/pod/container")]
    #[case::v1_nested_bind_mount(
        Version::V1,
        "cpu,cpuacct",
        "container",
        "/kubepods/pod/container"
    )]
    #[case::v1_namespace_root(Version::V1, "cpu,cpuacct", "", "/")]
    #[case::v2(Version::V2, "", "kubepods/pod/container", "/kubepods/pod/container")]
    #[case::v2_bind_mount(Version::V2, "", "", "/kubepods/pod/container")]
    #[case::v2_nested_bind_mount(Version::V2, "", "container", "/kubepods/pod/container")]
    #[case::v2_hybrid_mount(Version::V2, "unified", "container", "/kubepods/pod/container")]
    #[case::v2_namespace_root(Version::V2, "", "", "/")]
    fn cpu_without_mountinfo(
        #[case] version: Version,
        #[case] mount: &str,
        #[case] own: &str,
        #[case] path: &str,
    ) {
        let root = TempStdDir::default();
        let group = root.join("sys/fs/cgroup").join(mount).join(own);
        std::fs::create_dir_all(&group).unwrap();
        std::fs::create_dir_all(root.join("proc/self")).unwrap();
        // A directory at mountinfo makes reads fail even when tests run as root.
        std::fs::create_dir(root.join("proc/self/mountinfo")).unwrap();
        let membership = match version {
            Version::V1 => format!("5:cpuacct,cpu:{path}\n0::{path}\n"),
            Version::V2 => format!("0::{path}\n"),
        };
        std::fs::write(root.join("proc/self/cgroup"), membership).unwrap();
        match version {
            Version::V1 => {
                std::fs::write(group.join("cpu.cfs_quota_us"), "200000\n").unwrap();
                std::fs::write(group.join("cpu.cfs_period_us"), "100000\n").unwrap();
            }
            Version::V2 => std::fs::write(group.join("cpu.max"), "200000 100000\n").unwrap(),
        }
        // Readable quota files are insufficient without proof of membership.
        assert_eq!(cpu_quota(&root), None);
        std::fs::write(group.join("cgroup.procs"), "0\n").unwrap();
        assert_eq!(cpu_quota(&root), None);
        std::fs::write(
            group.join("cgroup.procs"),
            format!("0\n{}\n", std::process::id()),
        )
        .unwrap();
        assert_eq!(cpu_quota(&root), Some(2));
        // A readable mount table with no cgroup must retain the original fallback.
        std::fs::remove_dir(root.join("proc/self/mountinfo")).unwrap();
        std::fs::write(root.join("proc/self/mountinfo"), "").unwrap();
        assert_eq!(cpu_quota(&root), None);
    }

    #[rstest]
    #[case::absent("")]
    #[case::other_controller("5:cpuacct:/\n")]
    #[case::relative("5:cpu:worker\n")]
    #[case::outside_mount("5:cpu:/../worker\n")]
    fn cpu_without_usable_membership(#[case] membership: &str) {
        let root = TempStdDir::default();
        let group = root.join("sys/fs/cgroup/cpu");
        std::fs::create_dir_all(&group).unwrap();
        std::fs::create_dir_all(root.join("proc/self")).unwrap();
        std::fs::write(root.join("proc/self/cgroup"), membership).unwrap();
        std::fs::write(group.join("cpu.cfs_quota_us"), "200000").unwrap();
        std::fs::write(group.join("cpu.cfs_period_us"), "100000").unwrap();
        std::fs::write(group.join("cgroup.procs"), std::process::id().to_string()).unwrap();
        assert_eq!(cpu_quota(&root), None);
    }

    #[rstest]
    #[case::two_cpus("200000", "100000", Some(2))]
    #[case::fractional("150000", "100000", Some(2))]
    #[case::less_than_one("50000", "100000", Some(1))]
    #[case::unlimited_v1("-1", "100000", None)]
    #[case::unlimited_v2("max", "100000", None)]
    #[case::zero_quota("0", "100000", None)]
    #[case::zero_period("200000", "0", None)]
    #[case::negative_period("200000", "-1", None)]
    #[case::malformed("invalid", "100000", None)]
    #[case::missing_period("200000", "", None)]
    #[case::extra_fields("200000", "100000 extra", None)]
    #[case::large_quota("18446744073709551615", "18446744073709551615", Some(1))]
    fn cpu_quota_values(
        #[values(Version::V1, Version::V2)] version: Version,
        #[case] quota: &str,
        #[case] period: &str,
        #[case] expected: Option<usize>,
    ) {
        let root = TempStdDir::default();
        let group = root.join("sys/fs/cgroup/worker");
        std::fs::create_dir_all(&group).unwrap();
        std::fs::create_dir_all(root.join("proc/self")).unwrap();
        let (membership, mountinfo) = match version {
            Version::V1 => {
                std::fs::write(group.join("cpu.cfs_quota_us"), quota).unwrap();
                std::fs::write(group.join("cpu.cfs_period_us"), period).unwrap();
                (
                    "5:cpu:/worker\n",
                    "35 25 0:30 / /sys/fs/cgroup rw - cgroup cgroup rw,cpu\n",
                )
            }
            Version::V2 => {
                std::fs::write(group.join("cpu.max"), format!("{quota} {period}\n")).unwrap();
                (
                    "0::/worker\n",
                    "35 25 0:30 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
                )
            }
        };
        std::fs::write(root.join("proc/self/cgroup"), membership).unwrap();
        std::fs::write(root.join("proc/self/mountinfo"), mountinfo).unwrap();
        assert_eq!(cpu_quota(&root), expected);
        // A parent limit still applies when the child's quota is higher,
        // unlimited, malformed, or temporarily unreadable.
        let parent = group.parent().unwrap();
        match version {
            Version::V1 => {
                std::fs::write(parent.join("cpu.cfs_quota_us"), "100000").unwrap();
                std::fs::write(parent.join("cpu.cfs_period_us"), "100000").unwrap();
            }
            Version::V2 => std::fs::write(parent.join("cpu.max"), "100000 100000").unwrap(),
        }
        assert_eq!(cpu_quota(&root), Some(1));
        std::fs::remove_file(group.join(Controller::Cpu.probe_file(version))).unwrap();
        assert_eq!(cpu_quota(&root), Some(1));
    }
}
