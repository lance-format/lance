// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fs::File;
use std::io;
#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
use std::os::fd::AsRawFd;
#[cfg(windows)]
use std::{os::windows::io::AsRawHandle, ptr};

#[cfg(any(target_os = "linux", target_os = "android"))]
use nix::sys::statfs::{
    BTRFS_SUPER_MAGIC, EXT4_SUPER_MAGIC, F2FS_SUPER_MAGIC, FsType, OVERLAYFS_SUPER_MAGIC,
    TMPFS_MAGIC,
};
#[cfg(windows)]
use windows_sys::Win32::Foundation::ERROR_PATH_NOT_FOUND;
#[cfg(windows)]
use windows_sys::Win32::Storage::FileSystem::{
    FILE_NAME_OPENED, GetFinalPathNameByHandleW, GetVolumeInformationByHandleW, VOLUME_NAME_GUID,
};

/// Whether the file is on a mount known to coordinate native manifest writers.
#[doc(hidden)]
pub fn supports_local_manifest_lock(file: &File) -> io::Result<bool> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        Ok(linux_inode_lock_support(file)?.unwrap_or(false))
    }
    #[cfg(windows)]
    {
        windows_supports_inode_lock(file)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
    {
        supports_inode_lock(file)
    }
}

// Linux reports the registered driver name in mountinfo and the superblock
// magic in statfs. ext2/3/4 share a magic. nix omits XFS on musl and OHOS.
#[cfg(any(target_os = "linux", target_os = "android"))]
const LOCAL_TYPES: &[(&[u8], FsType)] = &[
    (b"ext2", EXT4_SUPER_MAGIC),
    (b"ext3", EXT4_SUPER_MAGIC),
    (b"ext4", EXT4_SUPER_MAGIC),
    (b"xfs", FsType(0x5846_5342)),
    (b"btrfs", BTRFS_SUPER_MAGIC),
    (b"f2fs", F2FS_SUPER_MAGIC),
    (b"overlay", OVERLAYFS_SUPER_MAGIC),
    (b"tmpfs", TMPFS_MAGIC),
];

#[cfg(any(target_os = "linux", target_os = "android"))]
pub(super) fn supports_inode_lock(file: &File) -> io::Result<bool> {
    require_identified_tag_mount(linux_inode_lock_support(file)?)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn require_identified_tag_mount(support: Option<bool>) -> io::Result<bool> {
    support.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::Unsupported,
            "cannot identify the tag filesystem for inode locking: expose procfs and the dataset mount inside the process root (e.g. bind-mount the dataset), or coordinate tag writers externally and set local_tag_external_coordination=true",
        )
    })
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn linux_inode_lock_support(file: &File) -> io::Result<Option<bool>> {
    // statfs can ask a FUSE daemon to calculate the whole volume's usage.
    // procfs identifies the opened mount without asking it for space statistics.
    let read_mount = || {
        let fdinfo =
            std::fs::read_to_string(format!("/proc/thread-self/fdinfo/{}", file.as_raw_fd()))?;
        let mounts = io::BufReader::new(File::open("/proc/thread-self/mountinfo")?);
        linux_mount_type(&fdinfo, mounts)
    };
    linux_supports_inode_lock(read_mount(), || {
        Ok(nix::sys::statfs::fstatfs(file)?.filesystem_type())
    })
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn linux_supports_inode_lock(
    mount: io::Result<Vec<u8>>,
    magic: impl FnOnce() -> io::Result<FsType>,
) -> io::Result<Option<bool>> {
    match mount {
        // rootfs can be backed by either ramfs or tmpfs.
        Ok(name) if name == b"rootfs" => return Ok(Some(magic()? == TMPFS_MAGIC)),
        Ok(name) => return Ok(Some(LOCAL_TYPES.iter().any(|(local, _)| *local == name))),
        // A chroot may lack procfs, or its root may hide the tag's mountinfo row.
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound
                    | io::ErrorKind::PermissionDenied
                    | io::ErrorKind::Unsupported
            ) => {}
        Err(e) => return Err(e),
    }
    // 9p can report the server's native filesystem magic. Without a driver
    // name, magic alone can only rule out native locking.
    let magic = magic()?;
    Ok((!LOCAL_TYPES.iter().any(|(_, local)| *local == magic)).then_some(false))
}

#[cfg(any(test, target_os = "linux", target_os = "android"))]
fn linux_mount_type(fdinfo: &str, mut mounts: impl io::BufRead) -> io::Result<Vec<u8>> {
    let id = fdinfo
        .lines()
        .find_map(|line| line.strip_prefix("mnt_id:"))
        .ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "kernel fdinfo has no mount ID"))?
        .trim_ascii()
        .as_bytes();
    let mut line = Vec::new();
    while mounts.read_until(b'\n', &mut line)? != 0 {
        let mut fields = line.split(|c| *c == b' ');
        if fields.next() == Some(id) {
            return fields
                .find(|field| *field == b"-")
                .and_then(|_| fields.next())
                .filter(|name| !name.is_empty())
                .map(<[u8]>::to_vec)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "missing filesystem type in mountinfo",
                    )
                });
        }
        line.clear();
    }
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "tag mount is absent from /proc/thread-self/mountinfo",
    ))
}

#[cfg(target_vendor = "apple")]
pub(super) fn supports_inode_lock(file: &File) -> io::Result<bool> {
    // With ATTR_VOL_INFO, XNU returns the vnode tag of the mount root, including
    // for descriptors opened on regular files. No space statistics are requested.
    let mut attrs = nix::libc::attrlist {
        bitmapcount: nix::libc::ATTR_BIT_MAP_COUNT,
        reserved: 0,
        commonattr: nix::libc::ATTR_CMN_OBJTAG,
        volattr: nix::libc::ATTR_VOL_INFO,
        dirattr: 0,
        fileattr: 0,
        forkattr: 0,
    };
    let mut reply = [0_u32; 2]; // byte length, then fsobj_tag_t
    // SAFETY: attrs and reply are live, aligned buffers of the declared sizes.
    let status = unsafe {
        nix::libc::fgetattrlist(
            file.as_raw_fd(),
            (&raw mut attrs).cast(),
            reply.as_mut_ptr().cast(),
            size_of_val(&reply),
            0,
        )
    };
    if status == -1 {
        return Err(io::Error::last_os_error());
    }
    if reply[0] as usize != size_of_val(&reply) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "missing volume vnode tag",
        ));
    }
    Ok(supports_volume_tag(reply[1]))
}

#[cfg(target_vendor = "apple")]
fn supports_volume_tag(tag: u32) -> bool {
    // Public vtagtype values in Darwin's <sys/vnode.h>.
    const VT_HFS: u32 = 16;
    const VT_APFS: u32 = 25;
    matches!(tag, VT_HFS | VT_APFS)
}

#[cfg(windows)]
fn windows_supports_inode_lock(file: &File) -> io::Result<bool> {
    let handle = file.as_raw_handle();
    let mut path = [0_u16; 260];
    // SMB does not support resolving a volume GUID. Query the opened file
    // so mapped drives and directory junctions do not obscure the mount.
    // SAFETY: the file remains open and the buffer has the declared length.
    if unsafe {
        GetFinalPathNameByHandleW(
            handle,
            path.as_mut_ptr(),
            path.len() as u32,
            FILE_NAME_OPENED | VOLUME_NAME_GUID,
        )
    } == 0
    {
        let error = io::Error::last_os_error();
        return if error.raw_os_error() == Some(ERROR_PATH_NOT_FOUND as i32) {
            Ok(false)
        } else {
            Err(error)
        };
    }
    let mut name = [0_u16; 16];
    // SAFETY: the file remains open. Only the filesystem-name output is
    // requested and its buffer has the declared length.
    let result = unsafe {
        GetVolumeInformationByHandleW(
            handle,
            ptr::null_mut(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            name.as_mut_ptr(),
            name.len() as u32,
        )
    };
    if result == 0 {
        return Err(io::Error::last_os_error());
    }
    const NTFS: [u16; 5] = [b'N' as u16, b'T' as u16, b'F' as u16, b'S' as u16, 0];
    Ok(name.starts_with(&NTFS))
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
pub(super) fn supports_inode_lock(_file: &File) -> io::Result<bool> {
    Ok(false)
}

#[cfg(test)]
mod tests {
    #[cfg(any(target_os = "linux", target_vendor = "apple", windows))]
    use std::fs::{self, File, TryLockError};

    #[cfg(any(target_os = "linux", target_vendor = "apple", windows))]
    use crate::object_store::ObjectStore;
    #[cfg(any(target_os = "linux", target_vendor = "apple", windows))]
    use object_store::local::LocalFileSystem;
    #[cfg(any(target_os = "linux", target_vendor = "apple", windows))]
    use url::Url;

    use super::linux_mount_type;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    use super::{
        EXT4_SUPER_MAGIC, FsType, TMPFS_MAGIC, linux_supports_inode_lock,
        require_identified_tag_mount,
    };
    #[cfg(any(target_os = "linux", target_os = "android"))]
    use nix::sys::statfs::NFS_SUPER_MAGIC;
    use rstest::rstest;
    use std::io::ErrorKind;

    #[cfg(any(target_os = "linux", target_vendor = "apple", windows))]
    #[tokio::test]
    async fn native_manifest_lock_is_shared_by_file_uri_aliases() {
        let directory = tempfile::tempdir().unwrap();
        let dataset = directory.path().join("manifest alias.lance");
        fs::create_dir_all(dataset.join("_versions")).unwrap();
        let uri = Url::from_directory_path(&dataset).unwrap();
        let (_, plain_base) = ObjectStore::from_uri(dataset.to_str().unwrap())
            .await
            .unwrap();
        let (_, alias_base) = ObjectStore::from_uri(uri.as_str()).await.unwrap();
        let plain_versions = plain_base.join("_versions");
        let alias_versions = alias_base.join("_versions");
        let native = LocalFileSystem::new();
        let to_os_path =
            |p: &crate::storage::Path| crate::storage::backend::object_store::to_path(p).unwrap();
        let staging = native
            .path_to_filesystem(&to_os_path(
                &plain_versions.clone().join("1.manifest-stage"),
            ))
            .unwrap();
        fs::write(&staging, b"complete manifest").unwrap();
        assert!(super::supports_local_manifest_lock(&File::open(&staging).unwrap()).unwrap());
        #[cfg(windows)]
        assert!(!super::supports_inode_lock(&File::open(&staging).unwrap()).unwrap());

        let lock_name = ".lancedb_v1.lock";
        let lock = native
            .path_to_filesystem(&to_os_path(&plain_versions.clone().join(lock_name)))
            .unwrap();
        let alias_lock = native
            .path_to_filesystem(&to_os_path(&alias_versions.clone().join(lock_name)))
            .unwrap();
        let holder = File::create(&lock).unwrap();
        holder.lock().unwrap();
        let waiter = File::open(&alias_lock).unwrap();
        assert!(matches!(waiter.try_lock(), Err(TryLockError::WouldBlock)));

        let final_alias = native
            .path_to_filesystem(&to_os_path(&alias_versions.join("1.manifest")))
            .unwrap();
        let final_plain = native
            .path_to_filesystem(&to_os_path(&plain_versions.join("1.manifest")))
            .unwrap();
        fs::hard_link(staging, &final_alias).unwrap();

        let wrapper_stage = dataset.join("wrapper-stage");
        fs::create_dir(&wrapper_stage).unwrap();
        fs::write(
            wrapper_stage.join("18446744073709551614.manifest"),
            b"other manifest",
        )
        .unwrap();
        assert!(fs::rename(wrapper_stage, dataset.join("_versions")).is_err());

        fs::remove_file(&lock).unwrap();
        drop(holder);
        waiter.try_lock().unwrap();
        assert_eq!(fs::read(&final_plain).unwrap(), b"complete manifest");
        drop(waiter);
        let next = File::create(alias_lock).unwrap();
        next.try_lock().unwrap();
        assert_eq!(fs::read(final_plain).unwrap(), b"complete manifest");
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[rstest]
    #[case::nfs(b"nfs4", false)]
    #[case::smb(b"cifs", false)]
    #[case::remote_fuse(b"fuse.rclone", false)]
    #[case::plan9(b"9p", false)]
    #[case::ext2(b"ext2", true)]
    #[case::ext3(b"ext3", true)]
    #[case::ext4(b"ext4", true)]
    fn test_local_mutation_mount_type(#[case] name: &[u8], #[case] supported: bool) {
        let actual = linux_supports_inode_lock(Ok(name.to_vec()), || {
            panic!("the mount driver name is sufficient")
        });
        assert_eq!(actual.unwrap(), Some(supported));
    }

    #[cfg(target_vendor = "apple")]
    #[rstest]
    #[case::nfs(2, false)]
    #[case::smb(23, false)]
    #[case::hfs(16, true)]
    #[case::apfs(25, true)]
    fn test_local_mutation_volume_tag(#[case] tag: u32, #[case] supported: bool) {
        assert_eq!(super::supports_volume_tag(tag), supported);
    }

    #[rstest]
    #[case::nfs("31", b"nfs4")]
    #[case::fuse("32", b"fuse.rclone")]
    #[case::local("310", b"ext4")]
    fn test_local_mutation_mount_id(#[case] id: &str, #[case] expected: &[u8]) {
        let mounts = b"310 1 8:1 / /data rw - ext4 /dev/sda rw\n\
                       31 310 0:1 / /data/\xff rw shared:7 - nfs4 host:/data rw\n\
                       32 310 0:2 / /data/mirror rw - fuse.rclone remote rw\n";
        let fdinfo = format!("pos:\t0\nmnt_id:\t{id}\nino:\t13\n");
        assert_eq!(linux_mount_type(&fdinfo, &mounts[..]).unwrap(), expected);
    }

    #[test]
    fn test_local_mutation_mount_outside_process_root() {
        assert_eq!(
            linux_mount_type("mnt_id:\t71\n", &b""[..])
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[rstest]
    #[case::missing_procfs(ErrorKind::NotFound)]
    #[case::denied_procfs(ErrorKind::PermissionDenied)]
    #[case::hidden_mount(ErrorKind::Unsupported)]
    fn test_local_mutation_unknown_driver(#[case] kind: ErrorKind) {
        // ext4 and 9p exporting an ext4 directory can return the same magic.
        let unidentified =
            linux_supports_inode_lock(Err(kind.into()), || Ok(EXT4_SUPER_MAGIC)).unwrap();
        assert_eq!(unidentified, None);
        let err = require_identified_tag_mount(unidentified).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Unsupported);
        assert!(
            err.to_string()
                .contains("local_tag_external_coordination=true")
        );
        assert_eq!(
            linux_supports_inode_lock(Err(kind.into()), || Ok(NFS_SUPER_MAGIC)).unwrap(),
            Some(false)
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn transient_mount_probe_failure_is_not_a_fallback() {
        let error = linux_supports_inode_lock(
            Err(std::io::Error::from_raw_os_error(nix::libc::EMFILE)),
            || panic!("probe I/O errors must not use filesystem magic"),
        )
        .unwrap_err();
        assert_eq!(error.raw_os_error(), Some(nix::libc::EMFILE));
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[rstest]
    #[case::tmpfs(TMPFS_MAGIC, true)]
    #[case::ramfs(FsType(0x8584_58f6_u32 as _), false)]
    fn test_local_mutation_rootfs(#[case] magic: FsType, #[case] supported: bool) {
        let result = linux_supports_inode_lock(Ok(b"rootfs".to_vec()), || Ok(magic));
        assert_eq!(result.unwrap(), Some(supported));
    }
}
