// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ffi::OsString;
use std::fs::File;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path};

use nix::dir::{Dir, Type};
use nix::errno::Errno;
use nix::fcntl::{self, OFlag};
use nix::sys::stat::Mode;

use super::EntryKind;

const DIR_FLAGS: OFlag = OFlag::O_RDONLY
    .union(OFlag::O_CLOEXEC)
    .union(OFlag::O_NOFOLLOW)
    .union(OFlag::O_DIRECTORY);

pub(super) fn open_root(path: &Path) -> io::Result<File> {
    Ok(fcntl::open(path, DIR_FLAGS, Mode::empty())?.into())
}

pub(super) fn open_relative(
    root: &File,
    path: &Path,
    directory: bool,
    _direct: bool,
) -> io::Result<File> {
    let flags = if directory {
        DIR_FLAGS
    } else {
        OFlag::O_RDONLY | OFlag::O_CLOEXEC | OFlag::O_NOFOLLOW | OFlag::O_NONBLOCK
    };
    #[cfg(target_os = "linux")]
    let flags = flags
        | if _direct {
            OFlag::O_DIRECT
        } else {
            OFlag::empty()
        };
    #[cfg(target_os = "linux")]
    {
        use nix::fcntl::{OpenHow, ResolveFlag, openat2};

        let how = OpenHow::new()
            .flags(flags)
            .resolve(ResolveFlag::RESOLVE_BENEATH | ResolveFlag::RESOLVE_NO_SYMLINKS);
        match openat2(root, path, how) {
            Ok(file) => return Ok(file.into()),
            Err(Errno::ENOSYS) => {} // Older kernels can still walk open directory descriptors.
            Err(error) => return Err(error.into()),
        }
    }
    #[cfg(target_vendor = "apple")]
    {
        let no_symlinks = OFlag::from_bits_retain(nix::libc::O_NOFOLLOW_ANY);
        match fcntl::openat(root, path, flags | no_symlinks, Mode::empty()) {
            Ok(file) => return Ok(file.into()),
            Err(Errno::EINVAL) => {} // Older Darwin kernels do not recognize O_NOFOLLOW_ANY.
            Err(error) => return Err(error.into()),
        }
    }

    let mut parents = path.components().peekable();
    let mut directory = root.try_clone()?;
    while let Some(component) = parents.next() {
        if component == Component::CurDir && parents.peek().is_none() {
            return Ok(fcntl::openat(&directory, ".", flags, Mode::empty())?.into());
        }
        let Component::Normal(name) = component else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected a relative object path",
            ));
        };
        if parents.peek().is_none() {
            return Ok(fcntl::openat(&directory, name, flags, Mode::empty())?.into());
        }
        directory = fcntl::openat(&directory, name, DIR_FLAGS, Mode::empty())?.into();
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        "empty relative object path",
    ))
}

pub(super) fn entries(directory: &File) -> io::Result<Vec<(OsString, EntryKind)>> {
    let mut dir = Dir::from_fd(directory.try_clone()?.into())?;
    dir.iter()
        .map(|entry| {
            let entry = entry?;
            let kind = match entry.file_type() {
                Some(Type::Directory) => EntryKind::Directory,
                Some(Type::File) => EntryKind::File,
                None => EntryKind::Unknown,
                _ => EntryKind::Other,
            };
            let name = std::ffi::OsStr::from_bytes(entry.file_name().to_bytes()).to_os_string();
            Ok((name, kind))
        })
        .collect()
}

pub(super) fn entry_was_replaced(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::NotFound || error.raw_os_error() == Some(Errno::ELOOP as i32)
}
