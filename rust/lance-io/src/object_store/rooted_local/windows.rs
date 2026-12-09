// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io;
use std::mem::{offset_of, size_of, size_of_val};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle};
use std::path::Path;
use std::ptr::{null, null_mut};

use windows_sys::Wdk::Foundation::OBJECT_ATTRIBUTES;
use windows_sys::Wdk::Storage::FileSystem::{
    FILE_DIRECTORY_FILE, FILE_OPEN, FILE_SYNCHRONOUS_IO_NONALERT, NtCreateFile,
};
use windows_sys::Win32::Foundation::{
    ERROR_NO_MORE_FILES, GENERIC_READ, INVALID_HANDLE_VALUE, OBJ_CASE_INSENSITIVE,
    OBJ_DONT_REPARSE, RtlNtStatusToDosError, STATUS_REPARSE_POINT_ENCOUNTERED, UNICODE_STRING,
};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS,
    FILE_FLAG_OPEN_REPARSE_POINT, FILE_FULL_DIR_INFO, FILE_GENERIC_READ, FILE_SHARE_DELETE,
    FILE_SHARE_READ, FILE_SHARE_WRITE, FileFullDirectoryInfo, GetFileInformationByHandleEx,
    ReOpenFile,
};
use windows_sys::Win32::System::IO::IO_STATUS_BLOCK;

use super::EntryKind;

const SHARE: u32 = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

pub(super) fn open_root(path: &Path) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .share_mode(SHARE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_dir() || metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "table root must be a directory without a reparse point",
        ));
    }
    Ok(file)
}

pub(super) fn open_relative(
    root: &File,
    path: &Path,
    directory: bool,
    _direct: bool,
) -> io::Result<File> {
    if path == Path::new(".") {
        // A fresh handle keeps concurrent directory cursors independent.
        // SAFETY: root is a live directory handle owned by the caller.
        let reopened = unsafe {
            ReOpenFile(
                root.as_raw_handle(),
                GENERIC_READ,
                SHARE,
                FILE_FLAG_BACKUP_SEMANTICS,
            )
        };
        if reopened == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: ReOpenFile returned a fresh handle and transfers its ownership.
        return Ok(unsafe { File::from_raw_handle(reopened) });
    }
    let mut name: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .map(|unit| {
            if unit == b'/' as u16 {
                b'\\' as u16
            } else {
                unit
            }
        })
        .collect();
    let name_bytes = u16::try_from(size_of_val(name.as_slice())).map_err(io::Error::other)?;
    let mut name = UNICODE_STRING {
        Length: name_bytes,
        MaximumLength: name_bytes,
        Buffer: name.as_mut_ptr(),
    };
    let attributes = OBJECT_ATTRIBUTES {
        Length: size_of::<OBJECT_ATTRIBUTES>() as u32,
        RootDirectory: root.as_raw_handle(),
        ObjectName: &mut name,
        Attributes: OBJ_DONT_REPARSE | OBJ_CASE_INSENSITIVE,
        SecurityDescriptor: null_mut(),
        SecurityQualityOfService: null_mut(),
    };
    let mut status_block = IO_STATUS_BLOCK::default();
    let mut file = null_mut();
    let options = FILE_SYNCHRONOUS_IO_NONALERT | if directory { FILE_DIRECTORY_FILE } else { 0 };
    // SAFETY: the name and attribute buffers remain valid during this
    // synchronous call. The kernel resolves every component from root and
    // refuses reparse points because OBJ_DONT_REPARSE is set.
    let status = unsafe {
        NtCreateFile(
            &mut file,
            FILE_GENERIC_READ,
            &attributes,
            &mut status_block,
            null(),
            0,
            SHARE,
            FILE_OPEN,
            options,
            null(),
            0,
        )
    };
    if status == STATUS_REPARSE_POINT_ENCOUNTERED {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "local object path contains a reparse point",
        ));
    }
    if status < 0 {
        // SAFETY: this function converts an NT status value to a Win32 error code.
        return Err(io::Error::from_raw_os_error(
            unsafe { RtlNtStatusToDosError(status) } as i32,
        ));
    }
    // SAFETY: NtCreateFile returned a fresh owned handle on success.
    Ok(unsafe { File::from_raw_handle(file) })
}

pub(super) fn entries(directory: File) -> io::Result<Vec<(OsString, EntryKind)>> {
    let mut result = Vec::new();
    // FILE_FULL_DIR_INFO starts at an aligned offset in each batch.
    let mut buffer = [0u64; 4096];
    let size = size_of_val(&buffer);
    let mut record = buffer.as_mut_ptr().cast::<u8>();
    loop {
        // SAFETY: directory is a live handle and buffer is writable for size bytes.
        let read = unsafe {
            GetFileInformationByHandleEx(
                directory.as_raw_handle(),
                FileFullDirectoryInfo,
                record.cast(),
                size as u32,
            )
        };
        if read == 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() == Some(ERROR_NO_MORE_FILES as i32) {
                return Ok(result);
            }
            return Err(error);
        }
        let mut offset = 0;
        loop {
            if offset + size_of::<FILE_FULL_DIR_INFO>() > size {
                return Err(io::Error::other("invalid directory record offset"));
            }
            // SAFETY: the bounds check covers the fixed record. Unaligned
            // access avoids relying on the stride returned by the filesystem.
            let info = unsafe {
                record
                    .add(offset)
                    .cast::<FILE_FULL_DIR_INFO>()
                    .read_unaligned()
            };
            let name_offset = offset + offset_of!(FILE_FULL_DIR_INFO, FileName);
            let name_bytes = info.FileNameLength as usize;
            if !name_bytes.is_multiple_of(2) || name_offset + name_bytes > size {
                return Err(io::Error::other("invalid directory entry name length"));
            }
            // SAFETY: the name has been bounds-checked and starts on an even
            // offset in the API's aligned UTF-16 directory entries.
            let name = unsafe {
                std::slice::from_raw_parts(record.add(name_offset).cast::<u16>(), name_bytes / 2)
            };
            let kind = if info.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                EntryKind::Other
            } else if info.FileAttributes & FILE_ATTRIBUTE_DIRECTORY != 0 {
                EntryKind::Directory
            } else {
                EntryKind::File
            };
            result.push((OsString::from_wide(name), kind));
            if info.NextEntryOffset == 0 {
                break;
            }
            let stride = info.NextEntryOffset as usize;
            if stride < name_offset - offset + name_bytes
                || !stride.is_multiple_of(2)
                || stride > size - offset
            {
                return Err(io::Error::other("invalid directory entry size"));
            }
            offset += stride;
        }
        record = buffer.as_mut_ptr().cast();
    }
}

pub(super) fn entry_was_replaced(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::NotFound
}
