// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Optimized local I/Os

use std::collections::HashSet;
use std::fs::File;
use std::io::{ErrorKind, SeekFrom};
use std::ops::Range;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use std::os::fd::AsRawFd;
use std::sync::Arc;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use std::sync::atomic::{AtomicBool, Ordering};

// TODO: Clean up windows/unix stuff
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;

use crate::storage::{Error as StorageError, Path, Result as StorageResult};
use bytes::{Bytes, BytesMut};
use chrono::{DateTime, Utc};
use futures::future::BoxFuture;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_derive::async_trait;
use tokio::io::AsyncSeekExt;
use tokio::sync::OnceCell;
use tracing::instrument;

use crate::object_reader::stream_local_range;
use crate::object_writer::WriteResult;
use crate::storage::DEFAULT_LOCAL_IO_PARALLELISM;
use crate::traits::{ByteStream, Reader, Writer, buffer_length, checked_usize, range_length};
use crate::utils::tracking_store::IOTracker;

/// Convert a storage [`Path`] to a local filesystem path string.
pub fn to_local_path(path: &Path) -> String {
    if cfg!(windows) {
        path.to_string()
    } else {
        format!("/{path}")
    }
}

/// Convert a storage [`Path`] to a validated local [`std::path::PathBuf`].
#[doc(hidden)]
pub fn path_to_filesystem(path: &Path) -> Result<std::path::PathBuf> {
    let os_path = crate::storage::backend::object_store::to_path(path)?;
    object_store::local::LocalFileSystem::new()
        .path_to_filesystem(&os_path)
        .map_err(|e| Error::from(crate::storage::backend::object_store::from_error(e)))
}

/// `path` in the form to pass to `tempfile` on Windows.
///
/// `tempfile` calls the Win32 file APIs with paths as given, so a path of
/// MAX_PATH (260) characters or more only works there in the `\\?\` form,
/// which `std::fs` adds on its own (Stebalien/tempfile#444).
#[cfg(windows)]
pub(crate) fn tempfile_path(path: &std::path::Path) -> std::io::Result<std::path::PathBuf> {
    use std::ffi::OsString;
    use std::path::{Component, Prefix};

    let path = std::path::absolute(path)?;
    let mut components = path.components();
    let Some(Component::Prefix(prefix)) = components.next() else {
        return Ok(path);
    };
    let mut verbatim = OsString::from(r"\\?\");
    match prefix.kind() {
        Prefix::Disk(_) => verbatim.push(prefix.as_os_str()),
        Prefix::UNC(server, share) => {
            verbatim.push(r"UNC\");
            verbatim.push(server);
            verbatim.push(r"\");
            verbatim.push(share);
        }
        // Already verbatim, or a device path.
        _ => return Ok(path),
    }
    let mut verbatim = std::path::PathBuf::from(verbatim);
    verbatim.push(components.as_path());
    Ok(verbatim)
}

/// Create a local writer's parent directory and persist any newly created path components.
pub(crate) fn create_dir_all_durable(parent: &std::path::Path) -> std::io::Result<()> {
    #[cfg(unix)]
    let first_existing = parent.ancestors().find(|path| path.exists());

    std::fs::create_dir_all(parent)?;

    #[cfg(unix)]
    if let Some(first_existing) = first_existing.filter(|path| *path != parent) {
        let mut directory = parent;
        loop {
            File::open(directory)?.sync_all()?;
            if directory == first_existing {
                break;
            }
            directory = directory.parent().ok_or_else(|| {
                std::io::Error::other(format!(
                    "cannot find parent of newly created directory {}",
                    directory.display()
                ))
            })?;
        }
    }

    Ok(())
}

/// Recursively remove the directory at the given storage [`Path`].
pub fn remove_dir_all(path: &Path) -> Result<()> {
    std::fs::remove_dir_all(to_local_path(path)).map_err(|err| match err.kind() {
        ErrorKind::NotFound => Error::not_found(path.to_string()),
        _ => Error::from(err),
    })?;
    Ok(())
}

#[cfg(test)]
thread_local! { pub(crate) static PEAK_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

/// Remove eligible empty directories below `root` without following symbolic links.
pub(crate) fn remove_empty_dirs(
    root: &Path,
    retained_dirs: &HashSet<Path>,
    verified_dirs: &HashSet<Path>,
    unmodified_since: Option<DateTime<Utc>>,
) -> Result<()> {
    let root_path = std::path::PathBuf::from(to_local_path(root));
    let root_metadata = match std::fs::symlink_metadata(&root_path) {
        Ok(metadata) => metadata,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(Error::from(err)),
    };
    if !root_metadata.file_type().is_dir() {
        return Ok(());
    }
    let canonical_root = std::fs::canonicalize(&root_path)?;

    // First check the whole subtree for files or links. Only then prune in
    // postorder. Both passes retain one iterator per ancestor, even for wide trees.
    let mut first_error = None;
    'subtree: for entry in std::fs::read_dir(&root_path)? {
        let entry = entry?;
        for prune in [false, true] {
            let mut stack = Vec::<(std::fs::ReadDir, std::path::PathBuf, Path, bool)>::new();
            let mut next = Some((entry.path(), root.clone()));
            loop {
                if let Some((local_child, parent)) = next.take() {
                    let metadata = match std::fs::symlink_metadata(&local_child) {
                        Ok(metadata) if metadata.is_dir() => metadata,
                        Ok(_) => continue 'subtree,
                        Err(err) if err.kind() == ErrorKind::NotFound => continue,
                        Err(err) => return Err(err.into()),
                    };
                    let Some(name) = local_child.file_name().and_then(|name| name.to_str()) else {
                        continue;
                    };
                    let child = parent.join(name);
                    if retained_dirs.contains(&child) {
                        continue;
                    }
                    // Removing children changes the parent mtime. Capture eligibility on entry.
                    let is_old_enough = prune
                        && unmodified_since.is_none_or(|threshold| {
                            metadata
                                .modified()
                                .ok()
                                .map(DateTime::<Utc>::from)
                                .is_some_and(|modified| modified < threshold)
                        });
                    let entries = match std::fs::read_dir(&local_child) {
                        Ok(entries) => entries,
                        Err(err) if err.kind() == ErrorKind::NotFound => continue,
                        Err(err) => return Err(err.into()),
                    };
                    stack.push((entries, local_child, child, is_old_enough));
                    #[cfg(test)]
                    PEAK_DEPTH.set(PEAK_DEPTH.get().max(stack.len()));
                    continue;
                }
                let Some((entries, _, parent, _)) = stack.last_mut() else {
                    break;
                };
                if let Some(nested) = entries.next() {
                    next = Some((nested?.path(), parent.clone()));
                    continue;
                }
                let (_, local_dir, storage_dir, is_old_enough) = stack.pop().unwrap();
                if !prune {
                    continue;
                }
                match std::fs::symlink_metadata(&local_dir) {
                    Ok(metadata) if metadata.file_type().is_dir() => {}
                    Ok(_) => continue,
                    Err(err) if err.kind() == ErrorKind::NotFound => continue,
                    Err(err) => {
                        first_error.get_or_insert_with(|| Error::from(err));
                        continue;
                    }
                }
                let is_verified = verified_dirs.contains(&storage_dir);
                if !is_verified && !is_old_enough {
                    continue;
                }

                // Canonicalization rejects any directory reached through a symlink outside the supplied
                // root. Removing the canonical path also avoids trusting prefixes returned by an object
                // store listing.
                let canonical_dir = match std::fs::canonicalize(&local_dir) {
                    Ok(path) if path != canonical_root && path.starts_with(&canonical_root) => path,
                    Ok(_) => continue,
                    Err(err) if err.kind() == ErrorKind::NotFound => continue,
                    Err(err) => {
                        first_error.get_or_insert_with(|| Error::from(err));
                        continue;
                    }
                };
                if let Err(err) = std::fs::remove_dir(canonical_dir)
                    && !matches!(
                        err.kind(),
                        ErrorKind::NotFound | ErrorKind::DirectoryNotEmpty
                    )
                {
                    first_error.get_or_insert_with(|| Error::from(err));
                }
            }
        }
    }
    if let Some(error) = first_error {
        Err(error)
    } else {
        Ok(())
    }
}

/// Copy a file from one location to another, supporting cross-filesystem copies.
///
/// Unlike hard links, this function works across filesystem boundaries.
pub fn copy_file(from: &Path, to: &Path) -> Result<()> {
    let from_path = to_local_path(from);
    let to_path = to_local_path(to);

    // Ensure the parent directory exists
    if let Some(parent) = std::path::Path::new(&to_path).parent() {
        std::fs::create_dir_all(parent).map_err(Error::from)?;
    }

    std::fs::copy(&from_path, &to_path).map_err(|err| match err.kind() {
        ErrorKind::NotFound => Error::not_found(from.to_string()),
        _ => Error::from(err),
    })?;
    Ok(())
}

/// Await a filesystem operation running on a blocking thread, flattening the
/// join and IO errors into a single `object_store` error.
///
/// Deliberately not written as `handle.await?` at the call sites: a `JoinError`
/// means the operation panicked, and short-circuiting on it would skip the
/// caller's metrics recording for exactly the failure worth counting.
pub(crate) async fn join_local_io<T>(
    handle: tokio::task::JoinHandle<std::io::Result<T>>,
) -> StorageResult<T> {
    match handle.await {
        Ok(result) => result.map_err(|err| StorageError::Generic {
            store: "LocalFileSystem",
            source: err.into(),
        }),
        Err(err) => Err(StorageError::Generic {
            store: "LocalFileSystem",
            source: Box::new(err),
        }),
    }
}

/// Try a page-cache read with `RWF_NOWAIT`. The blocking path handles cache
/// misses, short reads and errors.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) fn read_cached(
    file: &File,
    offset: u64,
    len: usize,
    nowait_unsupported: &AtomicBool,
) -> Option<Bytes> {
    if nowait_unsupported.load(Ordering::Relaxed) {
        return None;
    }

    let mut buf = BytesMut::with_capacity(len);
    let mut filled = 0;
    while filled < len {
        let position = libc::c_long::try_from(offset + filled as u64).ok()?;
        let iov = libc::iovec {
            iov_base: buf.spare_capacity_mut()[filled..].as_mut_ptr().cast(),
            iov_len: len - filled,
        };
        // Call the kernel directly to avoid a dependency on glibc 2.26.
        // The 64-bit Linux ABI takes the entire offset in pos_l and ignores pos_h.
        let iov_count: libc::c_long = 1;
        let pos_high: libc::c_long = 0;
        // SAFETY: the descriptor remains open and the iovec points into the
        // buffer's spare capacity for the duration of the call.
        let read = unsafe {
            libc::syscall(
                libc::SYS_preadv2,
                libc::c_long::from(file.as_raw_fd()),
                std::ptr::from_ref(&iov),
                iov_count,
                position,
                pos_high,
                libc::c_long::from(libc::RWF_NOWAIT),
            )
        };
        if read <= 0 {
            if read < 0
                && matches!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::ENOSYS | libc::EOPNOTSUPP | libc::EINVAL)
                )
            {
                nowait_unsupported.store(true, Ordering::Relaxed);
            }
            return None;
        }
        filled += read as usize;
    }
    // SAFETY: the kernel initialized the entire requested range.
    unsafe { buf.set_len(len) };
    Some(buf.freeze())
}

/// Object reader for local file system.
#[derive(Debug)]
pub struct LocalObjectReader {
    /// File handler.
    file: Arc<File>,

    /// Fie path.
    path: Path,

    /// Known size of the file. This is either passed in on construction or
    /// cached on the first metadata call.
    size: OnceCell<u64>,

    /// Block size, in bytes.
    block_size: usize,
    io_parallelism: usize,

    /// Shared with outstanding reads so later polls can skip the probe once
    /// the kernel or filesystem has rejected `RWF_NOWAIT`.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    nowait_unsupported: Arc<AtomicBool>,

    /// IO tracker for monitoring read operations.
    io_tracker: Arc<IOTracker>,
}

impl DeepSizeOf for LocalObjectReader {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // Skipping `file` as it should just be a file handle
        self.path.as_ref().deep_size_of_children(context)
    }
}

impl LocalObjectReader {
    pub async fn open_local_path(
        path: impl AsRef<std::path::Path>,
        block_size: usize,
        known_size: Option<usize>,
    ) -> Result<Box<dyn Reader>> {
        let path = path.as_ref().to_owned();
        let storage_path = Path::from_filesystem_path(&path)?;
        Self::open(&storage_path, block_size, known_size).await
    }

    /// Open a local object reader, with default prefetch size.
    ///
    /// For backward compatibility with existing code that doesn't need tracking.
    #[instrument(level = "debug")]
    pub async fn open(
        path: &Path,
        block_size: usize,
        known_size: Option<usize>,
    ) -> Result<Box<dyn Reader>> {
        Self::open_with_tracker(
            path,
            block_size,
            known_size.map(|size| size as u64),
            Default::default(),
            DEFAULT_LOCAL_IO_PARALLELISM,
            None,
        )
        .await
    }

    /// Open a local object reader with optional IO tracking.
    #[instrument(level = "debug")]
    pub(crate) async fn open_with_tracker(
        path: &Path,
        block_size: usize,
        known_size: Option<u64>,
        io_tracker: Arc<IOTracker>,
        io_parallelism: usize,
        expected_etag: Option<&str>,
    ) -> Result<Box<dyn Reader>> {
        let local_path = to_local_path(path);
        Self::open_at_local_path_with_tracker(
            path,
            std::path::Path::new(local_path.as_str()),
            block_size,
            known_size,
            io_tracker,
            io_parallelism,
            expected_etag,
        )
        .await
    }

    /// Open a local object reader from an explicit physical path while keeping
    /// `storage_path` as the logical path exposed by the returned reader.
    #[allow(clippy::too_many_arguments)]
    #[instrument(level = "debug", skip(local_fs_path, io_tracker))]
    pub(crate) async fn open_at_local_path_with_tracker(
        storage_path: &Path,
        local_fs_path: &std::path::Path,
        block_size: usize,
        known_size: Option<u64>,
        io_tracker: Arc<IOTracker>,
        io_parallelism: usize,
        expected_etag: Option<&str>,
    ) -> Result<Box<dyn Reader>> {
        let storage_path = storage_path.clone();
        let local_fs_path = local_fs_path.to_path_buf();
        let expected_etag = expected_etag.map(str::to_owned);
        tokio::task::spawn_blocking(move || {
            let file = File::open(&local_fs_path).map_err(|e| match e.kind() {
                ErrorKind::NotFound => Error::not_found(storage_path.to_string()),
                _ => e.into(),
            })?;
            if let Some(expected_etag) = expected_etag {
                let metadata = file.metadata()?;
                let etag = crate::object_writer::get_etag(&metadata);
                // Accept bare local tokens from older metadata as well as quoted ETags.
                let bare_etag = etag
                    .strip_prefix('"')
                    .and_then(|tag| tag.strip_suffix('"'))
                    .unwrap_or(&etag);
                if Some(metadata.len()) != known_size
                    || (etag != expected_etag && bare_etag != expected_etag)
                {
                    return Err(StorageError::Precondition {
                        path: storage_path.to_string(),
                        source: "local object generation changed before read".into(),
                    }
                    .into());
                }
            }
            let size = OnceCell::new_with(known_size);
            Ok(Box::new(Self {
                file: Arc::new(file),
                block_size,
                io_parallelism,
                #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
                nowait_unsupported: Arc::default(),
                size,
                path: storage_path,
                io_tracker,
            }) as Box<dyn Reader>)
        })
        .await?
    }

    fn stream_chunk_size(&self) -> usize {
        // Each chunk schedules a blocking read. Amortize that cost for small block hints.
        self.block_size.max(64 * 1024)
    }

    fn get_range_u64_inner(
        &self,
        range: Range<u64>,
        #[allow(unused_variables)] probe_cache: bool,
    ) -> BoxFuture<'static, StorageResult<Bytes>> {
        let file = self.file.clone();
        let io_tracker = self.io_tracker.clone();
        let path = self.path.clone();
        let offset = range.start;
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let nowait_unsupported = self.nowait_unsupported.clone();

        Box::pin(async move {
            let len = buffer_length(&range)?;
            let metrics = io_tracker.begin_io("get");
            // Serve cache hits inline to avoid the blocking-pool handoff unless
            // the caller already probed `try_get_range_sync` and observed a miss.
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            let cached = if probe_cache {
                read_cached(&file, offset, len, &nowait_unsupported)
            } else {
                None
            };
            #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
            let cached = None;
            let result = match cached {
                Some(bytes) => Ok(bytes),
                None => {
                    join_local_io(tokio::task::spawn_blocking(move || {
                        let mut buf = BytesMut::with_capacity(len);
                        // Safety: `buf` is set with appropriate capacity above. It is
                        // written to below and we check all data is initialized at that point.
                        unsafe { buf.set_len(len) };
                        #[cfg(unix)]
                        file.read_exact_at(buf.as_mut(), offset)?;
                        #[cfg(windows)]
                        read_exact_at(file, buf.as_mut(), offset)?;

                        Ok(buf.freeze())
                    }))
                    .await
                }
            };

            metrics.record(&result, len as u64);
            if result.is_ok() {
                io_tracker.record_read_ref("get_range", &path, len as u64, Some(range));
            }

            result
        })
    }
}

impl Reader for LocalObjectReader {
    fn path(&self) -> &Path {
        &self.path
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn io_parallelism(&self) -> usize {
        self.io_parallelism
    }

    /// Returns the file size.
    fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
        Box::pin(async move { checked_usize(self.size_u64().await?) })
    }

    fn size_u64(&self) -> BoxFuture<'_, StorageResult<u64>> {
        Box::pin(async move {
            let file = self.file.clone();
            self.size
                .get_or_try_init(|| async move {
                    // The metadata lookup is this reader's equivalent of the HEAD
                    // request a cloud reader makes to learn the object size.
                    let metrics = self.io_tracker.begin_io("head");
                    let result =
                        join_local_io(tokio::task::spawn_blocking(move || file.metadata())).await;
                    metrics.record(&result, 0);
                    Ok(result?.len())
                })
                .await
                .cloned()
        })
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn try_get_range_sync(&self, range: Range<u64>) -> Option<StorageResult<Bytes>> {
        let len = match buffer_length(&range) {
            Ok(len) => len,
            Err(err) => return Some(Err(err)),
        };
        let metrics = self.io_tracker.begin_io("get");
        let bytes = read_cached(&self.file, range.start, len, &self.nowait_unsupported)?;
        let result = Ok(bytes);
        metrics.record(&result, len as u64);
        self.io_tracker
            .record_read_ref("get_range", &self.path, len as u64, Some(range));
        Some(result)
    }

    /// Reads a range of data.
    fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
        self.get_range_u64(range.start as u64..range.end as u64)
    }

    #[instrument(level = "debug", skip(self))]
    fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, StorageResult<Bytes>> {
        self.get_range_u64_inner(range, true)
    }

    #[instrument(level = "debug", skip(self))]
    fn get_range_after_sync_miss_u64(
        &self,
        range: Range<u64>,
    ) -> BoxFuture<'static, StorageResult<Bytes>> {
        self.get_range_u64_inner(range, false)
    }

    #[instrument(level = "debug", skip(self))]
    fn get_range_with_stats_after_sync_miss_u64(
        &self,
        range: Range<u64>,
        _stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> BoxFuture<'static, StorageResult<Bytes>> {
        self.get_range_u64_inner(range, false)
    }

    /// Reads the entire file.
    #[instrument(level = "debug", skip(self))]
    fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
        Box::pin(async move {
            let file = self.file.clone();
            let io_tracker = self.io_tracker.clone();
            let path = self.path.clone();

            let metrics = io_tracker.begin_io("get");
            let result = join_local_io(tokio::task::spawn_blocking(move || {
                // Read from offset 0 positionally. The file cursor is shared by
                // every read through this handle (and positional reads move it
                // on Windows), so `read_to_end` would start wherever an earlier
                // read left it.
                let len = usize::try_from(file.metadata()?.len()).map_err(std::io::Error::other)?;
                let mut buf = vec![0; len];
                #[cfg(unix)]
                file.read_exact_at(&mut buf, 0)?;
                #[cfg(windows)]
                read_exact_at(file, &mut buf, 0)?;
                Ok(Bytes::from(buf))
            }))
            .await;

            let num_bytes = result.as_ref().map_or(0, |bytes| bytes.len() as u64);
            metrics.record(&result, num_bytes);
            if let Ok(bytes) = &result {
                io_tracker.record_read("get_all", path, bytes.len() as u64, None);
            }

            result
        })
    }

    fn get_stream(&self) -> BoxFuture<'_, StorageResult<ByteStream>> {
        Box::pin(async move {
            let size = self.size_u64().await?;
            Ok(stream_local_range(
                self.file.clone(),
                self.path.clone(),
                self.io_tracker.clone(),
                0..size,
                self.stream_chunk_size(),
            ))
        })
    }

    fn get_range_stream(&self, range: Range<usize>) -> BoxFuture<'_, StorageResult<ByteStream>> {
        self.get_range_stream_u64(range.start as u64..range.end as u64)
    }

    fn get_range_stream_u64(&self, range: Range<u64>) -> BoxFuture<'_, StorageResult<ByteStream>> {
        let file = self.file.clone();
        let path = self.path.clone();
        let io_tracker = self.io_tracker.clone();
        let chunk_size = self.stream_chunk_size();
        Box::pin(async move {
            range_length(&range)?;
            Ok(stream_local_range(
                file, path, io_tracker, range, chunk_size,
            ))
        })
    }
}

#[cfg(windows)]
pub(crate) fn read_exact_at(
    file: Arc<File>,
    mut buf: &mut [u8],
    mut offset: u64,
) -> std::io::Result<()> {
    let expected_len = buf.len();
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => break,
            Ok(n) => {
                let tmp = buf;
                buf = &mut tmp[n..];
                offset += n as u64;
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    if !buf.is_empty() {
        Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "failed to fill whole buffer. Expected {} bytes, got {}",
                expected_len, offset
            ),
        ))
    } else {
        Ok(())
    }
}

#[async_trait]
impl Writer for tokio::fs::File {
    async fn tell(&mut self) -> Result<usize> {
        Ok(checked_usize(self.seek(SeekFrom::Current(0)).await?)?)
    }

    async fn shutdown(&mut self) -> Result<WriteResult> {
        let size = checked_usize(self.seek(SeekFrom::Current(0)).await?)?;
        tokio::io::AsyncWriteExt::shutdown(self).await?;
        Ok(WriteResult { size, e_tag: None })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::Storage;
    use futures::TryStreamExt;
    use rstest::rstest;

    #[rstest]
    #[case::default(Storage::local(), 64 * 1024)]
    #[case::above_floor(Storage::local().with_block_size(128 * 1024), 128 * 1024)]
    #[tokio::test]
    async fn test_stream_chunk_size(#[case] store: Storage, #[case] chunk_size: usize) {
        let file = tempfile::NamedTempFile::new().unwrap();
        let data: Vec<_> = (0..chunk_size + 3).map(|i| (i % 251) as u8).collect();
        std::fs::write(file.path(), &data).unwrap();
        let path = Path::from_filesystem_path(file.path()).unwrap();
        let reader = store.open(&path).await.unwrap();
        assert_eq!(reader.block_size(), store.block_size());

        // Leave a three-byte tail for the whole file and a one-byte tail for the range.
        let whole = reader.get_stream().await.unwrap();
        let range = reader
            .get_range_stream_u64(1..(data.len() - 1) as u64)
            .await
            .unwrap();
        assert_eq!(store.io_stats_snapshot().read_iops, 0);

        for (mut stream, bytes) in [(whole, &data[..]), (range, &data[1..data.len() - 1])] {
            for expected in bytes.chunks(chunk_size) {
                let before = store.io_stats_snapshot().read_iops;
                let chunk = stream.try_next().await.unwrap().unwrap();
                assert_eq!(chunk.len(), expected.len());
                assert_eq!(chunk.as_ref(), expected);
                assert_eq!(store.io_stats_snapshot().read_iops, before + 1);
            }
            assert!(stream.try_next().await.unwrap().is_none());
        }
    }

    #[tokio::test]
    async fn test_get_range_cached_and_eof() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("data.bin");
        let mut data: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&file_path, &data).unwrap();
        let (store, path) = Storage::from_uri(file_path.to_str().unwrap())
            .await
            .unwrap();
        let reader = store.open(&path).await.unwrap();

        // Rewrite the open file after creating the future. Even a warm-cache
        // read must observe the bytes present when the future is polled.
        let range = 1000..150_000;
        let read = reader.get_range_u64(range.start as u64..range.end as u64);
        data[range.start] ^= 0xff;
        std::fs::write(&file_path, &data).unwrap();
        let bytes = read.await.unwrap();
        assert_eq!(bytes[0], data[range.start], "range read ran before polling");
        assert_eq!(bytes.as_ref(), &data[range]);
        assert!(reader.get_range_u64(1000..1000).await.unwrap().is_empty());

        let err = reader.get_range_u64(199_000..300_000).await.unwrap_err();
        let StorageError::Generic { store, source } = err else {
            panic!("expected a local filesystem error, got {err:?}");
        };
        assert_eq!(store, "LocalFileSystem");
        assert_eq!(
            source.downcast_ref::<std::io::Error>().unwrap().kind(),
            ErrorKind::UnexpectedEof
        );
    }

    #[tokio::test]
    async fn test_get_all_reads_whole_file_on_every_call() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("data.bin");
        let data: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&file_path, &data).unwrap();
        let (store, path) = Storage::from_uri(file_path.to_str().unwrap())
            .await
            .unwrap();
        let reader = store.open(&path).await.unwrap();

        assert_eq!(reader.get_all().await.unwrap().as_ref(), data.as_slice());
        assert_eq!(reader.get_all().await.unwrap().as_ref(), data.as_slice());
        assert_eq!(
            reader.get_range_u64(100..200).await.unwrap().as_ref(),
            &data[100..200]
        );
        assert_eq!(reader.get_all().await.unwrap().as_ref(), data.as_slice());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_get_range_above_4_gib() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let offset = (1u64 << 32) + 17;
        file.as_file().write_all_at(b"low", 17).unwrap();
        file.as_file().write_all_at(b"high", offset).unwrap();
        let (store, path) = Storage::from_uri(file.path().to_str().unwrap())
            .await
            .unwrap();
        let reader = store.open(&path).await.unwrap();

        assert_eq!(
            reader
                .get_range_u64(offset..offset + 4)
                .await
                .unwrap()
                .as_ref(),
            b"high"
        );
    }
}
