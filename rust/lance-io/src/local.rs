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

use bytes::{Bytes, BytesMut};
use chrono::{DateTime, Utc};
use futures::{FutureExt, StreamExt, future::BoxFuture};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_derive::async_trait;
use object_store::path::Path;
use tokio::io::AsyncSeekExt;
use tokio::sync::OnceCell;
use tracing::instrument;

use crate::object_reader::stream_local_range;
use crate::object_store::DEFAULT_LOCAL_IO_PARALLELISM;
use crate::object_writer::WriteResult;
use crate::traits::{ByteStream, Reader, Writer, buffer_length, checked_usize, range_length};
use crate::utils::tracking_store::IOTracker;

/// Convert an [`object_store::path::Path`] to a [`std::path::Path`].
pub fn to_local_path(path: &Path) -> String {
    if cfg!(windows) {
        path.to_string()
    } else {
        format!("/{path}")
    }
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

/// Recursively remove a directory, specified by [`object_store::path::Path`].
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
                let (_, local_dir, object_store_dir, is_old_enough) = stack.pop().unwrap();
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
                let is_verified = verified_dirs.contains(&object_store_dir);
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
) -> object_store::Result<T> {
    match handle.await {
        Ok(result) => result.map_err(|err| object_store::Error::Generic {
            store: "LocalFileSystem",
            source: err.into(),
        }),
        Err(err) => Err(err.into()),
    }
}

pub(crate) mod resources;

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
    memory_pool: Option<Arc<dyn lance_core::utils::memory::MemoryReserver>>,
    /// File handler.
    file: Arc<resources::LocalFile>,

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
        let object_store_path = Path::from_filesystem_path(&path)?;
        Self::open(&object_store_path, block_size, known_size).await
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
        let path = path.clone();
        let local_path = to_local_path(&path);
        let expected_etag = expected_etag.map(str::to_owned);
        tokio::task::spawn_blocking(move || {
            let file = File::open(&local_path).map_err(|e| match e.kind() {
                ErrorKind::NotFound => Error::not_found(path.to_string()),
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
                    return Err(object_store::Error::Precondition {
                        path: path.to_string(),
                        source: "local object generation changed before read".into(),
                    }
                    .into());
                }
            }
            let size = OnceCell::new_with(known_size);
            Ok(Box::new(Self {
                memory_pool: None,
                file: Arc::new(resources::LocalFile {
                    file: Arc::new(file),
                    _control: None,
                }),
                block_size,
                io_parallelism,
                #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
                nowait_unsupported: Arc::default(),
                size,
                path,
                io_tracker,
            }) as Box<dyn Reader>)
        })
        .await?
    }
}

impl LocalObjectReader {
    #[allow(deprecated)]
    fn get_range_u64_inner(
        &self,
        range: Range<u64>,
        #[allow(unused_variables)] probe_cache: bool,
    ) -> BoxFuture<'static, object_store::Result<Bytes>> {
        if self.memory_pool.is_some() {
            return match usize::try_from(range.end) {
                Ok(end) => self.get_range(range.start as usize..end),
                Err(_) => futures::future::ready(Err(object_store::Error::Generic {
                    store: "LocalFileSystem",
                    source: Box::new(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "local read range exceeds usize",
                    )),
                }))
                .boxed(),
            };
        }
        let file = self.file.clone();
        let io_tracker = self.io_tracker.clone();
        let path = self.path.clone();
        let offset = range.start;
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let nowait_unsupported = self.nowait_unsupported.clone();

        Box::pin(async move {
            let len = buffer_length(&range)?;
            let metrics = io_tracker.begin_io("get");
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            let cached = if probe_cache {
                read_cached(&file.file, offset, len, &nowait_unsupported)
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
                        file.file.read_exact_at(buf.as_mut(), offset)?;
                        #[cfg(windows)]
                        read_exact_at(file.file.clone(), buf.as_mut(), offset)?;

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
    fn memory_reserver(&self) -> Option<Arc<dyn lance_core::utils::memory::MemoryReserver>> {
        self.memory_pool.clone()
    }

    fn configure_memory_reserver(
        &mut self,
        pool: Arc<dyn lance_core::utils::memory::MemoryReserver>,
    ) -> Result<()> {
        if self.memory_pool.is_some() {
            return Err(Error::invalid_input(
                "local reader memory reserver is already configured",
            ));
        }
        self.memory_pool = Some(pool);
        Ok(())
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn io_parallelism(&self) -> usize {
        self.io_parallelism
    }

    fn size_u64(&self) -> BoxFuture<'_, object_store::Result<u64>> {
        Box::pin(async move {
            let file = self.file.clone();
            self.size
                .get_or_try_init(|| async move {
                    let metrics = self.io_tracker.begin_io("head");
                    let result = if let Some(pool) = &self.memory_pool {
                        lance_core::utils::tokio::io_task_with_resources(
                            pool.clone(),
                            "local file metadata",
                            move || file.file.metadata(),
                        )?
                        .await?
                        .map_err(|source| object_store::Error::Generic {
                            store: "LocalFileSystem",
                            source: Box::new(source),
                        })
                    } else {
                        join_local_io(tokio::task::spawn_blocking(move || file.file.metadata()))
                            .await
                    };
                    metrics.record(&result, 0);
                    Ok(result?.len())
                })
                .await
                .cloned()
        })
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn try_get_range_sync(&self, range: Range<u64>) -> Option<object_store::Result<Bytes>> {
        // A resource-aware reader must charge the returned buffer. Let the
        // caller fall back to the asynchronous path, which reserves the read
        // even when the page cache can serve it.
        if self.memory_pool.is_some() {
            return None;
        }
        let len = match buffer_length(&range) {
            Ok(len) => len,
            Err(err) => return Some(Err(err)),
        };
        let offset = range.start;
        let metrics = self.io_tracker.begin_io("get");
        let bytes = read_cached(&self.file.file, offset, len, &self.nowait_unsupported)?;
        let result = Ok(bytes);
        metrics.record(&result, len as u64);
        self.io_tracker
            .record_read_ref("get_range", &self.path, len as u64, Some(range));
        Some(result)
    }

    /// Returns the file size.
    fn size(&self) -> BoxFuture<'_, object_store::Result<usize>> {
        Box::pin(async move { checked_usize(self.size_u64().await?) })
    }

    /// Reads a range of data.
    #[instrument(level = "debug", skip(self))]
    fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, object_store::Result<Bytes>> {
        if let Some(pool) = &self.memory_pool {
            return Self::read_with_resources(
                self.file.clone(),
                self.path.clone(),
                self.io_tracker.clone(),
                pool.clone(),
                range,
            );
        }
        let file = self.file.clone();
        let io_tracker = self.io_tracker.clone();
        let path = self.path.clone();
        let num_bytes = range.len() as u64;
        let range_u64 = (range.start as u64)..(range.end as u64);
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let nowait_unsupported = self.nowait_unsupported.clone();

        Box::pin(async move {
            let metrics = io_tracker.begin_io("get");
            // Serve cache hits inline to avoid the blocking-pool handoff.
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            let cached = read_cached(
                &file.file,
                range.start as u64,
                range.len(),
                &nowait_unsupported,
            );
            #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
            let cached = None;
            let result = match cached {
                Some(bytes) => Ok(bytes),
                None => {
                    join_local_io(tokio::task::spawn_blocking(move || {
                        let mut buf = BytesMut::with_capacity(range.len());
                        // Safety: `buf` is set with appropriate capacity above. It is
                        // written to below and we check all data is initialized at that point.
                        unsafe { buf.set_len(range.len()) };
                        #[cfg(unix)]
                        file.file.read_exact_at(buf.as_mut(), range.start as u64)?;
                        #[cfg(windows)]
                        read_exact_at(file.file.clone(), buf.as_mut(), range.start as u64)?;

                        Ok(buf.freeze())
                    }))
                    .await
                }
            };

            metrics.record(&result, num_bytes);
            if result.is_ok() {
                io_tracker.record_read("get_range", path, num_bytes, Some(range_u64));
            }

            result
        })
    }

    #[instrument(level = "debug", skip(self))]
    fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, object_store::Result<Bytes>> {
        self.get_range_u64_inner(range, true)
    }

    #[instrument(level = "debug", skip(self))]
    fn get_range_after_sync_miss_u64(
        &self,
        range: Range<u64>,
    ) -> BoxFuture<'static, object_store::Result<Bytes>> {
        self.get_range_u64_inner(range, false)
    }

    #[instrument(level = "debug", skip(self))]
    fn get_range_with_stats_after_sync_miss_u64(
        &self,
        range: Range<u64>,
        _stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> BoxFuture<'static, object_store::Result<Bytes>> {
        self.get_range_u64_inner(range, false)
    }

    /// Reads the entire file.
    #[allow(deprecated)]
    #[instrument(level = "debug", skip(self))]
    fn get_all(&self) -> BoxFuture<'_, object_store::Result<Bytes>> {
        if self.memory_pool.is_some() {
            return Box::pin(async move {
                let size = self.size().await?;
                self.get_range(0..size).await
            });
        }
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
                let len = usize::try_from(file.file.metadata()?.len()).map_err(std::io::Error::other)?;
                let mut buf = vec![0; len];
                resources::read_exact(file.file.clone(), &mut buf, 0)?;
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

    fn get_stream(&self) -> BoxFuture<'_, object_store::Result<ByteStream>> {
        Box::pin(async move {
            let size = self.size_u64().await?;
            if self.memory_pool.is_some() {
                let size = usize::try_from(size).map_err(|_| object_store::Error::Generic {
                    store: "LocalFileSystem",
                    source: Box::new(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "local file size exceeds usize",
                    )),
                })?;
                return Ok(self.stream_with_resources(0..size));
            }
            Ok(stream_local_range(
                self.file.file.clone(),
                self.path.clone(),
                self.io_tracker.clone(),
                0..size,
                self.block_size.max(8 * 1024),
            ))
        })
    }

    fn get_range_stream(
        &self,
        range: Range<usize>,
    ) -> BoxFuture<'_, object_store::Result<ByteStream>> {
        if self.memory_pool.is_some() {
            let stream = self.stream_with_resources(range);
            return Box::pin(async move { Ok(stream) });
        }
        let file = self.file.clone();
        let path = self.path.clone();
        let io_tracker = self.io_tracker.clone();
        let chunk_size = self.block_size.max(8 * 1024);
        Box::pin(async move {
            Ok(stream_local_range(
                file.file.clone(),
                path,
                io_tracker,
                range.start as u64..range.end as u64,
                chunk_size,
            ))
        })
    }
    #[allow(deprecated)]
    fn get_range_stream_u64(
        &self,
        range: Range<u64>,
    ) -> BoxFuture<'_, object_store::Result<ByteStream>> {
        if let Err(error) = range_length(&range) {
            return futures::future::ready(Err(error)).boxed();
        }
        match usize::try_from(range.end) {
            Ok(end) => self.get_range_stream(range.start as usize..end),
            Err(_) => Box::pin(async move {
                let bytes = self.get_range_u64(range).await?;
                Ok(futures::stream::once(async move { Ok(bytes) }).boxed())
            }),
        }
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
        Ok(self.seek(SeekFrom::Current(0)).await? as usize)
    }

    async fn shutdown(&mut self) -> Result<WriteResult> {
        let size = self.seek(SeekFrom::Current(0)).await? as usize;
        tokio::io::AsyncWriteExt::shutdown(self).await?;
        Ok(WriteResult { size, e_tag: None })
    }
}

#[cfg(test)]
#[allow(deprecated)]
mod tests {
    use super::*;
    use crate::{
        object_store::ObjectStore,
        scheduler::{ScanScheduler, SchedulerConfig},
        utils::CachedFileSize,
    };
    use futures::TryStreamExt;
    use lance_core::utils::memory::MemoryReserver;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn test_get_range_cached_and_eof() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("data.bin");
        let mut data: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&file_path, &data).unwrap();
        let (store, path) = ObjectStore::from_uri(file_path.to_str().unwrap())
            .await
            .unwrap();
        let reader = store.open(&path).await.unwrap();

        // Rewrite the open file after creating the future. Even a warm-cache
        // read must observe the bytes present when the future is polled.
        let range = 1000..150_000;
        let read = reader.get_range(range.clone());
        data[range.start] ^= 0xff;
        std::fs::write(&file_path, &data).unwrap();
        let bytes = read.await.unwrap();
        assert_eq!(bytes[0], data[range.start], "range read ran before polling");
        assert_eq!(bytes.as_ref(), &data[range]);
        assert!(reader.get_range(1000..1000).await.unwrap().is_empty());

        let err = reader.get_range(199_000..300_000).await.unwrap_err();
        let object_store::Error::Generic { store, source } = err else {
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
        let (store, path) = ObjectStore::from_uri(file_path.to_str().unwrap())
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
        let offset = (1usize << 32) + 17;
        file.as_file().write_all_at(b"low", 17).unwrap();
        file.as_file().write_all_at(b"high", offset as u64).unwrap();
        let (store, path) = ObjectStore::from_uri(file.path().to_str().unwrap())
            .await
            .unwrap();
        let reader = store.open(&path).await.unwrap();

        assert_eq!(
            reader.get_range(offset..offset + 4).await.unwrap().as_ref(),
            b"high"
        );
    }

    #[derive(Debug, Default)]
    struct ReadPool {
        used: Arc<AtomicUsize>,
        limit: usize,
        tasks: Arc<lance_core::utils::tasks::ResourceTaskGroup>,
    }

    struct ReadCharge {
        used: Arc<AtomicUsize>,
        bytes: usize,
    }

    impl Drop for ReadCharge {
        fn drop(&mut self) {
            self.used.fetch_sub(self.bytes, Ordering::Release);
        }
    }

    impl MemoryReserver for ReadPool {
        fn task_group(&self) -> Option<Arc<lance_core::utils::tasks::ResourceTaskGroup>> {
            Some(self.tasks.clone())
        }
        fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>> {
            self.used
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                    used.checked_add(bytes).filter(|next| *next <= self.limit)
                })
                .map_err(|used| {
                    Error::execution(format!(
                        "{stage}: requested_bytes={bytes}, used_bytes={used}, budget_bytes={}",
                        self.limit
                    ))
                })?;
            Ok(Box::new(ReadCharge {
                used: self.used.clone(),
                bytes,
            }))
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn resource_read_scheduler_retains_slices(#[values(false, true)] lite: bool) {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), [7_u8; 64]).unwrap();
        let used = Arc::new(AtomicUsize::new(0));
        let pool = Arc::new(ReadPool {
            used: used.clone(),
            limit: 16 * 1024,
            ..Default::default()
        });
        let mut config = SchedulerConfig::new(4096);
        config.use_lite_scheduler = Some(lite);
        let scheduler = ScanScheduler::new(Arc::new(ObjectStore::local()), config);
        // Memory observation retains a weak reference before admission is configured.
        let observed = Arc::downgrade(&scheduler);
        let scheduler = scheduler.with_memory_reserver(pool).unwrap();
        assert!(Arc::ptr_eq(&scheduler, &observed.upgrade().unwrap()));
        let reader = scheduler
            .open_file(
                &Path::from_filesystem_path(file.path()).unwrap(),
                &CachedFileSize::unknown(),
            )
            .await
            .unwrap();
        let mut bytes = reader.submit_request(vec![0..4, 8..12], 0).await.unwrap();
        assert_eq!(bytes.len(), 2);
        assert!(used.load(Ordering::Acquire) >= 12 + 1024);
        drop(bytes.remove(0));
        let remaining = bytes.pop().unwrap();
        assert_eq!(remaining.as_ref(), &[7_u8; 4]);
        drop(reader);
        drop(scheduler);
        assert!(used.load(Ordering::Acquire) >= 12 + 1024);
        drop(remaining);
        assert_eq!(used.load(Ordering::Acquire), 0);
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn resource_read_scheduler_rejects_reconfiguration(
        #[values(false, true)] lite: bool,
        #[values(false, true)] configured: bool,
    ) {
        let file = tempfile::NamedTempFile::new().unwrap();
        let pool = Arc::new(ReadPool {
            limit: 16 * 1024,
            ..Default::default()
        });
        let mut config = SchedulerConfig::new(4096);
        config.use_lite_scheduler = Some(lite);
        let scheduler = ScanScheduler::new(Arc::new(ObjectStore::local()), config);
        let scheduler = if configured {
            scheduler.with_memory_reserver(pool.clone()).unwrap()
        } else {
            let _reader = scheduler
                .open_file(
                    &Path::from_filesystem_path(file.path()).unwrap(),
                    &CachedFileSize::unknown(),
                )
                .await
                .unwrap();
            scheduler
        };
        let error = scheduler.with_memory_reserver(pool).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains(
                "must be configured before opening files and can only be configured once"
            )
        );
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn resource_detached_stream_retains_file_state(#[values(false, true)] whole: bool) {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), [7_u8; 64]).unwrap();
        let pool = Arc::new(ReadPool {
            limit: 64 * 1024,
            ..Default::default()
        });
        let reader = ObjectStore::local()
            .open_with_memory_reserver(
                &Path::from_filesystem_path(file.path()).unwrap(),
                Some(64),
                pool.clone(),
            )
            .await
            .unwrap();
        let baseline = pool.used.load(Ordering::Acquire);
        assert!(baseline > 0);
        let mut first = if whole {
            reader.get_stream().await.unwrap()
        } else {
            reader.get_range_stream(0..64).await.unwrap()
        };
        let second = reader.get_range_stream(0..64).await.unwrap();
        drop(reader);
        assert_eq!(pool.used.load(Ordering::Acquire), baseline);
        drop(second);
        assert_eq!(pool.used.load(Ordering::Acquire), baseline);
        let bytes = first.try_next().await.unwrap().unwrap();
        assert_eq!(bytes.as_ref(), &[7_u8; 64]);
        drop(first);
        assert_eq!(pool.used.load(Ordering::Acquire), 64 + 1024);
        let slice = bytes.slice(1..2);
        drop(bytes);
        assert_eq!(pool.used.load(Ordering::Acquire), 64 + 1024);
        drop(slice);
        assert_eq!(pool.used.load(Ordering::Acquire), 0);
    }

    #[test]
    fn resource_detached_stream_queued_read_retains_file_state() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), [7_u8; 64]).unwrap();
            let pool = Arc::new(ReadPool {
                limit: 64 * 1024,
                ..Default::default()
            });
            let reader = ObjectStore::local()
                .open_with_memory_reserver(
                    &Path::from_filesystem_path(file.path()).unwrap(),
                    Some(64),
                    pool.clone(),
                )
                .await
                .unwrap();
            let baseline = pool.used.load(Ordering::Acquire);
            let mut stream = reader.get_range_stream(0..64).await.unwrap();
            let (release, blocked) = std::sync::mpsc::channel::<()>();
            // Disconnecting the sender also releases the gate on assertion failure.
            let (started, ready) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                let _ = started.send(());
                let _ = blocked.recv();
            });
            ready.await.unwrap();
            assert!(futures::poll!(stream.try_next()).is_pending());
            drop(stream);
            drop(reader);
            assert!(pool.used.load(Ordering::Acquire) >= baseline);
            assert!(pool.tasks.active() > 0);
            assert!(futures::FutureExt::now_or_never(pool.tasks.wait()).is_none());
            release.send(()).unwrap();
            blocker.await.unwrap();
            pool.tasks.wait().await;
            assert_eq!(pool.used.load(Ordering::Acquire), 0);
        });
    }

    #[rstest::rstest]
    #[case::range(0)]
    #[case::whole_file(1)]
    #[case::range_stream(2)]
    #[case::whole_stream(3)]
    #[tokio::test]
    async fn resource_read_retains_full_parent_charge(#[case] mode: usize) {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), [7_u8; 64]).unwrap();
        let used = Arc::new(AtomicUsize::new(0));
        let pool = Arc::new(ReadPool {
            used: used.clone(),
            limit: 8192,
            ..Default::default()
        });
        let mut reader = LocalObjectReader::open_local_path(file.path(), 64, None)
            .await
            .unwrap();
        reader.configure_memory_reserver(pool).unwrap();
        let bytes = match mode {
            0 => reader.get_range(0..64).await.unwrap(),
            1 => reader.get_all().await.unwrap(),
            2 => reader
                .get_range_stream(0..64)
                .await
                .unwrap()
                .try_next()
                .await
                .unwrap()
                .unwrap(),
            _ => reader
                .get_stream()
                .await
                .unwrap()
                .try_next()
                .await
                .unwrap()
                .unwrap(),
        };
        assert_eq!(bytes.as_ref(), &[7_u8; 64]);
        assert_eq!(used.load(Ordering::Acquire), 64 + 1024);
        let slice = bytes.slice(1..2);
        drop(bytes);
        drop(reader);
        assert_eq!(used.load(Ordering::Acquire), 64 + 1024);
        assert_eq!(slice.as_ref(), &[7]);
        drop(slice);
        assert_eq!(used.load(Ordering::Acquire), 0);
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[tokio::test]
    async fn resource_read_warm_cache_uses_charged_fallback() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), [7_u8; 64]).unwrap();
        let used = Arc::new(AtomicUsize::new(0));
        let pool = Arc::new(ReadPool {
            used: used.clone(),
            limit: 8192,
            ..Default::default()
        });
        let mut reader = LocalObjectReader::open_local_path(file.path(), 64, None)
            .await
            .unwrap();
        reader.configure_memory_reserver(pool).unwrap();
        // Warm the page cache without the reader.
        let _ = std::fs::read(file.path()).unwrap();
        // A resource-aware reader must not serve the warm hit synchronously.
        assert!(reader.try_get_range_sync(0..64).is_none());
        let bytes = reader.get_range_after_sync_miss_u64(0..64).await.unwrap();
        assert_eq!(bytes.as_ref(), &[7_u8; 64]);
        assert_eq!(used.load(Ordering::Acquire), 64 + 1024);
        drop(bytes);
        assert_eq!(used.load(Ordering::Acquire), 0);
    }

    #[rstest::rstest]
    #[case::cancel_before_poll(0)]
    #[case::unexpected_eof(1)]
    #[case::denied_before_io(2)]
    #[case::overflow(3)]
    #[case::reversed(4)]
    #[tokio::test]
    async fn resource_read_errors_and_cancellation_release_charge(#[case] mode: usize) {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), [7_u8; 64]).unwrap();
        let used = Arc::new(AtomicUsize::new(0));
        let pool = Arc::new(ReadPool {
            used: used.clone(),
            limit: if mode == 2 { 1 } else { 8192 },
            ..Default::default()
        });
        let mut reader = LocalObjectReader::open_local_path(file.path(), 64, None)
            .await
            .unwrap();
        reader.configure_memory_reserver(pool).unwrap();
        let range = match mode {
            3 => 0..usize::MAX,
            4 => Range { start: 2, end: 1 },
            _ => 0..128,
        };
        let read = reader.get_range(range);
        if mode == 0 {
            assert_eq!(used.load(Ordering::Acquire), 128 + 1024);
            drop(read);
        } else {
            let error = read.await.unwrap_err();
            if mode == 1 {
                assert!(error.to_string().contains("fill whole buffer"));
            } else {
                let object_store::Error::Generic { source, .. } = error else {
                    panic!("expected Lance resource error")
                };
                let error = source.downcast_ref::<Error>().unwrap();
                if mode == 2 {
                    assert!(matches!(error, Error::Execution { .. }));
                    assert!(error.to_string().contains("local read buffer"));
                } else {
                    assert!(matches!(error, Error::InvalidInput { .. }));
                }
            }
        }
        assert_eq!(used.load(Ordering::Acquire), 0);
    }
}
