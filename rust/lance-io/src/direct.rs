// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Local file reads with `O_DIRECT` (Linux only).
//!
//! Enabled by opening a dataset or file with the `file+direct://` URI scheme
//! instead of `file://`. Reads bypass the OS page cache: data goes straight
//! from the device into an aligned buffer owned by the returned [`Bytes`],
//! with no copy out of the page cache and no page-cache insertion.
//!
//! Buffered reads of large files at high concurrency spend most of their
//! kernel time spinning on page-cache locks (the memcg LRU lock and each
//! file's page-cache lock, taken for every folio readahead inserts). Direct
//! reads avoid both, and a single large `pread` is submitted to the block
//! layer all at once rather than one readahead window at a time.
//!
//! Trade-offs: nothing is cached, so re-reading a file always goes to the
//! device, and a warm page cache does not help. Reads of a file that has
//! dirty cached pages force those pages to be written back first, so use
//! this scheme for data that is not being written concurrently. Writes
//! through a `file+direct://` store are ordinary buffered writes.
//!
//! `O_DIRECT` requires the file offset, length and buffer address to be
//! aligned to the device's logical block size. Each read is widened to
//! [`DIRECT_IO_ALIGN`] boundaries, and the requested range is returned as a
//! slice of the aligned buffer. If the file system rejects `O_DIRECT` (e.g.
//! tmpfs), the reader falls back to buffered reads with a one-time warning.

use std::alloc::{Layout, alloc, dealloc};
use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::ops::Range;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytes::Bytes;
use futures::future::BoxFuture;
use futures::stream::{self, StreamExt};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use object_store::path::Path;
use tokio::sync::OnceCell;
use tracing::instrument;

use crate::local::{LocalObjectReader, join_local_io, to_local_path};
use crate::object_store::DIRECT_IO_MIN_IOP_SIZE;
use crate::traits::{ByteStream, Reader, buffer_length, checked_usize, range_length};
use crate::utils::tracking_store::IOTracker;

/// Alignment for direct reads: file offsets, lengths and buffer addresses are
/// multiples of this. 4 KiB satisfies devices with 512-byte and 4 KiB logical
/// blocks.
pub const DIRECT_IO_ALIGN: usize = 4096;

/// Minimum chunk size for streaming `O_DIRECT` reads (`get_stream` /
/// `get_range_stream_u64`), bounding per-stream buffer allocations while
/// amortizing blocking-pool dispatch.
const DIRECT_STREAM_MIN_CHUNK_SIZE: usize = 4 * 1024 * 1024;

/// Maximum chunk size for streaming `O_DIRECT` reads, matching
/// [`DIRECT_IO_MIN_IOP_SIZE`] so oversized `block_size` hints (e.g.
/// `usize::MAX`) neither overflow alignment rounding nor cause unbounded
/// single-chunk allocations.
const DIRECT_STREAM_MAX_CHUNK_SIZE: usize = DIRECT_IO_MIN_IOP_SIZE as usize;

const _: () = {
    assert!(DIRECT_STREAM_MIN_CHUNK_SIZE > 0);
    assert!(DIRECT_STREAM_MIN_CHUNK_SIZE <= DIRECT_STREAM_MAX_CHUNK_SIZE);
    assert!(DIRECT_STREAM_MIN_CHUNK_SIZE.is_multiple_of(DIRECT_IO_ALIGN));
    assert!(DIRECT_STREAM_MAX_CHUNK_SIZE.is_multiple_of(DIRECT_IO_ALIGN));
};

static FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);

/// `range` widened outward to multiples of `align` (a power of two).
fn aligned_range(range: &Range<u64>, align: u64) -> Range<u64> {
    let start = range.start & !(align - 1);
    let end = range.end.div_ceil(align) * align;
    start..end
}

/// A heap buffer aligned to [`DIRECT_IO_ALIGN`], owned by the [`Bytes`] it is
/// wrapped in.
struct AlignedBuf {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Bytes written so far; only this prefix is exposed through `AsRef`.
    filled: usize,
    /// Set when the memory came from the pool installed through
    /// [`crate::buffer_pool`]; called instead of freeing with `layout`.
    release: Option<Box<dyn FnOnce() + Send + Sync>>,
}

// SAFETY: `AlignedBuf` exclusively owns its allocation; nothing else aliases
// it, so moving it to another thread is sound.
unsafe impl Send for AlignedBuf {}
// SAFETY: shared access only reads the filled prefix (through `AsRef`); writes
// need `&mut self`.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    fn new(len: usize) -> std::io::Result<Self> {
        let layout = Layout::from_size_align(len, DIRECT_IO_ALIGN)
            .map_err(|err| std::io::Error::new(ErrorKind::InvalidInput, err))?;
        // `len` is non-zero: callers return early for empty ranges.
        debug_assert!(len > 0);
        if let Some(pooled) = crate::buffer_pool::try_alloc(len) {
            return Ok(Self {
                ptr: pooled.ptr,
                layout,
                filled: 0,
                release: Some(pooled.release),
            });
        }
        // SAFETY: `layout` has a non-zero size.
        let ptr = unsafe { alloc(layout) };
        let ptr = NonNull::new(ptr).ok_or_else(|| {
            std::io::Error::new(
                ErrorKind::OutOfMemory,
                format!("failed to allocate {len} bytes for a direct read"),
            )
        })?;
        Ok(Self {
            ptr,
            layout,
            filled: 0,
            release: None,
        })
    }

    /// Reads from `file` at `offset` into the not-yet-filled tail of the buffer
    /// and returns the number of bytes read (0 at end of file). Does not
    /// advance `filled`.
    fn pread_tail(&mut self, file: &File, offset: u64) -> std::io::Result<usize> {
        let offset = libc::off_t::try_from(offset).map_err(|_| {
            std::io::Error::new(ErrorKind::InvalidInput, "file offset exceeds off_t::MAX")
        })?;
        let len = self.layout.size() - self.filled;
        // SAFETY: `file` is open for the duration of the call. The destination
        // starts `filled` bytes into the allocation and `len` bytes reach its
        // end, so `pread` writes only inside it. The destination is a raw
        // pointer: no reference to the possibly uninitialized tail is created.
        let n = unsafe {
            libc::pread(
                file.as_raw_fd(),
                self.ptr.as_ptr().add(self.filled).cast(),
                len,
                offset,
            )
        };
        if n < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(n as usize)
        }
    }
}

impl AsRef<[u8]> for AlignedBuf {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: the first `filled` bytes were written by `pread`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.filled) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release();
            return;
        }
        // SAFETY: allocated in `new` with this layout.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Reads `range` from a file opened with `O_DIRECT`. Reads the enclosing
/// aligned range into an aligned buffer and returns `range` as a zero-copy
/// slice of it.
fn read_direct(file: &File, range: Range<u64>) -> std::io::Result<Bytes> {
    if range.is_empty() {
        return Ok(Bytes::new());
    }
    let aligned = aligned_range(&range, DIRECT_IO_ALIGN as u64);
    let aligned_len = usize::try_from(aligned.end - aligned.start).map_err(|_| {
        std::io::Error::new(
            ErrorKind::InvalidInput,
            format!("direct read of {range:?} is too large for one buffer"),
        )
    })?;
    let mut buf = AlignedBuf::new(aligned_len)?;
    while buf.filled < aligned_len {
        let offset = aligned.start + buf.filled as u64;
        match buf.pread_tail(file, offset) {
            // End of file: the aligned range may extend past it.
            Ok(0) => break,
            Ok(n) => {
                buf.filled += n;
                // A read that stops short of an alignment boundary ended at
                // end of file. Stop here: another read would start at an
                // unaligned offset, which O_DIRECT rejects with EINVAL.
                if buf.filled % DIRECT_IO_ALIGN != 0 {
                    break;
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    let filled = buf.filled as u64;
    let needed = range.end - aligned.start;
    if filled < needed {
        return Err(std::io::Error::new(
            ErrorKind::UnexpectedEof,
            format!(
                "direct read of {range:?} reached end of file after {} bytes",
                (aligned.start + filled).saturating_sub(range.start)
            ),
        ));
    }
    // Both fit in `usize`: the offset is below the alignment and the length
    // is at most the aligned length checked above.
    let offset = (range.start - aligned.start) as usize;
    let len = (range.end - range.start) as usize;
    Ok(Bytes::from_owner(buf).slice(offset..offset + len))
}

/// Chunk size for streaming `O_DIRECT` reads given a `block_size` hint.
///
/// Clamping before alignment rounding keeps `block_size = usize::MAX` from
/// overflowing `next_multiple_of`, and bounds memory even when the caller asks
/// for larger blocks (such as a "read the whole file" hint).
fn stream_chunk_size(block_size: usize) -> usize {
    block_size
        .clamp(DIRECT_STREAM_MIN_CHUNK_SIZE, DIRECT_STREAM_MAX_CHUNK_SIZE)
        .next_multiple_of(DIRECT_IO_ALIGN)
}

/// Stream `range` as bounded `read_direct` chunks.
///
/// `chunk_size` must be a non-zero multiple of [`DIRECT_IO_ALIGN`] so that,
/// after the first (possibly unaligned) chunk, every chunk starts on an aligned
/// chunk boundary and consecutive reads do not overlap at 4 KiB boundaries.
fn stream_direct_range(
    file: Arc<File>,
    path: Path,
    io_tracker: Arc<IOTracker>,
    range: Range<u64>,
    chunk_size: usize,
) -> ByteStream {
    debug_assert!(chunk_size > 0 && chunk_size.is_multiple_of(DIRECT_IO_ALIGN));
    let chunk_u64 = chunk_size as u64;
    stream::try_unfold(
        (file, path, io_tracker, range.start, range.end),
        move |state| async move {
            let (file, path, io_tracker, start, end) = state;
            if start >= end {
                return Ok(None);
            }

            let step = chunk_u64 - (start % chunk_u64);
            let next = start.saturating_add(step).min(end);
            let num_bytes = next - start;

            let file_clone = file.clone();
            let path_clone = path.clone();
            let metrics = io_tracker.begin_io("get");
            let result = join_local_io(tokio::task::spawn_blocking(move || {
                read_direct(&file_clone, start..next)
            }))
            .await;
            metrics.record(&result, num_bytes);
            let bytes = result?;

            io_tracker.record_read("get_range_stream", path_clone, num_bytes, Some(start..next));

            Ok(Some((bytes, (file, path, io_tracker, next, end))))
        },
    )
    .boxed()
}

/// Object reader for local files opened with `O_DIRECT`. See the module docs.
#[derive(Debug)]
pub struct DirectObjectReader {
    file: Arc<File>,
    path: Path,
    size: OnceCell<u64>,
    block_size: usize,
    io_parallelism: usize,
    io_tracker: Arc<IOTracker>,
}

impl DeepSizeOf for DirectObjectReader {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // Skipping `file` as it should just be a file handle
        self.path.as_ref().deep_size_of_children(context)
    }
}

impl DirectObjectReader {
    /// Opens `path` with `O_DIRECT`, or falls back to a buffered
    /// [`LocalObjectReader`] if the file system does not support it.
    #[instrument(level = "debug")]
    pub(crate) async fn open_with_tracker(
        path: &Path,
        block_size: usize,
        known_size: Option<u64>,
        io_tracker: Arc<IOTracker>,
        io_parallelism: usize,
    ) -> Result<Box<dyn Reader>> {
        let local_path = to_local_path(path);
        let not_found_path = path.clone();
        let opened = tokio::task::spawn_blocking(move || {
            match OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(&local_path)
            {
                Ok(file) => Ok(Some(file)),
                // The file system does not support O_DIRECT.
                Err(err) if err.raw_os_error() == Some(libc::EINVAL) => Ok(None),
                Err(err) if err.kind() == ErrorKind::NotFound => {
                    Err(Error::not_found(not_found_path.to_string()))
                }
                Err(err) => Err(err.into()),
            }
        })
        .await??;

        let Some(file) = opened else {
            if !FALLBACK_WARNED.swap(true, Ordering::Relaxed) {
                log::warn!(
                    "file+direct: the file system does not support O_DIRECT for {path}; \
                     falling back to buffered reads"
                );
            }
            return LocalObjectReader::open_with_tracker(
                path,
                block_size,
                known_size,
                io_tracker,
                io_parallelism,
                None,
            )
            .await;
        };
        Ok(Box::new(Self {
            file: Arc::new(file),
            path: path.clone(),
            size: OnceCell::new_with(known_size),
            block_size,
            io_parallelism,
            io_tracker,
        }))
    }
}

impl Reader for DirectObjectReader {
    fn path(&self) -> &Path {
        &self.path
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn io_parallelism(&self) -> usize {
        self.io_parallelism
    }

    fn size(&self) -> BoxFuture<'_, object_store::Result<usize>> {
        Box::pin(async move { checked_usize(self.size_u64().await?) })
    }

    fn size_u64(&self) -> BoxFuture<'_, object_store::Result<u64>> {
        Box::pin(async move {
            let file = self.file.clone();
            self.size
                .get_or_try_init(|| async move {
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

    fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, object_store::Result<Bytes>> {
        self.get_range_u64(range.start as u64..range.end as u64)
    }

    #[instrument(level = "debug", skip(self))]
    fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, object_store::Result<Bytes>> {
        let file = self.file.clone();
        let io_tracker = self.io_tracker.clone();
        let path = self.path.clone();

        Box::pin(async move {
            let num_bytes = buffer_length(&range)? as u64;
            let metrics = io_tracker.begin_io("get");
            let recorded_range = range.clone();
            let result = join_local_io(tokio::task::spawn_blocking(move || {
                read_direct(&file, range)
            }))
            .await;
            metrics.record(&result, num_bytes);
            if result.is_ok() {
                io_tracker.record_read("get_range", path, num_bytes, Some(recorded_range));
            }
            result
        })
    }

    fn get_stream(&self) -> BoxFuture<'_, object_store::Result<ByteStream>> {
        let file = self.file.clone();
        let path = self.path.clone();
        let io_tracker = self.io_tracker.clone();
        let chunk_size = stream_chunk_size(self.block_size);
        Box::pin(async move {
            let size = self.size_u64().await?;
            Ok(stream_direct_range(
                file,
                path,
                io_tracker,
                0..size,
                chunk_size,
            ))
        })
    }

    fn get_range_stream(
        &self,
        range: Range<usize>,
    ) -> BoxFuture<'_, object_store::Result<ByteStream>> {
        self.get_range_stream_u64(range.start as u64..range.end as u64)
    }

    fn get_range_stream_u64(
        &self,
        range: Range<u64>,
    ) -> BoxFuture<'_, object_store::Result<ByteStream>> {
        let file = self.file.clone();
        let path = self.path.clone();
        let io_tracker = self.io_tracker.clone();
        let chunk_size = stream_chunk_size(self.block_size);
        Box::pin(async move {
            range_length(&range)?;
            Ok(stream_direct_range(
                file, path, io_tracker, range, chunk_size,
            ))
        })
    }

    #[instrument(level = "debug", skip(self))]
    fn get_all(&self) -> BoxFuture<'_, object_store::Result<Bytes>> {
        Box::pin(async move {
            let size = self.size_u64().await?;

            let file = self.file.clone();
            let metrics = self.io_tracker.begin_io("get");
            let result = join_local_io(tokio::task::spawn_blocking(move || {
                read_direct(&file, 0..size)
            }))
            .await;
            let num_bytes = result.as_ref().map_or(0, |bytes| bytes.len() as u64);
            metrics.record(&result, num_bytes);
            if let Ok(bytes) = &result {
                self.io_tracker
                    .record_read("get_all", self.path.clone(), bytes.len() as u64, None);
            }
            result
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object_store::providers::local::FileStoreProvider;
    use crate::object_store::{ObjectStore, ObjectStoreParams, ObjectStoreRegistry};
    use futures::TryStreamExt;
    use rstest::rstest;
    use std::io::Write;

    async fn collect_stream(mut stream: ByteStream) -> object_store::Result<Vec<u8>> {
        let mut out = Vec::new();
        while let Some(chunk) = stream.try_next().await? {
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }

    #[rstest]
    #[case::first_byte(0..1, 0..4096)]
    #[case::one_block(0..4096, 0..4096)]
    #[case::straddles_boundary(1..4097, 0..8192)]
    #[case::aligned_second_block(4096..8192, 4096..8192)]
    #[case::inside_second_block(5000..5001, 4096..8192)]
    fn test_aligned_range(#[case] range: Range<u64>, #[case] expected: Range<u64>) {
        assert_eq!(aligned_range(&range, 4096), expected);
    }

    const TEST_FILE_SIZE: usize = 3 * DIRECT_IO_ALIGN + 123;

    /// A file of `size` bytes with a position-dependent pattern, in a temp dir
    /// under the current directory (often a disk file system that supports
    /// `O_DIRECT`, unlike a tmpfs `/tmp`).
    fn create_test_file(size: usize) -> (tempfile::TempDir, std::path::PathBuf, Vec<u8>) {
        let dir = tempfile::tempdir_in(".").unwrap();
        let path = dir.path().join("data.bin");
        let data: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        let mut file = File::create(&path).unwrap();
        file.write_all(&data).unwrap();
        file.sync_all().unwrap();
        (dir, path, data)
    }

    fn open_direct(path: &std::path::Path) -> Option<File> {
        match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            Ok(file) => Some(file),
            Err(err) if err.raw_os_error() == Some(libc::EINVAL) => None,
            Err(err) => panic!("open failed: {err}"),
        }
    }

    // Skipped (returns early) where the file system rejects O_DIRECT; the
    // reader falls back to buffered reads there, covered by the scheme test.
    #[rstest]
    #[case::whole_file(0..TEST_FILE_SIZE)]
    #[case::first_byte(0..1)]
    #[case::straddles_boundary(1..4097)]
    #[case::aligned_block(4096..8192)]
    #[case::to_end_of_file(100..TEST_FILE_SIZE)]
    #[case::last_byte(TEST_FILE_SIZE - 1..TEST_FILE_SIZE)]
    #[case::inside_one_block(4000..4200)]
    #[case::empty(5..5)]
    fn test_read_direct_range(#[case] range: Range<usize>) {
        let (_dir, path, data) = create_test_file(TEST_FILE_SIZE);
        let Some(file) = open_direct(&path) else {
            return;
        };
        let bytes = read_direct(&file, range.start as u64..range.end as u64).unwrap();
        assert_eq!(bytes.as_ref(), &data[range]);
    }

    #[test]
    fn test_read_direct_past_eof_fails() {
        let size = DIRECT_IO_ALIGN + 10;
        let (_dir, path, _data) = create_test_file(size);
        let Some(file) = open_direct(&path) else {
            return;
        };
        let err = read_direct(&file, 0..size as u64 + 1).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
    }

    #[tokio::test]
    async fn test_file_direct_scheme_matches_data() {
        let size = 5 * DIRECT_IO_ALIGN + 777;
        let (_dir, path, data) = create_test_file(size);
        let uri = format!("file+direct://{}", path.canonicalize().unwrap().display());
        // `file+direct` is opt-in: it is not in the default registry.
        assert!(ObjectStore::from_uri(&uri).await.is_err());
        let registry = Arc::new(ObjectStoreRegistry::default());
        registry.insert("file+direct", Arc::new(FileStoreProvider));
        let (store, object_path) =
            ObjectStore::from_uri_and_params(registry, &uri, &ObjectStoreParams::default())
                .await
                .unwrap();
        assert!(store.is_local());

        let reader = store.open(&object_path).await.unwrap();
        assert_eq!(reader.size_u64().await.unwrap(), size as u64);
        assert_eq!(reader.get_all().await.unwrap().as_ref(), data.as_slice());
        for range in [0..10, 4095..4097, 1000..size, size - 5..size] {
            let bytes = reader
                .get_range_u64(range.start as u64..range.end as u64)
                .await
                .unwrap();
            assert_eq!(bytes.as_ref(), &data[range.clone()], "range {range:?}");
        }

        let reader = store
            .open_with_size_u64(&object_path, size as u64)
            .await
            .unwrap();
        let bytes = reader.get_range_u64(123..size as u64 - 1).await.unwrap();
        assert_eq!(bytes.as_ref(), &data[123..size - 1]);
    }

    #[rstest]
    #[case::zero(0, DIRECT_STREAM_MIN_CHUNK_SIZE)]
    #[case::min(DIRECT_STREAM_MIN_CHUNK_SIZE, DIRECT_STREAM_MIN_CHUNK_SIZE)]
    #[case::unaligned_mid(
        5 * 1024 * 1024 + 123,
        5 * 1024 * 1024 + DIRECT_IO_ALIGN
    )]
    #[case::max_bound(DIRECT_STREAM_MAX_CHUNK_SIZE, DIRECT_STREAM_MAX_CHUNK_SIZE)]
    #[case::huge(usize::MAX, DIRECT_STREAM_MAX_CHUNK_SIZE)]
    #[case::huge_minus_one(usize::MAX - 1, DIRECT_STREAM_MAX_CHUNK_SIZE)]
    fn test_stream_chunk_size(#[case] block_size: usize, #[case] expected: usize) {
        let chunk_size = stream_chunk_size(block_size);
        assert_eq!(chunk_size, expected);
        assert!(chunk_size > 0 && chunk_size.is_multiple_of(DIRECT_IO_ALIGN));
    }

    #[tokio::test]
    async fn test_stream_direct_range_small_chunks() {
        let size = 5 * DIRECT_IO_ALIGN + 123;
        let (_dir, path, data) = create_test_file(size);
        let Some(file) = open_direct(&path) else {
            return;
        };
        let tracker = IOTracker::default();
        let start = 123u64;
        let end = size as u64 - 19;
        let stream = stream_direct_range(
            Arc::new(file),
            Path::from("test"),
            Arc::new(tracker.clone()),
            start..end,
            2 * DIRECT_IO_ALIGN,
        );
        let bytes = collect_stream(stream).await.unwrap();
        assert_eq!(bytes, data[start as usize..end as usize]);
        let stats = tracker.incremental_stats();
        assert_eq!(stats.read_iops, 3);
        assert_eq!(stats.read_bytes, end - start);
    }

    #[tokio::test]
    async fn test_direct_stream_reader_chunks_and_tracker() {
        let size = 2 * DIRECT_STREAM_MIN_CHUNK_SIZE + 777;
        let (_dir, path, data) = create_test_file(size);
        if open_direct(&path).is_none() {
            return;
        }
        let uri = format!("file+direct://{}", path.canonicalize().unwrap().display());
        let registry = Arc::new(ObjectStoreRegistry::default());
        registry.insert("file+direct", Arc::new(FileStoreProvider));
        let (store, object_path) =
            ObjectStore::from_uri_and_params(registry, &uri, &ObjectStoreParams::default())
                .await
                .unwrap();
        let reader = store.open(&object_path).await.unwrap();

        let _ = store.io_tracker().incremental_stats();
        let stream = reader.get_stream().await.unwrap();
        let bytes = collect_stream(stream).await.unwrap();
        assert_eq!(bytes, data);
        let stats = store.io_tracker().incremental_stats();
        assert!(stats.read_iops >= 3, "{stats:?}");
        assert_eq!(stats.read_bytes, size as u64);
        #[cfg(feature = "test-util")]
        assert!(
            stats
                .requests
                .iter()
                .all(|r| r.method == "get_range_stream"),
            "{stats:?}"
        );

        let start = 123u64;
        let end = size as u64 - 19;
        let _ = store.io_tracker().incremental_stats();
        let stream = reader.get_range_stream_u64(start..end).await.unwrap();
        let bytes = collect_stream(stream).await.unwrap();
        assert_eq!(bytes, data[start as usize..end as usize]);
        let stats = store.io_tracker().incremental_stats();
        assert!(stats.read_iops >= 3, "{stats:?}");
        assert_eq!(stats.read_bytes, end - start);
        #[cfg(feature = "test-util")]
        assert!(
            stats
                .requests
                .iter()
                .all(|r| r.method == "get_range_stream"),
            "{stats:?}"
        );

        let _ = store.io_tracker().incremental_stats();
        let stream = reader.get_range_stream_u64(500..500).await.unwrap();
        let bytes = collect_stream(stream).await.unwrap();
        assert!(bytes.is_empty());
        let stats = store.io_tracker().incremental_stats();
        assert_eq!(stats.read_iops, 0);
        assert_eq!(stats.read_bytes, 0);

        let _ = store.io_tracker().incremental_stats();
        let stream = reader
            .get_range_stream_u64(0..size as u64 + 1)
            .await
            .unwrap();
        let err = collect_stream(stream).await.unwrap_err();
        let source = match err {
            object_store::Error::Generic { source, .. } => source,
            other => panic!("unexpected error: {other}"),
        };
        let io_err = source
            .downcast_ref::<std::io::Error>()
            .expect("stream error should wrap the io::Error");
        assert_eq!(io_err.kind(), ErrorKind::UnexpectedEof);
    }

    #[tokio::test]
    async fn test_direct_stream_reader_large_block_size_hint() {
        let size = DIRECT_IO_ALIGN + 10;
        let (_dir, path, data) = create_test_file(size);
        if open_direct(&path).is_none() {
            return;
        }
        let uri = format!("file+direct://{}", path.canonicalize().unwrap().display());
        let registry = Arc::new(ObjectStoreRegistry::default());
        registry.insert("file+direct", Arc::new(FileStoreProvider));
        let params = ObjectStoreParams {
            block_size: Some(usize::MAX),
            ..Default::default()
        };
        let (store, object_path) = ObjectStore::from_uri_and_params(registry, &uri, &params)
            .await
            .unwrap();
        let reader = store.open(&object_path).await.unwrap();
        assert_eq!(reader.block_size(), usize::MAX);

        let _ = store.io_tracker().incremental_stats();
        let stream = reader.get_range_stream_u64(10..11).await.unwrap();
        let bytes = collect_stream(stream).await.unwrap();
        assert_eq!(bytes, &data[10..11]);
        let stats = store.io_tracker().incremental_stats();
        assert_eq!(stats.read_iops, 1, "{stats:?}");
        assert_eq!(stats.read_bytes, 1);

        let _ = store.io_tracker().incremental_stats();
        let stream = reader.get_stream().await.unwrap();
        let bytes = collect_stream(stream).await.unwrap();
        assert_eq!(bytes, data);
        let stats = store.io_tracker().incremental_stats();
        assert_eq!(stats.read_iops, 1, "{stats:?}");
        assert_eq!(stats.read_bytes, size as u64);
    }
}
